"""STT con motor intercambiable: whisper local (faster-whisper/CUDA) o
ASR en la nube (Baidu / Tencent, ver stt_cloud.py).

stt.engine (config): "whisper" (default, local) | "baidu" | "tencent".
Con motor nube el modelo local se carga SOLO si hace falta de respaldo
(cloud_fallback). Audio por RUTA (voz de Telegram) siempre va al local.

Las DLL de cuBLAS/cuDNN vienen de los wheels de pip (nvidia-*-cu12); hay
que meterlas en el PATH ANTES de importar faster_whisper o ctranslate2
tira "cublas64_12.dll not found"."""
import glob
import logging
import os

_nvidia = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       ".venv", "Lib", "site-packages", "nvidia")
_dirs = glob.glob(os.path.join(_nvidia, "*", "bin"))
os.environ["PATH"] = os.pathsep.join(_dirs) + os.pathsep + os.environ["PATH"]
for _d in _dirs:
    os.add_dll_directory(_d)

import re
import time

import numpy as np

import stt_cloud

log = logging.getLogger("kloom.stt")

SAMPLE_RATE = 16000


def _es_error_descarga(e: Exception) -> bool:
    """¿El fallo al crear WhisperModel viene de la red/HF (no de CUDA)?"""
    s = str(e).lower()
    return any(k in s for k in (
        "x-repo-commit", "huggingface", "hf_endpoint", "connection",
        "timed out", "timeout", "proxy", "ssl", "certificate",
        "localentrynotfound", "filenotfounderror", "bad gateway",
        "502", "503", "resolve", "incomplete"))


def _modelo_en_cache(model: str) -> bool:
    """¿Los archivos del modelo ya están COMPLETOS en el caché de HF?

    Un snapshot incompleto (descarga interrumpida deja un stub de pocos
    KB) NO cuenta: si se aceptara, warm_up intentaría completar la
    descarga en el arranque y el usuario vería la ventana de consola
    colgada. Se exige model.bin de tamaño real (>10 MB).
    """
    try:
        from huggingface_hub import constants as _hfc
        repo = "models--Systran--faster-whisper-" + model
        snap = os.path.join(_hfc.HF_HUB_CACHE, repo, "snapshots")
        for _root, _dirs, files in os.walk(snap):
            for f in files:
                if f.startswith("model."):
                    try:
                        if os.path.getsize(os.path.join(_root, f)) > 10_000_000:
                            return True
                    except OSError:
                        pass
        return False
    except Exception:
        return False


class Stt:
    def __init__(self, cfg: dict):
        scfg = cfg.get("stt") or {}
        self.cfg = cfg
        # Motor: whisper (local, default) | baidu | tencent. La nube es
        # opt-in — la promesa de HARVIS es que la voz no sale de la PC.
        self.engine = str(scfg.get("engine") or "whisper").strip().lower()
        self.cloud_fallback = bool(scfg.get("cloud_fallback", True))
        self.cloud_region = str(scfg.get("cloud_region") or "ap-guangzhou")
        # Sin stt.language explícito, se transcribe en el idioma de la
        # app (cfg["lang"], el selector del HUD) — se resuelve POR LLAMADA
        # así el cambio de idioma aplica sin reiniciar. Un stt.language
        # fijo (es, en, pt…) lo pisa; "auto" deja detectar a Whisper.
        self.language = str(scfg.get("language", "")).strip().lower() or None
        self.no_speech_max = float(scfg.get("no_speech_max", 0.6))
        self.logprob_min = float(scfg.get("logprob_min", -1.0))
        self.hotwords = scfg.get("hotwords", "Jarvis")
        # Alucinaciones determinísticas de Whisper es (su corpus de YouTube):
        # si el transcript ENTERO es una de estas, es ruido, no habla.
        self.alucinaciones = {
            a.lower().strip(".!¡¿? ") for a in scfg.get("alucinaciones", [
                "suscríbete al canal", "suscríbete", "gracias por ver",
                "gracias por ver el video", "gracias", "hasta la próxima",
                "nos vemos en el próximo video",
                "subtítulos realizados por la comunidad de amara.org",
                # y las clásicas del corpus en inglés (modo auto)
                "thank you for watching", "thanks for watching", "thank you",
                "see you in the next video",
                "subtitles by the amara.org community",
            ])}
        # Muletillas que Whisper inventa ante un soplido; nunca son un
        # comando por sí solas ("sí"/"no" NO están: son respuestas válidas).
        self.muletillas = set(scfg.get("muletillas", [
            "y", "e", "o", "a", "eh", "ah", "mm", "mmm", "este",
            "jaja", "jajaja",
        ]))
        self.short_no_speech_max = float(scfg.get("short_no_speech_max", 0.3))
        self.short_logprob_min = float(scfg.get("short_logprob_min", -0.6))
        self.wake_word = str((cfg.get("wake") or {})
                             .get("word", "harvis")).strip().lower()
        # Correcciones post-transcripción (config stt.text_corrections):
        # p.ej. "Harviss" → "Harvis" antes del parser de comandos.
        self.correcciones = [
            (re.compile(c["pattern"]), c["replace"])
            for c in scfg.get("text_corrections", [])]
        self._whisper = None
        self._cloud = None
        self._scfg = scfg
        if self.engine in ("baidu", "tencent"):
            try:
                self._cloud = stt_cloud.engine_from_env(self.engine,
                                                        self.cloud_region)
                log.info("stt engine: %s (cloud) — whisper queda de respaldo",
                         self.engine)
            except Exception as e:
                log.warning("cloud ASR no disponible (%s) — whisper", e)
                self.engine = "whisper"
        if self._cloud is None:
            self.engine = "whisper"
            # NO cargar aquí: la descarga del modelo es diferida (ver
            # warm_up / _transcribe_whisper). Un arranque sin red o con
            # huggingface.co interceptado no puede colgar la app.

    def _load_whisper(self) -> None:
        """Carga perezosa de faster-whisper: solo cuando se necesita (el
        motor nube no paga el import ni la RAM del modelo grande)."""
        if self._whisper is not None:
            return
        from faster_whisper import WhisperModel
        model = self._scfg.get("model", "large-v3")

        def _crear(m, device, ct):
            # Descarga del modelo desde Hugging Face Hub la primera vez.
            # Si la red intercepta huggingface.co (falta X-Repo-Commit,
            # típico detrás de proxy/GFW), se reintenta vía hf-mirror.com.
            os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "15")
            os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "30")
            try:
                return WhisperModel(m, device=device, compute_type=ct)
            except Exception as e1:
                if not _es_error_descarga(e1):
                    raise
                ep = (self._scfg.get("hf_endpoint")
                      or "https://hf-mirror.com")
                log.warning("descarga HF falló (%s) — reintentando vía %s",
                            e1, ep)
                os.environ["HF_ENDPOINT"] = ep
                try:
                    import huggingface_hub.constants as _hfc
                    _hfc.ENDPOINT = ep
                except Exception:
                    pass
                return WhisperModel(m, device=device, compute_type=ct)

        if self._scfg.get("device", "cuda") == "cuda":
            try:
                self._whisper = _crear(model, "cuda", "int8_float16")
                log.info("whisper %s en CUDA", model)
            except Exception as e:
                log.warning("CUDA falló (%s) — cayendo a medium/CPU", e)
                self._whisper = _crear("medium", "cpu", "int8")
        else:
            self._whisper = _crear(model, "cpu", "int8")

    def _idioma(self) -> str | None:
        if self.language == "auto":
            return None
        if self.language:
            return self.language
        lang = self.cfg.get("lang")
        if lang in ("en", "zh"):
            return lang
        return "es"

    def warm_up(self) -> None:
        if self._cloud is not None and self._whisper is None:
            return   # nada que calentar: el primer call trae el token
        model = self._scfg.get("model", "large-v3")
        if (self._whisper is None and not _modelo_en_cache(model)
                and not _modelo_en_cache("medium")):
            # Descarga DIFERIDA: el arranque nunca baja 1-3 GB. El modelo
            # se baja solo en el primer transcribe real (o manualmente).
            log.info("modelo whisper sin cachear — descarga diferida "
                     "al primer uso")
            return
        try:
            self._load_whisper()
            segs, _ = self._whisper.transcribe(
                np.zeros(SAMPLE_RATE, np.float32),
                language=self._idioma(), beam_size=1)
            list(segs)
        except Exception as e:
            log.warning("warm-up omitido (%s)", str(e)[:120])

    def _post(self, texto: str) -> str:
        """Filtros comunes a todos los motores: alucinaciones, muletillas
        y text_corrections."""
        texto = texto.strip()
        pelado = texto.lower().strip(".!¡¿? ")
        if pelado in self.alucinaciones or pelado in self.muletillas:
            return ""
        for rx, reemplazo in self.correcciones:
            texto = rx.sub(reemplazo, texto)
        return texto

    def _transcribe_cloud(self, audio: np.ndarray) -> str | None:
        """Nube (<=60 s). None = que el caller caiga al local."""
        dur = audio.size / float(SAMPLE_RATE)
        if dur > stt_cloud.MAX_SECONDS:
            log.debug("frase %.0fs > %ds del cloud — local",
                      dur, stt_cloud.MAX_SECONDS)
            return None
        try:
            texto = self._cloud.recognize(stt_cloud.wav_bytes(audio),
                                          self._idioma())
        except stt_cloud.LangNotSupported as e:
            log.debug("%s — whisper", e)
            return None
        except Exception as e:
            log.warning("cloud ASR falló (%s)", str(e)[:120])
            return None
        return self._post(texto)

    def transcribe(self, audio) -> str:
        """audio: np.ndarray 16 kHz o RUTA a un archivo (voz de Telegram —
        faster-whisper decodifica ogg/opus solo, vía PyAV; la nube no)."""
        if isinstance(audio, np.ndarray):
            if audio.size == 0:
                return ""
            # Ganancia automática: un mic lejano entrega picos de 0.03-0.06
            # y Whisper pierde confianza → el filtro come frases reales. Se
            # normaliza a ~0.5 con tope de 15x para no amplificar ruido.
            peak = float(np.abs(audio).max())
            if 0.002 < peak < 0.35:
                audio = audio * min(0.5 / peak, 15.0)
            if self._cloud is not None:
                texto = self._transcribe_cloud(audio)
                if texto is not None:
                    return texto
                if not self.cloud_fallback:
                    return ""
        return self._transcribe_whisper(audio)

    def _transcribe_whisper(self, audio) -> str:
        try:
            self._load_whisper()
        except Exception as e:
            # Sin modelo (descarga fallida/offline) HARVIS sigue vivo:
            # se descarta la frase y se reintenta en la siguiente.
            log.error("sin modelo whisper (%s) — descarto la frase",
                      str(e)[:120])
            return ""
        # Un fallo de Whisper (CUDA OOM cuando la GPU está exigida) NO puede
        # matar a HARVIS: reintento corto y si no, se descarta la frase.
        def _correr():
            s, _ = self._whisper.transcribe(audio, language=self._idioma(),
                                            beam_size=1, vad_filter=True,
                                            hotwords=self.hotwords)
            return list(s)   # materializa: los errores saltan ACÁ, no después
        try:
            segs = _correr()
        except Exception as e:
            log.warning("whisper falló (%s) — reintento en 2 s",
                        str(e)[:120])
            time.sleep(2)
            try:
                segs = _correr()
            except Exception:
                log.exception("whisper falló de nuevo; descarto la frase")
                return ""
        # Con música o ruido de fondo Whisper alucina frases de su corpus de
        # YouTube ("Gracias", "Suscríbete al canal"). Se descartan por
        # confianza baja del segmento, no por lista negra de frases.
        kept = []
        for s in segs:
            corr = s.text
            for rx, reemplazo in self.correcciones:
                corr = rx.sub(reemplazo, corr)
            # "Harvis" es palabra inventada: Whisper la transcribe SIEMPRE
            # con logprob bajo (-1.2 a -2.8 en muestras reales). Si el
            # segmento nombra el wake word, el filtro de confianza no
            # aplica — matarlo acá es el "le hablé 5 veces y ni pelota".
            es_wake = self.wake_word in corr.lower()
            if (s.no_speech_prob < self.no_speech_max
                    and (s.avg_logprob > self.logprob_min or es_wake)):
                kept.append(s)
            else:
                # sin este log, un "Harvis" filtrado desaparece sin rastro
                log.debug("descartado (ns=%.2f lp=%.2f): %r",
                          s.no_speech_prob, s.avg_logprob, s.text.strip())
        texto = " ".join(s.text.strip() for s in kept).strip()
        texto = self._post(texto)
        # Transcripts de 1-2 palabras: un soplido alcanza para que Whisper
        # invente "y"/"Bien" — solo pasan con confianza ALTA. Excepción: el
        # wake word solo ("¡Harvis!") es el falso negativo que MÁS duele;
        # si lo nombró, alcanza la confianza base de arriba.
        if len(texto.split()) <= 2 and any(
                s.no_speech_prob > self.short_no_speech_max
                or s.avg_logprob < self.short_logprob_min for s in kept):
            if self.wake_word not in texto.lower():
                log.debug("descartado corto (confianza baja): %r", texto)
                return ""
        return texto
