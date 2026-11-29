"""Unit: adaptadores cloud (baidu/tencent) sin red real — payload, firma
TC3, cache de token, fallback a whisper y límite de 60 s.

Todo mockeado: urlopen falso, cliente cloud falso. No toca la red.
"""
import base64
import hashlib
import hmac
import io
import json
import os
import struct
import sys
import wave

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

import stt_cloud
from stt_cloud import BaiduAsr, LangNotSupported, TencentAsr, wav_bytes

# ---------------------------------------------------------------- helpers
class FakeResp:
    def __init__(self, data: dict):
        self._raw = json.dumps(data).encode("utf-8")

    def read(self):
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def fake_urlopen(script):
    """script: lista de dicts devueltos en orden por cada llamada."""
    calls = []

    def _urlopen(req, timeout=None):
        calls.append({"url": req.full_url,
                      "body": req.data,
                      "headers": dict(req.header_items())})
        return FakeResp(script.pop(0))

    return _urlopen, calls


# ---------------------------------------------------------------- wav_bytes
wav = wav_bytes(np.zeros(1600, np.float32))   # 0.1 s
assert wav[:4] == b"RIFF" and wav[8:12] == b"WAVE", wav[:12]
with wave.open(io.BytesIO(wav)) as w:
    assert w.getnchannels() == 1 and w.getsampwidth() == 2
    assert w.getframerate() == 16000 and w.getnframes() == 1600

# un tono se conserva: pico 0.5 → ~16383 en int16
tono = wav_bytes(np.full(100, 0.5, np.float32))
with wave.open(io.BytesIO(tono)) as w:
    frames = w.readframes(100)
assert struct.unpack("<100h", frames)[0] in (16383, 16384)

# ---------------------------------------------------------------- baidu
os.environ["BAIDU_API_KEY"] = "ak"
os.environ["BAIDU_SECRET_KEY"] = "sk"

b = BaiduAsr("ak", "sk")
urlopen, calls = fake_urlopen([
    {"access_token": "T1", "expires_in": 2592000},
    {"err_no": 0, "result": ["哈维斯打开浏览器"]},
])
stt_cloud.urllib.request.urlopen = urlopen
texto = b.recognize(wav, "zh")
assert texto == "哈维斯打开浏览器", texto
assert len(calls) == 2
assert "client_id=ak" in calls[0]["url"] and "client_secret=sk" in calls[0]["url"]
cuerpo = json.loads(calls[1]["body"])
assert cuerpo["format"] == "wav" and cuerpo["rate"] == 16000
assert cuerpo["dev_pid"] == 1537 and cuerpo["len"] == len(wav)
assert cuerpo["token"] == "T1"
assert base64.b64decode(cuerpo["speech"]) == wav

# token cacheado: la 2ª llamada NO repite el fetch del token
urlopen, calls = fake_urlopen([{"err_no": 0, "result": ["ok"]}])
stt_cloud.urllib.request.urlopen = urlopen
assert b.recognize(wav, "zh") == "ok"
assert len(calls) == 1, calls

# token rechazado (3301) → refresco + retry automático
b._token_exp = 0.0
urlopen, calls = fake_urlopen([
    {"access_token": "T2", "expires_in": 2592000},
    {"err_no": 3301, "err_msg": "token invalid"},
    {"access_token": "T3", "expires_in": 2592000},
    {"err_no": 0, "result": ["vale"]},
])
stt_cloud.urllib.request.urlopen = urlopen
assert b.recognize(wav, "zh") == "vale"
assert len(calls) == 4, calls

# idioma sin modelo → LangNotSupported (el caller cae al local)
try:
    b.recognize(wav, "es")
    raise AssertionError("es no debería soportarse en baidu")
except LangNotSupported:
    pass

# error de negocio NO-auth → RuntimeError sin retry
b._token_exp = 0.0
urlopen, calls = fake_urlopen([
    {"access_token": "T4", "expires_in": 2592000},
    {"err_no": 3001, "err_msg": "recognition error"},
])
stt_cloud.urllib.request.urlopen = urlopen
try:
    b.recognize(wav, "zh")
    raise AssertionError("err_no 3001 debería propagarse")
except RuntimeError:
    pass

# ---------------------------------------------------------------- tencent
t = TencentAsr("id", "key")

# firma TC3: reimplementación independiente de la spec oficial
def _sign_ref(secret_id, secret_key, payload_json, ts):
    date = "2023-11-14"   # 1700000000 UTC
    ph = hashlib.sha256(payload_json.encode()).hexdigest()
    ch = ("content-type:application/json; charset=utf-8\n"
          "host:asr.tencentcloudapi.com\n"
          "x-tc-action:sentencerecognition\n")
    cr = f"POST\n/\n\n{ch}\ncontent-type;host;x-tc-action\n{ph}"
    scope = f"{date}/asr/tc3_request"
    sts = ("TC3-HMAC-SHA256\n1700000000\n" + scope + "\n"
           + hashlib.sha256(cr.encode()).hexdigest())
    kd = hmac.new(("TC3" + secret_key).encode(), date.encode(),
                  hashlib.sha256).digest()
    ks = hmac.new(hmac.new(kd, b"asr", hashlib.sha256).digest(),
                  b"tc3_request", hashlib.sha256).digest()
    sig = hmac.new(ks, sts.encode(), hashlib.sha256).hexdigest()
    return (f"TC3-HMAC-SHA256 Credential={secret_id}/{scope}, "
            f"SignedHeaders=content-type;host;x-tc-action, Signature={sig}")

payload = '{"ProjectId": 0}'
assert t._sign(payload, 1700000000) == _sign_ref("id", "key", payload,
                                                 1700000000)

# recognize: payload correcto y resultado extraído
urlopen, calls = fake_urlopen([
    {"Response": {"Result": "打开浏览器", "RequestId": "r1"}},
])
stt_cloud.urllib.request.urlopen = urlopen
assert t.recognize(wav, "zh") == "打开浏览器"
cuerpo = json.loads(calls[0]["body"])
assert cuerpo["EngSerViceType"] == "16k_zh" and cuerpo["VoiceFormat"] == "wav"
assert cuerpo["DataLen"] == len(wav)
assert base64.b64decode(cuerpo["Data"]) == wav
hdrs = {k.lower(): v for k, v in calls[0]["headers"].items()}
assert hdrs["x-tc-action"] == "SentenceRecognition"
assert hdrs["authorization"].startswith("TC3-HMAC-SHA256 Credential=id/")

urlopen, calls = fake_urlopen([
    {"Response": {"Result": "hello", "RequestId": "r2"}},
])
stt_cloud.urllib.request.urlopen = urlopen
assert t.recognize(wav, "en") == "hello"
assert json.loads(calls[0]["body"])["EngSerViceType"] == "16k_en"

# error de negocio → RuntimeError
urlopen, calls = fake_urlopen([
    {"Response": {"Error": {"Code": "InvalidParameter", "Message": "bad"}}},
])
stt_cloud.urllib.request.urlopen = urlopen
try:
    t.recognize(wav, "zh")
    raise AssertionError("Error de Response no propagado")
except RuntimeError as e:
    assert "InvalidParameter" in str(e)

try:
    t.recognize(wav, "es")
    raise AssertionError("es no debería soportarse en tencent")
except LangNotSupported:
    pass

# ---------------------------------------------------------------- engine_from_env
try:
    stt_cloud.engine_from_env("desconocido")
    raise AssertionError("engine desconocido debe fallar")
except ValueError:
    pass
for var in ("BAIDU_API_KEY", "BAIDU_SECRET_KEY"):
    os.environ.pop(var, None)
try:
    stt_cloud.engine_from_env("baidu")
    raise AssertionError("sin credenciales debe fallar al init")
except RuntimeError:
    pass

# ---------------------------------------------------------------- Stt routing
import stt as stt_mod

cfg = {
    "lang": "zh",
    "wake": {"word": "harvis"},
    "stt": {"engine": "baidu", "text_corrections": [
        {"pattern": r"(?i)\bharviss+\b", "replace": "Harvis"}]},
}
os.environ["BAIDU_API_KEY"] = "ak"
os.environ["BAIDU_SECRET_KEY"] = "sk"


class FakeCloud:
    def __init__(self):
        self.calls = 0
        self.raise_me = None
        self.text = "harviss abrir el navegador"

    def recognize(self, wav, lang):
        self.calls += 1
        if self.raise_me:
            raise self.raise_me
        return self.text


s = stt_mod.Stt(cfg)
fake = FakeCloud()
s._cloud = fake
assert s.engine == "baidu"

# nube ok → texto con text_corrections aplicados, sin tocar whisper
audio = np.zeros(8000, np.float32)
out = s.transcribe(audio)
assert out == "Harvis abrir el navegador", out
assert fake.calls == 1 and s._whisper is None

# nube falla + fallback → llama al local (monkeypatcheado)
orig = stt_mod.Stt._transcribe_whisper
stt_mod.Stt._transcribe_whisper = lambda self, a: "LOCAL"
fake.raise_me = RuntimeError("network: down")
assert s.transcribe(audio) == "LOCAL"
assert s._whisper is None   # el fallback del test no carga el modelo

# fallback desactivado → frase descartada
s.cloud_fallback = False
assert s.transcribe(audio) == ""
s.cloud_fallback = True

# frase > 60 s → directo al local, ni intenta la nube
fake.raise_me = None
llamadas_antes = fake.calls
larga = np.zeros(16000 * 61, np.float32)
assert s.transcribe(larga) == "LOCAL"
assert fake.calls == llamadas_antes

# alucinación filtrada también en la nube
fake.text = "gracias por ver"
assert s.transcribe(audio) == ""
stt_mod.Stt._transcribe_whisper = orig

# sin cloud (engine whisper) no rompe el dispatch
cfg2 = {"lang": "zh", "wake": {"word": "harvis"},
        "stt": {"engine": "whisper", "device": "cpu"}}
os.environ.pop("BAIDU_API_KEY", None)
os.environ.pop("BAIDU_SECRET_KEY", None)
stt_mod.Stt._load_whisper = lambda self: None   # unit: sin modelo real
s2 = stt_mod.Stt(cfg2)
assert s2.engine == "whisper" and s2._cloud is None

# _idioma sigue el selector de la app
assert s2._idioma() == "zh"
s2.cfg["lang"] = "en"
assert s2._idioma() == "en"
s2.cfg["lang"] = "es"
assert s2._idioma() == "es"

print("test_stt_cloud: OK")
