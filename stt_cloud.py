"""Cloud ASR adapters: Baidu short-audio + Tencent one-sentence.

Utterance-level recognition (<= 60 s) over 16 kHz mono WAV bytes; longer
audio stays on the local model. Stdlib + numpy only — no SDK packages.

Credentials live in the environment (never config.yaml):
    BAIDU_API_KEY / BAIDU_SECRET_KEY
    TENCENT_SECRET_ID / TENCENT_SECRET_KEY

Language mapping: "zh" (and variants) -> Mandarin engine, "en" -> English.
Anything else raises LangNotSupported so the caller falls back to local.
"""
import base64
import datetime
import hashlib
import hmac
import io
import json
import logging
import os
import time
import urllib.error
import urllib.request
import wave

import numpy as np

log = logging.getLogger("kloom.stt_cloud")

SAMPLE_RATE = 16000
MAX_SECONDS = 60          # both APIs cap single utterances around 60 s


class LangNotSupported(ValueError):
    """Cloud engine has no model for this language."""


def wav_bytes(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    """float32 [-1, 1] mono -> 16-bit PCM WAV bytes."""
    pcm = np.clip(np.asarray(audio, np.float32), -1.0, 1.0)
    pcm = (pcm * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def _post_json(url: str, payload: dict, headers: dict,
               timeout: float) -> dict:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:200]
        raise RuntimeError(f"HTTP {e.code}: {detail}") from e
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise RuntimeError(f"network: {e}") from e


def _norm_lang(lang: str | None) -> str:
    return (lang or "zh").split("-")[0].strip().lower()


class BaiduAsr:
    """Baidu short-audio recognition (vop.baidu.com/server/api).

    Token is fetched once and cached until expiry; a 3301-ish auth error
    triggers one refresh + retry.
    """
    TOKEN_URL = ("https://aip.baidubce.com/oauth/2.0/token"
                 "?grant_type=client_credentials")
    ASR_URL = "https://vop.baidu.com/server/api"
    # Classic dev_pid set: 1537 = Mandarin (Chinese only), 1737 = English.
    DEV_PID = {"zh": 1537, "en": 1737}

    def __init__(self, api_key: str, secret_key: str, timeout: float = 10.0):
        if not api_key or not secret_key:
            raise RuntimeError("BAIDU_API_KEY / BAIDU_SECRET_KEY missing")
        self.api_key = api_key
        self.secret_key = secret_key
        self.timeout = timeout
        self._token = ""
        self._token_exp = 0.0

    def _fetch_token(self) -> None:
        url = (f"{self.TOKEN_URL}&client_id={self.api_key}"
               f"&client_secret={self.secret_key}")
        req = urllib.request.Request(url, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
            raise RuntimeError(f"baidu token: {e}") from e
        if "access_token" not in data:
            raise RuntimeError(f"baidu token: {data}")
        self._token = data["access_token"]
        # expires_in is seconds (30 days); retire 1 h early.
        self._token_exp = time.time() + float(data.get("expires_in", 2592000)) - 3600

    def _token_valid(self) -> bool:
        return bool(self._token) and time.time() < self._token_exp

    def recognize(self, wav: bytes, lang: str | None = None) -> str:
        dev_pid = self.DEV_PID.get(_norm_lang(lang))
        if dev_pid is None:
            raise LangNotSupported(f"baidu has no model for {lang!r}")
        for attempt in (1, 2):
            if not self._token_valid():
                self._fetch_token()
            payload = {
                "format": "wav", "rate": SAMPLE_RATE, "channel": 1,
                "cuid": "harvis", "token": self._token, "dev_pid": dev_pid,
                "speech": base64.b64encode(wav).decode("ascii"),
                "len": len(wav),
            }
            data = _post_json(self.ASR_URL, payload,
                              {"Content-Type": "application/json"},
                              self.timeout)
            err = int(data.get("err_no", -1))
            if err == 0:
                result = data.get("result") or [""]
                return str(result[0]).strip()
            if attempt == 1 and err in (110, 111, 3300, 3301, 3302, 3303):
                log.warning("baidu token expirado (%s) — refresco", err)
                self._token = ""
                continue
            raise RuntimeError(f"baidu err_no={err}: {data.get('err_msg')}")
        return ""


class TencentAsr:
    """Tencent one-sentence recognition (SentenceRecognition, TC3 auth)."""
    HOST = "asr.tencentcloudapi.com"
    SERVICE = "asr"
    VERSION = "2019-06-14"
    ACTION = "SentenceRecognition"
    ENGINE = {"zh": "16k_zh", "en": "16k_en"}

    def __init__(self, secret_id: str, secret_key: str,
                 region: str = "ap-guangzhou", timeout: float = 10.0):
        if not secret_id or not secret_key:
            raise RuntimeError("TENCENT_SECRET_ID / TENCENT_SECRET_KEY missing")
        self.secret_id = secret_id
        self.secret_key = secret_key
        self.region = region
        self.timeout = timeout

    def _sign(self, payload_json: str, timestamp: int) -> str:
        """TC3-HMAC-SHA256 signature -> Authorization header value."""
        date = datetime.datetime.fromtimestamp(
            timestamp, datetime.timezone.utc).strftime("%Y-%m-%d")
        payload_hash = hashlib.sha256(payload_json.encode("utf-8")).hexdigest()
        canonical_headers = (
            "content-type:application/json; charset=utf-8\n"
            f"host:{self.HOST}\n"
            f"x-tc-action:{self.ACTION.lower()}\n")
        signed_headers = "content-type;host;x-tc-action"
        canonical_request = (f"POST\n/\n\n{canonical_headers}\n"
                             f"{signed_headers}\n{payload_hash}")
        scope = f"{date}/{self.SERVICE}/tc3_request"
        string_to_sign = (
            "TC3-HMAC-SHA256\n"
            f"{timestamp}\n{scope}\n"
            + hashlib.sha256(canonical_request.encode("utf-8")).hexdigest())

        def _h(key: bytes, msg: str) -> bytes:
            return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()

        k_date = _h(("TC3" + self.secret_key).encode("utf-8"), date)
        k_sign = _h(_h(k_date, self.SERVICE), "tc3_request")
        signature = hmac.new(
            k_sign, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()
        return (f"TC3-HMAC-SHA256 Credential={self.secret_id}/{scope}, "
                f"SignedHeaders={signed_headers}, Signature={signature}")

    def recognize(self, wav: bytes, lang: str | None = None) -> str:
        engine = self.ENGINE.get(_norm_lang(lang))
        if engine is None:
            raise LangNotSupported(f"tencent has no model for {lang!r}")
        payload = {
            "ProjectId": 0, "SubServiceType": 2, "EngSerViceType": engine,
            "SourceType": 1, "VoiceFormat": "wav",
            "Data": base64.b64encode(wav).decode("ascii"),
            "DataLen": len(wav), "WordInfo": 0,
        }
        payload_json = json.dumps(payload)
        ts = int(time.time())
        headers = {
            "Content-Type": "application/json; charset=utf-8",
            "Host": self.HOST,
            "X-TC-Action": self.ACTION,
            "X-TC-Timestamp": str(ts),
            "X-TC-Version": self.VERSION,
            "X-TC-Region": self.region,
            "Authorization": self._sign(payload_json, ts),
        }
        data = _post_json(f"https://{self.HOST}", json.loads(payload_json),
                          headers, self.timeout)
        resp = data.get("Response", data)
        if "Error" in resp:
            err = resp["Error"]
            raise RuntimeError(f"tencent {err.get('Code')}: {err.get('Message')}")
        return str(resp.get("Result", "")).strip()


def engine_from_env(name: str, region: str = "ap-guangzhou"):
    """Build a client from env vars. name: 'baidu' | 'tencent'."""
    if name == "baidu":
        return BaiduAsr(os.environ.get("BAIDU_API_KEY", ""),
                        os.environ.get("BAIDU_SECRET_KEY", ""))
    if name == "tencent":
        return TencentAsr(os.environ.get("TENCENT_SECRET_ID", ""),
                          os.environ.get("TENCENT_SECRET_KEY", ""),
                          region=region)
    raise ValueError(f"unknown cloud engine {name!r}")
