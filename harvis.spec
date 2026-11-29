# -*- mode: python ; coding: utf-8 -*-
# HARVIS PyInstaller spec — onedir build.
# Entry: kloom.py (console=True: the app hides the console itself at
# startup; pythonw breaks claude-agent-sdk subprocess spawning).
from PyInstaller.utils.hooks import collect_all, collect_data_files

# Packages with dynamic imports / data files / bundled DLLs.
_datas, _binaries, _hidden = [], [], []
for pkg in ("pyaudiowpatch", "aec_audio_processing", "faster_whisper"):
    try:
        d, b, h = collect_all(pkg)
        _datas += d
        _binaries += b
        _hidden += h
    except Exception:
        pass

# Local modules imported lazily inside functions.
_local_hidden = [
    "boca", "canal_telegram", "cerebro", "cerebro_jarvis", "doctor", "eco",
    "huella", "licencia", "registry", "smoke_provider", "stt", "stt_cloud",
    "teclado", "trazas",
    "tools", "tools.browser", "tools.claude_code", "tools.codigo",
    "tools.homelab", "tools.media", "tools.memoria", "tools.proyectos",
    "tools.teams", "tools.timers", "tools.vision", "tools.whatsapp",
    "tools.windows",
]

# Third-party modules loaded lazily or via dynamic dispatch.
_third_hidden = [
    "webview",                       # pywebview (lazy in hud.py)
    "faster_whisper", "faster_whisper.transcribe", "faster_whisper.vad",
    "ctranslate2", "onnxruntime", "huggingface_hub", "tokenizers",
    "claude_agent_sdk", "openai",
    "edge_tts", "pygame", "sounddevice", "psutil", "yaml",
    "PIL", "PIL.ImageGrab",
    "pynput.keyboard._win32", "pynput.mouse._win32",
    "pywinauto", "pywinauto.controls",
    "pycaw", "pycaw.pycaw", "comtypes", "comtypes.stream",
    "win32api", "win32gui", "win32con", "win32process", "win32com",
    "win32com.shell", "pythoncom", "pywintypes",
    "pyperclip",
]

a = Analysis(
    ["kloom.py"],
    pathex=[],
    binaries=_binaries,
    datas=_datas + [
        ("config.yaml", "."),
        ("store.json", "."),
        ("assets", "assets"),
        ("skills", "skills"),
    ] + collect_data_files("pyaudiowpatch"),
    hiddenimports=_local_hidden + _third_hidden + _hidden,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=["rth_harvis.py"],   # chdir to exe dir (config.yaml/kloom.log)
    excludes=["nvidia", "torch", "tensorflow", "matplotlib", "tkinter",
              "IPython", "jupyter", "notebook"],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="HARVIS",
    icon="assets/harvis.ico",
    console=True,          # app hides its own console (claude-agent-sdk needs handles)
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    contents_directory=".",   # flat layout: exe + config.yaml + assets/ side by side
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="HARVIS",
)
