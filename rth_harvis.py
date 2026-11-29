# PyInstaller runtime hook: anchor CWD to the exe folder so that
# relative paths (config.yaml, kloom.log) resolve exactly like the
# kloom.cmd launcher does (`cd /d "%~dp0"`).
import os
import sys

if getattr(sys, "frozen", False):
    os.chdir(os.path.dirname(os.path.abspath(sys.executable)))
