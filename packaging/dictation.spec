# PyInstaller spec: two exes sharing one _internal folder (onedir; PySide6 is LGPL -> no onefile).
#   venv\Scripts\python.exe packaging\build.py
import os
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

ROOT = os.path.dirname(SPECPATH)

app = Analysis(
    [os.path.join(ROOT, "app_entry.py")],
    pathex=[ROOT],
    binaries=collect_dynamic_libs("ctranslate2"),
    datas=collect_data_files("faster_whisper"),  # Silero VAD onnx
    hiddenimports=["main", "launcher", "transcriber", "live", "vad_stream", "cleanup", "models",
                   "onboarding", "updates", "feedback", "usage", "version", "sysinfo"],
    excludes=["tkinter", "torch", "matplotlib", "IPython", "pytest", "wcpp"],
)
hk = Analysis([os.path.join(ROOT, "hotkey_entry.py")], pathex=[ROOT], excludes=["tkinter", "numpy"])

app_exe = EXE(PYZ(app.pure), app.scripts, [], exclude_binaries=True, name="Tagid",
              console=False, upx=False)
hk_exe = EXE(PYZ(hk.pure), hk.scripts, [], exclude_binaries=True, name="TagidHotkey",
             console=True, upx=False)
coll = COLLECT(app_exe, app.binaries, app.datas, hk_exe, hk.binaries, hk.datas,
               name="Tagid", upx=False)
