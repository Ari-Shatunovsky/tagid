r"""Build the portable Windows package: build\dist\Tagid\ (then packaging\installer.iss -> setup).

    venv\Scripts\python.exe packaging\build.py [--no-models] [--skip-pyinstaller]

Layout of the result:
    Tagid.exe            supervisor + app (windowed)
    TagidHotkey.exe      keyboard hook process (console build, started hidden)
    _internal\               Python runtime, libraries, CUDA (cuBLAS) DLLs, OpenVINO runtime,
                             OpenCL.dll (Khronos ICD loader, preloaded by engine.py on Intel)
    models\                  int8 models, downloaded on first run: CTranslate2 on NVIDIA,
                             OpenVINO IR on Intel (engine.select picks the engine)
    config.json, sounds, hallucinations.txt, glossary.txt, logs\ (created at run)

CUDA: cuBLAS 12 DLLs are taken from the CUDA Toolkit (CUDA_PATH_V12_x) - redistributable under
the CUDA EULA (Attachment A). cuDNN comes inside the ctranslate2 wheel.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "build" / "dist" / "Tagid"
MODELS_SRC = Path(os.environ.get("DICTATION_MODELS", r"C:\Programming\Python_utils\models"))
MODELS = {
    "whisper-large-v3-turbo-ct2-int8": "base (openai/whisper-large-v3-turbo, MIT)",
    "ivrit-whisper-large-v3-turbo-ct2-int8": "Hebrew (ivrit-ai/whisper-large-v3-turbo, Apache-2.0)",
}
CUDA_DLLS = ["cublas64_12.dll", "cublasLt64_12.dll"]
DATA = ["hallucinations.txt", "glossary.txt"] + [p.name for p in ROOT.glob("sound_*.wav")]


def cuda_bin() -> Path:
    for k in sorted((k for k in os.environ if k.startswith("CUDA_PATH_V12")), reverse=True):
        b = Path(os.environ[k]) / "bin"
        if all((b / d).exists() for d in CUDA_DLLS):
            return b
    raise SystemExit("CUDA 12 Toolkit with cuBLAS not found (CUDA_PATH_V12_x)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-models", action="store_true",
                    help="put the int8 models into the package (offline installer, ~2 GB); "
                         "by default the app downloads them on first run")
    ap.add_argument("--skip-pyinstaller", action="store_true")
    ap.add_argument("--installer", action="store_true", help="also compile the Inno Setup installer")
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    from version import VERSION

    if not a.skip_pyinstaller:
        subprocess.check_call([sys.executable, "-m", "PyInstaller", str(ROOT / "packaging" / "dictation.spec"),
                               "--noconfirm", "--distpath", str(DIST.parent),
                               "--workpath", str(ROOT / "build" / "work")])

    for d in CUDA_DLLS:
        shutil.copy2(cuda_bin() / d, DIST / "_internal" / "ctranslate2" / d)
    for f in DATA:
        shutil.copy2(ROOT / f, DIST / f)
    shutil.copy2(ROOT / "packaging" / "OpenCL.dll", DIST / "_internal" / "OpenCL.dll")

    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    cfg.update({
        "model_size": "models/whisper-large-v3-turbo-ct2-int8",
        "hebrew_model": "models/ivrit-whisper-large-v3-turbo-ct2-int8",
        "backend": "auto",  # NVIDIA (CTranslate2) if present, else an Intel GPU (OpenVINO)
        "ov_device": "auto",
        "ov_model": "models/whisper-large-v3-turbo-ov-int8",
        "ov_hebrew_model": "models/ivrit-whisper-large-v3-turbo-ov-int8",
        "performance_mode": "auto",
        "device": "cuda",
        "compute_type": "auto",  # best the GPU supports: int8_float16 on RTX/GTX 16xx, int8 on GTX 10xx
        "keep_recordings": 0,
        "force_language": None,
    })
    (DIST / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    if a.with_models:
        for name in MODELS:
            dst = DIST / "models" / name
            if not (dst / "model.bin").exists():
                shutil.copytree(MODELS_SRC / name, dst, dirs_exist_ok=True)
            (dst / ".complete").write_text("bundled", encoding="utf-8")
    elif (DIST / "models").exists():
        shutil.rmtree(DIST / "models")
    shutil.copy2(ROOT / "packaging" / "LICENSES.txt", DIST / "LICENSES.txt")

    size = sum(p.stat().st_size for p in DIST.rglob("*") if p.is_file())
    print(f"package ready: {DIST}  v{VERSION}  ({size / 2**30:.2f} GB)")

    if a.installer:
        iscc = Path(os.environ["LOCALAPPDATA"]) / "Programs" / "Inno Setup 6" / "ISCC.exe"
        subprocess.check_call([str(iscc), "/Q", f"/DAppVersion={VERSION}",
                               str(ROOT / "packaging" / "installer.iss")])
        for p in sorted((ROOT / "build" / "installer").glob(f"*{VERSION}*.exe")):
            print(f"installer: {p}  ({p.stat().st_size / 2**20:.0f} MB)")


if __name__ == "__main__":
    main()
