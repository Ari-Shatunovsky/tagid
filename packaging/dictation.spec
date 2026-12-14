# PyInstaller spec: two exes sharing one _internal folder (onedir; PySide6 is LGPL -> no onefile).
#   venv\Scripts\python.exe packaging\build.py
import os
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, get_package_paths

ROOT = os.path.dirname(SPECPATH)

# OpenVINO (Intel GPU path, engine.py): only what the GPU plugin and GenAI Whisper need, in the
# wheel layout (openvino/__init__ wants openvino/libs; GenAI finds openvino_tokenizers.dll relative
# to its own dll; openvino_genai.dll links the GGUF frontend). Left out: NPU (~110 MB), the
# ONNX/TF/PyTorch/Paddle/JAX frontends, .lib.
OV_LIBS = ["openvino.dll", "openvino_intel_gpu_plugin.dll", "openvino_intel_cpu_plugin.dll",
           "openvino_ir_frontend.dll", "openvino_gguf_frontend.dll", "openvino_auto_plugin.dll", "openvino_auto_batch_plugin.dll",
           "openvino_hetero_plugin.dll", "tbb12.dll", "tbbbind_2_5.dll", "tbbmalloc.dll",
           "tbbmalloc_proxy.dll"]
OV_DROP = ("npu", "onnx_frontend", "tensorflow", "paddle", "pytorch", "jax_frontend")
ov_dir = get_package_paths("openvino")[1]
genai_dir = get_package_paths("openvino_genai")[1]
tok_dir = get_package_paths("openvino_tokenizers")[1]
ov_bins = [(os.path.join(ov_dir, "libs", f), "openvino/libs") for f in OV_LIBS]
ov_bins += [(os.path.join(genai_dir, "openvino_genai.dll"), "openvino_genai"),
            (os.path.join(tok_dir, "lib", "openvino_tokenizers.dll"), "openvino_tokenizers/lib")]
ov_datas = [(os.path.join(ov_dir, "libs", "cache.json"), "openvino/libs")]  # GPU kernel tuning cache

app = Analysis(
    [os.path.join(ROOT, "app_entry.py")],
    pathex=[ROOT],
    binaries=collect_dynamic_libs("ctranslate2") + ov_bins,
    datas=collect_data_files("faster_whisper") + ov_datas,  # Silero VAD onnx
    hiddenimports=["main", "launcher", "transcriber", "live", "vad_stream", "cleanup", "models",
                   "onboarding", "instance", "updates", "feedback", "usage", "version", "sysinfo",
                   "engine", "ov_whisper", "ov_mel", "openvino", "openvino_genai",
                   "openvino_tokenizers"],  # GenAI imports it for the extension dll path
    excludes=["tkinter", "torch", "matplotlib", "IPython", "pytest", "wcpp",
              "openvino.frontend.onnx", "openvino.frontend.tensorflow", "openvino.frontend.paddle",
              "openvino.frontend.pytorch", "openvino.frontend.jax", "openvino.tools"],
)
app.binaries = [b for b in app.binaries
                if not (b[0].lower().startswith("openvino") and any(k in b[0].lower() for k in OV_DROP))]
hk = Analysis([os.path.join(ROOT, "hotkey_entry.py")], pathex=[ROOT], excludes=["tkinter", "numpy"])

app_exe = EXE(PYZ(app.pure), app.scripts, [], exclude_binaries=True, name="Tagid",
              console=False, upx=False)
hk_exe = EXE(PYZ(hk.pure), hk.scripts, [], exclude_binaries=True, name="TagidHotkey",
             console=True, upx=False)
coll = COLLECT(app_exe, app.binaries, app.datas, hk_exe, hk.binaries, hk.datas,
               name="Tagid", upx=False)
