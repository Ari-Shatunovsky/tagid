"""Which inference engine runs the speech models.

  ctranslate2 - faster-whisper / CTranslate2 on an NVIDIA GPU (CUDA). The main path.
  openvino    - OpenVINO GenAI on an Intel GPU (Arc, Core Ultra, Iris Xe). See ov_whisper.py.

config.json: "backend": "auto" (NVIDIA if present, else an Intel GPU) | "ctranslate2" | "openvino";
"ov_device": "auto" (the first Intel GPU) or an OpenVINO device name such as "GPU.0".
"""
from __future__ import annotations

import ctypes
import logging

from paths import ROOT

log = logging.getLogger(__name__)

_opencl = None


def preload_opencl() -> str:
    """Load our own 64-bit Khronos OpenCL.dll by full path before OpenVINO does: a broken or
    32-bit System32\\OpenCL.dll (seen on volunteers' machines) otherwise hides every GPU. Once a
    module named OpenCL.dll is in the process, the GPU plugin's load by name gets this one."""
    global _opencl
    if _opencl is not None:
        return _opencl[0]
    for p in (ROOT / "OpenCL.dll", ROOT / "_internal" / "OpenCL.dll"):
        if p.exists():
            try:
                _opencl = (str(p), ctypes.WinDLL(str(p)))
                return str(p)
            except OSError as e:
                log.warning("own OpenCL.dll did not load (%s): %s", p, e)
    _opencl = ("", None)
    return ""


def cuda_present() -> bool:
    try:
        import ctranslate2
        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        log.exception("CUDA check failed")
        return False


def openvino_gpus() -> list[tuple[str, str]]:
    """[(OpenVINO device, full name)] of the GPUs OpenVINO sees."""
    try:
        preload_opencl()
        import openvino as ov
        core = ov.Core()
        out = []
        for d in core.available_devices:
            if d.startswith("GPU"):
                try:
                    out.append((d, str(core.get_property(d, "FULL_DEVICE_NAME"))))
                except Exception:
                    out.append((d, d))
        return out
    except Exception:
        log.exception("OpenVINO device check failed")
        return []


def intel_gpu() -> tuple[str, str] | None:
    return next(((d, n) for d, n in openvino_gpus() if "intel" in n.lower()), None)


def select(cfg: dict) -> tuple[str | None, str | None, str]:
    """-> (backend, device, description). backend None: nothing this app can run on."""
    want = cfg.get("backend", "auto")
    if want == "ctranslate2":
        return "ctranslate2", cfg.get("device", "cuda"), "CTranslate2 (config)"
    if want == "openvino":
        dev = cfg.get("ov_device", "auto")
        if dev == "auto":
            g = intel_gpu()
            dev = g[0] if g else "GPU"
        return "openvino", dev, f"OpenVINO {dev} (config)"
    if cuda_present():
        return "ctranslate2", "cuda", "NVIDIA CUDA"
    g = intel_gpu()
    if g:
        return "openvino", g[0], f"OpenVINO {g[0]}: {g[1]}"
    return None, None, "no NVIDIA (CUDA) and no Intel GPU (OpenVINO)"

