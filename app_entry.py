"""Entry point of the frozen build (Tagid.exe, windowed).

    Tagid.exe [--delay N]   supervisor (launcher.py): starts itself with --main, restarts on crash
    Tagid.exe --main        the app: tray + overlay + ASR (main.py)
The keyboard hook runs in TagidHotkey.exe (console build of hotkey_proc.py, started hidden).
"""
import sys


def engine_check() -> int:
    """Tagid.exe --engine-check: which engine this PC gets, the GPUs OpenVINO sees and, if the
    OpenVINO models are present, one load + LID + transcription of silence. Writes engine_check.txt
    next to the exe (windowed build: no console). For support on Intel machines."""
    import json
    import time
    import traceback

    from paths import ROOT, resolve
    out = []
    try:
        import engine
        cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
        out.append(f"OpenCL.dll: {engine.preload_opencl() or 'system'}")
        out.append(f"CUDA: {engine.cuda_present()}")
        out.append(f"OpenVINO GPUs: {engine.openvino_gpus()}")
        backend, device, desc = engine.select(cfg)
        out.append(f"engine: {backend} {device} ({desc})")
        model = resolve(cfg.get("ov_model", ""))
        if backend == "openvino" and model and (ROOT / model).exists():
            import numpy as np
            from ov_whisper import OVWhisperModel
            t = time.perf_counter()
            m = OVWhisperModel(str(ROOT / model), device)
            out.append(f"load: {time.perf_counter() - t:.1f} s")
            silence = np.zeros(16000 * 5, dtype=np.float32)
            for i in range(2):
                t = time.perf_counter()
                m.detect_language(silence)
                out.append(f"LID {i + 1}: {time.perf_counter() - t:.2f} s")
            t = time.perf_counter()
            m.transcribe(silence, language="en", beam_size=1)
            out.append(f"transcribe: {time.perf_counter() - t:.2f} s")
    except Exception:
        out.append(traceback.format_exc())
    (ROOT / "engine_check.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    if "--engine-check" in sys.argv:
        sys.exit(engine_check())
    if "--main" in sys.argv:
        sys.argv.remove("--main")
        import main
        sys.exit(main.main())
    import launcher
    launcher.main()
