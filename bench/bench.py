r"""Latency/quality bench for dictation pipelines.

Usage (from project root, with venv python):
    venv\Scripts\python.exe bench\bench.py legacy
    venv\Scripts\python.exe bench\bench.py legacy new
Runs every clip in bench/clips: 1 warm-up + N timed runs, prints median ms and text.
Results are appended to bench/results.md.
"""
import sys, time, json, statistics, wave, datetime
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
import os
CLIPS = Path(os.environ.get("BENCH_CLIPS", ROOT / "bench" / "clips"))
RUNS = 2


def load_wav(p):
    with wave.open(str(p)) as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return data.astype(np.float32) / 32768.0


def make_pipeline(name):
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    cfg["compute_type"] = os.environ.get("BENCH_COMPUTE", cfg.get("compute_type", "float16"))
    cfg["model_size"] = os.environ.get("BENCH_MODEL", cfg.get("model_size"))
    cfg["hebrew_model"] = os.environ.get("BENCH_HE_MODEL", cfg.get("hebrew_model"))
    if name == "legacy":
        from legacy_transcriber import Transcriber
        t = Transcriber(model_size="large-v3-turbo", device="cuda", compute_type="float16",
                        initial_prompt="Mixed speech in English, Russian (Русский), and Hebrew (עברית).")
        return lambda audio: (t.transcribe(audio), "?")
    if name == "new":
        from transcriber import Transcriber
        t = Transcriber(cfg)
        def run(audio):
            r = t.transcribe(audio)
            return r.text, r.language
        return run
    if name in ("live", "live_pause"):
        # Simulates holding the key: audio is fed 4x faster than real time except the last
        # 3 s before release, which go in real time (that is what the background worker
        # sees just before you let go). Only the time after release is reported.
        #   live       - release right at the end of the clip (mid-speech): worst case
        #   live_pause - you stop talking, ~0.6 s pause, then release: typical case
        from transcriber import Transcriber
        from live import LiveSession
        t = Transcriber(cfg)
        pause = name == "live_pause"
        def run(audio):
            if pause:
                audio = np.concatenate([audio, np.zeros(int(0.6 * 16000), np.float32)])
            s = LiveSession(t)
            rt_from = max(0, len(audio) - 3 * 16000)
            t_next = time.perf_counter()
            for i in range(0, len(audio), 480):
                s.push(audio[i:i + 480])
                t_next += 0.03 if i >= rt_from else 0.0075
                time.sleep(max(0.0, t_next - time.perf_counter()))
            t0 = time.perf_counter()
            r = s.finish()
            return r.text, f"{r.language}/{r.lid_source}", time.perf_counter() - t0
        return run
    raise SystemExit(f"unknown pipeline {name}")


def main():
    names = sys.argv[1:] or ["legacy"]
    clips = sorted(CLIPS.glob("*.wav"))
    out = [f"\n## {datetime.datetime.now():%Y-%m-%d %H:%M} — {' vs '.join(names)}\n"]
    for name in names:
        run = make_pipeline(name)
        out.append(f"\n### {name}\n\n| clip | sec | median ms | lang | text |\n|---|---|---|---|---|")
        totals = []
        for c in clips:
            audio = load_wav(c)
            run(audio)  # warm-up
            times = []
            for _ in range(RUNS):
                t0 = time.perf_counter()
                out_ = run(audio)
                elapsed = time.perf_counter() - t0
                if len(out_) == 3:  # pipeline measured its own post-release time
                    text, lang, elapsed = out_
                else:
                    text, lang = out_
                times.append(elapsed * 1000)
            med = statistics.median(times)
            totals.append(med)
            line = f"| {c.stem} | {len(audio)/16000:.1f} | {med:.0f} | {lang} | {text.replace('|','/')[:None if os.environ.get('BENCH_FULL') else 160]} |"
            print(line, flush=True)
            out.append(line)
        out.append(f"\n**{name}: sum of medians {sum(totals):.0f} ms over {len(clips)} clips**\n")
        print(out[-1], flush=True)
    with open(ROOT / "bench" / "results.md", "a", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
