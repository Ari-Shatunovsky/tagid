"""Speech -> text: VAD gate, language routing (RU/EN -> base turbo, HE -> ivrit-ai), cleanup.

Final pass decoding is the same as before v2 (turbo, beam 5), so quality/latency of the
final text does not regress; v2 only adds work that is either cheap or done while the user
is still speaking (LiveSession: streaming VAD + early language detection).
"""
from __future__ import annotations

import logging
import os
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from faster_whisper import WhisperModel
from faster_whisper.vad import VadOptions

from cleanup import HallucinationFilter
from vad_stream import StreamingVAD, chunks_from_probs, join_chunks

log = logging.getLogger(__name__)
SR = 16000
from paths import ROOT, resolve


@dataclass
class Result:
    text: str
    language: str = ""
    lang_prob: float = 0.0
    speech_sec: float = 0.0
    dropped: str = ""  # why nothing was produced, if so
    removed: list = field(default_factory=list)
    timings: dict = field(default_factory=dict)
    lid_source: str = ""  # forced / early / final


class Transcriber:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        device = cfg.get("device", "cuda")
        compute = self.pick_compute(cfg.get("compute_type", "float16"), device)
        self.languages = cfg.get("languages", ["ru", "en", "he"])
        self.prompts = cfg.get("prompts", {})
        self.min_speech_sec = float(cfg.get("min_speech_sec", 0.3))
        self.beam_size = int(cfg.get("beam_size", 5))

        t0 = time.perf_counter()
        log.info("Loading base model %s on %s (%s)...", cfg.get("model_size"), device, compute)
        self.base = self._load(resolve(cfg.get("model_size", "large-v3-turbo")), device, compute)

        self.hebrew = None
        he_path = resolve(cfg.get("hebrew_model"))
        if "he" in self.languages and he_path and os.path.isdir(he_path):
            log.info("Loading Hebrew model %s...", he_path)
            self.hebrew = self._load(he_path, device, compute)
        elif "he" in self.languages:
            log.warning("Hebrew model not found at %r - Hebrew goes to the base model", he_path)
        log.info("Models loaded in %.1f s", time.perf_counter() - t0)

        self.gpu_lock = threading.Lock()  # one GPU job at a time (drafts, LID, final)
        self.glossary = self._load_glossary()
        self.filter = HallucinationFilter(ROOT / "hallucinations.txt")
        self.vad_opts = VadOptions(
            threshold=float(cfg.get("vad_threshold", 0.5)),
            min_speech_duration_ms=120,
            min_silence_duration_ms=int(cfg.get("vad_max_pause_ms", 1000)),
            speech_pad_ms=250,
        )
        self._warmup()

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _load(name, device, compute):
        """Cache first: no network round-trip at boot; download only if not cached yet."""
        try:
            return WhisperModel(name, device=device, compute_type=compute, local_files_only=True)
        except Exception:
            log.info("%s not in local cache - downloading", name)
            return WhisperModel(name, device=device, compute_type=compute)

    # Fastest first. int8_float16 / float16 need compute capability 7.0+ (RTX, GTX 16xx);
    # plain int8 runs on Pascal (GTX 10xx, 6.1); float32 as the last resort.
    COMPUTE_ORDER = ["int8_float16", "float16", "int8", "int8_float32", "float32"]

    @classmethod
    def pick_compute(cls, wanted: str, device: str, supported: set | None = None) -> str:
        """compute_type from config ('auto' = best available) -> one this GPU/CPU supports."""
        if supported is None:
            try:
                import ctranslate2
                supported = set(ctranslate2.get_supported_compute_types(device))
            except Exception:
                log.exception("cannot query supported compute types")
                return "float32" if wanted == "auto" else wanted
        if wanted != "auto" and wanted in supported:
            return wanted
        order = cls.COMPUTE_ORDER
        if wanted in order:  # fall back to the next lighter-or-equal option first
            order = order[order.index(wanted):] + order[:order.index(wanted)]
        got = next((c for c in order if c in supported), "float32")
        if wanted != "auto":
            log.warning("compute_type %s is not supported on %s - using %s", wanted, device, got)
        return got

    def _load_glossary(self) -> str:
        p = ROOT / "glossary.txt"
        if not p.exists():
            return ""
        words = []
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                words.append(line)
        return ", ".join(words)

    def _warmup(self):
        dummy = np.zeros(SR, dtype=np.float32)
        for m in filter(None, (self.base, self.hebrew)):
            list(m.transcribe(dummy, language="en", beam_size=1)[0])
        self.base.detect_language(audio=dummy)
        StreamingVAD().feed(dummy, final=True)

    def vad(self, audio: np.ndarray) -> tuple[np.ndarray, float]:
        """Offline VAD for a whole clip. Pauses longer than vad_max_pause_ms are cut out.
        Returns (speech_audio, speech_seconds)."""
        if len(audio) < SR // 10:
            return audio[:0], 0.0
        v = StreamingVAD()
        v.feed(audio, final=True)
        speech = join_chunks(audio, chunks_from_probs(v.speech_probs(), len(audio), self.vad_opts))
        return speech, len(speech) / SR

    def detect_language(self, speech: np.ndarray) -> tuple[str, float, float]:
        """Language among the allowed ones only -> (lang, prob_among_allowed, raw_prob).
        Uses the base model (ivrit-ai's language detection is broken by its fine-tuning).
        Whisper's encoder always sees a 30 s window, so passing more audio costs nothing."""
        with self.gpu_lock:
            _, _, probs = self.base.detect_language(audio=speech[: SR * 30])
        allowed = [(l, p) for l, p in probs if l in self.languages]
        total = sum(p for _, p in allowed) or 1.0
        lang, p = max(allowed, key=lambda x: x[1])
        return lang, p / total, p

    @staticmethod
    def lid_confident(p_norm: float, p_raw: float) -> bool:
        return p_norm >= 0.75 and p_raw >= 0.3

    # ------------------------------------------------------------------ main
    def transcribe(self, audio: np.ndarray) -> Result:
        """Offline path (whole clip at once): VAD -> language -> ASR -> cleanup."""
        t = {}
        t0 = time.perf_counter()
        speech, speech_sec = self.vad(audio)
        t["vad"] = time.perf_counter() - t0
        if speech_sec < self.min_speech_sec:
            return Result("", speech_sec=speech_sec, dropped="no speech", timings=t)
        t1 = time.perf_counter()
        forced = self.cfg.get("force_language")
        if forced:
            lang, p, src = forced, 1.0, "forced"
        else:
            lang, p, _ = self.detect_language(speech)
            src = "final"
        t["lid"] = time.perf_counter() - t1
        return self.transcribe_speech(speech, speech_sec, lang, p, src, t, t0)

    def sparse(self, text: str, speech_sec: float, lang: str) -> bool:
        """Far too few letters for this much speech: Whisper (without timestamps) likely
        returned only one of two phrases."""
        return 4.0 <= speech_sec <= 28 and len(text) < self.sparse_cps(lang) * speech_sec

    def decode(self, speech: np.ndarray, lang: str, check: bool = True, first: str | None = None) -> str:
        """One ASR pass with the model for this language. Same settings for live drafts and
        the final text, so a draft over the full speech can be used as the final.
        check: retry with timestamps if the text is sparse (live drafts skip it; the draft
        is checked when it becomes the final). first: a result of the plain pass already at hand."""
        model = self.hebrew if (lang == "he" and self.hebrew is not None) else self.base
        prompt = self.prompts.get(lang) or None
        hotwords = self.glossary if (self.glossary and lang != "he") else None
        speech_sec = len(speech) / SR

        def run(no_ts):
            with self.gpu_lock:
                segments, _ = model.transcribe(
                    speech,
                    language=lang,
                    beam_size=self.beam_size,
                    initial_prompt=prompt,
                    hotwords=hotwords,
                    condition_on_previous_text=False,
                    no_speech_threshold=0.6,
                    log_prob_threshold=-1.0,
                    compression_ratio_threshold=2.4,
                    without_timestamps=no_ts,
                    vad_filter=False,
                )
                return " ".join(s.text.strip() for s in segments).strip()

        no_ts = speech_sec <= 28
        text = first if first is not None else run(no_ts)
        # Without timestamps Whisper sometimes returns only one of two phrases in a clip.
        if check and no_ts and self.sparse(text, speech_sec, lang):
            retry = run(False)
            log.info("sparse text (%.1f chars/s on %.1f s) - retried with timestamps: %d -> %d chars",
                     len(text) / speech_sec, speech_sec, len(text), len(retry))
            if len(retry) > len(text) * 1.2:
                text = retry
        return text

    @staticmethod
    def sparse_cps(lang: str) -> float:
        """Below this many characters per second of speech, part of the speech was likely
        skipped. Normal dictation: RU/EN 6.5-15, HE 4.4-7 (no vowels in writing)."""
        return 3.0 if lang == "he" else 4.5

    def transcribe_speech(self, speech, speech_sec, lang, lang_p, lid_source, t, t0, raw=None) -> Result:
        t2 = time.perf_counter()
        if raw is None:
            raw = self.decode(speech, lang)
        t["asr"] = time.perf_counter() - t2

        text, removed = self.filter.clean(raw, speech_sec)
        t["total"] = time.perf_counter() - t0
        res = Result(text, lang, lang_p, speech_sec, "" if text else "filtered", removed, t, lid_source)
        log.info(
            "lang=%s(%.2f,%s) speech=%.1fs vad=%.0fms lid=%.0fms asr=%.0fms total=%.0fms | %s",
            lang, lang_p, lid_source, speech_sec, t.get("vad", 0) * 1e3, t.get("lid", 0) * 1e3,
            t["asr"] * 1e3, t["total"] * 1e3, text,
        )
        return res
