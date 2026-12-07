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


def _norm_words(text: str) -> list[str]:
    import unicodedata
    s = unicodedata.normalize("NFKC", text).lower()
    s = "".join(" " if unicodedata.category(ch).startswith(("P", "S")) else ch for ch in s)
    return s.split()


def looping(text: str) -> bool:
    """The decoder got stuck: one word or a short phrase repeated over and over."""
    w = _norm_words(text)
    if len(w) < 8:
        return False
    run = best = 1
    for a, b in zip(w, w[1:]):
        run = run + 1 if a == b else 1
        best = max(best, run)
    if best >= 5:
        return True
    for n in (2, 3, 4):  # repeated n-grams
        grams = [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]
        if grams and max(grams.count(g) for g in set(grams)) >= 5:
            return True
    return False


class Transcriber:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        backend, device = cfg.get("_backend"), cfg.get("_device")
        if not backend:
            from engine import select
            backend, device, _ = select(cfg)
        self.backend = backend or "ctranslate2"
        if self.backend == "openvino":
            device = device or "GPU"
            compute = "openvino"
            base_key, he_key = "ov_model", "ov_hebrew_model"
        else:
            device = device or cfg.get("device", "cuda")
            compute = self.pick_compute(cfg.get("compute_type", "float16"), device)
            base_key, he_key = "model_size", "hebrew_model"
        self.device = device
        self.light = False   # light load level (slow GPU): see _self_check and LiveSession
        self.lid_sec = 0.0   # measured language-detection time (OpenVINO)
        self.languages = cfg.get("languages", ["ru", "en", "he"])
        self.prompts = cfg.get("prompts", {})
        self.min_speech_sec = float(cfg.get("min_speech_sec", 0.3))
        self.beam_size = int(cfg.get("beam_size", 5))

        t0 = time.perf_counter()
        log.info("Loading base model %s on %s (%s)...", cfg.get(base_key), device, compute)
        self.base = self._load(resolve(cfg.get(base_key, "large-v3-turbo")), device, compute)

        self.hebrew = None
        he_path = resolve(cfg.get(he_key))
        if "he" in self.languages and he_path and os.path.isdir(he_path):
            he_compute = compute if self.backend == "openvino" else self.hebrew_compute(compute, device)
            log.info("Loading Hebrew model %s (%s)...", he_path, he_compute)
            self.hebrew = self._load(he_path, device, he_compute)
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
    def _load(self, name, device, compute):
        """Cache first: no network round-trip at boot; download only if not cached yet."""
        if self.backend == "openvino":
            # LID probabilities are computed on the CPU in float64 (ov_whisper.detect_language),
            # so the Hebrew detector needs no special precision here.
            from ov_whisper import OVWhisperModel
            return OVWhisperModel(name, device)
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

    @classmethod
    def hebrew_compute(cls, compute: str, device: str) -> str:
        """The Hebrew model keeps int8 weights but runs float32 activations: its language
        probabilities for non-Hebrew are ~1e-7..1e-9, which float16 rounds to zero, and
        those tiny numbers are what tells short Hebrew from Russian (see hebrew_score).
        Same VRAM; Hebrew decoding is ~70-100 ms slower on an RTX 3080."""
        if compute in ("int8_float16", "float16", "int8_bfloat16", "bfloat16"):
            return cls.pick_compute("int8_float32", device)
        return compute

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
        self.base.detect_language(audio=dummy)  # OpenVINO: compiles the LID encoder/decoder
        if self.backend == "openvino":
            self._self_check()
        if self.hebrew is not None and not self.light:
            self.hebrew.detect_language(audio=dummy)  # the Hebrew detector's LID (OpenVINO: compiled here)
        StreamingVAD().feed(dummy, final=True)

    # ------------------------------------------------------------------ OpenVINO self-check
    # Every job while speaking is a language detection or a decode; on a slow GPU each costs
    # 1.3-2.7 s (Core Ultra 255U, Iris Xe) against 0.1-0.3 s on Arc / NVIDIA. So the measured
    # LID time switches a whole set of live features.
    LIGHT_LID_SEC = 0.3

    def _self_check(self):
        caps = []
        try:
            import openvino as ov
            caps = [str(c) for c in ov.Core().get_property(self.device, "OPTIMIZATION_CAPABILITIES")]
        except Exception:
            log.exception("cannot read the capabilities of %s", self.device)
        # Beam search in fp16 on GPUs without XMX matrix engines loops on ~half the phrases
        # (Core Ultra 255U, Iris Xe); greedy decoding does not. Arc / Core Ultra H keep beam 5.
        xmx = "GPU_HW_MATMUL" in caps
        if self.device.startswith("GPU") and not xmx and self.beam_size > 1:
            self.beam_size = 1
        dummy = np.zeros(SR * 5, dtype=np.float32)
        times = []
        for _ in range(2):
            t = time.perf_counter()
            self.base.detect_language(audio=dummy)
            times.append(time.perf_counter() - t)
        self.lid_sec = min(times)
        mode = self.cfg.get("performance_mode", "auto")
        self.light = mode == "light" or (mode != "full" and self.lid_sec > self.LIGHT_LID_SEC)
        log.info("OpenVINO self-check on %s: capabilities %s, LID %.0f ms -> beam %d, %s mode",
                 self.device, caps, self.lid_sec * 1e3, self.beam_size, "light" if self.light else "full")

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
        probs = self._base_lid(speech[: SR * 30])
        allowed = [(l, p) for l, p in probs if l in self.languages]
        total = sum(p for _, p in allowed) or 1.0
        lang, p = max(allowed, key=lambda x: x[1])
        return lang, p / total, p

    @staticmethod
    def _audio_key(x: np.ndarray):
        return len(x), float(x[::397].sum()), float(x[-64:].sum()) if len(x) else 0.0

    def _base_lid(self, x: np.ndarray):
        """Base-model language probabilities; the last result is kept, so the Hebrew check
        right after a language detection on the same audio costs one pass, not two."""
        key = self._audio_key(x)
        last = getattr(self, "_lid_cache", None)
        if last and last[0] == key:
            return last[1]
        with self.gpu_lock:
            _, _, probs = self.base.detect_language(audio=x)
        self._lid_cache = (key, probs)
        return probs

    @staticmethod
    def lid_confident(p_norm: float, p_raw: float) -> bool:
        return p_norm >= 0.75 and p_raw >= 0.3

    # ------------------------------------------------------------------ short Hebrew
    # Whisper's language detection misses short Hebrew: on 1.5-3 s of speech it says "ru"
    # or "en" for ~80% of Hebrew phrases (turbo, large-v3 and small alike). The ivrit-ai
    # model always answers "he", but HOW sure it is differs: on Hebrew the other languages
    # get ~1e-8..1e-9, on Russian/English ~1e-7. That, together with the base model's
    # Hebrew-vs-rest ratio, is a logistic score: Hebrew when -f_iv + 0.25*f_tu > 7.2.
    # Set on bench/clips cut into 1.5-3 s windows: 29 of 44 Hebrew windows found (Whisper
    # alone: 9), 0 of 127 RU/EN taken. To be re-fitted on real recordings.
    HE_CHECK_MAX_SEC = 6.0     # longer speech: Whisper's own detection is reliable enough
    HE_SCORE_MIN = 0.5
    HE_W = {"iv": -4.0, "tu": 1.0, "bias": -28.8}   # see hebrew_score
    # The ivrit-ai pass costs ~0.25-0.3 s of GPU; skip it when the base model already puts
    # Hebrew far behind (f_tu below this). On bench windows -4.5 skips 35% of Russian and all
    # English; -3.5 was too strict for Russian-accented Hebrew (real stretches at -3.7).
    HE_GATE_TU = -4.5

    HE_CHECK_SEG_MAX_SEC = 12.0  # language segments (cut at pauses) can run long without pauses

    def hebrew_check_wanted(self, lang: str, speech_sec: float, max_sec: float | None = None) -> bool:
        return (lang != "he" and self.hebrew is not None and "he" in self.languages and not self.light
                and 0 < speech_sec <= (max_sec or self.HE_CHECK_MAX_SEC) and not self.cfg.get("force_language"))

    def hebrew_features(self, speech: np.ndarray, gate: bool = False) -> tuple[float | None, float]:
        """(f_iv, f_tu): log10 of non-Hebrew/Hebrew by the ivrit-ai model (float32 needed)
        and log10 of Hebrew/non-Hebrew by the base model, over the allowed languages.
        gate: f_iv is None (ivrit-ai pass skipped) when f_tu is below HE_GATE_TU."""
        x = speech[: SR * 30]
        others = [l for l in self.languages if l != "he"]
        tu = dict(self._base_lid(x))
        f_tu = float(np.log10(max(tu.get("he", 0.0), 6e-8) / max(sum(tu.get(l, 0.0) for l in others), 6e-8)))
        if gate and f_tu < self.HE_GATE_TU:
            return None, f_tu
        return self.hebrew_iv(x), f_tu

    def hebrew_iv(self, speech: np.ndarray) -> float:
        """f_iv alone (one ivrit-ai LID pass): lower = more Hebrew."""
        others = [l for l in self.languages if l != "he"]
        with self.gpu_lock:
            _, _, piv = self.hebrew.detect_language(audio=speech[: SR * 30])
        iv = dict(piv)
        return float(np.log10(max(sum(iv.get(l, 0.0) for l in others), 1e-12) / max(iv.get("he", 0.0), 1e-12)))

    def hebrew_score(self, speech: np.ndarray) -> float:
        """Probability that this (short) speech is Hebrew although the base model said otherwise."""
        f_iv, f_tu = self.hebrew_features(speech, gate=True)
        if f_iv is None:
            log.info("hebrew check: tu=%.2f -> skipped", f_tu)
            return 0.0
        z = self.HE_W["bias"] + self.HE_W["iv"] * f_iv + self.HE_W["tu"] * f_tu
        p = float(1 / (1 + np.exp(-z)))
        log.info("hebrew check: iv=%.2f tu=%.2f -> %.2f", f_iv, f_tu, p)
        return p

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
            if self.hebrew_check_wanted(lang, speech_sec):
                score = self.hebrew_score(speech)
                if score >= self.HE_SCORE_MIN:
                    lang, p, src = "he", score, "final>hecheck"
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
        if self.backend == "openvino" and self.beam_size > 1 and looping(text):
            # OpenVINO has no temperature fallback; beam search in fp16 on GPUs without XMX
            # (Iris Xe, Core Ultra U) sometimes gets stuck repeating a phrase. beam 1 does not.
            beams, self.beam_size = self.beam_size, 1
            try:
                retry = run(no_ts)
            finally:
                self.beam_size = beams
            log.info("looping text with beam %d - retried with beam 1: %r -> %r", beams, text[:60], retry[:60])
            if not looping(retry):
                text = retry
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
