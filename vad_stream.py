"""Incremental Silero VAD: probabilities are computed while the user is still speaking,
so at key release only the last fraction of a second is left to process.

Uses the same ONNX model and the same post-processing as faster_whisper.vad
(get_speech_timestamps); results are identical to running it on the whole clip.
"""
from __future__ import annotations

import threading

import numpy as np
from faster_whisper.vad import VadOptions, get_vad_model

WIN = 512
CTX = 64
SR = 16000


class StreamingVAD:
    def __init__(self):
        self.model = get_vad_model()  # shared, cached ONNX session
        self.h = np.zeros((1, 1, 128), dtype="float32")
        self.c = np.zeros((1, 1, 128), dtype="float32")
        self.context = np.zeros(CTX, dtype="float32")
        self.pending = np.zeros(0, dtype="float32")
        self.probs: list[np.ndarray] = []
        self.n_samples = 0  # total samples fed
        self.lock = threading.Lock()

    def feed(self, audio: np.ndarray, final: bool = False):
        with self.lock:
            self.n_samples += len(audio)
            buf = np.concatenate([self.pending, audio.astype("float32", copy=False)])
            if final and len(buf) % WIN:
                buf = np.pad(buf, (0, WIN - len(buf) % WIN))
            n = (len(buf) // WIN) * WIN
            self.pending = buf[n:]
            if n == 0:
                return
            rows = buf[:n].reshape(-1, WIN)
            ctx = np.vstack([self.context[None, :], rows[:-1, -CTX:]])
            batch = np.concatenate([ctx, rows], axis=1)
            out, self.h, self.c = self.model.session.run(
                None, {"input": batch, "h": self.h, "c": self.c}
            )
            self.context = rows[-1, -CTX:].copy()
            self.probs.append(np.asarray(out).reshape(-1))

    def speech_probs(self) -> np.ndarray:
        with self.lock:
            return np.concatenate(self.probs) if self.probs else np.zeros(0, dtype="float32")


def chunks_from_probs(speech_probs: np.ndarray, audio_length_samples: int, opts: VadOptions,
                      sampling_rate: int = SR) -> list[dict]:
    """Post-processing copied from faster_whisper.vad.get_speech_timestamps (v1.2.1)."""
    threshold = opts.threshold
    neg_threshold = opts.neg_threshold
    window_size_samples = WIN
    min_speech_samples = sampling_rate * opts.min_speech_duration_ms / 1000
    speech_pad_samples = sampling_rate * opts.speech_pad_ms / 1000
    max_speech_samples = (
        sampling_rate * opts.max_speech_duration_s - window_size_samples - 2 * speech_pad_samples
    )
    min_silence_samples = sampling_rate * opts.min_silence_duration_ms / 1000
    min_silence_samples_at_max_speech = sampling_rate * 98 / 1000

    triggered = False
    speeches = []
    current_speech = {}
    if neg_threshold is None:
        neg_threshold = max(threshold - 0.15, 0.01)
    temp_end = 0
    prev_end = next_start = 0

    for i, speech_prob in enumerate(speech_probs):
        if (speech_prob >= threshold) and temp_end:
            temp_end = 0
            if next_start < prev_end:
                next_start = window_size_samples * i
        if (speech_prob >= threshold) and not triggered:
            triggered = True
            current_speech["start"] = window_size_samples * i
            continue
        if triggered and (window_size_samples * i) - current_speech["start"] > max_speech_samples:
            if prev_end:
                current_speech["end"] = prev_end
                speeches.append(current_speech)
                current_speech = {}
                if next_start < prev_end:
                    triggered = False
                else:
                    current_speech["start"] = next_start
                prev_end = next_start = temp_end = 0
            else:
                current_speech["end"] = window_size_samples * i
                speeches.append(current_speech)
                current_speech = {}
                prev_end = next_start = temp_end = 0
                triggered = False
                continue
        if (speech_prob < neg_threshold) and triggered:
            if not temp_end:
                temp_end = window_size_samples * i
            if (window_size_samples * i) - temp_end > min_silence_samples_at_max_speech:
                prev_end = temp_end
            if (window_size_samples * i) - temp_end < min_silence_samples:
                continue
            current_speech["end"] = temp_end
            if (current_speech["end"] - current_speech["start"]) > min_speech_samples:
                speeches.append(current_speech)
            current_speech = {}
            prev_end = next_start = temp_end = 0
            triggered = False
            continue

    if current_speech and (audio_length_samples - current_speech["start"]) > min_speech_samples:
        current_speech["end"] = audio_length_samples
        speeches.append(current_speech)

    for i, speech in enumerate(speeches):
        if i == 0:
            speech["start"] = int(max(0, speech["start"] - speech_pad_samples))
        if i != len(speeches) - 1:
            silence_duration = speeches[i + 1]["start"] - speech["end"]
            if silence_duration < 2 * speech_pad_samples:
                speech["end"] += int(silence_duration // 2)
                speeches[i + 1]["start"] = int(max(0, speeches[i + 1]["start"] - silence_duration // 2))
            else:
                speech["end"] = int(min(audio_length_samples, speech["end"] + speech_pad_samples))
                speeches[i + 1]["start"] = int(max(0, speeches[i + 1]["start"] - speech_pad_samples))
        else:
            speech["end"] = int(min(audio_length_samples, speech["end"] + speech_pad_samples))
    return speeches


def join_chunks(audio: np.ndarray, chunks: list[dict], gap_sec: float = 0.15) -> np.ndarray:
    if not chunks:
        return audio[:0]
    gap = np.zeros(int(gap_sec * SR), dtype=np.float32)
    parts = []
    for ch in chunks:
        parts.append(audio[ch["start"]:ch["end"]])
        parts.append(gap)
    return np.concatenate(parts[:-1])
