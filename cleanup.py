"""Removal of Whisper "hallucinations": subtitle credits, YouTube outros, junk.

Patterns live in hallucinations.txt (editable without touching code):
  [strong]  - never real dictation; removed wherever they appear as a sentence.
  [weak]    - can be real speech ("Спасибо", "Thank you"); dropped only when they are
              the WHOLE output and there was very little speech.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

log = logging.getLogger(__name__)

# VAD pads speech by 0.25 s on each side, so a real short "Спасибо" measures ~1 s;
# noise blips that slip past VAD are ~0.5 s.
WEAK_MAX_SPEECH_SEC = 0.8
_SENT_SPLIT = re.compile(r"(?<=[.!?…])\s+")
_EDGE = " \t\n.,!?…:;-–—\"'«»()[]"


def _norm(s: str) -> str:
    return s.strip(_EDGE).lower().replace("ё", "е")


class HallucinationFilter:
    def __init__(self, path: Path):
        self.strong: list[re.Pattern] = []
        self.weak: list[re.Pattern] = []
        self.path = path
        self.load()

    def load(self):
        self.strong, self.weak = [], []
        if not self.path.exists():
            log.warning("hallucination list %s not found", self.path)
            return
        bucket = self.strong
        for raw in self.path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line == "[strong]":
                bucket = self.strong
                continue
            if line == "[weak]":
                bucket = self.weak
                continue
            try:
                bucket.append(re.compile(line, re.IGNORECASE))
            except re.error as e:
                log.error("bad pattern %r in %s: %s", line, self.path.name, e)

    def _is_strong(self, sentence: str) -> bool:
        n = _norm(sentence)
        return bool(n) and any(p.fullmatch(n) for p in self.strong)

    def clean(self, text: str, speech_sec: float) -> tuple[str, list[str]]:
        """Returns (clean_text, removed_fragments)."""
        removed: list[str] = []
        text = re.sub(r"\s{2,}", " ", _TAGS.sub(" ", text))

        kept = []
        for sent in _SENT_SPLIT.split(text.strip()):
            if self._is_strong(sent) or self._is_strong(collapse_repeats(sent)):
                removed.append(sent)
            else:
                kept.append(sent)
        text = collapse_repeats(" ".join(kept).strip())

        n = _norm(text)
        if n and speech_sec < WEAK_MAX_SPEECH_SEC and any(p.fullmatch(n) for p in self.weak):
            removed.append(text)
            text = ""

        # Leftover that is only punctuation / dots.
        if not text.strip(_EDGE):
            text = ""
        if removed:
            log.info("cleanup removed: %s", removed)
        return text, removed


_TAGS = re.compile(
    r"[\[(](?:музыка|аплодисменты|смех|[а-яё ]*музыка|blank_audio|music|applause|laughter|silence|upbeat music|[a-z ]*music)[\])]",
    re.IGNORECASE,
)

_REPEAT = re.compile(r"\b(\w+(?:\s+\w+){0,2})(?:[\s,.!?…-]+\1\b){3,}", re.IGNORECASE)


def collapse_repeats(text: str) -> str:
    """'да да да да да' -> 'да'; also 2-3 word phrases repeated 4+ times."""
    return _REPEAT.sub(r"\1", text)
