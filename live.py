"""One push-to-talk recording: background VAD, language detection, live drafts, final text.

While the key is held a background worker
  - keeps a whole-utterance language detection fresh,
  - splits speech at pauses into ~2.5 s segments and detects the language of each one,
    so "Russian ... then Hebrew" in one dictation goes to the right model per part,
  - produces live drafts: full-quality passes, one per language block.
Drafts run every DRAFT_EVERY_SEC during continuous speech and right away on a pause.
If no new speech arrived after the last draft, finish() returns that draft instead of
decoding again, so the text appears almost instantly after a short pause.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass

import numpy as np
from faster_whisper.vad import VadOptions

from transcriber import SR, Result, Transcriber
from vad_stream import StreamingVAD, chunks_from_probs, join_chunks

log = logging.getLogger(__name__)


@dataclass
class Draft:
    raw: str
    lang: str
    speech: np.ndarray
    probs_len: int   # VAD frames processed when the draft input was taken
    full: bool       # covers all speech (not just the tail of a long dictation)


def _words_key(w: str) -> str:
    return w.strip(".,!?…:;\"'«»()-–—").lower().replace("ё", "е")


def local_agreement(prev: list[str], cur: list[str]) -> int:
    """LocalAgreement-2: number of leading words both hypotheses agree on."""
    k = 0
    for a, b in zip(prev, cur):
        if _words_key(a) != _words_key(b):
            break
        k += 1
    return k


def _sec(chunks) -> float:
    return sum(c["end"] - c["start"] for c in chunks) / SR


class LiveSession:
    DRAFT_EVERY_SEC = 1.0
    PAUSE_SEC = 0.35
    MIN_NEW_SPEECH_SEC = 0.3
    MIN_SPEECH_FOR_JOBS = 0.8
    LID_STALE_OK_SEC = 1.5
    LID_SETTLED_SEC = 8.0
    LID_TRUST_SEC = 2.5       # detections on less speech than this are not trusted for the final
    DRAFT_TAIL_SEC = 20.0     # beyond ~28 s of speech, single-language drafts show only the tail
    SEG_MIN_SEC = 2.5         # language segments: at least this much speech, cut at pauses >= 0.3 s
    SEG_TAIL_MERGE_SEC = 1.0  # a shorter trailing piece joins the previous segment
    OPEN_SEG_LID_SEC = 1.5    # the open (last) segment gets a language check every 1.5 s of speech
                              # even without a pause: switching to Hebrew mid-speech would else
                              # wait for a pause, and the RU model shows nothing for Hebrew speech
    MINORITY_MIN_SEC = 1.5    # a language block shorter than this is absorbed by its neighbour
    # At release an unchecked tail this short inherits the language (it would be absorbed by
    # its neighbour anyway). Was 4 s / 8 s: "Russian lead-in, then Hebrew" lost the Hebrew tail.
    TAIL_ASSUME_SEC = 1.5
    FAST_TAIL_MAX_SEC = 1.5   # ...also when the last draft can be reused as is
    LONG_SPEECH_SEC = 26.0    # longer dictations are decoded in pieces cut at pauses...
    PIECE_SEC = 15.0          # ...of about this much speech: closed pieces are decoded while
                              # you speak, so the release only waits for the last one

    def __init__(self, tr: Transcriber, on_update=None, drafts: bool = True):
        self.tr = tr
        self.on_update = on_update
        # Light mode (slow GPU, see Transcriber._self_check): no drafts and no per-segment
        # checks while speaking - only the whole-utterance language, at most every few seconds.
        self.light = bool(getattr(tr, "light", False))
        self.drafts = drafts and not self.light
        self.vad = StreamingVAD()
        self.parts: list[np.ndarray] = []
        self.q: queue.Queue = queue.Queue()
        self.lid = None                         # whole utterance: (lang, p_norm, p_raw, speech_sec_seen)
        self.seg_lid: dict[int, tuple] = {}     # segment start sample -> (lang, p, raw, end_sample)
        self.block_cache: dict[tuple, tuple] = {}  # (start, end, lang) -> (raw text, sparse-checked)
        self.draft: Draft | None = None
        self.mdraft = None                      # multi-language draft: (blocks_key, raws)
        self.he_check = None                    # short-Hebrew check: (speech_sec_seen, score)
        self.splits: set[int] = set()           # extra segment cuts (sample) before Hebrew at a segment end
        self.tail_checked: dict[int, int] = {}  # segment start -> end sample when its tail was checked
        self.cut_starts: set[int] = set()       # starts of the two parts of each such cut
        self.head_checked: dict[int, int] = {}  # segment start -> end sample when its head was checked
        self._finishing = False                 # finish() runs the checks itself (no early exit)
        self._prev_words: list[str] = []
        self._grow = (0.0, 0)                   # (speech sec, text length) when the draft last grew
        self.forced = tr.cfg.get("force_language")
        self.seg_opts = VadOptions(threshold=tr.vad_opts.threshold, min_speech_duration_ms=120,
                                   min_silence_duration_ms=300, speech_pad_ms=120)
        # Long stretches without a real pause are cut again at micro-pauses (>= 60 ms): people
        # switch RU -> HE mid-sentence with hardly a pause, and a segment mixing both is
        # detected as the first language.
        self.micro_opts = VadOptions(threshold=tr.vad_opts.threshold, neg_threshold=tr.vad_opts.threshold,
                                     min_speech_duration_ms=120, min_silence_duration_ms=60, speech_pad_ms=30)
        self.done = threading.Event()
        self.busy = False  # worker is running a GPU job (for tests)
        self.pump = threading.Thread(target=self._pump, daemon=True)
        self.worker = threading.Thread(target=self._work, daemon=True)
        self.pump.start()
        self.worker.start()

    # ------------------------------------------------------------- input
    def push(self, chunk):
        """Called from the audio callback: must stay cheap. None = stop."""
        self.q.put(chunk)

    def cancel(self):
        self.done.set()
        self.q.put(None)

    def _pump(self):
        while True:
            ch = self.q.get()
            if ch is None:
                return
            ch = ch.reshape(-1)
            self.parts.append(ch)
            try:
                self.vad.feed(ch)
            except Exception:
                log.exception("live VAD failed")

    def audio(self) -> np.ndarray:
        parts = list(self.parts)
        return np.concatenate(parts) if parts else np.zeros(0, np.float32)

    def _speech(self, final=False) -> tuple[np.ndarray, int]:
        probs = self.vad.speech_probs()
        audio = self.audio()
        length = len(audio) if final else min(len(audio), len(probs) * 512)
        return join_chunks(audio, chunks_from_probs(probs, length, self.tr.vad_opts)), len(probs)

    def _speech_for_lid(self) -> np.ndarray:
        """Speech so far WITHOUT the pause at the end: trailing silence makes Whisper's
        language detection drift (often to "en")."""
        probs = self.vad.speech_probs()
        idx = np.flatnonzero(probs >= self.tr.vad_opts.threshold)
        if not len(idx):
            return np.zeros(0, np.float32)
        audio = self.audio()
        length = min(len(audio), (int(idx[-1]) + 1) * 512 + int(0.12 * SR))
        return join_chunks(audio, chunks_from_probs(probs[: (length + 511) // 512], length, self.tr.vad_opts))

    def _reuse_now(self, speech, speech_sec, t, t0):
        """Return the last draft as the final text if it already covers all speech and the
        language evidence at hand agrees - without waiting for the worker (no GPU needed)."""
        audio = self.audio()
        segs = self._segments(self.vad.speech_probs(), len(audio))
        if segs and not self.forced:
            last = segs[-1]
            if self._seg_get(last[0]["start"]) is None and _sec(last) > self.FAST_TAIL_MAX_SEC:
                return None  # a long unchecked stretch at the end: let the slow path look at it
            if any(self._tail_due(s, final=True) or self._head_due(s) for s in self._tail_final_segs(segs)):
                log.debug("reuse: tail check pending")
                return None  # Hebrew at the end of the last segment not ruled out yet
        blocks = self._blocks(segs) if (segs and not self.forced) else None
        units = self._units(blocks, segs, speech_sec)
        if units and len(units) > 1:
            if self._mdraft_usable(units):
                t["lid"] = 0.0
                return self.tr.transcribe_speech(speech, speech_sec, units[-1]["lang"], 1.0,
                                                 self._units_src(units) + "+draft", t, t0,
                                                 raw=" ".join(r for r in self.mdraft[1] if r))
            return None
        sl = self._single_lang(blocks, speech_sec)
        d = self.draft
        if not sl or not d or not d.full or d.lang != sl[0]:
            return None
        if self._he_check_due(sl[0], speech_sec):
            return None  # short speech, Hebrew not ruled out yet: the slow path checks it
        probs = self.vad.speech_probs()
        if bool((probs[d.probs_len:] >= self.tr.vad_opts.threshold).any()):
            return None
        m = min(len(d.speech), len(speech))
        if m == 0 or not np.array_equal(d.speech[:m], speech[:m]):
            return None
        if self.tr.sparse(d.raw, speech_sec, sl[0]):
            return None
        t["lid"] = 0.0
        return self.tr.transcribe_speech(speech, speech_sec, sl[0], sl[1], sl[2] + "+draft", t, t0, raw=d.raw)

    def draft_ready_lang(self):
        """A language is known well enough to draft right away."""
        return self.forced or (self.lid[0] if self.lid else None) or (next(iter(self.seg_lid.values()))[0]
                                                                       if self.seg_lid else None)

    def _single_lang(self, blocks, speech_sec: float):
        """Language for a one-language utterance -> (lang, p, source) or None if unknown.
        Segment detections (each on its own stretch of speech) win when any is confident;
        otherwise the whole-utterance detection if it is fresh enough."""
        if self.forced:
            return self.forced, 1.0, "forced"
        hc = self._he_fresh(speech_sec)
        if hc is not None and hc >= self.tr.HE_SCORE_MIN:
            return "he", hc, "hecheck"
        if blocks and any(self._seg_confident(v) for v in self.seg_lid.values()):
            return blocks[0]["lang"], 1.0, "seg"
        lid = self.lid
        if (lid and self.tr.lid_confident(lid[1], lid[2])
                and lid[3] >= min(self.LID_TRUST_SEC, 0.9 * speech_sec)
                and (speech_sec - lid[3] <= self.LID_STALE_OK_SEC or lid[3] >= self.LID_SETTLED_SEC
                     or self.light)):  # light mode: a new detection at release costs 1.3-2.7 s
            return lid[0], lid[1], "early"
        return None

    # ------------------------------------------------------------- short Hebrew
    HE_FRESH_SEC = 0.5    # a check on this much less speech still counts at release
    HE_RECHECK_SEC = 0.6  # while speaking, re-check after this much new speech

    def _he_fresh(self, speech_sec: float):
        """Score of a Hebrew check that covers (nearly) all speech, else None."""
        hc = self.he_check
        if hc and speech_sec - hc[0] <= self.HE_FRESH_SEC:
            return hc[1]
        return None

    def _he_check_due(self, lang, speech_sec: float) -> bool:
        return (lang is not None and self.tr.hebrew_check_wanted(lang, speech_sec)
                and self._he_fresh(speech_sec) is None)

    def _run_he_check(self, speech_sec: float) -> float:
        lid_in = self._speech_for_lid()
        score = self.tr.hebrew_score(lid_in if len(lid_in) else self._speech()[0])
        self.he_check = (speech_sec, score)
        return score

    # ------------------------------------------------------------- language segments
    def _group(self, chunks, tail_merge_sec: float) -> list[list[dict]]:
        """Chunks grouped into segments of >= SEG_MIN_SEC; a short tail joins the previous one."""
        segs, cur, dur = [], [], 0
        for ch in chunks:
            cur.append(ch)
            dur += ch["end"] - ch["start"]
            if dur >= self.SEG_MIN_SEC * SR:
                segs.append(cur)
                cur, dur = [], 0
        if cur:
            if segs and dur < tail_merge_sec * SR:
                segs[-1] = segs[-1] + cur
            else:
                segs.append(cur)
        return segs

    def _segments(self, probs, length) -> list[list[dict]]:
        """Speech chunks (pauses >= 0.3 s) grouped into segments of >= SEG_MIN_SEC; a segment
        longer than 2 * SEG_MIN_SEC is split again at micro-pauses (see micro_opts); then the
        cuts found by the tail check (Hebrew at the end of a RU/EN segment) are applied."""
        return self._apply_splits(self._segments_vad(probs, length))

    def _apply_splits(self, segs):
        if not self.splits:
            return segs
        out = []
        for seg in segs:
            cur = seg
            for c in sorted(c for c in self.splits if seg[0]["start"] < c < seg[-1]["end"]):
                left = [{"start": ch["start"], "end": min(ch["end"], c)} for ch in cur if ch["start"] < c]
                right = [{"start": max(ch["start"], c), "end": ch["end"]} for ch in cur if ch["end"] > c]
                if left and right:
                    out.append(left)
                    cur = right
            out.append(cur)
        return out

    def _segments_vad(self, probs, length) -> list[list[dict]]:
        segs = self._group(chunks_from_probs(probs, length, self.seg_opts), self.SEG_TAIL_MERGE_SEC)
        if not any(_sec(s) >= 2 * self.SEG_MIN_SEC for s in segs):
            return segs
        micro = chunks_from_probs(probs, length, self.micro_opts)
        out = []
        for seg in segs:
            if _sec(seg) < 2 * self.SEG_MIN_SEC:
                out.append(seg)
                continue
            s0, e0 = seg[0]["start"], seg[-1]["end"]
            inner = [{"start": max(c["start"], s0), "end": min(c["end"], e0)}
                     for c in micro if c["end"] > s0 and c["start"] < e0]
            pieces = self._group(inner, 0.6 * self.SEG_MIN_SEC) if inner else [seg]
            out.extend(pieces if len(pieces) > 1 else [seg])
        return out

    def _update_seg_lids(self, audio, segs, closed_all: bool, final: bool = False, max_ops=None) -> int:
        """Detect the language of segments closed by a pause (each once). Returns how many ran."""
        ops = 0
        for i, seg in enumerate(segs):
            if max_ops is not None and ops >= max_ops:
                break
            if self.done.is_set() and not final:
                break
            start, end = seg[0]["start"], seg[-1]["end"]
            closed = i < len(segs) - 1 or closed_all
            known = self._seg_get(start)
            sec = _sec(seg)
            if sec < 1.0:
                continue
            if closed:
                if known and known[3] >= end - int(0.5 * SR):
                    continue
            else:  # open segment: every OPEN_SEG_LID_SEC of new speech; not when it is the only
                # one (the whole-utterance detection and Hebrew check already cover that audio)
                if (i == 0 or sec < self.OPEN_SEG_LID_SEC
                        or (known and known[3] >= end - int(self.OPEN_SEG_LID_SEC * SR))):
                    continue
            if final and i == len(segs) - 1 and not known and self._tail_can_inherit(sec):
                continue
            x = join_chunks(audio, seg)
            lang, p, raw = self.tr.detect_language(x)
            # Whisper calls short Hebrew stretches "ru"/"en" (often with low confidence): ask the
            # Hebrew check; the base model's probabilities are cached, so a clear RU/EN costs nothing.
            if lang != "he" and self.tr.hebrew_check_wanted(lang, sec, self.tr.HE_CHECK_SEG_MAX_SEC):
                score = self.tr.hebrew_score(x)
                if score >= self.tr.HE_SCORE_MIN:
                    lang, p, raw = "he", 1.0, 1.0
            if known and self._seg_confident(known) and not self._seg_confident((lang, p, raw)):
                lang, p, raw = known[:3]  # a weak re-check does not undo a confident one (no flicker)
            self.seg_lid[start] = (lang, p, raw, end)
            ops += 1
            log.debug("segment %.1f-%.1fs: %s %.2f/%.2f", start / SR, end / SR, lang, p, raw)
        return ops

    # ------------------------------------------------------------- Hebrew at either end of a segment
    # "Russian, then Hebrew" (or the other way round) with no pause in between: the segment is
    # detected as Russian and the Hebrew part is decoded by the RU model (transliterated or
    # dropped). So the first and the last TAIL_SEC of a long Russian segment get the Hebrew
    # check; on a hit the segment is cut at the pause that best separates the Hebrew. The rest
    # is checked for Hebrew too: if it is Hebrew as well, the whole segment is Hebrew (no cut);
    # else it keeps the segment's language and is itself checked again (the Hebrew may go on).
    TAIL_SEG_MIN_SEC = 3.0   # only segments with at least this much speech
    TAIL_SEC = 2.0           # the checked head / tail
    TAIL_RECHECK_SEC = 1.0   # a growing (open) segment: tail again after this much more audio
    TAIL_FINAL_SEC = 0.7     # at release: only if at least this much at the end is unchecked
    TAIL_KEEP_SEC = 1.0      # both sides of a cut keep at least this much speech
    TAIL_CUT_CANDIDATES = 3

    TAIL_LANGS = ("ru",)     # "en" is left out: Whisper often calls Hebrew "en" with high
                             # confidence, and cutting such a segment breaks the Hebrew

    def _tail_final_segs(self, segs):
        """At release only the last segment and the parts of a cut are checked: earlier
        segments were checked while speaking (re-checking them all costs ~50 ms each)."""
        if not segs:
            return []
        out = [s for s in segs[:-1] if self.cut_starts and any(
            abs(s[0]["start"] - k) <= self.SEG_KEY_SLACK for k in self.cut_starts)]
        return out + [segs[-1]]

    def _tail_lang(self, seg):
        """The segment's language if it is confidently one of TAIL_LANGS, else None: Hebrew
        that Whisper took for "ru" usually comes with low confidence, and must not be cut."""
        v, lid = self._seg_get(seg[0]["start"]), self.lid
        if v:
            lang = v[0] if self._seg_confident(v) else None
        else:
            lang = lid[0] if (lid and self.tr.lid_confident(lid[1], lid[2])) else None
        return lang if lang in self.TAIL_LANGS else None

    def _edge_ok(self, seg) -> bool:
        return not (self.forced or self.tr.hebrew is None or "he" not in self.tr.languages
                    or _sec(seg) < self.TAIL_SEG_MIN_SEC or self._tail_lang(seg) is None)

    def _head_due(self, seg) -> bool:
        return self._edge_ok(seg) and self._near(self.head_checked, seg[0]["start"]) is None

    def _tail_due(self, seg, final: bool) -> bool:
        if not self._edge_ok(seg):
            return False
        done = self._near(self.tail_checked, seg[0]["start"])
        return done is None or (seg[-1]["end"] - done) >= (
            self.TAIL_FINAL_SEC if final else self.TAIL_RECHECK_SEC) * SR

    @staticmethod
    def _pos_back(seg, sec: float) -> int:
        """Sample position `sec` seconds of speech before the end of the segment."""
        need = int(sec * SR)
        for ch in reversed(seg):
            n = ch["end"] - ch["start"]
            if need <= n:
                return ch["end"] - need
            need -= n
        return seg[0]["start"]

    @staticmethod
    def _pos_fwd(seg, sec: float) -> int:
        """Sample position `sec` seconds of speech after the start of the segment."""
        need = int(sec * SR)
        for ch in seg:
            n = ch["end"] - ch["start"]
            if need <= n:
                return ch["start"] + need
            need -= n
        return seg[-1]["end"]

    @staticmethod
    def _part(seg, a, b):
        return [{"start": max(ch["start"], a), "end": min(ch["end"], b)}
                for ch in seg if ch["end"] > a and ch["start"] < b]

    def _cut_point(self, audio, seg, head: bool):
        """Where the Hebrew ends (head) / begins (tail): among the deepest (micro-)pauses from
        0.5 s inside the checked edge up to 1 s from the other end (people switch at a phrase
        boundary, rarely mid-word), the one whose Hebrew side sounds most Hebrew (highest
        Hebrew-check logit: Russian words left in it pull it down, cutting into the Hebrew
        loses evidence)."""
        start, end = seg[0]["start"], seg[-1]["end"]
        lo = self._pos_fwd(seg, self.TAIL_KEEP_SEC)
        hi = self._pos_back(seg, self.TAIL_KEEP_SEC)
        if head:
            t = self._pos_fwd(seg, self.TAIL_SEC)
            a, b = lo, min(hi, t + SR // 2)
        else:
            t = self._pos_back(seg, self.TAIL_SEC)
            a, b = max(lo, t - SR // 2), hi
        if b <= a:
            return None
        probs = self.vad.speech_probs()
        fa, fb = a // 512 + 1, min(b // 512, len(probs) - 1)
        if fb <= fa:
            return t
        sm = np.convolve(probs[fa - 1: fb + 1], np.ones(3) / 3, mode="valid")  # 3-frame mean
        # local minima, deepest first, at least 0.25 s apart
        mins = [i for i in range(len(sm)) if (i == 0 or sm[i] <= sm[i - 1]) and (i == len(sm) - 1 or sm[i] <= sm[i + 1])]
        cands = []
        for i in sorted(mins, key=lambda i: sm[i]):
            if all(abs(i - j) * 512 >= SR // 4 for j in cands):
                cands.append(i)
            if len(cands) >= self.TAIL_CUT_CANDIDATES:
                break
        if len(cands) == 1 or self._finishing:
            return (fa + cands[0]) * 512  # at release: no scoring (2 LID passes per candidate)
        # Scored by the ivrit-ai model alone (one LID pass per side; the base model adds little
        # here): the Hebrew side should sound Hebrew, the speech right across the cut should not.
        best, best_s = None, -1e9
        for i in cands:
            if best is not None and self.done.is_set() and not self._finishing:
                break  # key released: take the best so far, the release waits for this step
            c = (fa + i) * 512
            if head:
                he, other = self._part(seg, start, c), self._part(seg, c, end)
                other = self._part(other, other[0]["start"], self._pos_fwd(other, self.TAIL_SEC))
            else:
                he, other = self._part(seg, c, end), self._part(seg, start, c)
                other = self._part(other, self._pos_back(other, self.TAIL_SEC), other[-1]["end"])
            iv_he = self.tr.hebrew_iv(join_chunks(audio, he))
            iv_other = self.tr.hebrew_iv(join_chunks(audio, other))
            log.debug("cut candidate %.2fs (vad %.2f): iv_he=%.2f iv_other=%.2f", c / SR, sm[i], iv_he, iv_other)
            if iv_other - iv_he > best_s:
                best, best_s = c, iv_other - iv_he
        return best

    def _tail_check(self, audio, segs, final: bool = False, max_ops=None) -> int:
        """Check segment heads and tails for Hebrew; returns how many checks ran. After a
        cut it returns at once: the segments have changed."""
        ops = 0
        for seg in segs:
            for head in (True, False):
                if max_ops is not None and ops >= max_ops:
                    return ops
                if self.done.is_set() and not final:
                    return ops
                if not (self._head_due(seg) if head else self._tail_due(seg, final)):
                    continue
                start, end = seg[0]["start"], seg[-1]["end"]
                if head:
                    self.head_checked[start] = end
                else:
                    self.tail_checked[start] = end
                ops += 1
                x = join_chunks(audio, seg)
                n = int(self.TAIL_SEC * SR)
                score = self.tr.hebrew_score(x[:n] if head else x[-n:])
                if score >= self.tr.HE_SCORE_MIN and self._cut_at(audio, seg, head, score):
                    return ops
        return ops

    def _cut_at(self, audio, seg, head: bool, score: float) -> bool:
        start, end = seg[0]["start"], seg[-1]["end"]
        where = "start" if head else "end"
        cut = self._cut_point(audio, seg, head)
        if cut is None:
            return False
        lang = self._tail_lang(seg)
        rest = self._part(seg, cut, end) if head else self._part(seg, start, cut)
        if _sec(rest) <= self.tr.HE_CHECK_SEG_MAX_SEC and self.tr.hebrew_score(join_chunks(audio, rest)) >= self.tr.HE_SCORE_MIN:
            # the rest sounds Hebrew too: the whole segment is Hebrew
            self.seg_lid[start] = ("he", 1.0, 1.0, end)
            log.info("segment %.1f-%.1fs: Hebrew at the %s and in the rest -> all Hebrew",
                     start / SR, end / SR, where)
            return True
        rs = next(max(ch["start"], cut) for ch in seg if ch["end"] > cut)
        self.splits.add(cut)
        self.cut_starts.update((start, rs))
        if head:  # [start, cut) Hebrew, settled; [rs, end) keeps the language, checked again
            self.seg_lid[start] = ("he", 1.0, 1.0, cut)
            self.seg_lid[rs] = (lang, 1.0, 1.0, end)
            self.tail_checked[start] = cut
            self.tail_checked.pop(rs, None)
            self.head_checked.pop(rs, None)
        else:     # [start, cut) keeps the language, checked again; [rs, end) Hebrew, settled
            self.seg_lid[start] = (lang, 1.0, 1.0, cut)
            self.seg_lid[rs] = ("he", 1.0, 1.0, end)
            self.tail_checked.pop(start, None)
            self.tail_checked[rs] = end
            # no head_checked[rs]: if Russian follows without a pause, the open Hebrew part is
            # re-detected as "ru" and then its head (the Hebrew) must be found again
            self.head_checked.pop(rs, None)
        log.info("segment %.1f-%.1fs: Hebrew at the %s (%.2f), cut at %.1fs",
                 start / SR, end / SR, where, score, cut / SR)
        return True

    SEG_KEY_SLACK = SR // 4

    def _seg_get(self, start):
        """Language of the segment starting at `start`. A segment start can move by a frame
        or two as the VAD sees more audio: the nearest entry within SEG_KEY_SLACK counts."""
        return self._near(self.seg_lid, start)

    def _near(self, d: dict, start):
        v = d.get(start)
        if v is not None or not d:
            return v
        k = min(d, key=lambda k: abs(k - start))
        return d[k] if abs(k - start) <= self.SEG_KEY_SLACK else None

    @staticmethod
    def _seg_confident(v) -> bool:
        """A segment may start a block of another language only on strong evidence: on 2-3 s
        of phone-quality or accented speech Whisper often says "en" with ~0.5 confidence."""
        return v[1] >= 0.8 and v[2] >= 0.6

    def _tail_can_inherit(self, tail_sec) -> bool:
        """At release, skip detection on a short unchecked tail if everything so far agrees."""
        if tail_sec > self.TAIL_ASSUME_SEC:
            return False
        langs = {v[0] for v in self.seg_lid.values() if self._seg_confident(v)}
        return len(langs) <= 1

    def _blocks(self, segs) -> list[dict]:
        """Consecutive segments of one language merged into blocks; tiny blocks absorbed."""
        fallback = self.lid[0] if self.lid else "ru"
        langs, prev = [], None
        for seg in segs:
            v = self._seg_get(seg[0]["start"])
            lang = v[0] if (v and self._seg_confident(v)) else prev
            langs.append(lang)
            prev = lang or prev
        first = next((l for l in langs if l), fallback)
        langs = [l or first for l in langs]

        def merge(items):
            out = []
            for lang, chunks in items:
                if out and out[-1][0] == lang:
                    out[-1] = (lang, out[-1][1] + chunks)
                else:
                    out.append((lang, list(chunks)))
            return out

        blocks = merge(zip(langs, segs))
        while len(blocks) > 1:
            small = next((i for i, (_, ch) in enumerate(blocks) if _sec(ch) < self._minority_sec(ch)), None)
            if small is None:
                break
            j = small - 1 if small > 0 else small + 1
            lang_j = blocks[j][0]
            blocks[small] = (lang_j, blocks[small][1])
            blocks = merge(blocks)
        return [{"lang": l, "chunks": ch} for l, ch in blocks]

    def _minority_sec(self, chunks) -> float:
        """Both sides of a tail-check cut are kept down to TAIL_KEEP_SEC: the cut is already
        based on a check (e.g. a 1.4 s Russian lead-in before Hebrew)."""
        if self.cut_starts and any(abs(c["start"] - k) <= self.SEG_KEY_SLACK
                                   for c in chunks for k in self.cut_starts):
            return self.TAIL_KEEP_SEC
        return self.MINORITY_MIN_SEC

    def _units(self, blocks, segs, speech_sec):
        """Decode units. Usually the language blocks as they are; in a long dictation each
        block is also cut at pauses into pieces of ~PIECE_SEC. A piece followed by more
        speech never changes, so its text is decoded once (cached) during the dictation."""
        if speech_sec <= self.LONG_SPEECH_SEC or not segs:
            return blocks
        if not blocks:  # forced language: one block over all speech
            blocks = [{"lang": self.forced or "ru", "chunks": [c for s in segs for c in s]}]
        elif len(blocks) == 1 and not self.forced:
            sl = self._single_lang(blocks, speech_sec)
            if sl:
                blocks = [{"lang": sl[0], "chunks": blocks[0]["chunks"]}]
        units = []
        for b in blocks:
            cur, dur = [], 0
            for ch in b["chunks"]:
                cur.append(ch)
                dur += ch["end"] - ch["start"]
                if dur >= self.PIECE_SEC * SR:
                    units.append({"lang": b["lang"], "chunks": cur})
                    cur, dur = [], 0
            if cur:
                units.append({"lang": b["lang"], "chunks": cur})
        return units

    def _units_src(self, units) -> str:
        langs = []
        for u in units:
            if not langs or langs[-1] != u["lang"]:
                langs.append(u["lang"])
        src = "forced" if self.forced else "seg:" + ">".join(langs)
        return src + (f"/{len(units)}pc" if len(units) > len(langs) else "")

    @staticmethod
    def _block_key(block):
        return block["chunks"][0]["start"], block["chunks"][-1]["end"], block["lang"]

    def _decode_block(self, audio, block, check=True) -> str:
        """Cached decode of one unit. Live drafts of the open (last) unit skip the sparse-text
        check (check=False); it is done once when the text is about to become final."""
        key = self._block_key(block)
        v = self.block_cache.get(key)
        if v is None or (check and not v[1]):
            first = v[0] if v else None
            self.block_cache[key] = (self.tr.decode(join_chunks(audio, block["chunks"]), block["lang"],
                                                    check=check, first=first), check)
        return self.block_cache[key][0]

    @staticmethod
    def _blocks_sig(blocks):
        """Block starts + languages: the end of the last block moves by the VAD padding at release."""
        return tuple((b["chunks"][0]["start"], b["lang"]) for b in blocks)

    def _mdraft_usable(self, blocks) -> bool:
        if not self.mdraft or self.mdraft[0] != self._blocks_sig(blocks):
            return False
        if any(self.tr.sparse(r, _sec(b["chunks"]), b["lang"]) for r, b in zip(self.mdraft[1], blocks)):
            return False  # part of the speech may be missing: the slow path re-checks it
        probs = self.vad.speech_probs()
        return not bool((probs[self.mdraft[2]:] >= self.tr.vad_opts.threshold).any())

    @staticmethod
    def _blocks_key(blocks):
        return tuple((b["chunks"][0]["start"], b["chunks"][-1]["end"], b["lang"]) for b in blocks)

    # ------------------------------------------------------------- background
    LIGHT_LID_FIRST_SEC = 2.5   # light mode: first detection after this much speech...
    LIGHT_LID_EVERY_SEC = 4.0   # ...then again after this much more, until settled

    def _need_lid(self, sec: float) -> bool:
        if self.forced:
            return False
        if self.light:
            if self.lid is None:
                return sec >= self.LIGHT_LID_FIRST_SEC
            return self.lid[3] < self.LID_SETTLED_SEC and sec - self.lid[3] >= self.LIGHT_LID_EVERY_SEC
        if self.lid is None:
            return True
        seen = self.lid[3]
        if not self.tr.lid_confident(self.lid[1], self.lid[2]) or seen < self.LID_TRUST_SEC:
            return sec - seen >= 1.0
        return seen < self.LID_SETTLED_SEC and sec - seen >= 2.0

    def _notify(self, **kw):
        if self.on_update:
            try:
                self.on_update(kw)
            except Exception:
                log.exception("on_update failed")

    PENDING_SEC = 1.0  # speech this long without the draft growing -> a dim "…" at its end

    def _show(self, text: str, lang: str, prefix: str = "", sec: float | None = None):
        words = text.split()
        k = local_agreement(self._prev_words, words)
        self._prev_words = words
        tentative = " ".join(words[k:])
        # Speech goes on but the text does not grow (typically: switched to Hebrew and the
        # language is not settled yet, so the RU model returns nothing): show that work is pending.
        if sec is not None:
            if len(text) > self._grow[1]:
                self._grow = (sec, len(text))
            elif sec - self._grow[0] >= self.PENDING_SEC:
                tentative = (tentative + " …").strip()
        self._notify(lang=lang, committed=prefix + " ".join(words[:k]), tentative=tentative)

    def _work(self):
        """Background loop. At most ONE GPU operation per step (a language check or one
        decode), so a key release never waits for more than one operation in flight."""
        thr = self.tr.vad_opts.threshold
        neg = max(thr - 0.15, 0.01)
        pause_frames = int(self.PAUSE_SEC * SR / 512)
        last_draft_t = 0.0
        last_draft_len = 0
        last_check = 0.0
        while not self.done.wait(0.03):
            probs = self.vad.speech_probs()
            plen = len(probs)
            if plen == 0:
                continue
            now = time.monotonic()
            new_sec = float((probs[last_draft_len:] >= thr).sum()) * 512 / SR
            paused = plen >= pause_frames and bool((probs[-pause_frames:] < neg).all())
            due = new_sec > 0 and (paused or (now - last_draft_t >= self.DRAFT_EVERY_SEC
                                              and new_sec >= self.MIN_NEW_SPEECH_SEC))
            if not due and now - last_check < 0.25:
                continue
            last_check = now
            speech, splen = self._speech()
            sec = len(speech) / SR
            if sec < self.MIN_SPEECH_FOR_JOBS:
                continue
            self.busy = True
            try:
                # On a pause the draft goes first: it is what makes the text appear instantly
                # if the key is released now. Language checks follow on the next steps.
                draft_first = paused and due and self.drafts and self.draft_ready_lang() is not None
                # 1) language of the whole utterance
                if not draft_first and self._need_lid(sec):
                    lid_in = self._speech_for_lid()
                    if len(lid_in) >= SR * self.MIN_SPEECH_FOR_JOBS:
                        lang, p, raw = self.tr.detect_language(lid_in)
                        self.lid = (lang, p, raw, sec)
                        self._notify(lang=lang)
                        continue
                if self.light:
                    continue  # nothing else while speaking: each job costs 1.3-2.7 s here
                # 2) language of one newly closed segment
                blocks = None
                audio = self.audio()
                segs = self._segments(probs, plen * 512)
                if not self.forced:
                    if not draft_first and self._update_seg_lids(audio, segs, closed_all=paused, max_ops=1):
                        continue
                    if not draft_first and self._tail_check(audio, segs, max_ops=1):
                        continue
                    blocks = self._blocks(segs)
                units = self._units(blocks, segs, sec)
                # 2a) short speech said to be RU/EN: is it really short Hebrew? Re-checked as
                # speech grows, so at release a fresh enough result is usually at hand.
                if (not draft_first and (not units or len(units) <= 1)
                        and self._he_check_due(self.draft_ready_lang(), sec)
                        and (paused or self.he_check is None or sec - self.he_check[0] >= self.HE_RECHECK_SEC)):
                    if self._run_he_check(sec) >= self.tr.HE_SCORE_MIN:
                        self._notify(lang="he")
                        last_draft_len = 0  # redraft now with the Hebrew model
                    continue
                # 2b) a long dictation: decode a newly closed piece even between drafts
                if units and len(units) > 1 and not draft_first and self.drafts:
                    closed = [u for u in units[:-1] if not self.block_cache.get(self._block_key(u), (0, False))[1]]
                    if closed:
                        self._decode_block(audio, closed[0])
                        continue
                if not due or not self.drafts or self.done.is_set():
                    continue
                # 3) draft: one decode per step
                if units and len(units) > 1:
                    missing = [b for b in units if self._block_key(b) not in self.block_cache]
                    if missing:
                        for b in (missing if paused else missing[:1]):  # on a pause finish them all
                            self._decode_block(audio, b, check=b is not units[-1])
                        if not paused and len(missing) > 1:
                            continue
                    raws = [self.block_cache[self._block_key(b)][0] for b in units]
                    self.mdraft = (self._blocks_sig(units), raws, plen)
                    text, _ = self.tr.filter.clean(" ".join(r for r in raws if r), sec)
                    self._show(text, units[-1]["lang"], sec=sec)
                else:
                    sl = self._single_lang(blocks, sec)
                    lang = sl[0] if sl else (self.lid[0] if self.lid else "ru")
                    full = sec <= 28
                    d_in = speech if full else speech[-int(self.DRAFT_TAIL_SEC * SR):]
                    raw = self.tr.decode(d_in, lang, check=False)
                    self.draft = Draft(raw, lang, speech, splen, full)
                    text, _ = self.tr.filter.clean(raw, sec)
                    self._show(text, lang, "" if full else "… ", sec=sec)
                last_draft_t, last_draft_len = time.monotonic(), plen
            except Exception:
                log.exception("live job failed")
            finally:
                self.busy = False

    # ------------------------------------------------------------- result
    def finish(self) -> Result:
        t = {}
        t0 = time.perf_counter()
        self.q.put(None)
        self.pump.join()
        self.vad.feed(np.zeros(0, np.float32), final=True)
        self.done.set()
        speech, _ = self._speech(final=True)
        speech_sec = len(speech) / SR
        t["vad"] = time.perf_counter() - t0
        if speech_sec >= self.tr.min_speech_sec:
            fast = self._reuse_now(speech, speech_sec, t, t0)
            if fast is not None:
                return fast  # the worker may still finish an in-flight check; its result is not needed
        self.worker.join()  # an in-flight GPU job would block the final pass anyway
        t["wait"] = time.perf_counter() - t0 - t["vad"]
        if speech_sec < self.tr.min_speech_sec:
            return Result("", speech_sec=speech_sec, dropped="no speech", timings=t)

        # --- language per segment; several languages -> one decode per block
        t1 = time.perf_counter()
        blocks = None
        if speech_sec >= 1.0:
            audio = self.audio()
            segs = self._segments(self.vad.speech_probs(), len(audio))
            if not self.forced and not self.light:
                if speech_sec >= self.SEG_MIN_SEC + self.MINORITY_MIN_SEC:
                    self._update_seg_lids(audio, segs, closed_all=True, final=True)
                self._finishing = True
                for _ in range(3):
                    n_cuts = len(self.splits)
                    if (not self._tail_check(audio, self._tail_final_segs(segs), final=True)
                            or len(self.splits) == n_cuts):
                        break
                    segs = self._segments(self.vad.speech_probs(), len(audio))
                    self._update_seg_lids(audio, segs, closed_all=True, final=True)
                blocks = self._blocks(segs)
            units = self._units(blocks, segs, speech_sec)
            if units and len(units) > 1:
                t["lid"] = time.perf_counter() - t1
                reused = self._mdraft_usable(units)
                cached = sum(self._block_key(u) in self.block_cache for u in units)
                raws = self.mdraft[1] if reused else [self._decode_block(audio, u) for u in units]
                src = self._units_src(units) + ("+draft" if reused else f"+{cached}cached")
                log.info("decode units: %s", ", ".join(
                    f"{u['lang']} {u['chunks'][0]['start'] / SR:.1f}-{u['chunks'][-1]['end'] / SR:.1f}s"
                    for u in units))
                return self.tr.transcribe_speech(speech, speech_sec, units[-1]["lang"], 1.0, src, t, t0,
                                                 raw=" ".join(r for r in raws if r))

        # --- one language (the usual case)
        sl = self._single_lang(blocks, speech_sec)
        if sl:
            lang, p, src = sl
        else:
            lid_in = self._speech_for_lid()
            lang, p, _ = self.tr.detect_language(lid_in if len(lid_in) else speech)
            src = "final"
        if self._he_check_due(lang, speech_sec):
            score = self._run_he_check(speech_sec)
            if score >= self.tr.HE_SCORE_MIN:
                lang, p, src = "he", score, src + ">hecheck"
        t["lid"] = time.perf_counter() - t1

        raw = None
        d = self.draft
        if d and d.full and d.lang == lang:
            probs = self.vad.speech_probs()
            no_new_speech = not bool((probs[d.probs_len:] >= self.tr.vad_opts.threshold).any())
            m = min(len(d.speech), len(speech))
            if no_new_speech and m > 0 and np.array_equal(d.speech[:m], speech[:m]):
                raw = d.raw
                src += "+draft"
                if self.tr.sparse(raw, speech_sec, lang):
                    raw = self.tr.decode(speech, lang, first=raw)
                    src += "+recheck"
        return self.tr.transcribe_speech(speech, speech_sec, lang, p, src, t, t0, raw=raw)
