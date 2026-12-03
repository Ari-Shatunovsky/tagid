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
    MINORITY_MIN_SEC = 1.5    # a language block shorter than this is absorbed by its neighbour
    TAIL_ASSUME_SEC = 4.0     # at release an unchecked tail this short inherits the language
    FAST_TAIL_MAX_SEC = 8.0   # ...and up to this long when the last draft can be reused as is
    LONG_SPEECH_SEC = 26.0    # longer dictations are decoded in pieces cut at pauses...
    PIECE_SEC = 15.0          # ...of about this much speech: closed pieces are decoded while
                              # you speak, so the release only waits for the last one

    def __init__(self, tr: Transcriber, on_update=None, drafts: bool = True):
        self.tr = tr
        self.on_update = on_update
        self.drafts = drafts
        self.vad = StreamingVAD()
        self.parts: list[np.ndarray] = []
        self.q: queue.Queue = queue.Queue()
        self.lid = None                         # whole utterance: (lang, p_norm, p_raw, speech_sec_seen)
        self.seg_lid: dict[int, tuple] = {}     # segment start sample -> (lang, p, raw, end_sample)
        self.block_cache: dict[tuple, tuple] = {}  # (start, end, lang) -> (raw text, sparse-checked)
        self.draft: Draft | None = None
        self.mdraft = None                      # multi-language draft: (blocks_key, raws)
        self._prev_words: list[str] = []
        self.forced = tr.cfg.get("force_language")
        self.seg_opts = VadOptions(threshold=tr.vad_opts.threshold, min_speech_duration_ms=120,
                                   min_silence_duration_ms=300, speech_pad_ms=120)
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
            if last[0]["start"] not in self.seg_lid and _sec(last) > self.FAST_TAIL_MAX_SEC:
                return None  # a long unchecked stretch at the end: let the slow path look at it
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
        if blocks and any(self._seg_confident(v) for v in self.seg_lid.values()):
            return blocks[0]["lang"], 1.0, "seg"
        lid = self.lid
        if (lid and self.tr.lid_confident(lid[1], lid[2])
                and lid[3] >= min(self.LID_TRUST_SEC, 0.9 * speech_sec)
                and (speech_sec - lid[3] <= self.LID_STALE_OK_SEC or lid[3] >= self.LID_SETTLED_SEC)):
            return lid[0], lid[1], "early"
        return None

    # ------------------------------------------------------------- language segments
    def _segments(self, probs, length) -> list[list[dict]]:
        """Speech chunks (pauses >= 0.3 s) grouped into segments of >= SEG_MIN_SEC."""
        segs, cur, dur = [], [], 0
        for ch in chunks_from_probs(probs, length, self.seg_opts):
            cur.append(ch)
            dur += ch["end"] - ch["start"]
            if dur >= self.SEG_MIN_SEC * SR:
                segs.append(cur)
                cur, dur = [], 0
        if cur:
            if segs and dur < self.SEG_TAIL_MERGE_SEC * SR:
                segs[-1] = segs[-1] + cur
            else:
                segs.append(cur)
        return segs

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
            known = self.seg_lid.get(start)
            sec = _sec(seg)
            if not closed or sec < 1.0:
                continue  # only segments closed by a pause (cheaper; the open one is checked at release)
            if known and known[3] >= end - int(0.5 * SR):
                continue
            if final and i == len(segs) - 1 and not known and self._tail_can_inherit(sec):
                continue
            lang, p, raw = self.tr.detect_language(join_chunks(audio, seg))
            self.seg_lid[start] = (lang, p, raw, end)
            ops += 1
            log.debug("segment %.1f-%.1fs: %s %.2f/%.2f", start / SR, end / SR, lang, p, raw)
        return ops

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
            v = self.seg_lid.get(seg[0]["start"])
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
            small = next((i for i, (_, ch) in enumerate(blocks) if _sec(ch) < self.MINORITY_MIN_SEC), None)
            if small is None:
                break
            j = small - 1 if small > 0 else small + 1
            lang_j = blocks[j][0]
            blocks[small] = (lang_j, blocks[small][1])
            blocks = merge(blocks)
        return [{"lang": l, "chunks": ch} for l, ch in blocks]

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
    def _need_lid(self, sec: float) -> bool:
        if self.forced:
            return False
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

    def _show(self, text: str, lang: str, prefix: str = ""):
        words = text.split()
        k = local_agreement(self._prev_words, words)
        self._prev_words = words
        self._notify(lang=lang, committed=prefix + " ".join(words[:k]), tentative=" ".join(words[k:]))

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
                # 2) language of one newly closed segment
                blocks = None
                audio = self.audio()
                segs = self._segments(probs, plen * 512)
                if not self.forced:
                    if not draft_first and self._update_seg_lids(audio, segs, closed_all=paused, max_ops=1):
                        continue
                    blocks = self._blocks(segs)
                units = self._units(blocks, segs, sec)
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
                    self._show(text, units[-1]["lang"])
                else:
                    sl = self._single_lang(blocks, sec)
                    lang = sl[0] if sl else (self.lid[0] if self.lid else "ru")
                    full = sec <= 28
                    d_in = speech if full else speech[-int(self.DRAFT_TAIL_SEC * SR):]
                    raw = self.tr.decode(d_in, lang, check=False)
                    self.draft = Draft(raw, lang, speech, splen, full)
                    text, _ = self.tr.filter.clean(raw, sec)
                    self._show(text, lang, "" if full else "… ")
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
            if not self.forced:
                if speech_sec >= self.SEG_MIN_SEC + self.MINORITY_MIN_SEC:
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
