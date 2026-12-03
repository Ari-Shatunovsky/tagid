import logging
import os
import threading
import time
import wave

import numpy as np
import sounddevice as sd

log = logging.getLogger(__name__)


class AudioRecorder:
    """Opens the microphone while the hotkey is held and streams 30 ms blocks to on_chunk.
    on_first fires on the first real block from the device - the moment the user can speak."""

    def __init__(self, sample_rate=16000, channels=1, block_ms=30):
        self.sample_rate = sample_rate
        self.channels = channels
        self.blocksize = int(sample_rate * block_ms / 1000)
        self.stream = None
        self.on_chunk = None
        self.on_first = None
        self._got_first = False
        self.level = 0.0  # last block RMS, for UI

    def _callback(self, indata, frames, time_info, status):
        if status:
            log.warning("audio status: %s", status)
        mono = indata[:, 0].copy()
        self.level = float(np.sqrt(np.mean(mono * mono))) if len(mono) else 0.0
        if not self._got_first:
            self._got_first = True
            if self.on_first:
                try:
                    self.on_first()
                except Exception:
                    log.exception("on_first failed")
        if self.on_chunk:
            self.on_chunk(mono)

    def start_recording(self, on_chunk, on_first=None):
        if self.stream is not None:
            return
        self.on_chunk, self.on_first, self._got_first = on_chunk, on_first, False
        fake = os.environ.get("DICTATION_FAKE_MIC")
        if fake:  # test mode: stream a 16 kHz mono wav in real time instead of the microphone
            self.stream = _FakeStream(fake, self.blocksize, self._callback)
            self.stream.start()
            return
        self.stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype="float32",
            blocksize=self.blocksize,
            callback=self._callback,
        )
        self.stream.start()

    def stop_recording(self):
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            finally:
                self.stream = None
        self.on_chunk = self.on_first = None


class _FakeStream:
    """Plays a wav file into the callback at real-time speed (then silence). Tests only."""

    def __init__(self, path, blocksize, callback):
        with wave.open(path) as w:
            data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
        self.data, self.bs, self.cb = data, blocksize, callback
        self.running = False

    def start(self):
        self.running = True
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        i, t0, n = 0, time.perf_counter(), 0
        while self.running:
            block = self.data[i:i + self.bs]
            if len(block) < self.bs:
                block = np.pad(block, (0, self.bs - len(block)))
            self.cb(block.reshape(-1, 1), self.bs, None, None)
            i += self.bs
            n += 1
            time.sleep(max(0.0, t0 + n * self.bs / 16000 - time.perf_counter()))

    def stop(self):
        self.running = False

    def close(self):
        pass
