"""Push-to-talk dictation: Qt shell (overlay + tray), hotkey process, live ASR session.

Controls (Ctrl+Win):
  hold            - dictate while held, text is typed on release
  double tap      - hands-free: keeps listening, next press finishes
  Esc             - cancel while recording
"""
import ctypes
import json
import logging
import os
import sys
import threading
import time
import wave
import winsound
from collections import deque
from logging.handlers import RotatingFileHandler
from pathlib import Path

import numpy as np

from paths import ROOT  # noqa: E402
LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)
LOG_PATH = LOG_DIR / "dictation.log"


def setup_logging():
    handlers = [RotatingFileHandler(LOG_PATH, maxBytes=1_000_000, backupCount=3, encoding="utf-8")]
    if sys.stdout is not None:  # pythonw has no console
        handlers.append(logging.StreamHandler())
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=handlers)
    for noisy in ("httpx", "faster_whisper", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def cuda_gpu_present() -> bool:
    try:
        import ctranslate2
        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        log.exception("CUDA check failed")
        return False


def single_instance() -> bool:
    ctypes.windll.kernel32.CreateMutexW(None, False, "Local\\Tagid_v1")
    return ctypes.windll.kernel32.GetLastError() != 183  # ERROR_ALREADY_EXISTS


setup_logging()
log = logging.getLogger("main")

from PySide6.QtCore import QObject, Qt, QTimer, Signal  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

import paste  # noqa: E402
from audio import AudioRecorder  # noqa: E402
from hotkey import HotkeyClient  # noqa: E402
from overlay import Overlay  # noqa: E402
from tray import Tray  # noqa: E402
from usage import Usage  # noqa: E402

FEEDBACK_IDLE_MS = 30_000  # feedback card: this long after the last dictation, if due

TAP_MAX_SEC = 0.4          # shorter press = a tap (never dictation on its own)
DOUBLE_TAP_WINDOW = 0.45   # second press within this after a tap -> hands-free
HANDSFREE_MAX_SEC = 600


class Bridge(QObject):
    ui = Signal(str, object)


class App:
    def __init__(self, qapp: QApplication):
        self.qapp = qapp
        self.cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
        self.dry_run = os.environ.get("DICTATION_DRY_RUN") == "1"
        self.history = deque(maxlen=10)
        self.lock = threading.RLock()
        self.state = "loading"     # loading / idle / recording / processing
        self.mode = None           # hold / tap / handsfree
        self.session = None
        self.t_down = 0.0
        self.tap_timer = None
        self.hf_timer = None
        self.transcriber = None
        self.usage = Usage(ROOT / "usage.json")
        from sysinfo import site_links
        self.links = site_links({k: v for k, v in self.cfg.get("links", {}).items() if v})
        self.feedback_card = None
        self.setup_win = None
        self._setup_retry = threading.Event()
        self._setup_cancelled = False
        self._downloader = None
        self._dl_last = 0.0

        self.bridge = Bridge()
        self.bridge.ui.connect(self._on_ui)
        self.audio = AudioRecorder(sample_rate=self.cfg.get("sample_rate", 16000))
        self.overlay = Overlay(lambda: self.audio.level)
        self.tray = Tray(
            qapp,
            on_quit=self.quit,
            on_force_language=self.force_language,
            on_copy=lambda t: paste.set_text(t, private=False),
            on_toggle_draft=self.toggle_draft,
            log_path=str(LOG_PATH),
            get_history=lambda: list(self.history),
            get_forced=lambda: self.cfg.get("force_language"),
            get_draft_enabled=lambda: self.cfg.get("live_draft", True),
            links=self.links,
        )
        self.feedback_timer = QTimer()
        self.feedback_timer.setSingleShot(True)
        self.feedback_timer.timeout.connect(self._maybe_feedback)
        self.hotkey = HotkeyClient(self.on_hotkey)

    # ------------------------------------------------------------------ UI thread
    def ui(self, event, payload=None):
        self.bridge.ui.emit(event, payload)

    def _on_ui(self, ev, data):
        ov, tray = self.overlay, self.tray
        if ev == "start":
            ov.start()
            tray.set_state("recording")
        elif ev == "listening":
            ov.listening()
        elif ev == "lang":
            ov.set_lang(data)
        elif ev == "draft":
            ov.set_draft(*data)
        elif ev == "handsfree":
            ov.set_handsfree(True)
        elif ev == "processing":
            ov.processing()
            tray.set_state("processing")
        elif ev == "done":
            text, lang = data
            ov.done(text, lang)
            self.feedback_timer.start(FEEDBACK_IDLE_MS)  # restarts on every dictation
            tray.set_state("idle", lang=lang, tip=f"Tagid: готово ({lang or '—'})")
        elif ev == "flash":
            state, msg, secs = data
            ov.flash(state, msg, secs)
            tray.set_state("idle", tip=f"Tagid: {msg}" if state in ("blocked", "error") else None)
        elif ev == "dismiss":
            ov.dismiss()
            tray.set_state("idle")
        elif ev == "ready":
            if os.environ.get("DICTATION_FEEDBACK_NOW") == "1":  # testing: show the card now
                QTimer.singleShot(1500, lambda: self._maybe_feedback(force=True))
            tray.set_state("idle", tip="Tagid готов: держи Ctrl+Win · двойной тап = без рук · Esc = отмена")
        elif ev == "fatal":
            tray.set_state("error", tip=data)
            tray.icon.showMessage("Tagid", data, tray.icon.MessageIcon.Warning, 15000)
        elif ev == "refresh":
            tray.refresh()
        elif ev == "setup":
            self._on_setup(*data)
        elif ev == "update":
            v, url = data.get("version", "?"), data.get("url") or self.links.get("share", "")
            tray.add_update(v, url)
            if self.usage.data.get("update_notified") != v:
                self.usage.set_flag("update_notified", v)
                tray.icon.showMessage("Доступна новая версия", f"Версия {v} — скачать можно из меню значка в трее.",
                                      tray.icon.MessageIcon.Information, 10000)

    def _maybe_feedback(self, force=False):
        if self.feedback_card is not None or not self.links:
            return
        if not force and (self.state != "idle" or not self.usage.should_prompt()):
            return
        from feedback import FeedbackCard
        d = self.usage.data
        log.info("showing feedback card (%d days, %d dictations)", len(d["days"]), d["dictations"])

        def answered(state):
            log.info("feedback card: %s", state)
            if not force:
                self.usage.answer(state)
            self.feedback_card = None
        self.feedback_card = FeedbackCard(self.links, max(1, len(d["days"])), d["dictations"], answered)
        self.feedback_card.popup()

    # ------------------------------------------------------------------ helpers
    def play(self, name):
        if not self.cfg.get("sound_indicator", False):
            return
        wav = ROOT / f"sound_{name}.wav"
        if wav.exists():
            try:
                winsound.PlaySound(str(wav), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
            except Exception as e:
                log.error("sound failed: %s", e)

    def force_language(self, code):
        self.cfg["force_language"] = code
        log.info("language lock: %s", code or "auto")
        self.ui("refresh")

    def toggle_draft(self, on):
        self.cfg["live_draft"] = bool(on)
        log.info("live draft: %s", on)

    # ------------------------------------------------------------------ hotkey state machine
    def on_hotkey(self, ev):
        with self.lock:
            now = time.monotonic()
            log.info("hotkey %s (state=%s mode=%s)", ev, self.state, self.mode)
            if ev == "down":
                if self.state == "idle":
                    self.t_down = now
                    self._start_recording()
                elif self.state == "recording" and self.mode == "tap":
                    self._cancel_timer("tap_timer")
                    self.mode = "handsfree"
                    log.info("hands-free on")
                    self.play("lock")
                    self.ui("handsfree")
                    self.hf_timer = threading.Timer(HANDSFREE_MAX_SEC, self._handsfree_timeout)
                    self.hf_timer.daemon = True
                    self.hf_timer.start()
                elif self.state == "recording" and self.mode == "handsfree":
                    self._finish_recording()
            elif ev == "up":
                if self.state == "recording" and self.mode == "hold":
                    if now - self.t_down < TAP_MAX_SEC:
                        self.mode = "tap"
                        self.tap_timer = threading.Timer(DOUBLE_TAP_WINDOW, self._tap_expired)
                        self.tap_timer.daemon = True
                        self.tap_timer.start()
                    else:
                        self._finish_recording()
            elif ev == "esc":
                if self.state == "recording":
                    self._cancel_recording("esc")

    def _cancel_timer(self, name):
        t = getattr(self, name)
        if t:
            t.cancel()
        setattr(self, name, None)

    def _tap_expired(self):
        with self.lock:
            if self.state == "recording" and self.mode == "tap":
                log.info("single short tap - ignored")
                self._cancel_recording("tap")

    def _handsfree_timeout(self):
        with self.lock:
            if self.state == "recording" and self.mode == "handsfree":
                log.info("hands-free limit reached")
                self._finish_recording()

    def _start_recording(self):
        from live import LiveSession
        self.state, self.mode = "recording", "hold"
        self.session = LiveSession(self.transcriber, on_update=self._on_session_update,
                                   drafts=self.cfg.get("live_draft", True))
        self.ui("start")
        self.hotkey.esc_capture(True)

        def first_audio():
            self.play("start")  # the mic really delivers audio = "speak now"
            self.ui("listening")

        try:
            self.audio.start_recording(on_chunk=self.session.push, on_first=first_audio)
        except Exception:
            log.exception("cannot open microphone")
            self.session.cancel()
            self.session = None
            self.state = "idle"
            self.hotkey.esc_capture(False)
            self.play("error")
            self.ui("flash", ("error", "Не удалось открыть микрофон", 2.5))

    def _stop_audio(self):
        self.audio.stop_recording()
        self.hotkey.esc_capture(False)
        self._cancel_timer("tap_timer")
        self._cancel_timer("hf_timer")
        session, self.session = self.session, None
        return session

    def _cancel_recording(self, reason):
        session = self._stop_audio()
        if session:
            session.cancel()
        self.state, self.mode = "idle", None
        if reason == "esc":
            self.play("cancel")
            self.ui("flash", ("cancelled", "Отменено", 0.9))
        else:
            self.ui("dismiss")

    def _on_session_update(self, kw):
        if self.state != "recording":
            return
        if kw.get("lang"):
            self.ui("lang", kw["lang"])
        if "committed" in kw:
            self.ui("draft", (kw["committed"], kw.get("tentative", "")))

    def _finish_recording(self):
        session = self._stop_audio()
        self.state, self.mode = "processing", None
        self.play("stop")
        self.ui("processing")
        threading.Thread(target=self._process, args=(session,), daemon=True).start()

    def _process(self, session):
        try:
            r = session.finish()
            if r.text:
                outcome = "dry-run" if self.dry_run else paste.paste_text(r.text, self.cfg)
                self.history.appendleft(r.text)
                if outcome == "blocked":
                    self.play("error")
                    self.ui("flash", ("blocked", "Окно запущено от администратора — текст в буфере, вставь Ctrl+V", 3.5))
                else:
                    self.play("finished")
                    self.ui("done", (r.text, r.language))
                    self.usage.record_dictation()
            else:
                log.info("nothing to type (%s, speech %.1fs)", r.dropped, r.speech_sec)
                self.ui("flash", ("nothing", "Не услышал речи", 0.9))
            threading.Thread(target=self._save_recording, args=(session.audio(), r), daemon=True).start()
        except Exception:
            log.exception("transcription failed")
            self.play("error")
            self.ui("flash", ("error", "Ошибка распознавания — см. лог", 2.5))
        finally:
            with self.lock:
                self.state = "idle"

    def _save_recording(self, audio: np.ndarray, r=None):
        """Last N recordings + what was recognized (a .json next to each .wav) for tests."""
        keep = int(self.cfg.get("keep_recordings", 0))
        if keep <= 0 or not len(audio):
            return
        d = ROOT / "recordings"
        d.mkdir(exist_ok=True)
        stem = d / time.strftime("%Y%m%d-%H%M%S")
        with wave.open(str(stem.with_suffix(".wav")), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
        if r is not None:
            meta = {"text": r.text, "language": r.language, "lang_p": round(r.lang_prob or 0, 3),
                    "lid_source": r.lid_source, "speech_sec": round(r.speech_sec or 0, 2)}
            stem.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        for old in sorted(d.glob("*.wav"))[:-keep]:
            old.unlink(missing_ok=True)
            old.with_suffix(".json").unlink(missing_ok=True)

    # ------------------------------------------------------------------ lifecycle
    def _load(self):
        if self.cfg.get("device", "cuda") == "cuda" and not cuda_gpu_present():
            log.error("no CUDA GPU found - cannot run")
            self.ui("fatal", "Tagid не может работать: не найдена видеокарта NVIDIA с CUDA "
                             "(нужна GeForce RTX или GTX 10xx/16xx, от 4 ГБ, свежий драйвер).")
            return
        cfg = self._ensure_models()
        if cfg is None:
            return  # cancelled - quit() is on its way
        from transcriber import Transcriber
        try:
            self.transcriber = Transcriber(cfg)
        except Exception:
            log.exception("model loading failed")
            self.ui("fatal", "Tagid: модель не загрузилась, см. лог")
            time.sleep(3)
            os._exit(2)  # launcher restarts us
        with self.lock:
            self.state = "idle"
        self.hotkey.start()
        self.ui("ready")
        from updates import UpdateChecker
        UpdateChecker(self.cfg.get("update_url", ""), lambda info: self.ui("update", info)).start()
        if not self.usage.data.get("onboarded"):
            self.ui("setup", ("welcome", None))
        log.info("ready%s", " (DRY RUN: no paste)" if self.dry_run else "")

    # ------------------------------------------------------------------ first run
    def _ensure_models(self):
        """Worker thread. Download missing models (first run) -> cfg with local model folders."""
        import models
        found = models.find(self.cfg)
        while any(v is None for v in found.values()):
            self._setup_retry.clear()
            self.ui("setup", ("progress", (0, 0, "подключаюсь")))
            dl = models.Downloader(self.cfg, progress=self._dl_progress)
            self._downloader = dl
            log.info("models missing (%s) - downloading", ", ".join(dl.need))
            try:
                dl.run()
            except Exception as e:
                if self._setup_cancelled:
                    return None
                log.exception("model download failed")
                self.ui("setup", ("error", str(e)))
                self._setup_retry.wait()
                if self._setup_cancelled:
                    return None
            found = models.find(self.cfg)
        cfg = dict(self.cfg)
        for role, path in found.items():
            cfg[models.CFG_KEY[role]] = path
        return cfg

    def _dl_progress(self, done, total, text):
        now = time.monotonic()
        if now - self._dl_last >= 0.15 or done >= total:
            self._dl_last = now
            self.ui("setup", ("progress", (done, total, text)))

    def _on_setup(self, kind, data):
        if self.setup_win is None:
            from onboarding import SetupWindow
            self.setup_win = SetupWindow(on_retry=self._setup_retry.set, on_cancel=self._setup_cancel)
            self.setup_win.destroyed.connect(lambda *_: setattr(self, "setup_win", None))
            self.setup_win.setAttribute(Qt.WA_DeleteOnClose)
            if kind != "welcome":
                self.setup_win.popup()
        if kind == "progress":
            self.setup_win.set_progress(*data)
        elif kind == "error":
            self.setup_win.set_error(data)
        elif kind == "welcome":
            self.setup_win.show_welcome()
            self.usage.set_flag("onboarded")

    def _setup_cancel(self):
        log.info("first-run download cancelled")
        self._setup_cancelled = True
        if self._downloader:
            self._downloader.cancel.set()
        self._setup_retry.set()
        self.quit()

    def start(self):
        from version import VERSION
        log.info("Starting v%s (pid %d, elevated=%s)", VERSION, os.getpid(), paste.SELF_ELEVATED)
        threading.Thread(target=self._load, daemon=True).start()

    def quit(self):
        log.info("Quit requested")
        self.hotkey.stop()
        self.tray.hide()
        self.qapp.quit()


def main():
    if not single_instance():
        log.info("Another instance is already running - exiting.")
        return 0
    qapp = QApplication(sys.argv)
    qapp.setQuitOnLastWindowClosed(False)
    app = App(qapp)
    app.start()
    code = qapp.exec()
    log.info("Application exited (%s)", code)
    return 0


if __name__ == "__main__":
    sys.exit(main())
