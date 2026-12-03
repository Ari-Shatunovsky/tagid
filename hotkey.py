"""Talks to hotkey_proc.py (keyboard hook in a separate process) and restarts it if it dies."""
import logging
import subprocess
import sys
import threading
import time
from pathlib import Path

log = logging.getLogger(__name__)
from paths import FROZEN, ROOT


class HotkeyClient:
    def __init__(self, on_event):
        """on_event(name) with name in {'down', 'up', 'esc'}; called from a reader thread."""
        self.on_event = on_event
        self.proc = None
        self.running = False
        self._lock = threading.Lock()

    def start(self):
        self.running = True
        threading.Thread(target=self._supervise, daemon=True).start()

    def _spawn(self):
        if FROZEN:  # console build of hotkey_proc.py next to Tagid.exe
            return subprocess.Popen(
                [str(ROOT / "TagidHotkey.exe")],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                text=True, bufsize=1, creationflags=subprocess.CREATE_NO_WINDOW,
            )
        exe = Path(sys.executable)
        # Use python.exe (console-less via CREATE_NO_WINDOW) so stdin/stdout pipes work.
        py = exe.with_name("python.exe") if exe.name.lower() == "pythonw.exe" else exe
        return subprocess.Popen(
            [str(py), "-u", str(ROOT / "hotkey_proc.py")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, bufsize=1, creationflags=subprocess.CREATE_NO_WINDOW,
        )

    def _supervise(self):
        backoff = 1
        while self.running:
            t0 = time.time()
            try:
                self.proc = self._spawn()
                for line in self.proc.stdout:
                    ev = line.strip()
                    if ev == "ready":
                        log.info("hotkey process ready (pid %d)", self.proc.pid)
                    elif ev in ("down", "up", "esc"):
                        try:
                            self.on_event(ev)
                        except Exception:
                            log.exception("hotkey handler failed")
                    elif ev:
                        log.warning("hotkey process: %s", ev)
            except Exception:
                log.exception("hotkey process failed")
            if not self.running:
                break
            log.warning("hotkey process exited (code %s) - restarting", self.proc.poll() if self.proc else "?")
            backoff = 1 if time.time() - t0 > 60 else min(backoff * 2, 30)
            time.sleep(backoff)

    def esc_capture(self, on: bool):
        self._send(f"esc_capture {1 if on else 0}")

    def _send(self, cmd):
        with self._lock:
            try:
                if self.proc and self.proc.poll() is None:
                    self.proc.stdin.write(cmd + "\n")
                    self.proc.stdin.flush()
            except Exception:
                log.exception("cannot send %r to hotkey process", cmd)

    def stop(self):
        self.running = False
        self._send("quit")
        try:
            if self.proc:
                self.proc.wait(timeout=2)
        except Exception:
            self.proc.kill()
