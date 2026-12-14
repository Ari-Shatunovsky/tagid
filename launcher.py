"""Supervisor: starts main.py and restarts it if it crashes.

Autostart runs:  Tagid.exe --delay 15   (dev: venv\\Scripts\\pythonw.exe launcher.py --delay 15)
- exit code 0 from main.py (tray "Выход") -> launcher exits too;
- RESTART_EXIT_CODE (the user pressed «Попробовать ещё раз» after a start-up error) -> start again now;
- any other exit = a crash -> restart after 5 s, 15 s, 45 s, 135 s; after MAX_QUICK_CRASHES in a row,
  each within QUICK_SEC of its start, give up and tell the user (a window, with the logs folder).
main.py gets TAGID_AUTOSTART=1 (no start-up window unless loading drags on) and TAGID_ATTEMPT=n
(n > 1: "the last start crashed, trying again").
"""
import argparse
import logging
import os
import subprocess
import sys
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

from paths import FROZEN, ROOT

LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s launcher: %(message)s",
    handlers=[RotatingFileHandler(LOG_DIR / "launcher.log", maxBytes=200_000, backupCount=1, encoding="utf-8")],
)
log = logging.getLogger()

QUICK_SEC = 300          # a crash this soon after start counts towards giving up
MAX_QUICK_CRASHES = 5
BACKOFF = [5, 15, 45, 135]


def exit_text(code) -> str:
    """Windows crash codes are big unsigned numbers - also show them in hex (0xC0000005 etc.)."""
    if isinstance(code, int) and (code < 0 or code > 255):
        return f"{code} (0x{code & 0xFFFFFFFF:08X})"
    return str(code)


def give_up():
    log.error("%d crashes in a row soon after start - giving up (see dictation.log, crash.log)",
              MAX_QUICK_CRASHES)
    import instance
    if instance.message_box(
            "Tagid несколько раз подряд аварийно завершился при запуске и больше не перезапускается.\n\n"
            "Помогите нам найти причину: пришлите файлы из папки с логами (dictation.log, launcher.log, "
            "crash.log) — через форму отзыва на сайте или тому, от кого вы узнали о Tagid.\n\n"
            "Открыть папку с логами?", yes_no=True):
        os.startfile(str(LOG_DIR))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delay", type=float, default=0, help="wait before first start (after logon)")
    args = ap.parse_args()
    if args.delay:
        time.sleep(args.delay)

    python = ROOT / "venv" / "Scripts" / "pythonw.exe"
    if not python.exists():
        python = Path(sys.executable)
    from instance import RESTART_EXIT_CODE
    quick = 0  # crashes in a row, each soon after its start
    autostart = bool(args.delay)
    while True:
        env = dict(os.environ, TAGID_ATTEMPT=str(quick + 1))
        if autostart:
            env["TAGID_AUTOSTART"] = "1"
        log.info("starting main.py (attempt %d)", quick + 1)
        t0 = time.time()
        cmd = [sys.executable, "--main"] if FROZEN else [str(python), str(ROOT / "main.py")]
        code = subprocess.call(cmd, cwd=str(ROOT), env=env)
        ran = time.time() - t0
        log.info("main.py exited with code %s after %.0f s", exit_text(code), ran)
        if code == 0:
            return
        if code == RESTART_EXIT_CODE:
            quick, autostart = 0, False  # the user is there: show the start-up window
            continue
        quick = quick + 1 if ran < QUICK_SEC else 1
        if quick >= MAX_QUICK_CRASHES:
            give_up()
            return
        time.sleep(BACKOFF[quick - 1])


if __name__ == "__main__":
    main()
