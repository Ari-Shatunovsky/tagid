"""Supervisor: starts main.py and restarts it if it crashes.

Autostart runs:  venv\\Scripts\\pythonw.exe launcher.py --delay 15
- exit code 0 from main.py (tray "Выход") -> launcher exits too;
- any other exit -> restart with backoff (5 s, 15 s, 45 s ...), at most 6 times per 10 minutes.
"""
import argparse
import logging
import subprocess
import sys
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

from paths import FROZEN, ROOT

(ROOT / "logs").mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s launcher: %(message)s",
    handlers=[RotatingFileHandler(ROOT / "logs" / "launcher.log", maxBytes=200_000, backupCount=1, encoding="utf-8")],
)
log = logging.getLogger()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delay", type=float, default=0, help="wait before first start (after logon)")
    args = ap.parse_args()
    if args.delay:
        time.sleep(args.delay)

    python = ROOT / "venv" / "Scripts" / "pythonw.exe"
    if not python.exists():
        python = Path(sys.executable)
    crashes = []
    backoff = 5
    while True:
        log.info("starting main.py")
        t0 = time.time()
        cmd = [sys.executable, "--main"] if FROZEN else [str(python), str(ROOT / "main.py")]
        code = subprocess.call(cmd, cwd=str(ROOT))
        log.info("main.py exited with code %s after %.0f s", code, time.time() - t0)
        if code == 0:
            return
        now = time.time()
        crashes = [t for t in crashes if now - t < 600] + [now]
        if len(crashes) > 6:
            log.error("too many crashes in 10 minutes - giving up (see logs/dictation.log)")
            return
        if now - t0 > 300:
            backoff = 5  # it ran fine for a while - reset backoff
        time.sleep(backoff)
        backoff = min(backoff * 3, 300)


if __name__ == "__main__":
    main()
