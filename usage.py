"""Local usage counter for the one-time "how do you like it?" window. Nothing leaves the computer.

usage.json next to config.json: install date, days with at least one dictation, number of
dictations, and what the user answered to the feedback window.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import threading
from pathlib import Path

log = logging.getLogger(__name__)

MIN_DAYS_USED = 3          # distinct days with dictations
MIN_DICTATIONS = 20
MIN_DAYS_INSTALLED = 2     # since the first run
SNOOZE_DAYS = 14           # "Позже"


class Usage:
    def __init__(self, path: Path, today=None):
        self.path = path
        self._today = today or dt.date.today
        self._lock = threading.Lock()
        self.data = {"first_run": self._today().isoformat(), "days": [], "dictations": 0,
                     "prompt": {"state": "pending", "snooze_until": None, "shown": 0}}
        try:
            self.data.update(json.loads(path.read_text(encoding="utf-8")))
        except FileNotFoundError:
            self._save()
        except Exception:
            log.exception("usage.json unreadable - starting over")
            self._save()

    def _save(self):
        try:
            self.path.write_text(json.dumps(self.data, indent=1), encoding="utf-8")
        except Exception:
            log.exception("cannot write usage.json")

    def record_dictation(self):
        with self._lock:
            d = self._today().isoformat()
            if d not in self.data["days"]:
                self.data["days"] = (self.data["days"] + [d])[-60:]
            self.data["dictations"] += 1
            self._save()

    def set_flag(self, name: str, value=True):
        with self._lock:
            self.data[name] = value
            self._save()

    def should_prompt(self) -> bool:
        p = self.data["prompt"]
        if p["state"] in ("done", "never"):
            return False
        today = self._today()
        if p.get("snooze_until") and today < dt.date.fromisoformat(p["snooze_until"]):
            return False
        installed = (today - dt.date.fromisoformat(self.data["first_run"])).days
        return (installed >= MIN_DAYS_INSTALLED and len(self.data["days"]) >= MIN_DAYS_USED
                and self.data["dictations"] >= MIN_DICTATIONS)

    def answer(self, state: str):
        """state: 'done' (left a review / donated / shared), 'later', 'never'."""
        with self._lock:
            p = self.data["prompt"]
            p["shown"] = p.get("shown", 0) + 1
            if state == "later":
                p["state"] = "pending"
                p["snooze_until"] = (self._today() + dt.timedelta(days=SNOOZE_DAYS)).isoformat()
            else:
                p["state"] = state
            self._save()
