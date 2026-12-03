"""Once-a-day check for a newer version: GET <update_url> -> {"version": "0.9.1", "url": "...", "notes": "..."}.
Only the version file is fetched; nothing about the user is sent (plain GET, generic User-Agent)."""
from __future__ import annotations

import json
import logging
import threading
import urllib.request

from version import VERSION

log = logging.getLogger(__name__)
FIRST_CHECK_SEC = 60
EVERY_SEC = 24 * 3600


def parse(v: str) -> tuple:
    return tuple(int(x) for x in v.strip().lstrip("v").split(".") if x.isdigit())


def fetch(url: str, timeout=15) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "tagid-app", "Cache-Control": "no-cache"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def newer(info: dict, current: str = VERSION) -> bool:
    try:
        return parse(info["version"]) > parse(current)
    except Exception:
        return False


class UpdateChecker:
    def __init__(self, url: str, on_new):
        """on_new(info) from a worker thread when the server has a newer version."""
        self.url, self.on_new = url, on_new
        self.stop = threading.Event()

    def start(self):
        if self.url:
            threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        if self.stop.wait(FIRST_CHECK_SEC):
            return
        while True:
            try:
                info = fetch(self.url)
                if newer(info):
                    log.info("update available: %s", info.get("version"))
                    self.on_new(info)
                    return
            except Exception as e:
                log.info("update check failed: %s", e)
            if self.stop.wait(EVERY_SEC):
                return
