"""Speech models: find them on disk or download them once (first run of the installed app).

Sources per model, in order:
  1. our int8 CTranslate2 conversion on Hugging Face ("model_repo_user" in config.json) - 0.8 GB each;
  2. the official fp16 CTranslate2 model (OpenAI turbo / ivrit-ai) - 1.6 GB each, quantized to int8
     at load time by CTranslate2 (compute_type "auto"), same VRAM and text.
Public, non-gated repos: plain HTTPS, no account or token. Downloads resume after an interruption
and every LFS file is checked against its SHA-256 from the Hub.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import threading
import urllib.error
import urllib.request
from pathlib import Path

from paths import ROOT, resolve

log = logging.getLogger(__name__)

HUB = os.environ.get("DICTATION_HUB", "https://huggingface.co")
FILES = ["config.json", "model.bin", "preprocessor_config.json", "tokenizer.json", "vocabulary.json"]
MARKER = ".complete"
UA = {"User-Agent": "tagid-app"}
CHUNK = 1 << 20

SOURCES = {
    "base": [("{user}/whisper-large-v3-turbo-ct2-int8", "whisper-large-v3-turbo-ct2-int8"),
             ("dropbox-dash/faster-whisper-large-v3-turbo", "whisper-large-v3-turbo-ct2")],
    "he": [("{user}/ivrit-whisper-large-v3-turbo-ct2-int8", "ivrit-whisper-large-v3-turbo-ct2-int8"),
           ("ivrit-ai/whisper-large-v3-turbo-ct2", "ivrit-whisper-large-v3-turbo-ct2")],
}
CFG_KEY = {"base": "model_size", "he": "hebrew_model"}

# OpenVINO (Intel GPU): our int8 IR export (optimum-intel), no official fallback.
OV_FILES = ["config.json", "generation_config.json", "preprocessor_config.json",
            "openvino_encoder_model.xml", "openvino_encoder_model.bin",
            "openvino_decoder_model.xml", "openvino_decoder_model.bin",
            "openvino_tokenizer.xml", "openvino_tokenizer.bin",
            "openvino_detokenizer.xml", "openvino_detokenizer.bin"]
OV_SOURCES = {
    "base": [("{user}/whisper-large-v3-turbo-ov-int8", "whisper-large-v3-turbo-ov-int8")],
    "he": [("{user}/ivrit-whisper-large-v3-turbo-ov-int8", "ivrit-whisper-large-v3-turbo-ov-int8")],
}
OV_CFG_KEY = {"base": "ov_model", "he": "ov_hebrew_model"}


def tables(cfg: dict):
    """(files, sources, cfg keys) for the engine chosen in cfg["_backend"] (engine.select)."""
    if cfg.get("_backend") == "openvino":
        return OV_FILES, OV_SOURCES, OV_CFG_KEY
    return FILES, SOURCES, CFG_KEY


def cfg_key(cfg: dict) -> dict:
    return tables(cfg)[2]
LABEL = {"base": "основная модель: русский и английский", "he": "модель для иврита"}


class DownloadError(Exception):
    pass


def models_dir() -> Path:
    return ROOT / "models"


def _complete(d: Path, need_marker: bool, files=FILES) -> bool:
    return all((d / f).is_file() for f in files) and (not need_marker or (d / MARKER).is_file())


def roles(cfg: dict) -> list[str]:
    return ["base", "he"] if "he" in cfg.get("languages", ["ru", "en", "he"]) else ["base"]


def find(cfg: dict) -> dict[str, str | None]:
    """role -> local model folder, or None if it still has to be downloaded.
    A folder set in config.json wins (dev setup); a bare name like "large-v3-turbo" is left to
    faster-whisper's own cache."""
    files, sources, keys = tables(cfg)
    out = {}
    for role in roles(cfg):
        p = cfg.get(keys[role]) or ""
        rp = resolve(p)
        if rp and Path(rp).is_dir() and _complete(Path(rp), need_marker=False, files=files):
            out[role] = rp
            continue
        if role == "base" and files is FILES and p and "/" not in p and "\\" not in p and not Path(rp).exists():
            out[role] = p  # a faster-whisper model name (dev): cached by faster-whisper itself
            continue
        out[role] = next((str(models_dir() / d) for _, d in sources[role]
                          if _complete(models_dir() / d, need_marker=True, files=files)), None)
    return out


def _get(url: str, headers=None, timeout=30):
    return urllib.request.urlopen(urllib.request.Request(url, headers={**UA, **(headers or {})}),
                                  timeout=timeout)


def _listing(repo: str, files=FILES) -> dict[str, dict]:
    """file -> {"size": int, "sha256": str | None} for the files we need."""
    with _get(f"{HUB}/api/models/{repo}/tree/main") as r:
        items = json.load(r)
    got = {i["path"]: {"size": i.get("size", 0), "sha256": (i.get("lfs") or {}).get("oid")}
           for i in items if i.get("type") == "file"}
    missing = [f for f in files if f not in got]
    if missing:
        raise DownloadError(f"{repo}: no {', '.join(missing)}")
    return {f: got[f] for f in files}


class Downloader:
    """Downloads the missing models; progress(done_bytes, total_bytes, text) from the worker thread."""

    def __init__(self, cfg: dict, progress=None):
        self.user = (cfg.get("model_repo_user") or "").strip()
        self.files, self.sources, _ = tables(cfg)
        self.need = [r for r, p in find(cfg).items() if p is None]
        self.progress = progress or (lambda *a: None)
        self.cancel = threading.Event()
        self.done = 0
        self.total = 0

    def candidates(self, role):
        for repo, d in self.sources[role]:
            if "{user}" in repo:
                if not self.user:
                    continue
                repo = repo.format(user=self.user)
            yield repo, models_dir() / d

    def run(self) -> None:
        models_dir().mkdir(exist_ok=True)
        plan = []
        for i, role in enumerate(self.need, 1):
            last = None
            for repo, d in self.candidates(role):
                try:
                    plan.append((role, repo, d, _listing(repo, self.files), i))
                    break
                except Exception as e:  # repo missing / Hub down - next source
                    log.warning("model source %s unavailable: %s", repo, e)
                    last = e
            else:
                raise DownloadError(f"нет доступа к серверу моделей ({last})")
        self.total = sum(sum(f["size"] for f in files.values()) for *_, files, _ in plan)
        free = shutil.disk_usage(models_dir()).free
        if free < self.total + (200 << 20):
            raise DownloadError(f"мало места на диске: нужно {self.total / 2**30:.1f} ГБ, "
                                f"свободно {free / 2**30:.1f} ГБ")
        for role, repo, d, files, i in plan:
            text = f"{LABEL[role]} · {i} из {len(self.need)}"
            try:
                self._fetch(repo, d, files, text)
            except DownloadError:
                raise
            except Exception as e:
                if self.cancel.is_set():
                    raise DownloadError("отменено")
                # our repo failed mid-way: try the official one for this model
                alt = [(r, dd) for r, dd in self.candidates(role) if r != repo]
                if not alt:
                    raise DownloadError(f"загрузка прервалась ({e})")
                log.warning("download from %s failed (%s) - trying %s", repo, e, alt[-1][0])
                r2, d2 = alt[-1]
                files2 = _listing(r2, self.files)
                self.total += sum(f["size"] for f in files2.values())
                self._fetch(r2, d2, files2, text)

    def _fetch(self, repo, d: Path, files: dict, text: str):
        d.mkdir(parents=True, exist_ok=True)
        log.info("downloading %s -> %s", repo, d)
        for name, meta in files.items():
            dst = d / name
            if dst.is_file() and dst.stat().st_size == meta["size"]:
                self.done += meta["size"]
                self.progress(self.done, self.total, text)
                continue
            self._file(f"{HUB}/{repo}/resolve/main/{name}", dst, meta, text)
        (d / MARKER).write_text(repo, encoding="utf-8")

    def _file(self, url, dst: Path, meta: dict, text: str):
        part = dst.with_name(dst.name + ".part")
        h = hashlib.sha256() if meta["sha256"] else None
        have = part.stat().st_size if part.exists() else 0
        if have > meta["size"]:
            part.unlink()
            have = 0
        if h and have:
            with open(part, "rb") as f:
                for b in iter(lambda: f.read(CHUNK), b""):
                    h.update(b)
        self.done += have
        headers = {"Range": f"bytes={have}-"} if have else {}
        with _get(url, headers) as r:
            if have and r.status != 206:  # server ignored Range - start over
                self.done -= have
                have = 0
                h = hashlib.sha256() if meta["sha256"] else None
            with open(part, "ab" if have else "wb") as f:
                while True:
                    if self.cancel.is_set():
                        raise DownloadError("отменено")
                    b = r.read(CHUNK)
                    if not b:
                        break
                    f.write(b)
                    if h:
                        h.update(b)
                    self.done += len(b)
                    self.progress(self.done, self.total, text)
        if part.stat().st_size != meta["size"]:
            raise OSError(f"{dst.name}: got {part.stat().st_size} of {meta['size']} bytes")
        if h and h.hexdigest() != meta["sha256"]:
            part.unlink()
            raise DownloadError(f"{dst.name}: файл повреждён при загрузке (контрольная сумма)")
        os.replace(part, dst)
