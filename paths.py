"""Where the app lives: the source folder when run from Python, the exe folder when frozen
(PyInstaller build installed per-user, so the folder is writable: config, logs, recordings)."""
import sys
from pathlib import Path

FROZEN = getattr(sys, "frozen", False)
ROOT = Path(sys.executable).resolve().parent if FROZEN else Path(__file__).resolve().parent


def resolve(p: str) -> str:
    """A relative path from config.json (e.g. models/...) -> absolute under ROOT, if it exists there."""
    if p and not Path(p).is_absolute() and (ROOT / p).exists():
        return str(ROOT / p)
    return p
