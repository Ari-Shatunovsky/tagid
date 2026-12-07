"""What the feedback link tells the site: app version, GPU name, Windows version, UI language.
Nothing personal; it only goes into the page URL when the user clicks "Отправить отзыв" and is shown
on the form before sending ("Вместе с сообщением уйдёт: …")."""
from __future__ import annotations

import ctypes
import logging
import sys
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from version import VERSION

log = logging.getLogger(__name__)


def gpu_name() -> str:
    """First NVIDIA GPU via NVML, else the first Intel display adapter (Intel GPU path); "" if none."""
    return _nvidia_name() or _intel_adapter()


def _intel_adapter() -> str:
    """Display adapter names from user32 EnumDisplayDevicesW (cheap: no OpenVINO import)."""
    class DISPLAY_DEVICEW(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("DeviceName", ctypes.c_wchar * 32),
                    ("DeviceString", ctypes.c_wchar * 128), ("StateFlags", ctypes.c_ulong),
                    ("DeviceID", ctypes.c_wchar * 128), ("DeviceKey", ctypes.c_wchar * 128)]
    try:
        i = 0
        while i < 16:
            d = DISPLAY_DEVICEW()
            d.cb = ctypes.sizeof(d)
            if not ctypes.windll.user32.EnumDisplayDevicesW(None, i, ctypes.byref(d), 0):
                break
            if "intel" in d.DeviceString.lower():
                return d.DeviceString.replace("(R)", "").replace("(TM)", "").strip()
            i += 1
    except Exception as e:
        log.info("display adapter name unavailable: %s", e)
    return ""


def _nvidia_name() -> str:
    """First NVIDIA GPU via NVML (nvml.dll ships with the driver); "" if unavailable."""
    try:
        nvml = ctypes.WinDLL("nvml.dll")
        if nvml.nvmlInit_v2() != 0:
            return ""
        try:
            h = ctypes.c_void_p()
            if nvml.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(h)) != 0:
                return ""
            buf = ctypes.create_string_buffer(96)
            if nvml.nvmlDeviceGetName(h, buf, 96) != 0:
                return ""
            return buf.value.decode("utf-8", "replace").replace("NVIDIA ", "").strip()
        finally:
            nvml.nvmlShutdown()
    except Exception as e:
        log.info("GPU name unavailable: %s", e)
        return ""


def os_name() -> str:
    try:
        b = sys.getwindowsversion().build
        return f"Windows {11 if b >= 22000 else 10} ({b})"
    except Exception:
        return ""


def ui_is_hebrew() -> bool:
    try:
        return ctypes.windll.kernel32.GetUserDefaultUILanguage() & 0x3FF == 0x0D  # LANG_HEBREW
    except Exception:
        return False


def with_params(url: str, params: dict) -> str:
    """Add query params, keeping the existing query and #fragment."""
    s = urlsplit(url)
    q = dict(parse_qsl(s.query))
    q.update({k: v for k, v in params.items() if v})
    return urlunsplit((s.scheme, s.netloc, s.path, urlencode(q), s.fragment))


def localize(url: str, hebrew: bool) -> str:
    """https://site/tagid -> https://site/he/tagid for a Hebrew Windows UI."""
    s = urlsplit(url)
    if not hebrew or not s.path.startswith("/") or s.path.startswith("/he/"):
        return url
    return urlunsplit((s.scheme, s.netloc, "/he" + s.path, s.query, s.fragment))


def site_links(links: dict) -> dict:
    """config "links" -> the URLs the app opens: feedback gets version/GPU/OS, pages follow the UI language."""
    he = ui_is_hebrew()
    out = dict(links)
    if out.get("feedback"):
        out["feedback"] = with_params(localize(out["feedback"], he),
                                      {"v": VERSION, "gpu": gpu_name(), "os": os_name(), "src": "app"})
    return out  # "share" stays as is: it is copied for friends
