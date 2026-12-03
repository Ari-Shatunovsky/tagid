"""Put text into the focused field without losing what the user had in the clipboard.

1. Snapshot the current clipboard (all memory-based formats: text, HTML, files, images as DIB).
2. Put our text there, marked "not for Win+V history / cloud clipboard".
3. Wait until Ctrl/Win/Shift/Alt are physically released, then send Ctrl+V
   (Shift+Insert for terminals that don't take Ctrl+V).
4. After a short delay restore the old clipboard - only if nobody copied anything since.

Pure ctypes, no pywin32.
"""
from __future__ import annotations

import ctypes
import logging
import os
import time
from ctypes import wintypes

log = logging.getLogger(__name__)

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)

CF_UNICODETEXT = 13
GMEM_MOVEABLE = 0x0002

for fn, res, args in [
    (user32.OpenClipboard, wintypes.BOOL, [wintypes.HWND]),
    (user32.CloseClipboard, wintypes.BOOL, []),
    (user32.EmptyClipboard, wintypes.BOOL, []),
    (user32.EnumClipboardFormats, wintypes.UINT, [wintypes.UINT]),
    (user32.GetClipboardData, wintypes.HANDLE, [wintypes.UINT]),
    (user32.SetClipboardData, wintypes.HANDLE, [wintypes.UINT, wintypes.HANDLE]),
    (user32.RegisterClipboardFormatW, wintypes.UINT, [wintypes.LPCWSTR]),
    (user32.GetClipboardSequenceNumber, wintypes.DWORD, []),
    (user32.GetForegroundWindow, wintypes.HWND, []),
    (user32.GetWindowThreadProcessId, wintypes.DWORD, [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]),
    (user32.GetAsyncKeyState, ctypes.c_short, [ctypes.c_int]),
    (kernel32.GlobalAlloc, wintypes.HGLOBAL, [wintypes.UINT, ctypes.c_size_t]),
    (kernel32.GlobalLock, wintypes.LPVOID, [wintypes.HGLOBAL]),
    (kernel32.GlobalUnlock, wintypes.BOOL, [wintypes.HGLOBAL]),
    (kernel32.GlobalSize, ctypes.c_size_t, [wintypes.HGLOBAL]),
    (kernel32.GlobalFree, wintypes.HGLOBAL, [wintypes.HGLOBAL]),
    (kernel32.OpenProcess, wintypes.HANDLE, [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]),
    (kernel32.CloseHandle, wintypes.BOOL, [wintypes.HANDLE]),
    (kernel32.QueryFullProcessImageNameW, wintypes.BOOL,
     [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]),
    (kernel32.GetCurrentProcess, wintypes.HANDLE, []),
    (advapi32.OpenProcessToken, wintypes.BOOL, [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]),
    (advapi32.GetTokenInformation, wintypes.BOOL,
     [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]),
]:
    fn.restype, fn.argtypes = res, args

# GDI-handle based formats can't be copied as bytes; DIB covers images.
_SKIP_FORMATS = {2, 3, 9, 14, 0x80, 0x82, 0x83, 0x8E}
_SYNTHESIZED_FROM_UNICODE = {1, 7, 16}  # CF_TEXT, CF_OEMTEXT, CF_LOCALE
_EXCLUDE_FORMATS = ("CanIncludeInClipboardHistory", "CanUploadToCloudClipboard")


# ------------------------------------------------------------------ clipboard
def _open(retries=20) -> bool:
    for _ in range(retries):
        if user32.OpenClipboard(None):
            return True
        time.sleep(0.01)
    log.warning("could not open clipboard (busy)")
    return False


def _alloc(data: bytes):
    h = kernel32.GlobalAlloc(GMEM_MOVEABLE, max(len(data), 1))
    p = kernel32.GlobalLock(h)
    ctypes.memmove(p, data, len(data))
    kernel32.GlobalUnlock(h)
    return h


def _put_exclusion_marks():
    zero = (0).to_bytes(4, "little")
    for name in _EXCLUDE_FORMATS:
        fmt = user32.RegisterClipboardFormatW(name)
        if fmt:
            user32.SetClipboardData(fmt, _alloc(zero))


def snapshot() -> list[tuple[int, bytes]]:
    items = []
    if not _open():
        return items
    try:
        fmt = 0
        formats = []
        while True:
            fmt = user32.EnumClipboardFormats(fmt)
            if not fmt:
                break
            formats.append(fmt)
        has_unicode = CF_UNICODETEXT in formats
        for f in formats:
            if f in _SKIP_FORMATS or 0x200 <= f <= 0x3FF:
                continue
            if has_unicode and f in _SYNTHESIZED_FROM_UNICODE:
                continue
            h = user32.GetClipboardData(f)
            if not h:
                continue
            size = kernel32.GlobalSize(h)
            p = kernel32.GlobalLock(h)
            if not p:
                continue
            try:
                items.append((f, ctypes.string_at(p, size)))
            finally:
                kernel32.GlobalUnlock(h)
    finally:
        user32.CloseClipboard()
    return items


def set_text(text: str, private: bool = True) -> int:
    """Returns the clipboard sequence number after our write."""
    if not _open():
        raise RuntimeError("clipboard busy")
    try:
        user32.EmptyClipboard()
        user32.SetClipboardData(CF_UNICODETEXT, _alloc((text + "\0").encode("utf-16-le")))
        if private:
            _put_exclusion_marks()
    finally:
        user32.CloseClipboard()
    return user32.GetClipboardSequenceNumber()


def restore(items: list[tuple[int, bytes]], expected_seq: int) -> bool:
    if user32.GetClipboardSequenceNumber() != expected_seq:
        log.info("clipboard changed by someone else - not restoring")
        return False
    if not _open():
        return False
    try:
        user32.EmptyClipboard()
        for fmt, data in items:
            user32.SetClipboardData(fmt, _alloc(data))
        _put_exclusion_marks()  # restoring must not create a new Win+V history entry
    finally:
        user32.CloseClipboard()
    return True


# ------------------------------------------------------------------ keyboard
INPUT_KEYBOARD = 1
KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
VK_SHIFT, VK_CONTROL, VK_MENU, VK_INSERT, VK_LWIN, VK_RWIN, VK_V = 0x10, 0x11, 0x12, 0x2D, 0x5B, 0x5C, 0x56


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]


class _U(ctypes.Union):
    _fields_ = [("ki", KEYBDINPUT), ("mi", MOUSEINPUT)]


class INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("u", _U)]


user32.SendInput.restype = wintypes.UINT
user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
DICTATION_TAG = 0xD1C7A7E  # dwExtraInfo marker for our own synthetic keys


def _key(vk, up=False, ext=False):
    flags = (KEYEVENTF_KEYUP if up else 0) | (KEYEVENTF_EXTENDEDKEY if ext else 0)
    return INPUT(type=INPUT_KEYBOARD, u=_U(ki=KEYBDINPUT(vk, 0, flags, 0, DICTATION_TAG)))


def _send(*events):
    arr = (INPUT * len(events))(*events)
    sent = user32.SendInput(len(events), arr, ctypes.sizeof(INPUT))
    if sent != len(events):
        log.warning("SendInput sent %d/%d events (err %d)", sent, len(events), ctypes.get_last_error())


def wait_modifiers_released(timeout=1.5) -> bool:
    end = time.monotonic() + timeout
    keys = (VK_LWIN, VK_RWIN, VK_CONTROL, VK_SHIFT, VK_MENU)
    while time.monotonic() < end:
        if not any(user32.GetAsyncKeyState(k) & 0x8000 for k in keys):
            return True
        time.sleep(0.01)
    return False


def send_paste(method: str = "ctrl_v"):
    if method == "shift_insert":
        _send(_key(VK_SHIFT), _key(VK_INSERT, ext=True), _key(VK_INSERT, up=True, ext=True), _key(VK_SHIFT, up=True))
    else:
        _send(_key(VK_CONTROL), _key(VK_V))
        time.sleep(0.03)
        _send(_key(VK_V, up=True), _key(VK_CONTROL, up=True))


# ------------------------------------------------------------------ target window
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
TOKEN_QUERY = 0x0008
TokenElevation = 20


def _elevated(hproc) -> bool | None:
    tok = wintypes.HANDLE()
    if not advapi32.OpenProcessToken(hproc, TOKEN_QUERY, ctypes.byref(tok)):
        return None
    try:
        val = wintypes.DWORD()
        n = wintypes.DWORD()
        if not advapi32.GetTokenInformation(tok, TokenElevation, ctypes.byref(val), 4, ctypes.byref(n)):
            return None
        return bool(val.value)
    finally:
        kernel32.CloseHandle(tok)


SELF_ELEVATED = bool(_elevated(kernel32.GetCurrentProcess()))


def foreground_info() -> tuple[str, bool]:
    """(exe name lowercased, target_is_elevated_and_we_are_not)."""
    hwnd = user32.GetForegroundWindow()
    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    h = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
    if not h:
        return "", False
    try:
        buf = ctypes.create_unicode_buffer(1024)
        size = wintypes.DWORD(1024)
        exe = os.path.basename(buf.value).lower() if kernel32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)) else ""
        blocked = False
        if not SELF_ELEVATED:
            el = _elevated(h)
            blocked = el is True or el is None  # no access to its token -> most likely elevated
        return exe, blocked
    finally:
        kernel32.CloseHandle(h)


# ------------------------------------------------------------------ high level
def paste_text(text: str, cfg: dict) -> str:
    """Returns 'pasted', 'blocked' (elevated window: text left in clipboard) or 'clipboard'."""
    exe, blocked = foreground_info()
    keep_old = cfg.get("restore_clipboard", True) and not blocked
    old = snapshot() if keep_old else []
    seq = set_text(text, private=keep_old)

    if not cfg.get("auto_paste", True):
        return "clipboard"
    if blocked:
        log.warning("foreground window (%s) runs as administrator - text left in clipboard", exe or "?")
        return "blocked"

    wait_modifiers_released()
    method = "shift_insert" if exe in set(cfg.get("shift_insert_apps", [])) else "ctrl_v"
    send_paste(method)
    log.info("pasted into %s via %s", exe or "?", method)

    if keep_old:
        time.sleep(float(cfg.get("clipboard_restore_delay", 0.8)))
        restore(old, seq)
    return "pasted"
