"""One Tagid per user session, and a second start that is never silent.

The running app holds a named mutex and serves two named events: a second start sets SHOW, the
running app's Qt thread answers with ACK and shows its state (still loading / ready / error).
No ACK within a few seconds = the running one is stuck (e.g. hanging on exit): the second start
can then end it by the PID it wrote, after checking it is really our exe, and take over.
"""
from __future__ import annotations

import ctypes
import os
import sys
import threading
from ctypes import wintypes

from paths import ROOT

MUTEX_NAME = "Local\\Tagid_v1"
SHOW_NAME = "Local\\Tagid_show_v1"
ACK_NAME = "Local\\Tagid_ack_v1"
PID_FILE = ROOT / "logs" / "main.pid"
RESTART_EXIT_CODE = 75  # main.py asks the launcher to start it again at once (not a crash)

ERROR_ALREADY_EXISTS = 183
WAIT_OBJECT_0 = 0
INFINITE = 0xFFFFFFFF
SYNCHRONIZE = 0x00100000
EVENT_MODIFY_STATE = 0x0002
PROCESS_TERMINATE = 0x0001
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
k32.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
k32.CreateMutexW.restype = wintypes.HANDLE
k32.CreateEventW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR]
k32.CreateEventW.restype = wintypes.HANDLE
k32.OpenEventW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
k32.OpenEventW.restype = wintypes.HANDLE
k32.SetEvent.argtypes = [wintypes.HANDLE]
k32.ResetEvent.argtypes = [wintypes.HANDLE]
k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
k32.WaitForSingleObject.restype = wintypes.DWORD
k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
k32.OpenProcess.restype = wintypes.HANDLE
k32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
k32.QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR,
                                           ctypes.POINTER(wintypes.DWORD)]
k32.CloseHandle.argtypes = [wintypes.HANDLE]
k32.GetCurrentProcess.restype = wintypes.HANDLE

_handles = {}  # kept open for the life of the process


def acquire() -> bool:
    """True = we are the only Tagid. False = another one holds the mutex (our handle stays open,
    so after take_over() we keep it)."""
    h = k32.CreateMutexW(None, False, MUTEX_NAME)
    err = ctypes.get_last_error()
    _handles["mutex"] = h
    return bool(h) and err != ERROR_ALREADY_EXISTS


def create() -> None:
    """Running app, right after acquire(): create the events and write our PID. A knock that comes
    before serve() stays pending in the event and is answered then."""
    _handles["show"] = k32.CreateEventW(None, False, False, SHOW_NAME)  # auto-reset
    _handles["ack"] = k32.CreateEventW(None, False, False, ACK_NAME)
    try:
        PID_FILE.parent.mkdir(exist_ok=True)
        exe = _image(k32.GetCurrentProcess()) or sys.executable  # the real image (a venv's python.exe is a stub)
        PID_FILE.write_text(f"{os.getpid()}\n{exe}\n", encoding="utf-8")
    except OSError:
        pass


def serve(on_show) -> None:
    """Call on_show() (from a worker thread) each time a second start knocks. on_show must lead
    to ack() from the Qt thread."""
    show = _handles.get("show")
    if not show:
        return

    def wait():
        while k32.WaitForSingleObject(show, INFINITE) == WAIT_OBJECT_0:
            on_show()
    threading.Thread(target=wait, daemon=True, name="instance-show").start()


def ack() -> None:
    h = _handles.get("ack")
    if h:
        k32.SetEvent(h)


def knock(timeout_ms: int = 6000) -> bool | None:
    """Second start: ask the running app to show itself. True = it answered, False = it did not
    answer in time (stuck), None = cannot reach it (no events yet, or it runs elevated)."""
    show = k32.OpenEventW(EVENT_MODIFY_STATE, False, SHOW_NAME)
    ack_h = k32.OpenEventW(SYNCHRONIZE | EVENT_MODIFY_STATE, False, ACK_NAME)
    try:
        if not show or not ack_h:
            return None
        k32.ResetEvent(ack_h)
        k32.SetEvent(show)
        return k32.WaitForSingleObject(ack_h, timeout_ms) == WAIT_OBJECT_0
    finally:
        for h in (show, ack_h):
            if h:
                k32.CloseHandle(h)


def _image(h) -> str:
    buf = ctypes.create_unicode_buffer(1024)
    n = wintypes.DWORD(len(buf))
    if k32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(n)):
        return buf.value
    return ""


def take_over(wait_ms: int = 8000) -> bool:
    """End the stuck running app (only if its PID still is our own exe) and wait for it to go.
    Exit code 0, so its launcher does not restart it."""
    try:
        pid_s, exe = PID_FILE.read_text(encoding="utf-8").splitlines()[:2]
        pid = int(pid_s)
    except (OSError, ValueError):
        return False
    if pid == os.getpid():
        return False
    h = k32.OpenProcess(PROCESS_TERMINATE | SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not h:
        return False
    try:
        if os.path.normcase(_image(h)) != os.path.normcase(exe):
            return False  # the PID was reused by another program
        k32.TerminateProcess(h, 0)
        return k32.WaitForSingleObject(h, wait_ms) == WAIT_OBJECT_0
    finally:
        k32.CloseHandle(h)


def message_box(text: str, title: str = "Tagid", yes_no: bool = False) -> bool:
    """A plain Windows message box (works before Qt / without it). yes_no -> True on «Да»."""
    MB_YESNO, MB_ICONINFORMATION, MB_ICONWARNING = 0x4, 0x40, 0x30
    MB_SETFOREGROUND, MB_TOPMOST = 0x10000, 0x40000
    flags = (MB_YESNO | MB_ICONWARNING) if yes_no else MB_ICONINFORMATION
    r = ctypes.windll.user32.MessageBoxW(None, text, title, flags | MB_SETFOREGROUND | MB_TOPMOST)
    return r == 6  # IDYES
