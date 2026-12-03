"""Global push-to-talk hotkey in its own tiny process (ctypes only, no heavy imports).

Why a separate process: Windows silently removes a low-level keyboard hook whose callback
is too slow (LowLevelHooksTimeout). In the main process the callback would compete for
the GIL with audio/ASR threads; here it only flips a few booleans and returns.

Protocol (lines on stdout):  down | up | esc
Commands (lines on stdin):    esc_capture 1|0   - swallow Esc while recording
                              quit
Exits when stdin closes (parent died).

Combo: Ctrl (left or right) + Win (left or right). While the combo is active a dummy key
(VK 0xE8, unassigned) is injected so Windows does not open the Start menu on Win release
(AutoHotkey's MenuMaskKey trick).
"""
import ctypes
import sys
import threading
from ctypes import wintypes

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

WH_KEYBOARD_LL = 13
WM_KEYDOWN, WM_KEYUP, WM_SYSKEYDOWN, WM_SYSKEYUP = 0x0100, 0x0101, 0x0104, 0x0105
LLKHF_INJECTED = 0x10
VK_LCONTROL, VK_RCONTROL, VK_CONTROL = 0xA2, 0xA3, 0x11
VK_LWIN, VK_RWIN, VK_ESCAPE = 0x5B, 0x5C, 0x1B
VK_MASK = 0xE8
TAG = 0xD1C7A7E  # same marker as paste.py: our own synthetic keys


class KBDLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [("vkCode", wintypes.DWORD), ("scanCode", wintypes.DWORD), ("flags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]


class _U(ctypes.Union):
    _fields_ = [("ki", KEYBDINPUT), ("pad", ctypes.c_byte * 32)]


class INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("u", _U)]


LRESULT = ctypes.c_ssize_t
HOOKPROC = ctypes.WINFUNCTYPE(LRESULT, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM)
user32.SetWindowsHookExW.restype = wintypes.HHOOK
user32.SetWindowsHookExW.argtypes = [ctypes.c_int, HOOKPROC, wintypes.HINSTANCE, wintypes.DWORD]
user32.CallNextHookEx.restype = LRESULT
user32.CallNextHookEx.argtypes = [wintypes.HHOOK, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM]
user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
user32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
user32.PostThreadMessageW.argtypes = [wintypes.DWORD, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
kernel32.GetModuleHandleW.restype = wintypes.HMODULE

state = {"ctrl_l": False, "ctrl_r": False, "win_l": False, "win_r": False}
combo = False
esc_capture = False
out_lock = threading.Lock()


def emit(msg):
    with out_lock:
        try:
            sys.stdout.write(msg + "\n")
            sys.stdout.flush()
        except Exception:
            pass


def send_mask():
    ev = (INPUT * 2)(
        INPUT(type=1, u=_U(ki=KEYBDINPUT(VK_MASK, 0, 0, 0, TAG))),
        INPUT(type=1, u=_U(ki=KEYBDINPUT(VK_MASK, 0, 2, 0, TAG))),
    )
    user32.SendInput(2, ev, ctypes.sizeof(INPUT))


def on_key(n_code, w_param, l_param):
    global combo
    if n_code == 0:
        k = ctypes.cast(l_param, ctypes.POINTER(KBDLLHOOKSTRUCT)).contents
        if k.dwExtraInfo != TAG:
            down = w_param in (WM_KEYDOWN, WM_SYSKEYDOWN)
            vk = k.vkCode
            name = {VK_LCONTROL: "ctrl_l", VK_RCONTROL: "ctrl_r", VK_CONTROL: "ctrl_l",
                    VK_LWIN: "win_l", VK_RWIN: "win_r"}.get(vk)
            if name:
                state[name] = down
                now = (state["ctrl_l"] or state["ctrl_r"]) and (state["win_l"] or state["win_r"])
                if now and not combo:
                    combo = True
                    send_mask()
                    emit("down")
                elif not now and combo:
                    combo = False
                    emit("up")
            elif vk == VK_ESCAPE and esc_capture:
                if down:
                    emit("esc")
                return 1  # swallow Esc while recording
    return user32.CallNextHookEx(None, n_code, w_param, l_param)


def stdin_reader(main_tid):
    global esc_capture
    for line in sys.stdin:
        cmd = line.strip()
        if cmd.startswith("esc_capture"):
            esc_capture = cmd.endswith("1")
        elif cmd == "quit":
            break
    user32.PostThreadMessageW(main_tid, 0x0012, 0, 0)  # WM_QUIT -> leave message loop


def main():
    proc = HOOKPROC(on_key)
    hook = user32.SetWindowsHookExW(WH_KEYBOARD_LL, proc, kernel32.GetModuleHandleW(None), 0)
    if not hook:
        emit(f"error hook {ctypes.get_last_error()}")
        return 1
    threading.Thread(target=stdin_reader, args=(kernel32.GetCurrentThreadId(),), daemon=True).start()
    emit("ready")
    msg = wintypes.MSG()
    while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
        user32.TranslateMessage(ctypes.byref(msg))
        user32.DispatchMessageW(ctypes.byref(msg))
    user32.UnhookWindowsHookEx(hook)
    return 0


if __name__ == "__main__":
    sys.exit(main())
