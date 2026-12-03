"""End-to-end dry run driver: synthetic Ctrl+Win presses + screenshots of the overlay.
Run while main.py is running with DICTATION_DRY_RUN=1 and DICTATION_FAKE_MIC=<wav>."""
import ctypes, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import paste
from PySide6.QtWidgets import QApplication
app = QApplication(sys.argv)
shots = ROOT / "bench" / "shots"

def send(vk, up=False):
    e = paste.INPUT(type=1, u=paste._U(ki=paste.KEYBDINPUT(vk, 0, 2 if up else 0, 0, 0)))
    ctypes.windll.user32.SendInput(1, ctypes.byref(e), ctypes.sizeof(paste.INPUT))

def combo_down(): send(0xA2); send(0x5B)
def combo_up(): send(0x5B, True); send(0xA2, True)
def esc(): send(0x1B); send(0x1B, True)

def shot(name):
    scr = app.primaryScreen(); g = scr.geometry()
    w, h = 900, 260
    pm = scr.grabWindow(0, g.x() + (g.width() - w) // 2, g.y() + g.height() - h, w, h)
    pm.save(str(shots / f"live_{name}.png"))

def mark(msg): print(time.strftime("%H:%M:%S"), msg, flush=True)

scenario = sys.argv[1] if len(sys.argv) > 1 else "all"
if scenario in ("all", "hold"):
    mark("hold 8s"); combo_down()
    time.sleep(1.0); shot("1_hold_1s")
    time.sleep(3.5); shot("2_hold_4s")
    time.sleep(3.5); shot("3_hold_8s")
    combo_up(); mark("released")
    time.sleep(0.15); shot("4_after_release")
    time.sleep(2.5)
if scenario in ("all", "tap"):
    mark("single tap"); combo_down(); time.sleep(0.12); combo_up(); time.sleep(1.5)
if scenario in ("all", "handsfree"):
    mark("double tap -> hands-free"); combo_down(); time.sleep(0.1); combo_up(); time.sleep(0.15)
    combo_down(); time.sleep(0.1); combo_up()
    time.sleep(5); shot("5_handsfree_5s")
    mark("tap to finish"); combo_down(); time.sleep(0.1); combo_up()
    time.sleep(0.2); shot("6_handsfree_done"); time.sleep(2.5)
if scenario in ("all", "esc"):
    mark("hold + Esc"); combo_down(); time.sleep(1.5); esc(); time.sleep(0.15); shot("7_esc"); combo_up(); time.sleep(1.5)
mark("end")
