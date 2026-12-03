"""Renders the overlay in each state to bench/shots/*.png (composited on light and dark backgrounds)."""
import math, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QPixmap, QPainter, QColor
from overlay import Overlay

app = QApplication(sys.argv)
lvl = {"v": 0.0}
ov = Overlay(lambda: lvl["v"])
out = ROOT / "bench" / "shots"
out.mkdir(exist_ok=True)

def shot(name):
    for _ in range(25):  # let animation/smoothing run
        lvl["v"] = 0.02 + 0.06 * abs(math.sin(time.monotonic() * 7))
        ov._tick(); app.processEvents(); time.sleep(0.01)
    pm = ov.grab()
    canvas = QPixmap(pm.width() * 2 + 30, pm.height() + 20)
    canvas.fill(QColor(0, 0, 0, 0))
    p = QPainter(canvas)
    p.fillRect(0, 0, pm.width() + 15, canvas.height(), QColor(236, 238, 242))
    p.fillRect(pm.width() + 15, 0, pm.width() + 15, canvas.height(), QColor(40, 44, 52))
    p.drawPixmap(10, 10, pm); p.drawPixmap(pm.width() + 25, 10, pm); p.end()
    canvas.save(str(out / f"{name}.png"))

ov._area = app.primaryScreen().availableGeometry()
ov.start(); ov.listening(); shot("1_listening")
ov.set_lang("ru"); ov.set_draft("Напомни мне завтра позвонить в купат холим", "и уточнить про тофес"); shot("2_draft_ru")
ov.set_lang("he"); ov.set_draft("או לפי נושאים. הבעיה שלי זה תמיד", "לחזור לאותה שיחה"); ov.set_handsfree(True); shot("3_draft_he_handsfree")
ov.set_handsfree(False); ov.set_lang("en"); ov.set_draft("", ""); ov.processing(); shot("4_processing")
ov.done("I think the main problem is latency. Let's measure it first, then decide which model to keep.", "en"); shot("5_done")
ov.flash("blocked", "Окно запущено от администратора — текст в буфере, нажми Ctrl+V"); shot("6_blocked")
ov.flash("cancelled", "Отменено"); shot("7_cancelled")
print("saved to", out)
