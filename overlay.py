"""Floating "pill" above the taskbar: live waveform, language chip, timer, live draft text.

Never takes focus and ignores the mouse (WS_EX_NOACTIVATE + WS_EX_TRANSPARENT), so the
text field you are dictating into stays focused. All public methods must be called on
the Qt thread (main.py routes worker-thread events through signals).
"""
from __future__ import annotations

import ctypes
import math
import time
from collections import deque

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import (QColor, QCursor, QFont, QFontMetricsF, QGuiApplication, QLinearGradient,
                           QPainter, QPainterPath, QPen, QTextCharFormat, QTextLayout, QTextOption)
from PySide6.QtWidgets import QWidget

LANG_COLORS = {"ru": QColor(64, 132, 255), "en": QColor(28, 184, 124), "he": QColor(240, 158, 30)}
ACCENT_REC = QColor(255, 86, 86)
ACCENT_PROC = QColor(120, 168, 255)
ACCENT_OK = QColor(70, 214, 128)
ACCENT_WARN = QColor(255, 190, 60)
TEXT = QColor(244, 244, 247)
TEXT_DIM = QColor(146, 150, 160)

PILL_W, PILL_H = 236, 44
TEXT_MAX_W, TEXT_MIN_W = 600, 236
PAD_X, PAD_Y = 16, 10
GAP = 8
MARGIN_BOTTOM = 14
SHADOW = 6
MAX_LINES = 3
N_BARS = 17
FPS = 40
MESSAGE_STATES = ("blocked", "cancelled", "error", "nothing")


def level_to_unit(rms: float) -> float:
    db = 20 * math.log10(rms + 1e-9)
    return max(0.0, min(1.0, (db + 52) / 40))


class Overlay(QWidget):
    def __init__(self, get_level):
        super().__init__(None, Qt.Tool | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint
                         | Qt.WindowDoesNotAcceptFocus | Qt.WindowTransparentForInput)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.get_level = get_level
        self.state = "hidden"      # arming / listening / processing / done / blocked / cancelled / error
        self.lang = ""
        self.lang_flash = 0.0
        self.handsfree = False
        self.committed = ""
        self.tentative = ""
        self.message = ""
        self.t_start = 0.0
        self.levels = deque([0.0] * N_BARS, maxlen=N_BARS)
        self.smooth = 0.0
        self.opacity = 0.0
        self.target_opacity = 0.0
        self.hide_at = 0.0
        self._area = None
        self._layout = None        # (QTextLayout, y_offset, visible_height, bubble_width)
        self.font_text = QFont("Segoe UI", 11)
        self.font_chip = QFont("Segoe UI", 9, QFont.Bold)
        self.font_timer = QFont("Segoe UI", 9)
        self.font_timer.setStyleHint(QFont.Monospace)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)

    # ------------------------------------------------------------------ public API
    def start(self):
        self.state = "arming"
        self.t_start = time.monotonic()
        self.committed = self.tentative = self.message = ""
        self.handsfree = False
        self.levels = deque([0.0] * N_BARS, maxlen=N_BARS)
        self.hide_at = 0.0
        self._place()
        self._appear()

    def listening(self):
        if self.state == "arming":
            self._set("listening")

    def set_lang(self, lang: str):
        if lang and lang != self.lang:
            self.lang = lang
            self.lang_flash = 1.0
            self._relayout()

    def set_handsfree(self, on: bool):
        self.handsfree = on
        self.update()

    def set_draft(self, committed: str, tentative: str):
        if self.state in ("listening", "arming", "processing"):
            self.committed, self.tentative = committed, tentative
            self._relayout()

    def processing(self):
        self._set("processing")

    def done(self, text: str, lang: str = ""):
        if lang:
            self.lang = lang
        self.committed, self.tentative, self.message = text, "", ""
        self._set("done")
        self._relayout()
        self.hide_at = time.monotonic() + (1.2 if text else 0.4)

    def flash(self, state: str, message: str, seconds: float = 1.6):
        self.committed = self.tentative = ""
        self.message = message
        if not self.isVisible():
            self._place()
            self._appear()
        self._set(state)
        self._relayout()
        self.hide_at = time.monotonic() + seconds

    def dismiss(self):
        self.target_opacity = 0.0

    # ------------------------------------------------------------------ internals
    def _set(self, state):
        self.state = state
        self.update()

    def _appear(self):
        self.target_opacity = 1.0
        if not self.isVisible():
            self.opacity = 0.0
            self.setWindowOpacity(0.0)
            self.show()
            self._no_activate()
        self.timer.start(int(1000 / FPS))

    def _no_activate(self):
        try:
            u = ctypes.windll.user32
            hwnd = ctypes.c_void_p(int(self.winId()))
            u.GetWindowLongPtrW.restype = ctypes.c_ssize_t
            u.GetWindowLongPtrW.argtypes = [ctypes.c_void_p, ctypes.c_int]
            u.SetWindowLongPtrW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_ssize_t]
            ex = u.GetWindowLongPtrW(hwnd, -20)
            u.SetWindowLongPtrW(hwnd, -20, ex | 0x08000000 | 0x80 | 0x20)  # NOACTIVATE|TOOLWINDOW|TRANSPARENT (Qt handles layering)
            u.SetWindowPos(hwnd, ctypes.c_void_p(-1), 0, 0, 0, 0, 0x1 | 0x2 | 0x10 | 0x40)  # TOPMOST, no activate
        except Exception:
            pass

    def _place(self):
        screen = self._foreground_screen() or QGuiApplication.screenAt(QCursor.pos())             or QGuiApplication.primaryScreen()
        self._area = screen.availableGeometry()
        self._relayout()

    @staticmethod
    def _foreground_screen():
        """Screen of the window you are typing into (not where the mouse happens to be)."""
        try:
            from ctypes import wintypes
            u = ctypes.windll.user32
            u.GetForegroundWindow.restype = wintypes.HWND
            u.MonitorFromWindow.restype = wintypes.HANDLE
            u.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]

            class MONITORINFO(ctypes.Structure):
                _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT),
                            ("rcWork", wintypes.RECT), ("dwFlags", wintypes.DWORD)]

            mon = u.MonitorFromWindow(u.GetForegroundWindow(), 2)  # MONITOR_DEFAULTTONEAREST
            mi = MONITORINFO()
            mi.cbSize = ctypes.sizeof(MONITORINFO)
            if not u.GetMonitorInfoW(mon, ctypes.byref(mi)):
                return None
            r = mi.rcMonitor
            pw, ph = r.right - r.left, r.bottom - r.top
            best = None
            for scr in QGuiApplication.screens():
                g, dpr = scr.geometry(), scr.devicePixelRatio()
                if abs(g.width() * dpr - pw) <= 2 and abs(g.height() * dpr - ph) <= 2:
                    score = 0 if (g.x() < 0) == (r.left < 0) and (g.y() < 0) == (r.top < 0) else 1
                    if best is None or score < best[0]:
                        best = (score, scr)
            return best[1] if best else None
        except Exception:
            return None

    def _build_layout(self):
        """Text bubble content: draft (committed bright + tentative dim), final text or a message."""
        if self.state in MESSAGE_STATES:
            text, n_bright = self.message, len(self.message)
        else:
            sep = " " if self.committed and self.tentative else ""
            text = self.committed + sep + self.tentative
            n_bright = len(self.committed) if self.state != "done" else len(text)
        if not text.strip():
            return None
        if len(text) > 500:
            cut = len(text) - 500
            text, n_bright = "…" + text[cut:], max(0, n_bright - cut + 1)

        layout = QTextLayout(text, self.font_text)
        opt = QTextOption()
        opt.setWrapMode(QTextOption.WordWrap)
        rtl = self.lang == "he" and self.state not in MESSAGE_STATES
        opt.setTextDirection(Qt.RightToLeft if rtl else Qt.LeftToRight)
        opt.setAlignment((Qt.AlignRight if rtl else Qt.AlignLeft) if self.state not in MESSAGE_STATES
                         else Qt.AlignHCenter)
        layout.setTextOption(opt)
        if n_bright < len(text):
            fmt = QTextCharFormat()
            fmt.setForeground(TEXT_DIM)
            rng = QTextLayout.FormatRange()
            rng.start, rng.length, rng.format = n_bright, len(text) - n_bright, fmt
            layout.setFormats([rng])

        inner_w = TEXT_MAX_W - 2 * PAD_X
        layout.beginLayout()
        lines = []
        y = 0.0
        while True:
            line = layout.createLine()
            if not line.isValid():
                break
            line.setLineWidth(inner_w)
            line.setPosition(QPointF(0, y))
            y += line.height()
            lines.append(line)
        layout.endLayout()
        vis = lines[-MAX_LINES:]
        natural = max(l.naturalTextWidth() for l in vis)
        bubble_w = max(TEXT_MIN_W, min(TEXT_MAX_W, natural + 2 * PAD_X + 2))
        y_off = vis[0].y()
        vis_h = vis[-1].y() + vis[-1].height() - y_off
        # Re-layout at the bubble width so alignment (RTL / centred) is relative to the bubble.
        if bubble_w < TEXT_MAX_W:
            layout.beginLayout()
            y = 0.0
            while True:
                line = layout.createLine()
                if not line.isValid():
                    break
                line.setLineWidth(bubble_w - 2 * PAD_X)
                line.setPosition(QPointF(0, y))
                y += line.height()
            layout.endLayout()
        return layout, y_off, vis_h, bubble_w

    def _relayout(self):
        self._layout = self._build_layout()
        if self._area is None:
            self.update()
            return
        bubble_h = (self._layout[2] + 2 * PAD_Y + GAP) if self._layout else 0
        w = int(max(PILL_W, self._layout[3] if self._layout else 0) + 2 * SHADOW)
        h = int(PILL_H + bubble_h + 2 * SHADOW)
        x = self._area.x() + (self._area.width() - w) // 2
        y = self._area.y() + self._area.height() - h - MARGIN_BOTTOM
        self.setGeometry(x, y, w, h)
        self.update()

    def _tick(self):
        now = time.monotonic()
        lvl = level_to_unit(self.get_level()) if self.state in ("listening", "arming") else 0.0
        k = 0.6 if lvl > self.smooth else 0.15
        self.smooth += (lvl - self.smooth) * k
        self.levels.append(self.smooth)
        self.lang_flash = max(0.0, self.lang_flash - 0.05)
        if self.hide_at and now >= self.hide_at:
            self.target_opacity = 0.0
            self.hide_at = 0.0
        self.opacity += max(-0.2, min(0.25, self.target_opacity - self.opacity))
        self.setWindowOpacity(max(0.0, min(1.0, self.opacity)))
        if self.opacity <= 0.01 and self.target_opacity == 0.0:
            self.timer.stop()
            self.hide()
            self.state = "hidden"
            return
        self.update()

    # ------------------------------------------------------------------ painting
    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        now = time.monotonic()

        if self._layout:
            layout, y_off, vis_h, bw = self._layout
            rect = QRectF((w - bw) / 2, SHADOW, bw, vis_h + 2 * PAD_Y)
            self._panel(p, rect, 14)
            p.save()
            p.setClipRect(rect.adjusted(PAD_X - 2, PAD_Y - 1, -PAD_X + 2, -PAD_Y + 1))
            p.setPen(TEXT)
            layout.draw(p, QPointF(rect.left() + PAD_X, rect.top() + PAD_Y - y_off))
            p.restore()

        px = (w - PILL_W) / 2
        py = h - SHADOW - PILL_H
        self._panel(p, QRectF(px, py, PILL_W, PILL_H), PILL_H / 2)
        mid = py + PILL_H / 2

        # language chip
        chip = QRectF(px + 7, py + 8, 38, PILL_H - 16)
        if self.lang_flash > 0:
            g = 3 * self.lang_flash
            chip = chip.adjusted(-g, -g / 2, g, g / 2)
        p.setPen(Qt.NoPen)
        p.setBrush(LANG_COLORS.get(self.lang, QColor(96, 98, 108)))
        p.drawRoundedRect(chip, chip.height() / 2, chip.height() / 2)
        p.setFont(self.font_chip)
        p.setPen(QColor(255, 255, 255))
        p.drawText(chip, Qt.AlignCenter, self.lang.upper() if self.lang else "··")

        # centre
        cx0, cx1 = px + 55, px + PILL_W - 60
        p.setPen(Qt.NoPen)
        if self.state in ("arming", "listening", "processing"):
            bw = (cx1 - cx0) / N_BARS
            for i in range(N_BARS):
                env = 0.55 + 0.45 * math.sin(math.pi * (i + 0.5) / N_BARS)
                if self.state == "processing":
                    v = 0.22 + 0.4 * (0.5 + 0.5 * math.sin(now * 8 - i * 0.6))
                    c = ACCENT_PROC
                else:
                    v = self.levels[i] * env
                    c = self._mix(QColor(205, 207, 214), ACCENT_REC, min(1.0, v * 1.5)) \
                        if self.state == "listening" else QColor(110, 112, 122)
                bh = max(4.0, v * (PILL_H - 14))
                p.setBrush(c)
                p.drawRoundedRect(QRectF(cx0 + i * bw + bw * 0.2, mid - bh / 2, bw * 0.6, bh), bw * 0.3, bw * 0.3)
        elif self.state == "done":
            self._check(p, QPointF((cx0 + cx1) / 2, mid), ACCENT_OK)
        else:
            c = ACCENT_WARN if self.state in ("blocked", "error") else TEXT_DIM
            p.setPen(QPen(c, 2.4, Qt.SolidLine, Qt.RoundCap))
            p.drawLine(QPointF(cx0 + 22, mid), QPointF(cx1 - 22, mid))

        # right: lock (hands-free) / recording dot / timer
        rx = px + PILL_W - 54
        if self.handsfree:
            self._lock(p, QPointF(rx + 3, mid))
        elif self.state == "listening":
            dot = QColor(ACCENT_REC)
            dot.setAlphaF(0.55 + 0.45 * (0.5 + 0.5 * math.sin(now * 6)))
            p.setPen(Qt.NoPen)
            p.setBrush(dot)
            p.drawEllipse(QPointF(rx + 3, mid), 3.6, 3.6)
        if self.state in ("arming", "listening"):
            secs = int(now - self.t_start)
            p.setFont(self.font_timer)
            p.setPen(TEXT_DIM)
            p.drawText(QRectF(rx + 11, py, 40, PILL_H), Qt.AlignVCenter | Qt.AlignLeft,
                       f"{secs // 60}:{secs % 60:02d}")
        p.end()

    def _panel(self, p: QPainter, rect: QRectF, radius: float):
        for i, a in ((4, 18), (2, 28)):  # soft shadow
            sh = QPainterPath()
            sh.addRoundedRect(rect.adjusted(-i, -i + 2, i, i + 2), radius + i, radius + i)
            p.fillPath(sh, QColor(0, 0, 0, a))
        path = QPainterPath()
        path.addRoundedRect(rect, radius, radius)
        g = QLinearGradient(rect.topLeft(), rect.bottomLeft())
        g.setColorAt(0, QColor(36, 37, 44, 242))
        g.setColorAt(1, QColor(20, 20, 25, 242))
        p.fillPath(path, g)
        p.setPen(QPen(QColor(255, 255, 255, 30), 1))
        p.setBrush(Qt.NoBrush)
        p.drawPath(path)
        p.setPen(Qt.NoPen)

    @staticmethod
    def _mix(a: QColor, b: QColor, t: float) -> QColor:
        return QColor(int(a.red() + (b.red() - a.red()) * t), int(a.green() + (b.green() - a.green()) * t),
                      int(a.blue() + (b.blue() - a.blue()) * t))

    @staticmethod
    def _check(p: QPainter, c: QPointF, col: QColor):
        p.setPen(QPen(col, 3, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.setBrush(Qt.NoBrush)
        path = QPainterPath(QPointF(c.x() - 9, c.y()))
        path.lineTo(c.x() - 3, c.y() + 6)
        path.lineTo(c.x() + 10, c.y() - 7)
        p.drawPath(path)
        p.setPen(Qt.NoPen)

    @staticmethod
    def _lock(p: QPainter, c: QPointF):
        p.setPen(QPen(ACCENT_REC, 1.5))
        p.setBrush(Qt.NoBrush)
        p.drawArc(QRectF(c.x() - 3.2, c.y() - 7, 6.4, 8), 0, 180 * 16)
        p.setPen(Qt.NoPen)
        p.setBrush(ACCENT_REC)
        p.drawRoundedRect(QRectF(c.x() - 4.8, c.y() - 3, 9.6, 7.5), 1.6, 1.6)
