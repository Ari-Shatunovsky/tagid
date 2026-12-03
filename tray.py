"""Tray icon (Qt): state colour + language letters, language lock, recent dictations."""
import os

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QAction, QActionGroup, QColor, QFont, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QMenu, QSystemTrayIcon

COLORS = {
    "loading": QColor(110, 110, 118),
    "idle": QColor(78, 82, 94),
    "recording": QColor(230, 64, 64),
    "processing": QColor(70, 120, 230),
    "error": QColor(230, 170, 40),
}
LANG_LABELS = [(None, "Авто"), ("ru", "Русский"), ("en", "English"), ("he", "עברית")]


class Tray:
    def __init__(self, app, on_quit, on_force_language, on_copy, on_toggle_draft, log_path,
                 get_history, get_forced, get_draft_enabled, links=None):
        self.on_force_language = on_force_language
        self.on_copy = on_copy
        self.get_history = get_history
        self.get_forced = get_forced
        self.state = "loading"
        self.lang = ""
        self.icon = QSystemTrayIcon()
        self.menu = QMenu()

        lang_menu = self.menu.addMenu("Язык")
        self.lang_group = QActionGroup(lang_menu)
        self.lang_actions = {}
        for code, label in LANG_LABELS:
            a = QAction(label, lang_menu, checkable=True)
            a.triggered.connect(lambda _=False, c=code: self.on_force_language(c))
            self.lang_group.addAction(a)
            lang_menu.addAction(a)
            self.lang_actions[code] = a

        self.history_menu = self.menu.addMenu("Последние диктовки (клик = копировать)")
        self.history_menu.aboutToShow.connect(self._fill_history)

        self.draft_action = QAction("Живой черновик в оверлее", self.menu, checkable=True)
        self.draft_action.setChecked(get_draft_enabled())
        self.draft_action.toggled.connect(on_toggle_draft)
        self.menu.addAction(self.draft_action)

        self.menu.addAction("Открыть лог", lambda: os.startfile(log_path))
        links = links or {}
        for key, label in (("feedback", "Отправить отзыв"), ("donate", "Поддержать проект")):
            if links.get(key):
                self.menu.addAction(label, lambda u=links[key]: os.startfile(u))
        self.menu.addSeparator()
        self.menu.addAction("Выход", on_quit)
        self.menu.aboutToShow.connect(self._sync)

        self.icon.setContextMenu(self.menu)
        self.set_state("loading", tip="Tagid: загружаю модели…")
        self.icon.show()

    def _sync(self):
        self.lang_actions[self.get_forced()].setChecked(True)

    def _fill_history(self):
        self.history_menu.clear()
        items = self.get_history()
        if not items:
            a = self.history_menu.addAction("пока пусто")
            a.setEnabled(False)
        for text in items:
            label = text if len(text) <= 70 else text[:67] + "…"
            self.history_menu.addAction(label.replace("&", "&&"), lambda t=text: self.on_copy(t))

    def _pixmap(self) -> QPixmap:
        pm = QPixmap(64, 64)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(COLORS.get(self.state, COLORS["idle"]))
        p.drawRoundedRect(QRectF(2, 2, 60, 60), 18, 18)
        badge = (self.get_forced() or self.lang or "").upper()
        if badge:
            f = QFont("Segoe UI", 22, QFont.Bold)
            p.setFont(f)
            p.setPen(QColor(255, 255, 255))
            p.drawText(QRectF(0, 0, 64, 64), Qt.AlignCenter, badge)
        else:  # mic glyph
            p.setBrush(QColor(255, 255, 255))
            p.drawRoundedRect(QRectF(25, 12, 14, 26), 7, 7)
            p.setBrush(Qt.NoBrush)
            from PySide6.QtGui import QPen
            p.setPen(QPen(QColor(255, 255, 255), 4))
            p.drawArc(QRectF(17, 20, 30, 26), 200 * 16, 140 * 16)
            p.drawLine(32, 46, 32, 53)
        p.end()
        return pm

    def set_state(self, state: str, lang: str | None = None, tip: str | None = None):
        self.state = state
        if lang:
            self.lang = lang
        self.icon.setIcon(QIcon(self._pixmap()))
        if tip:
            self.icon.setToolTip(tip)

    def add_update(self, version: str, url: str):
        if getattr(self, "_update_action", None) or not url:
            return
        self._update_action = QAction(f"Доступна версия {version} — скачать", self.menu)
        self._update_action.triggered.connect(lambda: os.startfile(url))
        self.menu.insertAction(self.menu.actions()[0], self._update_action)
        self.menu.insertSeparator(self.menu.actions()[1])

    def refresh(self):
        self.icon.setIcon(QIcon(self._pixmap()))

    def hide(self):
        self.icon.hide()
