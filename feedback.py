"""One-time "how do you like it?" card in the bottom-right corner (above the tray).

Shown without taking focus (the user may be typing somewhere); clicks work as usual.
Buttons for the links that are set in config.json "links": feedback / share / donate.
"""
from __future__ import annotations

from PySide6.QtCore import QRectF, Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QGuiApplication, QPainter, QPainterPath
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

W = 380
BG = QColor(28, 30, 36, 246)
BORDER = QColor(255, 255, 255, 28)

CSS = """
QLabel { color: #f4f4f7; font-family: 'Segoe UI'; }
QLabel#title { font-size: 15pt; font-weight: 600; }
QLabel#body { font-size: 10pt; color: #c9ccd4; }
QLabel#note { font-size: 9pt; color: #46d680; }
QPushButton { font-family: 'Segoe UI'; font-size: 10pt; color: #f4f4f7; text-align: left;
              background: rgba(255,255,255,0.07); border: 1px solid rgba(255,255,255,0.10);
              border-radius: 9px; padding: 9px 14px; }
QPushButton:hover { background: rgba(255,255,255,0.14); }
QPushButton#primary { background: #4084ff; border: none; font-weight: 600; }
QPushButton#primary:hover { background: #5a96ff; }
QPushButton#link { background: transparent; border: none; color: #9296a0; font-size: 9pt;
                   padding: 4px 6px; }
QPushButton#link:hover { color: #f4f4f7; }
QPushButton#close { background: transparent; border: none; color: #9296a0; font-size: 12pt;
                    padding: 0 4px; }
QPushButton#close:hover { color: #f4f4f7; }
"""


def plural(n: int, one: str, few: str, many: str) -> str:
    if n % 10 == 1 and n % 100 != 11:
        return f"{n} {one}"
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return f"{n} {few}"
    return f"{n} {many}"


class FeedbackCard(QWidget):
    def __init__(self, links: dict, days: int, dictations: int, on_answer):
        """on_answer(state) with state in {'done', 'later', 'never'} - called once."""
        super().__init__(None, Qt.Tool | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.setStyleSheet(CSS)
        self.setFixedWidth(W)
        self.links = links
        self.on_answer = on_answer
        self._answered = False

        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 16, 16, 16)
        lay.setSpacing(8)
        lay.setSizeConstraint(QVBoxLayout.SetFixedSize)  # height = content, nothing squeezed

        top = QHBoxLayout()
        title = QLabel("Как тебе Tagid?")
        title.setObjectName("title")
        top.addWidget(title)
        top.addStretch()
        close = QPushButton("✕")
        close.setObjectName("close")
        close.setCursor(Qt.PointingHandCursor)
        close.clicked.connect(lambda: self._finish("later"))
        top.addWidget(close)
        lay.addLayout(top)

        body = QLabel(
            f"Ты пользуешься ей уже {plural(days, 'день', 'дня', 'дней')} — "
            f"это {plural(dictations, 'диктовка', 'диктовки', 'диктовок')}.\n\n"
            "Программа бесплатная и работает без интернета: голос не уходит с компьютера. "
            "Если она тебе помогает — вот как поддержать проект:")
        body.setObjectName("body")
        body.setWordWrap(True)
        inner = W - 20 - 16
        body.setFixedWidth(inner)
        body.setMinimumHeight(body.heightForWidth(inner))  # QLabel wrap: Qt underestimates otherwise
        lay.addWidget(body)
        lay.addSpacing(4)

        first = True
        for key, label in (("feedback", "Написать отзыв — что нравится, что мешает"),
                           ("share", "Посоветовать другу — скопировать ссылку"),
                           ("donate", "Поддержать донатом")):
            if not links.get(key):
                continue
            b = QPushButton(label)
            if first:
                b.setObjectName("primary")
                first = False
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _=False, k=key: self._act(k))
            lay.addWidget(b)

        self.note = QLabel("")
        self.note.setObjectName("note")
        self.note.setWordWrap(True)
        self.note.hide()
        lay.addWidget(self.note)

        bottom = QHBoxLayout()
        for text, state in (("Напомнить позже", "later"), ("Больше не показывать", "never")):
            b = QPushButton(text)
            b.setObjectName("link")
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _=False, s=state: self._finish(s))
            bottom.addWidget(b)
        bottom.addStretch()
        lay.addLayout(bottom)

    def _act(self, key: str):
        url = self.links[key]
        if key == "share":
            QGuiApplication.clipboard().setText(url)
            self.note.setText("Ссылка скопирована — отправь её, кому пригодится. Спасибо!")
            self.note.show()
            self.adjustSize()
            self._place()
        else:
            QDesktopServices.openUrl(QUrl(url))
        if not self._answered:
            self._answered = True
            self.on_answer("done")
        QTimer.singleShot(2500 if key == "share" else 300, self.close)

    def _finish(self, state: str):
        if not self._answered:
            self._answered = True
            self.on_answer(state)
        self.close()

    def closeEvent(self, e):
        if not self._answered:  # closed some other way - ask again later
            self._answered = True
            self.on_answer("later")
        super().closeEvent(e)

    def _place(self):
        area = QGuiApplication.primaryScreen().availableGeometry()
        self.move(area.right() - self.width() - 16, area.bottom() - self.height() - 16)

    def popup(self):
        self.adjustSize()
        self._place()
        self.show()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        path = QPainterPath()
        path.addRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 14, 14)
        p.fillPath(path, BG)
        p.setPen(BORDER)
        p.drawPath(path)
