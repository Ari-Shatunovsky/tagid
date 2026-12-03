"""First-run window: model download progress (with retry), then a short "how to use" page.

All methods on the Qt thread. main.py drives it: set_progress / set_error from download events,
show_welcome when the models are ready (or on the first run of an install that has them).
"""
from __future__ import annotations

import time

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (QHBoxLayout, QLabel, QProgressBar, QPushButton, QStackedWidget,
                               QVBoxLayout, QWidget)

CSS = """
QWidget#root { background: #1c1e24; }
QLabel { color: #f4f4f7; font-family: 'Segoe UI'; font-size: 10.5pt; }
QLabel#title { font-size: 17pt; font-weight: 600; }
QLabel#dim { color: #9296a0; font-size: 9.5pt; }
QLabel#err { color: #ffbe3c; }
QLabel#key { background: rgba(255,255,255,0.08); border: 1px solid rgba(255,255,255,0.14);
             border-radius: 6px; padding: 3px 9px; font-weight: 600; }
QProgressBar { background: rgba(255,255,255,0.08); border: none; border-radius: 5px; height: 10px;
               color: transparent; }
QProgressBar::chunk { background: #4084ff; border-radius: 5px; }
QPushButton { font-family: 'Segoe UI'; font-size: 10.5pt; color: #f4f4f7;
              background: rgba(255,255,255,0.08); border: 1px solid rgba(255,255,255,0.12);
              border-radius: 9px; padding: 8px 20px; }
QPushButton:hover { background: rgba(255,255,255,0.15); }
QPushButton#primary { background: #4084ff; border: none; font-weight: 600; }
QPushButton#primary:hover { background: #5a96ff; }
"""


def gb(n: float) -> str:
    return f"{n / 2**30:.1f} ГБ".replace(".", ",") if n >= 2**30 else f"{n / 2**20:.0f} МБ"


class SetupWindow(QWidget):
    def __init__(self, on_retry, on_cancel):
        super().__init__(None, Qt.Window | Qt.WindowStaysOnTopHint)
        self.setObjectName("root")
        self.setAttribute(Qt.WA_StyledBackground)
        self.setStyleSheet(CSS)
        self.setWindowTitle("Tagid — первый запуск")
        self.setFixedWidth(520)
        self.on_retry, self.on_cancel = on_retry, on_cancel
        self._closing_ok = False
        self._rate = (0.0, 0)  # (time, bytes) for speed

        self.stack = QStackedWidget()
        self.stack.addWidget(self._download_page())
        self.stack.addWidget(self._welcome_page())
        lay = QVBoxLayout(self)
        lay.setContentsMargins(28, 24, 28, 22)
        lay.addWidget(self.stack)

    # ------------------------------------------------------------------ pages
    def _download_page(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(12)
        t = QLabel("Скачиваю модели распознавания")
        t.setObjectName("title")
        v.addWidget(t)
        info = QLabel("Это нужно один раз. Дальше программа работает без интернета, "
                      "и голос никуда не отправляется.")
        info.setWordWrap(True)
        v.addWidget(info)
        v.addSpacing(6)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        v.addWidget(self.bar)
        self.status = QLabel("Подключаюсь…")
        self.status.setObjectName("dim")
        v.addWidget(self.status)
        self.err = QLabel("")
        self.err.setObjectName("err")
        self.err.setWordWrap(True)
        self.err.hide()
        v.addWidget(self.err)
        v.addSpacing(6)
        row = QHBoxLayout()
        row.addStretch()
        self.retry_btn = QPushButton("Повторить")
        self.retry_btn.setObjectName("primary")
        self.retry_btn.hide()
        self.retry_btn.clicked.connect(self._retry)
        cancel = QPushButton("Отмена")
        cancel.clicked.connect(self._cancel)
        row.addWidget(cancel)
        row.addWidget(self.retry_btn)
        v.addLayout(row)
        return w

    def _welcome_page(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(12)
        t = QLabel("Готово — можно диктовать")
        t.setObjectName("title")
        v.addWidget(t)
        for keys, text in ((["Ctrl", "Win"], "держи и говори — отпусти, и текст появится там, где курсор"),
                           (["Ctrl", "Win", "×2"], "двойное нажатие — режим «без рук», ещё одно нажатие — готово"),
                           (["Esc"], "во время записи — отмена")):
            row = QHBoxLayout()
            keys_box = QWidget()
            keys_box.setFixedWidth(170)  # same column for all descriptions
            kl = QHBoxLayout(keys_box)
            kl.setContentsMargins(0, 0, 0, 0)
            kl.setSpacing(6)
            for k in keys:
                lab = QLabel(k)
                lab.setObjectName("key" if k != "×2" else "dim")
                kl.addWidget(lab)
            kl.addStretch()
            row.addWidget(keys_box)
            d = QLabel(text)
            d.setWordWrap(True)
            row.addWidget(d, 1)
            v.addLayout(row)
        v.addSpacing(4)
        more = QLabel("Русский, иврит и английский определяются сами — можно переключаться посреди фразы. "
                      "Значок микрофона в трее (у часов): язык вручную, последние диктовки, настройки.")
        more.setObjectName("dim")
        more.setWordWrap(True)
        v.addWidget(more)
        v.addSpacing(6)
        row = QHBoxLayout()
        row.addStretch()
        ok = QPushButton("Понятно")
        ok.setObjectName("primary")
        ok.clicked.connect(self._done)
        row.addWidget(ok)
        v.addLayout(row)
        return w

    # ------------------------------------------------------------------ API
    def popup(self):
        self.adjustSize()
        g = QGuiApplication.primaryScreen().availableGeometry()
        self.move(g.center().x() - self.width() // 2, g.center().y() - self.height() // 2)
        self.show()
        self.raise_()
        self.activateWindow()

    def set_progress(self, done: int, total: int, text: str):
        self.err.hide()
        self.retry_btn.hide()
        if total:
            self.bar.setValue(int(1000 * done / total))
        now = time.monotonic()
        t0, b0 = self._rate
        speed = ""
        if t0 and now - t0 >= 1.0:
            self._speed = (done - b0) / (now - t0)
            self._rate = (now, done)
        elif not t0:
            self._rate = (now, done)
        if getattr(self, "_speed", 0) > 0:
            speed = f" · {self._speed / 2**20:.1f} МБ/с".replace(".", ",")
        self.status.setText(f"{text[0].upper() + text[1:]} · {gb(done)} из {gb(total)}{speed}")

    def set_error(self, msg: str):
        self.err.setText(f"Не получилось скачать: {msg}. Проверь интернет и нажми «Повторить» — "
                         "уже скачанное не пропадёт.")
        self.err.show()
        self.retry_btn.show()
        self.adjustSize()

    def show_welcome(self):
        self.stack.setCurrentIndex(1)
        self.adjustSize()
        if not self.isVisible():
            self.popup()

    # ------------------------------------------------------------------ handlers
    def _retry(self):
        self.err.hide()
        self.retry_btn.hide()
        self.status.setText("Подключаюсь…")
        self._rate = (0.0, 0)
        self.on_retry()

    def _cancel(self):
        self._closing_ok = True
        self.close()
        self.on_cancel()

    def _done(self):
        self._closing_ok = True
        self.close()

    def closeEvent(self, e):
        if not self._closing_ok and self.stack.currentIndex() == 0:
            self._closing_ok = True
            self.on_cancel()  # closing the download window = cancel
        super().closeEvent(e)
