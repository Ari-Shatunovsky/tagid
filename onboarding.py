"""Tagid's status window: start-up (models loading), first-run download, "how to use", "already
running", and start-up errors. Before 0.10.1 a start showed nothing but a grey tray icon (often
hidden under ^), so a slow first load on Intel looked like "the program does not start".

All methods on the Qt thread. main.py drives it.
"""
from __future__ import annotations

import os
import time

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QHBoxLayout, QLabel, QProgressBar, QPushButton, QVBoxLayout, QWidget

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

TRAY_HINT = ("Значок Tagid — в трее у часов. Если его не видно, он спрятан под стрелкой ^ "
             "(его можно перетащить на панель задач).")
SLOW_SEC = 300  # loading longer than this -> "taking too long, send the logs"
READY_CLOSE_MS = 8000
PAGE_W = 464

DOWNLOAD, WELCOME, STARTING, READY, ERROR = range(5)


def gb(n: float) -> str:
    return f"{n / 2**30:.1f} ГБ".replace(".", ",") if n >= 2**30 else f"{n / 2**20:.0f} МБ"


def _label(text="", name=None, wrap=True) -> QLabel:
    lab = QLabel(text)
    if name:
        lab.setObjectName(name)
    lab.setWordWrap(wrap)
    return lab


def _button(text, slot, primary=False) -> QPushButton:
    b = QPushButton(text)
    if primary:
        b.setObjectName("primary")
    b.clicked.connect(slot)
    return b


def _keys_row(keys, text) -> QHBoxLayout:
    row = QHBoxLayout()
    keys_box = QWidget()
    keys_box.setFixedWidth(170)  # same column for all descriptions
    kl = QHBoxLayout(keys_box)
    kl.setContentsMargins(0, 0, 0, 0)
    kl.setSpacing(6)
    for k in keys:
        kl.addWidget(_label(k, "key" if k != "×2" else "dim", wrap=False))
    kl.addStretch()
    row.addWidget(keys_box)
    row.addWidget(_label(text), 1)
    return row


class SetupWindow(QWidget):
    def __init__(self, on_retry, on_cancel, on_exit, on_restart, log_dir):
        """on_retry: download again; on_cancel: cancel the first-run download (quits);
        on_exit: quit from the error page; on_restart: try starting again after an error."""
        super().__init__(None, Qt.Window | Qt.WindowStaysOnTopHint)
        self.setObjectName("root")
        self.setAttribute(Qt.WA_StyledBackground)
        self.setStyleSheet(CSS)
        self.setWindowTitle("Tagid")
        self.on_retry, self.on_cancel, self.on_exit, self.on_restart = on_retry, on_cancel, on_exit, on_restart
        self.log_dir = str(log_dir)
        self._closing_ok = False
        self._rate = (0.0, 0)  # (time, bytes) for speed
        self._t0 = time.monotonic()

        # one page visible at a time (hidden pages take no room - a QStackedWidget would make
        # every page as tall as the tallest one)
        self.pages = [self._download_page(), self._welcome_page(), self._starting_page(),
                      self._ready_page(), self._error_page()]
        self._current = -1
        lay = QVBoxLayout(self)
        lay.setContentsMargins(28, 24, 28, 22)
        lay.setSizeConstraint(QVBoxLayout.SetFixedSize)
        for page in self.pages:
            page.setFixedWidth(PAGE_W)  # window: 520 px with the margins
            page.hide()
            lay.addWidget(page)

        self.tick = QTimer(self)
        self.tick.timeout.connect(self._tick)
        self.ready_timer = QTimer(self)
        self.ready_timer.setSingleShot(True)
        self.ready_timer.timeout.connect(self._done)

    # ------------------------------------------------------------------ pages
    def _download_page(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(12)
        v.addWidget(_label("Скачиваю модели распознавания", "title"))
        v.addWidget(_label("Это нужно один раз. Дальше программа работает без интернета, "
                           "и голос никуда не отправляется."))
        v.addSpacing(6)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        v.addWidget(self.bar)
        self.status = _label("Подключаюсь…", "dim")
        v.addWidget(self.status)
        self.err = _label("", "err")
        self.err.hide()
        v.addWidget(self.err)
        v.addSpacing(6)
        row = QHBoxLayout()
        row.addStretch()
        self.retry_btn = _button("Повторить", self._retry, primary=True)
        self.retry_btn.hide()
        row.addWidget(_button("Отмена", self._cancel))
        row.addWidget(self.retry_btn)
        v.addLayout(row)
        return w

    def _welcome_page(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(12)
        v.addWidget(_label("Готово — можно диктовать", "title"))
        for keys, text in ((["Ctrl", "Win"], "держи и говори — отпусти, и текст появится там, где курсор"),
                           (["Ctrl", "Win", "×2"], "двойное нажатие — режим «без рук», ещё одно нажатие — готово"),
                           (["Esc"], "во время записи — отмена")):
            v.addLayout(_keys_row(keys, text))
        v.addSpacing(4)
        v.addWidget(_label("Русский, иврит и английский определяются сами — можно переключаться посреди фразы. "
                           + TRAY_HINT + " В его меню: язык вручную, последние диктовки, выход.", "dim"))
        v.addSpacing(6)
        row = QHBoxLayout()
        row.addStretch()
        row.addWidget(_button("Понятно", self._done, primary=True))
        v.addLayout(row)
        return w

    def _starting_page(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(12)
        v.addWidget(_label("Tagid запускается", "title"))
        self.start_info = _label("Загружаю модели распознавания. Обычно это несколько секунд, "
                                 "а самый первый запуск на видеокарте Intel — до нескольких минут.")
        v.addWidget(self.start_info)
        self.start_note = _label("", "err")
        self.start_note.hide()
        v.addWidget(self.start_note)
        v.addSpacing(6)
        busy = QProgressBar()
        busy.setRange(0, 0)  # indeterminate: it moves = the program is alive
        busy.setTextVisible(False)
        v.addWidget(busy)
        self.start_status = _label("", "dim")
        v.addWidget(self.start_status)
        self.slow = _label("Это дольше обычного. Если через пару минут ничего не изменится, пришлите нам, "
                           "пожалуйста, файлы из папки с логами — по ним мы найдём причину.", "err")
        self.slow.hide()
        v.addWidget(self.slow)
        v.addSpacing(6)
        row = QHBoxLayout()
        self.slow_btn = _button("Папка с логами", self._open_logs)
        self.slow_btn.hide()
        row.addWidget(self.slow_btn)
        row.addStretch()
        row.addWidget(_button("Скрыть", self._done))
        v.addLayout(row)
        return w

    def _ready_page(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(12)
        self.ready_title = _label("Tagid работает", "title")
        v.addWidget(self.ready_title)
        v.addLayout(_keys_row(["Ctrl", "Win"], "держи и говори — отпусти, и текст появится там, где курсор"))
        v.addWidget(_label(TRAY_HINT, "dim"))
        v.addSpacing(6)
        row = QHBoxLayout()
        row.addStretch()
        row.addWidget(_button("Понятно", self._done, primary=True))
        v.addLayout(row)
        return w

    def _error_page(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(12)
        self.err_title = _label("Tagid не запустился", "title")
        v.addWidget(self.err_title)
        self.err_text = _label("")
        v.addWidget(self.err_text)
        self.err_logs = _label("Пришлите нам, пожалуйста, файлы из папки с логами — по ним мы найдём причину.",
                               "dim")
        v.addWidget(self.err_logs)
        v.addSpacing(6)
        row = QHBoxLayout()
        row.addWidget(_button("Папка с логами", self._open_logs))
        row.addStretch()
        row.addWidget(_button("Выход", self._exit))
        self.restart_btn = _button("Попробовать снова", self._restart, primary=True)
        row.addWidget(self.restart_btn)
        v.addLayout(row)
        return w

    def _page(self, i: int):
        if i != STARTING:
            self.tick.stop()
        if i != READY:
            self.ready_timer.stop()
        for j, page in enumerate(self.pages):
            page.setVisible(j == i)
        self._current = i
        self._fit()

    def _fit(self):
        """Height to the visible page's content (also after a text change on the same page). Once
        now and once more after pending layout events (a just-hidden label is settled only then)."""
        self._fit_now()
        QTimer.singleShot(0, self._fit_now)

    def _fit_now(self):
        for page in self.pages:
            if page.isVisibleTo(self):
                page.layout().invalidate()
        self.layout().invalidate()
        self.layout().activate()
        self.adjustSize()

    # ------------------------------------------------------------------ API
    def page(self) -> int:
        return self._current

    def popup(self):
        self._fit()
        g = QGuiApplication.primaryScreen().availableGeometry()
        self.move(g.center().x() - self.width() // 2, g.center().y() - self.height() // 2)
        self.show()
        self.raise_()
        self.activateWindow()

    def bring_up(self):
        """Show where it is (or centred if hidden) and on top."""
        if self.isVisible():
            self.showNormal()
            self.raise_()
            self.activateWindow()
        else:
            self.popup()

    def show_starting(self, t0: float, info: str | None = None, note: str | None = None):
        """Loading page with a running clock from t0 (time.monotonic of the load start)."""
        self._t0 = t0
        if info:
            self.start_info.setText(info)
        if note is not None:
            self.start_note.setText(note)
            self.start_note.setVisible(bool(note))
        if self.page() != STARTING:
            self._page(STARTING)
        self._tick()
        self._fit()
        self.tick.start(1000)

    def set_starting_info(self, info: str):
        self.start_info.setText(info)
        self._fit()

    def _tick(self):
        s = int(time.monotonic() - self._t0)
        self.start_status.setText(f"Прошло {s // 60}:{s % 60:02d}")
        slow = s >= SLOW_SEC
        if slow != self.slow.isVisibleTo(self.slow.parentWidget()):
            self.slow.setVisible(slow)
            self.slow_btn.setVisible(slow)
            self._fit()

    def show_ready(self, title: str = "Tagid работает", auto_close: bool = True):
        self.ready_title.setText(title)
        self._page(READY)
        if auto_close:
            self.ready_timer.start(READY_CLOSE_MS)

    def show_error(self, text: str, title: str = "Tagid не запустился", can_restart: bool = True,
                   ask_logs: bool = True):
        self.err_title.setText(title)
        self.err_text.setText(text)
        self.err_logs.setVisible(ask_logs)
        self.restart_btn.setVisible(can_restart)
        self._page(ERROR)

    def set_progress(self, done: int, total: int, text: str):
        if self.page() != DOWNLOAD:
            self._page(DOWNLOAD)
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
        if self.page() != DOWNLOAD:
            self._page(DOWNLOAD)
        self.err.setText(f"Не получилось скачать: {msg}. Проверь интернет и нажми «Повторить» — "
                         "уже скачанное не пропадёт.")
        self.err.show()
        self.retry_btn.show()
        self._fit()

    def show_welcome(self):
        self._page(WELCOME)
        if not self.isVisible():
            self.popup()

    # ------------------------------------------------------------------ handlers
    def _retry(self):
        self.err.hide()
        self.retry_btn.hide()
        self.status.setText("Подключаюсь…")
        self._rate = (0.0, 0)
        self.on_retry()

    def _open_logs(self):
        try:
            os.startfile(self.log_dir)
        except OSError:
            pass

    def _cancel(self):
        self._closing_ok = True
        self.close()
        self.on_cancel()

    def _exit(self):
        self._closing_ok = True
        self.close()
        self.on_exit()

    def _restart(self):
        self._closing_ok = True
        self.close()
        self.on_restart()

    def _done(self):
        self._closing_ok = True
        self.close()

    def closeEvent(self, e):
        if not self._closing_ok:
            self._closing_ok = True
            if self.page() == DOWNLOAD:
                self.on_cancel()  # closing the download window = cancel
            elif self.page() == ERROR:
                self.on_exit()  # nothing to keep running
        self.tick.stop()
        self.ready_timer.stop()
        super().closeEvent(e)
