# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""Frameless desktop window chrome, error dialogs, and MainWindow shell.

Split out of ui.qtui. Reads theme globals and helpers through the live
``ui.qtui`` module (D47) so tests that monkeypatch ``qtui.anim_enabled``,
``qtui._show_native_failure``, or ``qtui._show_engine_unavailable`` take
effect immediately.
"""

import contextlib
import os

from PySide6.QtCore import QEvent, QPropertyAnimation, Qt
from PySide6.QtGui import QIcon, QPixmap, QRegion
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

import eventlog
from engines import native
from session.SBA import (
    _az_engine_unavailable,
    board_report,
    engine_dependency_report,
    log,
    native_report,
    t,
)
from ui import qtui

_ORPHAN_WORKERS = []
_RESIZE_MARGIN = 6


def _show_native_failure(parent, detail=None):
    """Report an unusable native layer with the full diagnosis.

    native_report() carries the file list and the fix that applies to THIS
    install (rebuild for a checkout, re-download for a release package); detail
    is whatever the engine raised, shown only when the pre-flight check did not
    already explain the failure.
    """
    report = native_report()
    body = report["text"] if report is not None else (detail or "")
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Critical)
    box.setWindowTitle(t("Cannot start the game", "無法開始遊戲"))
    box.setText(t("The native engine did not load.", "原生引擎未載入。"))
    box.setInformativeText(body)
    if detail:
        box.setDetailedText(detail)
    box.setStandardButtons(QMessageBox.Ok)
    box.exec()


def _show_engine_unavailable(parent, report):
    """Report one engine being unusable while the rest of the install is fine.

    A separate dialog from _show_native_failure because the consequence is
    different: the native layer breaks whole modes, this breaks one engine
    choice and leaves every other engine working. Saying "the native engine
    did not load" here would be false and would send the user after the wrong
    problem.
    """
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Warning)
    box.setWindowTitle(t("Engine unavailable", "引擎不可用"))
    box.setText(
        t(
            "This install cannot run the engine you picked.",
            "此安裝無法執行你選擇的引擎。",
        )
    )
    box.setInformativeText(report["text"])
    box.setStandardButtons(QMessageBox.Ok)
    box.exec()


def _app_icon():
    """Load the bundled SBA desktop icon (empty QIcon if missing)."""
    path = os.path.join(qtui.ROOT, "static", "icons", "app-icon.png")
    return QIcon(path) if os.path.isfile(path) else QIcon()


def _resize_edges(pos, size, margin=_RESIZE_MARGIN):
    """Return the Qt.Edges bitmask when `pos` lies within `margin` px of the window rim."""
    edges = Qt.Edges()
    x, y = int(pos.x()), int(pos.y())
    w, h = size.width(), size.height()
    if x < margin:
        edges |= Qt.LeftEdge
    elif x >= w - margin:
        edges |= Qt.RightEdge
    if y < margin:
        edges |= Qt.TopEdge
    elif y >= h - margin:
        edges |= Qt.BottomEdge
    return edges


def _edge_cursor(edges):
    """Map an active resize edge bitmask to the matching cursor shape."""
    horiz = bool(edges & (Qt.LeftEdge | Qt.RightEdge))
    vert = bool(edges & (Qt.TopEdge | Qt.BottomEdge))
    if horiz and vert:
        same = bool((edges & Qt.LeftEdge) and (edges & Qt.TopEdge)) or bool(
            (edges & Qt.RightEdge) and (edges & Qt.BottomEdge)
        )
        return Qt.SizeFDiagCursor if same else Qt.SizeBDiagCursor
    if horiz:
        return Qt.SizeHorCursor
    if vert:
        return Qt.SizeVerCursor
    return None


class TitleBar(QFrame):
    """Theme-aware frameless window title bar with drag, double-click maximize,
    and square-corner minimize / maximize / close controls."""

    def __init__(self, window):
        super().__init__(window)
        self._window = window
        self._press_pos = None
        self._drag_offset = None
        self.setObjectName("titleBar")
        self.setFixedHeight(34)

        row = QHBoxLayout(self)
        row.setContentsMargins(10, 0, 0, 0)
        row.setSpacing(8)

        icon_path = os.path.join(qtui.ROOT, "static", "icons", "app-icon.png")
        if os.path.isfile(icon_path):
            icon_lbl = QLabel()
            pix = QPixmap(icon_path).scaled(18, 18, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            icon_lbl.setPixmap(pix)
            icon_lbl.setFixedSize(18, 18)
            row.addWidget(icon_lbl)

        self.title_label = QLabel(f"SBA // {t('ULTIMATE TIC TAC TOE', '終極井字棋')}")
        self.title_label.setObjectName("titleBarText")
        row.addWidget(self.title_label)
        row.addStretch(1)

        self.min_btn = self._make_btn("─", "winBtn", t("Minimize", "最小化"))
        self.max_btn = self._make_btn("□", "winBtn", t("Maximize", "最大化"))
        self.close_btn = self._make_btn("✕", "winCloseBtn", t("Close", "關閉"))
        self.min_btn.clicked.connect(window.showMinimized)
        self.max_btn.clicked.connect(self._toggle_maximize)
        self.close_btn.clicked.connect(window.close)
        for btn in (self.min_btn, self.max_btn, self.close_btn):
            row.addWidget(btn)

    def _make_btn(self, glyph, obj_name, tip):
        btn = QPushButton(glyph)
        btn.setObjectName(obj_name)
        btn.setFixedSize(44, 34)
        btn.setFocusPolicy(Qt.NoFocus)
        btn.setToolTip(tip)
        return btn

    def _toggle_maximize(self):
        self._window.toggle_maximize()

    def sync_maximized(self, is_max):
        self.max_btn.setText("❐" if is_max else "□")
        self.max_btn.setToolTip(t("Restore", "還原") if is_max else t("Maximize", "最大化"))

    def mousePressEvent(self, event):
        pos = event.globalPosition().toPoint()
        if event.button() == Qt.LeftButton and not self._window.resize_edges_at(pos):
            self._press_pos = pos
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if not (event.buttons() & Qt.LeftButton):
            return super().mouseMoveEvent(event)

        pos = event.globalPosition().toPoint()
        if self._press_pos is not None:
            event.accept()
            if (pos - self._press_pos).manhattanLength() < QApplication.startDragDistance():
                return

            window = self._window
            offset = self._press_pos - window.frameGeometry().topLeft()
            self._press_pos = None
            if window.is_window_maximized():
                x_fraction = offset.x() / window.width()
                window.toggle_maximize()
                offset.setX(round(x_fraction * window.width()))
                window.move(pos - offset)

            handle = window.windowHandle()
            if handle is not None and handle.startSystemMove():
                return
            self._drag_offset = offset

        if self._drag_offset is not None:
            self._window.move(pos - self._drag_offset)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._press_pos = None
            self._drag_offset = None
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton and not self._window.resize_edges_at(
            event.globalPosition().toPoint()
        ):
            self._press_pos = None
            self._drag_offset = None
            self._toggle_maximize()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self._maximized = False
        self._normal_geo = None
        self._resize_cursor = None
        self.setWindowFlags(
            Qt.Window
            | Qt.FramelessWindowHint
            | Qt.WindowMinimizeButtonHint
            | Qt.WindowMaximizeButtonHint
        )
        self.setAttribute(Qt.WA_Hover, True)
        self.setWindowTitle(t("Ultimate Tic Tac Toe", "終極井字棋"))
        self.setWindowIcon(_app_icon())
        qtui.load_app_font()
        # the window's own sheet outranks the application's — set_theme
        # moves this one too
        self.setStyleSheet(qtui.QSS)
        self.shell = QWidget()
        self.shell.setObjectName("framelessShell")
        self._shell_layout = QVBoxLayout(self.shell)
        self._shell_layout.setContentsMargins(1, 1, 1, 1)
        self._shell_layout.setSpacing(0)
        self.title_bar = TitleBar(self)
        self._shell_layout.addWidget(self.title_bar)

        self.stack = QStackedWidget()
        from ui.qt_game import GamePage
        from ui.qt_lab import EnginePage
        from ui.qt_pages import MenuPage, SettingsPage

        self.menu_page = MenuPage()
        self.game_page = GamePage()
        self.settings_page = SettingsPage()
        self.lab_page = EnginePage()
        self.menu_page.start_requested.connect(self.start_game)
        self.menu_page.settings_requested.connect(self.show_settings)
        self.menu_page.lab_requested.connect(self.show_lab)
        self.game_page.back_requested.connect(self.show_menu)
        self.settings_page.back_requested.connect(self.show_menu)
        self.lab_page.back_requested.connect(self.show_menu)
        self.stack.addWidget(self.menu_page)
        self.stack.addWidget(self.game_page)
        self.stack.addWidget(self.settings_page)
        self.stack.addWidget(self.lab_page)
        self._shell_layout.addWidget(self.stack, 1)
        self.setCentralWidget(self.shell)
        # Reserve the outer pixels above the content so even a button at a
        # corner sends resize presses to the window instead of handling them.
        self._resize_rim = QWidget(self)
        self._resize_rim.raise_()
        self.resize(1024, 740)

    def is_window_maximized(self):
        return self._maximized or self.isMaximized() or self.isFullScreen()

    def _apply_maximized_chrome(self, is_max):
        m = 0 if is_max else 1
        self._shell_layout.setContentsMargins(m, m, m, m)
        self.title_bar.sync_maximized(is_max)
        self._resize_rim.setVisible(not is_max)
        if is_max and self._resize_cursor is not None:
            self._resize_cursor = None
            self.unsetCursor()

    def toggle_maximize(self):
        """Toggle between normal geometry and the screen's available work area.
        Avoids Qt/Windows promoting frameless `showMaximized()` into
        `WindowFullScreen` (which covers the taskbar and breaks 1-click restore)."""
        if self.is_window_maximized():
            self._maximized = False
            if self.isMaximized() or self.isFullScreen():
                self.showNormal()
            if self._normal_geo is not None:
                self.setGeometry(self._normal_geo)
            self._apply_maximized_chrome(False)
            return
        self._normal_geo = self.geometry()
        self._maximized = True
        screen = self.screen() or QApplication.primaryScreen()
        if screen is not None:
            self.setGeometry(screen.availableGeometry())
        else:
            self.showMaximized()
        self._apply_maximized_chrome(True)

    def changeEvent(self, event):
        if event.type() == QEvent.WindowStateChange:
            is_max = self.is_window_maximized()
            self._apply_maximized_chrome(is_max)
        super().changeEvent(event)

    def event(self, ev):
        if ev.type() == QEvent.HoverMove and not self.is_window_maximized():
            cursor = _edge_cursor(_resize_edges(ev.position(), self.size()))
            if cursor != self._resize_cursor:
                self._resize_cursor = cursor
                if cursor is not None:
                    self.setCursor(cursor)
                else:
                    self.unsetCursor()
        return super().event(ev)

    def resize_edges_at(self, global_pos):
        if self.is_window_maximized():
            return Qt.Edges()
        return _resize_edges(self.mapFromGlobal(global_pos), self.size())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        rect = self.rect()
        m = _RESIZE_MARGIN
        self._resize_rim.setGeometry(rect)
        self._resize_rim.setMask(QRegion(rect) - QRegion(rect.adjusted(m, m, -m, -m)))

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            edges = self.resize_edges_at(event.globalPosition().toPoint())
            if edges:
                handle = self.windowHandle()
                if handle is not None:
                    handle.startSystemResize(edges)
                event.accept()
                return
        super().mousePressEvent(event)

    def start_game(self, session):
        # Three pre-flights, narrowest last, so each refusal names the real
        # problem instead of the most general one.
        #
        # 1. The board itself. Only Ultimate needs a native library to exist at
        #    all, and only sba_game — a game of Random vs Basic on Ultimate
        #    plays fine without the search core, so this must not consult
        #    native_report() (which asks for both).
        report = board_report(session.get("game_type"))
        if report is not None:
            log.error("cannot start the game: %s", " ".join(report["missing"]))
            eventlog.log_error("qt", category="native", message=report["summary"])
            qtui._show_native_failure(self, report["text"])
            return
        # 2. The engines that cannot run without the native engine. This is
        #    the case the whole-mode check missed: on Normal the board builds
        #    fine, so the old pre-flight let Minimax through and the raise
        #    landed in AIWorker on the first move. Only Random is exempt.
        if not native.available():
            report = engine_dependency_report(session)
            if report is not None:
                log.error("cannot start the game: %s", " ".join(report["missing"]))
                eventlog.log_error("qt", category="native", message=report["summary"])
                qtui._show_engine_unavailable(self, report)
                return
        # 3. AlphaZero, which needs torch and a checkpoint rather than a
        #    library. Checked per seat: CvC has two computers and either one
        #    failing is enough.
        report = _az_engine_unavailable(session)
        if report is not None:
            log.error("cannot start the game: %s", " ".join(report["missing"]))
            eventlog.log_error("qt", category="alphazero", message=report["summary"])
            qtui._show_engine_unavailable(self, report)
            return
        try:
            self.game_page.start_session(session)
        except RuntimeError as exc:
            # A missing native library reaches here as a plain RuntimeError;
            # letting it escape a Qt slot only prints to stderr, which a
            # packaged user never sees — the menu just sits there looking
            # broken. native_report() names the file and the way out.
            log.error("cannot start the game: %s", exc)
            eventlog.log_error("qt", category="native", message=str(exc))
            qtui._show_native_failure(self, str(exc))
            return
        self._switch_page(self.game_page)

    def show_menu(self):
        # Re-read the native layer on every return to the menu: running
        # `dev.py build` in another window and coming back should clear the
        # strip without restarting the app.
        self.game_page.stop_timers()
        self.menu_page.native_banner.refresh()
        self.menu_page.refresh_engine_status()
        self._switch_page(self.menu_page)

    def show_settings(self):
        self.settings_page.refresh_values()
        self._switch_page(self.settings_page)

    def show_lab(self):
        # first entry auto-profiles; later entries keep the last measurement
        self.lab_page.ensure_profile()
        self._switch_page(self.lab_page)

    def closeEvent(self, event):
        # Terminate any in-flight native AZ IPC subprocess so blocked workers unblock fast.
        with contextlib.suppress(Exception):
            from az import rustinfer

            rustinfer.reset()
        self.settings_page.stop()
        self.lab_page.stop()
        self.game_page.stop_timers()
        for w in list(self.game_page.workers):
            if w.isRunning():
                w.requestInterruption()
                if not w.wait(3000):
                    with contextlib.suppress(RuntimeError, TypeError):
                        w.disconnect()
                    w.setParent(None)
                    _ORPHAN_WORKERS.append(w)
                    w.finished.connect(
                        lambda t=w: _ORPHAN_WORKERS.remove(t) if t in _ORPHAN_WORKERS else None
                    )
        super().closeEvent(event)

    def _switch_page(self, page):
        """Fade the page in (instant when Reduce Motion is enabled)."""
        prev_page = self.stack.currentWidget()
        prev_anim = getattr(self, "_page_anim", None)
        self._page_anim = None
        if prev_anim is not None:
            if prev_anim.state() != QPropertyAnimation.Stopped:
                prev_anim.stop()
            prev_anim.deleteLater()
        if prev_page is not None and prev_page is not page:
            prev_page.setGraphicsEffect(None)
        self.stack.setCurrentWidget(page)
        if not qtui.anim_enabled():
            page.setGraphicsEffect(None)
            return
        effect = QGraphicsOpacityEffect(page)
        page.setGraphicsEffect(effect)
        anim = QPropertyAnimation(effect, b"opacity", self)
        anim.setDuration(280)
        anim.setStartValue(0.0)
        anim.setEndValue(1.0)
        anim.finished.connect(
            lambda: page.setGraphicsEffect(None) if page.graphicsEffect() is effect else None
        )
        self._page_anim = anim
        anim.start()
