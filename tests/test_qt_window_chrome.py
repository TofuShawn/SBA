# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
    from PySide6.QtGui import QMouseEvent, QWindow
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
except ImportError as exc:  # pragma: no cover - GL-less environments
    pytest.skip(f"PySide6/OpenGL stack unavailable: {exc}", allow_module_level=True)

from ui.qtui import MainWindow

pytestmark = pytest.mark.ui


@pytest.fixture
def window():
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.resize(700, 500)
    window.show()
    app.processEvents()
    yield window
    window.close()


def _drag_move(widget, pos):
    event = QMouseEvent(
        QEvent.MouseMove,
        QPointF(pos),
        QPointF(widget.mapToGlobal(pos)),
        Qt.NoButton,
        Qt.LeftButton,
        Qt.NoModifier,
    )
    QApplication.sendEvent(widget, event)


def test_title_click_and_double_click_when_maximized(window):
    normal = window.geometry()
    window.toggle_maximize()
    title = window.title_bar
    pos = QPoint(title.width() // 2, title.height() // 2)
    QTest.mouseClick(title, Qt.LeftButton, Qt.NoModifier, pos)
    assert window.is_window_maximized()
    QTest.mouseDClick(title, Qt.LeftButton, Qt.NoModifier, pos)
    assert not window.is_window_maximized()
    assert window.geometry() == normal


@pytest.mark.parametrize("maximized", [False, True])
def test_title_drag_starts_native_move_at_threshold(window, monkeypatch, maximized):
    moves = []
    monkeypatch.setattr(QWindow, "startSystemMove", lambda handle: moves.append(handle) or True)
    if maximized:
        window.toggle_maximize()
    title = window.title_bar
    pos = QPoint(title.width() // 2, title.height() // 2)
    threshold = QApplication.startDragDistance()

    QTest.mousePress(title, Qt.LeftButton, Qt.NoModifier, pos)
    _drag_move(title, pos + QPoint(threshold - 1, 0))
    assert window.is_window_maximized() is maximized
    assert not moves
    _drag_move(title, pos + QPoint(threshold, 0))
    assert not window.is_window_maximized()
    assert moves == [window.windowHandle()]
    QTest.mouseRelease(title, Qt.LeftButton)


def test_resize_reaches_native_window_from_all_edges_and_close_button(window, monkeypatch):
    resizes = []
    monkeypatch.setattr(
        QWindow, "startSystemResize", lambda handle, edges: resizes.append(edges) or True
    )
    right, bottom = window.width() - 2, window.height() - 2
    edges = [
        (QPoint(2, 2), Qt.LeftEdge | Qt.TopEdge),
        (QPoint(right // 2, 2), Qt.TopEdge),
        (QPoint(right, 2), Qt.RightEdge | Qt.TopEdge),
        (QPoint(right, bottom // 2), Qt.RightEdge),
        (QPoint(right, bottom), Qt.RightEdge | Qt.BottomEdge),
        (QPoint(right // 2, bottom), Qt.BottomEdge),
        (QPoint(2, bottom), Qt.LeftEdge | Qt.BottomEdge),
        (QPoint(2, bottom // 2), Qt.LeftEdge),
        (QPoint(2, 18), Qt.LeftEdge),
        (QPoint(window.width() - 3, 18), Qt.RightEdge),
    ]
    close = window.title_bar.close_btn
    corner = QPoint(right, 2)
    assert close.rect().contains(close.mapFrom(window, corner))
    assert window.childAt(corner) is window._resize_rim
    for pos, _ in edges:
        target = window.childAt(pos) or window
        local = target.mapFrom(window, pos)
        QTest.mouseClick(target, Qt.LeftButton, Qt.NoModifier, local)
    assert resizes == [expected for _, expected in edges]
    assert window.isVisible()

    QTest.mouseClick(window.title_bar.close_btn, Qt.LeftButton)
    assert not window.isVisible()


def test_close_button_corner_does_not_close_if_native_resize_is_unavailable(window, monkeypatch):
    monkeypatch.setattr(QWindow, "startSystemResize", lambda handle, edges: False)
    close = window.title_bar.close_btn
    pos = close.mapTo(window, QPoint(close.width() - 1, 1))
    target = window.childAt(pos)
    assert target is window._resize_rim
    local = target.mapFrom(window, pos)
    QTest.mouseMove(target, local)
    assert window.cursor().shape() == Qt.SizeBDiagCursor
    QTest.mouseClick(target, Qt.LeftButton, Qt.NoModifier, local)
    assert window.isVisible()

    window.toggle_maximize()
    QApplication.processEvents()
    local = QPoint(close.width() - 1, 1)
    pos = close.mapTo(window, local)
    assert window.childAt(pos) is close
    QTest.mouseClick(close, Qt.LeftButton, Qt.NoModifier, local)
    assert not window.isVisible()
