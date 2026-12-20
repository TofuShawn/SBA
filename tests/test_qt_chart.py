# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""Self-drawn win-rate chart widget tests (replaces PySide6.QtCharts)."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

try:
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QEvent, Qt  # noqa: E402
    from PySide6.QtGui import QMouseEvent  # noqa: E402
    from PySide6.QtWidgets import QApplication  # noqa: E402
except ImportError as exc:  # pragma: no cover - GL-less environments
    pytest.skip(f"PySide6/OpenGL stack unavailable: {exc}", allow_module_level=True)

from ui.qt_chart import Chart, ChartView, LineSeries, ScatterSeries, ValueAxis  # noqa: E402

_QAPP = None


def _qapp():
    global _QAPP
    if _QAPP is None:
        _QAPP = QApplication.instance() or QApplication([])
    return _QAPP


def _view():
    chart = Chart()
    xs = ValueAxis()
    xs.setRange(0, 30)
    xs.setTickCount(11)
    ys = ValueAxis()
    ys.setRange(0, 100)
    chart.addAxis(xs, Qt.AlignBottom)
    chart.addAxis(ys, Qt.AlignLeft)
    line = LineSeries()
    line.append(0, 50)
    line.append(10, 62)
    chart.addSeries(line)
    dot = ScatterSeries()
    dot.setMarkerSize(10)
    dot.append(10, 62)
    chart.addSeries(dot)
    view = ChartView(chart)
    view.resize(420, 240)
    view.set_tooltip_formatter(lambda x, y: f"step {int(round(x))} = {y:.0f}%")
    return view, line, dot


def _mouse(event_type, pos, button=Qt.NoButton, buttons=Qt.NoButton):
    return QMouseEvent(event_type, pos, pos, button, buttons, Qt.NoModifier)


def test_chart_paints_series_and_axes():
    _qapp()
    view, _line, _dot = _view()
    img = view.grab().toImage()
    assert not img.isNull()
    assert img.width() == 420 and img.height() == 240


def test_chart_hover_tooltip_and_click_emit_step():
    _qapp()
    view, _line, _dot = _view()
    plot = view._plot_rect()
    hit = view._nearest_point(view._map_point(10, 62, plot))
    assert hit is not None
    pos = hit[4]
    view.mouseMoveEvent(_mouse(QEvent.MouseMove, pos))
    assert view._hover is not None
    assert view._hover_text(10, 62) == "step 10 = 62%"
    assert not view.grab().toImage().isNull()  # hover overlay paints cleanly

    clicked = []
    view.point_clicked.connect(clicked.append)
    view.mousePressEvent(_mouse(QEvent.MouseButtonPress, pos, Qt.LeftButton, Qt.LeftButton))
    assert clicked == [10]

    view.leaveEvent(QEvent(QEvent.Leave))
    assert view._hover is None
