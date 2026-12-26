# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""Self-drawn win-rate chart widget tests (replaces PySide6.QtCharts)."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

pytestmark = pytest.mark.ui

try:
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QEvent, QPointF, Qt  # noqa: E402
    from PySide6.QtGui import QColor, QMouseEvent  # noqa: E402
    from PySide6.QtWidgets import QApplication  # noqa: E402
except ImportError as exc:  # pragma: no cover - GL-less environments
    pytest.skip(f"PySide6/OpenGL stack unavailable: {exc}", allow_module_level=True)

from ui import qtui  # noqa: E402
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


def test_chart_mutations_request_repaints():
    """Series/axis edits must schedule a view repaint like QChartView did."""
    _qapp()
    view, line, dot = _view()
    x_axis = view._x_axis()
    y_axis = view._y_axis()
    calls = []
    view.update = lambda *a, **k: calls.append(1)  # instance shadow of QWidget.update

    chart = view._chart
    before = chart._revision
    line.append(1, 51)
    dot.append(1, 51)
    x_axis.setRange(0, 40)
    y_axis.setTickCount(6)
    assert chart._revision > before
    assert len(calls) >= 4

    calls.clear()
    x_axis.setRange(0, 40)  # unchanged range is a no-op
    assert calls == []
    line.clear()
    assert len(calls) == 1


def test_chart_layout_reserves_rows_for_titles_and_labels():
    """Axis titles and tick labels get separate rows — no overlap at the
    sizes the game page actually gives the chart."""
    _qapp()
    chart = Chart()
    xs = ValueAxis()
    xs.setRange(0, 30)
    xs.setTickCount(11)
    xs.setTitleText("Step")
    ys = ValueAxis()
    ys.setRange(0, 100)
    ys.setTitleText("%")
    chart.addAxis(xs, Qt.AlignBottom)
    chart.addAxis(ys, Qt.AlignLeft)
    view = ChartView(chart)
    view.resize(340, 200)
    plot, geom = view._layout()
    # bottom: tick-label row + title row + gaps stay below the plot
    assert 200 - plot.bottom() >= 7 + 2 * geom.label_h + 3
    # left: rotated y title strip + widest y label stay left of the plot
    assert plot.left() >= 4 + geom.label_h + 4 + geom.metrics.horizontalAdvance("100") + 6
    # top: half a tick label fits above the plot so "100" is never clipped
    assert plot.top() >= geom.label_h / 2


def test_chart_area_fill_tints_pixels_under_the_line():
    """setAreaFill paints the gradient wash between the polyline and x axis."""
    _qapp()
    chart = Chart()
    xs = ValueAxis()
    xs.setRange(0, 10)
    ys = ValueAxis()
    ys.setRange(0, 100)
    chart.addAxis(xs, Qt.AlignBottom)
    chart.addAxis(ys, Qt.AlignLeft)
    line = LineSeries()
    line.append(0, 80)
    line.append(10, 80)
    chart.addSeries(line)
    view = ChartView(chart)
    view.resize(320, 200)
    before = view.grab().toImage()
    line.setAreaFill(True)
    assert line.areaFill() is True
    after = view.grab().toImage()
    plot, _geom = view._layout()
    probe = view._map_point(5, 60, plot)
    px, py = int(probe.x()), int(probe.y())
    assert before.pixelColor(px, py) != after.pixelColor(px, py)


def test_scatter_circle_marker_paints_solid_dot():
    _qapp()
    view, _line, dot = _view()
    dot.setMarkerShape(ScatterSeries.MarkerShapeCircle)
    img = view.grab().toImage()
    plot = view._plot_rect()
    c = view._map_point(10, 62, plot)
    assert img.pixelColor(int(round(c.x())), int(round(c.y()))) == QColor(qtui.PAL["hist_dot"])


def test_chart_hover_scrubs_by_x_column_anywhere_in_plot():
    """Hover/click read only the cursor's x inside the plot rect, not the
    distance to the line."""
    _qapp()
    view, _line, _dot = _view()
    plot = view._plot_rect()
    target = view._map_point(10, 62, plot)
    # cursor far above the point vertically, same x column
    top = QPointF(target.x(), plot.top() + 2.0)
    hit = view._nearest_point(top)
    assert hit is not None and hit[2] == 10
    view.mouseMoveEvent(_mouse(QEvent.MouseMove, top))
    assert view._hover is not None and view._hover[1] == 10
    clicked = []
    view.point_clicked.connect(clicked.append)
    view.mousePressEvent(_mouse(QEvent.MouseButtonPress, top, Qt.LeftButton, Qt.LeftButton))
    assert clicked == [10]
    # between two steps, whichever x column is closer wins
    x5 = view._map_point(5, 0, plot).x()
    assert view._nearest_point(QPointF(x5 - 1, plot.center().y()))[2] == 0
    assert view._nearest_point(QPointF(x5 + 1, plot.center().y()))[2] == 10
    # outside the plot frame nothing is picked
    assert view._nearest_point(QPointF(plot.left() - 8, plot.center().y())) is None
    assert view._nearest_point(QPointF(plot.center().x(), plot.bottom() + 12)) is None


def test_series_turning_points_ignore_small_wiggles():
    line = LineSeries()
    line.setTurningPoints(True, min_swing=15.0)
    for x, y in (
        (0, 50),
        (1, 100),
        (2, 0),
        (3, 95),  # peak 100 -> 95 below 0? no: rise 95 from 0 >= 15 -> min confirmed first
        (4, 100),
        (5, 90),  # 100 -> 90 is only 10: not a confirmed reversal
        (6, 0),
    ):
        line.append(x, y)
    turns = line.turningPoints()
    assert turns == [
        (1, 100.0, "max"),
        (2, 0.0, "min"),
        (4, 100.0, "max"),
    ]  # the drop to 0 at x=6 is still the open leg, so not confirmed yet
    assert line.turningPointsEnabled() is True
    line.setTurningPoints(False)
    assert line.turningPointsEnabled() is False
    assert line.turningPoints() == []
    assert line.turningPoints(min_swing=15.0)[0] == (1, 100.0, "max")


def test_chart_current_marker_repaints_and_anchors_tag():
    _qapp()
    view, _line, _dot = _view()
    before = view.grab().toImage()
    calls = []
    view.update = lambda *a, **k: calls.append(1)
    view.set_current(10, "10 · ✕ B2 (1,2)")
    assert view.current() == (10.0, "10 · ✕ B2 (1,2)")
    assert calls == [1]
    assert view._find_current_point(view._plot_rect()) is not None
    mark = view.grab().toImage()
    assert mark != before  # tag card + accent axis tick paint


def test_chart_tooltip_draws_multiline_text():
    _qapp()
    view, _line, _dot = _view()
    view.set_tooltip_formatter(lambda x, y: "10 · ✕ B2 (1,2)\nX win rate 62%  (+12)")
    plot = view._plot_rect()
    pos = view._map_point(10, 62, plot)
    view.mouseMoveEvent(_mouse(QEvent.MouseMove, pos))
    assert view._hover is not None
    assert "\n" in view._hover_text(10, 62)
    assert not view.grab().toImage().isNull()


def test_game_page_chart_tag_and_tooltip_follow_history():
    """The live step tag / hover card reuse the history row text and add the
    per-move win-rate delta (so a move that flips the eval is readable)."""
    _qapp()
    from core.game import NormalGame
    from session.SBA import new_session

    page = qtui.GamePage()
    s = new_session()
    s["game_type"] = "normal"
    s["mode"] = "pvp"
    s["moves"] = [4, 2]
    s["history"] = [(0.5, 0.0, 0.5), (0.6, 0.0, 0.4), (1.0, 0.0, 0.0)]
    page.session = s
    page.game = NormalGame()
    s["game"] = page.game  # later theme switches call apply_theme -> refresh()
    page.step_idx = 2
    page._render_history()
    assert page.hist_x_series.turningPointsEnabled() is True
    assert page.hist_x_series.directionMode() == qtui.chart_direction()
    assert page.hist_chart_view.current() == (2.0, "02 · ○ (1,3)")
    mover = page.hist_chart_view.sideMarks()
    assert callable(mover)
    assert [mover(k) for k in (0, 1, 2, 3)] == [None, "X", "O", None]
    assert page._chart_swing_label(2, -100.0) == "02 · ○ (1,3) -100"
    tip = page._chart_tooltip(2, 100.0)
    assert tip.startswith("02 · ○ (1,3)\n")
    assert "100%" in tip and "(+40)" in tip
    assert page._chart_tooltip(0, 50.0).startswith("00 · ")
    assert page._chart_tooltip(99, 50.0).splitlines()[0] == "99"
    page.deleteLater()
    _qapp().processEvents()


def _best_color_distance(img, pt, target):
    best = 10**9
    for dx in range(-2, 3):
        for dy in range(-2, 3):
            c = img.pixelColor(int(round(pt.x())) + dx, int(round(pt.y())) + dy)
            d = (
                abs(c.red() - target.red())
                + abs(c.green() - target.green())
                + abs(c.blue() - target.blue())
            )
            best = min(best, d)
    return best


def test_chart_direction_modes_paint_theme_and_green_red():
    """'none' keeps the series pen; 'theme' paints rising X / falling O;
    'green_red' paints rising chart_up / falling chart_down (and the wash
    follows the leg colour)."""
    _qapp()
    from PySide6.QtGui import QPen

    chart = Chart()
    xs = ValueAxis()
    xs.setRange(0, 20)
    ys = ValueAxis()
    ys.setRange(0, 100)
    chart.addAxis(xs, Qt.AlignBottom)
    chart.addAxis(ys, Qt.AlignLeft)
    line = LineSeries()
    line.setPen(QPen(QColor("#888888"), 2))
    for x, y in ((0, 20), (10, 80), (20, 20)):
        line.append(x, y)
    chart.addSeries(line)
    view = ChartView(chart)
    view.resize(360, 220)
    plot = view._plot_rect()
    up_pt = view._map_point(5, 50, plot)
    down_pt = view._map_point(15, 50, plot)
    assert line.directionMode() == "none"
    plain = view.grab().toImage()
    assert _best_color_distance(plain, up_pt, QColor("#888888")) < _best_color_distance(
        plain, up_pt, QColor(qtui.PAL["x"])
    )
    assert _best_color_distance(plain, up_pt, QColor("#888888")) < _best_color_distance(
        plain, up_pt, QColor(qtui.PAL["chart_up"])
    )
    for mode, up_key, down_key in (
        ("theme", "x", "o"),
        ("green_red", "chart_up", "chart_down"),
    ):
        line.setDirectionMode(mode)
        assert line.directionMode() == mode
        img = view.grab().toImage()
        assert _best_color_distance(img, up_pt, QColor(qtui.PAL[up_key])) <= 90
        assert _best_color_distance(img, down_pt, QColor(qtui.PAL[down_key])) <= 90
    with pytest.raises(ValueError):
        line.setDirectionMode("bogus")
    line.setDirectionMode(None)
    assert line.directionMode() == "none"


def test_segment_directions_carry_over_flat_steps():
    dirs = ChartView._segment_dirs(
        [(0, 50.0), (1, 50.0), (2, 80.0), (3, 80.0), (4, 20.0), (5, 20.0), (6, 90.0)]
    )
    assert dirs == [1, 1, 1, -1, -1, 1]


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


def test_chart_side_band_reserves_a_row_and_paints_movers():
    """Move-side band: ✕/○ per recorded step under the baseline, and the
    tick labels shift down so nothing overlaps the new row."""
    _qapp()
    view, _line, _dot = _view()
    plot_before, _ = view._layout()
    sides = {1: "X", 2: "O", 3: "X", 4: "O"}
    view.set_side_marks(sides.get)
    assert view.sideMarks() == sides.get
    plot, geom = view._layout()
    assert plot.bottom() <= plot_before.bottom() - geom.side_h + 1e-6
    steps = view._side_steps(plot)
    assert [(k, side) for k, side, _x in steps] == [
        (1, "X"),
        (2, "O"),
        (3, "X"),
        (4, "O"),
    ]
    assert steps[0][2] < steps[1][2] < steps[2][2] < steps[3][2]

    def _band_ink_distance(image, cx, ink):
        # whole glyph cell: independent of which font supplies the glyph
        half = max(4, int(geom.side_metrics.horizontalAdvance("✕")))
        top = int(round(plot.bottom() + 3.0))
        return [
            _best_color_distance(image, QPointF(px, py), ink)
            for px in range(int(round(cx)) - half, int(round(cx)) + half + 1)
            for py in range(top, top + geom.side_h + 1)
        ]

    img = view.grab().toImage()
    # 250, not 200: the band glyphs are font-provided (✕/○), and AA stroke
    # peaks land lighter under DejaVu (Ubuntu runners measured 228) than
    # under Segoe UI Symbol (Windows, ~150). An unpainted cell still scores
    # 600+ (white vs ink), so the headroom stays diagnostic.
    for _k, side, x in steps[:2]:
        ink = QColor(qtui.PAL["x_ink"] if side == "X" else qtui.PAL["o_ink"])
        assert min(_band_ink_distance(img, x, ink)) <= 250
    # the current-step glyph uses the accent tone
    view.set_current(2, "02 · ○")
    img2 = view.grab().toImage()
    assert min(_band_ink_distance(img2, steps[1][2], QColor(qtui.PAL["hist_dot"]))) <= 250
    # clearing the provider restores the old plot rect
    view.set_side_marks(None)
    assert view._layout()[0].bottom() > plot.bottom() + geom.side_h - 1e-6


def _turn_chart():
    _qapp()
    from PySide6.QtGui import QPen

    chart = Chart()
    xs = ValueAxis()
    xs.setRange(0, 10)
    xs.setTickCount(11)
    ys = ValueAxis()
    ys.setRange(0, 100)
    chart.addAxis(xs, Qt.AlignBottom)
    chart.addAxis(ys, Qt.AlignLeft)
    line = LineSeries()
    line.setPen(QPen(QColor("#888888"), 2))
    for x, y in ((0, 50), (1, 100), (2, 0), (3, 100), (4, 0)):
        line.append(x, y)
    line.setTurningPoints(True, min_swing=15.0)
    chart.addSeries(line)
    view = ChartView(chart)
    view.resize(420, 240)
    return view, line


def test_chart_turning_point_labels_show_value_chips():
    """Peaks/valleys get a value chip inside the plot: peaks label below the
    diamond, valleys above, all clamped inside the plot rect."""
    view, line = _turn_chart()
    view._card_rects = []
    labels = view.turningLabels()
    assert [text for text, _rect in labels] == ["100%", "0%", "100%"]
    plot, _geom = view._layout()
    for (text, rect), (x, y, kind) in zip(labels, line.turningPoints(), strict=True):
        assert text == f"{y:.0f}%"
        assert plot.left() <= rect.left() and rect.right() <= plot.right() + 0.01
        assert plot.top() <= rect.top() and rect.bottom() <= plot.bottom() + 0.01
        pt = view._map_point(x, y, plot)
        if kind == "max":
            assert rect.top() >= pt.y() + 4.0
        else:
            assert rect.bottom() <= pt.y() - 4.0
    img = view.grab().toImage()
    assert not img.isNull()
    assert len(view._card_rects) == 3  # the three chips were recorded


def test_chart_max_swing_highlights_largest_step_and_colors_direction():
    """maxSwing picks the largest consecutive-step |Δ| (not whole-span gaps)
    and the badge + halo use chart_up / chart_down by sign."""
    _qapp()
    from PySide6.QtGui import QPen

    chart = Chart()
    xs = ValueAxis()
    xs.setRange(0, 10)
    ys = ValueAxis()
    ys.setRange(0, 100)
    chart.addAxis(xs, Qt.AlignBottom)
    chart.addAxis(ys, Qt.AlignLeft)
    line = LineSeries()
    line.setPen(QPen(QColor("#888888"), 2))
    for x, y in ((0, 50), (1, 60), (2, 10), (3, 95), (4, 90)):
        line.append(x, y)
    chart.addSeries(line)
    view = ChartView(chart)
    view.resize(420, 240)
    assert view.maxSwing() == (2.0, 10.0, 3.0, 95.0, 85.0)
    plain = view.grab().toImage()  # formatter unset: no badge/halo painted
    calls = []

    def _fmt(step, delta):
        calls.append((step, delta))
        return f"{int(step):02d} {delta:+.0f}"

    view.set_swing_formatter(_fmt)
    assert view.swingFormatter() is _fmt
    img = view.grab().toImage()
    assert calls and calls[0] == (3.0, 85.0)
    plot = view._plot_rect()
    dest = view._map_point(3, 95, plot)
    assert _best_color_distance(img, dest, QColor(qtui.PAL["chart_up"])) <= 90
    assert _best_color_distance(plain, dest, QColor(qtui.PAL["chart_up"])) > 90

    # a falling swing paints chart_down at its destination
    calls.clear()
    line.clear()
    for x, y in ((0, 90), (1, 10), (2, 5)):
        line.append(x, y)
    assert view.maxSwing() == (0.0, 90.0, 1.0, 10.0, -80.0)
    img2 = view.grab().toImage()
    assert calls and calls[0] == (1.0, -80.0)
    down_pt = view._map_point(1, 10, plot)
    assert _best_color_distance(img2, down_pt, QColor(qtui.PAL["chart_down"])) <= 90

    # non-consecutive points (skipped steps) and flat lines yield no swing
    line.clear()
    line.append(0, 10)
    line.append(3, 90)
    assert view.maxSwing() is None
    line.clear()
    line.append(0, 50)
    line.append(1, 50)
    assert view.maxSwing() is None


def test_finished_game_whole_curve_view_persists_until_new_game(monkeypatch):
    """Once a finished game compresses the chart, rewinding and branching
    keep the whole-curve fit (the branch refits its new curve); only a new
    game returns to the sliding window."""
    _qapp()
    monkeypatch.setattr(qtui, "anim_enabled", lambda: False)
    from core.game import NormalGame, apply_move
    from session.SBA import history_point, new_session, replay_to

    page = qtui.GamePage()
    try:
        s = new_session()
        s["game_type"] = "normal"
        s["mode"] = "pvp"
        s["first_player"] = "human"
        s["assistant_enabled"] = False
        moves = [0, 3, 1, 4, 2]  # X completes the top row on step 5
        g = NormalGame()
        history = [history_point(g)]
        for mv in moves:
            apply_move(g, mv)
            history.append(history_point(g))
        assert g.is_over()
        s["moves"] = list(moves)
        s["history"] = history
        game, k = replay_to(s, len(moves))
        s["game"] = game
        page.session = s
        page.game = game
        page.step_idx = k
        page._render_history()
        page._chart_fit_all()
        assert page._chart_fit is True
        assert (page.hist_axis.min(), page.hist_axis.max()) == (0, 12)

        page.go_to_step(2)  # back inside the recorded game
        assert page.step_idx == 2 and not page.game.is_over()
        assert page._chart_fit is True
        assert (page.hist_axis.min(), page.hist_axis.max()) == (0, 12)

        page.on_cell_click(8)  # differs from recorded moves[2] == 1: branch
        assert s["moves"] == [0, 3, 8]
        assert page._chart_fit is True
        assert (page.hist_axis.min(), page.hist_axis.max()) == (0, 12)

        page.new_game()
        assert page._chart_fit is False
        assert (page.hist_axis.min(), page.hist_axis.max()) == (0, 30)
    finally:
        page.deleteLater()
        _qapp().processEvents()


def test_sliding_window_follows_the_rewind_cursor():
    """A long recorded game keeps its 30-step window glued to the cursor, so
    scrubbing back past the window's left edge scrolls the chart with it."""
    _qapp()
    from core.game import NormalGame
    from session.SBA import new_session

    page = qtui.GamePage()
    try:
        s = new_session()
        s["game_type"] = "normal"
        s["mode"] = "pvp"
        s["assistant_enabled"] = False
        s["moves"] = [0] * 50
        s["history"] = [(0.5, 0.0, 0.5)] * 51
        page.session = s
        page.game = NormalGame()
        s["game"] = page.game
        expected = {
            50: (20, 50),
            35: (5, 35),
            25: (0, 30),
            5: (0, 30),
        }
        for step, bounds in expected.items():
            page.step_idx = step
            page._render_history()
            assert (page.hist_axis.min(), page.hist_axis.max()) == bounds
    finally:
        page.deleteLater()
        _qapp().processEvents()
