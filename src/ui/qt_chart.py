# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""Compact self-drawn chart primitives (replaces PySide6.QtCharts).

QtCharts ships only in ``pyside6-addons``, which drags in QtWebEngine and
friends (~650 MB on disk) for one small line plot. These classes preserve
the small ``QChart`` / ``QLineSeries`` / ``QScatterSeries`` / ``QValueAxis``
surface that ``ui.qt_game`` uses and paint the chart directly with QPainter.

Like the QtCharts classes they replace, mutating a series or axis notifies
every attached view so the chart repaints on its own after data or range
changes (including the end-of-game range animation).
"""

import contextlib
import math
import weakref
from collections import namedtuple

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetrics,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
)
from PySide6.QtWidgets import QWidget

from ui import qtui

# Layout snapshot shared by paintEvent / hit testing:
# plot rect, label font, its metrics, axis titles and one label row height.
_Geom = namedtuple("_Geom", "font metrics label_h x_title y_title side_font side_metrics side_h")


def _zigzag(points, min_swing):
    """Confirmed turning points of a polyline ``(x, y)`` with a minimum swing.

    A peak/valley is only confirmed once the curve reverses by at least
    ``min_swing`` in y from that extreme; smaller wiggles are treated as noise
    and never reported. Returns ``[(x, y, "max" | "min"), ...]``.
    """
    if len(points) < 3:
        return []
    wait = max(1e-9, float(min_swing))
    turns = []
    direction = 0  # 0 = no leg yet, 1 = up (looking for a peak), -1 = down
    cand = 0
    for i in range(1, len(points)):
        y = points[i][1]
        cy = points[cand][1]
        if direction == 0:
            if abs(y - cy) < wait:
                continue
            direction = 1 if y > cy else -1
            cand = i
            continue
        up = direction > 0
        still_extending = y > cy if up else y < cy
        if still_extending:
            cand = i
            continue
        swing = cy - y if up else y - cy
        if swing >= wait:
            turns.append((points[cand][0], cy, "max" if up else "min"))
            direction = -direction
            cand = i
    return turns


class _Notifier:
    """Lets a series/axis tell its chart that it changed."""

    _on_change = None

    def _notify(self):
        cb = self._on_change
        if cb is not None:
            cb()


class LineSeries(_Notifier):
    """Polyline series: name, pen, points, append/clear."""

    def __init__(self, name=""):
        self._name = name
        self._points = []
        self._pen = QPen(QColor("#888888"))
        self._points_visible = False
        self._interactive = True
        self._area_fill = False
        self._turn_points = False
        self._turn_swing = 15.0
        self._turns_cache = None  # (swing, [(x, y, kind), ...])
        self._direction_mode = "none"

    DIRECTION_MODES = ("none", "theme", "green_red")

    def setName(self, name):
        self._name = name

    def name(self):
        return self._name

    def clear(self):
        self._points.clear()
        self._turns_cache = None
        self._notify()

    def append(self, x, y):
        self._points.append((float(x), float(y)))
        self._turns_cache = None
        self._notify()

    def points(self):
        return list(self._points)

    def setAreaFill(self, on):
        """Fill the area between the polyline and the axis with a gradient."""
        self._area_fill = bool(on)
        self._notify()

    def areaFill(self):
        return self._area_fill

    def setDirectionMode(self, mode):
        """Slope colouring: 'none' (series pen), 'theme' (X rising / O
        falling) or 'green_red' (``chart_up`` rising / ``chart_down``
        falling)."""
        mode = "none" if mode is None else str(mode)
        if mode not in self.DIRECTION_MODES:
            raise ValueError(f"unknown direction mode: {mode!r}")
        self._direction_mode = mode
        self._notify()

    def directionMode(self):
        return self._direction_mode

    def setTurningPoints(self, on, min_swing=15.0):
        """Mark confirmed peaks/valleys (reversals of at least min_swing %)."""
        self._turn_points = bool(on)
        self._turn_swing = float(min_swing)
        self._turns_cache = None
        self._notify()

    def turningPointsEnabled(self):
        return self._turn_points

    def turningPoints(self, min_swing=None):
        """Confirmed turning points of the current points: [(x, y, kind)]."""
        if not self._turn_points and min_swing is None:
            return []
        swing = self._turn_swing if min_swing is None else float(min_swing)
        cached = self._turns_cache
        if cached is not None and cached[0] == swing:
            return list(cached[1])
        turns = _zigzag(self._points, swing)
        self._turns_cache = (swing, turns)
        return list(turns)

    def setPen(self, pen):
        self._pen = QPen(pen)
        self._notify()

    def pen(self):
        return QPen(self._pen)

    def setColor(self, color):
        self._pen.setColor(QColor(color))
        self._notify()

    def setPointsVisible(self, visible):
        self._points_visible = bool(visible)
        self._notify()

    def pointsVisible(self):
        return self._points_visible

    def setInteractive(self, on):
        self._interactive = bool(on)

    def interactive(self):
        return self._interactive


class ScatterSeries(_Notifier):
    """Point-marker series: colour, border colour and marker size/shape."""

    MarkerShapeRectangle = "rectangle"
    MarkerShapeCircle = "circle"

    def __init__(self, name=""):
        self._name = name
        self._points = []
        self._color = QColor()
        self._border_color = QColor()
        self._marker_size = 8.0
        self._shape = self.MarkerShapeRectangle
        self._interactive = True

    def setName(self, name):
        self._name = name

    def name(self):
        return self._name

    def clear(self):
        self._points.clear()
        self._notify()

    def append(self, x, y):
        self._points.append((float(x), float(y)))
        self._notify()

    def points(self):
        return list(self._points)

    def setColor(self, color):
        self._color = QColor(color)
        self._notify()

    def color(self):
        return self._color

    def setBorderColor(self, color):
        self._border_color = QColor(color)
        self._notify()

    def borderColor(self):
        return self._border_color

    def setMarkerSize(self, size):
        self._marker_size = float(size)
        self._notify()

    def markerSize(self):
        return self._marker_size

    def setMarkerShape(self, shape):
        self._shape = shape
        self._notify()

    def markerShape(self):
        return self._shape

    def setInteractive(self, on):
        self._interactive = bool(on)

    def interactive(self):
        return self._interactive


class ValueAxis(_Notifier):
    """Numeric axis: range, tick count, title, label format and pens."""

    def __init__(self):
        self._min = 0.0
        self._max = 1.0
        self._tick_count = 5
        self._title = ""
        self._label_format = "%d"
        self._labels_color = QColor("#888888")
        self._title_brush = QBrush(QColor("#888888"))
        self._line_pen = QPen(QColor("#888888"))
        self._grid_pen = QPen(QColor("#888888"))

    def setRange(self, lo, hi):
        lo, hi = float(lo), float(hi)
        if not (math.isfinite(lo) and math.isfinite(hi)):
            return
        if lo > hi:
            lo, hi = hi, lo
        if lo == self._min and hi == self._max:
            return
        self._min, self._max = lo, hi
        self._notify()

    def min(self):
        return self._min

    def max(self):
        return self._max

    def setTickCount(self, count):
        count = int(count)
        if count == self._tick_count:
            return
        self._tick_count = count
        self._notify()

    def tickCount(self):
        return self._tick_count

    def setTitleText(self, title):
        self._title = title
        self._notify()

    def titleText(self):
        return self._title

    def setLabelFormat(self, fmt):
        self._label_format = fmt
        self._notify()

    def labelFormat(self):
        return self._label_format

    def setLabelsColor(self, color):
        self._labels_color = QColor(color)
        self._notify()

    def labelsColor(self):
        return QColor(self._labels_color)

    def setTitleBrush(self, brush):
        self._title_brush = QBrush(brush)
        self._notify()

    def titleBrush(self):
        return QBrush(self._title_brush)

    def setLinePen(self, pen):
        self._line_pen = QPen(pen)
        self._notify()

    def linePen(self):
        return QPen(self._line_pen)

    def setGridLinePen(self, pen):
        self._grid_pen = QPen(pen)
        self._notify()

    def gridLinePen(self):
        return QPen(self._grid_pen)


class _Legend:
    def __init__(self):
        self._visible = True

    def setVisible(self, visible):
        self._visible = bool(visible)

    def isVisible(self):
        return self._visible


class Chart:
    """Minimal QChart stand-in: series list, axes and the few flags used."""

    NoAnimation = 0

    def __init__(self):
        self._legend = _Legend()
        self._series = []
        self._axes = []
        self._background_visible = True
        self._animation = self.NoAnimation
        self._views = []  # weakrefs to attached ChartView widgets
        self._revision = 0
        self._batch_depth = 0
        self._batch_dirty = False

    def _attach(self, widget):
        self._views.append(weakref.ref(widget))

    @contextlib.contextmanager
    def batch_update(self):
        """Coalesce multiple series/axis mutations into a single view repaint."""
        self._batch_depth += 1
        try:
            yield
        finally:
            self._batch_depth -= 1
            if self._batch_depth == 0 and self._batch_dirty:
                self._batch_dirty = False
                self._changed()

    def _changed(self):
        """Invalidate every attached view (called by series/axis mutations)."""
        if self._batch_depth > 0:
            self._batch_dirty = True
            return
        self._revision += 1
        live = []
        for ref in self._views:
            view = ref()
            if view is None:
                continue
            live.append(ref)
            with contextlib.suppress(RuntimeError):  # C++ object already deleted
                view.update()
        self._views = live

    def setAnimationOptions(self, options):
        self._animation = options

    def legend(self):
        return self._legend

    def setBackgroundVisible(self, visible):
        self._background_visible = bool(visible)
        self._changed()

    def addSeries(self, series):
        if series in self._series:
            return
        series._on_change = self._changed
        self._series.append(series)
        self._changed()

    def series(self):
        return list(self._series)

    def addAxis(self, axis, alignment):
        axis._on_change = self._changed
        self._axes.append((axis, alignment))
        self._changed()

    def axis_at(self, edge):
        for axis, alignment in self._axes:
            if alignment & edge:
                return axis
        return None


class ChartView(QWidget):
    """QPainter chart widget: frosted background hook + grid/axes/series."""

    point_clicked = Signal(int)

    def __init__(self, chart, parent=None):
        super().__init__(parent)
        self._chart = chart
        self._antialias = True
        self._background_brush = None
        self._hover = None
        self._tooltip_formatter = None
        self._current_x = None
        self._current_label = ""
        self._side_marks = None  # callable(step) -> "X" | "O" | None
        self._swing_formatter = None  # callable(step, delta) -> text
        self._card_rects = []  # label/card boxes painted this frame
        self._font_key = None
        self._label_font = QFont(self.font())
        self._fm = QFontMetrics(self._label_font)
        self._side_font = QFont(self._label_font)
        self._side_fm = QFontMetrics(self._side_font)
        # every paint fills the whole widget (opaque background + frame), so
        # hover repaints never need the parent page to repaint underneath
        self.setAttribute(Qt.WA_OpaquePaintEvent, True)
        self.setMouseTracking(True)
        self.setMinimumHeight(120)
        chart._attach(self)

    def setRenderHint(self, hint, on=True):
        self._antialias = bool(on)

    def setBackgroundBrush(self, brush):
        self._background_brush = brush

    def set_tooltip_formatter(self, formatter):
        self._tooltip_formatter = formatter

    def set_side_marks(self, fn):
        """Provide the mover of each history step (``"X"`` / ``"O"`` / None)
        for the slim move-side band painted under the x axis."""
        self._side_marks = fn
        self.update()

    def sideMarks(self):
        return self._side_marks

    def set_swing_formatter(self, formatter):
        """Enable the max single-step swing badge; ``formatter(step, delta)``
        supplies its text (e.g. ``05 · ✕ B3 (1,2) -100``)."""
        self._swing_formatter = formatter
        self.update()

    def swingFormatter(self):
        return self._swing_formatter

    def set_current(self, x, label=""):
        """Mark the live step: accent tick on the axis, accent tick label when
        it lands on one, and a persistent tag anchored to its point."""
        self._current_x = None if x is None else float(x)
        self._current_label = label or ""
        self.update()

    def current(self):
        return self._current_x, self._current_label

    def viewport(self):
        """QGraphicsView-compatible accessor: callers use .update()/.width()."""
        return self

    def drawBackground(self, painter, rect):
        brush = self._background_brush
        if brush is None or brush == Qt.NoBrush:
            return
        painter.fillRect(self.rect(), brush)

    # ------------------------------------------------------------ geometry

    def _label_font_and_metrics(self):
        base = self.font()
        key = (base.key(), base.pixelSize(), base.pointSizeF())
        if key != self._font_key:
            font = QFont(base)
            if font.pointSizeF() > 0:
                font.setPointSizeF(max(7.5, font.pointSizeF() - 1.5))
            elif font.pixelSize() > 0:
                font.setPixelSize(max(10, int(round(font.pixelSize() * 0.8))))
            self._label_font = font
            self._fm = QFontMetrics(font)
            self._side_font = QFont(font)
            if font.pointSizeF() > 0:
                self._side_font.setPointSizeF(max(6.5, font.pointSizeF() * 0.82))
            elif font.pixelSize() > 0:
                self._side_font.setPixelSize(max(8, int(round(font.pixelSize() * 0.82))))
            self._side_fm = QFontMetrics(self._side_font)
            self._font_key = key
        return self._label_font, self._fm

    def _layout(self):
        """Compute the plot rect from the font metrics so tick labels and
        axis titles each get their own row and never overlap."""
        font, fm = self._label_font_and_metrics()
        lab_h = fm.height()
        side_h = self._side_fm.height()
        x_axis, y_axis = self._x_axis(), self._y_axis()
        x_title = x_axis.titleText() if x_axis is not None else ""
        y_title = y_axis.titleText() if y_axis is not None else ""
        y_lab_w = 0.0
        if y_axis is not None:
            for v in self._tick_values(y_axis):
                y_lab_w = max(y_lab_w, fm.horizontalAdvance(self._format_tick(y_axis, v)))
        last_w = 0.0
        if x_axis is not None:
            vals = self._tick_values(x_axis)
            if vals:
                last_w = fm.horizontalAdvance(self._format_tick(x_axis, vals[-1]))
        left = 4.0 + ((lab_h + 4.0) if y_title else 0.0) + y_lab_w + 6.0
        top = max(6.0, lab_h / 2.0 + 4.0)
        right = max(10.0, last_w / 2.0 + 6.0)
        band_h = side_h if self._side_marks is not None else 0.0
        bottom = 7.0 + band_h + lab_h + ((3.0 + lab_h) if x_title else 0.0) + 4.0
        w, h = max(1, self.width()), max(1, self.height())
        left = min(left, max(0.0, w - right - 8.0))
        bottom = min(bottom, max(0.0, h - top - 8.0))
        plot = QRectF(left, top, max(1.0, w - left - right), max(1.0, h - top - bottom))
        return plot, _Geom(
            font, fm, lab_h, x_title, y_title, self._side_font, self._side_fm, side_h
        )

    def _plot_rect(self):
        return self._layout()[0]

    def _x_axis(self):
        return self._chart.axis_at(Qt.AlignBottom)

    def _y_axis(self):
        return self._chart.axis_at(Qt.AlignLeft)

    def _map_point(self, x, y, plot):
        ax, ay = self._x_axis(), self._y_axis()
        xmin, xmax = (ax.min(), ax.max()) if ax else (0.0, 1.0)
        ymin, ymax = (ay.min(), ay.max()) if ay else (0.0, 100.0)
        if not (math.isfinite(x) and math.isfinite(y)):
            return QPointF(plot.left(), plot.bottom())
        span_x = xmax - xmin if xmax > xmin else 1.0
        span_y = ymax - ymin if ymax > ymin else 1.0
        px = plot.left() + (x - xmin) / span_x * plot.width()
        py = plot.bottom() - (y - ymin) / span_y * plot.height()
        return QPointF(px, py)

    @staticmethod
    def _tick_values(axis):
        if axis is None:
            return []
        lo, hi = axis.min(), axis.max()
        if not (math.isfinite(lo) and math.isfinite(hi)):
            return []
        count = max(2, int(axis.tickCount()))
        step = (hi - lo) / (count - 1)
        return [lo + step * i for i in range(count)]

    @staticmethod
    def _format_tick(axis, value):
        if not math.isfinite(value):
            return "—"
        fmt = axis.labelFormat() if axis else "%d"
        if fmt == "%d":
            return str(int(round(value)))
        try:
            return fmt % value
        except (TypeError, ValueError):
            return str(round(value, 2))

    # -------------------------------------------------------------- paint

    def paintEvent(self, event):
        p = QPainter(self)
        # opaque base under everything so transparent brushes/subclasses
        # still cover the full widget rect
        p.fillRect(self.rect(), QColor(qtui.PAL["chart_base"]))
        self.drawBackground(p, self.rect())
        if self._antialias:
            p.setRenderHint(QPainter.Antialiasing, True)
        plot, geom = self._layout()
        self._card_rects = []
        self._paint_grid(p, plot)
        self._paint_axes(p, plot, geom)
        self._paint_series(p, plot, geom)
        self._paint_swing_mark(p, plot, geom)
        self._paint_current(p, plot, geom)
        self._paint_hover(p, plot, geom)
        p.end()

    def _paint_grid(self, p, plot):
        """Horizontal hairlines at the inner y ticks + tiny ruler ticks on the
        baseline: enough structure to read values without a full grid cage."""
        p.save()
        p.setClipRect(plot)
        x_axis, y_axis = self._x_axis(), self._y_axis()
        if y_axis is not None:
            pen = QPen(y_axis.gridLinePen())
            pen.setStyle(Qt.DashLine)
            p.setPen(pen)
            x0 = x_axis.min() if x_axis else 0.0
            lo, hi = y_axis.min(), y_axis.max()
            for v in self._tick_values(y_axis):
                if v <= lo or v >= hi:
                    continue  # bottom is the baseline; top is open air
                y = self._map_point(x0, v, plot).y()
                p.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
        if x_axis is not None:
            tick = QColor(qtui.PAL["chart_axis"])
            tick.setAlpha(105)
            p.setPen(QPen(tick, 1))
            y0 = y_axis.min() if y_axis else 0.0
            for v in self._tick_values(x_axis):
                x = self._map_point(v, y0, plot).x()
                p.drawLine(QPointF(x, plot.bottom()), QPointF(x, plot.bottom() - 4.0))
        p.restore()

    def _paint_axes(self, p, plot, geom):
        p.setFont(geom.font)
        x_axis, y_axis = self._x_axis(), self._y_axis()
        if x_axis is not None:
            p.setPen(QPen(x_axis.linePen()))
            p.drawLine(plot.bottomLeft(), plot.bottomRight())
            if self._side_marks is not None:
                self._paint_side_band(p, plot, geom)
            self._paint_x_labels(p, plot, x_axis, geom)
            if self._current_x is not None and x_axis.min() <= self._current_x <= x_axis.max():
                cx = self._map_point(self._current_x, 0.0, plot).x()
                p.setPen(QPen(QColor(qtui.PAL["hist_dot"]), 2))
                p.drawLine(QPointF(cx, plot.bottom()), QPointF(cx, plot.bottom() + 5.0))
        if y_axis is not None:
            self._paint_y_labels(p, plot, y_axis, geom)

    def _side_steps(self, plot):
        """Visible integer steps with a mover side: [(step, side, x), ...]."""
        if self._side_marks is None:
            return []
        axis = self._x_axis()
        if axis is None:
            return []
        lo, hi = axis.min(), axis.max()
        out = []
        for step in range(max(1, int(math.ceil(lo - 1e-9))), int(math.floor(hi + 1e-9)) + 1):
            side = self._side_marks(step)
            if side in ("X", "O"):
                out.append((step, side, self._map_point(step, 0.0, plot).x()))
        return out

    def _paint_side_band(self, p, plot, geom):
        """Move-side ribbon under the baseline: ✕/○ glyphs per step in the
        side's ink colour (current-step glyph takes the accent)."""
        steps = self._side_steps(plot)
        if not steps:
            return
        fm = geom.side_metrics
        axis = self._x_axis()
        span = max(1e-9, axis.max() - axis.min()) if axis is not None else 1.0
        spacing = plot.width() / span
        glyphs = {"X": "✕", "O": "○"}
        widest = max(fm.horizontalAdvance(glyphs["X"]), fm.horizontalAdvance(glyphs["O"]))
        stride = max(1, int(math.ceil((widest + 2.0) / max(spacing, 1e-9))))
        top = plot.bottom() + 3.0
        inks = {"X": QColor(qtui.PAL["x_ink"]), "O": QColor(qtui.PAL["o_ink"])}
        accent = QColor(qtui.PAL["hist_dot"])
        p.save()
        p.setFont(geom.side_font)
        for step, side, x in steps:
            if (step - 1) % stride:
                continue
            text = glyphs[side]
            w = fm.horizontalAdvance(text)
            current = self._current_x is not None and abs(step - self._current_x) < 1e-6
            p.setPen(QPen(accent if current else inks[side]))
            p.drawText(
                QRectF(x - w / 2.0, top, w, geom.side_h),
                Qt.AlignHCenter | Qt.AlignVCenter,
                text,
            )
        p.restore()

    def _paint_x_labels(self, p, plot, axis, geom):
        fm = geom.metrics
        accent = QColor(qtui.PAL["hist_dot"])
        top = plot.bottom() + 7.0 + (geom.side_h if self._side_marks is not None else 0.0)
        for v in self._tick_values(axis):
            text = self._format_tick(axis, v)
            x = self._map_point(v, 0.0, plot).x()
            w = fm.horizontalAdvance(text)
            rect = QRectF(x - w / 2.0, top, w, geom.label_h)
            is_current = self._current_x is not None and abs(v - self._current_x) < 1e-6
            p.setPen(QPen(accent if is_current else axis.labelsColor()))
            p.drawText(rect, Qt.AlignHCenter | Qt.AlignVCenter, text)
        if geom.x_title:
            p.setPen(QPen(axis.titleBrush().color()))
            rect = QRectF(plot.left(), top + geom.label_h + 2.0, plot.width(), geom.label_h)
            p.drawText(rect, Qt.AlignHCenter | Qt.AlignVCenter, geom.x_title)

    def _paint_y_labels(self, p, plot, axis, geom):
        fm = geom.metrics
        p.setPen(QPen(axis.labelsColor()))
        for v in self._tick_values(axis):
            text = self._format_tick(axis, v)
            y = self._map_point(0.0, v, plot).y()
            w = fm.horizontalAdvance(text)
            rect = QRectF(plot.left() - 6.0 - w, y - geom.label_h / 2.0, w, geom.label_h)
            p.drawText(rect, Qt.AlignRight | Qt.AlignVCenter, text)
        if geom.y_title:
            # rotated along the left edge, centred on the plot (QtCharts style)
            p.setPen(QPen(axis.titleBrush().color()))
            p.save()
            p.translate(4.0 + geom.label_h / 2.0, plot.center().y())
            p.rotate(-90.0)
            p.drawText(
                QRectF(-plot.height() / 2.0, -geom.label_h / 2.0, plot.height(), geom.label_h),
                Qt.AlignCenter,
                geom.y_title,
            )
            p.restore()

    def _paint_series(self, p, plot, geom):
        p.save()
        # 1px slack keeps a centred pen on y=0 / y=max from being half-clipped
        p.setClipRect(plot.adjusted(-1.0, -1.0, 1.0, 1.0))
        for series in self._chart.series():
            if isinstance(series, LineSeries) and series.areaFill():
                self._paint_area(p, plot, series)
        self._paint_swing_leg(p, plot)
        for series in self._chart.series():
            if isinstance(series, LineSeries):
                self._paint_line(p, plot, series)
        p.restore()
        # turning-point diamonds sit on the stroke, so they get a little
        # slack above/below the plot (0% and 100% turns stay whole)
        p.save()
        p.setClipRect(plot.adjusted(-6.0, -6.0, 6.0, 6.0))
        for series in self._chart.series():
            if isinstance(series, LineSeries) and series.turningPointsEnabled():
                self._paint_turning(p, plot, geom, series)
        p.restore()
        # markers are centred on the data point; give them room to show in
        # full when the point sits on 0% / 100%
        p.save()
        p.setClipRect(plot.adjusted(-14.0, -14.0, 14.0, 14.0))
        for series in self._chart.series():
            if isinstance(series, ScatterSeries):
                self._paint_scatter(p, plot, series)
        p.restore()

    @staticmethod
    def _direction_tones(mode):
        """(up, down) colours for a slope-colouring mode, or None for the
        single-tone 'none' mode."""
        if mode == "theme":
            return QColor(qtui.PAL["x"]), QColor(qtui.PAL["o"])
        if mode == "green_red":
            return QColor(qtui.PAL["chart_up"]), QColor(qtui.PAL["chart_down"])
        return None

    def _paint_area(self, p, plot, series):
        data = series.points()
        pts = [self._map_point(x, y, plot) for x, y in data]
        if len(pts) < 2:
            return
        tones = self._direction_tones(series.directionMode())
        if tones is not None:
            dirs = self._segment_dirs(data)
            i = 0
            n = len(dirs)
            while i < n:
                j = i
                while j + 1 < n and dirs[j + 1] == dirs[i]:
                    j += 1
                self._fill_under(p, plot, pts[i : j + 2], tones[0 if dirs[i] > 0 else 1], 68)
                i = j + 1
            return
        self._fill_under(p, plot, pts, QColor(qtui.PAL["x"]), 78)

    @staticmethod
    def _segment_dirs(data):
        """Per-segment direction: 1 rising, -1 falling, flat carries the
        previous leg (up before the first real move)."""
        dirs = []
        direction = 1
        for i in range(len(data) - 1):
            dy = data[i + 1][1] - data[i][1]
            if dy > 1e-9:
                direction = 1
            elif dy < -1e-9:
                direction = -1
            dirs.append(direction)
        return dirs

    def _fill_under(self, p, plot, pts, base, alpha):
        top = min(pt.y() for pt in pts)
        if plot.bottom() - top < 1.0:
            return
        path = QPainterPath()
        path.moveTo(pts[0])
        for pt in pts[1:]:
            path.lineTo(pt)
        path.lineTo(pts[-1].x(), plot.bottom())
        path.lineTo(pts[0].x(), plot.bottom())
        path.closeSubpath()
        top_color = QColor(base)
        top_color.setAlpha(alpha)
        bottom_color = QColor(base)
        bottom_color.setAlpha(0)
        grad = QLinearGradient(0.0, top, 0.0, plot.bottom())
        grad.setColorAt(0.0, top_color)
        grad.setColorAt(1.0, bottom_color)
        p.save()
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(grad))
        p.drawPath(path)
        p.restore()

    def _paint_line(self, p, plot, series):
        data = series.points()
        pts = [self._map_point(x, y, plot) for x, y in data]
        pen = QPen(series.pen())
        p.setBrush(Qt.NoBrush)
        if len(pts) >= 2:
            tones = self._direction_tones(series.directionMode())
            if tones is not None:
                dirs = self._segment_dirs(data)
                for i in range(len(pts) - 1):
                    seg_pen = QPen(pen)
                    seg_pen.setColor(tones[0 if dirs[i] > 0 else 1])
                    p.setPen(seg_pen)
                    p.drawLine(pts[i], pts[i + 1])
            else:
                p.setPen(pen)
                p.drawPolyline(QPolygonF(pts))
        elif len(pts) == 1 and series.pointsVisible():
            p.setPen(pen)
            p.drawEllipse(pts[0], 2.0, 2.0)

    def _paint_scatter(self, p, plot, series):
        color = series.color()
        if not color.isValid():
            color = QColor(qtui.PAL["hist_dot"])
        border = series.borderColor()
        if not border.isValid():
            border = color
        size = max(3.0, float(series.markerSize()))
        if series.markerShape() == ScatterSeries.MarkerShapeRectangle:
            p.setBrush(QBrush(color))
            p.setPen(QPen(border, 1.0))
            for x, y in series.points():
                pt = self._map_point(x, y, plot)
                p.drawRect(QRectF(pt.x() - size / 2.0, pt.y() - size / 2.0, size, size))
            return
        halo = QColor(color)
        halo.setAlpha(58)
        rim = QColor(qtui.PAL["chart_base"])
        for x, y in series.points():
            pt = self._map_point(x, y, plot)
            p.setPen(Qt.NoPen)
            p.setBrush(QBrush(halo))
            p.drawEllipse(pt, size * 0.72, size * 0.72)
            p.setPen(QPen(rim, 1.6))
            p.setBrush(QBrush(color))
            p.drawEllipse(pt, size * 0.5, size * 0.5)

    def _paint_turning(self, p, plot, geom, series):
        ink = QColor(qtui.PAL["chart_axis"])
        ink.setAlpha(195)
        fill = QColor(qtui.PAL["chart_base"])
        p.setPen(QPen(ink, 1.3))
        p.setBrush(QBrush(fill))
        r = 4.0
        for x, y, _kind in series.turningPoints():
            pt = self._map_point(x, y, plot)
            p.drawPolygon(
                QPolygonF(
                    [
                        QPointF(pt.x(), pt.y() - r),
                        QPointF(pt.x() + r, pt.y()),
                        QPointF(pt.x(), pt.y() + r),
                        QPointF(pt.x() - r, pt.y()),
                    ]
                )
            )
        self._paint_turning_labels(p, plot, geom)

    def _place_turning_label(self, plot, pt, text, kind, geom):
        """Value chip inside the plot next to a diamond (peak -> below,
        valley -> above), avoiding already painted labels/cards."""
        fm = geom.side_metrics
        w = fm.horizontalAdvance(text) + 6.0
        h = geom.side_h + 2.0
        above = pt.y() - 8.0 - h
        below = pt.y() + 8.0
        lo_y, hi_y = plot.top() + 1.0, plot.bottom() - 1.0 - h
        lo_x, hi_x = plot.left() + 2.0, max(plot.left() + 2.0, plot.right() - 2.0 - w)
        x = max(lo_x, min(pt.x() - w / 2.0, hi_x))
        order = (above, below) if kind == "max" else (below, above)
        for ty in order:
            if ty < lo_y or ty > hi_y:
                continue
            rect = QRectF(x, ty, w, h)
            if not any(rect.intersects(r) for r in self._card_rects):
                return rect
        return QRectF(x, max(lo_y, min(order[0], hi_y)), w, h)

    def _turning_label_specs(self, plot):
        specs = []
        for series in self._chart.series():
            if isinstance(series, LineSeries) and series.turningPointsEnabled():
                for x, y, kind in series.turningPoints():
                    pt = self._map_point(x, y, plot)
                    specs.append((pt, f"{y:.0f}%", kind))
        return specs

    def turningLabels(self):
        """Placed turning-point value chips: [(text, QRectF), ...]."""
        plot, geom = self._layout()
        return [
            (text, self._place_turning_label(plot, pt, text, kind, geom))
            for pt, text, kind in self._turning_label_specs(plot)
        ]

    def _paint_turning_labels(self, p, plot, geom):
        specs = self._turning_label_specs(plot)
        if not specs:
            return
        chip = QColor(qtui.PAL["chart_base"])
        chip.setAlpha(208)
        ink = QColor(qtui.PAL["chart_axis"])
        p.save()
        p.setFont(geom.side_font)
        for pt, text, kind in specs:
            rect = self._place_turning_label(plot, pt, text, kind, geom)
            p.setPen(Qt.NoPen)
            p.setBrush(QBrush(chip))
            p.drawRoundedRect(rect, 2.0, 2.0)
            p.setPen(QPen(ink))
            p.drawText(rect, Qt.AlignCenter, text)
            self._card_rects.append(rect)
        p.restore()

    def _swing_point(self):
        """Largest single-step |Δy| between consecutive plotted points of the
        interactive line: (x0, y0, x1, y1, delta) or None."""
        best = None
        for series in self._chart.series():
            if not isinstance(series, LineSeries) or not series.interactive():
                continue
            pts = series.points()
            for (x0, y0), (x1, y1) in zip(pts, pts[1:], strict=False):
                if abs((x1 - x0) - 1.0) > 1e-6:
                    continue  # only true single steps (skipped None points aside)
                delta = y1 - y0
                if best is None or abs(delta) > abs(best[4]):
                    best = (x0, y0, x1, y1, delta)
        if best is None or abs(best[4]) < 0.5:
            return None
        return best

    def maxSwing(self):
        """Largest single-step win-rate swing: (x0, y0, x1, y1, delta)."""
        return self._swing_point()

    @staticmethod
    def _swing_color(delta):
        return QColor(qtui.PAL["chart_up"] if delta > 0 else qtui.PAL["chart_down"])

    def _swing_visible(self, x1):
        axis = self._x_axis()
        return axis is None or axis.min() - 1e-9 <= x1 <= axis.max() + 1e-9

    def _paint_swing_leg(self, p, plot):
        if self._swing_formatter is None:
            return
        swing = self._swing_point()
        if swing is None or not self._swing_visible(swing[2]):
            return
        x0, y0, x1, y1, delta = swing
        halo = self._swing_color(delta)
        halo.setAlpha(115)
        p.save()
        p.setClipRect(plot.adjusted(-4.0, -4.0, 4.0, 4.0))
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(halo, 6.0, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(self._map_point(x0, y0, plot), self._map_point(x1, y1, plot))
        p.restore()

    def _paint_swing_mark(self, p, plot, geom):
        if self._swing_formatter is None:
            return
        swing = self._swing_point()
        if swing is None or not self._swing_visible(swing[2]):
            return
        _x0, _y0, x1, y1, delta = swing
        color = self._swing_color(delta)
        anchor = self._map_point(x1, y1, plot)
        p.save()
        p.setClipRect(plot.adjusted(-14.0, -14.0, 14.0, 14.0))
        p.setPen(QPen(QColor(qtui.PAL["chart_base"]), 1.6))
        p.setBrush(QBrush(color))
        p.drawEllipse(anchor, 3.8, 3.8)
        p.restore()
        text = self._swing_formatter(x1, delta)
        if text:
            self._draw_card(p, plot, geom, anchor, text, accent_color=color, border_accent=True)

    # ------------------------------------------------------ hover / click

    def _nearest_point(self, pos):
        """Column scrub: the plotted step closest in x to the cursor, valid
        anywhere inside the plot rect (the cursor's y is ignored, so the
        pointer never has to sit on the polyline itself)."""
        plot = self._plot_rect()
        if not plot.contains(pos):
            return None
        axis = self._x_axis()
        lo, hi = (axis.min(), axis.max()) if axis is not None else (-1e18, 1e18)
        if lo == hi:
            return None
        best = None
        for series in self._chart.series():
            if not isinstance(series, (LineSeries, ScatterSeries)):
                continue
            if not series.interactive():
                continue
            for x, y in series.points():
                if not (math.isfinite(x) and math.isfinite(y)):
                    continue
                if not lo <= x <= hi:
                    continue  # outside the current window / axis range
                wp = self._map_point(x, y, plot)
                d2 = (wp.x() - pos.x()) ** 2
                if best is None or d2 < best[0]:
                    best = (d2, series, x, y, wp)
        return best

    def _hover_text(self, x, y):
        if self._tooltip_formatter is not None:
            return self._tooltip_formatter(x, y)
        return f"#{int(round(x))}  {y:.1f}%"

    def _paint_hover(self, p, plot, geom):
        if self._hover is None:
            return
        _, x, y, wp = self._hover
        accent = QColor(qtui.PAL["hist_dot"])
        p.save()
        p.setClipRect(plot)
        guide = QColor(qtui.PAL["chart_axis"])
        guide.setAlpha(95)
        p.setPen(QPen(guide, 1, Qt.DashLine))
        p.drawLine(QPointF(wp.x(), plot.top()), QPointF(wp.x(), plot.bottom()))
        p.restore()
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(accent, 2))
        p.drawEllipse(wp, 6.5, 6.5)
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(accent))
        p.drawEllipse(wp, 2.6, 2.6)
        self._paint_tooltip(p, wp, self._hover_text(x, y), geom, plot)

    def _find_current_point(self, plot):
        if self._current_x is None:
            return None
        cx = self._current_x
        for cls in (ScatterSeries, LineSeries):
            for series in self._chart.series():
                if not isinstance(series, cls):
                    continue
                for x, y in series.points():
                    if abs(x - cx) < 0.01:
                        return self._map_point(x, y, plot)
        return None

    def _card_place(self, plot, anchor, w, h):
        """Pick the first card anchor position inside ``plot`` that does not
        overlap a turning-point chip or an earlier card (above/below x both
        sides of the anchor), falling back to the clamped above-right slot."""
        lo_x, hi_x = plot.left() + 4.0, max(plot.left() + 4.0, plot.right() - 4.0 - w)
        lo_y, hi_y = plot.top() + 4.0, max(plot.top() + 4.0, plot.bottom() - 4.0 - h)
        gap = 10.0
        xs = (anchor.x() + 12.0, anchor.x() - 12.0 - w)
        ys = (
            anchor.y() - gap - h,
            anchor.y() + gap,
            anchor.y() + gap + h + 8.0,  # second row below (peak clusters)
            anchor.y() - gap - 2.0 * h - 8.0,
        )
        first = None
        for cy in ys:
            for cx in xs:
                rect = QRectF(max(lo_x, min(cx, hi_x)), max(lo_y, min(cy, hi_y)), w, h)
                if first is None:
                    first = rect
                if not any(rect.intersects(r) for r in self._card_rects):
                    return rect
        return first

    def _paint_current(self, p, plot, geom):
        if self._current_x is None or not self._current_label:
            return
        if self._hover is not None:
            return  # the hover card owns the overlay while pointing at data
        anchor = self._find_current_point(plot)
        if anchor is None:
            return
        self._draw_card(p, plot, geom, anchor, self._current_label, border_accent=True)

    def _paint_card_frame(self, p, rect, geom, accent, border_accent):
        p.setFont(geom.font)
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(QColor(0, 0, 0, 46)))
        p.drawRoundedRect(rect.translated(0.0, 2.0), 4.0, 4.0)
        if border_accent:
            edge = QColor(accent)
            edge.setAlpha(190)
        else:
            edge = QColor(qtui.PAL["chart_grid"])
        p.setPen(QPen(edge, 1))
        p.setBrush(QBrush(QColor(qtui.PAL["chart_base"])))
        p.drawRoundedRect(rect, 4.0, 4.0)

    def _draw_card(self, p, plot, geom, anchor, text, border_accent=False, accent_color=None):
        """Rounded info card (swing badge, persistent current tag or hover
        tooltip); returns its rect and records it for later collision checks."""
        if not text:
            return None
        fm = geom.metrics
        dot_r, pad_x, pad_y, gap, line_gap = 3.0, 9.0, 5.0, 6.0, 1.0
        lines = text.split("\n")
        line_h = fm.height()
        text_w = max(fm.horizontalAdvance(line) for line in lines)
        w = pad_x + dot_r * 2 + gap + text_w + pad_x
        h = pad_y * 2 + line_h * len(lines) + line_gap * (len(lines) - 1)
        rect = self._card_place(plot, anchor, w, h)
        accent = QColor(accent_color) if accent_color is not None else QColor(qtui.PAL["hist_dot"])
        self._paint_card_frame(p, rect, geom, accent, border_accent)
        x, y = rect.x(), rect.y()
        cy = y + pad_y + line_h / 2.0
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(accent))
        p.drawEllipse(QPointF(x + pad_x + dot_r, cy), dot_r, dot_r)
        p.setPen(QPen(QColor(qtui.PAL["chart_axis"])))
        tx = x + pad_x + dot_r * 2 + gap
        for i, line in enumerate(lines):
            ly = y + pad_y + i * (line_h + line_gap)
            p.drawText(
                QRectF(tx, ly, text_w + 2.0, line_h),
                Qt.AlignVCenter | Qt.AlignLeft,
                line,
            )
        self._card_rects.append(rect)
        return rect

    def _paint_tooltip(self, p, anchor, text, geom, plot):
        self._draw_card(p, plot, geom, anchor, text)

    def mouseMoveEvent(self, event):
        hit = self._nearest_point(event.position())
        hover = hit[1:] if hit is not None else None
        if hover != self._hover:
            self._hover = hover
            self.update()
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            hit = self._nearest_point(event.position())
            if hit is not None:
                self.point_clicked.emit(int(round(hit[2])))
        super().mousePressEvent(event)

    def leaveEvent(self, event):
        if self._hover is not None:
            self._hover = None
            self.update()
        super().leaveEvent(event)
