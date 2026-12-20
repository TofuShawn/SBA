# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""Compact self-drawn chart primitives (replaces PySide6.QtCharts).

QtCharts ships only in ``pyside6-addons``, which drags in QtWebEngine and
friends (~650 MB on disk) for one small line plot. These classes preserve
the small ``QChart`` / ``QLineSeries`` / ``QScatterSeries`` / ``QValueAxis``
surface that ``ui.qt_game`` uses and paint the chart directly with QPainter.
"""

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QFontMetrics, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from ui import qtui


class LineSeries:
    """Polyline series: name, pen, points, append/clear."""

    def __init__(self, name=""):
        self._name = name
        self._points = []
        self._pen = QPen(QColor("#888888"))
        self._points_visible = False
        self._interactive = True

    def setName(self, name):
        self._name = name

    def name(self):
        return self._name

    def clear(self):
        self._points.clear()

    def append(self, x, y):
        self._points.append((float(x), float(y)))

    def points(self):
        return list(self._points)

    def setPen(self, pen):
        self._pen = QPen(pen)

    def pen(self):
        return QPen(self._pen)

    def setColor(self, color):
        self._pen.setColor(QColor(color))

    def setPointsVisible(self, visible):
        self._points_visible = bool(visible)

    def pointsVisible(self):
        return self._points_visible

    def setInteractive(self, on):
        self._interactive = bool(on)

    def interactive(self):
        return self._interactive


class ScatterSeries:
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

    def append(self, x, y):
        self._points.append((float(x), float(y)))

    def points(self):
        return list(self._points)

    def setColor(self, color):
        self._color = QColor(color)

    def color(self):
        return self._color

    def setBorderColor(self, color):
        self._border_color = QColor(color)

    def borderColor(self):
        return self._border_color

    def setMarkerSize(self, size):
        self._marker_size = float(size)

    def markerSize(self):
        return self._marker_size

    def setMarkerShape(self, shape):
        self._shape = shape

    def markerShape(self):
        return self._shape

    def setInteractive(self, on):
        self._interactive = bool(on)

    def interactive(self):
        return self._interactive


class ValueAxis:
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
        self._min = float(lo)
        self._max = float(hi)

    def min(self):
        return self._min

    def max(self):
        return self._max

    def setTickCount(self, count):
        self._tick_count = int(count)

    def tickCount(self):
        return self._tick_count

    def setTitleText(self, title):
        self._title = title

    def titleText(self):
        return self._title

    def setLabelFormat(self, fmt):
        self._label_format = fmt

    def labelFormat(self):
        return self._label_format

    def setLabelsColor(self, color):
        self._labels_color = QColor(color)

    def labelsColor(self):
        return QColor(self._labels_color)

    def setTitleBrush(self, brush):
        self._title_brush = QBrush(brush)

    def titleBrush(self):
        return QBrush(self._title_brush)

    def setLinePen(self, pen):
        self._line_pen = QPen(pen)

    def linePen(self):
        return QPen(self._line_pen)

    def setGridLinePen(self, pen):
        self._grid_pen = QPen(pen)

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

    def setAnimationOptions(self, options):
        self._animation = options

    def legend(self):
        return self._legend

    def setBackgroundVisible(self, visible):
        self._background_visible = bool(visible)

    def addSeries(self, series):
        self._series.append(series)

    def series(self):
        return list(self._series)

    def addAxis(self, axis, alignment):
        self._axes.append((axis, alignment))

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
        self.setMouseTracking(True)
        self.setMinimumHeight(120)

    def setRenderHint(self, hint, on=True):
        self._antialias = bool(on)

    def setBackgroundBrush(self, brush):
        self._background_brush = brush

    def set_tooltip_formatter(self, formatter):
        self._tooltip_formatter = formatter

    def viewport(self):
        """QGraphicsView-compatible accessor: callers use .update()/.width()."""
        return self

    def drawBackground(self, painter, rect):
        if self._background_brush is not None:
            painter.fillRect(self.rect(), self._background_brush)

    # ------------------------------------------------------------ geometry

    def _plot_rect(self):
        w, h = max(1, self.width()), max(1, self.height())
        left = 48 if w >= 220 else 34
        top = 14
        bottom = 30 if h >= 140 else 20
        return QRectF(left, top, max(1.0, w - left - 12), max(1.0, h - top - bottom))

    def _x_axis(self):
        return self._chart.axis_at(Qt.AlignBottom)

    def _y_axis(self):
        return self._chart.axis_at(Qt.AlignLeft)

    def _map_point(self, x, y, plot):
        ax, ay = self._x_axis(), self._y_axis()
        xmin, xmax = (ax.min(), ax.max()) if ax else (0.0, 1.0)
        ymin, ymax = (ay.min(), ay.max()) if ay else (0.0, 100.0)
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
        count = max(2, int(axis.tickCount()))
        step = (hi - lo) / (count - 1)
        return [lo + step * i for i in range(count)]

    @staticmethod
    def _format_tick(axis, value):
        fmt = axis.labelFormat() if axis else "%d"
        if fmt == "%d":
            return str(int(round(value)))
        try:
            return fmt % value
        except (TypeError, ValueError):
            return str(round(value, 2))

    def _label_font(self):
        font = QFont(self.font())
        if font.pointSizeF() > 0:
            font.setPointSizeF(max(7.0, font.pointSizeF() - 1.5))
        return font

    # -------------------------------------------------------------- paint

    def paintEvent(self, event):
        p = QPainter(self)
        self.drawBackground(p, self.rect())
        if self._antialias:
            p.setRenderHint(QPainter.Antialiasing, True)
        plot = self._plot_rect()
        self._paint_grid(p, plot)
        self._paint_axes(p, plot)
        self._paint_series(p, plot)
        self._paint_hover(p, plot)
        p.end()

    def _paint_grid(self, p, plot):
        p.save()
        p.setClipRect(plot)
        x_axis, y_axis = self._x_axis(), self._y_axis()
        if y_axis is not None:
            pen = QPen(y_axis.gridLinePen())
            pen.setStyle(Qt.DashLine)
            p.setPen(pen)
            x0 = x_axis.min() if x_axis else 0.0
            for v in self._tick_values(y_axis):
                y = self._map_point(x0, v, plot).y()
                p.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
        if x_axis is not None:
            pen = QPen(x_axis.gridLinePen())
            pen.setStyle(Qt.DashLine)
            p.setPen(pen)
            y0 = y_axis.min() if y_axis else 0.0
            for v in self._tick_values(x_axis):
                x = self._map_point(v, y0, plot).x()
                p.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))
        p.restore()

    def _paint_axes(self, p, plot):
        p.setFont(self._label_font())
        metrics = QFontMetrics(p.font())
        x_axis, y_axis = self._x_axis(), self._y_axis()
        if x_axis is not None:
            p.setPen(QPen(x_axis.linePen()))
            p.drawLine(plot.bottomLeft(), plot.bottomRight())
            self._paint_x_labels(p, plot, x_axis, metrics)
        if y_axis is not None:
            p.setPen(QPen(y_axis.linePen()))
            p.drawLine(plot.bottomLeft(), plot.topLeft())
            self._paint_y_labels(p, plot, y_axis, metrics)

    def _paint_x_labels(self, p, plot, axis, metrics):
        p.setPen(QPen(axis.labelsColor()))
        for v in self._tick_values(axis):
            text = self._format_tick(axis, v)
            x = self._map_point(v, 0.0, plot).x()
            w = metrics.horizontalAdvance(text)
            p.drawText(
                QPointF(x - w / 2.0, plot.bottom() + 4 + metrics.ascent()),
                text,
            )
        title = axis.titleText()
        if title:
            p.setPen(QPen(axis.titleBrush().color()))
            self._paint_axis_title(p, plot, axis, metrics, title)

    def _paint_axis_title(self, p, plot, axis, metrics, title):
        w = metrics.horizontalAdvance(title)
        x = plot.center().x() - w / 2.0
        y = self.height() - 3
        p.drawText(QPointF(x, y), title)

    def _paint_y_labels(self, p, plot, axis, metrics):
        p.setPen(QPen(axis.labelsColor()))
        for v in self._tick_values(axis):
            text = self._format_tick(axis, v)
            y = self._map_point(0.0, v, plot).y()
            w = metrics.horizontalAdvance(text)
            p.drawText(
                QPointF(plot.left() - 6 - w, y + metrics.ascent() / 2.0 - 1),
                text,
            )
        title = axis.titleText()
        if title:
            p.setPen(QPen(axis.titleBrush().color()))
            p.drawText(QPointF(4, plot.top() + metrics.ascent()), title)

    def _paint_series(self, p, plot):
        p.save()
        p.setClipRect(plot)
        for series in self._chart.series():
            if isinstance(series, LineSeries):
                self._paint_line(p, plot, series)
            elif isinstance(series, ScatterSeries):
                self._paint_scatter(p, plot, series)
        p.restore()

    def _paint_line(self, p, plot, series):
        pts = [self._map_point(x, y, plot) for x, y in series.points()]
        p.setPen(QPen(series.pen()))
        p.setBrush(Qt.NoBrush)
        if len(pts) >= 2:
            p.drawPolyline(QPolygonF(pts))
        elif len(pts) == 1 and series.pointsVisible():
            p.drawEllipse(pts[0], 2.0, 2.0)

    def _paint_scatter(self, p, plot, series):
        color = series.color()
        if not color.isValid():
            color = QColor(qtui.PAL["hist_dot"])
        border = series.borderColor()
        if not border.isValid():
            border = color
        size = max(3.0, float(series.markerSize()))
        p.setBrush(QBrush(color))
        p.setPen(QPen(border, 1.0))
        square = series.markerShape() == ScatterSeries.MarkerShapeRectangle
        for x, y in series.points():
            pt = self._map_point(x, y, plot)
            if square:
                p.drawRect(QRectF(pt.x() - size / 2.0, pt.y() - size / 2.0, size, size))
            else:
                p.drawEllipse(pt, size / 2.0, size / 2.0)

    # ------------------------------------------------------ hover / click

    def _nearest_point(self, pos):
        plot = self._plot_rect()
        best = None
        for series in self._chart.series():
            if not isinstance(series, (LineSeries, ScatterSeries)):
                continue
            if not series.interactive():
                continue
            for x, y in series.points():
                wp = self._map_point(x, y, plot)
                d2 = (wp.x() - pos.x()) ** 2 + (wp.y() - pos.y()) ** 2
                if d2 <= 14 * 14 and (best is None or d2 < best[0]):
                    best = (d2, series, x, y, wp)
        return best

    def _hover_text(self, x, y):
        if self._tooltip_formatter is not None:
            return self._tooltip_formatter(x, y)
        return f"#{int(round(x))}  {y:.1f}%"

    def _paint_hover(self, p, plot):
        if self._hover is None:
            return
        _, x, y, wp = self._hover
        p.save()
        p.setClipRect(plot)
        line_color = QColor(qtui.PAL["chart_axis"])
        line_color.setAlpha(120)
        p.setPen(QPen(line_color, 1, Qt.DashLine))
        p.drawLine(QPointF(wp.x(), plot.top()), QPointF(wp.x(), plot.bottom()))
        p.restore()
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(qtui.PAL["hist_dot"]), 2))
        p.drawEllipse(wp, 5.0, 5.0)
        self._paint_tooltip(p, wp, self._hover_text(x, y))

    def _paint_tooltip(self, p, anchor, text):
        if not text:
            return
        metrics = QFontMetrics(self.font())
        w = metrics.horizontalAdvance(text) + 12
        h = metrics.height() + 6
        x = anchor.x() + 10
        if x + w > self.width() - 4:
            x = anchor.x() - 10 - w
        x = max(4.0, x)
        y = anchor.y() - h - 8
        if y < 4:
            y = anchor.y() + 8
        rect = QRectF(x, y, w, h)
        p.setPen(QPen(QColor(qtui.PAL["chart_grid"]), 1))
        p.setBrush(QBrush(QColor(qtui.PAL["chart_base"])))
        p.drawRoundedRect(rect, 3, 3)
        p.setPen(QPen(QColor(qtui.PAL["chart_axis"])))
        p.drawText(rect, Qt.AlignCenter, text)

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
