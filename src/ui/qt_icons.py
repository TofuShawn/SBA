# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""Self-drawn vector UI glyphs and frosted-glass pixmap blur helpers.

Split out of ui.qtui so the facade stays focused on live theme state and
module exports. Rendered icons are cached by ``(kind, color, size)`` to avoid
re-painting identical pixmaps on transport toggles and live theme switches.
"""

import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QGraphicsBlurEffect, QGraphicsPixmapItem, QGraphicsScene

_ICON_CACHE = {}
_ICON_CACHE_MAX = 64


def blur_pixmap(pm, radius):
    """Return a blurred copy of ``pm`` (frosted-glass backdrop)."""
    if radius <= 0:
        return pm
    scene = QGraphicsScene()
    item = QGraphicsPixmapItem(pm)
    blur = QGraphicsBlurEffect()
    blur.setBlurRadius(radius)
    item.setGraphicsEffect(blur)
    scene.addItem(item)
    dpr = pm.devicePixelRatio()
    out = QImage(pm.size(), QImage.Format_ARGB32_Premultiplied)
    out.fill(Qt.transparent)
    rp = QPainter(out)
    scene.render(rp, QRectF(), QRectF(0, 0, pm.width(), pm.height()))
    rp.end()
    res = QPixmap.fromImage(out)
    res.setDevicePixelRatio(dpr)
    return res


def _paint_transport_glyph(p, kind, w, h, size):
    """Filled transport triangles/bars (pen/brush preset by the caller)."""
    if kind == "pause":
        bw = max(3, size // 5)
        p.drawRect(int(w * 0.25), int(h * 0.2), bw, int(h * 0.6))
        p.drawRect(int(w * 0.25) + bw + max(2, size // 10), int(h * 0.2), bw, int(h * 0.6))
    elif kind == "play":
        p.drawPolygon(
            [QPointF(w * 0.32, h * 0.2), QPointF(w * 0.82, h * 0.5), QPointF(w * 0.32, h * 0.8)]
        )
    elif kind == "back":
        p.drawPolygon(
            [QPointF(w * 0.68, h * 0.2), QPointF(w * 0.18, h * 0.5), QPointF(w * 0.68, h * 0.8)]
        )
    elif kind == "next":
        for dx in (0.0, 0.28):
            p.drawPolygon(
                [
                    QPointF(w * (0.22 + dx), h * 0.2),
                    QPointF(w * (0.52 + dx), h * 0.5),
                    QPointF(w * (0.22 + dx), h * 0.8),
                ]
            )


def _paint_eye_glyph(p, kind, color, w, h, size):
    ink = QColor(color)
    pen = QPen(ink, max(1.6, size * 0.08))
    pen.setCapStyle(Qt.RoundCap)
    pen.setJoinStyle(Qt.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)
    eye = QPainterPath()
    eye.moveTo(w * 0.10, h * 0.5)
    eye.quadTo(w * 0.5, h * 0.04, w * 0.90, h * 0.5)
    eye.quadTo(w * 0.5, h * 0.96, w * 0.10, h * 0.5)
    p.drawPath(eye)
    p.setPen(Qt.NoPen)
    p.setBrush(ink)
    p.drawEllipse(QPointF(w * 0.5, h * 0.5), w * 0.125, w * 0.125)
    if kind == "eye_off":
        # clear a slim halo through the eye first, then the slash — reads
        # as an eye-off glyph on any background colour
        slash = QPen(Qt.black, max(3.6, size * 0.19))
        slash.setCapStyle(Qt.FlatCap)
        p.setCompositionMode(QPainter.CompositionMode_Clear)
        p.setPen(slash)
        p.drawLine(QPointF(w * 0.2, h * 0.2), QPointF(w * 0.8, h * 0.8))
        p.setCompositionMode(QPainter.CompositionMode_SourceOver)
        slash.setColor(ink)
        slash.setWidthF(max(2.0, size * 0.095))
        p.setPen(slash)
        p.drawLine(QPointF(w * 0.2, h * 0.2), QPointF(w * 0.8, h * 0.8))


def _paint_keys_glyph(p, color, w, h, size):
    ink = QColor(color)
    pen = QPen(ink, max(1.4, size * 0.075))
    pen.setJoinStyle(Qt.MiterJoin)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)
    p.drawRect(QRectF(w * 0.10, h * 0.22, w * 0.80, h * 0.56))
    p.setPen(Qt.NoPen)
    p.setBrush(ink)
    for y in (0.31, 0.42):
        for c in range(4):
            p.drawRect(QRectF(w * (0.19 + c * 0.16), h * y, w * 0.105, h * 0.065))
    p.drawRect(QRectF(w * 0.30, h * 0.57, w * 0.40, h * 0.065))
    p.drawRect(QRectF(w * 0.17, h * 0.57, w * 0.075, h * 0.065))
    p.drawRect(QRectF(w * 0.755, h * 0.57, w * 0.075, h * 0.065))


def _paint_replay_glyph(p, color, w, h, size):
    ink = QColor(color)
    pen = QPen(ink, max(1.8, size * 0.095))
    pen.setCapStyle(Qt.FlatCap)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)
    cx, cy, r = w * 0.5, h * 0.5, w * 0.31
    start, span = 62.0, 256.0
    p.drawArc(QRectF(cx - r, cy - r, 2.0 * r, 2.0 * r), int(start * 16), int(span * 16))
    # arrowhead on the arc's leading end, pointing along the sweep
    end = math.radians(start + span)
    ex, ey = cx + r * math.cos(end), cy - r * math.sin(end)
    tx, ty = -math.sin(end), -math.cos(end)
    nx, ny = -ty, tx
    arm, half = w * 0.24, w * 0.17
    p.setPen(Qt.NoPen)
    p.setBrush(ink)
    p.drawPolygon(
        [
            QPointF(ex + tx * arm, ey + ty * arm),
            QPointF(ex + nx * half, ey + ny * half),
            QPointF(ex - nx * half, ey - ny * half),
        ]
    )


def _paint_search_glyph(p, color, w, h, size):
    pen = QPen(QColor(color), max(1.8, size * 0.095))
    pen.setCapStyle(Qt.SquareCap)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)
    p.drawEllipse(QPointF(w * 0.42, h * 0.42), w * 0.24, h * 0.24)
    p.drawLine(QPointF(w * 0.61, h * 0.61), QPointF(w * 0.83, h * 0.83))


def _paint_utility_glyph(p, kind, color, w, h, size):
    if kind in ("eye", "eye_off"):
        _paint_eye_glyph(p, kind, color, w, h, size)
    elif kind == "keys":
        _paint_keys_glyph(p, color, w, h, size)
    elif kind == "replay":
        _paint_replay_glyph(p, color, w, h, size)
    elif kind == "search":
        _paint_search_glyph(p, color, w, h, size)


def media_icon(kind, color, size=20):
    """Self-drawn glyphs — Qt's standard icons ignore the QSS text color and
    render near-black on the dark theme. Transport kinds are
    back/pause/play/next; utility buttons use eye/eye_off (reveal all),
    keys (shortcut legend) and replay/search (rewind continuation)."""
    color_key = QColor(color).name(QColor.HexArgb)
    key = (kind, color_key, size)
    cached = _ICON_CACHE.get(key)
    if cached is not None:
        return cached
    pm = QPixmap(size, size)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(color))
    w, h = size, size
    if kind in ("pause", "play", "back", "next"):
        _paint_transport_glyph(p, kind, w, h, size)
    else:
        _paint_utility_glyph(p, kind, color, w, h, size)
    p.end()
    icon = QIcon(pm)
    if len(_ICON_CACHE) >= _ICON_CACHE_MAX:
        _ICON_CACHE.clear()
    _ICON_CACHE[key] = icon
    return icon
