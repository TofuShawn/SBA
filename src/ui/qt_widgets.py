# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""Shared self-painted Qt widgets (NativeBanner, ChamferButton, EndfieldPage).

Split out of ui.qtui (H2). Theme state (PAL, ...) stays in ui.qtui; every
colour lookup reads through the live ``qtui`` module so a direct
``qtui.PAL`` rebind or a live theme switch is seen here immediately (D47).
"""

from collections import OrderedDict
import math
import os

from PySide6.QtCore import QEasingCurve, QPointF, QRectF, Qt, QTimer, QVariantAnimation
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QWidget

from session.SBA import native_report, t
from ui import qtui


class NativeBanner(QFrame):
    """A persistent strip naming a missing native binary.

    The dialog above only fires when someone presses Start. A packaged user who
    never presses it — or who is running Normal mode and will hit the engine
    wall on the first move — gets no signal at all from a menu that otherwise
    looks healthy, so the diagnosis also sits on the menu permanently. The
    strip carries the one-line summary; the button opens the full text.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("nativeBanner")
        row = QHBoxLayout(self)
        row.setContentsMargins(12, 6, 12, 6)
        self.label = QLabel("")
        self.label.setObjectName("nativeBannerText")
        self.label.setWordWrap(True)
        self.button = QPushButton(t("Details", "詳情"))
        self.button.setObjectName("nativeBannerBtn")
        self.button.clicked.connect(lambda: qtui._show_native_failure(self))
        row.addWidget(self.label, 1)
        row.addWidget(self.button, 0)
        self.refresh()

    def refresh(self):
        """Re-read the native layer; hide the strip when everything loads."""
        report = native_report()
        if report is None:
            self.setVisible(False)
            return
        self.setVisible(True)
        self.label.setText(t("Native layer incomplete", "原生層不完整") + "：" + report["summary"])


class ChamferButton(QPushButton):
    """Endfield button: self-painted block. Hover/press wipes
    signal yellow in from the left (mech curve), disabled fills with 45°
    hatch. Fully self-painted (no QSS).

    The trapezoid slant is NOT a per-button decoration — it is reserved for
    two adjacent buttons interlocking as a pair with a parallel slanted
    seam: the left piece slants its right edge (slant='r'), the right piece
    its left edge (slant='l'). Everything else is a plain rectangle.

    kind: 'default' graphite block · 'primary' signal border + signal text ·
          'ghost' quiet variant for secondary navigation.
    """

    _MECH = None  # lazily built bezier (0.7, 0, 0.2, 1)

    def __init__(self, text="", parent=None, kind="default", slant=None):
        super().__init__(text, parent)
        self.kind = kind
        self.slant = slant
        self._wipe = 0.0
        self._wipe_anim = QVariantAnimation(self)
        self._wipe_anim.setDuration(150)
        self._wipe_anim.setStartValue(0.0)
        self._wipe_anim.setEndValue(1.0)
        if ChamferButton._MECH is None:
            ec = QEasingCurve(QEasingCurve.BezierSpline)
            ec.addCubicBezierSegment(QPointF(0.7, 0.0), QPointF(0.2, 1.0), QPointF(1.0, 1.0))
            ChamferButton._MECH = ec
        self._wipe_anim.setEasingCurve(ChamferButton._MECH)
        self._wipe_anim.valueChanged.connect(self._on_wipe)
        self.setCursor(Qt.PointingHandCursor)
        # mono role (review): JetBrains Mono 13px DemiBold on the widget
        # itself, so _deck_button's QFontMetrics measure what paint draws
        f = QFont()
        f.setFamilies(qtui.MONO_FAMILIES + qtui.FONT_FAMILIES)
        f.setPixelSize(13)
        f.setWeight(QFont.DemiBold)
        self.setFont(f)

    def _on_wipe(self, v):
        self._wipe = float(v)
        self.update()

    def enterEvent(self, e):
        if self.isEnabled() and self.kind != "ghost":
            self._wipe_anim.stop()
            self._wipe_anim.setStartValue(self._wipe)
            self._wipe_anim.setEndValue(1.0)
            self._wipe_anim.start()
        super().enterEvent(e)

    def leaveEvent(self, e):
        if self.isEnabled() and self.kind != "ghost":
            self._wipe_anim.stop()
            self._wipe_anim.setStartValue(self._wipe)
            self._wipe_anim.setEndValue(0.0)
            self._wipe_anim.start()
        super().leaveEvent(e)

    def _hatch(self, p, rect):
        """45-degree ink hatch — the disabled fill (endfield-ui token)."""
        p.save()
        p.setClipRect(rect)
        p.setPen(QPen(QColor(qtui.PAL["btn_hatch"]), 1))
        x = rect.left() - rect.height()
        while x < rect.right():
            p.drawLine(int(x), int(rect.bottom()), int(x + rect.height()), int(rect.top()))
            x += 6
        p.restore()

    @staticmethod
    def _paint_wipe(p, path, clip):
        """The signal wipe over `clip`, then a 1px keyline just inside the
        outline (btn_wipe_edge, clipped to the path). In DARK/LIGHT the
        keyline is the signal itself and vanishes; IKB draws it white so a
        hovered button on the Klein-blue command bar keeps its edge."""
        p.save()
        p.setClipRect(clip)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(qtui.PAL["btn_signal"]))
        p.drawPath(path)
        if qtui.PAL["btn_wipe_edge"] != qtui.PAL["btn_signal"]:
            p.setClipPath(path, Qt.IntersectClip)
            p.setPen(QPen(QColor(qtui.PAL["btn_wipe_edge"]), 2))
            p.setBrush(Qt.NoBrush)
            p.drawPath(path)
        p.restore()

    def paintEvent(self, e):
        p = QPainter(self)
        w, h = self.width(), self.height()
        ch = min(14, h // 3)
        wipe = 1.0 if self.isDown() else self._wipe
        path = QPainterPath()
        if self.slant == "r":  # pair left piece: right edge leans '/'
            path.moveTo(0, 0)
            path.lineTo(w, 0)
            path.lineTo(w - ch, h)
            path.lineTo(0, h)
        elif self.slant == "l":  # pair right piece: left edge leans '/'
            path.moveTo(ch, 0)
            path.lineTo(w, 0)
            path.lineTo(w, h)
            path.lineTo(0, h)
        else:
            path.addRect(QRectF(0, 0, w, h))
        path.closeSubpath()
        p.setRenderHint(QPainter.Antialiasing, True)

        if not self.isEnabled():
            p.setPen(QPen(QColor(qtui.PAL["btn_disabled_pen"]), 1))
            p.setBrush(QColor(qtui.PAL["btn_disabled_bg"]))
            p.drawPath(path)
            self._hatch(p, path.boundingRect())
            p.setPen(QColor(qtui.PAL["btn_disabled_text"]))
            p.setFont(self.font())
            p.drawText(self.rect(), Qt.AlignCenter, self.text())
            p.end()
            return

        bg = QColor(qtui.PAL["btn_bg_ghost"] if self.kind == "ghost" else qtui.PAL["btn_bg"])
        p.setPen(QPen(QColor(qtui.PAL["btn_pen"]), 1))
        p.setBrush(bg)
        p.drawPath(path)

        if self.kind == "primary":
            # structural left anchor bar + crisp 2px signal frame so primary
            # actions hold clear visual weight even before the hover wipe
            p.save()
            p.setClipPath(path)
            p.fillRect(QRectF(0, 0, 5, h), QColor(qtui.PAL["btn_signal"]))
            p.restore()
            p.setPen(QPen(QColor(qtui.PAL["btn_signal"]), 2))
            p.setBrush(Qt.NoBrush)
            p.drawPath(path)

        if wipe > 0.0:
            self._paint_wipe(p, path, QRectF(0, 0, w * wipe, h))

        text_color = (
            qtui.PAL["btn_text_wipe"]
            if wipe > 0.55
            else (qtui.PAL["btn_signal"] if self.kind == "primary" else qtui.PAL["btn_text"])
        )
        if self.kind == "ghost":
            text_color = qtui.PAL["btn_text_ghost"]
        if self.hasFocus():
            # QPainterPath has no adjusted(); a 2px signal pen IS the focus ring
            p.setPen(QPen(QColor(qtui.PAL["btn_signal"]), 2))
            p.setBrush(Qt.NoBrush)
            p.drawPath(path)

        p.setPen(QColor(text_color))
        p.setFont(self.font())
        p.drawText(self.rect(), Qt.AlignCenter, self.text())
        if self.icon() is not None and not self.icon().isNull():
            # QIcon.paint rejects QRectF; only QRect or int x/y/w/h overloads exist
            self.icon().paint(p, int((w - 20) / 2), int((h - 20) / 2), 20, 20)
        p.end()


def _deck_button(text, parent=None, primary=False, slant=None):
    btn = ChamferButton(text, parent, kind="primary" if primary else "default", slant=slant)
    fm = QFontMetrics(btn.font())
    pad = 48 + (14 if slant else 0)  # slanted pair pieces need seam clearance
    btn.setMinimumSize(max(140, fm.horizontalAdvance(text) + pad), 40)
    return btn


class EndfieldPage(QWidget):
    """Shared Endfield backdrop for the menu/game pages.

    Subclasses point BACKDROP (DARK) and IKB_BACKDROP (IKB) at vector SVG
    assets under static/backgrounds/; they are aspect-fill rendered once per
    (asset, size) via QSvgRenderer and cached. When an asset is missing the
    page falls back to procedural contour rings plus the giant hollow title.
    """

    BACKDROP = None  # e.g. 'static/backgrounds/topography-dark.svg'
    IKB_BACKDROP = None  # e.g. 'static/backgrounds/topography-ikb.svg'
    GIANT_TEXT = None  # only drawn in the procedural fallback
    _backdrop_cache = OrderedDict()
    _BACKDROP_CACHE_MAX = 12
    _svg_cache = {}

    def _backdrop_spec(self, blur=None):
        """Return (rel_path, wash, blur, base) for the active theme, or None."""
        if qtui.PAL.get("backdrops", True) and self.BACKDROP:
            return (
                self.BACKDROP,
                QColor(9, 9, 11, 84),
                5.0 if blur is None else blur,
                QColor("#131416"),
            )
        if QColor(qtui.PAL["page_rule"]).alpha() > 0 and self.IKB_BACKDROP:
            return (
                self.IKB_BACKDROP,
                None,
                2.5 if blur is None else blur,
                QColor("#E9EFF9"),
            )
        return None

    def frosted_backdrop(self):
        """Return a heavier blurred backdrop pixmap for frosted glass panels."""
        spec = self._backdrop_spec(blur=14.0)
        if spec is None:
            return None
        if getattr(self, "_backdrop_resizing", False):
            rel_path, wash, blur, _base = spec
            layers = getattr(self, "_backdrop_layers", None)
            wash_key = wash.rgba() if wash is not None else 0
            stale = layers.get((rel_path, wash_key, blur)) if layers else None
            if stale is not None and not stale.isNull():
                return stale
        return self._render_svg_layer(*spec)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        gallery = QColor(qtui.PAL["page_rule"]).alpha() > 0
        spec = self._backdrop_spec()
        if spec is not None and self._paint_svg_backdrop(painter, *spec):
            if gallery:
                if self.width() >= 200 and self.height() >= 200:
                    painter.fillRect(QRectF(0, 0, 4, self.height()), QColor("#002FA7"))
                self._paint_rules(painter)
            painter.end()
            return
        if gallery:
            self._paint_ikb_ground(painter)
            if self.width() >= 200 and self.height() >= 200:
                painter.fillRect(QRectF(0, 0, 4, self.height()), QColor("#002FA7"))
            self._paint_rules(painter)
            painter.end()
            return
        self._paint_contours(painter)
        self._paint_rules(painter)
        if self.GIANT_TEXT:
            self._paint_giant(painter)
        painter.end()

    def _paint_ikb_ground(self, painter):
        """Fallback archival paper wash for IKB when no SVG backdrop loads."""
        painter.fillRect(self.rect(), QColor("#E9EFF9"))

    @classmethod
    def _svg_renderer(cls, rel_path):
        renderer = cls._svg_cache.get(rel_path)
        if renderer is None:
            path = os.path.join(qtui.ROOT, rel_path)
            if not os.path.isfile(path):
                return None
            r = QSvgRenderer(path)
            if not r.isValid():
                return None
            cls._svg_cache[rel_path] = r
            renderer = r
        return renderer

    def _render_svg_layer(self, rel_path, wash=None, blur=0.0, base=None):
        """Render an SVG backdrop aspect-fill to widget size with optional
        padded Gaussian blur and wash overlay, shared across pages via LRU."""
        w, h = self.width(), self.height()
        if w < 1 or h < 1:
            return None
        renderer = self._svg_renderer(rel_path)
        if renderer is None:
            return None
        dpr = max(1.0, float(self.devicePixelRatioF()))
        dpr_key = round(dpr, 3)
        size_key = (w, h, dpr_key)
        layers = getattr(self, "_backdrop_layers", None)
        if layers is None or getattr(self, "_backdrop_layers_size", None) != size_key:
            layers = {}
            self._backdrop_layers = layers
            self._backdrop_layers_size = size_key
        wash_key = wash.rgba() if wash is not None else 0
        local_key = (rel_path, wash_key, blur)
        cached = layers.get(local_key)
        if cached is not None:
            return cached
        phys_w = max(1, int(round(w * dpr)))
        phys_h = max(1, int(round(h * dpr)))
        base_key = base.rgba() if base is not None else 0
        shared_key = (qtui.ROOT, rel_path, phys_w, phys_h, dpr_key, wash_key, blur, base_key)
        shared = EndfieldPage._backdrop_cache.get(shared_key)
        if shared is not None:
            EndfieldPage._backdrop_cache.move_to_end(shared_key)
            layers[local_key] = shared
            return shared
        phys_blur = blur * dpr
        pad = int(math.ceil(phys_blur * 2)) if phys_blur > 0 else 0
        pw, ph = phys_w + 2 * pad, phys_h + 2 * pad
        vb = renderer.viewBoxF()
        iw = vb.width() if vb.width() > 0 else float(renderer.defaultSize().width() or w)
        ih = vb.height() if vb.height() > 0 else float(renderer.defaultSize().height() or h)
        scale = max(pw / iw, ph / ih)
        dw, dh = iw * scale, ih * scale
        target = QRectF((pw - dw) / 2.0, (ph - dh) / 2.0, dw, dh)
        composed = QPixmap(pw, ph)
        composed.fill(base if base is not None else Qt.transparent)
        cp = QPainter(composed)
        cp.setRenderHint(QPainter.Antialiasing, True)
        renderer.render(cp, target)
        cp.end()
        if phys_blur > 0:
            composed = qtui._blur_pixmap(composed, phys_blur)
        cropped = composed.copy(pad, pad, phys_w, phys_h) if pad > 0 else composed
        if wash is not None:
            wp = QPainter(cropped)
            wp.fillRect(0, 0, phys_w, phys_h, wash)
            wp.end()
        cropped.setDevicePixelRatio(dpr)
        EndfieldPage._backdrop_cache[shared_key] = cropped
        if len(EndfieldPage._backdrop_cache) > EndfieldPage._BACKDROP_CACHE_MAX:
            EndfieldPage._backdrop_cache.popitem(last=False)
        layers[local_key] = cropped
        return cropped

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # During interactive window dragging, avoid synchronously re-rasterizing
        # and Gaussian-blurring the full-window SVG on every pixel step.
        if getattr(self, "_backdrop_layers", None):
            self._backdrop_resizing = True
            timer = getattr(self, "_backdrop_resize_timer", None)
            if timer is None:
                timer = QTimer(self)
                timer.setSingleShot(True)
                timer.setInterval(120)
                timer.timeout.connect(self._finish_backdrop_resize)
                self._backdrop_resize_timer = timer
            timer.start()

    def _finish_backdrop_resize(self):
        self._backdrop_resizing = False
        self.update()

    def _paint_svg_backdrop(self, painter, rel_path, wash=None, blur=0.0, base=None):
        if getattr(self, "_backdrop_resizing", False):
            layers = getattr(self, "_backdrop_layers", None)
            wash_key = wash.rgba() if wash is not None else 0
            stale = layers.get((rel_path, wash_key, blur)) if layers else None
            if stale is not None and not stale.isNull():
                painter.save()
                painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
                painter.drawPixmap(self.rect(), stale)
                painter.restore()
                return True
        layer = self._render_svg_layer(rel_path, wash=wash, blur=blur, base=base)
        if layer is None:
            return False
        painter.drawPixmap(0, 0, layer)
        return True

    def _paint_contours(self, painter):
        """endfield contour: small open arcs in two corners only, in the
        page_contour ink (page ink at 9% for DARK/LIGHT, Klein blue for
        IKB) — never closed rings across the page."""
        w, h = self.width(), self.height()
        if w < 200 or h < 200:
            return
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(QColor(qtui.PAL["page_contour"]), 1))
        for cx, cy, start in ((0, 0, 0), (w, h, 1800)):
            for i in range(4):
                r = 70 + i * 34
                rect = QRectF(cx - r, cy - r, r * 2, r * 2)
                painter.drawArc(rect, start, 95 * 16)  # open, never closed

    RULE_INSET = 6.0  # the gallery rule's distance from the page edge
    RULE_STEP = 24  # minor tick pitch; every fifth tick is a major one

    def _paint_rules(self, painter):
        """Architectural drawing layer for IKB: a quiet coordinate ruler
        on the left and bottom margins plus printer's crop marks in the
        corners. page_rule is transparent in DARK and LIGHT, so only IKB draws it."""
        ink = QColor(qtui.PAL["page_rule"])
        w, h = self.width(), self.height()
        if ink.alpha() == 0 or w < 200 or h < 200:
            return
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing, False)  # crisp 1px
        painter.setPen(QPen(ink, 1))
        painter.setBrush(Qt.NoBrush)
        x0, y1 = self.RULE_INSET, h - 1 - self.RULE_INSET
        for k, y in enumerate(range(int(y1), 0, -self.RULE_STEP)):
            painter.drawLine(QPointF(x0, y), QPointF(x0 + (9 if k % 5 == 0 else 4), y))
        for k, x in enumerate(range(int(x0), w, self.RULE_STEP)):
            painter.drawLine(QPointF(x, y1), QPointF(x, y1 - (9 if k % 5 == 0 else 4)))
        self._paint_crop_marks(painter, w, h)
        painter.restore()

    def _paint_crop_marks(self, painter, w, h):
        """Printer's crop marks in the top-right and bottom-right corners
        (the left and bottom edges carry the ruler)."""
        m, arm = self.RULE_INSET, 14.0
        for cx, cy, dy in ((w - 1 - m, m, 1), (w - 1 - m, h - 1 - m, -1)):
            painter.drawLine(QPointF(cx - arm, cy), QPointF(cx, cy))
            painter.drawLine(QPointF(cx, cy), QPointF(cx, cy + dy * arm))

    def _paint_giant(self, painter):
        w, h = self.width(), self.height()
        font = qtui._display_font(int(min(w, h) * 0.30))
        path = QPainterPath()
        path.addText(QPointF(w * 0.05, h * 0.62), font, self.GIANT_TEXT)
        painter.setPen(QPen(QColor(qtui.PAL["page_watermark"]), 1))
        painter.setBrush(Qt.NoBrush)
        painter.drawPath(path)
