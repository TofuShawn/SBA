# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""PySide6 desktop UI for SBA (Basically Awful).

Shares the game rules (game.py) and the AI engines (ai.py) with the TUI.

Run:
    python qtui.py            # desktop app

Maintenance notes:
- Two skins share one widget tree: Endfield (DARK, the default) and IKB
  (white paper, Klein-blue elements). Colors come from PALETTE, never
  from a literal; set_theme switches live (Settings page).
- Fonts prefer Noto Sans TC; 微软雅黑 is not installed on every system.
- Won chunks fill with the winner's color; hovering reveals the cells.
"""

import argparse
import functools
import logging
import math
import os
import sys
import time

try:
    from PySide6.QtCore import (
        QEasingCurve,
        QPoint,
        QPropertyAnimation,
        QPointF,
        QRect,
        QRectF,
        QSettings,
        Qt,
        QThread,
        QTimer,
        QVariantAnimation,
        Signal,
    )
    from PySide6.QtGui import (
        QBrush,
        QColor,
        QFont,
        QFontDatabase,
        QFontMetrics,
        QIcon,
        QImage,
        QPainter,
        QPainterPath,
        QPen,
        QPixmap,
        QPolygonF,
    )
    from PySide6.QtCharts import QChart, QChartView, QLineSeries, QScatterSeries, QValueAxis
    from PySide6.QtSvg import QSvgRenderer
    from PySide6.QtWidgets import (
        QApplication,
        QCheckBox,
        QComboBox,
        QFrame,
        QHBoxLayout,
        QLabel,
        QGraphicsBlurEffect,
        QGraphicsOpacityEffect,
        QGraphicsPixmapItem,
        QGraphicsScene,
        QListWidget,
        QListWidgetItem,
        QMainWindow,
        QMessageBox,
        QProgressBar,
        QPushButton,
        QScrollArea,
        QSlider,
        QSpinBox,
        QStackedWidget,
        QVBoxLayout,
        QWidget,
    )
except ImportError:
    print("PySide6 is not installed for this Python interpreter.")
    print("Install the desktop UI with:  python -m pip install -r requirements.txt")
    raise SystemExit(1) from None

from core.game import (
    X,
    O,
    EMPTY,
    NormalGame,
    apply_move,
    micro_win_line,
)
from az.rustbridge import RustUltimateGame
from engines import cengine
from engines.ai import (
    get_ai_move,
    analyze_position,
    move_text,
    az_policy_priors,
    cfg_engine,
    cfg_session,
    save_engine_config,
)
from session.SBA import (
    AI_OPTIONS,
    ai_options_annotated,
    ai_options_for,
    _az_engine_unavailable,
    board_report,
    engine_dependency_report,
    REASON_TEXT,
    current_side_type,
    history_point,
    is_ai_turn,
    log,
    native_report,
    new_session,
    replay_to,
    side_label,
    side_types,
    t,
)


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
        self.button.clicked.connect(lambda: _show_native_failure(self))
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


# Font stack: HarmonyOS Sans / Noto Sans TC when installed; Segoe UI/雅黑 are
# fallbacks so CJK and Latin both render cleanly.
FONT_FAMILIES = [
    "HarmonyOS Sans TC",
    "HarmonyOS Sans SC",
    "Noto Sans TC",
    "Noto Sans SC",
    "Microsoft YaHei",
    "Segoe UI",
]


def _blur_pixmap(pm, radius):
    """Return a blurred copy of ``pm`` (frosted-glass backdrop)."""
    if radius <= 0:
        return pm
    scene = QGraphicsScene()
    item = QGraphicsPixmapItem(pm)
    blur = QGraphicsBlurEffect()
    blur.setBlurRadius(radius)
    item.setGraphicsEffect(blur)
    scene.addItem(item)
    out = QImage(pm.size(), QImage.Format_ARGB32_Premultiplied)
    out.fill(Qt.transparent)
    rp = QPainter(out)
    scene.render(rp, QRectF(), QRectF(0, 0, pm.width(), pm.height()))
    rp.end()
    return QPixmap.fromImage(out)


# Role-based typography (review): DISPLAY = Inter Black, tight tracking, for
# brand blocks; MONO = JetBrains Mono, wide tracking, for field labels; BODY = CJK.
DISPLAY_FAMILIES = ["Inter", "Segoe UI"]
MONO_FAMILIES = ["JetBrains Mono", "Cascadia Mono", "Consolas", "Courier New"]

# repo root: this file lives in src/ui/, so three dirnames up; tracked
# assets (static/) stay at the root
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_FONT_LOADED = False


def load_app_font():
    """Register the bundled fonts once (needs a QApplication)."""
    global _FONT_LOADED
    if _FONT_LOADED:
        return
    _FONT_LOADED = True
    base = os.path.join(ROOT, "static", "fonts")
    for name in (
        "Inter-Regular.ttf",
        "Inter-Bold.ttf",
        "Inter-ExtraBold.ttf",
        "Inter-Black.ttf",
        "JetBrainsMono-Medium.ttf",
        "JetBrainsMono-Bold.ttf",
    ):
        path = os.path.join(base, name)
        if os.path.isfile(path) and QFontDatabase.addApplicationFont(path) < 0:
            log.warning("font failed to load from %s", path)


def _first_available(fams):
    available = set(QFontDatabase.families())
    for fam in fams:
        if fam in available:
            return QFont(fam)
    return QFont()


def _display_font(size):
    """Inter Black display role — mass, tight tracking, no synthetic bold."""
    f = _first_available(DISPLAY_FAMILIES)
    f.setPixelSize(size)
    f.setWeight(QFont.Black)
    # negative tracking: the Inter-900 dense-block look (archive reference)
    f.setLetterSpacing(QFont.AbsoluteSpacing, round(size * -0.03, 2))
    return f


def _mono_font(size, weight=QFont.DemiBold):
    """JetBrains Mono role — every field label, readout and button."""
    f = _first_available(MONO_FAMILIES)
    f.setPixelSize(size)
    f.setWeight(weight)
    f.setLetterSpacing(QFont.AbsoluteSpacing, max(0.5, round(size * 0.05, 2)))
    return f


def anim_enabled():
    """Master switch for non-essential animation (Reduce Motion checkbox)."""
    return not QSettings("SBA", "SBA").value("reduce_motion", False, type=bool)


def deck_label(text, size=12, accent=False):
    """Field-console label: JetBrains Mono, uppercase, +0.05em."""
    lab = QLabel(text.upper() if text.isascii() else text)
    font = _mono_font(size, QFont.Medium)
    lab.setFont(font)
    lab.setObjectName("deckAccent" if accent else "deck")
    # Inline sheet: keeps the per-call size above the app-wide 16px rule.
    lab.setStyleSheet(f"font-size: {size}px;")
    return lab


def deck_num(text):
    """Oversized engineering section numeral (background watermark)."""
    lab = QLabel(text)
    font = _display_font(36)
    lab.setFont(font)
    lab.setObjectName("deckNum")
    lab.setStyleSheet("font-size: 36px;")
    return lab


def make_stripe():
    """Endfield magenta/green/yellow technical marker (one per screen)."""
    stripe = QWidget()
    stripe.setObjectName("stripeBar")
    stripe.setFixedHeight(3)
    lay = QHBoxLayout(stripe)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(0)
    for name in ("stripeM", "stripeG", "stripeY"):
        seg = QFrame()
        seg.setObjectName(name)
        seg.setFixedSize(36, 3)
        lay.addWidget(seg)
    lay.addStretch(1)
    return stripe


def _media_icon(kind, color=None, size=20):
    """Self-drawn transport glyph (back/pause/play/next) — Qt's standard
    icons ignore the QSS text color and render near-black on the dark
    theme (user feedback: "black icon in black background"). The glyph
    takes the icon-ink token, so it follows a live theme switch."""
    color = PAL["icon_ink"] if color is None else color
    pm = QPixmap(size, size)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(color))
    w, h = size, size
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
    p.end()
    return QIcon(pm)


# Go-style clock presets — main seconds, byo-yomi seconds per move,
# and the number of byo-yomi periods before a timeout loses the game.
CLOCK_PRESETS = {
    "off": None,
    "blitz": {"main": 180.0, "byo_time": 10.0, "periods": 3},
    "rapid": {"main": 300.0, "byo_time": 20.0, "periods": 3},
    "classical": {"main": 600.0, "byo_time": 30.0, "periods": 5},
}


# Theme layer. BoardWidget and the self-painted widgets read their colors
# from PAL at PAINT TIME — a theme switch is a module-global rebind
# (set_theme) plus a widget-wide update(); no widget rebuilds. A color
# that cannot wait for paint time (an inline stylesheet, a chart pen, an
# icon) is resolved in its owner's apply_theme(), which set_theme calls
# after the rebind. Chrome beyond the paint tokens lives in
# static/<theme>.qss (see _QSS_FILES). "backdrops" gates the survey-image
# page backgrounds (light themes run plain). Translucent tokens are
# #AARRGGBB: QColor() parses no rgba(...) string, and an invalid color
# paints nothing.
PALETTE = {
    "LIGHT": {
        "backdrops": False,
        "x": "#242424",
        "o": "#A29A00",
        "cell_empty": "#ECEDEE",
        "cell_filled": "#DFE1E3",
        "macro_active": "#14A29A00",
        "active_outline": "#8A8400",
        "macro_won_x": "#1A242424",
        "macro_won_o": "#1AA29A00",
        "grid_line": "#C6C8CC",
        "macro_line": "#8A8D91",
        "flash": "#8A8400",
        "win_fill_x": "#242424",
        "win_fill_o": "#A29A00",
        "win_mark": "#FFFFFF",
        "win_accent": "#E8721C",
        "win_accent_mark": "#FFFFFF",
        "plate": "#ECEDEE",
        "frame": "#8A8D91",
        "deck_base": "#FFFFFF",
        "deck_ink": "#111111",
        "bar_bg": "#F0F1F3",
        "bar_ink": "#111111",
        "bar_signal": "#8A8400",
        "bar_muted": "#5A6273",
        "badge_bg": "#242424",
        "badge_ink": "#FFFFFF",
        "chart_base": "#FFFFFF",
        "chart_axis": "#333333",
        "chart_grid": "#C6C8CC",
        "chart_minor": "#0D242424",
        "chart_line": "#8A8400",
        "hist_dot": "#8A8400",
        "hatch_base": "#ECEDEE",
        "hatch_text": "#5A6273",
        "icon_ink": "#242424",
        "btn_bg": "#DFE1E3",
        "btn_bg_ghost": "#FFFFFF",
        "btn_pen": "#8A8D91",
        "btn_signal": "#8A8400",
        "btn_text": "#242424",
        "btn_text_ghost": "#242424",
        "btn_text_wipe": "#FFFFFF",
        "btn_hatch": "#9AA0A8",
        "btn_disabled_pen": "#A8ADB4",
        "btn_disabled_bg": "#E4E6E9",
        "btn_disabled_text": "#8B9096",
        "btn_wipe_edge": "#8A8400",
        "x_ink": "#242424",
        "o_ink": "#A29A00",
        "page_contour": "#17111111",
        "page_watermark": "#16111111",
        "page_rule": "#00000000",
    },
    "DARK": {
        "backdrops": True,
        "x": "#F7F7F7",
        "o": "#FFFA00",
        "cell_empty": "#0A0A0C",
        "cell_filled": "#121317",
        "macro_active": "#0FFFFA00",
        "active_outline": "#FFFA00",
        "macro_won_x": "#17F7F7F7",
        "macro_won_o": "#17FFFA00",
        "grid_line": "#232529",
        "macro_line": "#35373C",
        "flash": "#FFFA00",
        "win_fill_x": "#F7F7F7",
        "win_fill_o": "#FFFA00",
        "win_mark": "#09090B",
        # signal orange on the connected win line (was olive green; orange
        # separates from the yellow O-side accent); its badge stays ink
        "win_accent": "#E8721C",
        "win_accent_mark": "#09090B",
        "plate": "#0D0E10",
        "frame": "#35373C",
        "deck_base": "#0D0E10",
        "deck_ink": "#EDEDED",
        "bar_bg": "#161616",
        "bar_ink": "#EDEDED",
        "bar_signal": "#FFFA00",
        "bar_muted": "#A3A3A3",
        "badge_bg": "#FFFA00",
        "badge_ink": "#161616",
        "chart_base": "#0D0E10",
        "chart_axis": "#C6C9CE",
        "chart_grid": "#35373C",
        "chart_minor": "#0CFFFFFF",
        "chart_line": "#585858",
        "hist_dot": "#FFFA00",
        "hatch_base": "#1D1D1D",
        "hatch_text": "#A3A3A3",
        "icon_ink": "#F7F7F7",
        "btn_bg": "#222222",
        "btn_bg_ghost": "#161616",
        "btn_pen": "#353535",
        "btn_signal": "#FFFA00",
        "btn_text": "#EDEDED",
        "btn_text_ghost": "#EDEDED",
        "btn_text_wipe": "#161616",
        "btn_hatch": "#3a3a3a",
        "btn_disabled_pen": "#2a2a2a",
        "btn_disabled_bg": "#1c1c1c",
        "btn_disabled_text": "#6a6a6a",
        "btn_wipe_edge": "#FFFA00",
        "x_ink": "#F7F7F7",
        "o_ink": "#FFFA00",
        "page_contour": "#17EDEDED",
        "page_watermark": "#16EDEDED",
        "page_rule": "#00000000",
    },
    # IKB: white paper, black ink, International Klein Blue for every
    # element, 水洗藍 for X and yellow for O. Pure yellow is 1.07:1 on
    # white, so the O strokes take a deep gold while the O fills keep the
    # bright one. The board sits on a blue-grey plate so its white tiles
    # read as a surface of their own against the white page and cards;
    # played tiles take a faint tint, the macro rules a dark slate.
    "IKB": {
        "backdrops": False,
        "x": "#7EA6E0",
        "o": "#D4A400",
        "cell_empty": "#FFFFFF",
        "cell_filled": "#F1F4FB",
        "macro_active": "#17002FA7",
        "active_outline": "#002FA7",
        "macro_won_x": "#387EA6E0",
        "macro_won_o": "#30D4A400",
        "grid_line": "#C9D3E6",
        "macro_line": "#5E6E93",
        "flash": "#002FA7",
        "win_fill_x": "#7EA6E0",
        "win_fill_o": "#FFD60A",
        "win_mark": "#0B0B0C",
        "win_accent": "#002FA7",
        "win_accent_mark": "#FFFFFF",
        "plate": "#DFE6F3",
        "frame": "#8FA2CC",
        "deck_base": "#FFFFFF",
        "deck_ink": "#0B0B0C",
        "bar_bg": "#002FA7",
        "bar_ink": "#FFFFFF",
        "bar_signal": "#FFD60A",
        "bar_muted": "#BFCBE9",
        "badge_bg": "#FFD60A",
        "badge_ink": "#0B0B0C",
        "chart_base": "#FFFFFF",
        "chart_axis": "#333A4D",
        "chart_grid": "#C3CEE3",
        "chart_minor": "#14002FA7",
        "chart_line": "#8A94AB",
        "hist_dot": "#002FA7",
        "hatch_base": "#F1F4FA",
        "hatch_text": "#5A6273",
        "icon_ink": "#0B0B0C",
        "btn_bg": "#E9EEF8",
        "btn_bg_ghost": "#FFFFFF",
        "btn_pen": "#B9C6E0",
        "btn_signal": "#002FA7",
        "btn_text": "#0B0B0C",
        "btn_text_ghost": "#0B0B0C",
        "btn_text_wipe": "#FFFFFF",
        "btn_hatch": "#AEB8CC",
        "btn_disabled_pen": "#C5CCD9",
        "btn_disabled_bg": "#F1F3F7",
        "btn_disabled_text": "#737B8C",
        # a white keyline inside the Klein-blue wipe: a hovered button on
        # the Klein-blue command bar would otherwise melt into the bar
        "btn_wipe_edge": "#FFFFFF",
        # text-weight side colors: 水洗藍 is 2.5:1 and the gold 2.1:1 on
        # white, too faint for the status glyph and the win-rate readout
        "x_ink": "#2F5FA8",
        "o_ink": "#8A6A00",
        # gallery ground (no survey images): Klein-blue contours, watermark
        # and the architectural rule/tick layer; alpha 0 turns a layer off
        "page_contour": "#2E002FA7",
        "page_watermark": "#1F002FA7",
        "page_rule": "#38002FA7",
    },
}

# The Settings page offers only themes that own a stylesheet; LIGHT is a
# board palette without one and stays reachable from config.toml alone.
THEME_ORDER = ("DARK", "IKB")
THEME_LABELS = {
    "DARK": ("Endfield — charcoal & signal yellow", "終末地 — 炭灰 × 訊號黃"),
    "IKB": ("IKB — white & Klein blue", "IKB — 純白 × 克萊因藍"),
    "LIGHT": ("Light — board palette only", "淺色 — 僅棋盤調色"),
}


def _startup_theme():
    name = cfg_session("theme", "DARK")
    return name if name in PALETTE else "DARK"


ACTIVE_THEME = _startup_theme()
PAL = PALETTE[ACTIVE_THEME]


def set_theme(name):
    """Switch the live theme: rebind PAL (every paint site reads it at
    paint time), reapply the theme QSS, let the widgets that resolve colors
    at construction time resolve them again (apply_theme), and repaint
    everything. Persists to config.toml ([session] theme) — survives
    restarts."""
    global ACTIVE_THEME, PAL, QSS
    if name not in PALETTE:
        log.warning("set_theme: unknown theme %r", name)
        return False
    if name == ACTIVE_THEME:
        return True
    old_qss = QSS
    ACTIVE_THEME = name
    PAL = PALETTE[name]
    QSS = _load_qss(name)
    app = QApplication.instance()
    if app is not None:
        app.setStyleSheet(QSS)
        for w in app.allWidgets():
            # A widget carrying the theme sheet itself (MainWindow) outranks
            # the application sheet in Qt's cascade whatever the selector —
            # move it too, or the switch never reaches its children.
            if w.styleSheet() == old_qss:
                w.setStyleSheet(QSS)
            apply = getattr(w, "apply_theme", None)
            if apply is not None:
                apply()
            # QWidget.update(w): QListView carries an update(QModelIndex)
            # overload that a bare w.update() would bind to on PySide6
            QWidget.update(w)
    save_engine_config({"session": {"theme": name}})
    return True


def switchable_themes():
    """Names the Settings page offers: every theme with a stylesheet, plus
    the active one so a config-only theme can still be switched away from."""
    names = list(THEME_ORDER)
    if ACTIVE_THEME not in names:
        names.append(ACTIVE_THEME)
    return names


# ---------------------------------------------------------------------------
# Combo factory (plain QComboBox; the theme does the rest via QSS)
# ---------------------------------------------------------------------------


def _deck_combo(parent=None):
    return QComboBox(parent)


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
        f.setFamilies(MONO_FAMILIES + FONT_FAMILIES)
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
        p.setPen(QPen(QColor(PAL["btn_hatch"]), 1))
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
        p.setBrush(QColor(PAL["btn_signal"]))
        p.drawPath(path)
        if PAL["btn_wipe_edge"] != PAL["btn_signal"]:
            p.setClipPath(path, Qt.IntersectClip)
            p.setPen(QPen(QColor(PAL["btn_wipe_edge"]), 2))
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
            p.setPen(QPen(QColor(PAL["btn_disabled_pen"]), 1))
            p.setBrush(QColor(PAL["btn_disabled_bg"]))
            p.drawPath(path)
            self._hatch(p, path.boundingRect())
            p.setPen(QColor(PAL["btn_disabled_text"]))
            p.setFont(self.font())
            p.drawText(self.rect(), Qt.AlignCenter, self.text())
            p.end()
            return

        bg = QColor(PAL["btn_bg_ghost"] if self.kind == "ghost" else PAL["btn_bg"])
        p.setPen(QPen(QColor(PAL["btn_pen"]), 1))
        p.setBrush(bg)
        p.drawPath(path)

        if self.kind == "primary":
            # structural left anchor bar + crisp 2px signal frame so primary
            # actions hold clear visual weight even before the hover wipe
            p.save()
            p.setClipPath(path)
            p.fillRect(QRectF(0, 0, 5, h), QColor(PAL["btn_signal"]))
            p.restore()
            p.setPen(QPen(QColor(PAL["btn_signal"]), 2))
            p.setBrush(Qt.NoBrush)
            p.drawPath(path)

        if wipe > 0.0:
            self._paint_wipe(p, path, QRectF(0, 0, w * wipe, h))

        text_color = (
            PAL["btn_text_wipe"]
            if wipe > 0.55
            else (PAL["btn_signal"] if self.kind == "primary" else PAL["btn_text"])
        )
        if self.kind == "ghost":
            text_color = PAL["btn_text_ghost"]
        if self.hasFocus():
            # QPainterPath has no adjusted(); a 2px signal pen IS the focus ring
            p.setPen(QPen(QColor(PAL["btn_signal"]), 2))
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


# Theme QSS: styling lives in static/<theme>.qss; only a tiny fallback is
# embedded for a missing file. A theme without its own file falls back to
# the Endfield sheet.
_QSS_FILES = {"DARK": "endfield.qss", "LIGHT": "light.qss", "IKB": "ikb.qss"}
_QSS_FALLBACK = (
    "QWidget { background: #09090b; color: #ffffff; }"
    "QPushButton#primary { background: #fffa00; color: #09090b; }"
)


def _load_qss(theme=None):
    """The theme sheet as text. `url(@static/...)` in a sheet names an
    asset under static/ (the IKB chevrons); QSS resolves relative urls
    against the process cwd, so the token becomes an absolute path here."""
    name = _QSS_FILES.get(theme or ACTIVE_THEME, "endfield.qss")
    path = os.path.join(ROOT, "static", name)
    try:
        with open(path, encoding="utf-8") as fh:
            static = os.path.join(ROOT, "static").replace(os.sep, "/")
            return fh.read().replace("@static/", static + "/")
    except OSError:
        if name != "endfield.qss":
            log.warning("%s not found at %s; falling back to endfield.qss", name, path)
            return _load_qss("DARK")
        log.warning("endfield.qss not found at %s; using inline fallback", path)
        return _QSS_FALLBACK


QSS = _load_qss()


def _mark_color(player):
    return QColor(PAL["x"] if player == X else PAL["o"])


# ---------------------------------------------------------------------------
# Board
# ---------------------------------------------------------------------------


class BoardWidget(QWidget):
    cell_clicked = Signal(object)

    MARGIN = 14.0
    GAP = 3.0

    def __init__(self, parent=None):
        super().__init__(parent)
        self.game = None
        self.legal = set()
        self.flash_cell = None
        self._flash_timer = QTimer(self)
        self._flash_timer.setSingleShot(True)
        self._flash_timer.timeout.connect(self._clear_flash)
        # Reveal a won chunk by clicking it (more reliable than pointer
        # tracking, which fought with event delivery on some setups).
        self._revealed_macro = None
        self._reveal_blend = 0.0
        self._reveal_anim = QVariantAnimation(self)
        self._reveal_anim.setDuration(180)
        self._reveal_anim.setEasingCurve(QEasingCurve.OutCubic)
        self._reveal_anim.valueChanged.connect(self._on_reveal_anim)
        # mask fade-in: a newly won chunk eases its mask in instead of
        # popping (history jumps / new games set every blend to 1.0)
        self._mask_blend = {}
        self._mask_anims = {}
        self._won_cache = set()
        # AZNet policy heat {(m, i): p} over the empty cells; cleared on
        # every position change, re-applied by a fresh analysis
        self._heat = {}
        # stone "stamp" press + progressive win-line draw
        self._stamp_cell = None
        self._stamp_t = 1.0
        self._stamp_anim = QVariantAnimation(self)
        self._stamp_anim.setDuration(170)
        self._stamp_anim.setEasingCurve(QEasingCurve.OutCubic)
        self._stamp_anim.setStartValue(0.0)
        self._stamp_anim.setEndValue(1.0)
        self._stamp_anim.valueChanged.connect(self._on_stamp_anim)
        self._stamp_anim.finished.connect(self._on_stamp_done)
        self._win_t = 1.0
        self._win_anim = QVariantAnimation(self)
        self._win_anim.setDuration(260)
        self._win_anim.setEasingCurve(QEasingCurve.OutCubic)
        self._win_anim.setStartValue(0.0)
        self._win_anim.setEndValue(1.0)
        self._win_anim.valueChanged.connect(self._on_win_anim)
        self.setMinimumSize(300, 300)

    def _on_stamp_anim(self, v):
        self._stamp_t = float(v)
        self.update()

    def _on_stamp_done(self):
        self._stamp_cell = None
        self._stamp_t = 1.0
        self.update()

    def animate_move(self, move):
        """Stamp-press animation for a freshly placed stone; skipped
        entirely when Reduce Motion is on."""
        if not anim_enabled():
            return
        self._stamp_anim.stop()
        self._stamp_cell = move
        self._stamp_t = 0.0
        self._stamp_anim.start()

    def animate_win_line(self):
        """Progressive draw-in of the game-ending strike line."""
        if not anim_enabled():
            self._win_t = 1.0
            self.update()
            return
        self._win_anim.stop()
        self._win_t = 0.0
        self._win_anim.start()

    def _on_win_anim(self, v):
        self._win_t = float(v)
        self.update()

    def set_policy_heat(self, priors):
        """AZNet policy priors over the legal moves, painted as a tint
        on the empty cells (None/{} clears). Pure display state — neither
        the rules nor the engines read it."""
        self._heat = dict(priors) if priors else {}
        self.update()

    def set_game(self, game):
        prev_won = self._won_cache
        self.game = game
        self.legal = set(game.legal_moves())
        self.flash_cell = None
        self._stamp_cell = None  # a new position invalidates a running stamp
        self._stamp_anim.stop()
        self._heat = {}  # stale priors never outlive their position
        if isinstance(game, RustUltimateGame):
            won = {m for m in range(9) if game.macro[m] in (X, O)}
            for m in list(self._mask_anims):
                if m not in won:
                    self._finish_mask(m)
            fresh = won - prev_won
            if len(fresh) == 1:
                # natural progression: exactly one chunk flipped — fade it in
                for m in won:
                    self._finish_mask(m)
                self._start_mask_fade(next(iter(fresh)))
            else:
                # history jump / new game: every mask appears instantly
                for m in won:
                    self._finish_mask(m)
            self._won_cache = won
        else:
            for m in list(self._mask_anims):
                self._finish_mask(m)
            self._reveal_anim.stop()
            self._win_anim.stop()
            self._won_cache = set()
        self.update()

    def _start_mask_fade(self, m):
        if not anim_enabled():
            self._mask_blend[m] = 1.0
            return
        anim = self._mask_anims.get(m)
        if anim is None:
            anim = QVariantAnimation(self)
            anim.setDuration(240)
            anim.setEasingCurve(QEasingCurve.OutCubic)
            anim.valueChanged.connect(lambda v, mm=m: self._on_mask_anim(mm, v))
            self._mask_anims[m] = anim
        self._mask_blend[m] = 0.0
        anim.stop()
        anim.setStartValue(0.0)
        anim.setEndValue(1.0)
        anim.start()

    def _on_mask_anim(self, m, v):
        self._mask_blend[m] = float(v)
        self.update()

    def _finish_mask(self, m):
        anim = self._mask_anims.pop(m, None)
        if anim is not None:
            anim.stop()
        self._mask_blend[m] = 1.0

    def reset_reveal(self):
        """Clear the won-chunk reveal (used on new game / history jumps)."""
        self._reveal_anim.stop()
        self._revealed_macro = None
        self._reveal_blend = 0.0
        self.update()

    def _on_reveal_anim(self, value):
        self._reveal_blend = float(value)
        self.update()

    def _toggle_reveal(self, m):
        """Toggle a won chunk's reveal with one non-looping fade."""
        self._revealed_macro = None if self._revealed_macro == m else m
        end = 1.0 if self._revealed_macro is not None else 0.0
        self._reveal_anim.stop()
        if self._reveal_blend == end:
            # Switching directly between two revealed chunks: the blend does
            # not move, and QVariantAnimation emits nothing when start==end,
            # so the repaint must happen here or the new chunk stays masked
            # until the next toggle ("close the old mask first" bug).
            self.update()
            return
        self._reveal_anim.setStartValue(self._reveal_blend)
        self._reveal_anim.setEndValue(end)
        self._reveal_anim.start()

    def _macro_at(self, px, py):
        if not isinstance(self.game, RustUltimateGame):
            return None
        n, cell, ox, oy = self._grid()
        col = int((px - ox) // (cell + self.GAP))
        row = int((py - oy) // (cell + self.GAP))
        if not (0 <= row < n and 0 <= col < n):
            return None
        return (row // 3) * 3 + (col // 3)

    def flash(self, move):
        self.flash_cell = move
        self.update()
        self._flash_timer.start(900)

    def _clear_flash(self):
        self.flash_cell = None
        self.update()

    def _grid(self):
        n = 9 if isinstance(self.game, RustUltimateGame) else 3
        cell = (min(self.width(), self.height()) - 2 * self.MARGIN - (n - 1) * self.GAP) / n
        grid = n * cell + (n - 1) * self.GAP
        return n, cell, (self.width() - grid) / 2, (self.height() - grid) / 2

    def _cell_rect(self, row, col, cell, ox, oy):
        x = ox + col * (cell + self.GAP)
        y = oy + row * (cell + self.GAP)
        return QRectF(x, y, cell, cell)

    def _macro_rect(self, m, cell, ox, oy):
        """Return the QRectF of the whole 3x3 macro chunk for macro index m."""
        mr, mc = divmod(m, 3)
        x = ox + mc * 3 * (cell + self.GAP)
        y = oy + mr * 3 * (cell + self.GAP)
        size = cell * 3 + 2 * self.GAP
        return QRectF(x, y, size, size)

    def _move_at(self, px, py):
        n, cell, ox, oy = self._grid()
        col = int((px - ox) // (cell + self.GAP))
        row = int((py - oy) // (cell + self.GAP))
        if not (0 <= row < n and 0 <= col < n):
            return None
        if isinstance(self.game, NormalGame):
            return row * 3 + col
        m = (row // 3) * 3 + (col // 3)
        i = (row % 3) * 3 + (col % 3)
        return (m, i)

    def mousePressEvent(self, event):
        if self.game is None:
            return
        if isinstance(self.game, RustUltimateGame):
            m = self._macro_at(event.position().x(), event.position().y())
            if m is not None and self.game.macro[m] in (X, O):
                self._toggle_reveal(m)
                return
        if self.game.is_over():
            return
        move = self._move_at(event.position().x(), event.position().y())
        if move is not None and move in self.legal:
            self.cell_clicked.emit(move)

    def paintEvent(self, event):
        if self.game is None:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        # Opaque plate sized to the board only (not the whole widget): the
        # backdrop must not bleed through the 3px cell gaps, but the margins
        # around the board stay transparent so the page reads as one canvas.
        n, cell, ox, oy = self._grid()
        span = n * cell + (n - 1) * self.GAP
        plate_rect = QRectF(ox, oy, span, span).adjusted(-8.0, -8.0, 8.0, 8.0)
        painter.fillRect(plate_rect, QColor(PAL["plate"]))
        painter.setPen(QPen(QColor(PAL["frame"]), 1))
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(plate_rect.adjusted(0, 0, -1, -1))
        if QColor(PAL["page_rule"]).alpha() > 0:
            # IKB gallery plate: Klein-blue registration brackets around the
            # board surface so the playfield sits framed on archival paper.
            self._draw_brackets(
                painter,
                plate_rect.adjusted(-3.0, -3.0, 3.0, 3.0),
                QColor(PAL["active_outline"]),
                width=2.0,
                tick=14.0,
            )
        if isinstance(self.game, RustUltimateGame):
            self._paint_ultimate(painter)
        else:
            self._paint_normal(painter)

    # -- shared helpers -----------------------------------------------------

    def _paint_cell(self, painter, rect, mark, is_flash, cell_id=None):
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(PAL["cell_filled"] if mark else PAL["cell_empty"]))
        painter.drawRect(rect)
        if mark in (X, O):
            stamping = cell_id is not None and cell_id == self._stamp_cell and self._stamp_t < 1.0
            if stamping:
                # stamp press: settle from 1.25x down onto the cell while
                # fading in — mechanical, sharp, no bounce.
                t = self._stamp_t
                s = 1.25 - 0.25 * t
                painter.save()
                painter.setOpacity(min(1.0, 0.25 + 0.75 * t))
                cx, cy = rect.center().x(), rect.center().y()
                half = rect.width() / 2.0 * s
                srect = QRectF(cx - half, cy - half, half * 2.0, half * 2.0)
                self._paint_mark(painter, srect, mark)
                painter.restore()
            else:
                self._paint_mark(painter, rect, mark)
        if is_flash:
            painter.setBrush(Qt.NoBrush)
            painter.setPen(QPen(QColor(PAL["flash"]), 3))
            painter.drawRect(rect.adjusted(1, 1, -1, -1))

    def _paint_mark(self, painter, rect, player, color=None):
        pad = rect.width() * 0.22
        color = _mark_color(player) if color is None else QColor(color)
        pen = QPen(color, max(2.0, rect.width() * 0.09))
        pen.setCapStyle(Qt.SquareCap)
        pen.setJoinStyle(Qt.MiterJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        if player == X:
            painter.drawLine(
                rect.left() + pad, rect.top() + pad, rect.right() - pad, rect.bottom() - pad
            )
            painter.drawLine(
                rect.right() - pad, rect.top() + pad, rect.left() + pad, rect.bottom() - pad
            )
        else:
            # Octagonal ring instead of a circle: mechanical Endfield emblem,
            # and the shape alone separates O from the straight-stroke X.
            cx, cy = rect.center().x(), rect.center().y()
            radius = rect.width() / 2.0 - pad
            poly = QPolygonF()
            for k in range(8):
                ang = math.radians(22.5 + 45.0 * k)
                poly.append(QPointF(cx + radius * math.cos(ang), cy + radius * math.sin(ang)))
            painter.drawPolygon(poly)

    def _win_segment(self, line, centers, bounds):
        """Extend a win line across `bounds`."""
        pts = [centers[i] for i in line]
        xs = [p.x() for p in pts]
        x1, x2 = min(xs), max(xs)
        y1 = next(p.y() for p in pts if p.x() == x1)
        y2 = next(p.y() for p in pts if p.x() == x2)
        if x1 == x2:  # vertical line
            top = bounds.top() + bounds.height() * 0.04
            bottom = bounds.bottom() - bounds.height() * 0.04
            return (x1, top), (x1, bottom)
        slope = (y2 - y1) / (x2 - x1)
        margin = bounds.width() * (0.07 if abs(slope) > 0.5 else 0.04)
        p1 = (bounds.left() + margin, y1 + (bounds.left() + margin - x1) * slope)
        p2 = (bounds.right() - margin, y2 + (bounds.right() - margin - x2) * slope)
        return p1, p2

    def _paint_win_line(self, painter, line, centers, color, width, bounds, progress=1.0):
        if line is None:
            return
        (x1, y1), (x2, y2) = self._win_segment(line, centers, bounds)
        x2 = x1 + (x2 - x1) * progress
        y2 = y1 + (y2 - y1) * progress
        pen = QPen(QColor(color), width)
        pen.setCapStyle(Qt.RoundCap)
        painter.setPen(pen)
        painter.drawLine(x1, y1, x2, y2)

    def _draw_brackets(self, painter, rect, color, width=2.0, tick=10.0):
        """Targeting brackets (four L-shaped corner ticks) around a rect."""
        pen = QPen(color, width)
        pen.setCapStyle(Qt.SquareCap)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        x0, y0, x1, y1 = rect.left(), rect.top(), rect.right(), rect.bottom()
        corners = (
            ((x0, y0 + tick), (x0, y0), (x0 + tick, y0)),
            ((x1 - tick, y0), (x1, y0), (x1, y0 + tick)),
            ((x0, y1 - tick), (x0, y1), (x0 + tick, y1)),
            ((x1 - tick, y1), (x1, y1), (x1, y1 - tick)),
        )
        for (ax, ay), (bx, by), (cx, cy) in corners:
            painter.drawLine(ax, ay, bx, by)
            painter.drawLine(bx, by, cx, cy)

    # -- Normal ------------------------------------------------------------

    def _paint_normal(self, painter):
        n, cell, ox, oy = self._grid()
        centers = []
        for i in range(9):
            r, c = divmod(i, 3)
            rect = self._cell_rect(r, c, cell, ox, oy)
            self._paint_cell(painter, rect, self.game.board[i], self.flash_cell == i, cell_id=i)
            centers.append(rect.center())
        painter.setPen(QPen(QColor(PAL["grid_line"]), 1.5))
        for i in range(1, 3):
            x = ox + i * (cell + self.GAP) - self.GAP / 2
            y = oy + i * (cell + self.GAP) - self.GAP / 2
            painter.drawLine(x, oy, x, oy + 3 * cell + 2 * self.GAP)
            painter.drawLine(ox, y, ox + 3 * cell + 2 * self.GAP, y)
        line = micro_win_line(self.game.board)
        if line:
            winner = self.game.board[line[0]]
            bounds = QRectF(ox, oy, 3 * cell + 2 * self.GAP, 3 * cell + 2 * self.GAP)
            self._paint_win_line(
                painter,
                line,
                centers,
                _mark_color(winner),
                cell * 0.12,
                bounds,
                progress=self._win_t,
            )

    # -- Ultimate ----------------------------------------------------------

    def _paint_ultimate(self, painter):
        n, cell, ox, oy = self._grid()
        self._paint_macro_regions(painter, cell, ox, oy)
        self._paint_micro_cells(painter, cell, ox, oy)
        self._paint_policy_heat(painter, cell, ox, oy)
        self._paint_grid(painter, cell, ox, oy)
        self._paint_target_brackets(painter, cell, ox, oy)
        self._paint_won_macros(painter, cell, ox, oy)

    def _paint_macro_regions(self, painter, cell, ox, oy):
        """Tint each macro chunk by state: won (X/O plate) or the active one."""
        for m in range(9):
            rect = self._macro_rect(m, cell, ox, oy)
            if self.game.macro[m] == X:
                painter.setBrush(QColor(PAL["macro_won_x"]))
            elif self.game.macro[m] == O:
                painter.setBrush(QColor(PAL["macro_won_o"]))
            elif m == self.game.active_macro and self.game.macro_open(m):
                painter.setBrush(QColor(PAL["macro_active"]))
            else:
                continue
            painter.setPen(Qt.NoPen)
            painter.drawRect(rect)

    def _paint_micro_cells(self, painter, cell, ox, oy):
        for m in range(9):
            mr, mc = divmod(m, 3)
            for i in range(9):
                row = mr * 3 + i // 3
                col = mc * 3 + i % 3
                rect = self._cell_rect(row, col, cell, ox, oy)
                self._paint_cell(
                    painter, rect, self.game.micro[m][i], self.flash_cell == (m, i), cell_id=(m, i)
                )

    def _paint_policy_heat(self, painter, cell, ox, oy):
        """AZNet policy heat — the empty cells tinted by prior mass, the
        brightest cell being the net's top move (spatial view of the same
        ranking the Best Moves list shows as text). Under the grid lines,
        over the cell fills."""
        if not self._heat:
            return
        pmax = max(self._heat.values()) or 1.0
        painter.setPen(Qt.NoPen)
        for (m, i), p in self._heat.items():
            if p <= 0 or self.game.micro[m][i] != EMPTY:
                continue
            mr, mc = divmod(m, 3)
            rect = self._cell_rect(mr * 3 + i // 3, mc * 3 + i % 3, cell, ox, oy)
            c = QColor(PAL["active_outline"])
            c.setAlpha(int(30 + 110 * (p / pmax)))
            painter.setBrush(c)
            painter.drawRect(rect)

    def _paint_grid(self, painter, cell, ox, oy):
        """Thin micro grid lines, heavy macro lines every three."""
        painter.setPen(QPen(QColor(PAL["grid_line"]), 1))
        for i in range(1, 9):
            x = ox + i * (cell + self.GAP) - self.GAP / 2
            y = oy + i * (cell + self.GAP) - self.GAP / 2
            painter.drawLine(x, oy, x, oy + 9 * cell + 8 * self.GAP)
            painter.drawLine(ox, y, ox + 9 * cell + 8 * self.GAP, y)
        painter.setPen(QPen(QColor(PAL["macro_line"]), 2))
        for i in (3, 6):
            x = ox + i * (cell + self.GAP) - self.GAP / 2
            y = oy + i * (cell + self.GAP) - self.GAP / 2
            painter.drawLine(x, oy, x, oy + 9 * cell + 8 * self.GAP)
            painter.drawLine(ox, y, ox + 9 * cell + 8 * self.GAP, y)

    def _paint_target_brackets(self, painter, cell, ox, oy):
        """Accent-colored targeting brackets on the chunk the player must play in
        (Ultimate); drawn on top and slightly outside the chunk so cells
        don't cover it."""
        if self.game.active_macro is None or not self.game.macro_open(self.game.active_macro):
            return
        rect = self._macro_rect(self.game.active_macro, cell, ox, oy)
        self._draw_brackets(
            painter,
            rect.adjusted(-2.5, -2.5, 2.5, 2.5),
            QColor(PAL["active_outline"]),
            2.5,
            max(8.0, cell * 0.35),
        )

    def _paint_won_macros(self, painter, cell, ox, oy):
        """Won macro chunks: a flat, opaque field label (no frosted glass — the
        blurred-under-tint composite read as dirty mottling), plus the big
        winner badge; clicking fades it into the real cells. `whole` is the
        macro-level winning line (the "connected" chunks) for the accent tint."""
        whole = micro_win_line(self.game.macro)
        for m in range(9):
            if self.game.macro[m] not in (X, O):
                continue
            winner = self.game.macro[m]
            rect = self._macro_rect(m, cell, ox, oy)
            blend = self._reveal_blend if m == self._revealed_macro else 0.0
            mb = self._mask_blend.get(m, 1.0)  # win-moment fade-in
            if blend < 1.0:
                # flat dark base so nothing bleeds through, then the tint
                painter.setPen(Qt.NoPen)
                base = QColor(PAL["chart_base"])
                base.setAlpha(int(255 * (1.0 - blend) * mb))
                if base.alpha() > 0:
                    painter.setBrush(base)
                    painter.drawRect(rect)
                connected = whole is not None and m in whole
                if connected:
                    fill = QColor(PAL["win_accent"])
                else:
                    fill = QColor(PAL["win_fill_x"] if winner == X else PAL["win_fill_o"])
                fill.setAlpha(int(215 * (1.0 - blend) * mb))
                if fill.alpha() > 0:
                    painter.setBrush(fill)
                    painter.drawRect(rect)
                # ink on the colored plate — a yellow badge on a yellow O
                # plate vanished; the accent plate names its own badge ink
                badge_color = QColor(PAL["win_accent_mark"] if connected else PAL["win_mark"])
                badge_color.setAlpha(int(255 * (1.0 - blend) * mb))
                if badge_color.alpha() > 0:
                    pad = rect.width() * 0.18
                    badge = QRectF(
                        rect.left() + pad,
                        rect.top() + pad,
                        rect.width() - 2 * pad,
                        rect.height() - 2 * pad,
                    )
                    self._paint_mark(painter, badge, winner, badge_color)
            # accent-highlight the connected winning X/O marks — shown only
            # after clicking (reveal)
            line = micro_win_line(self.game.micro[m])
            if line is not None and blend > 0:
                conn = QColor(PAL["win_accent"])
                conn.setAlpha(int(255 * blend))
                mr, mc = divmod(m, 3)
                for idx in line:
                    cmark = self.game.micro[m][idx]
                    row = mr * 3 + idx // 3
                    col = mc * 3 + idx % 3
                    crect = self._cell_rect(row, col, cell, ox, oy)
                    self._paint_mark(painter, crect, cmark, conn)
            # accent outline marks the chunks that make the macro win line
            if whole is not None and m in whole:
                edge = QColor(PAL["win_accent"])
                edge.setAlpha(int(255 * mb))
                painter.setPen(QPen(edge, max(2.0, cell * 0.06)))
                painter.setBrush(Qt.NoBrush)
                painter.drawRect(rect.adjusted(-1.0, -1.0, 1.0, 1.0))


# ---------------------------------------------------------------------------
# Workers
# ---------------------------------------------------------------------------


class AIWorker(QThread):
    move_ready = Signal(object)
    move_failed = Signal(str)
    progress = Signal(dict)

    def __init__(self, game, ai_type, budget, depth, parent=None, trace=None):
        super().__init__(parent)
        self.game = game
        self.ai_type = ai_type
        self.budget = budget
        self.depth = depth
        self.trace = trace

    def run(self):
        try:
            move = get_ai_move(
                self.game,
                self.ai_type,
                self.budget,
                self.depth,
                on_progress=self.progress.emit,
                trace=self.trace,
            )
            self.move_ready.emit(move)
        except Exception as e:  # noqa: BLE001 - report any engine failure to the UI
            self.move_failed.emit(str(e))


class AnalysisWorker(QThread):
    result_ready = Signal(object, object)
    heat_ready = Signal(object)

    def __init__(self, game, budget, parent=None, policy_heat=False):
        super().__init__(parent)
        self.game = game
        self.budget = budget
        self.policy_heat = policy_heat

    def run(self):
        heat = None
        try:
            items, rates = analyze_position(self.game, self.budget)
            self.result_ready.emit(items, rates)
        except Exception as e:  # noqa: BLE001
            log.error("Analysis failed: %s", e)
            self.result_ready.emit([], (0.5, 0.0, 0.5))
        # the policy heat is a separate single net forward (no search);
        # it never fails the analysis — a missing model or a torch error
        # just means "no heat".
        if self.policy_heat:
            try:
                heat = az_policy_priors(self.game)
            except Exception as e:  # noqa: BLE001
                log.error("Policy heat failed: %s", e)
                heat = None
        self.heat_ready.emit(heat)


# ---------------------------------------------------------------------------
# Endfield backdrop: topographic survey imagery behind every page
# ---------------------------------------------------------------------------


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
    _backdrop_cache = {}
    _svg_cache = {}

    def _backdrop_spec(self, blur=None):
        """Return (rel_path, wash, blur, base) for the active theme, or None."""
        if PAL.get("backdrops", True) and self.BACKDROP:
            return (
                self.BACKDROP,
                QColor(9, 9, 11, 84),
                5.0 if blur is None else blur,
                QColor("#131416"),
            )
        if QColor(PAL["page_rule"]).alpha() > 0 and self.IKB_BACKDROP:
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
        return self._render_svg_layer(*spec)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        gallery = QColor(PAL["page_rule"]).alpha() > 0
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
            path = os.path.join(ROOT, rel_path)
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
        padded Gaussian blur and wash overlay, cached per widget."""
        w, h = self.width(), self.height()
        if w < 1 or h < 1:
            return None
        renderer = self._svg_renderer(rel_path)
        if renderer is None:
            return None
        layers = getattr(self, "_backdrop_layers", None)
        if layers is None or getattr(self, "_backdrop_layers_size", None) != (w, h):
            layers = {}
            self._backdrop_layers = layers
            self._backdrop_layers_size = (w, h)
        wash_key = wash.rgba() if wash is not None else 0
        key = (rel_path, wash_key, blur)
        cached = layers.get(key)
        if cached is None:
            pad = int(math.ceil(blur * 2)) if blur > 0 else 0
            pw, ph = w + 2 * pad, h + 2 * pad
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
            if blur > 0:
                composed = _blur_pixmap(composed, blur)
            cropped = composed.copy(pad, pad, w, h) if pad > 0 else composed
            if wash is not None:
                wp = QPainter(cropped)
                wp.fillRect(0, 0, w, h, wash)
                wp.end()
            layers[key] = cropped
            cached = cropped
        return cached

    def _paint_svg_backdrop(self, painter, rel_path, wash=None, blur=0.0, base=None):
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
        painter.setPen(QPen(QColor(PAL["page_contour"]), 1))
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
        ink = QColor(PAL["page_rule"])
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
        font = _display_font(int(min(w, h) * 0.30))
        path = QPainterPath()
        path.addText(QPointF(w * 0.05, h * 0.62), font, self.GIANT_TEXT)
        painter.setPen(QPen(QColor(PAL["page_watermark"]), 1))
        painter.setBrush(Qt.NoBrush)
        painter.drawPath(path)


# ---------------------------------------------------------------------------
# Menu page
# ---------------------------------------------------------------------------


class MenuPage(EndfieldPage):
    start_requested = Signal(object)
    settings_requested = Signal()
    GIANT_TEXT = "UTTT"
    BACKDROP = "static/backgrounds/survey-dark.svg"
    IKB_BACKDROP = "static/backgrounds/survey-ikb.svg"

    def __init__(self):
        super().__init__()
        self.setObjectName("pageMenu")
        self._build_ui()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.addWidget(make_stripe())
        # endfield pairing — wide-cap eyebrow on top, bold CN title below
        root.addWidget(deck_label("// ULTIMATE TIC TAC TOE", size=11))
        title = QLabel("終極井字棋")
        title.setObjectName("title")
        root.addWidget(title)
        # real numbers only (endfield-ui rule): engines from AI_OPTIONS
        root.addWidget(deck_label(f"{len(AI_OPTIONS)} ENGINES │ NATIVE C ENGINE", size=12))
        root.addSpacing(2)
        # Persistent diagnosis (not only the Start-time dialog): a package
        # missing a native binary looks perfectly healthy until the moment it
        # is used, and Normal mode only fails on the first move.
        self.native_banner = NativeBanner()
        root.addWidget(self.native_banner)
        root.addWidget(deck_label("// GAME SETUP — 遊戲設定", size=11, accent=True))
        root.addWidget(self._build_setup_card())
        root.addStretch(1)
        self._update_visibility()

    def _field_row(self, label_text, widget):
        """One muted label (fixed width) + its control, endfield style."""
        row_widget = QWidget()
        row_widget.setObjectName("fieldRow")
        row = QHBoxLayout(row_widget)
        row.setContentsMargins(0, 0, 0, 0)
        lab = QLabel(label_text)
        lab.setObjectName("muted")
        lab.setWordWrap(True)
        lab.setMinimumWidth(320)
        lab.setMaximumWidth(360)
        row.addWidget(lab, 0)
        row.addWidget(widget, 1)
        return row_widget, lab

    def _build_setup_card(self):
        """The game-setup card: type/mode/first-player fields, engine levels,
        the two strength sliders, the clock, assistant switches and the
        start/settings row."""
        card = QFrame()
        card.setObjectName("card")
        card_lay = QVBoxLayout(card)
        card_lay.setSpacing(8)

        self.game_type = _deck_combo()
        self.game_type.addItem("Normal Tic Tac Toe (普通井字棋)", "normal")
        self.game_type.addItem("Ultimate Tic Tac Toe (終極井字棋)", "ultimate")
        self.game_type.currentIndexChanged.connect(lambda _: self._update_visibility())
        card_lay.addWidget(self._field_row(t("Game Type", "遊戲類型"), self.game_type)[0])

        self.mode = _deck_combo()
        self.mode.addItem("PvP (玩家對玩家)", "pvp")
        self.mode.addItem("Player vs Computer (玩家對電腦)", "pvc")
        self.mode.addItem("Computer vs Computer (電腦對戰)", "cvc")
        self.mode.currentIndexChanged.connect(lambda _: self._update_visibility())
        card_lay.addWidget(self._field_row(t("Mode", "模式"), self.mode)[0])

        self.first = _deck_combo()
        self.first.addItem(t("You move first — X", "你先手 — X"), "human")
        self.first.addItem(t("Computer moves first — O", "電腦先手 — O"), "computer")
        self.first.currentIndexChanged.connect(lambda _: self._update_visibility())
        self.first_row, _ = self._field_row(t("First Player", "先手"), self.first)
        card_lay.addWidget(self.first_row)

        self.ai_x = _deck_combo()
        for key, label in ai_options_annotated("ultimate").items():
            self.ai_x.addItem(label, key)
        self.ai_x_row, _ = self._field_row(t("Player X — AI Level", "玩家 X — AI 等級"), self.ai_x)
        card_lay.addWidget(self.ai_x_row)

        self.ai_o = _deck_combo()
        for key, label in ai_options_annotated("ultimate").items():
            self.ai_o.addItem(label, key)
        self.ai_o_row, self.ai_o_label = self._field_row(
            t("Player O — AI Level", "玩家 O — AI 等級"), self.ai_o
        )
        card_lay.addWidget(self.ai_o_row)

        self.mcts = QSlider(Qt.Horizontal)
        self.mcts.setRange(200, 30000)  # the C engine makes big budgets affordable
        self.mcts.setSingleStep(100)
        self.mcts.setValue(800)
        card_lay.addWidget(
            self._field_row(t("MCTS Strength", "MCTS 強度"), self._slider_row(self.mcts))[0]
        )

        self.mm_depth = QSlider(Qt.Horizontal)
        self.mm_depth.setRange(2, 6)
        self.mm_depth.setValue(4)
        card_lay.addWidget(
            self._field_row(
                t("Minimax Depth (Ultimate)", "Minimax 深度（終極模式）"),
                self._slider_row(self.mm_depth),
            )[0]
        )

        # Go-style clock — main time, then byo-yomi periods (N × T s)
        self.clock_preset = _deck_combo()
        self.clock_preset.addItem(t("No clock", "不計時"), "off")
        self.clock_preset.addItem(t("Blitz: 3 min + 3×10s", "快棋：3 分 + 3×10 秒"), "blitz")
        self.clock_preset.addItem(t("Rapid: 5 min + 3×20s", "快速：5 分 + 3×20 秒"), "rapid")
        self.clock_preset.addItem(
            t("Classical: 10 min + 5×30s", "古典：10 分 + 5×30 秒"), "classical"
        )
        card_lay.addWidget(
            self._field_row(
                t("Clock (main + byo-yomi)", "計時（主時限 + 讀秒）"), self.clock_preset
            )[0]
        )

        self.assistant = QCheckBox(t("AI Assistant", "AI 助手"))
        self.assistant.setChecked(True)
        card_lay.addWidget(self.assistant)

        # AZNet policy heat on the empty cells — dormant until a trained
        # model exists (models/az_ultimate.pt), harmless when off, so default on.
        self.policy_heat = QCheckBox(t("Assistant policy heat (AZ)", "助手策略熱圖（AZ）"))
        self.policy_heat.setChecked(True)
        card_lay.addWidget(self.policy_heat)

        self.reduce_anim = QCheckBox(t("Reduce Motion (no animations)", "減少動態（停用動畫）"))
        settings = QSettings("SBA", "SBA")
        self.reduce_anim.setChecked(settings.value("reduce_motion", False, type=bool))
        self.reduce_anim.toggled.connect(
            lambda c: QSettings("SBA", "SBA").setValue("reduce_motion", c)
        )
        card_lay.addWidget(self.reduce_anim)

        card_lay.addSpacing(10)

        start_row = QHBoxLayout()
        start_row.setSpacing(0)  # the pair interlocks across a shared seam
        start_btn = _deck_button(t("Start Game", "開始遊戲"), primary=True, slant="r")
        start_btn.clicked.connect(self._on_start)
        start_row.addWidget(start_btn, 1)
        settings_btn = _deck_button(t("Settings", "設定"), slant="l")
        settings_btn.setObjectName("ghost")
        settings_btn.clicked.connect(self.settings_requested.emit)
        start_row.addWidget(settings_btn)
        card_lay.addLayout(start_row)
        return card

    def _slider_row(self, slider):
        wrapper = QWidget()
        wrapper.setObjectName("fieldRow")
        lay = QHBoxLayout(wrapper)
        lay.setContentsMargins(0, 0, 0, 0)
        lab = QLabel(str(slider.value()))
        lab.setObjectName("muted")
        slider.valueChanged.connect(lambda v, lb=lab: lb.setText(str(v)))
        lay.addWidget(slider, 1)
        lay.addWidget(lab)
        return wrapper

    def _update_visibility(self):
        mode = self.mode.currentData()
        self.first_row.setVisible(mode == "pvc")
        self.ai_x_row.setVisible(mode == "cvc")
        self.ai_o_row.setVisible(mode in ("pvc", "cvc"))
        # capability matrix (D65): the engine menus follow the board size —
        # the MCTS family has no Normal backend
        opts = ai_options_for(self.game_type.currentData())
        # The labels, not just the keys: an engine this install cannot run is
        # marked in the dropdown so the choice is visibly unavailable before
        # Start, rather than failing in a worker after the board exists.
        labelled = ai_options_annotated(self.game_type.currentData())
        fallbacks = {"ultimate": ("Minimax", "MCTS"), "normal": ("Minimax", "Minimax")}[
            self.game_type.currentData()
        ]
        for combo, fallback in ((self.ai_x, fallbacks[0]), (self.ai_o, fallbacks[1])):
            cur = combo.currentData()
            combo.blockSignals(True)
            combo.clear()
            for key, label in labelled.items():
                combo.addItem(label, key)
            combo.setCurrentIndex(
                max(0, list(opts).index(cur)) if cur in opts else list(opts).index(fallback)
            )
            combo.blockSignals(False)
        if mode == "pvc":
            label = (
                t("Computer (X) — AI Level", "電腦 (X) — AI 等級")
                if self.first.currentData() == "computer"
                else t("Computer (O) — AI Level", "電腦 (O) — AI 等級")
            )
        else:
            label = t("Player O — AI Level", "玩家 O — AI 等級")
        self.ai_o_label.setText(label)

    def _on_start(self):
        s = new_session()
        s["game_type"] = self.game_type.currentData()
        s["mode"] = self.mode.currentData()
        s["first_player"] = self.first.currentData()
        s["ai_x"] = self.ai_x.currentData()
        s["ai_o"] = self.ai_o.currentData()
        if s["mode"] == "pvc":
            s["ai_x"] = s["ai_o"]
        s["mcts"] = self.mcts.value()
        s["minimax_depth"] = self.mm_depth.value()
        s["assistant_enabled"] = self.assistant.isChecked()
        s["policy_heat"] = self.policy_heat.isChecked()
        s["clock"] = CLOCK_PRESETS.get(self.clock_preset.currentData())
        self.start_requested.emit(s)


# ---------------------------------------------------------------------------
# Game page
# ---------------------------------------------------------------------------


class FrostedChartView(QChartView):
    """Win-rate QChartView backed by a heavily blurred slice of the page backdrop."""

    def _page(self):
        w = self.parentWidget()
        while w is not None:
            if isinstance(w, EndfieldPage):
                return w
            w = w.parentWidget()
        return None

    def drawBackground(self, painter, rect):
        painter.save()
        painter.resetTransform()
        vw, vh = self.viewport().width(), self.viewport().height()
        if vw > 0 and vh > 0:
            page = self._page()
            frosted = page.frosted_backdrop() if page is not None else None
            if frosted is not None:
                origin = self.viewport().mapTo(page, QPoint(0, 0))
                painter.drawPixmap(
                    QRect(0, 0, vw, vh),
                    frosted,
                    QRect(origin.x(), origin.y(), vw, vh),
                )
            tint = QColor(PAL["chart_base"])
            gallery = QColor(PAL["page_rule"]).alpha() > 0
            tint.setAlpha(185 if gallery or not PAL.get("backdrops", True) else 155)
            painter.fillRect(0, 0, vw, vh, tint)
            painter.setRenderHint(QPainter.Antialiasing, False)
            painter.setPen(QPen(QColor(PAL["chart_grid"]), 1))
            painter.setBrush(Qt.NoBrush)
            painter.drawRect(0, 0, vw - 1, vh - 1)
            if gallery:
                painter.fillRect(0, 0, vw, 2, QColor(PAL["active_outline"]))
        painter.restore()


class GamePage(EndfieldPage):
    back_requested = Signal()
    BACKDROP = "static/backgrounds/topography-dark.svg"
    IKB_BACKDROP = "static/backgrounds/topography-ikb.svg"

    def __init__(self):
        super().__init__()
        self.setObjectName("pageGame")
        self.session = None
        self.game = None
        self.busy = False
        self.gen = 0
        self.game_id = 0
        self.analysis_busy = False
        self.analysis_pending = False
        self.workers = []
        self.step_idx = 0
        self.cvc_timer = QTimer(self)
        self.cvc_timer.timeout.connect(self.cvc_tick)
        self._bar_pos = (1.0, 0.0)  # last drawn X/O split
        self._bar_anim = QVariantAnimation(self)
        self._bar_anim.setDuration(250)
        self._bar_anim.setEasingCurve(QEasingCurve.OutCubic)
        self._bar_anim.valueChanged.connect(self._on_bar_anim)
        # Go-style clocks (main time + byo-yomi periods), per side
        self.clock = None  # {'X': {...}, 'O': {...}} when enabled
        self._time_loss = None  # side that lost on time
        self._clock_tick_t = None  # monotonic reference for the last tick
        self._clock_timer = QTimer(self)
        self._clock_timer.timeout.connect(self._clock_tick)
        self.pvc_timer = QTimer(self)
        self.pvc_timer.setSingleShot(True)
        self.pvc_timer.timeout.connect(self.run_ai)
        self._pause_icon = "pause"  # the glyph apply_theme bakes into pause_btn
        self._build_ui()

    def _build_ui(self):
        """Orchestrator only — each region is one `_build_*` helper so a UI
        tweak navigates ~60 lines, not 300. Widget creation and signal
        wiring happen in exactly the same order as the monolith did."""
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(make_stripe())  # tri-colour strip: top edge of the page
        root.addWidget(self._build_command_bar())
        self.hist_chart_view = self._build_hist_chart()
        root.addLayout(self._build_body(), 1)
        root.addWidget(self._build_footer())
        self.apply_theme()

    def apply_theme(self):
        """Resolve every color this page hands to Qt outside paintEvent —
        inline stylesheets, chart pens, icons — from the current PAL.
        set_theme calls it after the rebind, so an open game page follows
        a switch; what paints itself reads PAL at paint time and needs
        nothing here."""
        self.brand_wm.setStyleSheet(f"color: {PAL['bar_ink']};")
        self.byo_tag.setStyleSheet(self._tag_sheet())
        for bar, key in ((self.bar_x, "x"), (self.bar_d, "macro_line"), (self.bar_o, "o")):
            bar.setStyleSheet(f"background: {PAL[key]};")
        self._apply_chart_theme()
        self._update_transport_icons()
        if self.game is not None:
            self.refresh()  # re-colors the status mark
            self._update_clock_chips()

    @staticmethod
    def _tag_sheet():
        return (
            f"background: {PAL['badge_bg']}; color: {PAL['badge_ink']};"
            " padding: 3px 8px;font-weight: 700;"
        )

    @staticmethod
    def _mark_sheet(player):
        """The 20px side glyph beside the status text, in that side's
        text-weight color (x_ink / o_ink: the board strokes are too pale
        for a glyph on IKB's white paper)."""
        return (
            f"color: {PAL['x_ink'] if player == X else PAL['o_ink']};"
            " font-size: 20px; font-weight: 700;"
        )

    def _build_command_bar(self):
        """the command bar — brand block, transport, step field, dual clock,
        actions (charcoal in Endfield, Klein blue in IKB: QSS commandBar).
        Replaces the old header row + control bar + clock chip row
        (reference: audio-terminal nav)."""
        bar = QFrame()
        bar.setObjectName("commandBar")
        bar.setFixedHeight(64)
        top = QHBoxLayout(bar)
        top.setContentsMargins(14, 8, 14, 8)
        top.setSpacing(10)
        brand = QVBoxLayout()
        brand.setSpacing(1)
        self.brand_wm = QLabel("UTTT")
        self.brand_wm.setFont(_display_font(19))
        brand.addWidget(self.brand_wm)
        brand.addWidget(deck_label("終極井字棋 // ULTIMATE", size=10))
        top.addLayout(brand)
        top.addSpacing(14)

        self.revert_btn = ChamferButton()
        self.revert_btn.setToolTip(t("Revert", "回退"))
        self.revert_btn.setFixedSize(40, 34)
        self.revert_btn.clicked.connect(self.on_revert_clicked)
        top.addWidget(self.revert_btn)
        self.pause_btn = ChamferButton()
        self.pause_btn.setToolTip(t("Pause", "暫停"))
        self.pause_btn.setFixedSize(40, 34)
        self.pause_btn.clicked.connect(self.on_pause_clicked)
        top.addWidget(self.pause_btn)
        self.next_btn = ChamferButton()
        self.next_btn.setToolTip(t("Next Step", "下一步"))
        self.next_btn.setFixedSize(40, 34)
        self.next_btn.clicked.connect(self.on_step_clicked)
        top.addWidget(self.next_btn)
        top.addStretch(1)

        self.step_lbl = deck_label("STEP 00/00", size=12)
        top.addWidget(self.step_lbl)
        top.addSpacing(8)
        self.clock_lbl = QLabel("")
        cf = _mono_font(15)
        self.clock_lbl.setFont(cf)
        self.clock_lbl.hide()
        top.addWidget(self.clock_lbl)
        self.byo_tag = QLabel("")
        self.byo_tag.setStyleSheet(self._tag_sheet())
        self.byo_tag.hide()
        top.addWidget(self.byo_tag)
        top.addSpacing(8)

        self.new_btn = ChamferButton("新遊戲")
        self.new_btn.clicked.connect(self.new_game)
        top.addWidget(self.new_btn)
        self.play_again_btn = ChamferButton("再玩一次", kind="primary")
        self.play_again_btn.clicked.connect(self.new_game)
        self.play_again_btn.setVisible(False)
        top.addWidget(self.play_again_btn)
        back_btn = ChamferButton("選單", kind="ghost")
        back_btn.clicked.connect(self.back_requested.emit)
        top.addWidget(back_btn)
        return bar

    def _build_hist_chart(self):
        """Win-rate chart (lives under the board, so the right panel spans
        the full window height); single X-win-rate line with a 50% reference."""
        self.hist_chart = QChart()
        self.hist_chart.setAnimationOptions(QChart.NoAnimation)
        self.hist_chart.legend().setVisible(False)  # the deck label carries it
        # end-of-game full-curve fit state (animated axis rescale)
        self._chart_fit = False
        self._chart_anim = QVariantAnimation(self)
        self._chart_anim.setDuration(700)
        self._chart_anim.setEasingCurve(QEasingCurve.OutCubic)
        self._chart_anim.valueChanged.connect(self._on_chart_fit)
        self.hist_chart.setBackgroundVisible(False)
        self.hist_x_series = QLineSeries()
        self.hist_x_series.setName(t("X win rate", "X 勝率"))
        self.hist_ref = QLineSeries()
        self.hist_ref.setName("50%")
        self.hist_chart.addSeries(self.hist_x_series)
        self.hist_chart.addSeries(self.hist_ref)
        self.hist_axis = QValueAxis()
        self.hist_axis_y = QValueAxis()
        self.hist_axis.setRange(0, 1)
        self.hist_axis.setTitleText(t("Step", "步"))
        self.hist_axis_y.setRange(0, 100)
        self.hist_axis_y.setTitleText("%")
        self.hist_chart.addAxis(self.hist_axis, Qt.AlignBottom)
        self.hist_chart.addAxis(self.hist_axis_y, Qt.AlignLeft)
        self.hist_x_series.attachAxis(self.hist_axis)
        self.hist_x_series.attachAxis(self.hist_axis_y)
        self.hist_ref.attachAxis(self.hist_axis)
        self.hist_ref.attachAxis(self.hist_axis_y)
        self.hist_dot = QScatterSeries()
        self.hist_dot.setName(t("Current", "目前"))
        self.hist_dot.setMarkerSize(8.0)
        self.hist_dot.setMarkerShape(QScatterSeries.MarkerShapeRectangle)
        self.hist_chart.addSeries(self.hist_dot)
        self.hist_dot.attachAxis(self.hist_axis)
        self.hist_dot.attachAxis(self.hist_axis_y)
        # Endfield look: one clean 2px line, no per-point markers (the dot
        # markers made the polyline read as "broken"), integer axis labels.
        self.hist_x_series.setPointsVisible(False)
        self.hist_axis.setLabelFormat("%d")
        self.hist_axis_y.setLabelFormat("%d")
        self.hist_dot.setMarkerSize(10.0)
        self.hist_chart_view = FrostedChartView(self.hist_chart)
        self.hist_chart_view.setRenderHint(QPainter.Antialiasing)
        self.hist_chart_view.setMinimumHeight(200)
        self.hist_chart_view.setBackgroundBrush(Qt.NoBrush)
        return self.hist_chart_view

    def _apply_chart_theme(self):
        """Chart colors are QColor/QPen objects handed to Qt once — a theme
        switch has to hand them over again (apply_theme)."""
        self.hist_x_series.setColor(QColor(PAL["x"]))
        line_pen = QPen(QColor(PAL["x"]), 2)
        line_pen.setCapStyle(Qt.FlatCap)
        self.hist_x_series.setPen(line_pen)
        ref_pen = QPen(QColor(PAL["chart_line"]))
        ref_pen.setStyle(Qt.DashLine)
        ref_pen.setWidthF(1.0)
        self.hist_ref.setPen(ref_pen)
        for ax in (self.hist_axis, self.hist_axis_y):
            ax.setLabelsColor(QColor(PAL["chart_axis"]))
            ax.setTitleBrush(QBrush(QColor(PAL["chart_axis"])))
            ax.setLinePen(QPen(QColor(PAL["chart_grid"])))
            ax.setGridLinePen(QPen(QColor(PAL["chart_minor"]), 1, Qt.DashLine))
        self.hist_dot.setColor(QColor(PAL["hist_dot"]))
        self.hist_dot.setBorderColor(QColor(PAL["hist_dot"]))
        self.hist_chart_view.viewport().update()

    def _build_body(self):
        """Board column (left) + the 340px side panel (right)."""
        body = QHBoxLayout()
        body.setContentsMargins(12, 8, 12, 0)
        board_col = QVBoxLayout()
        status_row = QHBoxLayout()
        self.status_mark = QLabel("")
        status_row.addWidget(self.status_mark)
        self.status_text = QLabel("")
        status_row.addWidget(self.status_text)
        status_row.addStretch(1)
        board_col.addLayout(status_row)
        self.board = BoardWidget()
        self.board.cell_clicked.connect(self.on_cell_click)
        board_col.addWidget(self.board, 2)
        board_col.addWidget(deck_label("WIN RATE // X ─ O", accent=True))
        board_col.addWidget(self.hist_chart_view, 1)
        body.addLayout(board_col, 1)
        body.addWidget(self._build_side_panel())
        return body

    def _build_side_panel(self):
        panel = QVBoxLayout()
        panel.setSpacing(10)
        panel.addWidget(self._build_info_card())
        panel.addWidget(self._build_history_card())
        panel.addWidget(self._build_assistant_card(), 1)
        panel.addWidget(self._build_cvc_card())
        panel_widget = QWidget()
        panel_widget.setObjectName("sidePanel")
        panel_widget.setAttribute(Qt.WA_StyledBackground, True)
        panel_widget.setLayout(panel)
        panel_widget.setFixedWidth(340)
        return panel_widget

    def _build_info_card(self):
        """Game info card: mode readouts + the assistant/heat switches."""
        info_card = QFrame()
        info_card.setObjectName("card")
        info_lay = QVBoxLayout(info_card)
        info_title = QLabel(t("Game Info", "遊戲資訊"))
        info_title.setObjectName("cardTitle")
        info_lay.addWidget(info_title)
        self.info_game = QLabel("")
        self.info_game.setObjectName("muted")
        self.info_mode = QLabel("")
        self.info_mode.setObjectName("muted")
        self.info_x = QLabel("")
        self.info_x.setWordWrap(True)
        self.info_o = QLabel("")
        self.info_o.setWordWrap(True)
        info_lay.addWidget(self.info_game)
        info_lay.addWidget(self.info_mode)
        info_lay.addWidget(self.info_x)
        info_lay.addWidget(self.info_o)
        self.assistant_switch = QCheckBox(t("AI Assistant", "AI 助手"))
        self.assistant_switch.setChecked(True)
        self.assistant_switch.toggled.connect(self.on_assistant_toggled)
        info_lay.addWidget(self.assistant_switch)
        self.heat_switch = QCheckBox(t("Policy heat (AZ)", "策略熱圖（AZ）"))
        self.heat_switch.setChecked(True)
        self.heat_switch.toggled.connect(self.on_heat_toggled)
        info_lay.addWidget(self.heat_switch)
        return info_card

    def _build_history_card(self):
        """History card (user request): every step listed; clicking an entry
        rewinds the game to that step via go_to_step (same replay path as
        the timeline slider)."""
        hist_card = QFrame()
        hist_card.setObjectName("card")
        hist_lay = QVBoxLayout(hist_card)
        hist_title = QLabel(t("History", "歷史"))
        hist_title.setObjectName("cardTitle")
        hist_lay.addWidget(hist_title)
        self.hist_list = QListWidget()
        self.hist_list.setMaximumHeight(160)
        self.hist_list.itemClicked.connect(self.on_history_clicked)
        hist_lay.addWidget(self.hist_list)
        return hist_card

    def _build_assistant_card(self):
        """Assistant card: win-rate bar, scanning rail, AI thinking line
        and the Best Moves list with its endfield hatch empty state."""
        az_card = QFrame()
        az_card.setObjectName("card")
        az_lay = QVBoxLayout(az_card)
        az_title = QLabel(t("Best Moves", "最佳棋步"))
        az_title.setObjectName("cardTitle")
        az_lay.addWidget(az_title)
        self.win_bar = QWidget()
        self.win_bar.setObjectName("fieldRow")
        self.win_bar.setFixedHeight(14)
        self.win_bar_lay = QHBoxLayout(self.win_bar)
        self.win_bar_lay.setContentsMargins(0, 0, 0, 0)
        self.win_bar_lay.setSpacing(2)
        self.bar_x = QFrame()
        self.bar_d = QFrame()
        self.bar_o = QFrame()
        for _b in (self.bar_x, self.bar_d, self.bar_o):
            _b.setMinimumWidth(0)
        self.win_bar_lay.addWidget(self.bar_x, 1)
        self.win_bar_lay.addWidget(self.bar_d, 1)
        self.win_bar_lay.addWidget(self.bar_o, 1)
        self.bar_d.setVisible(False)
        az_lay.addWidget(self.win_bar)
        self.analysis_pct = QLabel("")
        self.analysis_pct.setObjectName("pctReadout")
        az_lay.addWidget(self.analysis_pct)
        scan_row = QHBoxLayout()
        scan_row.setContentsMargins(0, 0, 0, 0)
        self.load_rail = QProgressBar()
        self.load_rail.setObjectName("loadingRail")
        self.load_rail.setRange(0, 0)  # indeterminate busy rail
        self.load_rail.setTextVisible(False)
        self.load_rail.setFixedHeight(6)
        self.load_rail.setVisible(False)
        self.scan_lbl = deck_label("SCANNING", size=11, accent=True)
        self.scan_lbl.setVisible(False)
        scan_row.addWidget(self.load_rail, 1)
        scan_row.addSpacing(8)
        scan_row.addWidget(self.scan_lbl)
        az_lay.addLayout(scan_row)
        # AI thinking line: live search progress while the engine runs,
        # then the post-move summary — both live next to the move list so the
        # side panel is where "what is the AI doing" is read.
        self.think_lbl = QLabel("")
        self.think_lbl.setObjectName("muted")
        self.think_lbl.setWordWrap(True)
        self.think_lbl.setVisible(False)
        az_lay.addWidget(self.think_lbl)
        self.analysis_list = QListWidget()
        self.analysis_list.setMinimumHeight(160)
        self.analysis_list.itemClicked.connect(self.on_analysis_clicked)
        az_lay.addWidget(self.analysis_list)
        # empty state (endfield): 45-degree hatch band + one full sentence
        self.az_hatch = QLabel(
            t("Analysis results appear here after each move.", "每手棋之後，分析結果會出現在這裡。")
        )
        self.az_hatch.setFixedHeight(64)
        self.az_hatch.setAlignment(Qt.AlignCenter)
        self.az_hatch.setWordWrap(True)
        self.az_hatch.paintEvent = functools.partial(self._paint_hatch, self.az_hatch)
        self.az_hatch.show()
        az_lay.addWidget(self.az_hatch)
        hint = QLabel(t("Click a move to highlight it", "點擊棋步可在棋盤上標示"))
        hint.setObjectName("muted")
        az_lay.addWidget(hint)
        return az_card

    def _build_cvc_card(self):
        """CvC controls card: the pace slider for computer-vs-computer."""
        self.cvc_card = QFrame()
        self.cvc_card.setObjectName("card")
        cvc_lay = QVBoxLayout(self.cvc_card)
        cvc_title = QLabel(t("CvC Controls", "電腦對戰控制"))
        cvc_title.setObjectName("cardTitle")
        cvc_lay.addWidget(cvc_title)
        self.speed_slider = QSlider(Qt.Horizontal)
        self.speed_slider.setRange(1, 20)  # 0.1s .. 2.0s
        self.speed_slider.setValue(4)
        self.speed_slider.valueChanged.connect(self.on_speed_changed)
        speed_row = QHBoxLayout()
        self.speed_lbl = QLabel(t("Speed", "速度") + ": 0.4s")
        self.speed_lbl.setObjectName("muted")
        speed_row.addWidget(self.speed_slider, 1)
        speed_row.addWidget(self.speed_lbl)
        cvc_lay.addLayout(speed_row)
        return self.cvc_card

    def _build_footer(self):
        self.footer = QFrame()
        self.footer.setObjectName("footerTechnical")
        footer_lay = QHBoxLayout(self.footer)
        footer_lay.setContentsMargins(16, 4, 16, 4)
        self.footer_lbl = deck_label("", size=11)
        footer_lay.addWidget(self.footer_lbl)
        footer_lay.addStretch(1)
        return self.footer

    # -- session flow ------------------------------------------------------

    def start_session(self, session):
        self.session = session
        self.new_game()

    def new_game(self):
        s = self.session
        self.game_id += 1
        self.game = NormalGame() if s["game_type"] == "normal" else RustUltimateGame()
        s["game"] = self.game
        self.play_again_btn.setVisible(False)
        self.new_btn.setVisible(True)
        # init Go-style clocks (X moves first — X's clock starts now)
        preset = s.get("clock")
        if preset:
            self.clock = {
                "X": dict(preset, in_byo=False, byo=preset["byo_time"]),
                "O": dict(preset, in_byo=False, byo=preset["byo_time"]),
            }
            self._time_loss = None
            self._clock_tick_t = time.monotonic()
            self._clock_timer.start(100)
            self.clock_lbl.show()
        else:
            self.clock = None
            self._time_loss = None
            self._clock_timer.stop()
            self.clock_lbl.hide()
            self.byo_tag.hide()
        self._update_clock_chips()
        s["moves"] = []
        s["history"] = [self._history_point()]
        s["cvc_paused"] = False
        self._chart_fit = False  # back to the sliding window
        self._chart_anim.stop()
        self.step_idx = 0
        self.gen += 1
        self.busy = False
        self.analysis_busy = False
        self.analysis_pending = False
        self.cvc_timer.stop()
        self.think_lbl.setText("")
        self.think_lbl.setVisible(False)
        self.speed_slider.setValue(int(s.get("cvc_speed", 0.4) * 10))
        self.cvc_timer.setInterval(max(50, int(s.get("cvc_speed", 0.4) * 1000)))
        self.assistant_switch.blockSignals(True)
        self.assistant_switch.setChecked(s.get("assistant_enabled", True))
        self.assistant_switch.blockSignals(False)
        # blockSignals: setChecked would fire on_heat_toggled mid-setup and
        # start a worker before the board/session are consistent
        self.heat_switch.blockSignals(True)
        self.heat_switch.setChecked(s.get("policy_heat", True))
        self.heat_switch.blockSignals(False)
        self.board.set_game(self.game)
        self.board.reset_reveal()
        self.analysis_list.clear()
        self._render_history()
        self.refresh()
        self.after_move()
        self.trigger_analysis()

    def _history_point(self):
        """Win-rate triplet for the current position (shared implementation:
        SBA.history_point, so the TUI and Qt cannot drift apart)."""
        return history_point(self.game)

    def go_to_step(self, k):
        """Jump to history step k (0..N) by replaying moves[:k]."""
        s = self.session
        moves = s["moves"]
        k = max(0, min(k, len(moves)))
        if k == self.step_idx:
            return
        self.cvc_timer.stop()
        self.pvc_timer.stop()
        s["cvc_paused"] = s["mode"] == "cvc" and k < len(moves)
        self.game, k = replay_to(s, k)
        s["game"] = self.game
        self.step_idx = k
        self.busy = False
        self.gen += 1
        self.board.set_game(self.game)
        self.board.reset_reveal()
        if self.clock is not None:
            # rewinding leaves any timeout verdict behind: the rewound
            # position is live again, so resume the clock from now
            self._time_loss = None
            self._clock_tick_t = time.monotonic()
            if self.game.is_over():
                self._clock_timer.stop()
            else:
                self._clock_timer.start(100)
            self._update_clock_chips()
        self._render_history()
        self.refresh()
        self.trigger_analysis()
        self.update_cvc_controls()
        if (
            s["mode"] == "cvc"
            and not s.get("cvc_paused", False)
            and not self.game.is_over()
            and is_ai_turn(self.session)
        ):
            self.cvc_timer.start()
        elif s["mode"] == "pvc" and not self.game.is_over() and is_ai_turn(self.session):
            self.pvc_timer.start(300)

    def _render_history(self):
        s = self.session
        moves = s.get("moves", [])
        history = s.get("history", [])
        self.hist_x_series.clear()
        self.hist_ref.clear()
        self.hist_dot.clear()
        for k, point in enumerate(history):
            if point is None:
                if k == 0:
                    # opening: plot the 50% start while the analysis is still
                    # in flight, so the curve begins at zero (user feedback)
                    self.hist_x_series.append(0, 50.0)
                continue  # Ultimate point still awaiting the assistant's search
            x, d, o = point
            self.hist_x_series.append(k, x * 100.0)
        # Fixed x-scale with scrolling: the window is 30 steps wide; past
        # that it slides so the latest step stays at the right edge. Once a
        # game is over the whole recorded curve compresses into view instead
        # (animated — see _chart_fit_all).
        n_steps = max(1, len(history) - 1)
        window = 30
        if self.game is not None and self.game.is_over() and getattr(self, "_chart_fit", False):
            ax_min, ax_max = 0, max(n_steps, 12)
        elif n_steps <= window:
            ax_min, ax_max = 0, window
        else:
            ax_min, ax_max = n_steps - window, n_steps
        # 50% reference spans the whole window (2 fixed points) so the chart
        # never looks empty in the opening moves, even before the X line has
        # two points to connect.
        self.hist_ref.append(ax_min, 50.0)
        self.hist_ref.append(ax_max, 50.0)
        if history:
            self.hist_axis.setRange(ax_min, ax_max)
            self.hist_axis.setTickCount(11)  # 0, 3, 6 … 30
            self.hist_axis_y.setRange(0, 100)
            if history[self.step_idx] is not None:
                self.hist_dot.append(self.step_idx, history[self.step_idx][0] * 100.0)
        # rebuild the history card list; clicking a row rewinds to that step
        self.hist_list.blockSignals(True)
        self.hist_list.clear()
        self.hist_list.addItem(self._hist_item(0, None))
        for k, mv in enumerate(moves, start=1):
            self.hist_list.addItem(self._hist_item(k, mv))
        self.hist_list.setCurrentRow(self.step_idx)
        self.hist_list.blockSignals(False)

    def _chart_fit_all(self):
        """Game over: compress the whole recorded curve into view (the user's
        'one complete chart'), animating the axis from the sliding window to
        0..N so every step is visible at once."""
        n_steps = max(1, len(self.session.get("history", [])) - 1)
        target = float(max(n_steps, 12))
        self._chart_fit = True
        if not anim_enabled():
            self.hist_axis.setRange(0, target)
            return
        anim = self._chart_anim
        cur_min, cur_max = self.hist_axis.min(), self.hist_axis.max()
        anim.stop()
        self._chart_from = (float(cur_min), float(cur_max))
        self._chart_to = (0.0, target)
        anim.setStartValue(0.0)
        anim.setEndValue(1.0)
        anim.start()

    def _on_chart_fit(self, t):
        t = float(t)
        fmin, fmax = self._chart_from
        tmin, tmax = self._chart_to
        self.hist_axis.setRange(fmin + (tmin - fmin) * t, fmax + (tmax - fmax) * t)

    def _hist_item(self, k, mv):
        """History card row: '07 · ✕ B2 (1,2)'; data carries the step index."""
        if mv is None:
            text = f"{k:02d} · {t('start', '開局')}"
        else:
            side = "✕" if (k - 1) % 2 == 0 else "○"
            text = f"{k:02d} · {side} {move_text(mv)}"
        item = QListWidgetItem(text)
        item.setData(Qt.UserRole, k)
        return item

    def on_history_clicked(self, item):
        k = item.data(Qt.UserRole)
        if k is not None and k != self.step_idx:
            self.go_to_step(k)

    def refresh(self):
        if self.game is None:
            return
        n_moves = len(self.session.get("moves", []))
        self.step_lbl.setText(f"STEP {self.step_idx:02d}/{n_moves:02d}")
        result = self.game.result()
        if self._time_loss:
            side = self._time_loss
            winner = O if side == X else X
            self.status_mark.setText("○" if winner == O else "✕")
            self.status_mark.setStyleSheet(self._mark_sheet(winner))
            self.status_text.setText(
                t(f"{side} lost on time — {winner} wins!", f"{side} 超時判負 — {winner} 獲勝！")
            )
        elif result in (X, O):
            self.status_mark.setText("✕" if result == X else "○")
            self.status_text.setText(f"Player {result} wins! (玩家 {result} 獲勝！)")
            self.status_mark.setStyleSheet(self._mark_sheet(result))
        elif result == "D":
            self.status_mark.setText("—")
            self.status_text.setText(t("It's a draw!", "平局！"))
            self.status_mark.setStyleSheet(
                f"color: {PAL['bar_muted']}; font-size: 20px; font-weight: 700;"
            )
        else:
            player = self.game.current
            self.status_mark.setText("✕" if player == X else "○")
            if self.busy:
                action = t("thinking...", "思考中")
            elif current_side_type(self.session) == "Human":
                action = t("your move", "輪到你")
            else:
                action = t("AI thinking...", "AI 思考中")
            self.status_text.setText(f"Player {player} · {action}")
            moves = self.session.get("moves", [])
            if self.step_idx < len(moves):
                self.status_text.setText(
                    f"{self.status_text.text()} · {t('history', '歷史')} "
                    f"{self.step_idx}/{len(moves)}"
                )
            self.status_mark.setStyleSheet(self._mark_sheet(player))
        game_text = "Normal" if isinstance(self.game, NormalGame) else "Ultimate"
        mode_text = {"pvp": "PvP", "pvc": "PvC", "cvc": "CvC"}[self.session["mode"]]
        x_type, o_type = side_types(self.session)
        self.info_game.setText(f"{game_text} · {mode_text}")
        self.info_x.setText(f"✕ {side_label(x_type)}")
        self.info_o.setText(f"○ {side_label(o_type)}")
        self.footer_lbl.setText(
            f"GRID.UTTT │ MODE {mode_text} │ X: {str(x_type).upper()} ─ O: {str(o_type).upper()}"
        )
        self.board.update()
        self.update_cvc_controls()

    # -- moves -------------------------------------------------------------

    def on_cell_click(self, move):
        if self._time_loss:  # lost on time — the game is over
            return
        game = self.game
        if game.is_over() or self.busy or is_ai_turn(self.session):
            return
        if move not in game.legal_moves():
            return
        self.apply_move(move)

    def apply_move(self, move):
        side = self.game.current
        apply_move(self.game, move)
        log.info(
            "Move: %s -> %s [%s]",
            side,
            move_text(move),
            "Normal" if isinstance(self.game, NormalGame) else "Ultimate",
        )
        s = self.session
        moves = s["moves"]
        if self.step_idx < len(moves):  # rewound: branch the history here
            del moves[self.step_idx :]
            del s["history"][self.step_idx + 1 :]
        moves.append(move)
        s["history"].append(self._history_point())
        self.step_idx = len(moves)
        self.gen += 1
        self.board.set_game(self.game)
        if self.clock is not None:
            # the mover made it in time: their byo-yomi counter resets and the
            # switch gap is not charged to the next player
            sc = self.clock[side]
            if sc["in_byo"]:
                sc["byo"] = sc["byo_time"]
            self._clock_tick_t = time.monotonic()
            self._update_clock_chips()
        self.board.animate_move(move)
        self._render_history()
        self.refresh()
        self.trigger_analysis()
        self.after_move()

    def after_move(self):
        if self.game.is_over():
            self.cvc_timer.stop()
            self.show_result()
            return
        if is_ai_turn(self.session):
            if self.session["mode"] == "cvc":
                if not self.session.get("cvc_paused", False):
                    self.cvc_timer.start()
                else:
                    self.update_cvc_controls()
            else:
                self.pvc_timer.start(300)
        else:
            self.update_cvc_controls()

    # -- clock (: Go-style main time + byo-yomi periods) ----------------

    @staticmethod
    def _fmt_main(seconds):
        m, sec = divmod(max(0, int(seconds)), 60)
        return f"{m}:{sec:02d}"

    def _clock_tick(self):
        if self.clock is None or self._time_loss or self.game is None or self.game.is_over():
            return
        now = time.monotonic()
        dt = now - (self._clock_tick_t or now)
        self._clock_tick_t = now
        if self.session.get("cvc_paused", False):
            return  # CvC paused: clocks hold
        side = self.game.current
        c = self.clock[side]
        if not c["in_byo"]:
            c["main"] -= dt
            if c["main"] <= 0.0:
                c["main"] = 0.0
                c["in_byo"] = True  # main exhausted -> byo-yomi starts
                c["byo"] = c["byo_time"]
        else:
            c["byo"] -= dt
            if c["byo"] <= 0.0:
                c["periods"] -= 1  # a byo period burned on this move
                if c["periods"] <= 0:
                    self._flag_timeout(side)
                    return
                c["byo"] = c["byo_time"]
        self._update_clock_chips()

    def stop_timers(self):
        """Halt active game timers and invalidate pending worker replies."""
        self.gen += 1
        self.busy = False
        self._clock_timer.stop()
        self.cvc_timer.stop()
        self.pvc_timer.stop()

    def _flag_timeout(self, side):
        """Timeout with no byo-yomi periods left: opponent wins on time."""
        winner = "O" if side == "X" else "X"
        self._time_loss = side
        self.gen += 1
        self.busy = False
        self._clock_timer.stop()
        self.cvc_timer.stop()
        self.pvc_timer.stop()
        self._update_clock_chips()
        self.status_mark.setText("○" if winner == "O" else "✕")
        self.status_mark.setStyleSheet(self._mark_sheet(winner))
        self.status_text.setText(
            t(f"{side} lost on time — {winner} wins!", f"{side} 超時判負 — {winner} 獲勝！")
        )
        self.play_again_btn.setVisible(True)
        self.new_btn.setVisible(False)
        log.info("Time out: %s loses on time", side)

    def _update_clock_chips(self):
        """one clock readout in the command bar — `✕ 3:00 │ ○ 2:41`,
        the side to move in signal yellow; a byo-yomi side becomes a
        yellow-filled tag (the endfield 'look at this' block)."""
        if self.clock is None:
            return
        segs = []
        byo_side = None
        mark = {"X": ("✕", PAL["x"]), "O": ("○", PAL["o"])}
        for side in ("X", "O"):
            c = self.clock[side]
            glyph, gcol = mark[side]
            head = f'<font color="{gcol}">{glyph}</font>'
            if c["in_byo"]:
                segs.append(f"{head} 讀秒{max(0, c['periods'])} {max(0.0, c['byo']):0.1f}s")
                byo_side = side
            else:
                segs.append(f"{head} {self._fmt_main(c['main'])}")
        over = self.game is not None and self.game.is_over()
        active = (
            self.game.current
            if self.game is not None and not self._time_loss and not over
            else None
        )
        parts = []
        for side, seg in zip(("X", "O"), segs, strict=False):
            if side == active:
                parts.append(f'<font color="{PAL["bar_signal"]}"><b>{seg}</b></font>')
            else:
                parts.append(f'<font color="{PAL["bar_muted"]}">{seg}</font>')
        clock_html = " │ ".join(parts)
        show_byo = byo_side is not None and not self._time_loss and not over
        byo_text = ""
        if show_byo:
            c = self.clock[byo_side]
            glyph = "✕" if byo_side == "X" else "○"
            byo_text = f"{glyph} 讀秒 {max(0, c['periods'])} · {max(0.0, c['byo']):0.1f}s"
        ui_key = (clock_html, show_byo, byo_text)
        if getattr(self, "_last_clock_ui", None) == ui_key:
            return
        self._last_clock_ui = ui_key
        self.clock_lbl.setText(clock_html)
        if show_byo:
            self.byo_tag.setText(byo_text)
            self.byo_tag.show()
        else:
            self.byo_tag.hide()

    def cvc_tick(self):
        if self._time_loss:
            return
        if self.session["mode"] != "cvc":
            self.cvc_timer.stop()
            return
        if self.session.get("cvc_paused", False):
            self.cvc_timer.stop()
            return
        if self.game.is_over() or self.busy or not is_ai_turn(self.session):
            return
        self.run_ai()

    def run_ai(self):
        if self._time_loss:
            return
        if self.game is None or self.game.is_over() or self.busy or not is_ai_turn(self.session):
            return
        x_type, o_type = side_types(self.session)
        ai_type = x_type if self.game.current == X else o_type
        self.busy = True
        self.refresh()
        self._ai_started = time.monotonic()
        trace = {"engine": ai_type}  # pre-filled: the live status shows the
        # engine name while searching (the impl shell only setdefaults it)
        self._last_trace = trace
        worker = AIWorker(
            self.game.clone(),
            ai_type,
            self.session["mcts"],
            self.session.get("minimax_depth", 3),
            trace=trace,
        )
        gen = self.gen
        worker.progress.connect(lambda info, g=gen: self.on_ai_progress(info, g))
        worker.move_ready.connect(lambda move, g=gen: self.on_ai_done(move, g))
        worker.move_failed.connect(lambda msg, g=gen: self.on_ai_failed(msg, g))
        worker.finished.connect(self._reap_sender)
        self.workers.append(worker)
        worker.start()

    def on_ai_progress(self, info, gen=None):
        """Liveness status (user feedback): just the sim counter ticking —
        no probabilities; a moving counter is what proves the AI isn't stuck."""
        if (gen is not None and gen != self.gen) or not self.busy or self.game is None:
            return
        player = self.game.current
        mark = "✕" if player == X else "○"
        engine = (getattr(self, "_last_trace", None) or {}).get("engine", "")
        self.status_text.setText(
            f"{mark} · {t('thinking...', '思考中')} · "
            f"{info.get('it', 0)}/{info.get('iterations', 0)}"
        )
        self.think_lbl.setText(f"{engine} · {info.get('it', 0)}/{info.get('iterations', 0)}")
        self.think_lbl.setVisible(True)

    def _show_thinking_trace(self):
        """Completion status (simplified): engine + wall time — enough
        to see the AI finished and how long it took."""
        engine = (getattr(self, "_last_trace", None) or {}).get("engine", "AI")
        elapsed = time.monotonic() - getattr(self, "_ai_started", time.monotonic())
        self.think_lbl.setText(f"{engine} {t('done ·', '完成 ·')} {elapsed:.1f}s")
        self.think_lbl.setVisible(True)

    def on_ai_done(self, move, gen=None):
        if self._time_loss or (gen is not None and gen != self.gen):
            return  # position changed or timed out while thinking: drop it
        self.busy = False
        self._show_thinking_trace()
        self.apply_move(move)

    def on_ai_failed(self, message, gen=None):
        if gen is not None and gen != self.gen:
            return
        self.busy = False
        log.error("AI move failed: %s", message)
        self.refresh()

    def _reap_sender(self):
        worker = self.sender()
        if worker is not None:
            self._reap(worker)

    def _reap(self, worker):
        if worker in self.workers:
            self.workers.remove(worker)
        worker.deleteLater()

    def on_speed_changed(self, value):
        self.session["cvc_speed"] = value / 10.0
        self.speed_lbl.setText(t("Speed", "速度") + f": {value / 10.0:.1f}s")
        self.cvc_timer.setInterval(value * 100)

    def on_revert_clicked(self):
        if self.session["mode"] == "pvc":
            # PvC: rewind to the previous HUMAN decision point. Stepping a
            # single ply would hand the turn back to the AI, which just
            # re-moves and nothing changes (user-reported bug).
            human_is_x = self.session.get("first_player", "human") == "human"
            k = self.step_idx - 1
            # X to move at even step counts; the human sits on X iff they
            # moved first, so walk back to the nearest human-to-move step
            while k > 0 and ((k % 2 == 0) != human_is_x):
                k -= 1
            self.go_to_step(k)
            return
        self.go_to_step(self.step_idx - 1)

    def on_pause_clicked(self):
        s = self.session
        s["cvc_paused"] = not s.get("cvc_paused", False)
        if s["cvc_paused"]:
            self.cvc_timer.stop()
        else:
            if s["mode"] == "cvc" and not self.game.is_over() and is_ai_turn(self.session):
                self.cvc_timer.start()
        self.update_cvc_controls()

    def _update_transport_icons(self):
        """The transport glyphs are pixmaps baked with the icon-ink token."""
        self.revert_btn.setIcon(_media_icon("back"))
        self.pause_btn.setIcon(_media_icon(self._pause_icon))
        self.next_btn.setIcon(_media_icon("next"))

    def _update_pause_icon(self):
        paused = self.session.get("cvc_paused", False)
        self._pause_icon = "play" if paused else "pause"
        self._update_transport_icons()
        self.pause_btn.setToolTip(t("Resume", "繼續") if paused else t("Pause", "暫停"))

    def on_step_clicked(self):
        if self.step_idx < len(self.session["moves"]):
            self.go_to_step(self.step_idx + 1)
        else:
            self.run_ai()

    def update_cvc_controls(self):
        cvc = self.session is not None and self.session["mode"] == "cvc"
        self.cvc_card.setVisible(cvc)
        self.pause_btn.setVisible(cvc)
        self.next_btn.setVisible(cvc)
        if self.game is None:
            return
        rewound = self.step_idx < len(self.session.get("moves", []))
        ai_turn = not self.game.is_over() and is_ai_turn(self.session)
        self.revert_btn.setEnabled(self.step_idx > 0)
        self.pause_btn.setEnabled(True)
        self._update_pause_icon()
        self.next_btn.setEnabled(rewound or (ai_turn and not self.busy))

    # -- assistant ---------------------------------------------------------

    def on_assistant_toggled(self, checked):
        self.session["assistant_enabled"] = checked
        self.hist_chart_view.setVisible(checked)
        if checked:
            self.trigger_analysis()
        else:
            self.analysis_list.clear()
            self.win_bar.setVisible(False)
            self.analysis_pct.setText("—")
            self.analysis_list.addItem(t("Assistant disabled", "助手已關閉"))

    def on_heat_toggled(self, checked):
        """flip the AZ policy heat live — off clears the overlay, on
        re-runs the analysis (the worker computes the priors)."""
        self.session["policy_heat"] = checked
        if not checked:
            self.board.set_policy_heat(None)
        else:
            self.trigger_analysis()

    def _set_scanning(self, on, step=None):
        """Persistent assistant status: indeterminate rail + SCANNING deck tag."""
        self.load_rail.setVisible(on)
        if on:
            self.scan_lbl.setText(
                f"SCANNING // MOVE {step:02d}" if step is not None else "SCANNING"
            )
            self.scan_lbl.setVisible(True)
        else:
            self.scan_lbl.setVisible(False)

    def trigger_analysis(self):
        if not self.session.get("assistant_enabled", True):
            return
        if self.game is None or self.game.is_over():
            return
        if self.analysis_busy:
            self.analysis_pending = True
            return
        self.analysis_busy = True
        self._set_scanning(True, self.step_idx)
        gen = self.gen
        step = self.step_idx
        gid = self.game_id
        snapshot = self.game.clone()
        # assistant budget is its own config knob (not the game AI's menu
        # slider) — re-read per trigger so settings-page changes apply live
        worker = AnalysisWorker(
            snapshot,
            int(cfg_engine("assistant_sims", 2000)),
            policy_heat=bool(self.session.get("policy_heat", True)),
        )
        worker.result_ready.connect(
            lambda items, rates, g=gen, st=step, gi=gid: self.on_analysis_done(
                items, rates, g, st, gi
            )
        )
        worker.heat_ready.connect(
            lambda heat, g=gen, st=step, gi=gid: self.on_heat_ready(heat, g, st, gi)
        )
        worker.finished.connect(self._reap_sender)
        self.workers.append(worker)
        worker.start()

    def on_analysis_done(self, items, rates, gen, step, gid):
        self.analysis_busy = False
        self._set_scanning(False)
        if gid == self.game_id and gen == self.gen:
            s = self.session or {}
            history = s.get("history", [])
            if 0 <= step < len(history) and history[step] is None:
                history[step] = tuple(rates)
                self._render_history()
            if self.session.get("assistant_enabled", True):
                self.render_analysis(items, rates)
        if self.analysis_pending:
            self.analysis_pending = False
            self.trigger_analysis()

    def on_heat_ready(self, heat, gen, step, gid):
        """Apply the AZ policy heat only when the analysed position is still
        the one on screen (same freshness rules as the Best Moves list)."""
        if gen != self.gen or gid != self.game_id or step != self.step_idx:
            return
        self.board.set_policy_heat(heat)

    def _on_bar_anim(self, t):
        fx, fo = self._bar_from
        tx, to = self._bar_to
        cur = (fx + (tx - fx) * float(t), fo + (to - fo) * float(t))
        self._bar_pos = cur
        self._apply_bar(cur)

    def _paint_hatch(self, lbl, e):
        p = QPainter(lbl)
        r = lbl.rect()
        p.fillRect(r, QColor(PAL["hatch_base"]))
        p.setPen(QPen(QColor(PAL["btn_hatch"]), 1))
        x = r.left() - r.height()
        while x < r.right():
            p.drawLine(x, r.bottom(), x + r.height(), r.top())
            x += 7
        p.setPen(QColor(PAL["hatch_text"]))
        p.setFont(lbl.font())
        p.drawText(r, Qt.AlignCenter, lbl.text())
        p.end()

    def _apply_bar(self, v):
        self.win_bar_lay.setStretchFactor(self.bar_x, int(v[0] * 1000))
        self.win_bar_lay.setStretchFactor(self.bar_d, 0)
        self.win_bar_lay.setStretchFactor(self.bar_o, int(v[1] * 1000))

    def render_analysis(self, items, rates):
        self.analysis_list.clear()
        self.az_hatch.setVisible(not items)
        self.analysis_list.setVisible(bool(items))
        x, d, o = rates
        # Readout spans the full distribution: X/D/O shares with the board marks,
        # since mono "O" reads as zero.
        tot3 = x + d + o
        if tot3 > 0:
            rx, rd, ro = x / tot3, d / tot3, o / tot3
        else:
            rx = rd = ro = 0.0
        tot = x + o
        if tot > 0:
            x, o = x / tot, o / tot
        self.win_bar.setVisible(True)
        # slide the X/O bar to the new split instead of jumping
        old_x, old_o = self._bar_pos
        if anim_enabled() and (abs(old_x - x) > 0.005 or abs(old_o - o) > 0.005):
            self._bar_anim.stop()
            self._bar_from = (old_x, old_o)
            self._bar_to = (x, o)
            self._bar_anim.setStartValue(0.0)
            self._bar_anim.setEndValue(1.0)
            self._bar_anim.start()
        else:
            self._bar_pos = (x, o)
            self._apply_bar((x, o))
        segs = [f'<span style="color:{PAL["deck_ink"]};">✕ {rx:.0%}</span>']
        if rd >= 0.005:
            segs.append(f'<span style="color:{PAL["hatch_text"]};">= {rd:.0%}</span>')
        segs.append(f'<span style="color:{PAL["o_ink"]};">○ {ro:.0%}</span>')
        self.analysis_pct.setText(" · ".join(segs))
        if not items:
            self.analysis_list.addItem(t("No moves to analyze", "沒有可分析的棋步"))
            return
        for it in items[:5]:
            pct = max(0.0, min(1.0, it["pct"]))
            if isinstance(self.game, NormalGame):
                verdict = "Win" if pct == 1.0 else ("Draw" if pct == 0.5 else "Loss")
            else:
                verdict = f"{pct:.0%}"
            reason_code = it["reason"]
            reason_en, reason_zh = REASON_TEXT.get(reason_code, (reason_code, reason_code))
            item = QListWidgetItem(f"{move_text(it['move'])}  {verdict}  {t(reason_en, reason_zh)}")
            item.setData(Qt.UserRole, it["move"])
            self.analysis_list.addItem(item)

    def on_analysis_clicked(self, item):
        move = item.data(Qt.UserRole)
        if move is not None:
            self.board.flash(move)

    # -- result ------------------------------------------------------------

    def show_result(self):
        result = self.game.result()
        log.info(
            "Game over: %s [%s]",
            result,
            "Normal" if isinstance(self.game, NormalGame) else "Ultimate",
        )
        self._clock_timer.stop()  # game over: clocks freeze (review)
        self._update_clock_chips()
        self.board.animate_win_line()  # strike line draws in
        self._chart_fit_all()  # compress the whole curve into view
        # No popup: a prominent "Play Again" button replaces New Game.
        self.play_again_btn.setVisible(True)
        self.new_btn.setVisible(False)


# ---------------------------------------------------------------------------
# Settings page: flips engine switches from config.toml and persists
# them back with save_engine_config (comments survive).
# ---------------------------------------------------------------------------


class SettingsPage(EndfieldPage):
    back_requested = Signal()
    BACKDROP = "static/backgrounds/survey-dark.svg"
    IKB_BACKDROP = "static/backgrounds/survey-ikb.svg"

    KEY_LABELS = {
        "c_mcts": ("MCTS tree search in C", "C 完整 MCTS 樹搜尋"),
        "c_minimax": ("Minimax backends in C", "C Minimax 後端"),
        "c_rollout_pattern": (
            "Pattern rollout (research, slower)",
            "Pattern rollout（研究用，較慢）",
        ),
        "rollout_heuristic": ("Heuristic rollout (win/block)", "啟發式 rollout（贏/擋）"),
        "tree_reuse": ("Reuse search tree between moves", "跨手重用搜尋樹"),
        "dynamic_uct": ("Dynamic UCT exploration", "動態 UCT 探索"),
        "opening_book": ("Opening book", "開局書"),
        "micro_tablebase": ("Micro endgame tablebase", "micro 殘局表"),
        "multithreaded": (
            "Multithreaded MCTS (C root parallelization)",
            "多執行緒 MCTS（C 樹根並行）",
        ),
        "symmetry": ("Symmetry reduction", "對稱性歸約"),
        "use_lmr": ("Late move reductions", "LMR 剪枝"),
        "use_killers": ("Killer move heuristic", "殺手棋啟發"),
        "use_aspiration": ("Aspiration windows", "期望視窗"),
        "use_eval_ordering": ("Eval-based root ordering", "根節點評估排序"),
    }

    # Functional grouping: (deck title, one-line explanation, [switch keys]).
    # Everything here lives in the [engine] section of config.toml.
    GROUPS = [
        (
            "C ENGINE BACKENDS",
            "C 引擎後端",
            "哪些演算法走原生 C 實作。關閉 c_mcts 後 MCTS 家族在 Ultimate 停用；"
            "關閉 c_minimax 後 Minimax／Minimax Pro 停用（無 Python 回退）。",
            ["c_mcts", "c_minimax", "c_rollout_pattern"],
        ),
        (
            "MCTS SEARCH",
            "MCTS 搜尋行為",
            "影響 C 樹搜尋策略與棋力——C 引擎是唯一後端。"
            "多執行緒 = C 樹根節點並行（threads 上限由 workers 決定）。",
            ["rollout_heuristic", "tree_reuse", "dynamic_uct", "multithreaded"],
        ),
        (
            "SEARCH AIDS",
            "搜尋輔助結構",
            "開局書、殘局表與對稱性歸約。",
            ["opening_book", "micro_tablebase", "symmetry"],
        ),
        (
            "MINIMAX PRUNING",
            "MINIMAX PRO 剪枝",
            "僅影響 Minimax Pro 引擎的搜尋加速。",
            ["use_lmr", "use_killers", "use_aspiration", "use_eval_ordering"],
        ),
    ]

    def __init__(self):
        super().__init__()
        self.setObjectName("pageSettings")
        self._build_ui()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.addWidget(make_stripe())
        top = QHBoxLayout()
        title = QLabel("Settings — 設定")
        title.setObjectName("title")
        top.addWidget(title)
        top.addStretch(1)
        back = _deck_button(t("Back to Menu", "返回選單"))
        back.setObjectName("ghost")
        back.clicked.connect(self.back_requested.emit)
        top.addWidget(back)
        root.addLayout(top)
        root.addWidget(self._build_interface_card())
        root.addWidget(deck_label("ENGINE SWITCHES // config.toml"))
        root.addWidget(self._build_switch_panel(), 1)
        root.addLayout(self._build_button_row())

    def _build_interface_card(self):
        """Theme picker. One combo, applied the moment it changes:
        set_theme repaints every open page, so no restart and no Save
        are involved."""
        card = QFrame()
        card.setObjectName("card")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(6)
        head = QHBoxLayout()
        head.addWidget(deck_label("INTERFACE"))
        sub = QLabel(t("Interface", "介面"))
        sub.setObjectName("muted")
        head.addSpacing(8)
        head.addWidget(sub)
        head.addStretch(1)
        lay.addLayout(head)
        hint = QLabel(
            t(
                "The theme switches live and is saved to config.toml.",
                "佈景主題即時切換，並保存到 config.toml。",
            )
        )
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        lay.addWidget(hint)
        row = QHBoxLayout()
        lab = QLabel(t("Theme", "佈景主題"))
        row.addWidget(lab)
        self.theme_combo = _deck_combo()
        # activated (a user choice only): showing the live theme on page
        # entry must not re-apply it
        self.theme_combo.activated.connect(self._on_theme_chosen)
        row.addWidget(self.theme_combo, 1)
        lay.addLayout(row)
        self.sync_theme_combo()
        return card

    def sync_theme_combo(self):
        """List the switchable themes with the live one selected."""
        combo = self.theme_combo
        combo.blockSignals(True)
        combo.clear()
        for name in switchable_themes():
            combo.addItem(t(*THEME_LABELS.get(name, (name, name))), name)
        combo.setCurrentIndex(max(0, combo.findData(ACTIVE_THEME)))
        combo.blockSignals(False)

    def _on_theme_chosen(self, index):
        if not set_theme(self.theme_combo.itemData(index)):
            self.sync_theme_combo()  # refused: show the theme still active

    def _build_switch_panel(self):
        """Scrollable panel: one card per GROUPS deck. The numeric knobs
        (workers / assistant_sims / pro_time_ms) ride inside their decks."""
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        panel = QWidget()
        panel_lay = QVBoxLayout(panel)
        panel_lay.setContentsMargins(4, 4, 12, 4)
        panel_lay.setSpacing(12)

        self._checks = {}
        for deck, zh, hint, keys in self.GROUPS:
            panel_lay.addWidget(self._build_group_card(deck, zh, hint, keys))

        note = QLabel(
            t(
                "Applies immediately; saved to config.toml. Takes full effect on the next game.",
                "立即生效並保存到 config.toml，下一局完全套用。",
            )
        )
        note.setObjectName("muted")
        note.setWordWrap(True)
        panel_lay.addWidget(note)
        panel_lay.addStretch(1)
        scroll.setWidget(panel)
        return scroll

    def _build_group_card(self, deck, zh, hint, keys):
        card = QFrame()
        card.setObjectName("card")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(6)
        head = QHBoxLayout()
        head.addWidget(deck_label(deck))
        sub = QLabel(zh)
        sub.setObjectName("muted")
        head.addSpacing(8)
        head.addWidget(sub)
        head.addStretch(1)
        lay.addLayout(head)
        hint_lbl = QLabel(hint)
        hint_lbl.setObjectName("muted")
        hint_lbl.setWordWrap(True)
        lay.addWidget(hint_lbl)
        for key in keys:
            en, zh_key = self.KEY_LABELS.get(key, (key, key))
            cb = QCheckBox(f"{en} — {zh_key}  [{key}]")
            cb.setChecked(bool(cfg_engine(key, False)))
            lay.addWidget(cb)
            self._checks[key] = cb
        if keys[0] == "c_mcts":
            lay.addLayout(
                self._build_spin_row(
                    t("C search threads", "C 搜尋執行緒數") + "  [workers]",
                    "workers_spin",
                    1,
                    16,
                    1,
                    int(cfg_engine("workers", 8)),
                )
            )
            lay.addLayout(
                self._build_spin_row(
                    t("AI Assistant sims (Best Moves analysis)", "AI 助手模擬數（最佳著法分析）")
                    + "  [assistant_sims]",
                    "assistant_sims_spin",
                    200,
                    30000,
                    100,
                    int(cfg_engine("assistant_sims", 2000)),
                )
            )
        if keys[0] == "use_lmr":
            # the C Pro backend caps each move at this wall-clock budget;
            # without a control here it was hard-wired to 8 s in cengine
            lay.addLayout(
                self._build_spin_row(
                    t("Minimax Pro time cap (ms)", "Minimax Pro 每步時限（毫秒）")
                    + "  [pro_time_ms]",
                    "pro_time_spin",
                    100,
                    60000,
                    500,
                    int(cfg_engine("pro_time_ms", 8000)),
                )
            )
        return card

    def _build_spin_row(self, text, attr, lo, hi, step, value):
        """Label + QSpinBox bound to `self.<attr>`; the three numeric engine
        knobs are the same widget with different bounds."""
        row = QHBoxLayout()
        lbl = QLabel(text)
        row.addWidget(lbl)
        spin = QSpinBox()
        spin.setRange(lo, hi)
        spin.setSingleStep(step)
        spin.setValue(value)
        row.addWidget(spin)
        row.addStretch(1)
        setattr(self, attr, spin)
        return row

    def _build_button_row(self):
        btn_row = QHBoxLayout()
        save = _deck_button(t("Save Settings", "保存設定"), primary=True)
        save.clicked.connect(self._on_save)
        btn_row.addWidget(save)
        reset = _deck_button(t("Restore Defaults", "恢復預設"))
        reset.setObjectName("ghost")
        reset.clicked.connect(self._on_reset)
        btn_row.addWidget(reset)
        btn_row.addStretch(1)
        self.status_lbl = QLabel("")
        self.status_lbl.setObjectName("muted")
        btn_row.addWidget(self.status_lbl)
        return btn_row

    def refresh_values(self):
        self.sync_theme_combo()
        for key, cb in self._checks.items():
            cb.setChecked(bool(cfg_engine(key, False)))
        self.workers_spin.setValue(int(cfg_engine("workers", 8)))
        self.assistant_sims_spin.setValue(int(cfg_engine("assistant_sims", 2000)))
        self.pro_time_spin.setValue(int(cfg_engine("pro_time_ms", 8000)))

    def _on_save(self):
        save_engine_config({"engine": self._collect()})
        self.status_lbl.setText(t("Saved to config.toml", "已保存到 config.toml"))

    def _on_reset(self):
        save_engine_config()  # scalar defaults; hand-managed tables are kept
        self.refresh_values()
        self.status_lbl.setText(t("Defaults restored", "已恢復預設"))

    def _collect(self):
        eng = {key: cb.isChecked() for key, cb in self._checks.items()}
        eng["workers"] = self.workers_spin.value()
        eng["assistant_sims"] = self.assistant_sims_spin.value()
        eng["pro_time_ms"] = self.pro_time_spin.value()
        return eng


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Ultimate Tic Tac Toe — 終極井字棋")
        load_app_font()
        # the window's own sheet outranks the application's — set_theme
        # moves this one too
        self.setStyleSheet(QSS)
        self.stack = QStackedWidget()
        self.menu_page = MenuPage()
        self.game_page = GamePage()
        self.settings_page = SettingsPage()
        self.menu_page.start_requested.connect(self.start_game)
        self.menu_page.settings_requested.connect(self.show_settings)
        self.game_page.back_requested.connect(self.show_menu)
        self.settings_page.back_requested.connect(self.show_menu)
        self.stack.addWidget(self.menu_page)
        self.stack.addWidget(self.game_page)
        self.stack.addWidget(self.settings_page)
        self.setCentralWidget(self.stack)
        self.resize(1024, 740)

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
            _show_native_failure(self, report["text"])
            return
        # 2. The engines that cannot run without the C search core. This is
        #    the case the whole-mode check missed: on Normal the board builds
        #    fine, so the old pre-flight let Minimax through and the raise
        #    landed in AIWorker on the first move. Normal's Solver is exempt
        #    (tablebase only), and Random/Basic need nothing.
        if not cengine.available(engine=True):
            report = engine_dependency_report(session)
            if report is not None:
                log.error("cannot start the game: %s", " ".join(report["missing"]))
                _show_engine_unavailable(self, report)
                return
        # 3. AlphaZero, which needs torch and a checkpoint rather than a
        #    library. Checked per seat: CvC has two computers and either one
        #    failing is enough.
        report = _az_engine_unavailable(session)
        if report is not None:
            log.error("cannot start the game: %s", " ".join(report["missing"]))
            _show_engine_unavailable(self, report)
            return
        try:
            self.game_page.start_session(session)
        except RuntimeError as exc:
            # A missing native library reaches here as a plain RuntimeError;
            # letting it escape a Qt slot only prints to stderr, which a
            # packaged user never sees — the menu just sits there looking
            # broken. native_report() names the file and the way out.
            log.error("cannot start the game: %s", exc)
            _show_native_failure(self, str(exc))
            return
        self._switch_page(self.game_page)

    def show_menu(self):
        # Re-read the native layer on every return to the menu: running
        # `dev.py build` in another window and coming back should clear the
        # strip without restarting the app.
        self.game_page.stop_timers()
        self.menu_page.native_banner.refresh()
        self._switch_page(self.menu_page)

    def show_settings(self):
        self.settings_page.refresh_values()
        self._switch_page(self.settings_page)

    def closeEvent(self, event):
        self.game_page.stop_timers()
        for w in list(self.game_page.workers):
            if w.isRunning():
                w.wait(2000)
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
        if not anim_enabled():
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


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="SBA desktop app (PySide6). The tooling flags below are "
        "dispatched by SBA.main() before the UI starts — they "
        "are listed here so --help documents every flag."
    )
    parser.add_argument("--debug", action="store_true", help="verbose backend logs")
    parser.add_argument(
        "--qt", action="store_true", help="start the desktop app (it is the default entry)"
    )
    # tooling flags: handled by SBA.main() before this parser ever runs;
    # declared here so --help shows the full surface
    parser.add_argument(
        "--bench",
        action="store_true",
        help="engine win-rate benchmark (default: MCTS family round-robin)",
    )
    parser.add_argument(
        "--build-tables",
        action="store_true",
        help="rebuild data/tt_normal.bin (the perfect-play table for Normal mode)",
    )
    parser.add_argument(
        "--self-test", action="store_true", help="run the pytest suite headlessly and exit"
    )
    parser.add_argument("--train-az", action="store_true", help="alias for: alphazero.py train")
    parser.add_argument("--eval-az", action="store_true", help="alias for: alphazero.py eval")
    parser.add_argument("--tui", action="store_true", help="start the Textual terminal app instead")
    parser.add_argument("--bench-tui", action="store_true", help="interactive benchmark dashboard")
    parser.add_argument("--train-tui", action="store_true", help="interactive training dashboard")
    args = parser.parse_args(argv)
    if args.debug:
        log.setLevel(logging.DEBUG)
        logging.getLogger().setLevel(logging.DEBUG)
    app = QApplication(sys.argv[:1])
    app.setApplicationName("SBA")
    app.setFont(QFont(FONT_FAMILIES, 10))
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
