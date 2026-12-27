# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""PySide6 desktop UI for SBA (Basically Awful) — facade and theme state.

Shares the game rules (game.py) and the AI engines (ai.py) with the TUI.

The widget classes live in sibling ``qt_*`` modules (H2 split) and are
re-exported lazily from here, so every historical ``from ui.qtui import X``
keeps working. Theme globals (PALETTE / ACTIVE_THEME / PAL / QSS / ROOT and
the font helpers) stay in THIS module on purpose (D47): tests and set_theme
rebind them here, and the child modules read them through the live ``qtui``
module object rather than value snapshots.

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
import contextlib
import importlib
import logging
import math
import os
import sys

import eventlog

try:
    from PySide6.QtCore import QEvent, QPointF, QPropertyAnimation, QRectF, QSettings, Qt
    from PySide6.QtGui import (
        QColor,
        QFont,
        QFontDatabase,
        QIcon,
        QImage,
        QPainter,
        QPainterPath,
        QPen,
        QPixmap,
        QRegion,
    )
    from PySide6.QtWidgets import (
        QApplication,
        QComboBox,
        QFrame,
        QGraphicsBlurEffect,
        QGraphicsOpacityEffect,
        QGraphicsPixmapItem,
        QGraphicsScene,
        QHBoxLayout,
        QLabel,
        QMainWindow,
        QMessageBox,
        QPushButton,
        QStackedWidget,
        QVBoxLayout,
        QWidget,
    )
except ImportError as exc:
    raise ImportError(
        "PySide6 is not installed for this Python interpreter. "
        "Install the desktop UI with: python -m pip install -r requirements.txt"
    ) from exc

from config import REWIND_CONTINUE_DEFAULT as REWIND_CONTINUE_DEFAULT
from config import REWIND_CONTINUE_MODES as REWIND_CONTINUE_MODES
from config import rewind_continue_mode, set_rewind_continue_mode
from core.game import X
from engines import native
from engines.ai import cfg_session, save_engine_config
from session.SBA import (
    _az_engine_unavailable,
    board_report,
    engine_dependency_report,
    log,
    native_report,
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
    dpr = pm.devicePixelRatio()
    out = QImage(pm.size(), QImage.Format_ARGB32_Premultiplied)
    out.fill(Qt.transparent)
    rp = QPainter(out)
    scene.render(rp, QRectF(), QRectF(0, 0, pm.width(), pm.height()))
    rp.end()
    res = QPixmap.fromImage(out)
    res.setDevicePixelRatio(dpr)
    return res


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


def _media_icon(kind, color=None, size=20):
    """Self-drawn glyphs — Qt's standard icons ignore the QSS text color and
    render near-black on the dark theme (user feedback: "black icon in black
    background"). Transport kinds are back/pause/play/next; the small
    utility buttons use eye/eye_off (reveal all), keys (shortcut legend) and
    replay/search (rewind continuation). The glyph takes the icon-ink token,
    so it follows a live theme switch."""
    color = PAL["icon_ink"] if color is None else color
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
        "macro_won_d": "#1A5A6273",
        "grid_line": "#C6C8CC",
        "macro_line": "#8A8D91",
        "flash": "#8A8400",
        "win_fill_x": "#242424",
        "win_fill_o": "#A29A00",
        "win_fill_d": "#6B7280",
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
        "chart_up": "#2E7D32",
        "chart_down": "#C62828",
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
        "macro_won_d": "#179A9FA8",
        "grid_line": "#232529",
        "macro_line": "#35373C",
        "flash": "#FFFA00",
        "win_fill_x": "#F7F7F7",
        "win_fill_o": "#FFFA00",
        "win_fill_d": "#8E949C",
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
        "chart_up": "#43C27E",
        "chart_down": "#F0644C",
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
        "macro_won_d": "#30768089",
        "grid_line": "#C9D3E6",
        "macro_line": "#5E6E93",
        "flash": "#002FA7",
        "win_fill_x": "#7EA6E0",
        "win_fill_o": "#FFD60A",
        "win_fill_d": "#AEB5C2",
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
        "chart_up": "#1E8E5E",
        "chart_down": "#C0392B",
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


# Win-rate chart slope colouring: off / theme tones / green up-red down.
CHART_DIRECTION_MODES = ("none", "theme", "green_red")
CHART_DIRECTION_DEFAULT = "theme"
CHART_DIRECTION_LABELS = {
    "none": ("Off (single colour)", "無標識（單色）"),
    "theme": ("Theme tones (up X / down O)", "主題色（升 X 色／跌 O 色）"),
    "green_red": ("Green up / Red down", "綠升紅跌"),
}


def chart_direction():
    """The live chart slope-colour mode ([session] chart_direction)."""
    mode = cfg_session("chart_direction", CHART_DIRECTION_DEFAULT)
    return mode if mode in CHART_DIRECTION_MODES else CHART_DIRECTION_DEFAULT


def refresh_chart_direction():
    """Re-read the mode on every open widget that owns a win-rate chart."""
    app = QApplication.instance()
    if app is not None:
        for w in app.allWidgets():
            apply = getattr(w, "apply_chart_direction", None)
            if apply is not None:
                apply()


def set_chart_direction(mode):
    """Switch chart slope colouring live (Settings combo) and persist to
    config.toml ([session] chart_direction)."""
    if mode not in CHART_DIRECTION_MODES:
        log.warning("set_chart_direction: unknown mode %r", mode)
        return False
    save_engine_config({"session": {"chart_direction": mode}})
    refresh_chart_direction()
    return True


# After a rewind stops on an AI turn: replay the recorded move (keeps the
# recorded line intact) or make the engine search a new move (branches).
REWIND_CONTINUE_LABELS = {
    "replay": ("Replay recorded moves", "回放已記錄步"),
    "research": ("Engine re-searches (re-move)", "引擎重下（重新搜尋）"),
}


def rewind_continue():
    """The live rewind-continuation mode ([session] rewind_continue)."""
    return rewind_continue_mode()


def refresh_rewind_continue():
    """Let every open widget showing the mode re-read it (Settings / toggle)."""
    app = QApplication.instance()
    if app is not None:
        for w in app.allWidgets():
            apply = getattr(w, "apply_rewind_continue", None)
            if apply is not None:
                apply()


def set_rewind_continue(mode):
    """Switch how a rewound game continues and persist to config.toml."""
    if not set_rewind_continue_mode(mode):
        return False
    refresh_rewind_continue()
    return True


# ---------------------------------------------------------------------------
# Combo factory (plain QComboBox; the theme does the rest via QSS)
# ---------------------------------------------------------------------------


def _deck_combo(parent=None):
    return QComboBox(parent)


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
# Facade: lazy re-export of the widget classes split into qt_* modules (H2)
# ---------------------------------------------------------------------------

_LAZY_EXPORTS = {
    "NativeBanner": ("ui.qt_widgets", "NativeBanner"),
    "ChamferButton": ("ui.qt_widgets", "ChamferButton"),
    "_deck_button": ("ui.qt_widgets", "_deck_button"),
    "EndfieldPage": ("ui.qt_widgets", "EndfieldPage"),
    "BoardWidget": ("ui.qt_board", "BoardWidget"),
    "AIWorker": ("ui.qt_game", "AIWorker"),
    "AnalysisWorker": ("ui.qt_game", "AnalysisWorker"),
    "FrostedChartView": ("ui.qt_game", "FrostedChartView"),
    "GamePage": ("ui.qt_game", "GamePage"),
    "MenuPage": ("ui.qt_pages", "MenuPage"),
    "SettingsPage": ("ui.qt_pages", "SettingsPage"),
    "EnginePage": ("ui.qt_lab", "EnginePage"),
}


def __getattr__(name):
    """Import a split widget lazily (keeps qtui import free of cycles).

    Sub-modules import ``ui.qtui`` and read theme globals through it, so
    qtui must finish loading before any of them executes; resolving them on
    first attribute access gives that ordering for both import directions
    (``import ui.qtui`` and ``import ui.qt_board``).
    """
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr = target
    value = getattr(importlib.import_module(module_name), attr)
    globals()[name] = value
    return value


def __dir__():
    return sorted({*globals(), *_LAZY_EXPORTS})


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------


_ORPHAN_WORKERS = []
_RESIZE_MARGIN = 6


def _app_icon():
    """Load the bundled SBA desktop icon (empty QIcon if missing)."""
    path = os.path.join(ROOT, "static", "icons", "app-icon.png")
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

        icon_path = os.path.join(ROOT, "static", "icons", "app-icon.png")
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
        load_app_font()
        # the window's own sheet outranks the application's — set_theme
        # moves this one too
        self.setStyleSheet(QSS)
        self.shell = QWidget()
        self.shell.setObjectName("framelessShell")
        self._shell_layout = QVBoxLayout(self.shell)
        self._shell_layout.setContentsMargins(1, 1, 1, 1)
        self._shell_layout.setSpacing(0)
        self.title_bar = TitleBar(self)
        self._shell_layout.addWidget(self.title_bar)

        self.stack = QStackedWidget()
        # local import: the page classes are lazy re-exports (H2 split)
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
            _show_native_failure(self, report["text"])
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
                _show_engine_unavailable(self, report)
                return
        # 3. AlphaZero, which needs torch and a checkpoint rather than a
        #    library. Checked per seat: CvC has two computers and either one
        #    failing is enough.
        report = _az_engine_unavailable(session)
        if report is not None:
            log.error("cannot start the game: %s", " ".join(report["missing"]))
            eventlog.log_error("qt", category="alphazero", message=report["summary"])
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
            eventlog.log_error("qt", category="native", message=str(exc))
            _show_native_failure(self, str(exc))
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
    parser.add_argument(
        "--tui", action="store_true", help="start the native Rust terminal app (sba_tui)"
    )
    args = parser.parse_args(argv)
    if args.debug:
        log.setLevel(logging.DEBUG)
        logging.getLogger().setLevel(logging.DEBUG)
    app = QApplication(sys.argv[:1])
    app.setApplicationName("SBA")
    app.setWindowIcon(_app_icon())
    app.setFont(QFont(FONT_FAMILIES, 10))
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
