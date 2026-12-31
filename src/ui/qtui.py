# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""PySide6 desktop UI for SBA (Basically Awful) — facade and theme state.

Shares the game rules (game.py) and the AI engines (ai.py) with the TUI.

The widget classes, theme palettes, vector glyphs, workers, and frameless
window shell live in sibling ``qt_*`` modules and are re-exported lazily
from here, so every historical ``from ui.qtui import X`` keeps working.
Theme globals (PALETTE / ACTIVE_THEME / PAL / QSS / ROOT and the font
helpers) stay in THIS module on purpose (D47): tests and set_theme rebind
them here, and the child modules read them through the live ``qtui`` module
object rather than value snapshots.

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
import importlib
import logging
import os
import sys

try:
    from PySide6.QtCore import QSettings
    from PySide6.QtGui import QColor, QFont, QFontDatabase
    from PySide6.QtWidgets import QApplication, QComboBox, QFrame, QHBoxLayout, QLabel, QWidget
except ImportError as exc:
    raise ImportError(
        "PySide6 is not installed for this Python interpreter. "
        "Install the desktop UI with: python -m pip install -r requirements.txt"
    ) from exc

from config import REWIND_CONTINUE_DEFAULT as REWIND_CONTINUE_DEFAULT
from config import REWIND_CONTINUE_MODES as REWIND_CONTINUE_MODES
from config import rewind_continue_mode, set_rewind_continue_mode
from core.game import X
from engines.ai import cfg_session, save_engine_config
from session.SBA import log
from ui.qt_icons import media_icon as _render_media_icon
from ui.qt_theme import (
    CHART_DIRECTION_DEFAULT,
    CHART_DIRECTION_LABELS,
    CHART_DIRECTION_MODES,
    CLOCK_PRESETS,
    PALETTE,
    REWIND_CONTINUE_LABELS,
    THEME_LABELS,
    THEME_ORDER,
    load_qss,
)

__all__ = [
    "ACTIVE_THEME",
    "CHART_DIRECTION_DEFAULT",
    "CHART_DIRECTION_LABELS",
    "CHART_DIRECTION_MODES",
    "CLOCK_PRESETS",
    "DISPLAY_FAMILIES",
    "FONT_FAMILIES",
    "MONO_FAMILIES",
    "PAL",
    "PALETTE",
    "QSS",
    "REWIND_CONTINUE_DEFAULT",
    "REWIND_CONTINUE_LABELS",
    "REWIND_CONTINUE_MODES",
    "ROOT",
    "THEME_LABELS",
    "THEME_ORDER",
    "anim_enabled",
    "chart_direction",
    "deck_label",
    "deck_num",
    "load_app_font",
    "main",
    "make_stripe",
    "refresh_chart_direction",
    "refresh_rewind_continue",
    "rewind_continue",
    "set_chart_direction",
    "set_reduce_motion",
    "set_rewind_continue",
    "set_theme",
    "switchable_themes",
]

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

# Role-based typography (review): DISPLAY = Inter Black, tight tracking, for
# brand blocks; MONO = JetBrains Mono, wide tracking, for field labels; BODY = CJK.
DISPLAY_FAMILIES = ["Inter", "Segoe UI"]
MONO_FAMILIES = ["JetBrains Mono", "Cascadia Mono", "Consolas", "Courier New"]

# repo root: this file lives in src/ui/, so three dirnames up; tracked
# assets (static/) stay at the root
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_FONT_LOADED = False
_AVAILABLE_FONTS = None
_REDUCE_MOTION = None


def load_app_font():
    """Register the bundled fonts once (needs a QApplication)."""
    global _FONT_LOADED, _AVAILABLE_FONTS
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
    _AVAILABLE_FONTS = None


def _first_available(fams):
    global _AVAILABLE_FONTS
    if _AVAILABLE_FONTS is None:
        _AVAILABLE_FONTS = set(QFontDatabase.families())
    for fam in fams:
        if fam in _AVAILABLE_FONTS:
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
    global _REDUCE_MOTION
    if _REDUCE_MOTION is None:
        _REDUCE_MOTION = QSettings("SBA", "SBA").value("reduce_motion", False, type=bool)
    return not _REDUCE_MOTION


def set_reduce_motion(enabled):
    """Update the Reduce Motion preference in memory and QSettings."""
    global _REDUCE_MOTION
    flag = bool(enabled)
    _REDUCE_MOTION = flag
    QSettings("SBA", "SBA").setValue("reduce_motion", flag)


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
    """Self-drawn vector glyph coloured with the active icon-ink token."""
    return _render_media_icon(kind, PAL["icon_ink"] if color is None else color, size=size)


def _startup_theme():
    name = cfg_session("theme", "DARK")
    return name if name in PALETTE else "DARK"


ACTIVE_THEME = _startup_theme()
PAL = PALETTE[ACTIVE_THEME]


def _load_qss(theme=None):
    return load_qss(ROOT, theme or ACTIVE_THEME)


QSS = _load_qss()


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


def _deck_combo(parent=None):
    return QComboBox(parent)


def _mark_color(player):
    return QColor(PAL["x"] if player == X else PAL["o"])


# ---------------------------------------------------------------------------
# Facade: lazy re-export of the widget classes split into qt_* modules (H2)
# ---------------------------------------------------------------------------

_LAZY_EXPORTS = {
    "_QSS_FILES": ("ui.qt_theme", "_QSS_FILES"),
    "_QSS_FALLBACK": ("ui.qt_theme", "_QSS_FALLBACK"),
    "_blur_pixmap": ("ui.qt_icons", "blur_pixmap"),
    "NativeBanner": ("ui.qt_widgets", "NativeBanner"),
    "ChamferButton": ("ui.qt_widgets", "ChamferButton"),
    "_deck_button": ("ui.qt_widgets", "_deck_button"),
    "EndfieldPage": ("ui.qt_widgets", "EndfieldPage"),
    "BoardWidget": ("ui.qt_board", "BoardWidget"),
    "AIWorker": ("ui.qt_workers", "AIWorker"),
    "AnalysisWorker": ("ui.qt_workers", "AnalysisWorker"),
    "FrostedChartView": ("ui.qt_workers", "FrostedChartView"),
    "GamePage": ("ui.qt_game", "GamePage"),
    "MenuPage": ("ui.qt_pages", "MenuPage"),
    "SettingsPage": ("ui.qt_pages", "SettingsPage"),
    "EnginePage": ("ui.qt_lab", "EnginePage"),
    "TitleBar": ("ui.qt_window", "TitleBar"),
    "MainWindow": ("ui.qt_window", "MainWindow"),
    "_show_native_failure": ("ui.qt_window", "_show_native_failure"),
    "_show_engine_unavailable": ("ui.qt_window", "_show_engine_unavailable"),
    "_app_icon": ("ui.qt_window", "_app_icon"),
    "_resize_edges": ("ui.qt_window", "_resize_edges"),
    "_edge_cursor": ("ui.qt_window", "_edge_cursor"),
    "_RESIZE_MARGIN": ("ui.qt_window", "_RESIZE_MARGIN"),
    "_ORPHAN_WORKERS": ("ui.qt_window", "_ORPHAN_WORKERS"),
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
    from ui.qt_window import MainWindow, _app_icon

    app = QApplication(sys.argv[:1])
    app.setApplicationName("SBA")
    app.setWindowIcon(_app_icon())
    app.setFont(QFont(FONT_FAMILIES, 10))
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
