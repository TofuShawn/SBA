# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""Theme palette data, QSS loading, and static UI option metadata.

Live mutable theme state (``ACTIVE_THEME``, ``PAL``, ``QSS``, ``set_theme``)
stays in ``ui.qtui`` (D47) so every widget and test that reads or monkeypatches
attributes on ``ui.qtui`` sees updates immediately.
"""

import os

from session.SBA import log

# Go-style clock presets — main seconds, byo-yomi seconds per move,
# and the number of byo-yomi periods before a timeout loses the game.
CLOCK_PRESETS = {
    "off": None,
    "blitz": {"main": 180.0, "byo_time": 10.0, "periods": 3},
    "rapid": {"main": 300.0, "byo_time": 20.0, "periods": 3},
    "classical": {"main": 600.0, "byo_time": 30.0, "periods": 5},
}


# Theme layer. BoardWidget and the self-painted widgets read their colors
# from qtui.PAL at PAINT TIME — a theme switch is a module-global rebind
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

# Win-rate chart slope colouring: off / theme tones / green up-red down.
CHART_DIRECTION_MODES = ("none", "theme", "green_red")
CHART_DIRECTION_DEFAULT = "theme"
CHART_DIRECTION_LABELS = {
    "none": ("Off (single colour)", "無標識（單色）"),
    "theme": ("Theme tones (up X / down O)", "主題色（升 X 色／跌 O 色）"),
    "green_red": ("Green up / Red down", "綠升紅跌"),
}

# After a rewind stops on an AI turn: replay the recorded move (keeps the
# recorded line intact) or make the engine search a new move (branches).
REWIND_CONTINUE_LABELS = {
    "replay": ("Replay recorded moves", "回放已記錄步"),
    "research": ("Engine re-searches (re-move)", "引擎重下（重新搜尋）"),
}

# Theme QSS: styling lives in static/<theme>.qss; only a tiny fallback is
# embedded for a missing file. A theme without its own file falls back to
# the Endfield sheet.
_QSS_FILES = {"DARK": "endfield.qss", "LIGHT": "light.qss", "IKB": "ikb.qss"}
_QSS_FALLBACK = (
    "QWidget { background: #09090b; color: #ffffff; }"
    "QPushButton#primary { background: #fffa00; color: #09090b; }"
)
_QSS_CACHE = {}


def load_qss(root, theme):
    """Load and cache a theme QSS file under ``root/static/``.

    ``url(@static/...)`` in a sheet names an asset under ``static/`` (the IKB
    chevrons); QSS resolves relative urls against the process cwd, so the
    token becomes an absolute path here.
    """
    name = _QSS_FILES.get(theme, "endfield.qss")
    key = (root, name)
    cached = _QSS_CACHE.get(key)
    if cached is not None:
        return cached
    path = os.path.join(root, "static", name)
    try:
        with open(path, encoding="utf-8") as fh:
            static = os.path.join(root, "static").replace(os.sep, "/")
            text = fh.read().replace("@static/", static + "/")
        _QSS_CACHE[key] = text
        return text
    except OSError:
        if name != "endfield.qss":
            log.warning("%s not found at %s; falling back to endfield.qss", name, path)
            return load_qss(root, "DARK")
        log.warning("endfield.qss not found at %s; using inline fallback", path)
        return _QSS_FALLBACK
