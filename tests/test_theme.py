# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""The theme layer: token parity across palettes, live rebind and
persistence without a QApplication, then — offscreen — the parts of a live
switch only real widgets can show: the sheet a window carries, the colors
widgets bake at construction time, the Settings-page switcher, and the board
reading PAL at paint time."""

import os
import re

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

import config  # noqa: E402
from ui import qtui  # noqa: E402


@pytest.fixture()
def _config_file(tmp_path, monkeypatch):
    """Repoint the config at a tmp file so set_theme's persistence never
    touches the real config.toml (same pattern as test_config_env)."""
    path = tmp_path / "config.toml"
    path.write_text(
        "[engine]\nc_mcts = true\n\n[session]\nmcts_budget = 800\n"
        'minimax_depth = 4\ntheme = "DARK"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(config, "_CONFIG_PATH", str(path))
    yield path


@pytest.fixture(autouse=True)
def _restore_dark():
    """Direct module rebind (no persist) — a test must never leave the
    suite in another theme, and must never write the real config.toml on
    the way out."""
    yield
    qtui.ACTIVE_THEME = "DARK"
    qtui.PAL = qtui.PALETTE["DARK"]
    qtui.QSS = qtui._load_qss("DARK")


def _qapp():
    """The shared offscreen QApplication, or a skip on a GL-less runner (the
    import fails INSIDE PySide6 there — same guard as test_qtui_board)."""
    try:
        pytest.importorskip("PySide6")
        from PySide6.QtWidgets import QApplication
    except ImportError as exc:  # pragma: no cover - GL-less environments
        pytest.skip(f"PySide6/OpenGL stack unavailable: {exc}")
    return QApplication.instance() or QApplication([])


def _read_session_theme(path):
    import tomllib

    with open(path, "rb") as fh:
        return tomllib.load(fh)["session"]["theme"]


# -- palettes, without Qt ----------------------------------------------------


def test_palette_tokens_complete():
    """Every paint site reads PAL[key] — all themes must carry the same
    token set (a missing token would crash the painter mid-stroke)."""
    keys = {k for theme in qtui.PALETTE.values() for k in theme}
    for name, theme in qtui.PALETTE.items():
        assert set(theme) == keys, f"{name} is missing: {keys - set(theme)}"


def test_palette_tokens_are_qcolor_literals():
    """Every token but the backdrops flag is a #RRGGBB / #AARRGGBB literal.
    The translucent tints were once written rgba(r, g, b, 0.06) — a string
    QColor() cannot parse, so the brush was invalid and painted nothing."""
    for name, theme in qtui.PALETTE.items():
        for key, value in theme.items():
            if key == "backdrops":
                assert isinstance(value, bool)
                continue
            pattern = r"#[0-9A-Fa-f]{6}(?:[0-9A-Fa-f]{2})?"
            assert re.fullmatch(pattern, value), f"{name}.{key}={value!r}"


def test_ikb_tokens_are_the_ratified_spec():
    """The theme as specified: white paper, black ink, Klein blue for every
    element and the win, X in 水洗藍, yellow for O."""
    ikb = qtui.PALETTE["IKB"]
    assert ikb["backdrops"] is False
    assert (ikb["deck_base"], ikb["deck_ink"]) == ("#FFFFFF", "#0B0B0C")
    assert ikb["x"] == "#7EA6E0"
    assert ikb["win_fill_o"] == ikb["badge_bg"]  # the one bright yellow
    for key in ("active_outline", "btn_signal", "hist_dot", "win_accent"):
        assert ikb[key] == "#002FA7", key


def test_dark_tokens_reproduce_the_former_literals():
    """The win accent, clock readout, hatch panel and transport glyphs were
    hard-coded literals before they became tokens; DARK resolves to each of
    them, so the Endfield skin did not move."""
    dark = qtui.PALETTE["DARK"]
    assert dark["win_accent"] == "#E8721C"
    assert (dark["bar_signal"], dark["bar_muted"]) == ("#FFFA00", "#A3A3A3")
    assert (dark["hatch_base"], dark["hatch_text"]) == ("#1D1D1D", "#A3A3A3")
    assert dark["icon_ink"] == "#F7F7F7"


def test_switchable_themes_own_a_stylesheet():
    """Every theme the Settings page offers must ship its sheet — a missing
    file would silently fall back to the Endfield chrome."""
    assert qtui.switchable_themes() == list(qtui.THEME_ORDER)
    for name in qtui.switchable_themes():
        path = os.path.join(qtui.ROOT, "static", qtui._QSS_FILES[name])
        assert os.path.isfile(path), name


def test_config_only_theme_is_still_offered_as_a_way_out():
    """LIGHT has no stylesheet and is not listed — unless it is the active
    one, in which case the combo must show it so it can be left behind."""
    qtui.ACTIVE_THEME = "LIGHT"
    assert qtui.switchable_themes() == [*qtui.THEME_ORDER, "LIGHT"]
    assert "LIGHT" in qtui.THEME_LABELS


def test_set_theme_rebinds_palette_and_persists(_config_file):
    assert qtui.ACTIVE_THEME == "DARK"
    assert qtui.set_theme("LIGHT") is True
    assert qtui.ACTIVE_THEME == "LIGHT"
    assert qtui.PAL is qtui.PALETTE["LIGHT"]
    # persisted to the [session] section for the next startup
    assert _read_session_theme(_config_file) == "LIGHT"
    assert qtui.set_theme("DARK") is True
    assert qtui.PAL is qtui.PALETTE["DARK"]


def test_set_theme_rejects_unknown_names():
    assert qtui.set_theme("no-such-theme") is False
    assert qtui.ACTIVE_THEME == "DARK"


def test_set_theme_same_name_is_a_noop(_config_file):
    assert qtui.set_theme("DARK") is True  # already active: no write, no reapply
    assert _read_session_theme(_config_file) == "DARK"


# -- live switch, offscreen --------------------------------------------------


def test_set_theme_moves_the_sheet_a_window_carries(_config_file):
    """MainWindow sets the theme sheet on itself, and a widget's own sheet
    outranks the application's in Qt's cascade — reapplying on the
    application alone would leave every page in the old theme."""
    app = _qapp()
    from PySide6.QtWidgets import QMainWindow

    window = QMainWindow()
    window.setStyleSheet(qtui.QSS)  # what MainWindow.__init__ does
    dark = window.grab().toImage().pixelColor(2, 2)

    assert qtui.set_theme("IKB") is True
    assert window.styleSheet() == qtui.QSS == app.styleSheet()
    assert window.grab().toImage().pixelColor(2, 2) != dark

    assert qtui.set_theme("DARK") is True
    assert window.grab().toImage().pixelColor(2, 2) == dark
    window.close()


def test_game_page_rebakes_construction_colors(_config_file):
    """Chart pens, inline sheets and icons are handed to Qt once at build
    time; apply_theme hands them over again, so an open game page follows
    a switch instead of keeping the colors it was built with."""
    _qapp()
    from PySide6.QtGui import QColor

    page = qtui.GamePage()

    def baked():
        icon = page.pause_btn.icon().pixmap(20, 20).toImage()
        return (
            page.hist_x_series.pen().color(),
            page.hist_axis.gridLinePen().color(),
            page.hist_ref.pen().color(),
            page.hist_dot.color(),
            page.bar_x.styleSheet(),
            page.bar_o.styleSheet(),
            page.brand_wm.styleSheet(),
            page.byo_tag.styleSheet(),
            icon.pixelColor(6, 10),  # inside the pause glyph's left bar
        )

    dark = baked()
    assert qtui.set_theme("IKB") is True
    ikb = qtui.PALETTE["IKB"]
    assert page.hist_x_series.pen().color() == QColor(ikb["x"])
    assert page.hist_ref.pen().color() == QColor(ikb["chart_line"])
    assert page.hist_axis.gridLinePen().color() == QColor(ikb["chart_minor"])
    assert page.hist_dot.color() == QColor(ikb["hist_dot"])
    assert page.bar_o.styleSheet() == f"background: {ikb['o']};"
    assert page.brand_wm.styleSheet() == f"color: {ikb['bar_ink']};"
    assert page.byo_tag.styleSheet() == (
        f"background: {ikb['badge_bg']}; color: {ikb['badge_ink']};"
        " padding: 3px 8px;font-weight: 700;"
    )
    assert baked()[8] == QColor(ikb["icon_ink"])

    assert qtui.set_theme("DARK") is True
    assert baked() == dark
    # and DARK is still the literals that were hard-coded before the tokens
    assert dark[1] == QColor(255, 255, 255, 12)
    assert dark[8] == QColor("#F7F7F7")


def test_settings_page_switches_theme_live(_config_file):
    """The INTERFACE card lists the themes that own a stylesheet, shows the
    live one on entry, and applies a choice the moment it is made."""
    _qapp()
    settings = qtui.SettingsPage()
    combo = settings.theme_combo
    offered = [combo.itemData(i) for i in range(combo.count())]
    assert "IKB" in offered and "DARK" in offered
    assert "LIGHT" not in offered  # a palette without a sheet: config-only
    assert combo.currentData() == "DARK"

    combo.activated.emit(combo.findData("IKB"))
    assert qtui.ACTIVE_THEME == "IKB"
    assert _read_session_theme(_config_file) == "IKB"

    # a combo left pointing elsewhere: page entry shows the live theme again
    combo.setCurrentIndex(combo.findData("DARK"))  # programmatic: not applied
    assert qtui.ACTIVE_THEME == "IKB"
    settings.refresh_values()
    assert combo.currentData() == "IKB"
    assert qtui.set_theme("DARK") is True


def test_board_reads_the_theme_at_paint_time():
    """The board resolves its colors in paintEvent — a bare PAL rebind (no
    set_theme, no repaint call) is enough to change what the next grab
    draws."""
    _qapp()
    from PySide6.QtGui import QColor

    from core.game import NormalGame

    board = qtui.BoardWidget()
    board.resize(300, 300)
    board.set_game(NormalGame())
    _, _, ox, oy = board._grid()
    probe = (int(ox) - 4, int(oy) - 4)  # inside the plate, off the frame line

    def plate():
        return board.grab().toImage().pixelColor(*probe)

    assert plate() == QColor(qtui.PALETTE["DARK"]["plate"])
    qtui.PAL = qtui.PALETTE["IKB"]
    assert plate() == QColor(qtui.PALETTE["IKB"]["plate"])
