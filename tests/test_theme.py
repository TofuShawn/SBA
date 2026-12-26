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

pytestmark = pytest.mark.ui

try:
    pytest.importorskip("PySide6")
    from ui import qtui  # noqa: E402
except ImportError as exc:  # pragma: no cover - GL-less environments
    pytest.skip(f"PySide6/OpenGL stack unavailable: {exc}", allow_module_level=True)

import config  # noqa: E402


@pytest.fixture()
def _config_file(tmp_path, monkeypatch):
    """Repoint the config at a tmp file so set_theme's persistence never
    touches the real config.toml (same pattern as test_config_env)."""
    path = tmp_path / "config.toml"
    path.write_text(
        "[engine]\ntree_reuse = true\n\n[session]\nmcts_budget = 800\n"
        'minimax_depth = 4\ntheme = "DARK"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(config, "_CONFIG_PATH", str(path))
    yield path


@pytest.fixture(autouse=True)
def _restore_dark():
    """Direct module rebind (no persist) — a test must never leave the
    suite in another theme, and must never write the real config.toml on
    the way out. The application-wide sheet is cleared too: the suite starts
    without one, and leaving the IKB sheet installed changes default widget
    fonts (and metrics) for later Qt tests."""
    yield
    qtui.ACTIVE_THEME = "DARK"
    qtui.PAL = qtui.PALETTE["DARK"]
    qtui.QSS = qtui._load_qss("DARK")
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError:
        return
    app = QApplication.instance()
    if app is not None:
        app.setStyleSheet("")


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


def test_settings_page_chart_direction_modes_live(_config_file):
    """INTERFACE offers the three slope-colouring modes; picking one saves
    [session] chart_direction and updates an open GamePage's chart live."""
    _qapp()
    import tomllib

    settings = qtui.SettingsPage()
    page = qtui.GamePage()
    try:
        combo = settings.chart_dir_combo
        offered = [combo.itemData(i) for i in range(combo.count())]
        assert offered == list(qtui.CHART_DIRECTION_MODES) == ["none", "theme", "green_red"]
        assert combo.currentData() == "theme"
        assert page.hist_x_series.directionMode() == "theme"

        combo.activated.emit(combo.findData("green_red"))
        assert qtui.chart_direction() == "green_red"
        assert page.hist_x_series.directionMode() == "green_red"
        with open(_config_file, "rb") as fh:
            assert tomllib.load(fh)["session"]["chart_direction"] == "green_red"

        assert qtui.set_chart_direction("bogus") is False
        assert qtui.chart_direction() == "green_red"
        assert qtui.set_chart_direction("none") is True
        assert page.hist_x_series.directionMode() == "none"

        combo.setCurrentIndex(combo.findData("theme"))  # programmatic only
        assert page.hist_x_series.directionMode() == "none"
        settings.refresh_values()
        assert combo.currentData() == "none"
        combo.activated.emit(combo.findData("theme"))
        assert page.hist_x_series.directionMode() == "theme"
    finally:
        qtui.set_chart_direction("theme")  # restore for later tests
        page.deleteLater()
        settings.deleteLater()
        _qapp().processEvents()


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


# -- IKB polish: tokens, sheet coverage, gallery ground ----------------------


def _luminance(hex_color):
    """WCAG relative luminance of a #RRGGBB literal."""
    rgb = [int(hex_color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def _contrast(a, b):
    hi, lo = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def test_ikb_board_surfaces_are_layered():
    """On white paper the board needs its own ground: the plate is not the
    page, empty tiles are not the plate, played tiles are not empty ones,
    and the macro rules out-weigh the micro grid."""
    ikb = qtui.PALETTE["IKB"]
    surfaces = {ikb[k] for k in ("deck_base", "plate", "cell_filled")}
    assert len(surfaces) == 3
    assert ikb["cell_empty"] != ikb["plate"]
    assert ikb["cell_filled"] != ikb["cell_empty"]
    assert _contrast(ikb["macro_line"], ikb["plate"]) >= 3.0
    assert _contrast(ikb["macro_line"], ikb["plate"]) > _contrast(ikb["grid_line"], ikb["plate"])
    # the draw segment of the win bar (macro_line) separates from X
    assert _contrast(ikb["macro_line"], ikb["x"]) >= 2.0


def test_ikb_text_colors_read_on_paper():
    """Status glyph and win-rate readout use the text-weight side colors —
    the board strokes (水洗藍 2.5:1, gold 2.1:1) are too faint for text."""
    ikb = qtui.PALETTE["IKB"]
    for key in ("x_ink", "o_ink", "deck_ink", "hatch_text"):
        assert _contrast(ikb[key], ikb["deck_base"]) >= 4.5, key
    # command bar: white labels, the clock digits (signal / muted) and the
    # clock's side glyphs on Klein blue (glyphs: the 3:1 non-text floor)
    for key in ("bar_ink", "bar_signal", "bar_muted"):
        assert _contrast(ikb[key], ikb["bar_bg"]) >= 4.5, key
    for key in ("x", "o"):
        assert _contrast(ikb[key], ikb["bar_bg"]) >= 3.0, key
    assert _contrast(ikb["btn_signal"], ikb["btn_bg"]) >= 4.5  # primary text
    assert _contrast(ikb["btn_text_wipe"], ikb["btn_signal"]) >= 4.5  # hover
    assert _contrast(ikb["badge_ink"], ikb["badge_bg"]) >= 4.5  # byo_tag


@pytest.mark.parametrize("name", ["DARK", "LIGHT"])
def test_polish_tokens_leave_dark_and_light_untouched(name):
    """The tokens IKB introduced resolve, in DARK and LIGHT, to exactly what
    those skins painted before: the side colors, an invisible wipe keyline,
    the page ink at 23/22 alpha, and no rule layer."""
    from PySide6.QtGui import QColor

    _qapp()
    pal = qtui.PALETTE[name]
    assert (pal["x_ink"], pal["o_ink"]) == (pal["x"], pal["o"])
    assert pal["btn_wipe_edge"] == pal["btn_signal"]
    contour, watermark = QColor(pal["deck_ink"]), QColor(pal["deck_ink"])
    contour.setAlpha(23)
    watermark.setAlpha(22)
    assert QColor(pal["page_contour"]) == contour
    assert QColor(pal["page_watermark"]) == watermark
    assert QColor(pal["page_rule"]).alpha() == 0


def test_ikb_sheet_covers_every_settings_widget():
    """No IKB widget falls back to OS chrome: spin boxes with their buttons
    and arrows, the scroll viewport, the combo arrow and the checked
    indicators all carry rules — and every corner stays square."""
    qss = qtui._load_qss("IKB")
    for selector in (
        "QSpinBox {",
        "QSpinBox:focus",
        "QSpinBox:disabled",
        "QSpinBox::up-button",
        "QSpinBox::down-button",
        "QSpinBox::up-arrow",
        "QSpinBox::down-arrow",
        "QScrollArea {",
        "qt_scrollarea_viewport",
        "QComboBox::down-arrow",
        "QCheckBox::indicator:checked",
        "QRadioButton::indicator:checked",
        "QCheckBox::indicator:checked:disabled",
        "QSlider::handle:horizontal:focus",
        "QListWidget:focus",
    ):
        assert selector in qss, selector
    radii = re.findall(r"border-radius:\s*([^;]+);", qss)
    assert radii and all(r.strip() in ("0", "0px") for r in radii)
    # @static/ resolves to an absolute path, and every chevron it names exists
    assert "@static/" not in qss
    urls = re.findall(r"url\(([^)]+)\)", qss)
    assert urls
    for url in urls:
        assert os.path.isfile(url), url


def test_ikb_settings_page_renders_its_controls(_config_file):
    """Offscreen under IKB: the spin box draws its rule and its button
    column inside it, a checked switch draws the blue core with a paper
    gap — and a live switch back to DARK takes all of it away."""
    _qapp()
    from PySide6.QtGui import QColor

    assert qtui.set_theme("IKB") is True
    settings = qtui.SettingsPage()
    settings.resize(1000, 760)
    settings.grab()  # lays the page out and polishes every child
    spin = settings.workers_spin
    img = spin.grab().toImage()
    w, h = img.width(), img.height()
    assert img.pixelColor(0, h // 2) == QColor("#B9C6E0")  # the rule
    assert img.pixelColor(w - 1, 2) == QColor("#B9C6E0")  # buttons sit inside
    assert img.pixelColor(w - 4, 3) == QColor("#F6F8FC")  # up-button ground

    cb = next(iter(settings._checks.values()))
    cb.setChecked(True)
    core = _blue_box(cb.grab().toImage())
    assert core is not None, "no Klein-blue indicator drawn"
    left, top, right, bottom = core
    cimg = cb.grab().toImage()
    mid = (top + bottom) // 2
    assert cimg.pixelColor(left + 1, mid) != QColor("#002FA7")  # the paper gap
    assert cimg.pixelColor((left + right) // 2, mid) == QColor("#002FA7")
    cb.setChecked(False)
    assert _blue_box(cb.grab().toImage()) is None

    assert qtui.set_theme("DARK") is True
    assert spin.grab().toImage().pixelColor(0, h // 2) != QColor("#B9C6E0")


def _blue_box(img):
    """Bounding box of the pure #002FA7 pixels, or None."""
    from PySide6.QtGui import QColor

    blue = QColor("#002FA7")
    hits = [
        (x, y)
        for y in range(img.height())
        for x in range(min(img.width(), 40))  # the indicator leads the row
        if img.pixelColor(x, y) == blue
    ]
    if not hits:
        return None
    xs, ys = [p[0] for p in hits], [p[1] for p in hits]
    return min(xs), min(ys), max(xs), max(ys)


def _rules_image(page, name):
    from PySide6.QtGui import QColor, QImage, QPainter

    qtui.PAL = qtui.PALETTE[name]
    img = QImage(page.width(), page.height(), QImage.Format_ARGB32)
    img.fill(QColor("#FFFFFF"))
    p = QPainter(img)
    page._paint_rules(p)
    p.end()
    return img


def test_ikb_gallery_rules_paint_only_in_ikb():
    """The ruler ticks and crop marks are an IKB layer: Klein blue in the
    page margin under IKB, nothing at all under DARK or LIGHT."""
    _qapp()
    from PySide6.QtGui import QColor

    page = qtui.MenuPage()
    page.resize(900, 700)
    inset = int(page.RULE_INSET)
    ikb = _rules_image(page, "IKB")
    tick = ikb.pixelColor(inset, page.height() - 1 - inset)  # ruler origin
    assert tick != QColor("#FFFFFF") and tick.blue() > tick.red()
    crop = ikb.pixelColor(page.width() - 1 - inset, inset)  # top-right mark
    assert crop != QColor("#FFFFFF")
    for name in ("DARK", "LIGHT"):
        blank = _rules_image(page, name)
        assert blank.pixelColor(inset, page.height() - 1 - inset) == QColor("#FFFFFF")
        assert blank.pixelColor(page.width() - 1 - inset, inset) == QColor("#FFFFFF")


def test_ikb_chamfer_wipe_keeps_its_edge():
    """A hovered button is a Klein-blue block; IKB draws a white keyline
    inside its outline so it does not melt into the Klein-blue command bar.
    DARK's keyline is the signal itself — the yellow wipe is unchanged."""
    _qapp()
    from PySide6.QtGui import QColor

    btn = qtui.ChamferButton("GO")
    btn.resize(120, 40)
    btn._wipe = 1.0
    for name, edge in (("IKB", "#FFFFFF"), ("DARK", "#FFFA00")):
        qtui.PAL = qtui.PALETTE[name]
        img = btn.grab().toImage()
        assert img.pixelColor(0, 20) == QColor(edge), name  # the edge pixel
        assert img.pixelColor(30, 20) == QColor(qtui.PAL["btn_signal"]), name


def test_ikb_pages_render_and_switch_back_live(_config_file):
    """Menu, Settings and an open game render under IKB with the IKB text
    colors baked in, and a live switch back to DARK re-bakes them."""
    _qapp()
    from session.SBA import new_session

    assert qtui.set_theme("IKB") is True
    menu, settings, game = qtui.MenuPage(), qtui.SettingsPage(), qtui.GamePage()
    for page, size in ((menu, (900, 700)), (settings, (900, 700)), (game, (1200, 800))):
        page.resize(*size)
    game.start_session(new_session())
    shots = {id(p): p.grab().toImage() for p in (menu, settings, game)}
    assert all(not img.isNull() for img in shots.values())
    ikb = qtui.PALETTE["IKB"]
    assert ikb["x_ink"] in game.status_mark.styleSheet()
    game.render_analysis([], (0.4, 0.2, 0.4))
    assert ikb["o_ink"] in game.analysis_pct.text()

    assert qtui.set_theme("DARK") is True
    dark = qtui.PALETTE["DARK"]
    assert dark["x_ink"] in game.status_mark.styleSheet()
    assert game.byo_tag.styleSheet() == qtui.GamePage._tag_sheet()
    assert menu.grab().toImage() != shots[id(menu)]
    assert settings.grab().toImage() != shots[id(settings)]


def test_ikb_card_floats_above_archival_paper(_config_file):
    """Under IKB, white #card sheets float over the archival SVG ground with
    a solid Klein-blue top rule and page spine — never white-on-white."""
    _qapp()
    from PySide6.QtGui import QColor
    from PySide6.QtWidgets import QFrame

    qtui.ACTIVE_THEME = "DARK"  # ensure set_theme applies QSS even if config starts IKB
    assert qtui.set_theme("IKB") is True
    menu = qtui.MenuPage()
    menu.resize(1200, 800)
    page_img = menu.grab().toImage()
    assert page_img.pixelColor(2, 350) == QColor("#002FA7")  # gallery spine
    paper = page_img.pixelColor(600, 740)
    assert paper != QColor("#FFFFFF") and paper.blue() > paper.red()

    card = menu.findChild(QFrame, "card")
    assert card is not None
    card_img = card.grab().toImage()
    assert card_img.pixelColor(card_img.width() // 2, 1) == QColor("#002FA7")
    assert card_img.pixelColor(20, 12) == QColor("#FFFFFF")


def test_svg_backdrops_are_valid_and_render(_config_file):
    """Both DARK and IKB page backdrops resolve to valid SVG files and render
    cleanly on Menu, Settings, and Game pages."""
    _qapp()
    from PySide6.QtSvg import QSvgRenderer

    for cls in (qtui.MenuPage, qtui.GamePage, qtui.SettingsPage):
        for attr in ("BACKDROP", "IKB_BACKDROP"):
            rel = getattr(cls, attr)
            assert rel and rel.endswith(".svg"), f"{cls.__name__}.{attr}={rel!r}"
            path = os.path.join(qtui.ROOT, rel)
            assert os.path.isfile(path), path
            assert QSvgRenderer(path).isValid(), path

    qtui.ACTIVE_THEME = "IKB"
    assert qtui.set_theme("DARK") is True
    menu = qtui.MenuPage()
    menu.resize(1200, 800)
    dark_pixel = menu.grab().toImage().pixelColor(600, 740)
    assert max(dark_pixel.red(), dark_pixel.green(), dark_pixel.blue()) < 45


def test_frosted_chart_view_paints_glass_panel(_config_file):
    """GamePage's win-rate chart is a FrostedChartView that caches a heavier
    blurred backdrop slice and frames itself per theme."""
    _qapp()
    from PySide6.QtGui import QColor

    from session.SBA import new_session

    qtui.ACTIVE_THEME = "DARK"
    assert qtui.set_theme("IKB") is True
    game = qtui.GamePage()
    game.resize(1200, 800)
    game.start_session(new_session())
    assert isinstance(game.hist_chart_view, qtui.FrostedChartView)
    game.grab()
    assert game.frosted_backdrop() is not None
    ikb_chart = game.hist_chart_view.grab().toImage()
    assert ikb_chart.pixelColor(ikb_chart.width() // 2, 1) == QColor("#002FA7")

    assert qtui.set_theme("DARK") is True
    game.grab()
    dark_chart = game.hist_chart_view.grab().toImage()
    assert dark_chart.pixelColor(dark_chart.width() // 2, 0) == QColor(
        qtui.PALETTE["DARK"]["chart_grid"]
    )


def test_ikb_primary_button_carries_signal_anchor():
    """An idle primary ChamferButton paints its left signal anchor bar."""
    _qapp()
    from PySide6.QtGui import QColor

    btn = qtui.ChamferButton("START", kind="primary")
    btn.resize(160, 40)
    qtui.PAL = qtui.PALETTE["IKB"]
    img = btn.grab().toImage()
    assert img.pixelColor(2, 20) == QColor("#002FA7")
    assert img.pixelColor(20, 20) == QColor(qtui.PALETTE["IKB"]["btn_bg"])


def test_ikb_board_plate_frames_with_klein_brackets():
    """In IKB, BoardWidget frames its plate with Klein-blue corner brackets;
    DARK leaves those outer corner pixels untouched."""
    _qapp()
    from PySide6.QtGui import QColor

    from core.game import NormalGame

    board = qtui.BoardWidget()
    board.resize(400, 400)
    board.set_game(NormalGame())
    _, _, ox, oy = board._grid()
    corner = (int(ox - 11), int(oy - 11))

    qtui.PAL = qtui.PALETTE["IKB"]
    assert board.grab().toImage().pixelColor(*corner) == QColor("#002FA7")
    qtui.PAL = qtui.PALETTE["DARK"]
    assert board.grab().toImage().pixelColor(*corner) != QColor("#002FA7")


def test_main_window_is_frameless_with_title_bar_and_resize_edges():
    """MainWindow uses a frameless shell, bundles app-icon.png, wires a
    non-focus-stealing TitleBar, and detects all 8 resize rims."""
    _qapp()
    from PySide6.QtCore import QPointF, QSize, Qt

    win = qtui.MainWindow()
    assert bool(win.windowFlags() & Qt.FramelessWindowHint)
    assert not win.windowIcon().isNull()
    bar = win.title_bar
    assert bar.objectName() == "titleBar"
    for btn in (bar.min_btn, bar.max_btn, bar.close_btn):
        assert btn.focusPolicy() == Qt.NoFocus

    sz = QSize(800, 600)
    assert qtui._edge_cursor(qtui._resize_edges(QPointF(2, 2), sz)) == Qt.SizeFDiagCursor
    assert qtui._edge_cursor(qtui._resize_edges(QPointF(798, 2), sz)) == Qt.SizeBDiagCursor
    assert qtui._edge_cursor(qtui._resize_edges(QPointF(2, 300), sz)) == Qt.SizeHorCursor
    assert qtui._edge_cursor(qtui._resize_edges(QPointF(400, 598), sz)) == Qt.SizeVerCursor
    assert qtui._edge_cursor(qtui._resize_edges(QPointF(400, 300), sz)) is None
    win.close()
