# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""Offscreen BoardWidget paint tests (D40 policy heat layer)."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

pytestmark = pytest.mark.ui

try:
    pytest.importorskip("PySide6")
    # the offscreen platform still needs a system EGL/GL stack; on a GL-less
    # runner the import fails INSIDE PySide6 (libEGL.so.1 missing) and the
    # module must skip instead of erroring collection
    from PySide6.QtWidgets import QApplication  # noqa: E402
except ImportError as exc:  # pragma: no cover - GL-less environments
    pytest.skip(f"PySide6/OpenGL stack unavailable: {exc}", allow_module_level=True)

from az.rustbridge import RustUltimateGame  # noqa: E402
from core.game import apply_move  # noqa: E402

# NOTE: the cache must NOT share its name with the accessor — a global
# `_app = None` next to `def _app()` gets shadowed by the def, so
# `if _app is None` never fires and no QApplication is ever created (Qt
# then dies with "Must construct a QApplication before a QWidget", which
# pytest capture turns into a silent exit 127).
_QAPP = None


def _qapp():
    global _QAPP
    if _QAPP is None:
        _QAPP = QApplication.instance() or QApplication([])
    return _QAPP


def _midgame_board(widget):
    g = RustUltimateGame()
    apply_move(g, (0, 0))
    apply_move(g, (0, 4))  # routes the next move into macro 4
    widget.set_game(g)


def test_policy_heat_paints_and_clears():
    _qapp()
    from ui.qtui import BoardWidget

    w = BoardWidget()
    w.resize(450, 450)
    _midgame_board(w)
    plain = w.grab().toImage()

    heat = {(4, 4): 1.0, (4, 6): 0.5, (0, 1): 0.3}
    w.set_policy_heat(heat)
    assert w.grab().toImage() != plain  # the tint is actually drawn

    # a stone cell is skipped: (0,0) holds X, so this clears to plain
    w.set_policy_heat({(0, 0): 1.0})
    assert w.grab().toImage() == plain

    # the same position change always invalidates stale priors
    w.set_policy_heat(heat)
    w.set_game(RustUltimateGame())
    assert w._heat == {}
    _midgame_board(w)
    assert w.grab().toImage() == plain  # and the midgame looks un-heated


def test_pages_build_and_render_offscreen():
    """The three pages construct and paint offscreen — a guard for the
    _build_ui split (M12): every _build_* helper must leave the same widget
    tree and attributes the monolith did, and the paint path must run."""
    _qapp()
    from session.SBA import new_session
    from ui.qtui import GamePage, MenuPage, SettingsPage

    menu = MenuPage()
    menu.resize(900, 700)
    menu.grab()  # exercises the backdrop/contour paintEvent

    settings = SettingsPage()
    settings.resize(900, 700)
    settings.grab()
    # the numeric knobs the split must keep binding to their attributes
    assert settings.workers_spin.value() >= 1
    assert settings.assistant_sims_spin.value() >= 200
    assert settings.pro_time_spin.value() >= 100

    page = GamePage()
    page.resize(1200, 800)
    page.start_session(new_session())
    img = page.grab().toImage()
    assert not img.isNull()
    # the attributes other code reaches for all still exist after the split
    for attr in (
        "revert_btn",
        "pause_btn",
        "next_btn",
        "step_lbl",
        "clock_lbl",
        "board",
        "hist_chart_view",
        "hist_list",
        "analysis_list",
        "assistant_switch",
        "heat_switch",
        "cvc_card",
        "footer_lbl",
    ):
        assert getattr(page, attr) is not None, attr


def test_ikb_board_layers_read_on_white_paper():
    """Under IKB the plate, empty tiles and played tiles each paint their
    own color — the board reads as a surface on the white page — and the
    routed chunk carries its Klein-blue brackets."""
    _qapp()
    from PySide6.QtGui import QColor

    from ui import qtui

    saved = qtui.PAL
    qtui.PAL = qtui.PALETTE["IKB"]
    try:
        w = qtui.BoardWidget()
        w.resize(450, 450)
        _midgame_board(w)  # X at (0,0), O at (0,4), routed into macro 4
        img = w.grab().toImage()
        _, cell, ox, oy = w._grid()

        def center(m, i):
            mr, mc = divmod(m, 3)
            r = w._cell_rect(mr * 3 + i // 3, mc * 3 + i % 3, cell, ox, oy)
            return int(r.left()) + 2, int(r.top()) + 2  # corner: off the stroke

        ikb = qtui.PAL
        assert img.pixelColor(int(ox) - 4, int(oy) - 4) == QColor(ikb["plate"])
        assert img.pixelColor(*center(8, 8)) == QColor(ikb["cell_empty"])
        assert img.pixelColor(*center(0, 0)) == QColor(ikb["cell_filled"])
        # the routed chunk is framed by Klein-blue targeting brackets
        frame = w._macro_rect(4, cell, ox, oy).adjusted(-2.5, -2.5, 2.5, 2.5)
        px = round(frame.left() - 0.5)  # the pixel column centered on the pen
        assert img.pixelColor(px, int(frame.top()) + 5) == QColor(ikb["active_outline"])
    finally:
        qtui.PAL = saved


def test_switch_page_after_fade_finishes_does_not_crash(monkeypatch):
    """Regression: finished page-fade animations must not self-delete while still
    referenced by MainWindow._page_anim (RuntimeError on subsequent show_menu)."""
    app = _qapp()
    from PySide6.QtCore import QElapsedTimer

    from ui import qtui

    monkeypatch.setattr(qtui, "anim_enabled", lambda: True)
    win = qtui.MainWindow()
    try:
        win._switch_page(win.game_page)
        timer = QElapsedTimer()
        timer.start()
        while win._page_anim is not None and win._page_anim.state() and timer.elapsed() < 2000:
            app.processEvents()
        # Drain deferred events too so any DeleteWhenStopped would have freed C++ ptr
        app.processEvents()
        win.show_menu()
        app.processEvents()
        assert win.stack.currentWidget() is win.menu_page
    finally:
        win.close()


def test_stale_analysis_result_resets_busy_and_drains_pending(monkeypatch):
    """Regression: a stale worker result (gen != self.gen) must still clear
    analysis_busy and trigger any queued analysis_pending instead of deadlocking."""
    _qapp()
    from ui import qtui

    win = qtui.MainWindow()
    try:
        gp = win.game_page
        gp.game_id = 1
        gp.gen = 2
        gp.analysis_busy = True
        gp.analysis_pending = True
        triggered = []
        monkeypatch.setattr(gp, "trigger_analysis", lambda: triggered.append(True))
        gp.on_analysis_done([], (0.5, 0.0, 0.5), gen=1, step=0, gid=1)
        # busy/pending are released when the worker thread finishes, even if
        # its result was stale
        gp._on_analysis_finished()
        assert gp.analysis_busy is False
        assert gp.analysis_pending is False
        assert triggered == [True]
    finally:
        win.close()


# Legal 51-ply Ultimate game whose chunk 3 is filled without a line (draw).
_DRAW_GAME = [
    (0, 6),
    (6, 6),
    (6, 0),
    (0, 4),
    (4, 8),
    (8, 7),
    (7, 6),
    (6, 8),
    (8, 4),
    (4, 7),
    (7, 5),
    (5, 3),
    (3, 8),
    (8, 1),
    (1, 4),
    (4, 1),
    (1, 1),
    (1, 6),
    (6, 3),
    (3, 2),
    (2, 4),
    (4, 0),
    (0, 7),
    (7, 0),
    (0, 8),
    (8, 3),
    (3, 4),
    (4, 6),
    (6, 1),
    (1, 3),
    (3, 5),
    (5, 6),
    (6, 4),
    (4, 5),
    (5, 4),
    (4, 4),
    (6, 5),
    (5, 0),
    (1, 8),
    (8, 0),
    (1, 0),
    (8, 8),
    (8, 6),
    (8, 2),
    (2, 8),
    (3, 3),
    (3, 1),
    (3, 7),
    (7, 3),
    (3, 0),
    (3, 6),
]


def test_drawn_chunk_gets_gray_hash_mask_and_click_reveals(monkeypatch):
    """A full drawn chunk is masked like a won one: opaque grey plate with
    the hash (#) grid badge; clicking it reveals the cells underneath."""
    _qapp()
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QColor, QMouseEvent

    from az.rustbridge import RustUltimateGame
    from core.game import apply_move
    from ui import qtui

    monkeypatch.setattr(qtui, "anim_enabled", lambda: False)
    g = RustUltimateGame()
    for mv in _DRAW_GAME:
        apply_move(g, mv)
    assert g.macro[3] == "D"
    w = qtui.BoardWidget()
    w.resize(540, 540)
    w.set_game(g)
    masked = w.grab().toImage()
    _n, cell, ox, oy = w._grid()
    rect = w._macro_rect(3, cell, ox, oy)

    # the plate near a chunk corner is chart_base + win_fill_d @ alpha 215
    fill = QColor(qtui.PAL["win_fill_d"])
    base = QColor(qtui.PAL["chart_base"])
    channels = ("red", "green", "blue")
    expected = [
        round(getattr(fill, ch)() * 215 / 255 + getattr(base, ch)() * 40 / 255) for ch in channels
    ]
    corner = masked.pixelColor(int(rect.left()) + 3, int(rect.top()) + 3)
    got = [getattr(corner, ch)() for ch in channels]
    assert all(abs(a - b) <= 12 for a, b in zip(got, expected, strict=True))

    # the hash badge strokes use win_mark ink inside the chunk
    ink = QColor(qtui.PAL["win_mark"])
    ink_px = []
    for yy in range(int(rect.top()) + 8, int(rect.bottom()) - 8, 2):
        for xx in range(int(rect.left()) + 8, int(rect.right()) - 8, 2):
            p = masked.pixelColor(xx, yy)
            dist = abs(p.red() - ink.red()) + abs(p.green() - ink.green())
            dist += abs(p.blue() - ink.blue())
            if dist < 60:
                ink_px.append((xx, yy))
    assert ink_px  # hash grid is painted

    # clicking the masked chunk toggles the reveal to the real cells
    center = rect.center().toPoint()
    press = QMouseEvent(
        QEvent.MouseButtonPress,
        center,
        center,
        Qt.LeftButton,
        Qt.LeftButton,
        Qt.NoModifier,
    )
    w.mousePressEvent(press)
    assert 3 in w.revealed_macros()
    revealed = w.grab().toImage()
    assert revealed != masked
    w.deleteLater()
    _qapp().processEvents()


def test_multiple_masks_stay_open_and_toggle_all(monkeypatch):
    """Masks are independent (several can stay open) and one call reveals
    every sealed chunk, or masks them all when all are already open."""
    _qapp()
    from az.rustbridge import RustUltimateGame
    from core.game import apply_move
    from ui import qtui

    monkeypatch.setattr(qtui, "anim_enabled", lambda: False)
    g = RustUltimateGame()
    for mv in _DRAW_GAME:
        apply_move(g, mv)
    w = qtui.BoardWidget()
    w.resize(540, 540)
    w.set_game(g)
    sealed = w.sealed_macros()
    assert len(sealed) >= 3
    masked = w.grab().toImage()

    w._toggle_reveal(3)
    assert w.revealed_macros() == {3}
    one = w.grab().toImage()
    another = next(m for m in sealed if m != 3)
    w._toggle_reveal(another)
    assert w.revealed_macros() == {3, another}  # not mutually exclusive
    both = w.grab().toImage()
    assert both not in (masked, one)

    assert w.toggle_all_reveals() is True
    assert sealed <= w.revealed_macros()
    all_open = w.grab().toImage()
    assert all_open != both
    assert w.toggle_all_reveals() is False
    assert not (sealed & w.revealed_macros())
    assert w.grab().toImage() == masked

    # history stepping keeps the opened set; only reset_reveal clears it
    w._toggle_reveal(3)
    w.set_game(g)
    assert w.revealed_macros() == {3}
    w.reset_reveal()
    assert w.revealed_macros() == set()
    assert w.grab().toImage() == masked
    w.deleteLater()
    _qapp().processEvents()


def test_game_page_reveal_all_button_shortcut_and_reset_rules(monkeypatch):
    _qapp()
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from session.SBA import new_session, replay_to
    from ui import qtui

    monkeypatch.setattr(qtui, "anim_enabled", lambda: False)
    page = qtui.GamePage()
    page.resize(1200, 800)
    s = new_session()
    s["game_type"] = "ultimate"
    s["mode"] = "pvp"
    s["assistant_enabled"] = False
    s["clock"] = None
    s["moves"] = list(_DRAW_GAME)
    s["history"] = [(0.5, 0.0, 0.5)] * (len(_DRAW_GAME) + 1)
    g, k = replay_to(s, len(_DRAW_GAME))
    s["game"] = g
    page.session = s
    page.game = g
    page.step_idx = k
    page.board.set_game(g)
    page.board.reset_reveal()
    page.refresh()
    page.show()
    page.setFocus()
    _qapp().processEvents()
    try:
        sealed = page.board.sealed_macros()
        assert sealed
        assert not page.reveal_all_btn.isHidden()
        assert page.reveal_all_btn.text() == ""
        tip0 = page.reveal_all_btn.toolTip()
        assert "Reveal all" in tip0 or "翻開所有" in tip0 or "翻开所有" in tip0
        assert not page.reveal_all_btn.icon().isNull()
        page.reveal_all_btn.click()
        _qapp().processEvents()
        assert sealed <= page.board.revealed_macros()
        tip1 = page.reveal_all_btn.toolTip()
        acc1 = page.reveal_all_btn.accessibleName()
        assert "Mask all" in tip1 or "遮罩所有" in tip1
        assert "Mask all" in acc1 or "遮罩所有" in acc1
        QTest.keyClick(page, Qt.Key_R)
        _qapp().processEvents()
        assert not (sealed & page.board.revealed_macros())
        QTest.keyClick(page, Qt.Key_R)
        _qapp().processEvents()
        assert sealed <= page.board.revealed_macros()

        # stepping through history keeps opened masks
        page.go_to_step(1)
        assert sealed <= page.board.revealed_macros()
        page.go_to_step(len(_DRAW_GAME))
        assert sealed <= page.board.revealed_macros()

        # a fresh/branched move and a new game clear them
        page.go_to_step(1)
        page.board._toggle_reveal(0)
        assert page.board.revealed_macros()
        page.apply_move((6, 8))  # O branches after X's recorded (0, 6)
        assert page.board.revealed_macros() == set()
        page.board._toggle_reveal(0)
        page.new_game()
        assert page.board.revealed_macros() == set()
        assert page.reveal_all_btn.isHidden()
    finally:
        page.close()
        page.deleteLater()
        _qapp().processEvents()
