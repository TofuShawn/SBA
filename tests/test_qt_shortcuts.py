# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""Qt desktop keyboard shortcuts (TUI GameScreen/Board parity, D90)."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

try:
    pytest.importorskip("PySide6")
    from PySide6.QtCore import Qt  # noqa: E402
    from PySide6.QtTest import QTest  # noqa: E402
    from PySide6.QtWidgets import QApplication  # noqa: E402
except ImportError as exc:  # pragma: no cover - GL-less environments
    pytest.skip(f"PySide6/OpenGL stack unavailable: {exc}", allow_module_level=True)

_QAPP = None


def _qapp():
    global _QAPP
    if _QAPP is None:
        _QAPP = QApplication.instance() or QApplication([])
    return _QAPP


def _page(monkeypatch, moves=(0, 4)):
    """Shown PvP Normal GamePage at the live end of `moves`."""
    _qapp()
    from session.SBA import new_session
    from ui import qtui

    monkeypatch.setattr(qtui, "rewind_continue", lambda: "replay")
    page = qtui.GamePage()
    page.resize(1000, 700)
    s = new_session()
    s["game_type"] = "normal"
    s["mode"] = "pvp"
    s["first_player"] = "human"
    s["assistant_enabled"] = False
    s["clock"] = None
    page.start_session(s)
    for mv in moves:
        page.apply_move(mv)
    assert page.game.board[moves[0]] == "X"
    page._reset_board_cursor()
    page.show()
    _qapp().processEvents()
    return page, s


def _key(page, key):
    QTest.keyClick(page, key)
    _qapp().processEvents()


def test_board_cursor_moves_on_grid_and_paints():
    _qapp()
    from az.rustbridge import RustUltimateGame
    from core.game import NormalGame, apply_move
    from ui import qtui

    w = qtui.BoardWidget()
    w.resize(420, 420)
    w.set_game(NormalGame())
    plain = w.grab().toImage()
    w.reset_cursor()
    assert w.cursor == 0 and w.cursor_move() == 0
    lit = w.grab().toImage()
    assert lit != plain  # the cursor highlight is actually drawn
    # Normal 3x3: right, down, left, up; edges clamp in place
    assert w.move_cursor(0, 1) and w.cursor == 1
    assert w.move_cursor(1, 0) and w.cursor == 4
    assert w.move_cursor(0, -1) and w.cursor == 3
    assert w.move_cursor(-1, 0) and w.cursor == 0
    assert w.move_cursor(-1, 0) and w.cursor == 0
    w.set_cursor(None)
    assert w.cursor_move() is None

    # Ultimate: cursor moves across the shared 9x9 grid inside the routed chunk
    g = RustUltimateGame()
    apply_move(g, (0, 0))
    apply_move(g, (0, 4))  # next player is routed into macro 4
    w.set_game(g)
    assert w.cursor is None  # an int cursor is not a cell on the 9x9 grid
    w.reset_cursor((4, 4))
    assert w.cursor == (4, 4)
    w.set_cursor((0, 1))  # any board cell is walkable, even outside legal moves
    assert w.cursor == (0, 1) and w.cursor_move() is None
    w.reset_cursor((4, 4))
    assert w.cursor == (4, 4)
    assert w.move_cursor(0, 1) and w.cursor == (4, 5)
    assert w.move_cursor(1, 0) and w.cursor == (4, 8)
    # steps continue across the 9x9 grid, including into the next chunk
    assert w.move_cursor(0, 1) and w.cursor == (5, 6)
    w.set_cursor((8, 8))  # bottom-right corner clamps at the board edge
    assert w.move_cursor(0, 1) and w.cursor == (8, 8)
    assert w.move_cursor(1, 0) and w.cursor == (8, 8)
    w.set_cursor((0, 0))  # occupied cell can hold the cursor too
    assert w.cursor == (0, 0) and w.cursor_move() is None
    w.deleteLater()
    _qapp().processEvents()


def test_cursor_crosses_occupied_cells_but_cannot_play_them():
    _qapp()
    from core.game import NormalGame, apply_move
    from ui import qtui

    g = NormalGame()
    apply_move(g, 0)  # X at 0
    apply_move(g, 4)  # O at 4
    w = qtui.BoardWidget()
    w.resize(360, 360)
    w.set_game(g)
    w.reset_cursor()
    assert w.cursor == 1 and w.cursor_move() == 1
    assert w.move_cursor(1, 0) and w.cursor == 4  # onto the occupied centre
    assert w.cursor_move() is None  # Space would refuse this cell
    lit_occupied = w.grab().toImage()
    w.set_cursor(None)
    assert w.grab().toImage() != lit_occupied  # cursor still paints on it
    w.set_cursor(4)
    assert w.move_cursor(1, 0) and w.cursor == 7  # steps past it
    assert w.cursor_move() == 7
    assert w.move_cursor(0, -1) and w.cursor == 6
    assert w.move_cursor(0, -1) and w.cursor == 6  # left edge clamps
    w.deleteLater()
    _qapp().processEvents()


def test_history_revert_cursor_and_space_replay_shortcuts(monkeypatch):
    page, s = _page(monkeypatch, moves=(0, 4))
    try:
        keys = {sc.key().toString() for sc in page._shortcuts}
        assert {"B", "P", "R", "[", "]", "Left", "Right", "Space", "W", "A", "S", "D"} <= keys
        assert {str(n) for n in range(1, 10)} <= keys
        assert "B" in page.revert_btn.toolTip() and "P" in page.pause_btn.toolTip()
        hint = page.keys_lbl.text()
        assert "↑↓←→ / WASD" in hint and "[ ]" in hint and "Space" in hint and "1-9" in hint
        assert "reveal/mask all" in hint

        assert page.step_idx == 2
        _key(page, Qt.Key_BracketLeft)
        assert page.step_idx == 1 and page.board.cursor == 4  # next recorded move
        _key(page, Qt.Key_BracketLeft)
        assert page.step_idx == 0 and page.board.cursor == 0
        _key(page, Qt.Key_BracketLeft)
        assert page.step_idx == 0  # already at the start
        _key(page, Qt.Key_BracketRight)
        assert page.step_idx == 1 and page.board.cursor == 4
        _key(page, Qt.Key_Right)  # arrows move the cursor, never history
        assert page.step_idx == 1 and page.board.cursor == 5
        _key(page, Qt.Key_Left)
        assert page.step_idx == 1 and page.board.cursor == 4
        _key(page, Qt.Key_B)
        assert page.step_idx == 0 and page.board.cursor == 0

        # Space replays the recorded move under the cursor without branching
        _key(page, Qt.Key_Space)
        assert page.step_idx == 1 and s["moves"] == [0, 4]
        assert page.board.cursor == 4  # moves on to the next recorded move
        _key(page, Qt.Key_Space)
        assert page.step_idx == 2 and s["moves"] == [0, 4]

        # WASD walk every grid cell (occupied cells included) — arrows too
        assert page.board.cursor == 1
        _key(page, Qt.Key_D)
        assert page.board.cursor == 2
        _key(page, Qt.Key_S)
        assert page.board.cursor == 5
        _key(page, Qt.Key_A)
        assert page.board.cursor == 4  # occupied centre is walkable
        _key(page, Qt.Key_W)
        assert page.board.cursor == 1
        _key(page, Qt.Key_A)
        assert page.board.cursor == 0  # occupied corner is walkable too
        _key(page, Qt.Key_BracketLeft)
        _key(page, Qt.Key_BracketLeft)
        assert page.step_idx == 0 and page.board.cursor == 0
        _key(page, Qt.Key_Down)
        assert page.board.cursor == 3  # arrow keys move the cursor too

        # standing on occupied cell 4 refuses Space; stepping past it and
        # pressing Space plays the legal cell 7
        page.go_to_step(2)
        page._reset_board_cursor()
        _key(page, Qt.Key_S)
        assert page.board.cursor == 4 and page.step_idx == 2
        _key(page, Qt.Key_Space)
        assert page.step_idx == 2 and s["moves"] == [0, 4]
        _key(page, Qt.Key_S)
        assert page.board.cursor == 7
        _key(page, Qt.Key_Space)
        assert page.step_idx == 3 and s["moves"] == [0, 4, 7]
    finally:
        page.close()
        page.deleteLater()
        _qapp().processEvents()


def test_digit_keys_flash_best_moves_and_p_only_pauses_cvc(monkeypatch):
    page, s = _page(monkeypatch, moves=(0, 4))
    try:
        flashed = []
        monkeypatch.setattr(page.board, "flash", flashed.append)
        page.render_analysis(
            [
                {"move": 1, "pct": 1.0, "reason": "win"},
                {"move": 2, "pct": 0.0, "reason": "block"},
            ],
            (0.7, 0.1, 0.2),
        )
        _key(page, Qt.Key_1)
        assert flashed == [1] and page.analysis_list.currentRow() == 0
        _key(page, Qt.Key_2)
        assert flashed == [1, 2] and page.analysis_list.currentRow() == 1
        _key(page, Qt.Key_9)
        assert flashed == [1, 2]  # no 9th suggestion: no flash

        # P is ignored outside CvC
        s["cvc_paused"] = False
        _key(page, Qt.Key_P)
        assert s["cvc_paused"] is False
        # inside CvC it toggles pause/resume
        s["mode"] = "cvc"
        _key(page, Qt.Key_P)
        assert s["cvc_paused"] is True
        _key(page, Qt.Key_P)
        assert s["cvc_paused"] is False
        page.cvc_timer.stop()
    finally:
        page.close()
        page.deleteLater()
        _qapp().processEvents()
