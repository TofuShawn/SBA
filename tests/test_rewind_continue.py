# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""Rewind continuation: after stepping back, AI turns either replay the
recorded moves (default) or search a fresh move and branch the history."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

try:
    pytest.importorskip("PySide6")
    from ui import qtui  # noqa: E402
except ImportError as exc:  # pragma: no cover - GL-less environments
    pytest.skip(f"PySide6/OpenGL stack unavailable: {exc}", allow_module_level=True)

import config  # noqa: E402


@pytest.fixture()
def _config_file(tmp_path, monkeypatch):
    """Point config persistence at a tmp file (never the real config.toml)."""
    path = tmp_path / "config.toml"
    path.write_text('[session]\ntheme = "DARK"\n', encoding="utf-8")
    monkeypatch.setattr(config, "_CONFIG_PATH", str(path))
    yield path


def _qapp():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _page_with_history(moves, mode="pvc", step=1):
    """A GamePage holding a recorded Normal game, rewound to ``step``."""
    from core.game import NormalGame, apply_move
    from session.SBA import history_point, new_session, replay_to

    page = qtui.GamePage()
    s = new_session()
    s["game_type"] = "normal"
    s["mode"] = mode
    s["first_player"] = "human"
    s["assistant_enabled"] = False  # no analysis workers in this unit test
    s["moves"] = list(moves)
    g = NormalGame()
    history = [history_point(g)]
    for mv in moves:
        apply_move(g, mv)
        history.append(history_point(g))
    s["history"] = history
    game, k = replay_to(s, step)
    s["game"] = game
    page.session = s
    page.game = game
    page.step_idx = k
    page._render_history()
    page.refresh()
    return page, s


def _read_session(path):
    import tomllib

    with open(path, "rb") as fh:
        return tomllib.load(fh).get("session", {})


def test_rewind_continue_defaults_and_persistence(_config_file):
    _qapp()
    assert qtui.REWIND_CONTINUE_MODES == ("replay", "research")
    assert qtui.rewind_continue() == "replay"
    assert qtui.set_rewind_continue("bogus") is False
    assert qtui.rewind_continue() == "replay"
    assert qtui.set_rewind_continue("research") is True
    assert qtui.rewind_continue() == "research"
    assert _read_session(_config_file)["rewind_continue"] == "research"


def test_settings_combo_and_game_toggle_stay_in_sync(_config_file):
    _qapp()
    from session.SBA import t

    settings = qtui.SettingsPage()
    page = qtui.GamePage()
    try:
        combo = settings.rewind_combo
        offered = [combo.itemData(i) for i in range(combo.count())]
        assert offered == ["replay", "research"]
        assert combo.currentData() == "replay"
        assert page.rewind_btn.text() == "" and not page.rewind_btn.icon().isNull()
        assert page.rewind_btn.accessibleName() == t("Replay", "回放")
        assert "replay" in page.rewind_btn.toolTip().lower()

        combo.activated.emit(combo.findData("research"))
        assert qtui.rewind_continue() == "research"
        assert page.rewind_btn.accessibleName() == t("Re-move", "重下")
        assert "re-search" in page.rewind_btn.toolTip() or "replay" in page.rewind_btn.toolTip()
        assert _read_session(_config_file)["rewind_continue"] == "research"

        # the game-page toggle flips the mode back and updates the combo live
        page.rewind_btn.click()
        assert qtui.rewind_continue() == "replay"
        assert combo.currentData() == "replay"
        assert page.rewind_btn.accessibleName() == t("Replay", "回放")

        # Restore Defaults resets the mode too
        combo.activated.emit(combo.findData("research"))
        assert qtui.rewind_continue() == "research"
        settings._on_reset()
        assert qtui.rewind_continue() == "replay"
        assert combo.currentData() == "replay"
    finally:
        page.deleteLater()
        settings.deleteLater()
        _qapp().processEvents()


def test_replay_mode_continues_recorded_ai_move_without_branching(_config_file):
    _qapp()
    moves = [0, 1, 2]
    page, s = _page_with_history(moves, mode="pvc", step=3)
    try:
        # rewinding to step 1 (O/AI to move) schedules the AI turn
        page.go_to_step(1)
        assert page.step_idx == 1
        assert page.pvc_timer.isActive()
        page.pvc_timer.stop()
        # replay mode plays moves[1] (the recorded O move) instead of searching
        page.run_ai()
        assert page.step_idx == 2
        assert s["moves"] == moves
        assert len(s["history"]) == len(moves) + 1
        assert page.workers == []
        assert page.busy is False
    finally:
        page.deleteLater()
        _qapp().processEvents()


def test_replay_mode_does_not_replay_without_a_recorded_future(_config_file):
    _qapp()
    page, _s = _page_with_history([0, 1, 2], mode="pvc", step=3)
    try:
        # at the live end there is nothing recorded to replay: let AI search
        assert page._try_replay_ai_move() is False
    finally:
        page.deleteLater()
        _qapp().processEvents()


def test_research_mode_ignores_recorded_move_and_branches(_config_file):
    _qapp()
    assert qtui.set_rewind_continue("research") is True
    page, s = _page_with_history([0, 1, 2], mode="pvc", step=1)
    try:
        assert page._try_replay_ai_move() is False
        page.apply_move(4)  # a fresh AI move replaces the recorded continuation
        assert s["moves"] == [0, 4]
        assert page.step_idx == 2
        assert len(s["history"]) == 3
    finally:
        page.deleteLater()
        _qapp().processEvents()


def test_human_click_replays_recorded_move_or_branches(_config_file):
    _qapp()
    moves = [0, 1, 2, 3, 4]
    page, s = _page_with_history(moves, mode="pvp", step=2)
    try:
        # clicking the recorded move in replay mode advances without truncating
        page.on_cell_click(2)
        assert page.step_idx == 3
        assert s["moves"] == moves
        assert len(s["history"]) == len(moves) + 1
        # a different move is a branch: the recorded future is dropped
        page.on_cell_click(8)
        assert s["moves"] == [0, 1, 2, 8]
        assert page.step_idx == 4
        assert len(s["history"]) == 5
    finally:
        page.deleteLater()
        _qapp().processEvents()


def test_tui_human_click_replays_recorded_move_or_branches():
    """The terminal frontend follows the same replay/research rule."""
    pytest.importorskip("textual")
    import asyncio

    os.environ.setdefault("TERM", "xterm-256color")
    from core.game import NormalGame, apply_move
    from session.SBA import new_session
    from ui.tui import GameScreen, SBATUI

    async def _run():
        app = SBATUI()
        async with app.run_test(size=(110, 40)) as pilot:
            s = new_session()
            s["game_type"] = "normal"
            s["mode"] = "pvp"
            s["assistant_enabled"] = False
            screen = GameScreen(s)
            app.push_screen(screen)
            await pilot.pause()
            g = NormalGame()
            moves = [0, 1, 2, 3, 4]
            history = [(0.5, 0.0, 0.5)]
            for mv in moves:
                apply_move(g, mv)
                history.append((0.4, 0.2, 0.4))
            s["moves"] = list(moves)
            s["history"] = history
            s["game"] = NormalGame()
            s["step"] = 0
            screen.go_to_step(2)
            await pilot.pause()
            assert s["step"] == 2
            screen._human_move(2)  # recorded move in replay mode
            await pilot.pause()
            assert s["step"] == 3 and s["moves"] == moves
            screen._human_move(8)  # different move: branch
            await pilot.pause()
            assert s["moves"] == [0, 1, 2, 8]
            assert len(s["history"]) == 5

    asyncio.run(_run())
