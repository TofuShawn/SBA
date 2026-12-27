# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for structured JSONL event logging (src/eventlog.py) and its hooks."""

import json
import os
import pytest

import config
import eventlog
from az import rustbridge
from az.rustbridge import RustUltimateGame, SbaState
from core.game import NormalGame
from engines import ai


@pytest.fixture
def log_file(tmp_path, monkeypatch):
    path = tmp_path / "sba.jsonl"
    monkeypatch.setenv("SBA_EVENT_LOG", str(path))
    eventlog.set_override_path(None)
    yield path
    eventlog.set_override_path(None)


def _read_events(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_suppressed_under_pytest_by_default(monkeypatch):
    monkeypatch.delenv("SBA_EVENT_LOG", raising=False)
    eventlog.set_override_path(None)
    assert os.environ.get("PYTEST_CURRENT_TEST")
    assert eventlog.resolve_log_path() is None
    assert eventlog.emit("diagnostic", source="test", message="ignored") is False


def test_env_disable_and_config_switch(tmp_path, monkeypatch):
    monkeypatch.setenv("SBA_EVENT_LOG", "false")
    assert eventlog.resolve_log_path() is None

    # Remove PYTEST_CURRENT_TEST and SBA_EVENT_LOG to test config.toml switch
    monkeypatch.delenv("SBA_EVENT_LOG", raising=False)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setitem(config.CONFIG, "session", {"event_log": False})
    assert eventlog.resolve_log_path() is None

    monkeypatch.setitem(config.CONFIG, "session", {"event_log": True})
    resolved = eventlog.resolve_log_path()
    assert resolved is not None and resolved.endswith(os.path.join("logs", "sba.jsonl"))


def test_size_based_rotation(log_file, monkeypatch):
    monkeypatch.setattr(eventlog, "MAX_BYTES", 120)
    monkeypatch.setattr(eventlog, "BACKUP_COUNT", 3)
    for idx in range(10):
        assert eventlog.emit("move", source="test", ply=idx, note="x" * 40)
    assert log_file.exists()
    assert (log_file.parent / "sba.jsonl.1").exists()


def test_macro_win_and_macro_draw_events_on_ultimate(log_file):
    if not rustbridge.available():
        pytest.skip("sba_game native library not built")

    # 1. X has (0,0) and (0,1); playing (0,2) wins sub-board 0 (A1).
    st = SbaState()
    st.px[0] = (1 << 0) | (1 << 1)
    st.current = 0
    st.active = 0
    game = RustUltimateGame.from_sba_state(st)

    before = game.macro
    game.make_move(0, 2)
    after = game.macro
    emitted = eventlog.log_macro_events(
        "qt",
        game_id=1,
        ply=5,
        before_macro=before,
        after_macro=after,
        trigger_move=(0, 2),
        trigger_move_text="A1·C1",
    )
    assert len(emitted) == 1
    assert emitted[0]["event"] == "macro_win"
    assert emitted[0]["macro"] == 0
    assert emitted[0]["macro_pos"] == "B1"
    assert emitted[0]["winner"] == "X"
    assert emitted[0]["macro_counts"] == {"X": 1, "O": 0, "D": 0}

    # Subsequent move in another sub-board must NOT re-emit macro 0.
    before2 = game.macro
    game.make_move(2, 0)
    after2 = game.macro
    assert (
        eventlog.log_macro_events(
            "qt",
            game_id=1,
            ply=6,
            before_macro=before2,
            after_macro=after2,
            trigger_move=(2, 0),
            trigger_move_text="A3·A1",
        )
        == []
    )

    # 2. Sub-board draw: 8 cells filled with no 3-in-a-row; 9th cell closes as 'D'.
    # X: 0, 2, 3, 7  |  O: 1, 4, 5, 6  -> cell 8 by X is a draw.
    st_draw = SbaState()
    st_draw.px[4] = (1 << 0) | (1 << 2) | (1 << 3) | (1 << 7)
    st_draw.po[4] = (1 << 1) | (1 << 4) | (1 << 5) | (1 << 6)
    st_draw.current = 0
    st_draw.active = 4
    g_draw = RustUltimateGame.from_sba_state(st_draw)

    b_draw = g_draw.macro
    g_draw.make_move(4, 8)
    a_draw = g_draw.macro
    emitted_draw = eventlog.log_macro_events(
        "qt",
        game_id=2,
        ply=9,
        before_macro=b_draw,
        after_macro=a_draw,
        trigger_move=(4, 8),
        trigger_move_text="B2·C3",
    )
    assert len(emitted_draw) == 1
    assert emitted_draw[0]["event"] == "macro_draw"
    assert emitted_draw[0]["macro"] == 4
    assert emitted_draw[0]["macro_pos"] == "B5"
    assert emitted_draw[0]["winner"] == "D"
    assert emitted_draw[0]["macro_counts"] == {"X": 0, "O": 0, "D": 1}

    events = _read_events(log_file)
    assert [e["event"] for e in events] == ["macro_win", "macro_draw"]
    assert events[0]["trigger_move"] == [0, 2]
    assert events[1]["trigger_move"] == [4, 8]


def test_ai_search_event_logged_by_get_ai_move(log_file):
    g = NormalGame()
    mv = ai.get_ai_move(g, "Random")
    assert mv is not None

    events = _read_events(log_file)
    search_events = [e for e in events if e["event"] == "ai_search"]
    assert len(search_events) == 1
    ev = search_events[0]
    assert ev["source"] == "engine"
    assert ev["engine"] == "Random"
    assert ev["game_type"] == "normal"
    assert ev["side"] == "X"
    assert ev["move"] == mv
    assert isinstance(ev["elapsed_ms"], float)
    assert ev["elapsed_ms"] >= 0.0


@pytest.mark.ui
def test_qt_game_page_emits_game_lifecycle_and_macro_win(log_file, caplog):
    if not rustbridge.available():
        pytest.skip("sba_game native library not built")

    import logging
    from PySide6.QtWidgets import QApplication
    from session.SBA import new_session
    from ui.qt_game import GamePage

    app = QApplication.instance() or QApplication([])
    assert app is not None

    caplog.set_level(logging.INFO, logger="SBA")
    page = GamePage()
    try:
        sess = new_session()
        sess["game_type"] = "ultimate"
        sess["mode"] = "pvp"
        sess["assistant_enabled"] = False
        sess["policy_heat"] = False
        page.start_session(sess)

        # Seed a position one move away from X winning sub-board 0 (A1).
        st = SbaState()
        st.px[0] = (1 << 0) | (1 << 1)
        st.current = 0
        st.active = 0
        page.game = RustUltimateGame.from_sba_state(st)
        sess["game"] = page.game

        page.apply_move((0, 2))
    finally:
        page.stop_timers()
        page.close()

    events = _read_events(log_file)
    names = [e["event"] for e in events]
    assert "game_start" in names
    assert "move" in names
    assert "macro_win" in names
    win_ev = next(e for e in events if e["event"] == "macro_win")
    assert win_ev["source"] == "qt"
    assert win_ev["macro"] == 0
    assert win_ev["macro_pos"] == "B1"
    assert win_ev["winner"] == "X"

    # Also verify live QtUI console log lines (printed in start.bat / terminal)
    console_msgs = [rec.getMessage() for rec in caplog.records if rec.name == "SBA"]
    assert any("Game #1 start:" in m for m in console_msgs)
    assert any("Move #1: X ->" in m for m in console_msgs)
    assert any("Macro win: X claimed B1 on ply 1" in m for m in console_msgs)
