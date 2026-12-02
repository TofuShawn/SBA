# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""The persistent native-layer warning in both UIs.

A package missing sba_game/sba_engine looks perfectly healthy until the moment
it is used: the Start-time dialog only fires if someone presses Start, and
Normal mode only fails on the first move. Both menus therefore carry a strip
that names the damage up front. These tests pin the two states (hidden when the
layer is whole, visible with the consequence when it is not) rather than the
exact wording, so the message can be re-tuned without rewriting them.
"""

import asyncio
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("TERM", "xterm-256color")

import pytest  # noqa: E402

from az import rustbridge  # noqa: E402
from engines import cengine  # noqa: E402
from session import SBA  # noqa: E402


@pytest.fixture
def broken_native(monkeypatch):
    """Make native_report() report both libraries missing, without touching
    the real DLLs: the loaders are short-circuited, which is what every caller
    actually reads."""
    monkeypatch.setattr(rustbridge, "available", lambda: False)
    monkeypatch.setattr(cengine, "available", lambda engine=False: False)
    monkeypatch.setattr(rustbridge, "_LIB_PATHS", ("Z:/nope/sba_game.dll",))
    monkeypatch.setattr(cengine, "_ENGINE_LIB", "Z:/nope/sba_engine.dll")
    monkeypatch.setattr(cengine, "_LEGACY_LIB", "Z:/nope/sba_rollout.dll")
    monkeypatch.setattr(SBA, "_is_checkout", lambda: True)


@pytest.fixture
def whole_native(monkeypatch):
    monkeypatch.setattr(rustbridge, "available", lambda: True)
    monkeypatch.setattr(cengine, "available", lambda engine=False: True)


def test_tui_banner_is_hidden_when_the_layer_is_whole(whole_native):
    pytest.importorskip("textual")
    from ui.tui import SBATUI

    async def _run():
        app = SBATUI()
        async with app.run_test(size=(100, 40)) as pilot:
            await pilot.pause()
            banner = app.screen.query_one("#native-banner")
            assert banner.display is False

    asyncio.run(_run())


def test_tui_banner_names_the_consequence_and_opens_the_full_text(broken_native):
    """The strip is only useful if it says what stops working, and pressing
    its key must reach the multi-line diagnosis (where the way out lives)."""
    pytest.importorskip("textual")
    from ui.tui import SBATUI

    async def _run():
        app = SBATUI()
        async with app.run_test(size=(100, 40)) as pilot:
            await pilot.pause()
            banner = app.screen.query_one("#native-banner")
            assert banner.display is True
            text = str(banner.render())
            assert "Ultimate mode" in text
            assert "sba_game" in text

            await pilot.press("n")
            await pilot.pause()
            notes = [str(n.message) for n in app._notifications]
            # the notification carries the full diagnosis, not the summary
            assert any("Looked for:" in n for n in notes), notes

    asyncio.run(_run())


def test_qt_banner_is_hidden_when_the_layer_is_whole(whole_native):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from ui.qtui import MenuPage

    page = MenuPage()
    assert page.native_banner.isHidden()
    page.resize(900, 700)
    assert not page.grab().toImage().isNull()
    assert app is not None


def test_qt_banner_names_the_consequence_and_can_be_rechecked(broken_native, monkeypatch):
    """refresh() must flip the strip back off once the library appears — a user
    who runs `dev.py build` in another window and returns to the menu should
    not have to restart the app to stop being told it is broken."""
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])
    from ui.qtui import MenuPage

    page = MenuPage()
    banner = page.native_banner
    assert not banner.isHidden()
    assert "Ultimate mode" in banner.label.text()
    assert "sba_game" in banner.label.text()

    monkeypatch.setattr(rustbridge, "available", lambda: True)
    monkeypatch.setattr(cengine, "available", lambda engine=False: True)
    banner.refresh()
    assert banner.isHidden()


# ---------------------------------------------------------------------------
# AlphaZero: the engine that needs more than the two native libraries
# ---------------------------------------------------------------------------


@pytest.fixture
def az_missing(monkeypatch):
    """AlphaZero unusable, everything else healthy: no torch, no checkpoint.

    Patching the consumer modules' binding, not session.SBA's, because tui.py
    and qtui.py imported the function by name — patching the definition after
    import leaves the already-bound reference pointing at the real one.
    """
    from session import SBA
    from ui import qtui, tui, tui_tools

    report = {
        "missing": ["torch", "az_ultimate.pt"],
        "text": "AlphaZero is not available on this install.\n  torch — absent",
        "summary": "AlphaZero unavailable — torch / az_ultimate.pt.",
    }
    monkeypatch.setattr(SBA, "alphazero_report", lambda game_type: report)
    for mod in (qtui, tui, tui_tools):
        monkeypatch.setattr(mod, "alphazero_report", lambda game_type: report, raising=False)
    return report


@pytest.fixture
def az_ok(monkeypatch):
    from session import SBA
    from ui import qtui, tui, tui_tools

    monkeypatch.setattr(SBA, "alphazero_report", lambda game_type: None)
    for mod in (qtui, tui, tui_tools):
        monkeypatch.setattr(mod, "alphazero_report", lambda game_type: None, raising=False)


def test_qt_menu_marks_alphazero_when_the_install_cannot_run_it(az_missing):
    """The label, not just the refusal: a user reading the dropdown must see
    the engine is unavailable before they pick it."""
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])
    from ui.qtui import MenuPage

    page = MenuPage()
    page.game_type.setCurrentIndex(1)  # ultimate, the only board that offers it
    labels = [page.ai_o.itemText(i) for i in range(page.ai_o.count())]
    az = [x for x in labels if "AlphaZero" in x]
    assert len(az) == 1, labels
    assert "unavailable" in az[0]
    # the key the session stores is untouched
    keys = [page.ai_o.itemData(i) for i in range(page.ai_o.count())]
    assert "AlphaZero" in keys


def test_qt_menu_leaves_the_label_alone_when_alphazero_can_run(az_ok):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])
    from ui.qtui import MenuPage

    page = MenuPage()
    page.game_type.setCurrentIndex(1)
    labels = [page.ai_o.itemText(i) for i in range(page.ai_o.count())]
    az = [x for x in labels if "AlphaZero" in x][0]
    assert "unavailable" not in az


def test_qt_start_refuses_alphazero_with_its_own_dialog(az_missing, monkeypatch):
    """The refusal must be the ENGINE dialog, not the native one: the two
    libraries load fine here, so telling the user the native layer is broken
    would send them after the wrong problem."""
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])
    from ui import qtui

    calls = []
    monkeypatch.setattr(qtui, "_show_engine_unavailable", lambda p, r: calls.append(("engine", r)))
    monkeypatch.setattr(qtui, "_show_native_failure", lambda p, d=None: calls.append(("native", d)))
    monkeypatch.setattr(qtui, "native_report", lambda: None)  # libraries are fine

    win = qtui.MainWindow()
    started = []
    win.game_page.start_session = lambda s: started.append(s)

    session = {
        "game_type": "ultimate",
        "mode": "pvc",
        "ai_x": "Minimax",
        "ai_o": "AlphaZero",
    }
    win.start_game(session)
    assert [c[0] for c in calls] == ["engine"], calls
    assert started == []  # the board was never built


def test_qt_start_lets_a_working_engine_through(az_ok, monkeypatch):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])
    from ui import qtui

    calls = []
    monkeypatch.setattr(qtui, "_show_engine_unavailable", lambda p, r: calls.append("engine"))
    monkeypatch.setattr(qtui, "_show_native_failure", lambda p, d=None: calls.append("native"))
    monkeypatch.setattr(qtui, "native_report", lambda: None)

    win = qtui.MainWindow()
    started = []
    win.game_page.start_session = lambda s: started.append(s)
    win._switch_page = lambda p: None

    session = {"game_type": "ultimate", "mode": "pvc", "ai_x": "Minimax", "ai_o": "AlphaZero"}
    win.start_game(session)
    assert calls == []
    assert len(started) == 1


def test_tui_menu_marks_alphazero_when_the_install_cannot_run_it(az_missing):
    pytest.importorskip("textual")
    from textual.widgets import RadioButton, RadioSet

    from ui.tui import SBATUI

    async def _run():
        app = SBATUI()
        async with app.run_test(size=(110, 44)) as pilot:
            await pilot.pause()
            screen = app.screen
            type_set = screen.query_one("#rs-type", RadioSet)
            list(type_set.query(RadioButton))[1].value = True
            await pilot.pause()
            sel = screen.query_one("#sel-ai-o")
            labels = [lbl for lbl, val in sel._options if val == "AlphaZero"]
            assert len(labels) == 1
            assert "unavailable" in labels[0]

    asyncio.run(_run())


def test_tui_start_refuses_alphazero_and_stays_on_the_menu(az_missing):
    """The pre-flight has to land before GameScreen is pushed: otherwise the
    raise happens in the AI worker after the board exists, and the user is
    left on a dead board with a log line."""
    pytest.importorskip("textual")
    from textual.widgets import RadioButton, RadioSet, Select

    from ui.tui import SBATUI

    async def _run():
        app = SBATUI()
        async with app.run_test(size=(110, 44)) as pilot:
            await pilot.pause()
            screen = app.screen
            list(screen.query_one("#rs-type", RadioSet).query(RadioButton))[1].value = True
            await pilot.pause()
            list(screen.query_one("#rs-mode", RadioSet).query(RadioButton))[1].value = True
            await pilot.pause()
            screen.query_one("#sel-ai-o", Select).value = "AlphaZero"
            await pilot.pause()
            screen._start_game()
            await pilot.pause()
            assert app.screen.__class__.__name__ == "MenuScreen"
            notes = [str(n.message) for n in app._notifications]
            assert any("AlphaZero" in n for n in notes), notes

    asyncio.run(_run())
