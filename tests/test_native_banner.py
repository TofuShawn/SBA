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
import contextlib
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("TERM", "xterm-256color")

import pytest  # noqa: E402

from az import rustbridge  # noqa: E402
from engines import native as native_lib  # noqa: E402
from session import SBA  # noqa: E402


@pytest.fixture
def broken_native(monkeypatch):
    """Make native_report() report both libraries missing, without touching
    the real DLLs: the loaders are short-circuited, which is what every caller
    actually reads."""
    monkeypatch.setattr(rustbridge, "available", lambda: False)
    monkeypatch.setattr(native_lib, "available", lambda engine=False: False)
    monkeypatch.setattr(rustbridge, "_LIB_PATHS", ("Z:/nope/sba_game.dll",))
    monkeypatch.setattr(native_lib, "_ENGINE_LIB", "Z:/nope/sba_engine.dll")
    monkeypatch.setattr(SBA, "_is_checkout", lambda: True)


@pytest.fixture
def whole_native(monkeypatch):
    monkeypatch.setattr(rustbridge, "available", lambda: True)
    monkeypatch.setattr(native_lib, "available", lambda engine=False: True)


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
    monkeypatch.setattr(native_lib, "available", lambda engine=False: True)
    banner.refresh()
    assert banner.isHidden()


# ---------------------------------------------------------------------------
# Pre-flight: refuse what cannot run, and only that
# ---------------------------------------------------------------------------
#
# Three independent things can be missing, and each gates a different set of
# sessions. The matrix is what these tests pin:
#
#   sba_game   -> Ultimate boards cannot be created at all
#   sba_engine -> every engine beyond Random (D97: Basic, the books and the
#                 Normal tablebase all live in the cdylib now)
#   torch+model-> AlphaZero only
#
# The bug this replaced checked one of them (sba_game, and only on Ultimate),
# so on Normal a Minimax game started and then raised in the AI worker on the
# first move, where Qt only logged it. Every test below therefore asserts on
# which dialog fired AND whether start_session was reached, never on a helper
# being called.


@pytest.fixture
def native(monkeypatch):
    """Control the two libraries independently. Returns a setter."""

    def _set(game=True, engine=True):
        monkeypatch.setattr(rustbridge, "available", lambda: game)
        # bind the value, not the parameter name: `lambda engine=False: engine`
        # would return True for every call because the argument shadows it
        monkeypatch.setattr(native_lib, "available", lambda engine=False, _ok=engine: _ok)

    _set()
    return _set


def _optional_ui_modules():
    """Import UI modules that are installed in this environment (skipping Qt
    when PySide6 is absent so TUI-only tests still run cleanly)."""
    mods = []
    for name in ("ui.qtui", "ui.tui", "ui.tui_tools"):
        with contextlib.suppress(ImportError):
            mods.append(__import__(name, fromlist=["*"]))
    return mods


@pytest.fixture
def az_missing(monkeypatch):
    """AlphaZero unusable; the native layer is whatever the native fixture says."""
    from session import SBA

    report = {
        "missing": ["torch", "az_ultimate.pt"],
        "text": "AlphaZero is not available on this install.\n  torch — absent",
        "summary": "AlphaZero unavailable — torch / az_ultimate.pt.",
    }
    monkeypatch.setattr(SBA, "alphazero_report", lambda game_type: report)
    for mod in _optional_ui_modules():
        monkeypatch.setattr(mod, "alphazero_report", lambda game_type: report, raising=False)
    return report


@pytest.fixture
def az_ok(monkeypatch):
    from session import SBA

    monkeypatch.setattr(SBA, "alphazero_report", lambda game_type: None)
    for mod in _optional_ui_modules():
        monkeypatch.setattr(mod, "alphazero_report", lambda game_type: None, raising=False)


@pytest.fixture
def qt_probe(monkeypatch):
    """A MainWindow whose start path records what happened, without opening
    a real dialog or building a real board."""
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])
    from ui import qtui

    class Probe:
        def __init__(self):
            self.calls = []
            self.win = qtui.MainWindow()
            self.win.game_page.start_session = lambda s: self.calls.append("started")
            monkeypatch.setattr(
                qtui, "_show_native_failure", lambda p, d=None: self.calls.append("native")
            )
            monkeypatch.setattr(
                qtui, "_show_engine_unavailable", lambda p, r: self.calls.append("engine")
            )
            self.win._switch_page = lambda p: None

        def run(self, game_type, mode, ai_x, ai_o, first="human"):
            self.calls.clear()
            self.win.start_game(
                {
                    "game_type": game_type,
                    "mode": mode,
                    "ai_x": ai_x,
                    "ai_o": ai_o,
                    "first_player": first,
                }
            )
            return list(self.calls)

    return Probe()


# -- the board: only sba_game, and only on Ultimate -------------------------


def test_qt_ultimate_needs_sba_game_whatever_the_engines(native, az_ok, qt_probe):
    native(game=False, engine=True)
    assert qt_probe.run("ultimate", "pvc", "Random", "Random") == ["native"]


def test_qt_ultimate_plays_without_sba_engine_when_no_engine_needs_it(native, az_ok, qt_probe):
    """Random vs Random needs no search core, so a missing sba_engine must
    not stop an Ultimate game. The old whole-mode check refused this."""
    native(game=True, engine=False)
    assert qt_probe.run("ultimate", "pvc", "Random", "Random") == ["started"]


# -- the engines: sba_engine, per seat --------------------------------------


@pytest.mark.parametrize("engine", ["Minimax", "Minimax Pro", "Solver", "Basic"])
def test_qt_normal_refuses_an_engine_that_needs_the_native_core(native, az_ok, qt_probe, engine):
    """The reported gap: Normal builds without any native library, so this
    used to start and then raise on the first move. D97 widened the gate to
    every engine but Random — the tablebase and Basic moved into the cdylib."""
    native(game=True, engine=False)
    assert qt_probe.run("normal", "pvc", "Random", engine) == ["engine"]


def test_qt_normal_random_needs_nothing(native, az_ok, qt_probe):
    native(game=True, engine=False)
    assert qt_probe.run("normal", "pvc", "Random", "Random") == ["started"]


@pytest.mark.parametrize("ai_x,ai_o", [("Minimax", "Random"), ("Random", "Minimax")])
def test_qt_cvc_checks_both_seats(native, az_ok, qt_probe, ai_x, ai_o):
    """CvC has two computers; checking only one was a bug I introduced and
    then found by probing. Either seat failing must refuse."""
    native(game=True, engine=False)
    assert qt_probe.run("normal", "cvc", ai_x, ai_o) == ["engine"]


# -- AlphaZero: torch and a checkpoint, per seat ----------------------------


def test_qt_refuses_alphazero_with_the_engine_dialog(az_missing, native, qt_probe):
    """Not the native dialog: both libraries load, so blaming them would send
    the user after the wrong problem."""
    native(game=True, engine=True)
    assert qt_probe.run("ultimate", "pvc", "Minimax", "AlphaZero") == ["engine"]


def test_qt_leaves_alphazero_on_the_human_seat_alone(az_missing, native, qt_probe):
    """PvC with the human on X: the X combo still holds whatever it last had,
    but nothing plays it. Refusing here would block a game that works."""
    native(game=True, engine=True)
    assert qt_probe.run("ultimate", "pvc", "AlphaZero", "Minimax", first="human") == ["started"]


def test_qt_refuses_alphazero_when_the_computer_took_the_first_move(az_missing, native, qt_probe):
    native(game=True, engine=True)
    assert qt_probe.run("ultimate", "pvc", "AlphaZero", "Minimax", first="computer") == ["engine"]


def test_qt_refuses_alphazero_on_either_cvc_seat(az_missing, native, qt_probe):
    native(game=True, engine=True)
    assert qt_probe.run("ultimate", "cvc", "AlphaZero", "Random") == ["engine"]
    assert qt_probe.run("ultimate", "cvc", "Random", "AlphaZero") == ["engine"]


def test_qt_pvp_never_refuses_an_engine(az_missing, native, qt_probe):
    """PvP has no computer seats at all — the combo values are inert."""
    native(game=True, engine=True)
    assert qt_probe.run("ultimate", "pvp", "AlphaZero", "AlphaZero") == ["started"]


def test_qt_working_engine_reaches_the_board(az_ok, native, qt_probe):
    native(game=True, engine=True)
    assert qt_probe.run("ultimate", "pvc", "Minimax", "AlphaZero") == ["started"]


# -- the same matrix in the terminal UI -------------------------------------


def _tui_start(monkeypatch, game_type, mode, ai_o, first="human"):
    """Drive MenuScreen._start_game and report what the app did."""
    pytest.importorskip("textual")
    from textual.widgets import RadioButton, RadioSet, Select

    from ui.tui import SBATUI

    async def _run():
        app = SBATUI()
        async with app.run_test(size=(110, 44)) as pilot:
            await pilot.pause()
            screen = app.screen
            if game_type == "ultimate":
                list(screen.query_one("#rs-type", RadioSet).query(RadioButton))[1].value = True
                await pilot.pause()
            if mode != "pvp":
                idx = 1 if mode == "pvc" else 2
                list(screen.query_one("#rs-mode", RadioSet).query(RadioButton))[idx].value = True
                await pilot.pause()
            if first == "computer":
                list(screen.query_one("#rs-first", RadioSet).query(RadioButton))[1].value = True
                await pilot.pause()
            screen.query_one("#sel-ai-o", Select).value = ai_o
            await pilot.pause()
            screen._start_game()
            await pilot.pause()
            notes = [str(n.message) for n in app._notifications]
            return app.screen.__class__.__name__, notes

    return asyncio.run(_run())


def test_tui_refuses_alphazero_and_stays_on_the_menu(az_missing, native):
    native(game=True, engine=True)
    screen, notes = _tui_start(None, "ultimate", "pvc", "AlphaZero")
    assert screen == "MenuScreen"
    assert any("AlphaZero" in n for n in notes), notes


def test_tui_refuses_a_normal_engine_that_needs_the_c_core(native, az_ok):
    native(game=True, engine=False)
    screen, notes = _tui_start(None, "normal", "pvc", "Minimax")
    assert screen == "MenuScreen"
    assert any("sba_engine" in n for n in notes), notes


def test_tui_still_starts_a_working_combination(az_ok, native):
    native(game=True, engine=True)
    screen, _ = _tui_start(None, "normal", "pvc", "Basic")
    assert screen == "GameScreen"
