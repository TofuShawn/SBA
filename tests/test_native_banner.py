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
