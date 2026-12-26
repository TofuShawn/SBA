# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""Qt desktop keyboard shortcuts (TUI GameScreen/Board parity, D90)."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

pytestmark = pytest.mark.ui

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


def _ring_hits(image, rect, color, tol=110):
    """Pixels in the outer 20% ring of `rect` close to `color` (sum |dRGB|)."""
    r = rect.toRect()
    band = max(2, r.width() // 5)
    hits = 0
    for y in range(r.top(), r.bottom()):
        for x in range(r.left(), r.right()):
            if r.left() + band < x < r.right() - band and r.top() + band < y < r.bottom() - band:
                continue
            p = image.pixelColor(x, y)
            dist = abs(p.red() - color.red()) + abs(p.green() - color.green())
            dist += abs(p.blue() - color.blue())
            if dist <= tol:
                hits += 1
    return hits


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

    # persistent best-move highlight: painted, then cleared by a new position
    w.set_game(NormalGame())
    w.set_cursor(None)
    plain = w.grab().toImage()
    w.set_highlight(4)
    assert w.highlight == 4 and w.grab().toImage() != plain
    w.set_highlight(99)  # off-board value ignored
    assert w.highlight == 4
    w.set_game(NormalGame())
    assert w.highlight is None and w.grab().toImage() == plain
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
    from PySide6.QtGui import QColor

    n, cell, ox, oy = w._grid()
    signal = QColor(qtui.PAL["bar_signal"])
    axis = QColor(qtui.PAL["chart_axis"])
    legal_img = w.grab().toImage()
    legal_rect = w._cell_rect(*w._grid_cell(1), cell, ox, oy)
    assert _ring_hits(legal_img, legal_rect, signal) > 0  # solid signal frame
    assert _ring_hits(legal_img, legal_rect, axis) == 0
    assert w.move_cursor(1, 0) and w.cursor == 4  # onto the occupied centre
    assert w.cursor_move() is None  # Space would refuse this cell
    lit_occupied = w.grab().toImage()
    occ_rect = w._cell_rect(*w._grid_cell(4), cell, ox, oy)
    assert _ring_hits(lit_occupied, occ_rect, axis) > 0  # dashed muted frame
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
        keyset = {"B", "P", "R", "[", "]", "Home", "End", "Esc", "?", "Shift+/", "Space"}
        assert (keyset | {"Left", "Right", "W", "A", "S", "D"}) <= keys
        assert {str(n) for n in range(1, 10)} <= keys
        assert "B" in page.revert_btn.toolTip() and "P" in page.pause_btn.toolTip()
        hint = page.keys_lbl.text()
        assert "↑↓←→ / WASD" in hint and "[ ]" in hint and "Space" in hint and "1-9" in hint
        assert (
            ("reveal/mask all" in hint or "遮罩" in hint) and "Home / End" in hint and "Esc" in hint
        )
        # collapsible legend: collapsed by default; ? / icon button toggle it
        assert page.keys_lbl.isHidden()
        assert page.keys_btn.text() == "" and not page.keys_btn.icon().isNull()
        acc = page.keys_btn.accessibleName().lower()
        assert "keyboard" in acc or "快捷鍵" in acc or "快捷键" in acc
        tip0 = page.keys_btn.toolTip()
        assert (
            "Show keyboard shortcuts" in tip0
            or "顯示鍵盤快捷鍵" in tip0
            or "显示键盘快捷键" in tip0
        )
        _key(page, Qt.Key_Question)
        assert not page.keys_lbl.isHidden()
        tip1 = page.keys_btn.toolTip()
        assert (
            "Hide keyboard shortcuts" in tip1
            or "收起鍵盤快捷鍵" in tip1
            or "收起键盘快捷键" in tip1
        )
        _key(page, Qt.Key_Question)
        assert page.keys_lbl.isHidden()
        page.keys_btn.click()
        _qapp().processEvents()
        assert not page.keys_lbl.isHidden()
        page.keys_btn.click()
        _qapp().processEvents()
        assert page.keys_lbl.isHidden()

        # Esc returns to the menu (back_requested), Home/End jump first/latest
        backs = []
        page.back_requested.connect(lambda: backs.append(True))
        _key(page, Qt.Key_Escape)
        assert backs == [True]
        _key(page, Qt.Key_Home)
        assert page.step_idx == 0
        _key(page, Qt.Key_End)
        assert page.step_idx == 2
        assert page.board.cursor == 1  # newest recorded position's first legal cell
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
        assert "此格已有棋子" in page.status_text.text()  # refusal reason flashes
        _key(page, Qt.Key_S)
        assert page.board.cursor == 7
        _key(page, Qt.Key_Space)
        assert page.step_idx == 3 and s["moves"] == [0, 4, 7]
        assert "此格已有棋子" not in page.status_text.text()  # flash cleared by move
    finally:
        page.close()
        page.deleteLater()
        _qapp().processEvents()


def test_digit_keys_move_cursor_and_persist_best_move_highlight(monkeypatch):
    page, s = _page(monkeypatch, moves=(0, 4))
    try:
        page.render_analysis(
            [
                {"move": 1, "pct": 1.0, "reason": "win"},
                {"move": 2, "pct": 0.0, "reason": "block"},
            ],
            (0.7, 0.1, 0.2),
        )
        _key(page, Qt.Key_1)
        assert page.board.cursor == 1 and page.board.highlight == 1
        assert page.analysis_list.currentRow() == 0
        _key(page, Qt.Key_2)
        assert page.board.cursor == 2 and page.board.highlight == 2
        assert page.analysis_list.currentRow() == 1
        _key(page, Qt.Key_9)  # no 9th suggestion: no cursor/highlight change
        assert page.board.cursor == 2 and page.board.highlight == 2

        # Space plays the highlighted best move directly, and the highlight
        # lasts until that next move
        _key(page, Qt.Key_Space)
        assert page.step_idx == 3 and s["moves"] == [0, 4, 2]
        assert page.board.highlight is None

        # mouse click on a suggestion highlights persistently without moving
        page.analysis_list.clear()
        from PySide6.QtWidgets import QListWidgetItem

        item = QListWidgetItem("B2 (1,3)")
        item.setData(Qt.UserRole, 5)
        page.analysis_list.addItem(item)
        before = page.board.cursor
        page.on_analysis_clicked(item)
        assert page.board.highlight == 5 and page.board.cursor == before
        page.go_to_step(2)  # a history step clears the highlight too
        assert page.board.highlight is None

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


def test_space_refusal_reasons_for_chunk_routing_and_closed_chunks(monkeypatch):
    """Ultimate cursor outside the routed chunk / inside a sealed chunk:
    Space refuses with the specific reason in the status line."""
    _qapp()
    from session.SBA import new_session
    from ui import qtui

    monkeypatch.setattr(qtui, "rewind_continue", lambda: "replay")
    page = qtui.GamePage()
    page.resize(1000, 700)
    page.show()
    _qapp().processEvents()
    s = new_session()
    s["game_type"] = "ultimate"
    s["mode"] = "pvp"
    s["first_player"] = "human"
    s["assistant_enabled"] = False
    s["clock"] = None
    page.start_session(s)
    try:
        # X wins macro B1 (cells 3,4,5) in five plies; O is routed to B6
        for mv in ((0, 3), (3, 0), (0, 4), (4, 0), (0, 5)):
            page.apply_move(mv)
        assert page.game.macro[0] == "X" and page.game.active_macro == 5
        page.board.set_cursor((1, 0))  # empty cell, but wrong chunk
        _key(page, Qt.Key_Space)
        assert page.step_idx == 5
        assert "需下在 B6 小盤" in page.status_text.text()
        assert page._status_flash_timer.isActive()
        page.board.set_cursor((0, 0))  # empty cell inside the sealed B1 chunk
        _key(page, Qt.Key_Space)
        assert "B1 小盤已封存" in page.status_text.text()
        # a legal cell in the routed chunk clears the flash and plays
        page.board.set_cursor((5, 0))
        _key(page, Qt.Key_Space)
        assert page.step_idx == 6
        assert "小盤" not in page.status_text.text()
    finally:
        page.close()
        page.deleteLater()
        _qapp().processEvents()


def test_game_command_buttons_are_bilingual(monkeypatch):
    """The command-bar actions localize cleanly via i18n t() (New Game / Play Again / Menu)."""
    from session.SBA import t

    page, _s = _page(monkeypatch, moves=(0, 4))
    try:
        for btn, en, zh in (
            (page.new_btn, "New Game", "新遊戲"),
            (page.play_again_btn, "Play Again", "再玩一次"),
            (page.back_btn, "Menu", "選單"),
        ):
            assert t(en, zh) in btn.text()
    finally:
        page.close()
        page.deleteLater()
        _qapp().processEvents()


def test_settings_labels_are_bilingual_and_controls_aligned(monkeypatch):
    """Settings uses localized i18n labels, repeats no dynamic engine string,
    and lays the interface combos out on one grid."""
    _qapp()
    from session.SBA import t
    import ui.qt_pages as qt_pages

    monkeypatch.setattr(
        qt_pages, "alphazero_model_label", lambda gt="ultimate": "128ch×5 · b5289b4b"
    )
    monkeypatch.setattr(
        qt_pages, "alphazero_engine_label", lambda gt="ultimate": "Vulkan · RX 7900"
    )
    monkeypatch.setattr(qt_pages, "alphazero_runtime", lambda gt="ultimate": {"backend": "vulkan"})
    monkeypatch.setattr(qt_pages, "_NN_MEASURED", None)

    model_line = qt_pages._az_model_status_text()
    assert model_line.count("128ch×5") == 1 and model_line.count("Vulkan · RX 7900") == 1
    assert t("AlphaZero model", "AlphaZero 模型") in model_line

    page = qt_pages.SettingsPage()
    page.resize(1100, 820)
    page.show()
    _qapp().processEvents()
    try:
        assert page.nn_engine_label.text().count("Vulkan · RX 7900") == 1
        assert "Vulkan · RX 7900" in page.nn_engine_label.text()
        assert page.nn_measured_label.text().startswith(f"{t('Measured', '量測值')}:")

        labels = [lab.text() for lab in page.findChildren(qt_pages.QLabel)]
        assert any(t("Curated opening plies", "策展開局手") in text for text in labels)
        assert any(
            t("take effect from the next move or analysis", "下一步落子或分析即生效") in text
            for text in labels
        )
        assert any(
            ("Advanced parameters" in text or "進階參數" in text) and "uct_c" in text
            for text in labels
        )
        assert any(t("Interface & play", "介面與對局") in text for text in labels)

        # engine identity has one line only: the model line in the inference
        # card drops the engine suffix that `nn_engine_label` already prints
        assert "128ch×5 · b5289b4b" in page.az_model_label.text()
        assert "Vulkan · RX 7900" not in page.az_model_label.text()

        def _card(widget):
            node = widget
            while node is not None and node.objectName() != "card":
                node = node.parentWidget()
            return node

        assert _card(page.az_model_label) is _card(page.nn_engine_label)
        assert _card(page.az_model_label) is not _card(page.theme_combo)

        # the retired engine-family master switches are gone from Settings
        assert "c_mcts" not in page._checks and "c_minimax" not in page._checks
        assert "c_mcts" not in page.KEY_LABELS and "c_minimax" not in page.KEY_LABELS
        assert "ENGINE FAMILIES" not in page._cards

        # each switch/spin sits in the card whose behaviour it actually changes
        groups = {
            "MCTS SEARCH": (
                "rollout_heuristic",
                "c_rollout_pattern",
                "tree_reuse",
                "dynamic_uct",
                "symmetry",
                "multithreaded",
                "experimental_engines",
            ),
            "MINIMAX PRO": (
                "micro_tablebase",
                "use_lmr",
                "use_killers",
                "use_aspiration",
                "use_eval_ordering",
            ),
            "OPENING BOOK": ("opening_book",),
            "AI ASSISTANT": (),
        }
        assert tuple(page._cards) == tuple(groups)
        for deck, keys in groups.items():
            card = page._cards[deck]
            for key in keys:
                assert card.isAncestorOf(page._checks[key]), (deck, key)
        assert page._cards["MCTS SEARCH"].isAncestorOf(page.workers_spin)
        assert page._cards["MINIMAX PRO"].isAncestorOf(page.pro_time_spin)
        assert page._cards["AI ASSISTANT"].isAncestorOf(page.assistant_sims_spin)
        assert not page._cards["MCTS SEARCH"].isAncestorOf(page.assistant_sims_spin)
        assert page._cards["MINIMAX PRO"].isAncestorOf(page._checks["micro_tablebase"])
        assert not page._cards["MINIMAX PRO"].isAncestorOf(page._checks["symmetry"])

        combos = (page.theme_combo, page.chart_dir_combo, page.rewind_combo)
        xs = {c.mapTo(page, c.rect().topLeft()).x() for c in combos}
        widths = {c.width() for c in combos}
        assert len(xs) == 1, xs
        assert len(widths) == 1 and max(widths) <= 520, widths
        # content sits inside a page gutter, not flush against the window edge
        assert page.theme_combo.mapTo(page, page.theme_combo.rect().topLeft()).x() > 240
        assert page.workers_spin.mapTo(page, page.workers_spin.rect().topLeft()).x() > 20
    finally:
        page.close()
        page.deleteLater()
        _qapp().processEvents()


def test_dark_sheet_styles_settings_controls_and_icons_exist():
    """DARK carries the same settings-widget coverage as IKB: spin boxes,
    combo chevrons and scroll areas, with every referenced asset on disk."""
    import os
    import re

    from ui import qtui

    qss = qtui._load_qss("DARK")
    for selector in (
        "QSpinBox {",
        "QSpinBox:focus",
        "QSpinBox:disabled",
        "QSpinBox::up-button",
        "QSpinBox::down-button",
        "QSpinBox::up-arrow",
        "QSpinBox::down-arrow",
        "QComboBox::down-arrow",
        "QScrollArea {",
        "qt_scrollarea_viewport",
    ):
        assert selector in qss, selector
    urls = re.findall(r"url\(([^)]+)\)", qss)
    assert urls and all(os.path.isfile(url) for url in urls)


def test_utility_icon_glyphs_paint_distinct_shapes():
    """The icon-only utility buttons draw real glyphs, each kind differs:
    eye / eye-off (reveal), keyboard (shortcuts), replay / search (rewind)."""
    _qapp()
    from PySide6.QtGui import QColor

    from ui import qtui

    def shape(kind):
        img = qtui._media_icon(kind, "#FFFA00").pixmap(20, 20).toImage()
        return [
            img.pixelColor(x, y).alpha()
            for y in range(img.height())
            for x in range(img.width())
            if img.pixelColor(x, y).alpha() > 24
        ]

    kinds = ("eye", "eye_off", "keys", "replay", "search")
    shapes = {kind: shape(kind) for kind in kinds}
    for kind, pixels in shapes.items():
        assert len(pixels) > 15, kind  # a real glyph, not an empty pixmap
    assert len({tuple(v) for v in shapes.values()}) == len(kinds)
    img = qtui._media_icon("keys", qtui.PAL["icon_ink"]).pixmap(20, 20).toImage()
    ink = QColor(qtui.PAL["icon_ink"])
    assert any(
        img.pixelColor(x, y).alpha() > 128
        and img.pixelColor(x, y).red() == ink.red()
        and img.pixelColor(x, y).green() == ink.green()
        for y in range(20)
        for x in range(20)
    )
