# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""Game page, its analysis/AI workers and the frosted win-rate chart.

Split out of ui.qtui (H2). All theme-dependent reads go through the live
``qtui`` module (D47), so rebinding ``qtui.PAL`` or monkeypatching
``qtui.anim_enabled`` takes effect here immediately.
"""

import functools
import time

from PySide6.QtCore import (
    QEasingCurve,
    QPoint,
    QRect,
    Qt,
    QThread,
    QTimer,
    QVariantAnimation,
    Signal,
)
from PySide6.QtGui import QBrush, QColor, QKeySequence, QPainter, QPen, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QSlider,
    QVBoxLayout,
    QWidget,
)

import eventlog
from az import rustinfer
from az.rustbridge import RustUltimateGame
from core.game import O, X, NormalGame, apply_move
from engines.ai import analyze_position, az_policy_priors, cfg_engine, get_ai_move, move_text
from session.SBA import (
    REASON_TEXT,
    alphazero_engine_label,
    alphazero_model_label,
    current_side_type,
    history_point,
    is_ai_turn,
    log,
    replay_to,
    side_label,
    side_types,
    t,
)
from ui import qtui
from ui.qt_board import BoardWidget
from ui.qt_chart import Chart, ChartView, LineSeries, ScatterSeries, ValueAxis
from ui.qt_widgets import ChamferButton, EndfieldPage


def _thinking_done_text(trace, elapsed):
    """Post-move status line. AlphaZero names the engine that actually ran
    its network plus the measured wall time (the native worker's latency is
    the point); every other engine keeps the short 'engine done · Xs' form."""
    engine = trace.get("engine", "AI")
    if engine == "AlphaZero":
        parts = ["AlphaZero"]
        backend = alphazero_engine_label("ultimate")
        if backend:
            parts.append(backend)
        sims = trace.get("budget")
        if sims:
            parts.append(f"{sims} sims")
        parts.append(f"{elapsed:.2f} s")
        return " · ".join(parts)
    return f"{engine} {t('done ·', '完成 ·')} {elapsed:.1f}s"


def _format_analysis_reason(it):
    """Format an assistant move's reason; translate AlphaZero visit counts
    instead of showing terse `AZ 312v` strings."""
    visits = it.get("visits")
    if visits is not None:
        return t(f"AZ ({visits} sims)", f"AZ（{visits} 次模擬）")
    reason_code = it["reason"]
    if reason_code.startswith("AZ ") and reason_code.endswith("v"):
        num = reason_code[3:-1].strip()
        if num.isdigit():
            return t(f"AZ ({num} sims)", f"AZ（{num} 次模擬）")
    reason_en, reason_zh = REASON_TEXT.get(reason_code, (reason_code, reason_code))
    return t(reason_en, reason_zh)


def _log_macro_console(macro_events):
    """Mirror sub-board win/draw events to the live QtUI console logger."""
    for ev in macro_events:
        mc = ev["macro_counts"]
        tally = f"[X:{mc['X']} O:{mc['O']} D:{mc['D']}]"
        if ev["event"] == "macro_win":
            log.info(
                "Macro win: %s claimed %s on ply %d via %s %s",
                ev["winner"],
                ev["macro_pos"],
                ev["ply"],
                ev["trigger_move_text"],
                tally,
            )
        else:
            log.info(
                "Macro draw: %s drawn on ply %d via %s %s",
                ev["macro_pos"],
                ev["ply"],
                ev["trigger_move_text"],
                tally,
            )


def _log_ai_search_console(trace, move, elapsed):
    """Mirror AI move search latency and engine metadata to the QtUI console."""
    trace = trace or {}
    engine = trace.get("engine", "AI")
    backend = rustinfer.active_backend() if engine == "AlphaZero" else None
    eng_label = f"{engine} ({backend})" if backend else engine
    details = []
    if trace.get("budget"):
        details.append(
            f"sims={trace['budget']}" if engine == "AlphaZero" else f"budget={trace['budget']}"
        )
    if trace.get("note"):
        details.append(str(trace["note"]))
    suffix = f" ({', '.join(details)})" if details else ""
    log.info(
        "AI search: %s -> %s in %.1f ms%s",
        eng_label,
        move_text(move) if move is not None else "-",
        elapsed * 1e3,
        suffix,
    )


class AIWorker(QThread):
    move_ready = Signal(object)
    move_failed = Signal(str)
    progress = Signal(dict)

    def __init__(self, game, ai_type, budget, depth, parent=None, trace=None):
        super().__init__(parent)
        self.game = game
        self.ai_type = ai_type
        self.budget = budget
        self.depth = depth
        self.trace = trace

    def run(self):
        try:
            move = get_ai_move(
                self.game,
                self.ai_type,
                self.budget,
                self.depth,
                on_progress=self.progress.emit,
                trace=self.trace,
            )
            self.move_ready.emit(move)
        except Exception as e:  # noqa: BLE001 - report any engine failure to the UI
            self.move_failed.emit(str(e))


class AnalysisWorker(QThread):
    result_ready = Signal(object, object)
    heat_ready = Signal(object)

    def __init__(self, game, budget, parent=None, policy_heat=False):
        super().__init__(parent)
        self.game = game
        self.budget = budget
        self.policy_heat = policy_heat

    def run(self):
        heat = None
        try:
            items, rates = analyze_position(self.game, self.budget)
            self.result_ready.emit(items, rates)
        except Exception as e:  # noqa: BLE001
            log.error("Analysis failed: %s", e)
            eventlog.log_error("qt", category="analysis", message=str(e))
            self.result_ready.emit([], (0.5, 0.0, 0.5))
        # the policy heat is a separate single net forward (no search);
        # it never fails the analysis — a missing model or an engine error
        # just means "no heat".
        if self.policy_heat:
            t0 = time.perf_counter()
            try:
                heat = az_policy_priors(self.game)
                if heat is not None:
                    backend = rustinfer.active_backend() or "native"
                    log.info(
                        "Infer priors (%s): %.2f ms", backend, (time.perf_counter() - t0) * 1e3
                    )
            except Exception as e:  # noqa: BLE001
                log.error("Policy heat failed: %s", e)
                eventlog.log_error("qt", category="policy_heat", message=str(e))
                heat = None
        self.heat_ready.emit(heat)


class FrostedChartView(ChartView):
    """Win-rate chart backed by a heavily blurred slice of the page backdrop."""

    def _page(self):
        w = self.parentWidget()
        while w is not None:
            if isinstance(w, EndfieldPage):
                return w
            w = w.parentWidget()
        return None

    def drawBackground(self, painter, rect):
        painter.save()
        painter.resetTransform()
        vw, vh = self.viewport().width(), self.viewport().height()
        if vw > 0 and vh > 0:
            page = self._page()
            frosted = page.frosted_backdrop() if page is not None else None
            if frosted is not None:
                origin = self.viewport().mapTo(page, QPoint(0, 0))
                painter.drawPixmap(
                    QRect(0, 0, vw, vh),
                    frosted,
                    QRect(origin.x(), origin.y(), vw, vh),
                )
            tint = QColor(qtui.PAL["chart_base"])
            gallery = QColor(qtui.PAL["page_rule"]).alpha() > 0
            tint.setAlpha(185 if gallery or not qtui.PAL.get("backdrops", True) else 155)
            painter.fillRect(0, 0, vw, vh, tint)
            painter.setRenderHint(QPainter.Antialiasing, False)
            painter.setPen(QPen(QColor(qtui.PAL["chart_grid"]), 1))
            painter.setBrush(Qt.NoBrush)
            painter.drawRect(0, 0, vw - 1, vh - 1)
            if gallery:
                painter.fillRect(0, 0, vw, 2, QColor(qtui.PAL["active_outline"]))
        painter.restore()


class GamePage(EndfieldPage):
    back_requested = Signal()
    BACKDROP = "static/backgrounds/topography-dark.svg"
    IKB_BACKDROP = "static/backgrounds/topography-ikb.svg"

    def __init__(self):
        super().__init__()
        self.setObjectName("pageGame")
        self.session = None
        self.game = None
        self.busy = False
        self.gen = 0
        self.game_id = 0
        self.analysis_busy = False
        self.analysis_pending = False
        self.workers = []
        self.step_idx = 0
        self.cvc_timer = QTimer(self)
        self.cvc_timer.timeout.connect(self.cvc_tick)
        self._bar_pos = (1.0, 0.0)  # last drawn X/O split
        self._bar_anim = QVariantAnimation(self)
        self._bar_anim.setDuration(250)
        self._bar_anim.setEasingCurve(QEasingCurve.OutCubic)
        self._bar_anim.valueChanged.connect(self._on_bar_anim)
        # Go-style clocks (main time + byo-yomi periods), per side
        self.clock = None  # {'X': {...}, 'O': {...}} when enabled
        self._time_loss = None  # side that lost on time
        self._clock_tick_t = None  # monotonic reference for the last tick
        self._clock_timer = QTimer(self)
        self._clock_timer.timeout.connect(self._clock_tick)
        self.pvc_timer = QTimer(self)
        self.pvc_timer.setSingleShot(True)
        self.pvc_timer.timeout.connect(self.run_ai)
        self._pause_icon = "pause"  # the glyph apply_theme bakes into pause_btn
        self._shortcuts = []
        self._status_flash_text = None
        self._status_flash_timer = QTimer(self)
        self._status_flash_timer.setSingleShot(True)
        self._status_flash_timer.timeout.connect(self._clear_status_flash)
        self.keys_expanded = False
        self.setFocusPolicy(Qt.StrongFocus)  # keyboard shortcuts need page focus
        self._build_ui()

    def _build_ui(self):
        """Orchestrator only — each region is one `_build_*` helper so a UI
        tweak navigates ~60 lines, not 300. Widget creation and signal
        wiring happen in exactly the same order as the monolith did."""
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(qtui.make_stripe())  # tri-colour strip: top edge of the page
        root.addWidget(self._build_command_bar())
        self.hist_chart_view = self._build_hist_chart()
        root.addLayout(self._build_body(), 1)
        root.addWidget(self._build_footer())
        self._install_shortcuts()
        self.apply_theme()

    def showEvent(self, event):
        super().showEvent(event)
        self.setFocus(Qt.OtherFocusReason)  # let the page shortcuts work on entry

    # -- keyboard shortcuts (TUI parity, D90) -------------------------------

    def _install_shortcuts(self):
        """Same keys as the TUI GameScreen/Board: b revert, p CvC pause,
        [ ] step history, Home/End first/latest step, 1-9 move the cursor to a
        best move and highlight it, arrow keys / WASD move the board cursor,
        Space plays it, ? toggles the key panel, Esc returns to the menu.
        WidgetWithChildrenShortcut fires wherever focus sits inside this page,
        so lists/buttons cannot swallow them."""
        board = self.board
        cursor_keys = (
            ("W", lambda: board.move_cursor(-1, 0)),
            ("S", lambda: board.move_cursor(1, 0)),
            ("A", lambda: board.move_cursor(0, -1)),
            ("D", lambda: board.move_cursor(0, 1)),
            ("Up", lambda: board.move_cursor(-1, 0)),
            ("Down", lambda: board.move_cursor(1, 0)),
            ("Left", lambda: board.move_cursor(0, -1)),
            ("Right", lambda: board.move_cursor(0, 1)),
        )
        bindings = [
            ("B", self.on_revert_clicked),
            ("P", self.on_pause_shortcut),
            ("R", self.on_reveal_all_clicked),
            ("[", lambda: self._hist_step(-1)),
            ("]", lambda: self._hist_step(1)),
            ("Home", self._hist_home),
            ("End", self._hist_end),
            ("Space", self.on_play_cursor),
            ("?", self.toggle_keys_panel),
            ("Shift+/", self.toggle_keys_panel),
            ("Esc", self.back_requested.emit),
            *cursor_keys,
        ] + [(str(n), functools.partial(self.on_best_move_shortcut, n)) for n in range(1, 10)]
        seen = set()
        for key, slot in bindings:
            seq = QKeySequence(key)
            if seq.toString() in seen:
                continue
            seen.add(seq.toString())
            shortcut = QShortcut(seq, self)
            shortcut.setContext(Qt.WidgetWithChildrenShortcut)
            shortcut.activated.connect(slot)
            self._shortcuts.append(shortcut)

    def _keys_hint(self):
        """Full shortcut legend (rich text: keys in the accent); shown when
        the collapsible keys panel is expanded."""
        accent = qtui.PAL["active_outline"]

        def key(label):
            return f'<span style="color:{accent}; font-weight:700;">{label}</span>'

        parts = (
            (key("B"), t("revert", "回退")),
            (key("P"), t("pause (CvC)", "暫停（電腦對戰）")),
            (key("R"), t("reveal/mask all", "翻開／遮罩全部")),
            (key("[ ]"), t("history", "歷史")),
            (key("Home / End"), t("first / latest", "開局／最新")),
            (key("↑↓←→ / WASD"), t("cursor", "游標")),
            (key("Space"), t("play", "落子")),
            (key("1-9"), t("best move + cursor", "最佳步＋游標")),
            (key("?"), t("this panel", "本面板")),
            (key("Esc"), t("menu", "選單")),
        )
        return " · ".join(f"{k} {label}" for k, label in parts)

    def _update_keys_btn(self):
        """Icon-only shortcut panel toggle: keyboard glyph, accent ink while
        the panel is open."""
        btn = getattr(self, "keys_btn", None)
        if btn is None:
            return
        accent = qtui.PAL["btn_signal"] if self.keys_expanded else qtui.PAL["btn_text_ghost"]
        btn.setIcon(qtui._media_icon("keys", accent))
        btn.setText("")
        name = t("Keyboard shortcuts", "鍵盤快捷鍵")
        action = (
            t("Hide keyboard shortcuts", "收起鍵盤快捷鍵")
            if self.keys_expanded
            else t("Show keyboard shortcuts", "顯示鍵盤快捷鍵")
        )
        btn.setAccessibleName(name)
        btn.setToolTip(action + " (?)")

    def toggle_keys_panel(self):
        """? or the button: expand/collapse the full shortcut legend."""
        self.keys_expanded = not self.keys_expanded
        self.keys_lbl.setVisible(self.keys_expanded)
        self._update_keys_btn()

    def _hist_home(self):
        """Home: jump to the opening position."""
        if self.session is not None and self.game is not None:
            self.go_to_step(0)

    def _hist_end(self):
        """End: jump to the newest recorded step."""
        if self.session is not None and self.game is not None:
            self.go_to_step(len(self.session.get("moves", [])))

    def on_pause_shortcut(self):
        """P: pause/resume CvC or resume a rewound PvC AI turn (TUI parity)."""
        if self.session is not None and self.session.get("mode") in ("cvc", "pvc"):
            self.on_pause_clicked()

    def _hist_step(self, delta):
        """One-ply history step for [ ] / ← → (TUI action_hist parity)."""
        s = self.session
        if s is None or self.game is None:
            return
        target = self.step_idx + delta
        if target < 0:
            return
        if target > len(s.get("moves", [])):
            if s.get("mode") == "cvc" and not self.game.is_over():
                self.run_ai()
            return
        self.go_to_step(target)

    def on_reveal_all_clicked(self):
        """Reveal all sealed chunks, or mask them all when all are open."""
        self.board.toggle_all_reveals()

    def _sync_reveal_btn(self):
        """The reveal-all button only exists while sealed chunks do; its
        icon flips between an open eye (reveal) and a slashed eye (mask)."""
        btn = getattr(self, "reveal_all_btn", None)
        if btn is None:
            return
        sealed = self.board.sealed_macros()
        btn.setVisible(bool(sealed))
        if sealed:
            all_open = sealed.issubset(self.board.revealed_macros())
            action = (
                t("Mask all sealed chunks", "遮罩所有已封存小盤")
                if all_open
                else t("Reveal all sealed chunks", "翻開所有已封存小盤")
            )
            btn.setIcon(
                qtui._media_icon(
                    "eye_off" if all_open else "eye",
                    qtui.PAL["btn_signal"] if all_open else qtui.PAL["btn_text_ghost"],
                )
            )
            btn.setToolTip(action + " (R)")
            btn.setAccessibleName(action)

    def _drop_status_flash(self):
        """Cancel any in-flight Space-refusal flash (position changed)."""
        self._status_flash_timer.stop()
        self._status_flash_text = None
        if getattr(self, "status_text", None) is not None:
            self.status_text.setStyleSheet("")

    def _clear_status_flash(self):
        self._drop_status_flash()
        if self.game is not None:
            self.refresh()

    def _flash_status(self, message):
        """Show a refusal reason in the status line for ~1.6s (accent ink)."""
        self._status_flash_text = message
        self.status_text.setText(message)
        self.status_text.setStyleSheet(f"color: {qtui.PAL['active_outline']}; font-weight: 700;")
        self._status_flash_timer.start(1600)

    def _play_refusal_reason(self):
        """Why Space would be refused at the cursor cell (None when playable)."""
        game = self.game
        cursor = self.board.cursor
        if self._time_loss or game.is_over():
            return t("Game over", "對局已結束")
        if self.busy or is_ai_turn(self.session):
            return t("Wait for the AI", "輪到 AI 思考")
        if cursor is None:
            return t("No cursor", "沒有游標")
        if isinstance(game, RustUltimateGame):
            m, i = cursor
            if not game.macro_open(m):
                return t(f"Chunk B{m + 1} is closed", f"B{m + 1} 小盤已封存")
            active = game.active_macro
            if active is not None and m != active:
                return t(f"Play in chunk B{active + 1}", f"需下在 B{active + 1} 小盤")
            if game.micro[m][i] in (X, O):
                return t("That cell is occupied", "此格已有棋子")
        elif game.board[cursor] in (X, O):
            return t("That cell is occupied", "此格已有棋子")
        return t("That cell is not playable", "此格不可落子")

    def on_play_cursor(self):
        """Space: play the cell under the board's keyboard cursor, or flash
        why that cell is refused (occupied / wrong chunk / closed chunk)."""
        move = self.board.cursor_move()
        if move is not None:
            self.on_cell_click(move)
            return
        reason = self._play_refusal_reason()
        if reason:
            self._flash_status(reason)

    def on_best_move_shortcut(self, n):
        """1-9: move the cursor onto the nth best move and highlight it
        persistently until the next move (TUI reason_move parity)."""
        lst = self.analysis_list
        if not (1 <= n <= lst.count()):
            return
        item = lst.item(n - 1)
        if item is None or item.data(Qt.UserRole) is None:
            return
        lst.setCurrentRow(n - 1)
        move = item.data(Qt.UserRole)
        if self.board._valid_cell(move):
            self.board.set_cursor(move)
        self.on_analysis_clicked(item)

    def _reset_board_cursor(self):
        """Keyboard cursor follows the position: the next recorded move when
        rewound (so revert then Space replays it), else the first legal cell;
        cleared on the AI's turn, after a timeout or once the game is over."""
        s = self.session
        board = self.board
        if (
            s is None
            or self.game is None
            or self.game.is_over()
            or self._time_loss
            or is_ai_turn(s)
        ):
            board.set_cursor(None)
            return
        moves = s.get("moves", [])
        prefer = moves[self.step_idx] if self.step_idx < len(moves) else None
        board.reset_cursor(prefer)

    def apply_theme(self):
        """Resolve every color this page hands to Qt outside paintEvent —
        inline stylesheets, chart pens, icons — from the current qtui.PAL.
        set_theme calls it after the rebind, so an open game page follows
        a switch; what paints itself reads qtui.PAL at paint time and needs
        nothing here."""
        self.brand_wm.setStyleSheet(f"color: {qtui.PAL['bar_ink']};")
        self.byo_tag.setStyleSheet(self._tag_sheet())
        for bar, key in ((self.bar_x, "x"), (self.bar_d, "macro_line"), (self.bar_o, "o")):
            bar.setStyleSheet(f"background: {qtui.PAL[key]};")
        self._apply_chart_theme()
        self._update_transport_icons()
        self.keys_lbl.setText(self._keys_hint())
        self._update_keys_btn()
        self.apply_rewind_continue()
        self._sync_reveal_btn()
        if self.game is not None:
            self.refresh()  # re-colors the status mark
            self._update_clock_chips()

    def apply_chart_direction(self):
        """Re-read [session] chart_direction (Settings combo applies live)."""
        self.hist_x_series.setDirectionMode(qtui.chart_direction())

    @staticmethod
    def _tag_sheet():
        return (
            f"background: {qtui.PAL['badge_bg']}; color: {qtui.PAL['badge_ink']};"
            " padding: 3px 8px;font-weight: 700;"
        )

    @staticmethod
    def _mark_sheet(player):
        """The 20px side glyph beside the status text, in that side's
        text-weight color (x_ink / o_ink: the board strokes are too pale
        for a glyph on IKB's white paper)."""
        return (
            f"color: {qtui.PAL['x_ink'] if player == X else qtui.PAL['o_ink']};"
            " font-size: 20px; font-weight: 700;"
        )

    def _build_command_bar(self):
        """the command bar — brand block, transport, step field, dual clock,
        actions (charcoal in Endfield, Klein blue in IKB: QSS commandBar).
        Replaces the old header row + control bar + clock chip row
        (reference: audio-terminal nav)."""
        bar = QFrame()
        bar.setObjectName("commandBar")
        bar.setFixedHeight(64)
        top = QHBoxLayout(bar)
        top.setContentsMargins(14, 8, 14, 8)
        top.setSpacing(10)
        brand = QVBoxLayout()
        brand.setSpacing(1)
        self.brand_wm = QLabel("UTTT")
        self.brand_wm.setFont(qtui._display_font(19))
        brand.addWidget(self.brand_wm)
        brand.addWidget(qtui.deck_label("終極井字棋 // ULTIMATE", size=10))
        top.addLayout(brand)
        top.addSpacing(14)

        self.revert_btn = ChamferButton()
        self.revert_btn.setToolTip(t("Revert", "回退") + " (B)")
        self.revert_btn.setFixedSize(40, 34)
        self.revert_btn.clicked.connect(self.on_revert_clicked)
        top.addWidget(self.revert_btn)
        self.pause_btn = ChamferButton()
        self.pause_btn.setToolTip(t("Pause", "暫停") + " (P)")
        self.pause_btn.setFixedSize(40, 34)
        self.pause_btn.clicked.connect(self.on_pause_clicked)
        top.addWidget(self.pause_btn)
        self.next_btn = ChamferButton()
        self.next_btn.setToolTip(t("Next Step", "下一步") + " (])")
        self.next_btn.setFixedSize(40, 34)
        self.next_btn.clicked.connect(self.on_step_clicked)
        top.addWidget(self.next_btn)
        top.addStretch(1)

        self.step_lbl = qtui.deck_label("STEP 00/00", size=12)
        top.addWidget(self.step_lbl)
        top.addSpacing(8)
        self.clock_lbl = QLabel("")
        cf = qtui._mono_font(15)
        self.clock_lbl.setFont(cf)
        self.clock_lbl.hide()
        top.addWidget(self.clock_lbl)
        self.byo_tag = QLabel("")
        self.byo_tag.setStyleSheet(self._tag_sheet())
        self.byo_tag.hide()
        top.addWidget(self.byo_tag)
        top.addSpacing(8)

        self.new_btn = ChamferButton(t("New Game", "新遊戲"))
        self.new_btn.clicked.connect(self.new_game)
        top.addWidget(self.new_btn)
        self.play_again_btn = ChamferButton(t("Play Again", "再玩一次"), kind="primary")
        self.play_again_btn.clicked.connect(self.new_game)
        self.play_again_btn.setVisible(False)
        top.addWidget(self.play_again_btn)
        self.back_btn = ChamferButton(t("Menu", "選單"), kind="ghost")
        self.back_btn.setToolTip(t("Menu", "選單") + " (Esc)")
        self.back_btn.clicked.connect(self.back_requested.emit)
        top.addWidget(self.back_btn)
        return bar

    def _build_hist_chart(self):
        """Win-rate chart (lives under the board, so the right panel spans
        the full window height); single X-win-rate line with a 50% reference."""
        self.hist_chart = Chart()
        self.hist_chart.setAnimationOptions(Chart.NoAnimation)
        self.hist_chart.legend().setVisible(False)  # the deck label carries it
        # end-of-game full-curve fit state (animated axis rescale)
        self._chart_fit = False
        self._chart_anim = QVariantAnimation(self)
        self._chart_anim.setDuration(700)
        self._chart_anim.setEasingCurve(QEasingCurve.OutCubic)
        self._chart_anim.valueChanged.connect(self._on_chart_fit)
        self.hist_chart.setBackgroundVisible(False)
        self.hist_x_series = LineSeries()
        self.hist_x_series.setName(t("X win rate", "X 勝率"))
        self.hist_ref = LineSeries()
        self.hist_ref.setName("50%")
        self.hist_ref.setInteractive(False)
        self.hist_chart.addSeries(self.hist_x_series)
        self.hist_chart.addSeries(self.hist_ref)
        self.hist_axis = ValueAxis()
        self.hist_axis_y = ValueAxis()
        self.hist_axis.setRange(0, 1)
        self.hist_axis.setTitleText(t("Step", "步"))
        self.hist_axis_y.setRange(0, 100)
        self.hist_axis_y.setTitleText("%")
        self.hist_chart.addAxis(self.hist_axis, Qt.AlignBottom)
        self.hist_chart.addAxis(self.hist_axis_y, Qt.AlignLeft)
        self.hist_dot = ScatterSeries()
        self.hist_chart.addSeries(self.hist_dot)
        # Endfield look: one clean 2px line, no per-point markers (the dot
        # markers made the polyline read as "broken"), integer axis labels.
        self.hist_x_series.setPointsVisible(False)
        self.hist_x_series.setAreaFill(True)
        self.hist_x_series.setTurningPoints(True)
        self.hist_x_series.setDirectionMode(qtui.chart_direction())
        self.hist_axis.setLabelFormat("%d")
        self.hist_axis_y.setLabelFormat("%d")
        self.hist_dot.setName(t("Current", "目前"))
        self.hist_dot.setMarkerShape(ScatterSeries.MarkerShapeCircle)
        self.hist_dot.setMarkerSize(10.0)
        self.hist_chart_view = FrostedChartView(self.hist_chart)
        self.hist_chart_view.setRenderHint(QPainter.Antialiasing)
        self.hist_chart_view.setMinimumHeight(200)
        self.hist_chart_view.setBackgroundBrush(Qt.NoBrush)
        self.hist_chart_view.set_tooltip_formatter(self._chart_tooltip)
        self.hist_chart_view.set_swing_formatter(self._chart_swing_label)
        self.hist_chart_view.point_clicked.connect(self.on_chart_point_clicked)
        return self.hist_chart_view

    def _apply_chart_theme(self):
        """Chart colors are QColor/QPen objects handed to Qt once — a theme
        switch has to hand them over again (apply_theme)."""
        self.hist_x_series.setColor(QColor(qtui.PAL["x"]))
        line_pen = QPen(QColor(qtui.PAL["x"]), 2)
        line_pen.setCapStyle(Qt.RoundCap)
        line_pen.setJoinStyle(Qt.RoundJoin)
        self.hist_x_series.setPen(line_pen)
        ref_pen = QPen(QColor(qtui.PAL["chart_line"]))
        ref_pen.setStyle(Qt.DashLine)
        ref_pen.setWidthF(1.0)
        self.hist_ref.setPen(ref_pen)
        for ax in (self.hist_axis, self.hist_axis_y):
            ax.setLabelsColor(QColor(qtui.PAL["chart_axis"]))
            ax.setTitleBrush(QBrush(QColor(qtui.PAL["chart_axis"])))
            ax.setLinePen(QPen(QColor(qtui.PAL["chart_grid"])))
            ax.setGridLinePen(QPen(QColor(qtui.PAL["chart_minor"]), 1, Qt.DashLine))
        self.hist_dot.setColor(QColor(qtui.PAL["hist_dot"]))
        self.hist_dot.setBorderColor(QColor(qtui.PAL["hist_dot"]))
        self.hist_chart_view.viewport().update()

    def _build_body(self):
        """Board column (left) + the 340px side panel (right)."""
        body = QHBoxLayout()
        body.setContentsMargins(12, 8, 12, 0)
        board_col = QVBoxLayout()
        status_row = QHBoxLayout()
        self.status_mark = QLabel("")
        status_row.addWidget(self.status_mark)
        self.status_text = QLabel("")
        status_row.addWidget(self.status_text)
        status_row.addStretch(1)
        board_col.addLayout(status_row)
        rate_row = QHBoxLayout()
        rate_row.addWidget(qtui.deck_label("WIN RATE // X ─ O", accent=True))
        rate_row.addStretch(1)
        self.reveal_all_btn = ChamferButton("", kind="ghost")
        self.reveal_all_btn.setFixedSize(30, 24)
        self.reveal_all_btn.setVisible(False)
        self.reveal_all_btn.clicked.connect(self.on_reveal_all_clicked)
        rate_row.addWidget(self.reveal_all_btn)
        self.board = BoardWidget()
        self.board.cell_clicked.connect(self.on_cell_click)
        self.board.reveal_changed.connect(self._sync_reveal_btn)
        board_col.addWidget(self.board, 2)
        board_col.addLayout(rate_row)
        board_col.addWidget(self.hist_chart_view, 1)
        keys_row = QHBoxLayout()
        keys_row.setContentsMargins(0, 0, 0, 0)
        self.keys_btn = ChamferButton("", kind="ghost")
        self.keys_btn.setFixedSize(30, 24)
        self.keys_btn.clicked.connect(self.toggle_keys_panel)
        keys_row.addWidget(self.keys_btn)
        keys_row.addStretch(1)
        board_col.addLayout(keys_row)
        self.keys_lbl = qtui.deck_label("", size=10)
        self.keys_lbl.setTextFormat(Qt.RichText)
        self.keys_lbl.setWordWrap(True)
        self.keys_lbl.setVisible(False)
        board_col.addWidget(self.keys_lbl)
        self._update_keys_btn()
        body.addLayout(board_col, 1)
        body.addWidget(self._build_side_panel())
        return body

    def _build_side_panel(self):
        panel = QVBoxLayout()
        panel.setSpacing(10)
        panel.addWidget(self._build_info_card())
        panel.addWidget(self._build_history_card())
        panel.addWidget(self._build_assistant_card(), 1)
        panel.addWidget(self._build_cvc_card())
        panel_widget = QWidget()
        panel_widget.setObjectName("sidePanel")
        panel_widget.setAttribute(Qt.WA_StyledBackground, True)
        panel_widget.setLayout(panel)
        panel_widget.setFixedWidth(340)
        return panel_widget

    def _build_info_card(self):
        """Game info card: mode readouts + the assistant/heat switches."""
        info_card = QFrame()
        info_card.setObjectName("card")
        info_lay = QVBoxLayout(info_card)
        info_title = QLabel(t("Game Info", "遊戲資訊"))
        info_title.setObjectName("cardTitle")
        info_lay.addWidget(info_title)
        self.info_game = QLabel("")
        self.info_game.setObjectName("muted")
        self.info_mode = QLabel("")
        self.info_mode.setObjectName("muted")
        self.info_x = QLabel("")
        self.info_x.setWordWrap(True)
        self.info_o = QLabel("")
        self.info_o.setWordWrap(True)
        info_lay.addWidget(self.info_game)
        info_lay.addWidget(self.info_mode)
        info_lay.addWidget(self.info_x)
        info_lay.addWidget(self.info_o)
        self.assistant_switch = QCheckBox(t("AI Assistant", "AI 助手"))
        self.assistant_switch.setChecked(True)
        self.assistant_switch.toggled.connect(self.on_assistant_toggled)
        info_lay.addWidget(self.assistant_switch)
        self.heat_switch = QCheckBox(t("Policy heat (AZ)", "策略熱圖（AZ）"))
        self.heat_switch.setChecked(True)
        self.heat_switch.toggled.connect(self.on_heat_toggled)
        info_lay.addWidget(self.heat_switch)
        return info_card

    def _build_history_card(self):
        """History card (user request): every step listed; clicking an entry
        rewinds the game to that step via go_to_step (same replay path as
        the timeline slider)."""
        hist_card = QFrame()
        hist_card.setObjectName("card")
        hist_lay = QVBoxLayout(hist_card)
        head = QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        hist_title = QLabel(t("History", "歷史"))
        hist_title.setObjectName("cardTitle")
        head.addWidget(hist_title)
        head.addStretch(1)
        self.rewind_btn = ChamferButton("", kind="ghost")
        self.rewind_btn.setFixedSize(30, 26)
        self.rewind_btn.clicked.connect(self.on_rewind_mode_clicked)
        head.addWidget(self.rewind_btn)
        hist_lay.addLayout(head)
        self.hist_list = QListWidget()
        self.hist_list.setMaximumHeight(160)
        self.hist_list.itemClicked.connect(self.on_history_clicked)
        hist_lay.addWidget(self.hist_list)
        self.apply_rewind_continue()
        return hist_card

    def apply_rewind_continue(self):
        """Reflect [session] rewind_continue on the history-card icon:
        circular arrow for Replay, magnifier for engine Re-move."""
        btn = getattr(self, "rewind_btn", None)
        if btn is None:
            return
        replay = qtui.rewind_continue() == "replay"
        name = t("Replay", "回放") if replay else t("Re-move", "重下")
        btn.setIcon(qtui._media_icon("replay" if replay else "search", qtui.PAL["btn_text_ghost"]))
        btn.setText("")
        btn.setAccessibleName(name)
        if replay:
            tip = t(
                "Rewound AI turns replay the recorded moves; click to let the engine re-search instead.",
                "回退後的 AI 回合會回放已記錄的棋步；點擊改為讓引擎重下（重搜）。",
            )
        else:
            tip = t(
                "Rewound AI turns search a new move and replace the recorded continuation; click to replay instead.",
                "回退後的 AI 回合會重新搜尋並覆蓋已記錄的後續；點擊改為回放。",
            )
        btn.setToolTip(tip)

    def on_rewind_mode_clicked(self):
        other = "research" if qtui.rewind_continue() == "replay" else "replay"
        qtui.set_rewind_continue(other)

    def _build_assistant_card(self):
        """Assistant card: win-rate bar, scanning rail, AI thinking line
        and the Best Moves list with its endfield hatch empty state."""
        az_card = QFrame()
        az_card.setObjectName("card")
        az_lay = QVBoxLayout(az_card)
        az_title = QLabel(t("Best Moves", "最佳棋步"))
        az_title.setObjectName("cardTitle")
        az_lay.addWidget(az_title)
        self.win_bar = QWidget()
        self.win_bar.setObjectName("fieldRow")
        self.win_bar.setFixedHeight(14)
        self.win_bar_lay = QHBoxLayout(self.win_bar)
        self.win_bar_lay.setContentsMargins(0, 0, 0, 0)
        self.win_bar_lay.setSpacing(2)
        self.bar_x = QFrame()
        self.bar_d = QFrame()
        self.bar_o = QFrame()
        for _b in (self.bar_x, self.bar_d, self.bar_o):
            _b.setMinimumWidth(0)
        self.win_bar_lay.addWidget(self.bar_x, 1)
        self.win_bar_lay.addWidget(self.bar_d, 1)
        self.win_bar_lay.addWidget(self.bar_o, 1)
        self.bar_d.setVisible(False)
        az_lay.addWidget(self.win_bar)
        self.analysis_pct = QLabel("")
        self.analysis_pct.setObjectName("pctReadout")
        az_lay.addWidget(self.analysis_pct)
        scan_row = QHBoxLayout()
        scan_row.setContentsMargins(0, 0, 0, 0)
        self.load_rail = QProgressBar()
        self.load_rail.setObjectName("loadingRail")
        self.load_rail.setRange(0, 0)  # indeterminate busy rail
        self.load_rail.setTextVisible(False)
        self.load_rail.setFixedHeight(6)
        self.load_rail.setVisible(False)
        self.scan_lbl = qtui.deck_label("SCANNING", size=11, accent=True)
        self.scan_lbl.setVisible(False)
        scan_row.addWidget(self.load_rail, 1)
        scan_row.addSpacing(8)
        scan_row.addWidget(self.scan_lbl)
        az_lay.addLayout(scan_row)
        # AI thinking line: live search progress while the engine runs,
        # then the post-move summary — both live next to the move list so the
        # side panel is where "what is the AI doing" is read.
        self.think_lbl = QLabel("")
        self.think_lbl.setObjectName("muted")
        self.think_lbl.setWordWrap(True)
        self.think_lbl.setVisible(False)
        az_lay.addWidget(self.think_lbl)
        self.analysis_list = QListWidget()
        self.analysis_list.setMinimumHeight(160)
        self.analysis_list.itemClicked.connect(self.on_analysis_clicked)
        az_lay.addWidget(self.analysis_list)
        # empty state (endfield): 45-degree hatch band + one full sentence
        self.az_hatch = QLabel(
            t("Analysis results appear here after each move.", "每手棋之後，分析結果會出現在這裡。")
        )
        self.az_hatch.setFixedHeight(64)
        self.az_hatch.setAlignment(Qt.AlignCenter)
        self.az_hatch.setWordWrap(True)
        self.az_hatch.paintEvent = functools.partial(self._paint_hatch, self.az_hatch)
        self.az_hatch.show()
        az_lay.addWidget(self.az_hatch)
        hint = QLabel(
            t("Click a move or press 1-9 to highlight it", "點擊棋步或按 1-9 可在棋盤上標示")
        )
        hint.setObjectName("muted")
        az_lay.addWidget(hint)
        return az_card

    def _build_cvc_card(self):
        """CvC controls card: the pace slider for computer-vs-computer."""
        self.cvc_card = QFrame()
        self.cvc_card.setObjectName("card")
        cvc_lay = QVBoxLayout(self.cvc_card)
        cvc_title = QLabel(t("CvC Controls", "電腦對戰控制"))
        cvc_title.setObjectName("cardTitle")
        cvc_lay.addWidget(cvc_title)
        self.speed_slider = QSlider(Qt.Horizontal)
        self.speed_slider.setRange(1, 20)  # 0.1s .. 2.0s
        self.speed_slider.setValue(4)
        self.speed_slider.valueChanged.connect(self.on_speed_changed)
        speed_row = QHBoxLayout()
        self.speed_lbl = QLabel(t("Speed", "速度") + ": 0.4s")
        self.speed_lbl.setObjectName("muted")
        speed_row.addWidget(self.speed_slider, 1)
        speed_row.addWidget(self.speed_lbl)
        cvc_lay.addLayout(speed_row)
        return self.cvc_card

    def _build_footer(self):
        self.footer = QFrame()
        self.footer.setObjectName("footerTechnical")
        footer_lay = QHBoxLayout(self.footer)
        footer_lay.setContentsMargins(16, 4, 16, 4)
        self.footer_lbl = qtui.deck_label("", size=11)
        footer_lay.addWidget(self.footer_lbl)
        footer_lay.addStretch(1)
        return self.footer

    # -- session flow ------------------------------------------------------

    def start_session(self, session):
        self.session = session
        self.new_game()

    def new_game(self):
        s = self.session
        self.game_id += 1
        self._game_started = time.monotonic()
        self.game = NormalGame() if s["game_type"] == "normal" else RustUltimateGame()
        s["game"] = self.game
        x_type, o_type = side_types(s)
        uses_az = "AlphaZero" in (x_type, o_type)
        az_backend = alphazero_engine_label(s["game_type"]) if uses_az else None
        az_model = alphazero_model_label(s["game_type"]) if uses_az else None
        az_suffix = ""
        if az_backend or az_model:
            az_parts = [p for p in (az_backend, f"[{az_model}]" if az_model else None) if p]
            az_suffix = " | AZ=" + " ".join(az_parts)
        log.info(
            "Game #%d start: %s | %s | X=%s vs O=%s (mcts=%d, depth=%d)%s",
            self.game_id,
            "Normal" if s["game_type"] == "normal" else "Ultimate",
            s["mode"],
            x_type,
            o_type,
            s["mcts"],
            s.get("minimax_depth", 4),
            az_suffix,
        )
        eventlog.log_game_start(
            "qt",
            game_id=self.game_id,
            game_type=s["game_type"],
            mode=s["mode"],
            x_player=x_type,
            o_player=o_type,
            mcts_budget=s["mcts"],
            minimax_depth=s.get("minimax_depth", 4),
            az_backend=az_backend,
            az_model=az_model,
        )
        self._drop_status_flash()
        self.play_again_btn.setVisible(False)
        self.new_btn.setVisible(True)
        # init Go-style clocks (X moves first — X's clock starts now)
        preset = s.get("clock")
        if preset:
            self.clock = {
                "X": dict(preset, in_byo=False, byo=preset["byo_time"]),
                "O": dict(preset, in_byo=False, byo=preset["byo_time"]),
            }
            self._time_loss = None
            self._clock_tick_t = time.monotonic()
            self._clock_timer.start(100)
            self.clock_lbl.show()
        else:
            self.clock = None
            self._time_loss = None
            self._clock_timer.stop()
            self.clock_lbl.hide()
            self.byo_tag.hide()
        self._update_clock_chips()
        s["moves"] = []
        s["history"] = [self._history_point()]
        s["cvc_paused"] = False
        self._chart_fit = False  # back to the sliding window
        self._chart_anim.stop()
        self.step_idx = 0
        self.gen += 1
        self.busy = False
        self.analysis_busy = False
        self.analysis_pending = False
        self.cvc_timer.stop()
        self.think_lbl.setText("")
        self.think_lbl.setVisible(False)
        self.speed_slider.setValue(int(s.get("cvc_speed", 0.4) * 10))
        self.cvc_timer.setInterval(max(50, int(s.get("cvc_speed", 0.4) * 1000)))
        self.assistant_switch.blockSignals(True)
        self.assistant_switch.setChecked(s.get("assistant_enabled", True))
        self.assistant_switch.blockSignals(False)
        # blockSignals: setChecked would fire on_heat_toggled mid-setup and
        # start a worker before the board/session are consistent
        self.heat_switch.blockSignals(True)
        self.heat_switch.setChecked(s.get("policy_heat", True))
        self.heat_switch.blockSignals(False)
        self.board.set_game(self.game)
        self.board.reset_reveal()
        self._reset_board_cursor()
        self.analysis_list.clear()
        self._render_history()
        self.refresh()
        self.after_move()
        self.trigger_analysis()

    def _history_point(self):
        """Win-rate triplet for the current position (shared implementation:
        SBA.history_point, so the TUI and Qt cannot drift apart)."""
        return history_point(self.game)

    def go_to_step(self, k):
        """Jump to history step k (0..N) by replaying moves[:k]."""
        s = self.session
        moves = s["moves"]
        k = max(0, min(k, len(moves)))
        if k == self.step_idx:
            return
        self._drop_status_flash()
        self._chart_anim.stop()  # a rewind overrides the end-of-game fit sweep
        self.cvc_timer.stop()
        self.pvc_timer.stop()
        s["cvc_paused"] = s["mode"] == "cvc" and k < len(moves)
        self.game, k = replay_to(s, k)
        s["game"] = self.game
        self.step_idx = k
        self.busy = False
        self.gen += 1
        self.board.set_game(self.game)
        if self.clock is not None:
            # rewinding leaves any timeout verdict behind: the rewound
            # position is live again, so resume the clock from now
            self._time_loss = None
            self._clock_tick_t = time.monotonic()
            if self.game.is_over():
                self._clock_timer.stop()
            else:
                self._clock_timer.start(100)
            self._update_clock_chips()
        self._reset_board_cursor()
        self._render_history()
        self.refresh()
        self.trigger_analysis()
        self.update_cvc_controls()
        if (
            s["mode"] == "cvc"
            and not s.get("cvc_paused", False)
            and not self.game.is_over()
            and is_ai_turn(self.session)
        ):
            self.cvc_timer.start()
        elif (
            s["mode"] == "pvc"
            and self.step_idx >= len(s.get("moves", []))
            and not self.game.is_over()
            and is_ai_turn(self.session)
        ):
            self.pvc_timer.start(300)

    def _render_history(self):
        s = self.session
        moves = s.get("moves", [])
        history = s.get("history", [])
        self._update_side_marks(len(moves))
        n_steps = max(1, len(history) - 1)
        window = 30
        if getattr(self, "_chart_fit", False):
            ax_min, ax_max = 0, max(n_steps, 12)
        else:
            # the window follows the cursor: live play tracks the newest step,
            # and a rewind drags the window back with it so the reviewed step
            # stays inside the frame instead of being left off the left edge
            ax_min = max(0, max(int(self.step_idx), window) - window)
            ax_max = ax_min + window
        with self.hist_chart.batch_update():
            self.hist_x_series.clear()
            self.hist_ref.clear()
            self.hist_dot.clear()
            for k, point in enumerate(history):
                if point is None:
                    if k == 0:
                        # opening: plot the 50% start while the analysis is still
                        # in flight, so the curve begins at zero (user feedback)
                        self.hist_x_series.append(0, 50.0)
                    continue  # Ultimate point still awaiting the assistant's search
                x, d, o = point
                self.hist_x_series.append(k, x * 100.0)
            # 50% reference spans the whole window (2 fixed points) so the chart
            # never looks empty in the opening moves, even before the X line has
            # two points to connect.
            self.hist_ref.append(ax_min, 50.0)
            self.hist_ref.append(ax_max, 50.0)
            if history:
                self.hist_axis.setRange(ax_min, ax_max)
                self.hist_axis.setTickCount(11)  # 0, 3, 6 … 30
                self.hist_axis_y.setRange(0, 100)
                if history[self.step_idx] is not None:
                    self.hist_dot.append(self.step_idx, history[self.step_idx][0] * 100.0)
        # rebuild the history card list; clicking a row rewinds to that step
        self.hist_list.blockSignals(True)
        self.hist_list.clear()
        self.hist_list.addItem(self._hist_item(0, None))
        for k, mv in enumerate(moves, start=1):
            self.hist_list.addItem(self._hist_item(k, mv))
        self.hist_list.setCurrentRow(self.step_idx)
        self.hist_list.blockSignals(False)
        k = self.step_idx
        mv = moves[k - 1] if 1 <= k <= len(moves) else None
        self.hist_chart_view.set_current(
            k if history else None,
            self._hist_row_text(k, mv) if history else "",
        )

    def _chart_tooltip(self, x, y):
        """Hover card: the step's move + X win rate and its change vs the
        previous step (a move that flipped 50% to 0% reads '(-50)')."""
        k = int(round(x))
        s = self.session or {}
        moves = s.get("moves", [])
        history = s.get("history", [])
        if k == 0:
            row = self._hist_row_text(0, None)
        elif 1 <= k <= len(moves):
            row = self._hist_row_text(k, moves[k - 1])
        else:
            row = f"{k:02d}"
        val = float(y)
        if 0 <= k < len(history) and history[k] is not None:
            val = history[k][0] * 100.0
        delta = ""
        if k > 0 and k < len(history):
            prev, cur = history[k - 1], history[k]
            if prev is not None and cur is not None:
                d = (cur[0] - prev[0]) * 100.0
                if abs(d) >= 0.5:
                    delta = f"  ({d:+.0f})"
        return f"{row}\n{t('X win rate', 'X 勝率')} {val:.0f}%{delta}"

    def _update_side_marks(self, n_moves):
        """Move-side band under the x axis: ✕ for odd moves, ○ for even."""
        self.hist_chart_view.set_side_marks(
            lambda k: ("X" if k % 2 else "O") if 1 <= k <= n_moves else None
        )

    def _chart_swing_label(self, step, delta):
        """Chart badge for the largest single-step swing: same row text as
        the history list plus the signed delta (e.g. '05 · ✕ B3 (1,2) -100')."""
        k = int(round(float(step)))
        moves = (self.session or {}).get("moves", [])
        mv = moves[k - 1] if 1 <= k <= len(moves) else None
        return f"{self._hist_row_text(k, mv)} {delta:+.0f}"

    def _chart_fit_all(self):
        """Game over: compress the whole recorded curve into view (the user's
        'one complete chart'), animating the axis from the sliding window to
        0..N so every step is visible at once."""
        n_steps = max(1, len(self.session.get("history", [])) - 1)
        target = float(max(n_steps, 12))
        self._chart_fit = True
        if not qtui.anim_enabled():
            self.hist_axis.setRange(0, target)
            return
        anim = self._chart_anim
        cur_min, cur_max = self.hist_axis.min(), self.hist_axis.max()
        anim.stop()
        self._chart_from = (float(cur_min), float(cur_max))
        self._chart_to = (0.0, target)
        anim.setStartValue(0.0)
        anim.setEndValue(1.0)
        anim.start()

    def _on_chart_fit(self, t):
        t = float(t)
        fmin, fmax = self._chart_from
        tmin, tmax = self._chart_to
        self.hist_axis.setRange(fmin + (tmin - fmin) * t, fmax + (tmax - fmax) * t)

    def _hist_row_text(self, k, mv):
        """History row label: '07 · ✕ B2 (1,2)' — shared by the list, the
        live-step tag on the chart and the hover card."""
        if mv is None:
            return f"{k:02d} · {t('start', '開局')}"
        side = "✕" if (k - 1) % 2 == 0 else "○"
        return f"{k:02d} · {side} {move_text(mv)}"

    def _hist_item(self, k, mv):
        """History card row: '07 · ✕ B2 (1,2)'; data carries the step index."""
        item = QListWidgetItem(self._hist_row_text(k, mv))
        item.setData(Qt.UserRole, k)
        return item

    def on_history_clicked(self, item):
        k = item.data(Qt.UserRole)
        if k is not None and k != self.step_idx:
            self.go_to_step(k)

    def on_chart_point_clicked(self, k):
        """Clicking a plotted point jumps to that history step."""
        if self.session is None:
            return
        if 0 <= k <= len(self.session.get("moves", [])):
            self.go_to_step(k)

    def refresh(self):
        if self.game is None:
            return
        n_moves = len(self.session.get("moves", []))
        self.step_lbl.setText(f"STEP {self.step_idx:02d}/{n_moves:02d}")
        result = self.game.result()
        if self._time_loss:
            side = self._time_loss
            winner = O if side == X else X
            self.status_mark.setText("○" if winner == O else "✕")
            self.status_mark.setStyleSheet(self._mark_sheet(winner))
            self.status_text.setText(
                t(f"{side} lost on time — {winner} wins!", f"{side} 超時判負 — {winner} 獲勝！")
            )
        elif result in (X, O):
            self.status_mark.setText("✕" if result == X else "○")
            self.status_text.setText(f"Player {result} wins! (玩家 {result} 獲勝！)")
            self.status_mark.setStyleSheet(self._mark_sheet(result))
        elif result == "D":
            self.status_mark.setText("—")
            self.status_text.setText(t("It's a draw!", "平局！"))
            self.status_mark.setStyleSheet(
                f"color: {qtui.PAL['bar_muted']}; font-size: 20px; font-weight: 700;"
            )
        else:
            player = self.game.current
            self.status_mark.setText("✕" if player == X else "○")
            if self.busy:
                action = t("thinking...", "思考中")
            elif current_side_type(self.session) == "Human":
                action = t("your move", "輪到你")
            else:
                action = t("AI thinking...", "AI 思考中")
            self.status_text.setText(f"Player {player} · {action}")
            moves = self.session.get("moves", [])
            if self.step_idx < len(moves):
                self.status_text.setText(
                    f"{self.status_text.text()} · {t('history', '歷史')} "
                    f"{self.step_idx}/{len(moves)}"
                )
            self.status_mark.setStyleSheet(self._mark_sheet(player))
        game_text = "Normal" if isinstance(self.game, NormalGame) else "Ultimate"
        mode_text = {"pvp": "PvP", "pvc": "PvC", "cvc": "CvC"}[self.session["mode"]]
        x_type, o_type = side_types(self.session)
        self.info_game.setText(f"{game_text} · {mode_text}")
        self.info_x.setText(f"✕ {side_label(x_type)}")
        self.info_o.setText(f"○ {side_label(o_type)}")
        self.footer_lbl.setText(
            f"GRID.UTTT │ MODE {mode_text} │ X: {str(x_type).upper()} ─ O: {str(o_type).upper()}"
        )
        self.board.update()
        self._sync_reveal_btn()
        self.update_cvc_controls()
        if self._status_flash_text:
            self.status_text.setText(self._status_flash_text)
            self.status_text.setStyleSheet(
                f"color: {qtui.PAL['active_outline']}; font-weight: 700;"
            )

    # -- moves -------------------------------------------------------------

    def on_cell_click(self, move):
        if self._time_loss:  # lost on time — the game is over
            return
        game = self.game
        if game.is_over() or self.busy or is_ai_turn(self.session):
            return
        if move not in game.legal_moves():
            return
        s = self.session
        recorded = s.get("moves", [])
        replaying = (
            qtui.rewind_continue() == "replay"
            and self.step_idx < len(recorded)
            and recorded[self.step_idx] == move
        )
        self.apply_move(move, replay=replaying)

    def apply_move(self, move, replay=False):
        self._drop_status_flash()
        side = self.game.current
        is_normal = isinstance(self.game, NormalGame)
        before_macro = None if is_normal else self.game.macro
        apply_move(self.game, move)
        mv_text = move_text(move)
        s = self.session
        moves = s["moves"]
        if replay:
            # continuing the recorded line from a rewind: advance the cursor
            # without touching the stored moves/history (only if it matches)
            if self.step_idx < len(moves) and moves[self.step_idx] == move:
                self.step_idx += 1
            else:
                replay = False
        if not replay:
            # once a finished game has compressed the chart, the whole-curve
            # view stays for the rest of the session (a branch simply refits
            # the new, shorter curve); only new_game returns to the sliding
            # window
            self._chart_anim.stop()
            if self.step_idx < len(moves):  # rewound: branch the history here
                del moves[self.step_idx :]
                del s["history"][self.step_idx + 1 :]
            moves.append(move)
            s["history"].append(self._history_point())
            self.step_idx = len(moves)
        log.info(
            "Move #%d: %s -> %s [%s]%s",
            self.step_idx,
            side,
            mv_text,
            "Normal" if is_normal else "Ultimate",
            " (replay)" if replay else "",
        )
        eventlog.log_move(
            "qt",
            game_id=self.game_id,
            ply=self.step_idx,
            side=side,
            game_type="normal" if is_normal else "ultimate",
            move=move,
            move_text=mv_text,
            replay=replay,
            active_macro=None if is_normal else self.game.active_macro,
        )
        if not is_normal:
            macro_events = eventlog.log_macro_events(
                "qt",
                game_id=self.game_id,
                ply=self.step_idx,
                before_macro=before_macro,
                after_macro=self.game.macro,
                trigger_move=move,
                trigger_move_text=mv_text,
                replay=replay,
            )
            _log_macro_console(macro_events)
        self.gen += 1
        self.board.set_game(self.game)
        if not replay:
            # a fresh/branched move clears any opened masks (review stepping
            # and replaying the recorded line keep them open)
            self.board.reset_reveal()
        self._reset_board_cursor()
        if self.clock is not None:
            # the mover made it in time: their byo-yomi counter resets and the
            # switch gap is not charged to the next player
            sc = self.clock[side]
            if sc["in_byo"]:
                sc["byo"] = sc["byo_time"]
            self._clock_tick_t = time.monotonic()
            self._update_clock_chips()
        self.board.animate_move(move)
        self._render_history()
        self.refresh()
        self.trigger_analysis()
        self.after_move()

    def after_move(self):
        if self.game.is_over():
            self.cvc_timer.stop()
            self.show_result()
            return
        if is_ai_turn(self.session):
            if self.session["mode"] == "cvc":
                if not self.session.get("cvc_paused", False):
                    self.cvc_timer.start()
                else:
                    self.update_cvc_controls()
            else:
                self.pvc_timer.start(300)
        else:
            self.update_cvc_controls()

    # -- clock (: Go-style main time + byo-yomi periods) ----------------

    @staticmethod
    def _fmt_main(seconds):
        m, sec = divmod(max(0, int(seconds)), 60)
        return f"{m}:{sec:02d}"

    def _clock_tick(self):
        if self.clock is None or self._time_loss or self.game is None or self.game.is_over():
            return
        now = time.monotonic()
        dt = now - (self._clock_tick_t or now)
        self._clock_tick_t = now
        if self.session.get("cvc_paused", False):
            return  # CvC paused: clocks hold
        side = self.game.current
        c = self.clock[side]
        if not c["in_byo"]:
            c["main"] -= dt
            if c["main"] <= 0.0:
                c["main"] = 0.0
                c["in_byo"] = True  # main exhausted -> byo-yomi starts
                c["byo"] = c["byo_time"]
        else:
            c["byo"] -= dt
            if c["byo"] <= 0.0:
                c["periods"] -= 1  # a byo period burned on this move
                if c["periods"] <= 0:
                    self._flag_timeout(side)
                    return
                c["byo"] = c["byo_time"]
        self._update_clock_chips()

    def stop_timers(self):
        """Halt active game timers and invalidate pending worker replies."""
        self.gen += 1
        self.busy = False
        self._drop_status_flash()
        self._clock_timer.stop()
        self.cvc_timer.stop()
        self.pvc_timer.stop()

    def _flag_timeout(self, side):
        """Timeout with no byo-yomi periods left: opponent wins on time."""
        winner = "O" if side == "X" else "X"
        self._drop_status_flash()
        self._time_loss = side
        self.gen += 1
        self.busy = False
        self._clock_timer.stop()
        self.cvc_timer.stop()
        self.pvc_timer.stop()
        self._update_clock_chips()
        self.status_mark.setText("○" if winner == "O" else "✕")
        self.status_mark.setStyleSheet(self._mark_sheet(winner))
        self.status_text.setText(
            t(f"{side} lost on time — {winner} wins!", f"{side} 超時判負 — {winner} 獲勝！")
        )
        self.play_again_btn.setVisible(True)
        self.new_btn.setVisible(False)
        log.info("Time out: %s loses on time", side)
        eventlog.log_error(
            "qt",
            category="clock",
            level="warn",
            message=f"{side} lost on time",
        )
        started = getattr(self, "_game_started", None)
        is_normal = isinstance(self.game, NormalGame)
        eventlog.log_game_end(
            "qt",
            game_id=self.game_id,
            game_type="normal" if is_normal else "ultimate",
            mode=self.session["mode"],
            result="timeout",
            winner=winner,
            plies=self.step_idx,
            duration_ms=(time.monotonic() - started) * 1e3 if started is not None else None,
            macro_counts=None if is_normal else eventlog.macro_counts(self.game.macro),
            reason="time_loss",
        )

    def _update_clock_chips(self):
        """one clock readout in the command bar — `✕ 3:00 │ ○ 2:41`,
        the side to move in signal yellow; a byo-yomi side becomes a
        yellow-filled tag (the endfield 'look at this' block)."""
        if self.clock is None:
            return
        segs = []
        byo_side = None
        mark = {"X": ("✕", qtui.PAL["x"]), "O": ("○", qtui.PAL["o"])}
        for side in ("X", "O"):
            c = self.clock[side]
            glyph, gcol = mark[side]
            head = f'<font color="{gcol}">{glyph}</font>'
            if c["in_byo"]:
                segs.append(f"{head} 讀秒{max(0, c['periods'])} {max(0.0, c['byo']):0.1f}s")
                byo_side = side
            else:
                segs.append(f"{head} {self._fmt_main(c['main'])}")
        over = self.game is not None and self.game.is_over()
        active = (
            self.game.current
            if self.game is not None and not self._time_loss and not over
            else None
        )
        parts = []
        for side, seg in zip(("X", "O"), segs, strict=False):
            if side == active:
                parts.append(f'<font color="{qtui.PAL["bar_signal"]}"><b>{seg}</b></font>')
            else:
                parts.append(f'<font color="{qtui.PAL["bar_muted"]}">{seg}</font>')
        clock_html = " │ ".join(parts)
        show_byo = byo_side is not None and not self._time_loss and not over
        byo_text = ""
        if show_byo:
            c = self.clock[byo_side]
            glyph = "✕" if byo_side == "X" else "○"
            byo_text = f"{glyph} 讀秒 {max(0, c['periods'])} · {max(0.0, c['byo']):0.1f}s"
        ui_key = (clock_html, show_byo, byo_text)
        if getattr(self, "_last_clock_ui", None) == ui_key:
            return
        self._last_clock_ui = ui_key
        self.clock_lbl.setText(clock_html)
        if show_byo:
            self.byo_tag.setText(byo_text)
            self.byo_tag.show()
        else:
            self.byo_tag.hide()

    def cvc_tick(self):
        if self._time_loss:
            return
        if self.session["mode"] != "cvc":
            self.cvc_timer.stop()
            return
        if self.session.get("cvc_paused", False):
            self.cvc_timer.stop()
            return
        if self.game.is_over() or self.busy or not is_ai_turn(self.session):
            return
        self.run_ai()

    def _try_replay_ai_move(self):
        """Rewound + replay mode: play the recorded move for this AI turn
        instead of searching; returns True when it replayed one."""
        s = self.session
        if qtui.rewind_continue() != "replay":
            return False
        moves = s.get("moves", [])
        if self.step_idx >= len(moves) or not is_ai_turn(s):
            return False
        move = moves[self.step_idx]
        if move not in self.game.legal_moves():
            return False
        self.apply_move(move, replay=True)
        return True

    def run_ai(self):
        if self._time_loss:
            return
        if self.game is None or self.game.is_over() or self.busy or not is_ai_turn(self.session):
            return
        if self._try_replay_ai_move():
            return
        x_type, o_type = side_types(self.session)
        ai_type = x_type if self.game.current == X else o_type
        self.busy = True
        self.refresh()
        self._ai_started = time.monotonic()
        # Keep separate UI-thread and worker-thread dicts so the worker never
        # mutates the dict read by on_ai_progress on the GUI thread.
        self._last_trace = {"engine": ai_type}
        worker_trace = {"engine": ai_type}
        worker = AIWorker(
            self.game.clone(),
            ai_type,
            self.session["mcts"],
            self.session.get("minimax_depth", 3),
            trace=worker_trace,
        )
        gen = self.gen
        worker.progress.connect(lambda info, g=gen: self.on_ai_progress(info, g))
        worker.move_ready.connect(lambda move, g=gen, wt=worker_trace: self.on_ai_done(move, g, wt))
        worker.move_failed.connect(lambda msg, g=gen: self.on_ai_failed(msg, g))
        worker.finished.connect(self._reap_sender)
        self.workers.append(worker)
        worker.start()

    def on_ai_progress(self, info, gen=None):
        """Liveness status (user feedback): just the sim counter ticking —
        no probabilities; a moving counter is what proves the AI isn't stuck."""
        if (gen is not None and gen != self.gen) or not self.busy or self.game is None:
            return
        player = self.game.current
        mark = "✕" if player == X else "○"
        engine = (getattr(self, "_last_trace", None) or {}).get("engine", "")
        self.status_text.setText(
            f"{mark} · {t('thinking...', '思考中')} · "
            f"{info.get('it', 0)}/{info.get('iterations', 0)}"
        )
        self.think_lbl.setText(f"{engine} · {info.get('it', 0)}/{info.get('iterations', 0)}")
        self.think_lbl.setVisible(True)

    def _show_thinking_trace(self):
        """Completion status (simplified): engine + wall time — enough
        to see the AI finished and how long it took; AlphaZero also names
        the backend that ran it."""
        trace = getattr(self, "_last_trace", None) or {}
        elapsed = time.monotonic() - getattr(self, "_ai_started", time.monotonic())
        self.think_lbl.setText(_thinking_done_text(trace, elapsed))
        self.think_lbl.setVisible(True)

    def on_ai_done(self, move, gen=None, trace=None):
        if self._time_loss or (gen is not None and gen != self.gen):
            return  # position changed or timed out while thinking: drop it
        self.busy = False
        if trace is not None:
            self._last_trace = dict(trace)
        elapsed = time.monotonic() - getattr(self, "_ai_started", time.monotonic())
        _log_ai_search_console(self._last_trace, move, elapsed)
        self._show_thinking_trace()
        self.apply_move(move)

    def on_ai_failed(self, message, gen=None):
        if gen is not None and gen != self.gen:
            return
        self.busy = False
        log.error("AI move failed: %s", message)
        eventlog.log_error("qt", category="ai_worker", message=message)
        self.think_lbl.setVisible(False)
        self.refresh()
        self.status_text.setText(t("AI error: ", "AI 錯誤：") + message)

    def _reap_sender(self):
        worker = self.sender()
        if worker is not None:
            self._reap(worker)

    def _reap(self, worker):
        if worker in self.workers:
            self.workers.remove(worker)
        worker.deleteLater()

    def on_speed_changed(self, value):
        self.session["cvc_speed"] = value / 10.0
        self.speed_lbl.setText(t("Speed", "速度") + f": {value / 10.0:.1f}s")
        self.cvc_timer.setInterval(value * 100)

    def on_revert_clicked(self):
        if self.session["mode"] == "pvc":
            # PvC: rewind to the previous HUMAN decision point. Stepping a
            # single ply would hand the turn back to the AI, which just
            # re-moves and nothing changes (user-reported bug).
            human_is_x = self.session.get("first_player", "human") == "human"
            k = self.step_idx - 1
            # X to move at even step counts; the human sits on X iff they
            # moved first, so walk back to the nearest human-to-move step
            while k > 0 and ((k % 2 == 0) != human_is_x):
                k -= 1
            self.go_to_step(k)
            return
        self.go_to_step(self.step_idx - 1)

    def on_pause_clicked(self):
        s = self.session
        if s is None or self.game is None:
            return
        if s["mode"] == "pvc":
            rewound = self.step_idx < len(s.get("moves", []))
            if rewound and not self.game.is_over() and is_ai_turn(s) and not self.busy:
                self.run_ai()
                self.update_cvc_controls()
            return
        s["cvc_paused"] = not s.get("cvc_paused", False)
        if s["cvc_paused"]:
            self.cvc_timer.stop()
        else:
            if s["mode"] == "cvc" and not self.game.is_over() and is_ai_turn(self.session):
                self.cvc_timer.start()
        self.update_cvc_controls()

    def _update_transport_icons(self):
        """The transport glyphs are pixmaps baked with the icon-ink token."""
        self.revert_btn.setIcon(qtui._media_icon("back"))
        self.pause_btn.setIcon(qtui._media_icon(self._pause_icon))
        self.next_btn.setIcon(qtui._media_icon("next"))

    def _update_pause_icon(self):
        s = self.session
        pvc_rewound = s["mode"] == "pvc" and self.step_idx < len(s.get("moves", []))
        paused = pvc_rewound or s.get("cvc_paused", False)
        self._pause_icon = "play" if paused else "pause"
        self._update_transport_icons()
        self.pause_btn.setToolTip((t("Resume", "繼續") if paused else t("Pause", "暫停")) + " (P)")

    def on_step_clicked(self):
        if self.step_idx < len(self.session["moves"]):
            self.go_to_step(self.step_idx + 1)
        else:
            self.run_ai()

    def update_cvc_controls(self):
        cvc = self.session is not None and self.session["mode"] == "cvc"
        self.cvc_card.setVisible(cvc)
        self.next_btn.setVisible(cvc)
        if self.game is None:
            self.pause_btn.setVisible(cvc)
            return
        rewound = self.step_idx < len(self.session.get("moves", []))
        ai_turn = not self.game.is_over() and is_ai_turn(self.session)
        pvc_can_resume = self.session["mode"] == "pvc" and rewound and ai_turn
        self.pause_btn.setVisible(cvc or pvc_can_resume)
        self.revert_btn.setEnabled(self.step_idx > 0)
        self.pause_btn.setEnabled(not self.busy if pvc_can_resume else True)
        self._update_pause_icon()
        self.next_btn.setEnabled(rewound or (ai_turn and not self.busy))

    # -- assistant ---------------------------------------------------------

    def on_assistant_toggled(self, checked):
        self.session["assistant_enabled"] = checked
        self.hist_chart_view.setVisible(checked)
        if checked:
            self.trigger_analysis()
        else:
            self.analysis_list.clear()
            self.board.set_highlight(None)
            self.win_bar.setVisible(False)
            self.analysis_pct.setText("—")
            self.analysis_list.addItem(t("Assistant disabled", "助手已關閉"))

    def on_heat_toggled(self, checked):
        """flip the AZ policy heat live — off clears the overlay, on
        re-runs the analysis (the worker computes the priors)."""
        self.session["policy_heat"] = checked
        if not checked:
            self.board.set_policy_heat(None)
        else:
            self.trigger_analysis()

    def _set_scanning(self, on, step=None):
        """Persistent assistant status: indeterminate rail + SCANNING deck tag."""
        self.load_rail.setVisible(on)
        if on:
            self.scan_lbl.setText(
                f"SCANNING // MOVE {step:02d}" if step is not None else "SCANNING"
            )
            self.scan_lbl.setVisible(True)
        else:
            self.scan_lbl.setVisible(False)

    def trigger_analysis(self):
        if not self.session.get("assistant_enabled", True):
            return
        if self.game is None or self.game.is_over():
            return
        if self.analysis_busy:
            self.analysis_pending = True
            return
        self.analysis_busy = True
        self._set_scanning(True, self.step_idx)
        gen = self.gen
        step = self.step_idx
        gid = self.game_id
        snapshot = self.game.clone()
        # assistant budget is its own config knob (not the game AI's menu
        # slider) — re-read per trigger so settings-page changes apply live
        worker = AnalysisWorker(
            snapshot,
            int(cfg_engine("assistant_sims", 2000)),
            policy_heat=bool(self.session.get("policy_heat", True)),
        )
        worker.result_ready.connect(
            lambda items, rates, g=gen, st=step, gi=gid: self.on_analysis_done(
                items, rates, g, st, gi
            )
        )
        worker.heat_ready.connect(
            lambda heat, g=gen, st=step, gi=gid: self.on_heat_ready(heat, g, st, gi)
        )
        worker.finished.connect(self._on_analysis_finished)
        worker.finished.connect(self._reap_sender)
        self.workers.append(worker)
        worker.start()

    def _on_analysis_finished(self):
        self.analysis_busy = False
        if self.analysis_pending:
            self.analysis_pending = False
            self.trigger_analysis()

    def on_analysis_done(self, items, rates, gen, step, gid):
        self._set_scanning(False)
        if gid == self.game_id and gen == self.gen:
            s = self.session or {}
            history = s.get("history", [])
            if 0 <= step < len(history) and history[step] is None:
                history[step] = tuple(rates)
                self._render_history()
            if self.session.get("assistant_enabled", True):
                self.render_analysis(items, rates)

    def on_heat_ready(self, heat, gen, step, gid):
        """Apply the AZ policy heat only when the analysed position is still
        the one on screen (same freshness rules as the Best Moves list)."""
        if gen != self.gen or gid != self.game_id or step != self.step_idx:
            return
        self.board.set_policy_heat(heat)

    def _on_bar_anim(self, t):
        fx, fo = self._bar_from
        tx, to = self._bar_to
        cur = (fx + (tx - fx) * float(t), fo + (to - fo) * float(t))
        self._bar_pos = cur
        self._apply_bar(cur)

    def _paint_hatch(self, lbl, e):
        p = QPainter(lbl)
        r = lbl.rect()
        p.fillRect(r, QColor(qtui.PAL["hatch_base"]))
        p.setPen(QPen(QColor(qtui.PAL["btn_hatch"]), 1))
        x = r.left() - r.height()
        while x < r.right():
            p.drawLine(x, r.bottom(), x + r.height(), r.top())
            x += 7
        p.setPen(QColor(qtui.PAL["hatch_text"]))
        p.setFont(lbl.font())
        p.drawText(r, Qt.AlignCenter, lbl.text())
        p.end()

    def _apply_bar(self, v):
        self.win_bar_lay.setStretchFactor(self.bar_x, int(v[0] * 1000))
        self.win_bar_lay.setStretchFactor(self.bar_d, 0)
        self.win_bar_lay.setStretchFactor(self.bar_o, int(v[1] * 1000))

    def render_analysis(self, items, rates):
        self.analysis_list.clear()
        self.az_hatch.setVisible(not items)
        self.analysis_list.setVisible(bool(items))
        x, d, o = rates
        # Readout spans the full distribution: X/D/O shares with the board marks,
        # since mono "O" reads as zero.
        tot3 = x + d + o
        if tot3 > 0:
            rx, rd, ro = x / tot3, d / tot3, o / tot3
        else:
            rx = rd = ro = 0.0
        tot = x + o
        if tot > 0:
            x, o = x / tot, o / tot
        self.win_bar.setVisible(True)
        # slide the X/O bar to the new split instead of jumping
        old_x, old_o = self._bar_pos
        if qtui.anim_enabled() and (abs(old_x - x) > 0.005 or abs(old_o - o) > 0.005):
            self._bar_anim.stop()
            self._bar_from = (old_x, old_o)
            self._bar_to = (x, o)
            self._bar_anim.setStartValue(0.0)
            self._bar_anim.setEndValue(1.0)
            self._bar_anim.start()
        else:
            self._bar_pos = (x, o)
            self._apply_bar((x, o))
        segs = [f'<span style="color:{qtui.PAL["deck_ink"]};">✕ {rx:.0%}</span>']
        if rd >= 0.005:
            segs.append(f'<span style="color:{qtui.PAL["hatch_text"]};">= {rd:.0%}</span>')
        segs.append(f'<span style="color:{qtui.PAL["o_ink"]};">○ {ro:.0%}</span>')
        self.analysis_pct.setText(" · ".join(segs))
        if not items:
            self.analysis_list.addItem(t("No moves to analyze", "沒有可分析的棋步"))
            return
        highlighted_row = None
        for idx, it in enumerate(items[:5]):
            pct = max(0.0, min(1.0, it["pct"]))
            if isinstance(self.game, NormalGame):
                verdict = "Win" if pct == 1.0 else ("Draw" if pct == 0.5 else "Loss")
            else:
                verdict = f"{pct:.0%}"
            reason_txt = _format_analysis_reason(it)
            item = QListWidgetItem(f"{move_text(it['move'])}  {verdict}  {reason_txt}")
            item.setData(Qt.UserRole, it["move"])
            self.analysis_list.addItem(item)
            if it["move"] == self.board.highlight:
                highlighted_row = idx
        if highlighted_row is not None:
            self.analysis_list.setCurrentRow(highlighted_row)

    def on_analysis_clicked(self, item):
        move = item.data(Qt.UserRole)
        if move is not None:
            self.board.set_highlight(move)

    # -- result ------------------------------------------------------------

    def show_result(self):
        result = self.game.result()
        is_normal = isinstance(self.game, NormalGame)
        started = getattr(self, "_game_started", None)
        dur_ms = (time.monotonic() - started) * 1e3 if started is not None else None
        mc = None if is_normal else eventlog.macro_counts(self.game.macro)
        macro_str = f", macros X:{mc['X']} O:{mc['O']} D:{mc['D']}" if mc else ""
        dur_str = f", {dur_ms / 1e3:.1f}s" if dur_ms is not None else ""
        log.info(
            "Game #%d over: %s [%s, %d plies%s%s]",
            self.game_id,
            result,
            "Normal" if is_normal else "Ultimate",
            self.step_idx,
            dur_str,
            macro_str,
        )
        eventlog.log_game_end(
            "qt",
            game_id=self.game_id,
            game_type="normal" if is_normal else "ultimate",
            mode=self.session["mode"],
            result=str(result),
            winner=result if result in (X, O) else None,
            plies=self.step_idx,
            duration_ms=dur_ms,
            macro_counts=mc,
        )
        self._clock_timer.stop()  # game over: clocks freeze (review)
        self._update_clock_chips()
        self.board.animate_win_line()  # strike line draws in
        self._chart_fit_all()  # compress the whole curve into view
        # No popup: a prominent "Play Again" button replaces New Game.
        self.play_again_btn.setVisible(True)
        self.new_btn.setVisible(False)
