# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""Menu and Settings pages.

Split out of ui.qtui (H2). Theme reads (ACTIVE_THEME, THEME_LABELS, PAL)
go through the live ``qtui`` module so the tests' direct module rebinds and
live set_theme switches keep working (D47).
"""

import contextlib

from PySide6.QtCore import QSettings, QThread, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from engines.ai import cfg_engine, save_engine_config
from session.SBA import (
    AI_OPTIONS,
    ai_options_annotated,
    ai_options_for,
    alphazero_benchmark,
    alphazero_engine_label,
    alphazero_model_label,
    alphazero_runtime,
    new_session,
    t,
)
from ui import qtui
from ui.qt_widgets import EndfieldPage, NativeBanner, _deck_button


# Last native measurement of this process (None until the user measures).
# Kept per-process on purpose: a number measured on another GPU/session must
# not be shown as if it were live.
_NN_MEASURED = None
_ORPHAN_THREADS = []


def _az_model_status_text(include_engine=True):
    """One-line readout of the active Ultimate AlphaZero weights + engine.

    `include_engine=False` drops the engine suffix when the caller already
    prints it on its own line (the Settings inference card)."""
    label = t("AlphaZero model", "AlphaZero 模型")
    info = alphazero_model_label("ultimate")
    if info is None:
        return f"{label}: {t('none installed', '尚未安裝')}"
    engine = alphazero_engine_label("ultimate") if include_engine else None
    suffix = f" · {engine}" if engine else ""
    return f"{label}: {info}{suffix}"


def _engine_eyebrow_text():
    """Menu eyebrow: engine count + the native layers that really run here.

    'NATIVE VULKAN NN' is claimed only when the native worker's ready banner
    reports the Vulkan backend; otherwise the line stays as it was (probe is
    cached per exe/weights signature, so this costs no extra spawn)."""
    parts = [f"{len(AI_OPTIONS)} ENGINES", "NATIVE C ENGINE"]
    info = alphazero_runtime("ultimate")
    if info is not None and info.get("backend") == "vulkan":
        parts.append("NATIVE VULKAN NN")
    return " │ ".join(parts)


class _NNBenchWorker(QThread):
    """Run the live NN measurement off the UI thread (the first spawn of the
    native worker takes ~0.2 s and would otherwise freeze the page)."""

    done = Signal(object)
    failed = Signal(str)

    def run(self):
        try:
            self.done.emit(alphazero_benchmark())
        except Exception as e:  # noqa: BLE001 - the page shows whatever went wrong
            self.failed.emit(str(e))


class MenuPage(EndfieldPage):
    start_requested = Signal(object)
    settings_requested = Signal()
    lab_requested = Signal()
    GIANT_TEXT = "UTTT"
    BACKDROP = "static/backgrounds/survey-dark.svg"
    IKB_BACKDROP = "static/backgrounds/survey-ikb.svg"

    def __init__(self):
        super().__init__()
        self.setObjectName("pageMenu")
        self._build_ui()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.addWidget(qtui.make_stripe())
        # endfield pairing — wide-cap eyebrow on top, bold CN title below
        root.addWidget(qtui.deck_label("// ULTIMATE TIC TAC TOE", size=11))
        title = QLabel(t("Ultimate Tic Tac Toe", "終極井字棋"))
        title.setObjectName("title")
        root.addWidget(title)
        # real numbers only (endfield-ui rule): engines from AI_OPTIONS, and
        # the native NN layer only when the probe says it is what runs
        self.engine_eyebrow = qtui.deck_label(_engine_eyebrow_text(), size=12)
        eye_row = QHBoxLayout()
        eye_row.addWidget(self.engine_eyebrow)
        eye_row.addStretch(1)
        self.lab_btn = _deck_button(t("Engine Lab", "引擎實驗室"))
        self.lab_btn.setObjectName("ghost")
        self.lab_btn.clicked.connect(self.lab_requested.emit)
        eye_row.addWidget(self.lab_btn)
        root.addLayout(eye_row)
        root.addSpacing(2)
        # Persistent diagnosis (not only the Start-time dialog): a package
        # missing a native binary looks perfectly healthy until the moment it
        # is used, and Normal mode only fails on the first move.
        self.native_banner = NativeBanner()
        root.addWidget(self.native_banner)
        root.addWidget(qtui.deck_label(f"// {t('GAME SETUP', '遊戲設定')}", size=11, accent=True))
        root.addWidget(self._build_setup_card())
        root.addStretch(1)
        self._update_visibility()

    def refresh_engine_status(self):
        """Re-read the engine identity on page entry: a rebuilt `sba_debug`
        finished in another window should show up without a restart."""
        self.engine_eyebrow.setText(_engine_eyebrow_text())
        self.az_model_label.setText(_az_model_status_text())

    def _field_row(self, label_text, widget):
        """One muted label (fixed width) + its control, endfield style."""
        row_widget = QWidget()
        row_widget.setObjectName("fieldRow")
        row = QHBoxLayout(row_widget)
        row.setContentsMargins(0, 0, 0, 0)
        lab = QLabel(label_text)
        lab.setObjectName("muted")
        lab.setWordWrap(True)
        lab.setMinimumWidth(320)
        lab.setMaximumWidth(360)
        row.addWidget(lab, 0)
        row.addWidget(widget, 1)
        return row_widget, lab

    def _build_setup_card(self):
        """The game-setup card: type/mode/first-player fields, engine levels,
        the two strength sliders, the clock, assistant switches and the
        start/settings row."""
        card = QFrame()
        card.setObjectName("card")
        card_lay = QVBoxLayout(card)
        card_lay.setSpacing(8)

        self.game_type = qtui._deck_combo()
        self.game_type.addItem(t("Normal Tic Tac Toe", "普通井字棋"), "normal")
        self.game_type.addItem(t("Ultimate Tic Tac Toe", "終極井字棋"), "ultimate")
        self.game_type.currentIndexChanged.connect(lambda _: self._update_visibility())
        card_lay.addWidget(self._field_row(t("Game Type", "遊戲類型"), self.game_type)[0])

        self.mode = qtui._deck_combo()
        self.mode.addItem(t("Player vs Player (PvP)", "玩家對玩家 (PvP)"), "pvp")
        self.mode.addItem(t("Player vs Computer (PvC)", "玩家對電腦 (PvC)"), "pvc")
        self.mode.addItem(t("Computer vs Computer (CvC)", "電腦對戰 (CvC)"), "cvc")
        self.mode.currentIndexChanged.connect(lambda _: self._update_visibility())
        card_lay.addWidget(self._field_row(t("Mode", "模式"), self.mode)[0])

        self.first = qtui._deck_combo()
        self.first.addItem(t("You move first — X", "你先手 — X"), "human")
        self.first.addItem(t("Computer moves first — O", "電腦先手 — O"), "computer")
        self.first.currentIndexChanged.connect(lambda _: self._update_visibility())
        self.first_row, _ = self._field_row(t("First Player", "先手"), self.first)
        card_lay.addWidget(self.first_row)

        self.ai_x = qtui._deck_combo()
        for key, label in ai_options_annotated("ultimate").items():
            self.ai_x.addItem(label, key)
        self.ai_x.currentIndexChanged.connect(self._update_visibility)
        self.ai_x_row, _ = self._field_row(t("Player X — AI Level", "玩家 X — AI 等級"), self.ai_x)
        card_lay.addWidget(self.ai_x_row)

        self.ai_o = qtui._deck_combo()
        for key, label in ai_options_annotated("ultimate").items():
            self.ai_o.addItem(label, key)
        self.ai_o.currentIndexChanged.connect(self._update_visibility)
        self.ai_o_row, self.ai_o_label = self._field_row(
            t("Player O — AI Level", "玩家 O — AI 等級"), self.ai_o
        )
        card_lay.addWidget(self.ai_o_row)

        self.mcts = QSlider(Qt.Horizontal)
        self.mcts.setRange(200, 30000)  # the C engine makes big budgets affordable
        self.mcts.setSingleStep(100)
        self.mcts.setValue(800)
        mcts_widget, self.mcts_spin = self._slider_row(self.mcts, step=100)
        self.mcts_row, _ = self._field_row(t("MCTS Strength", "MCTS 強度"), mcts_widget)
        card_lay.addWidget(self.mcts_row)

        self.mm_depth = QSlider(Qt.Horizontal)
        self.mm_depth.setRange(2, 12)
        self.mm_depth.setValue(4)
        mm_widget, self.mm_depth_spin = self._slider_row(self.mm_depth, step=1)
        self.mm_depth_row, _ = self._field_row(
            t("Minimax Depth (Ultimate)", "Minimax 深度（終極模式）"),
            mm_widget,
        )
        card_lay.addWidget(self.mm_depth_row)

        # Go-style clock — main time, then byo-yomi periods (N × T s)
        self.clock_preset = qtui._deck_combo()
        self.clock_preset.addItem(t("No clock", "不計時"), "off")
        self.clock_preset.addItem(t("Blitz: 3 min + 3×10s", "快棋：3 分 + 3×10 秒"), "blitz")
        self.clock_preset.addItem(t("Rapid: 5 min + 3×20s", "快速：5 分 + 3×20 秒"), "rapid")
        self.clock_preset.addItem(
            t("Classical: 10 min + 5×30s", "古典：10 分 + 5×30 秒"), "classical"
        )
        card_lay.addWidget(
            self._field_row(
                t("Clock (main + byo-yomi)", "計時（主時限 + 讀秒）"), self.clock_preset
            )[0]
        )

        self.assistant = QCheckBox(t("AI Assistant", "AI 助手"))
        self.assistant.setChecked(True)
        card_lay.addWidget(self.assistant)

        # AZNet policy heat on the empty cells — dormant until a trained
        # model exists (models/az_ultimate.safetensors), harmless when off.
        self.policy_heat = QCheckBox(t("Assistant policy heat (AZ)", "助手策略熱圖（AZ）"))
        self.policy_heat.setChecked(True)
        card_lay.addWidget(self.policy_heat)

        self.az_model_label = QLabel(_az_model_status_text())
        self.az_model_label.setObjectName("muted")
        self.az_model_label.setWordWrap(True)
        card_lay.addWidget(self.az_model_label)

        self.reduce_anim = QCheckBox(t("Reduce Motion (no animations)", "減少動態（停用動畫）"))
        settings = QSettings("SBA", "SBA")
        self.reduce_anim.setChecked(settings.value("reduce_motion", False, type=bool))
        self.reduce_anim.toggled.connect(
            lambda c: QSettings("SBA", "SBA").setValue("reduce_motion", c)
        )
        card_lay.addWidget(self.reduce_anim)

        card_lay.addSpacing(10)

        start_row = QHBoxLayout()
        start_row.setSpacing(0)  # the pair interlocks across a shared seam
        start_btn = _deck_button(t("Start Game", "開始遊戲"), primary=True, slant="r")
        start_btn.clicked.connect(self._on_start)
        start_row.addWidget(start_btn, 1)
        settings_btn = _deck_button(t("Settings", "設定"), slant="l")
        settings_btn.setObjectName("ghost")
        settings_btn.clicked.connect(self.settings_requested.emit)
        start_row.addWidget(settings_btn)
        card_lay.addLayout(start_row)
        return card

    def _slider_row(self, slider, step=1):
        """Pair a slider with a range-clamped QSpinBox for exact numeric input."""
        wrapper = QWidget()
        wrapper.setObjectName("fieldRow")
        lay = QHBoxLayout(wrapper)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        spin = QSpinBox()
        spin.setRange(slider.minimum(), slider.maximum())
        spin.setSingleStep(step)
        spin.setValue(slider.value())
        spin.setFixedWidth(124 if slider.maximum() >= 1000 else 84)
        slider.valueChanged.connect(spin.setValue)
        spin.valueChanged.connect(slider.setValue)
        lay.addWidget(slider, 1)
        lay.addWidget(spin)
        return wrapper, spin

    def _update_visibility(self):
        mode = self.mode.currentData()
        game_type = self.game_type.currentData()
        is_ult = game_type == "ultimate"
        self.first_row.setVisible(mode == "pvc")
        self.ai_x_row.setVisible(mode == "cvc")
        self.ai_o_row.setVisible(mode in ("pvc", "cvc"))
        # capability matrix (D65): the engine menus follow the board size —
        # the MCTS family has no Normal backend
        opts = ai_options_for(game_type)
        # The labels, not just the keys: an engine this install cannot run is
        # marked in the dropdown so the choice is visibly unavailable before
        # Start, rather than failing in a worker after the board exists.
        labelled = ai_options_annotated(game_type)
        fallbacks = {"ultimate": ("Minimax", "MCTS"), "normal": ("Minimax", "Minimax")}[game_type]
        for combo, fallback in ((self.ai_x, fallbacks[0]), (self.ai_o, fallbacks[1])):
            cur = combo.currentData()
            combo.blockSignals(True)
            combo.clear()
            for key, label in labelled.items():
                combo.addItem(label, key)
            combo.setCurrentIndex(
                max(0, list(opts).index(cur)) if cur in opts else list(opts).index(fallback)
            )
            combo.blockSignals(False)
        # Show each search-parameter slider only when an active engine uses it.
        # Normal 3x3 MCTS uses the simulation budget; Minimax depth is Ultimate-only.
        active_ais = (
            [self.ai_o.currentData()]
            if mode == "pvc"
            else ([self.ai_x.currentData(), self.ai_o.currentData()] if mode == "cvc" else [])
        )
        _mm = {"Minimax", "Minimax Pro"}
        _no_budget = {"Random", "Basic", "Minimax", "Minimax Pro", "Solver"}
        self.mcts_row.setVisible(any(a not in _no_budget for a in active_ais))
        self.mm_depth_row.setVisible(is_ult and any(a in _mm for a in active_ais))
        if mode == "pvc":
            label = (
                t("Computer (X) — AI Level", "電腦 (X) — AI 等級")
                if self.first.currentData() == "computer"
                else t("Computer (O) — AI Level", "電腦 (O) — AI 等級")
            )
        else:
            label = t("Player O — AI Level", "玩家 O — AI 等級")
        self.ai_o_label.setText(label)

    def showEvent(self, event):
        super().showEvent(event)
        self._update_visibility()

    def _on_start(self):
        s = new_session()
        s["game_type"] = self.game_type.currentData()
        s["mode"] = self.mode.currentData()
        s["first_player"] = self.first.currentData()
        s["ai_x"] = self.ai_x.currentData()
        s["ai_o"] = self.ai_o.currentData()
        if s["mode"] == "pvc":
            s["ai_x"] = s["ai_o"]
        s["mcts"] = self.mcts.value()
        s["minimax_depth"] = self.mm_depth.value()
        s["assistant_enabled"] = self.assistant.isChecked()
        s["policy_heat"] = self.policy_heat.isChecked()
        s["clock"] = qtui.CLOCK_PRESETS.get(self.clock_preset.currentData())
        self.start_requested.emit(s)


class SettingsPage(EndfieldPage):
    back_requested = Signal()
    BACKDROP = "static/backgrounds/survey-dark.svg"
    IKB_BACKDROP = "static/backgrounds/survey-ikb.svg"

    KEY_LABELS = {
        "c_rollout_pattern": ("Pattern rollout", "Pattern 變體"),
        "experimental_engines": ("Experimental engines", "實驗性演算法"),
        "rollout_heuristic": ("Heuristic rollouts", "啟發式 rollout"),
        "tree_reuse": ("Tree reuse", "跨手重用搜尋樹"),
        "dynamic_uct": ("Dynamic UCT", "動態 UCT 探索"),
        "opening_book": ("Opening book", "開局書"),
        "micro_tablebase": ("Micro tablebase", "micro 殘局表"),
        "multithreaded": ("Multithreaded MCTS", "多執行緒 MCTS"),
        "symmetry": ("Symmetry dedup", "根節點對稱性歸約"),
        "use_lmr": ("LMR", "LMR 剪枝"),
        "use_killers": ("Killer heuristic", "殺手棋啟發"),
        "use_aspiration": ("Aspiration windows", "期望視窗"),
        "use_eval_ordering": ("Eval root ordering", "根節點評估排序"),
    }

    # Functional grouping: (deck title, zh subtitle, hint en, hint zh,
    # [switch keys]). Every key lives in the [engine] section of config.toml;
    # the numeric knobs are attached to their matching deck via GROUP_SPINS.
    GROUPS = [
        (
            "MCTS SEARCH",
            "MCTS 搜尋行為",
            "Tuning for the MCTS family (MCTS / RAVE / GRAVE / Flat MCTS). "
            "Heuristic vs pattern rollouts (pattern is a research variant at "
            "~4.4x cost); symmetry dedup is root-only on MCTS/RAVE; multithreaded "
            "parallelizes MCTS/RAVE/GRAVE roots and the assistant analysis "
            "(Flat MCTS stays single-threaded); workers caps the thread count "
            "(0 = auto-detect CPU cores, max 32).",
            "MCTS 家族（MCTS／RAVE／GRAVE／Flat MCTS）的搜尋調整。"
            "啟發式或 Pattern rollout（Pattern 為研究變體，約 4.4 倍成本）；"
            "對稱性歸約只在 MCTS／RAVE 根節點；多執行緒並行 MCTS／RAVE／GRAVE "
            "根節點與助手分析（Flat MCTS 維持單執行緒）；執行緒數上限由 workers "
            "決定（0 = 自動偵測 CPU 核心，上限 32）。",
            [
                "rollout_heuristic",
                "c_rollout_pattern",
                "tree_reuse",
                "dynamic_uct",
                "symmetry",
                "multithreaded",
                "experimental_engines",
            ],
        ),
        (
            "MINIMAX PRO",
            "Minimax Pro 設定",
            "Minimax and Minimax Pro only: the micro tablebase feeds the static "
            "evaluator; LMR, killers, aspiration and root ordering accelerate "
            "Pro; the time cap bounds each Pro move.",
            "僅影響 Minimax 與 Minimax Pro：micro 殘局表供靜態評估使用；"
            "LMR、殺手棋、期望視窗與根節點排序加速 Pro；時間上限約束 Pro 每步。",
            [
                "micro_tablebase",
                "use_lmr",
                "use_killers",
                "use_aspiration",
                "use_eval_ordering",
            ],
        ),
        (
            "OPENING BOOK",
            "開局書",
            "Curated opening plies returned before searching: Basic, Minimax, "
            "Minimax Pro and the MCTS family use it; Random, Flat MCTS, Solver "
            "and AlphaZero ignore it.",
            "搜尋前直接回傳的策展開局手：Basic、Minimax、Minimax Pro 與 MCTS 家族"
            "會使用；Random、Flat MCTS、Solver 與 AlphaZero 不使用。",
            ["opening_book"],
        ),
        (
            "AI ASSISTANT",
            "AI 助手",
            "Simulation budget per position for the game page's Best Moves "
            "analysis; re-read on every analysis trigger.",
            "對局頁「最佳著法」分析每個局面的模擬數；每次觸發分析時重讀。",
            [],
        ),
    ]

    GROUP_SPINS = {
        "MCTS SEARCH": ("workers",),
        "MINIMAX PRO": ("pro_time_ms",),
        "AI ASSISTANT": ("assistant_sims",),
    }

    # key -> (en label, zh label, widget attr, lo, hi, step)
    SPIN_ROWS = {
        "workers": ("C MCTS threads", "C MCTS 執行緒數", "workers_spin", 0, 32, 1),
        "pro_time_ms": (
            "Minimax Pro time cap (ms)",
            "Minimax Pro 每步時限（毫秒）",
            "pro_time_spin",
            100,
            60000,
            500,
        ),
        "assistant_sims": (
            "Best Moves analysis sims",
            "最佳著法分析模擬數",
            "assistant_sims_spin",
            200,
            30000,
            100,
        ),
    }

    def __init__(self):
        super().__init__()
        self.setObjectName("pageSettings")
        self._build_ui()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 8, 16, 12)
        root.setSpacing(10)
        root.addWidget(qtui.make_stripe())
        top = QHBoxLayout()
        title = QLabel("Settings — 設定")
        title.setObjectName("title")
        top.addWidget(title)
        top.addStretch(1)
        self.back_btn = _deck_button(t("Back to Menu", "返回選單"))
        self.back_btn.setObjectName("ghost")
        self.back_btn.clicked.connect(self.back_requested.emit)
        top.addWidget(self.back_btn)
        root.addLayout(top)
        root.addWidget(self._build_interface_card())
        root.addWidget(self._build_inference_card())
        root.addWidget(qtui.deck_label("ENGINE SWITCHES // config.toml"))
        root.addWidget(self._build_switch_panel(), 1)
        root.addLayout(self._build_button_row())

    def _build_interface_card(self):
        """Interface & play pickers (theme, chart slope, rewind continuation).
        Each combo applies the moment it changes: qtui.set_theme and friends
        repaint the open pages and persist to config.toml — no restart."""
        card = QFrame()
        card.setObjectName("card")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(6)
        head = QHBoxLayout()
        head.addWidget(qtui.deck_label("INTERFACE & PLAY"))
        sub = QLabel(t("Interface & play", "介面與對局"))
        sub.setObjectName("muted")
        head.addSpacing(8)
        head.addWidget(sub)
        head.addStretch(1)
        lay.addLayout(head)
        hint = QLabel(
            t(
                "Theme, chart slope colours and rewind continuation switch live "
                "and are saved to config.toml.",
                "佈景主題、曲線方向配色與回退後續行方式即時切換，並保存到 config.toml。",
            )
        )
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        lay.addWidget(hint)
        self.lang_combo = qtui._deck_combo()
        self.lang_combo.activated.connect(self._on_language_chosen)
        self.theme_combo = qtui._deck_combo()
        # activated (a user choice only): showing the live theme on page
        # entry must not re-apply it
        self.theme_combo.activated.connect(self._on_theme_chosen)
        self.chart_dir_combo = qtui._deck_combo()
        self.chart_dir_combo.activated.connect(self._on_chart_dir_chosen)
        self.rewind_combo = qtui._deck_combo()
        self.rewind_combo.activated.connect(self._on_rewind_chosen)
        rows = (
            ("Language — 介面語言", self.lang_combo),
            ("Theme — 佈景主題", self.theme_combo),
            ("Chart slope — 曲線方向配色", self.chart_dir_combo),
            ("After rewind — 回退後續行", self.rewind_combo),
        )
        for label, combo in rows:
            row = QHBoxLayout()
            row.setSpacing(12)
            lab = QLabel(label)
            lab.setObjectName("muted")
            lab.setMinimumWidth(230)
            lab.setWordWrap(True)
            row.addWidget(lab)
            combo.setMinimumWidth(320)
            combo.setMaximumWidth(520)
            row.addWidget(combo, 1)
            row.addStretch(0)
            lay.addLayout(row)
        self.lang_hint = QLabel("")
        self.lang_hint.setObjectName("muted")
        self.lang_hint.setWordWrap(True)
        lay.addWidget(self.lang_hint)
        self.sync_language_combo()
        self.sync_theme_combo()
        self.sync_chart_dir_combo()
        self.sync_rewind_combo()
        return card

    def _build_inference_card(self):
        """What really runs AlphaZero's network + a live measurement button.

        Every value shown comes from the native worker's ready banner or a
        timed round trip against it — no hard-coded performance claims."""
        card = QFrame()
        card.setObjectName("card")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(6)
        head = QHBoxLayout()
        head.addWidget(qtui.deck_label("INFERENCE"))
        sub = QLabel("Inference engine — 推理引擎")
        sub.setObjectName("muted")
        head.addSpacing(8)
        head.addWidget(sub)
        head.addStretch(1)
        self.nn_bench_btn = _deck_button(t("Measure NN speed", "量測 NN 速度"))
        self.nn_bench_btn.clicked.connect(self._on_measure_nn)
        head.addWidget(self.nn_bench_btn)
        lay.addLayout(head)
        self.az_model_label = QLabel(_az_model_status_text(include_engine=False))
        self.az_model_label.setObjectName("muted")
        self.az_model_label.setWordWrap(True)
        lay.addWidget(self.az_model_label)
        self.nn_engine_label = QLabel("")
        self.nn_engine_label.setObjectName("muted")
        self.nn_engine_label.setWordWrap(True)
        lay.addWidget(self.nn_engine_label)
        self.nn_measured_label = QLabel("")
        self.nn_measured_label.setObjectName("muted")
        self.nn_measured_label.setWordWrap(True)
        lay.addWidget(self.nn_measured_label)
        self._nn_bench_worker = None
        self.sync_inference_card()
        return card

    def sync_inference_card(self):
        """Refresh the inference card from the probe + the last measurement."""
        if hasattr(self, "az_model_label"):
            # engine identity has its own line below — do not print it twice
            self.az_model_label.setText(_az_model_status_text(include_engine=False))
        info = alphazero_runtime("ultimate")
        engine = alphazero_engine_label("ultimate")
        busy = self._nn_bench_worker is not None and self._nn_bench_worker.isRunning()
        label = t("Engine", "引擎")
        if info is not None:
            self.nn_engine_label.setText(f"{label}: {engine}")
            self.nn_bench_btn.setEnabled(not busy)
        elif engine is not None:
            fallback = t("native worker unavailable", "原生 worker 不可用")
            self.nn_engine_label.setText(f"{label}: {engine} · {fallback}")
            self.nn_bench_btn.setEnabled(False)
        else:
            self.nn_engine_label.setText(f"{label}: {t('unavailable', '不可用')}")
            self.nn_bench_btn.setEnabled(False)
        self._render_nn_measure()

    def _render_nn_measure(self):
        r = _NN_MEASURED
        label = t("Measured", "量測值")
        if r is None:
            state = t("not yet — press Measure", "尚未量測 — 按「量測 NN 速度」")
            self.nn_measured_label.setText(f"{label}: {state}")
        else:
            text = f"priors {r['priors_ms']:.2f} ms · {r['sims']} sims {r['search_ms']:.2f} ms"
            self.nn_measured_label.setText(f"{label}: {text}")

    def _on_measure_nn(self):
        if self._nn_bench_worker is not None and self._nn_bench_worker.isRunning():
            return
        self.nn_bench_btn.setEnabled(False)
        self.nn_measured_label.setText(t("Measuring…", "量測中…"))
        worker = _NNBenchWorker(self)
        worker.done.connect(self._on_nn_bench_done)
        worker.failed.connect(self._on_nn_bench_failed)
        worker.finished.connect(self._reap_nn_bench)
        self._nn_bench_worker = worker
        worker.start()

    def _on_nn_bench_done(self, result):
        global _NN_MEASURED
        _NN_MEASURED = result
        self._render_nn_measure()
        self.nn_bench_btn.setEnabled(alphazero_runtime("ultimate") is not None)

    def _on_nn_bench_failed(self, message):
        self.nn_measured_label.setText(t("Measure failed", "量測失敗") + ": " + message)
        self.nn_bench_btn.setEnabled(alphazero_runtime("ultimate") is not None)

    def stop(self):
        worker = self._nn_bench_worker
        if worker is not None and worker.isRunning():
            worker.requestInterruption()
            if not worker.wait(3000):
                # Detach from parent QObject so Qt does not abort on teardown
                # while a blocking native call finishes in the background.
                with contextlib.suppress(RuntimeError, TypeError):
                    worker.disconnect()
                worker.setParent(None)
                _ORPHAN_THREADS.append(worker)
                worker.finished.connect(
                    lambda w=worker: _ORPHAN_THREADS.remove(w) if w in _ORPHAN_THREADS else None
                )
        self._nn_bench_worker = None

    def _reap_nn_bench(self):
        worker = self.sender()
        if worker is self._nn_bench_worker:
            self._nn_bench_worker = None
        if worker is not None:
            worker.deleteLater()

    def sync_language_combo(self):
        """List supported i18n languages (en / zh-Hans / zh-Hant) with active selected."""
        import i18n

        combo = self.lang_combo
        combo.blockSignals(True)
        combo.clear()
        for code in i18n.LANGUAGES:
            combo.addItem(i18n.LANGUAGE_LABELS[code], code)
        combo.setCurrentIndex(max(0, combo.findData(i18n.get_language())))
        combo.blockSignals(False)

    def _on_language_chosen(self, index):
        import i18n

        code = self.lang_combo.itemData(index)
        if code:
            i18n.set_language(code, persist=True)
            self.lang_hint.setText(i18n.tr("settings.language_hint"))

    def sync_theme_combo(self):
        """List the switchable themes with the live one selected."""
        combo = self.theme_combo
        combo.blockSignals(True)
        combo.clear()
        for name in qtui.switchable_themes():
            combo.addItem(t(*qtui.THEME_LABELS.get(name, (name, name))), name)
        combo.setCurrentIndex(max(0, combo.findData(qtui.ACTIVE_THEME)))
        combo.blockSignals(False)

    def _on_theme_chosen(self, index):
        if not qtui.set_theme(self.theme_combo.itemData(index)):
            self.sync_theme_combo()  # refused: show the theme still active

    def sync_chart_dir_combo(self):
        """List the three slope-colouring modes with the live one selected."""
        combo = self.chart_dir_combo
        combo.blockSignals(True)
        combo.clear()
        for mode in qtui.CHART_DIRECTION_MODES:
            combo.addItem(t(*qtui.CHART_DIRECTION_LABELS[mode]), mode)
        combo.setCurrentIndex(max(0, combo.findData(qtui.chart_direction())))
        combo.blockSignals(False)

    def _on_chart_dir_chosen(self, index):
        mode = self.chart_dir_combo.itemData(index)
        if not qtui.set_chart_direction(mode):
            self.sync_chart_dir_combo()  # refused: show the live mode

    def sync_rewind_combo(self):
        """List the two rewind-continuation modes with the live one selected."""
        combo = self.rewind_combo
        combo.blockSignals(True)
        combo.clear()
        for mode in qtui.REWIND_CONTINUE_MODES:
            combo.addItem(t(*qtui.REWIND_CONTINUE_LABELS[mode]), mode)
        combo.setCurrentIndex(max(0, combo.findData(qtui.rewind_continue())))
        combo.blockSignals(False)

    def _on_rewind_chosen(self, index):
        mode = self.rewind_combo.itemData(index)
        if not qtui.set_rewind_continue(mode):
            self.sync_rewind_combo()  # refused: show the live mode

    def apply_rewind_continue(self):
        """Live-refresh the combo when another page toggled the mode."""
        if hasattr(self, "rewind_combo"):
            self.sync_rewind_combo()

    def _build_switch_panel(self):
        """Scrollable panel: one card per GROUPS deck. The numeric knobs
        (workers / pro_time_ms / assistant_sims) ride inside their matching deck."""
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        panel = QWidget()
        panel_lay = QVBoxLayout(panel)
        panel_lay.setContentsMargins(4, 4, 12, 4)
        panel_lay.setSpacing(12)

        self._checks = {}
        self._cards = {}
        for deck, zh, hint_en, hint_zh, keys in self.GROUPS:
            card = self._build_group_card(deck, zh, (hint_en, hint_zh), keys)
            self._cards[deck] = card
            panel_lay.addWidget(card)

        note = QLabel(
            t(
                "Save writes these switches to config.toml; they are read live, so "
                "they take effect from the next move or analysis — no restart or "
                "new game needed.",
                "按「保存設定」會寫入 config.toml；開關即時讀取，下一步落子或分析即"
                "生效——不需重啟或開新局。",
            )
        )
        note.setObjectName("muted")
        note.setWordWrap(True)
        panel_lay.addWidget(note)
        advanced = QLabel(
            t(
                "Advanced parameters (uct_c, rave_k, tt_max) stay hand-edited in config.toml.",
                "進階參數（uct_c、rave_k、tt_max）仍直接在 config.toml 編輯。",
            )
        )
        advanced.setObjectName("muted")
        advanced.setWordWrap(True)
        panel_lay.addWidget(advanced)
        panel_lay.addStretch(1)
        scroll.setWidget(panel)
        return scroll

    def _build_group_card(self, deck, zh, hint, keys):
        card = QFrame()
        card.setObjectName("card")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(6)
        head = QHBoxLayout()
        head.addWidget(qtui.deck_label(deck))
        sub = QLabel(zh)
        sub.setObjectName("muted")
        head.addSpacing(8)
        head.addWidget(sub)
        head.addStretch(1)
        lay.addLayout(head)
        hint_lbl = QLabel(t(*hint))
        hint_lbl.setObjectName("muted")
        hint_lbl.setWordWrap(True)
        lay.addWidget(hint_lbl)
        for key in keys:
            en, zh_key = self.KEY_LABELS.get(key, (key, key))
            cb = QCheckBox(f"{en} — {zh_key}  [{key}]")
            cb.setChecked(bool(cfg_engine(key, False)))
            lay.addWidget(cb)
            self._checks[key] = cb
        if deck == "AI ASSISTANT":
            eng_row = QHBoxLayout()
            eng_row.setSpacing(12)
            eng_lbl = QLabel(t("Assistant engine", "助手引擎") + "  [assistant_engine]")
            eng_lbl.setObjectName("muted")
            eng_lbl.setFixedWidth(520)
            eng_row.addWidget(eng_lbl)
            combo = qtui._deck_combo()
            combo.addItem("MCTS", "MCTS")
            combo.addItem("AlphaZero (Ultimate)", "AlphaZero")
            combo.setFixedWidth(200)
            cur = str(cfg_engine("assistant_engine", "MCTS"))
            idx = combo.findData(cur)
            combo.setCurrentIndex(idx if idx >= 0 else 0)
            eng_row.addWidget(combo)
            eng_row.addStretch(1)
            self.assistant_engine_combo = combo
            lay.addLayout(eng_row)
        for spin_key in self.GROUP_SPINS.get(deck, ()):
            en, zh_label, attr, lo, hi, step = self.SPIN_ROWS[spin_key]
            lay.addLayout(
                self._build_spin_row(
                    t(en, zh_label) + f"  [{spin_key}]",
                    attr,
                    lo,
                    hi,
                    step,
                    self._safe_int(cfg_engine(spin_key, lo), lo),
                )
            )
        return card

    def _build_spin_row(self, text, attr, lo, hi, step, value):
        """Label + QSpinBox bound to `self.<attr>`; the three numeric engine
        knobs are the same widget with different bounds."""
        row = QHBoxLayout()
        row.setSpacing(12)
        lbl = QLabel(text)
        lbl.setObjectName("muted")
        lbl.setFixedWidth(520)
        lbl.setWordWrap(True)
        row.addWidget(lbl)
        spin = QSpinBox()
        spin.setRange(lo, hi)
        spin.setSingleStep(step)
        spin.setValue(value)
        spin.setFixedWidth(132)
        row.addWidget(spin)
        row.addStretch(1)
        setattr(self, attr, spin)
        return row

    def _build_button_row(self):
        btn_row = QHBoxLayout()
        save = _deck_button(t("Save Settings", "保存設定"), primary=True)
        save.clicked.connect(self._on_save)
        btn_row.addWidget(save)
        reset = _deck_button(t("Restore Defaults", "恢復預設"))
        reset.setObjectName("ghost")
        reset.clicked.connect(self._on_reset)
        btn_row.addWidget(reset)
        btn_row.addStretch(1)
        self.status_lbl = QLabel("")
        self.status_lbl.setObjectName("muted")
        btn_row.addWidget(self.status_lbl)
        return btn_row

    @staticmethod
    def _safe_int(val, default):
        try:
            return int(val)
        except (TypeError, ValueError):
            return default

    def refresh_values(self):
        self.sync_theme_combo()
        self.sync_chart_dir_combo()
        self.sync_rewind_combo()
        for key, cb in self._checks.items():
            cb.setChecked(bool(cfg_engine(key, False)))
        self.workers_spin.setValue(self._safe_int(cfg_engine("workers", 8), 8))
        idx = self.assistant_engine_combo.findData(str(cfg_engine("assistant_engine", "MCTS")))
        self.assistant_engine_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.assistant_sims_spin.setValue(self._safe_int(cfg_engine("assistant_sims", 2000), 2000))
        self.pro_time_spin.setValue(self._safe_int(cfg_engine("pro_time_ms", 8000), 8000))
        self.sync_inference_card()

    def _on_save(self):
        save_engine_config({"engine": self._collect()})
        self.status_lbl.setText(t("Saved to config.toml", "已保存到 config.toml"))

    def _on_reset(self):
        save_engine_config()  # scalar defaults; hand-managed tables are kept
        self.refresh_values()
        qtui.refresh_chart_direction()
        qtui.refresh_rewind_continue()
        self.status_lbl.setText(t("Defaults restored", "已恢復預設"))

    def _collect(self):
        eng = {key: cb.isChecked() for key, cb in self._checks.items()}
        eng["workers"] = self.workers_spin.value()
        eng["assistant_engine"] = str(self.assistant_engine_combo.currentData() or "MCTS")
        eng["assistant_sims"] = self.assistant_sims_spin.value()
        eng["pro_time_ms"] = self.pro_time_spin.value()
        return eng
