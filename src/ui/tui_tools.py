# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""Two-page Textual dashboards for the CLI tools: --bench-tui
and --train-tui.

Page 1 (press `1`) is the parameter form; page 2 (press `2`) is the live
monitor. Start hands the blocking work to a thread worker fed by the
structured callbacks (bench(on_progress=...) / train(on_event=...)) — the
CLI tools keep their rich/CSV output, these apps are a VIEW, not a second
implementation. The footer always shows the key bindings, so the whole
flow works on a bare SSH session with no mouse. Auto-exit is a test hook:
the Pilot smoke needs the app to leave after the work lands.
"""

import contextlib
import os
import sys
import time
import traceback

import eventlog

from rich.markup import escape as _escape_markup
from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import (
    Button,
    DataTable,
    Footer,
    Input,
    ProgressBar,
    RichLog,
    Select,
    Sparkline,
    Static,
)

from session.SBA import ai_options_annotated

HINT_PARAMS = "[TAB] 下一欄 · [ENTER] 開始 · [1] 參數頁 · [2] 進度頁 · [Q] 離開"
HINT_RUN = "[2] 進度頁 · [1] 回參數頁（可調整後重跑） · [Q] 離開"


def _parse_int(raw, default, min_val=1):
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return default
    return max(min_val, val)


def _hint(text):
    return Static(text, classes="hint")


def _crash_log(where, tb):
    """Persist a worker traceback next to the other run artifacts - a
    fullscreen TUI cannot show a scrolling traceback, so the file is the
    durable copy and the RichLog gets a one-line pointer."""
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        # this file lives in src/ui/: two dirnames up to the repo root,
        # where logs/ lives
        path = os.path.join(os.path.dirname(os.path.dirname(here)), "logs", "tui-crash.log")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write("=== %s %s ===\n" % (where, time.strftime("%F %T")))
            f.write(tb)
        eventlog.log_error("tui", category="crash", message=where, detail=tb[-1000:])
        return path
    except Exception:  # noqa: BLE001 - the crash log itself is best-effort;
        return None  # never let diagnostics break the error report


def _field(label, widget, label_id=None):
    """A labelled form row: the flag name alone (300 / 80 / 25) tells an
    SSH user nothing - every input carries a bilingual label. `label_id`
    marks the label for later text swaps (the workers row's hint is
    engine-dependent, see WORKERS_HINTS)."""
    yield Static(label, classes="field-label", id=label_id)
    yield widget


# the workers field is the thread count of the one sba_selfplay exe process
# (D94: the Python mp.Pool self-play engine retired, so there is one meaning).
WORKERS_HINTS = {
    "rust": "遊戲執行緒數（單一 exe 進程）/ threads of one exe process",
}


def engine_note(engine, workers):
    """One-line self-play provenance for the train dashboard's status line
    (honesty: the label states what actually runs — the workers field maps
    onto sba_selfplay's --threads)."""
    return "self-play: rust (%d threads)" % workers


class _Page(Vertical):
    """One full-width page; visibility toggles via the page-visible class."""

    DEFAULT_CSS = """
    _Page { width: 1fr; height: 1fr; padding: 1 2; display: none; }
    _Page.page-visible { display: block; }
    _Page Input { margin-bottom: 1; max-width: 60; }
    _Page Select { margin-bottom: 1; max-width: 60; }
    _Page Button { margin-top: 1; max-width: 30; }
    _Page .hint { color: $text-muted; margin-top: 1; }
    _Page .field-label { color: $text-muted; }
    _Page ProgressBar { margin-bottom: 1; }
    _Page Horizontal.spark { height: 6; }
    _Page Sparkline { width: 1fr; height: 100%; }
    _Page #stats { margin-bottom: 1; color: $text-muted; }
    _Page RichLog { height: 1fr; border: round $primary; }
    """


class BenchTUI(App):
    """Interactive --bench-tui: page 1 = parameters, page 2 = live scores."""

    CSS = """
    Screen { layout: vertical; }
    """
    BINDINGS = [
        Binding("1", "show_params", "參數頁"),
        Binding("2", "show_run", "進度頁"),
        Binding("enter", "start_run", "開始", show=False),
        Binding("q", "quit", "離開"),
    ]
    TITLE = "SBA bench"

    def __init__(
        self,
        games=20,
        iterations=1600,
        game_type="ultimate",
        ai_a=None,
        ai_b=None,
        depth=4,
        auto_exit=False,
    ):
        super().__init__()
        self._cfg = {
            "games": games,
            "iterations": iterations,
            "game_type": game_type,
            "ai_a": ai_a,
            "ai_b": ai_b,
            "depth": depth,
        }
        self._auto_exit = auto_exit
        self._busy = False
        self._worker = None
        self._col_keys = None

    def compose(self) -> ComposeResult:
        gt = self._cfg["game_type"]
        is_normal = gt == "normal"
        engines = [(label, key) for key, label in ai_options_annotated(gt).items()]
        names = {key for _label, key in engines}
        default_a = "Minimax" if is_normal else "MCTS"
        default_b = "Minimax Pro" if is_normal else "MCTS+GRAVE"
        val_a = self._cfg["ai_a"] if self._cfg["ai_a"] in names else default_a
        val_b = self._cfg["ai_b"] if self._cfg["ai_b"] in names else default_b
        with _Page(id="page-params", classes="page-visible"):
            yield Static("[bold]BENCH // 引擎對戰[/bold]")
            yield Select(
                engines,
                value=val_a,
                allow_blank=False,
                prompt="引擎 A / Engine A",
                id="ai-a",
            )
            yield Select(
                engines,
                value=val_b,
                allow_blank=False,
                prompt="引擎 B / Engine B",
                id="ai-b",
            )
            yield from _field(
                "對戰局數 / games", Input(value=str(self._cfg["games"]), type="integer", id="games")
            )
            yield from _field(
                "每步模擬數 / sims per move",
                Input(value=str(self._cfg["iterations"]), type="integer", id="iters"),
            )
            yield Select(
                [("ultimate", "ultimate"), ("normal", "normal")],
                value=self._cfg["game_type"],
                allow_blank=False,
                prompt="棋盤 / Board",
                id="board",
            )
            depths = ["2", "4", "6", "8"]
            cur_depth = str(self._cfg["depth"])
            if cur_depth not in depths:
                depths = sorted({*depths, cur_depth}, key=int)
            yield Select(
                [(d, d) for d in depths],
                value=cur_depth,
                allow_blank=False,
                prompt="Minimax 深度 / depth",
                id="depth",
            )
            yield Button("開始 (ENTER)", id="start", variant="primary")
            yield _hint(HINT_PARAMS)
        with _Page(id="page-run"):
            yield Static("", id="run-title")
            yield ProgressBar(id="bar", show_eta=False)
            yield DataTable(id="scores")
            yield RichLog(id="log", markup=True, wrap=True)
            yield _hint(HINT_RUN)
        yield Footer()

    def on_mount(self):
        table = self.query_one("#scores", DataTable)
        self._col_keys = [
            table.add_column(c) for c in ("A", "B", "game", "A wins", "draws", "B wins", "A score%")
        ]
        table.add_row("", "", "", "", "", "", "", key="bench")
        self.action_show_params()

    def action_show_params(self):
        self.query_one("#page-params", _Page).add_class("page-visible")
        self.query_one("#page-run", _Page).remove_class("page-visible")
        self.query_one("#ai-a", Select).focus()

    def action_show_run(self):
        self.query_one("#page-run", _Page).add_class("page-visible")
        self.query_one("#page-params", _Page).remove_class("page-visible")

    def action_start_run(self):
        # ENTER starts only from the params page (on the run page the key
        # stays free); the _busy guard blocks double-starts
        if self.query_one("#page-params", _Page).has_class("page-visible"):
            self._press_start()

    def _safe_call(self, fn, *args):
        with contextlib.suppress(RuntimeError):
            self.call_from_thread(fn, *args)

    @work(exclusive=True, thread=True)
    def _start_bench(self, cfg):
        try:
            from session.SBA import bench

            rc = bench(
                games=cfg["games"],
                iterations=cfg["iterations"],
                game_type=cfg["game_type"],
                ai_a=cfg["ai_a"],
                ai_b=cfg["ai_b"],
                depth=cfg["depth"],
                seed=12345,
                quiet=True,
                on_progress=lambda ev: self._safe_call(self._on_game, ev),
            )
        except Exception:
            self._safe_call(self._worker_error, "bench", traceback.format_exc())
        else:
            if rc:
                self._safe_call(self._finish_failed, rc)
            else:
                self._safe_call(self._finish)

    def _on_game(self, ev):
        self.action_show_run()
        bar = self.query_one("#bar", ProgressBar)
        if bar.total != ev["total"]:
            bar.total = ev["total"]
        bar.progress = ev["game"]
        table = self.query_one("#scores", DataTable)
        table.update_cell("bench", self._col_keys[0], str(ev["a"]))
        table.update_cell("bench", self._col_keys[1], str(ev["b"]))
        table.update_cell("bench", self._col_keys[2], str(ev["game"]))
        table.update_cell("bench", self._col_keys[3], str(ev["aw"]))
        table.update_cell("bench", self._col_keys[4], str(ev["dw"]))
        table.update_cell("bench", self._col_keys[5], str(ev["bw"]))
        table.update_cell("bench", self._col_keys[6], f"{ev['pct']:.1f}%")
        log = self.query_one("#log", RichLog)
        log.write(
            f"game {ev['game']}/{ev['total']}: "
            f"{ev['a']} {ev['aw']} - {ev['dw']} - {ev['bw']} {ev['b']}"
        )

    def _worker_error(self, where, tb):
        self._busy = False
        path = _crash_log(where, tb)
        log = self.query_one("#log", RichLog)
        log.write(
            "[bold red]worker crashed — details in %s[/bold red]"
            % _escape_markup(str(path or "the terminal"))
        )
        log.write(_escape_markup(tb))
        if self._auto_exit:
            self.exit()

    def _finish(self):
        self._busy = False
        self.query_one("#log", RichLog).write("[bold green]done[/bold green]")
        if self._auto_exit:
            self.exit()

    def _finish_failed(self, rc):
        self._busy = False
        self.query_one("#log", RichLog).write(f"[bold red]bench failed (exit {rc})[/bold red]")
        if self._auto_exit:
            self.exit()

    def on_select_changed(self, event: Select.Changed):
        """Board switch rebuilds the engine menus (D65 capability matrix:
        the MCTS family has no Normal backend)."""
        if event.select.id != "board" or event.value not in ("ultimate", "normal"):
            return
        opts = [(label, key) for key, label in ai_options_annotated(event.value).items()]
        valid_keys = {key for _label, key in opts}
        fallbacks = {"ultimate": ("MCTS", "MCTS+GRAVE"), "normal": ("Minimax", "Minimax Pro")}[
            event.value
        ]
        for sel_id, fallback in (("#ai-a", fallbacks[0]), ("#ai-b", fallbacks[1])):
            sel = self.query_one(sel_id, Select)
            cur = sel.value if sel.value in valid_keys else fallback
            sel.set_options(opts)
            sel.value = cur

    def on_button_pressed(self, event: Button.Pressed):
        if event.button.id == "start":
            self._press_start()

    def on_input_submitted(self, _event: Input.Submitted):
        self.action_start_run()

    def _press_start(self):
        if self._busy:
            return
        self._busy = True
        try:
            cfg = dict(self._cfg)
            cfg["games"] = _parse_int(self.query_one("#games", Input).value, 1, 1)
            cfg["iterations"] = _parse_int(self.query_one("#iters", Input).value, 1, 1)
            cfg["game_type"] = self.query_one("#board", Select).value
            cfg["depth"] = _parse_int(self.query_one("#depth", Select).value, 4, 1)
            cfg["ai_a"] = self.query_one("#ai-a", Select).value
            cfg["ai_b"] = self.query_one("#ai-b", Select).value
            self.query_one("#run-title", Static).update(
                f"{cfg['ai_a']} vs {cfg['ai_b']} · {cfg['game_type']} · "
                f"{cfg['games']} 局 · {cfg['iterations']} sims/move"
            )
            self.query_one("#log", RichLog).clear()
            self.action_show_run()
            self._worker = self._start_bench(cfg)
        except Exception:
            self._busy = False
            raise


class TrainTUI(App):
    """Interactive --train-tui: page 1 = parameters, page 2 = the live run
    (progress, loss/win-rate sparklines, milestones)."""

    CSS = """
    Screen { layout: vertical; }
    """
    BINDINGS = [
        Binding("1", "show_params", "參數頁"),
        Binding("2", "show_run", "進度頁"),
        Binding("enter", "start_run", "開始", show=False),
        Binding("q", "quit", "離開"),
    ]
    TITLE = "SBA train"

    def __init__(
        self,
        games=300,
        sims=80,
        workers=1,
        eval_every=25,
        eval_games=20,
        channels=128,
        blocks=5,
        stage=2,
        ckpt_every=25,
        resume=None,
        model_path=None,
        csv_path=None,
        auto_exit=False,
    ):
        super().__init__()
        # model_path defaults to a DASHBOARD-ONLY slot: a stray TUI run must
        # never checkpoint over the campaign's canonical model file
        self._cfg = {
            "games": games,
            "sims": sims,
            "workers": workers,
            "eval_every": eval_every,
            "eval_games": eval_games,
            "channels": channels,
            "blocks": blocks,
            "stage": stage,
            "ckpt_every": ckpt_every,
            "resume": resume,
            "model_path": model_path or "models/az_ult_tui.safetensors",
            "csv_path": csv_path,
        }
        self._auto_exit = auto_exit
        self._busy = False
        self._worker = None
        self._loss_hist = []
        self._wr_hist = []
        self._stats_text = ""
        # resolved ONCE at on_mount with train()'s auto semantics; until
        # then "auto" is the honest placeholder (train() would arbitrate
        # itself). The resolved engine is what _start_train passes on, so
        # the displayed provenance is the engine that runs.
        self._engine = "auto"

    def compose(self) -> ComposeResult:
        with _Page(id="page-params", classes="page-visible"):
            yield Static("[bold]TRAIN // 兩階段配方[/bold]")
            yield Static("", id="engine-note", classes="hint")
            yield from _field(
                "訓練局數 / games（尺度曲線：600/2000/6000）",
                Input(value=str(self._cfg["games"]), type="integer", id="games"),
            )
            yield from _field(
                "每步模擬數 / sims（stage 1 通常 800）",
                Input(value=str(self._cfg["sims"]), type="integer", id="sims"),
            )
            yield from _field(
                "平行進程數 / workers（各持一份 GPU 模型；>4 可能觸發 GPU 驅動重置）",
                Input(value=str(self._cfg["workers"]), type="integer", id="workers"),
                label_id="workers-label",
            )
            yield from _field(
                "eval 頻率 / eval every N games（長跑建議調高）",
                Input(value=str(self._cfg["eval_every"]), type="integer", id="eval-every"),
            )
            stage_opts = [("stage 2 (neural)", "2"), ("stage 1 (pure MCTS)", "1")]
            cur_stage = str(self._cfg["stage"])
            if cur_stage not in {"1", "2"}:
                cur_stage = "2"
            yield Select(
                stage_opts,
                value=cur_stage,
                prompt="階段 / stage（1 純 MCTS 自對弈 → 2 神經網路）",
                id="stage",
            )
            yield Input(
                value=self._cfg["resume"] or "",
                placeholder="resume ckpt path (optional)",
                id="resume",
            )
            yield Input(
                value=self._cfg["model_path"] or "", placeholder="model path (optional)", id="model"
            )
            yield from _field(
                "checkpoint 頻率 / ckpt every N games",
                Input(value=str(self._cfg["ckpt_every"]), type="integer", id="ckpt-every"),
            )
            yield Input(
                value=self._cfg["csv_path"] or "", placeholder="csv path (optional)", id="csv"
            )
            yield Button("開始 (ENTER)", id="start", variant="primary")
            yield _hint(HINT_PARAMS)
        with _Page(id="page-run"):
            yield Static("", id="run-title")
            yield ProgressBar(id="bar", show_eta=False)
            yield Horizontal(
                Static("[bold]loss[/bold]"),
                Sparkline(id="loss-spark"),
                Static("[bold]win%[/bold]"),
                Sparkline(id="wr-spark"),
            )
            yield Static("", id="stats")
            yield RichLog(id="log", markup=True, wrap=True)
            yield _hint(HINT_RUN)
        yield Footer()

    def on_mount(self):
        from az import rustselfplay

        # provenance: resolve the engine ONCE with the same auto
        # semantics train() uses, then label the dashboard from THAT
        # resolution - and _start_train passes the resolved engine on, so
        # the note cannot drift from the engine that actually runs.
        engine, exe = rustselfplay.resolve_engine("auto", None)
        self._engine = engine
        note = engine_note(engine, self._cfg["workers"])
        if exe is None:
            note = "self-play: rust (sba_selfplay not built — python dev.py build)"
        self.query_one("#engine-note", Static).update(note)
        self.query_one("#workers-label", Static).update(WORKERS_HINTS[engine])
        self.action_show_params()

    def action_show_params(self):
        self.query_one("#page-params", _Page).add_class("page-visible")
        self.query_one("#page-run", _Page).remove_class("page-visible")
        self.query_one("#games", Input).focus()

    def action_show_run(self):
        self.query_one("#page-run", _Page).add_class("page-visible")
        self.query_one("#page-params", _Page).remove_class("page-visible")

    def action_start_run(self):
        # ENTER starts only from the params page (on the run page the key
        # stays free); the _busy guard blocks double-starts
        if self.query_one("#page-params", _Page).has_class("page-visible"):
            self._press_start()

    def _safe_call(self, fn, *args):
        with contextlib.suppress(RuntimeError):
            self.call_from_thread(fn, *args)

    @work(exclusive=True, thread=True)
    def _start_train(self, cfg):
        try:
            from az import alphazero

            alphazero.train(
                alphazero.TrainCfg(
                    game_type="ultimate",
                    games=cfg["games"],
                    sims=cfg["sims"],
                    workers=cfg["workers"],
                    # the engine resolved at mount, not a second auto - the
                    # dashboard's engine note must be the engine that runs
                    selfplay_engine=self._engine,
                    eval_every=cfg["eval_every"],
                    channels=cfg["channels"],
                    blocks=cfg["blocks"],
                    stage=cfg["stage"],
                    resume=cfg["resume"],
                    save_path=cfg["model_path"],
                    csv_path=cfg["csv_path"],
                    ckpt_every=cfg["ckpt_every"],
                    quiet=True,
                ),
                hooks=alphazero.TrainHooks(on_event=lambda ev: self._safe_call(self._on_event, ev)),
            )
        except Exception:
            self._safe_call(self._worker_error, "train", traceback.format_exc())
        else:
            self._safe_call(self._finish)

    def _on_event(self, ev):
        if ev["type"] == "eval_start":
            self.query_one("#stats", Static).update(
                f"eval gauge running since game {ev['game']} — the progress bar waits for it"
            )
            return
        if ev["type"] == "game":
            self.action_show_run()
            bar = self.query_one("#bar", ProgressBar)
            if bar.total != ev["games"]:
                bar.total = ev["games"]
            bar.progress = ev["game"]
            self._loss_hist.append(ev["loss"])
            self._loss_hist = self._loss_hist[-200:]
            ev_eval = ev.get("eval")
            if ev_eval:
                w, d, loss = ev_eval
                self._wr_hist.append(100.0 * (w + 0.5 * d) / max(1, w + d + loss))
                self._wr_hist = self._wr_hist[-200:]
                self.query_one("#log", RichLog).write(
                    f"[bold]eval[/bold] game {ev['game']}: win={w} "
                    f"draw={d} loss={loss} "
                    f"({100.0 * (w + 0.5 * d) / max(1, w + d + loss):.0f}%)"
                )
            self.query_one("#loss-spark", Sparkline).data = self._loss_hist
            self.query_one("#wr-spark", Sparkline).data = self._wr_hist
            self._stats_text = (
                f"game {ev['game']}/{ev['games']} · "
                f"stage {ev['stage']} · lr {ev['lr']:.2e} · "
                f"temp {ev['temp']:.2f} · "
                f"positions {ev['positions']} · "
                f"{ev['elapsed']:.0f}s"
            )
            self.query_one("#stats", Static).update(self._stats_text)
        elif ev["type"] == "ckpt":
            self.query_one("#log", RichLog).write(
                f"[yellow]checkpoint -> {_escape_markup(str(ev['path']))}[/yellow]"
            )
        elif ev["type"] == "saved":
            self.query_one("#log", RichLog).write(
                f"[bold green]saved -> {_escape_markup(str(ev['path']))}[/bold green]"
            )

    def _worker_error(self, where, tb):
        self._busy = False
        path = _crash_log(where, tb)
        log = self.query_one("#log", RichLog)
        log.write(
            "[bold red]worker crashed — details in %s[/bold red]"
            % _escape_markup(str(path or "the terminal"))
        )
        log.write(_escape_markup(tb))
        if self._auto_exit:
            self.exit()

    def _finish(self):
        self._busy = False
        self.query_one("#log", RichLog).write("[bold green]done[/bold green]")
        if self._auto_exit:
            self.exit()

    def on_button_pressed(self, event: Button.Pressed):
        if event.button.id == "start":
            self._press_start()

    def on_input_submitted(self, _event: Input.Submitted):
        self.action_start_run()

    def _press_start(self):
        if self._busy:
            return
        self._busy = True
        try:
            cfg = dict(self._cfg)
            cfg["games"] = _parse_int(self.query_one("#games", Input).value, 1, 1)
            cfg["sims"] = _parse_int(self.query_one("#sims", Input).value, 1, 1)
            cfg["workers"] = _parse_int(self.query_one("#workers", Input).value, 1, 1)
            cfg["eval_every"] = _parse_int(self.query_one("#eval-every", Input).value, 99, 1)
            cfg["ckpt_every"] = _parse_int(self.query_one("#ckpt-every", Input).value, 25, 0)
            cfg["stage"] = _parse_int(self.query_one("#stage", Select).value, 2, 1)
            cfg["resume"] = self.query_one("#resume", Input).value or None
            cfg["model_path"] = self.query_one("#model", Input).value or self._cfg["model_path"]
            cfg["csv_path"] = self.query_one("#csv", Input).value or None
            self.query_one("#run-title", Static).update(
                f"stage {cfg['stage']} · {cfg['games']} 局 · "
                f"{cfg['sims']} sims/move · workers {cfg['workers']}"
            )
            self.query_one("#log", RichLog).clear()
            self.action_show_run()
            self._worker = self._start_train(cfg)
        except Exception:
            self._busy = False
            raise


def _parse_int_flag(flag, default, args):
    from session import SBA

    raw = SBA._flag_value(flag, default, args)
    try:
        return int(raw)
    except (TypeError, ValueError):
        print(f"error: invalid integer for {flag}: {raw!r}", file=sys.stderr)
        raise SystemExit(2) from None


def run_bench(args):
    """--bench-tui handler: the same flags as --bench, ignored defaults kept."""
    from session import SBA

    app = BenchTUI(
        games=_parse_int_flag("--games", 20, args),
        iterations=_parse_int_flag("--iters", 1600, args),
        game_type="normal" if "--normal" in args else "ultimate",
        ai_a=SBA._flag_arg("--ai-a", args),
        ai_b=SBA._flag_arg("--ai-b", args),
        depth=_parse_int_flag("--depth", 4, args),
    )
    app.run()


def run_train(args):
    """--train-tui handler: the same flags as --train-az."""
    from session import SBA

    app = TrainTUI(
        games=_parse_int_flag("--games", 300, args),
        sims=_parse_int_flag("--sims", 80, args),
        workers=_parse_int_flag("--workers", 1, args),
        eval_every=_parse_int_flag("--eval-every", 25, args),
        eval_games=_parse_int_flag("--eval-games", 20, args),
        channels=_parse_int_flag("--channels", 128, args),
        blocks=_parse_int_flag("--blocks", 5, args),
        stage=_parse_int_flag("--stage", 2, args),
        resume=SBA._flag_arg("--resume", args),
        model_path=SBA._flag_arg("--model-path", args),
        csv_path=SBA._flag_arg("--csv", args),
    )
    app.run()
