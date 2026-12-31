# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""Background AI/analysis workers, console trace formatters, and frosted chart view.

Split out of ui.qt_game so GamePage focuses on board/HUD orchestration.
Theme reads go through the live ``ui.qtui`` module (D47).
"""

import time

from PySide6.QtCore import QPoint, QRect, Qt, QThread, Signal
from PySide6.QtGui import QColor, QPainter, QPen

import eventlog
from az import rustinfer
from engines.ai import analyze_position, az_policy_priors, get_ai_move, move_text
from session.SBA import REASON_TEXT, alphazero_engine_label, log, t
from ui import qtui
from ui.qt_chart import ChartView
from ui.qt_widgets import EndfieldPage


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
