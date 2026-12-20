# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""Engine Lab page: live telemetry for the native AlphaZero inference stack.

Every number on this page is measured on this machine, never hard-coded: the
forward latencies and the per-op GPU timestamp breakdown come from the native
worker's ``bench`` op (``vkCmdWriteTimestamp`` around every dispatch), and the
priors / fresh-search times from timed round trips through
``session.alphazero_telemetry``. The page exists to make the native work
visible — backend, device, conv path, the cost of each layer, and the
throughput it reaches.
"""

import time

from PySide6.QtCore import QRect, Qt, QThread, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from session.SBA import (
    alphazero_runtime,
    alphazero_telemetry,
    aznet_flops_per_sample,
    aznet_param_count,
    t,
)
from ui import qtui
from ui.qt_widgets import EndfieldPage, _deck_button


class MeterBar(QWidget):
    """One horizontal telemetry bar. Colours are read from ``qtui.PAL`` at
    paint time, so a live theme switch repaints it correctly."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._frac = 0.0
        self.setFixedHeight(10)
        self.setMinimumWidth(100)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_fraction(self, frac):
        self._frac = max(0.0, min(1.0, float(frac)))
        self.update()

    def fraction(self):
        return self._frac

    def paintEvent(self, event):
        p = QPainter(self)
        r = self.rect()
        p.fillRect(r, QColor(qtui.PAL["bar_bg"]))
        w = int(round(r.width() * self._frac))
        if w > 0:
            p.fillRect(QRect(r.x(), r.y(), w, r.height()), QColor(qtui.PAL["bar_signal"]))
        p.setPen(QPen(QColor(qtui.PAL["frame"]), 1))
        p.setBrush(Qt.NoBrush)
        p.drawRect(r.adjusted(0, 0, -1, -1))
        p.end()


class _TelemetryWorker(QThread):
    """Run the live profile off the UI thread (the worker spawn + a few dozen
    forwards take ~0.3–0.5 s and must not freeze the page)."""

    done = Signal(object)
    failed = Signal(str)

    def run(self):
        try:
            self.done.emit(alphazero_telemetry())
        except Exception as e:  # noqa: BLE001 - the page shows whatever went wrong
            self.failed.emit(str(e))


class EnginePage(EndfieldPage):
    """The Engine Lab: what runs AlphaZero, and what it costs per layer."""

    back_requested = Signal()
    BACKDROP = "static/backgrounds/survey-dark.svg"
    IKB_BACKDROP = "static/backgrounds/survey-ikb.svg"

    def __init__(self):
        super().__init__()
        self.setObjectName("pageEngine")
        self._info = alphazero_runtime("ultimate")
        self._data = None
        self._worker = None
        self._dispatch_count = 0
        self._build_ui()
        self.refresh_stack()

    # ------------------------------------------------------------------ build

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.addWidget(qtui.make_stripe())
        top = QHBoxLayout()
        title = QLabel("Engine Lab — 引擎實驗室")
        title.setObjectName("title")
        top.addWidget(title)
        top.addStretch(1)
        back = _deck_button(t("Back to Menu", "返回選單"))
        back.setObjectName("ghost")
        back.clicked.connect(self.back_requested.emit)
        top.addWidget(back)
        root.addLayout(top)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setContentsMargins(4, 4, 12, 4)
        lay.setSpacing(10)

        lay.addWidget(qtui.deck_label("// NATIVE STACK — 原生推論堆疊", size=11, accent=True))
        lay.addWidget(self._build_stack_card())

        head = QHBoxLayout()
        head.addWidget(
            qtui.deck_label("// MEASURED ON THIS GPU — 本機即時量測", size=11, accent=True)
        )
        head.addStretch(1)
        self.status_lbl = QLabel("")
        self.status_lbl.setObjectName("muted")
        self.status_lbl.setFont(qtui._mono_font(11))
        head.addWidget(self.status_lbl)
        head.addSpacing(8)
        self.run_btn = _deck_button(t("Run profile", "重新量測"))
        self.run_btn.clicked.connect(self._on_run)
        head.addWidget(self.run_btn)
        lay.addLayout(head)
        lay.addWidget(self._build_stats_card())

        lay.addWidget(
            qtui.deck_label(
                "// PER-OP GPU TIMESTAMPS · BATCH 256 — 逐層耗時（GPU 時間戳）",
                size=11,
                accent=True,
            )
        )
        lay.addWidget(self._build_ops_card())
        lay.addStretch(1)
        scroll.setWidget(body)
        root.addWidget(scroll, 1)

    def _build_stack_card(self):
        card = QFrame()
        card.setObjectName("card")
        grid = QGridLayout(card)
        grid.setContentsMargins(12, 10, 12, 10)
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(6)
        self._stack_rows = []
        for row, _key in enumerate(("device", "conv", "graph", "model")):
            key_lbl = QLabel("")
            key_lbl.setObjectName("muted")
            val_lbl = QLabel("")
            val_lbl.setFont(qtui._mono_font(12))
            val_lbl.setWordWrap(True)
            grid.addWidget(key_lbl, row, 0, Qt.AlignTop)
            grid.addWidget(val_lbl, row, 1)
            self._stack_rows.append((key_lbl, val_lbl))
        grid.setColumnMinimumWidth(0, 150)
        grid.setColumnStretch(1, 1)
        return card

    def _build_stats_card(self):
        card = QFrame()
        card.setObjectName("card")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(8)
        row = QHBoxLayout()
        row.setSpacing(24)
        self.stat_fwd = self._stat_block()
        self.stat_tf = self._stat_block()
        self.stat_search = self._stat_block()
        self.stat_priors = self._stat_block()
        for block in (self.stat_fwd, self.stat_tf, self.stat_search, self.stat_priors):
            row.addWidget(block[0], 1)
        lay.addLayout(row)
        self.detail_lbl = QLabel("")
        self.detail_lbl.setObjectName("muted")
        self.detail_lbl.setFont(qtui._mono_font(11))
        self.detail_lbl.setWordWrap(True)
        lay.addWidget(self.detail_lbl)
        return card

    def _stat_block(self):
        """(widget, value_label, unit_label, caption_label) — big display
        number, mono unit on the baseline, muted bilingual caption below."""
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        val = QLabel("—")
        val.setFont(qtui._display_font(32))
        unit = QLabel("")
        unit.setObjectName("muted")
        unit.setFont(qtui._mono_font(12))
        row.addWidget(val)
        row.addWidget(unit, 0, Qt.AlignBottom)
        row.addStretch(1)
        lay.addLayout(row)
        cap = QLabel("")
        cap.setObjectName("muted")
        cap.setFont(qtui._mono_font(11))
        cap.setWordWrap(True)
        lay.addWidget(cap)
        return w, val, unit, cap

    def _build_ops_card(self):
        card = QFrame()
        card.setObjectName("card")
        self._ops_grid = QGridLayout(card)
        self._ops_grid.setContentsMargins(12, 10, 12, 10)
        self._ops_grid.setHorizontalSpacing(24)
        self._ops_grid.setVerticalSpacing(5)
        self._ops_placeholder = QLabel(
            t(
                "No profile yet — press Run profile above.",
                "尚未量測 — 按上方「重新量測」。",
            )
        )
        self._ops_placeholder.setObjectName("muted")
        self._ops_grid.addWidget(self._ops_placeholder, 0, 0, 1, 2)
        self._op_bars = []
        return card

    # ------------------------------------------------------------------ state

    def refresh_stack(self):
        """Rebuild the NATIVE STACK facts from the probe (+ live dispatch count)."""
        info = self._info
        busy = self._worker is not None and self._worker.isRunning()
        self.run_btn.setEnabled(info is not None and not busy)
        busy = self._worker is not None and self._worker.isRunning()
        self.run_btn.setEnabled(info is not None and not busy)
        if info is None:
            keys = [
                t("Device", "裝置"),
                t("Conv path", "卷積路徑"),
                t("Graph", "計算圖"),
                t("Model", "模型"),
            ]
            vals = [
                t("native worker unavailable", "原生 worker 不可用"),
                "—",
                "—",
                "—",
            ]
            for (k_lbl, v_lbl), k, v in zip(self._stack_rows, keys, vals, strict=True):
                k_lbl.setText(k)
                v_lbl.setText(v)
            return
        backend = info.get("backend") or "native"
        device = info.get("device") or "unknown"
        coop = bool(info.get("coopmat"))
        ch = info.get("channels") or 128
        blk = info.get("blocks") or 5
        if backend == "vulkan":
            device_txt = f"{device} · Vulkan"
            conv_txt = (
                "fp16×fp16→fp32 · cooperative matrix 16×16×16 · subgroup 64"
                if coop
                else "fp32 kernels (cooperative matrix not active)"
            )
            graph_txt = "BatchNorm folded at load · 1 command buffer"
        else:
            device_txt = f"{device} · {backend}"
            conv_txt = f"{backend} kernels (no cooperative matrix)"
            graph_txt = f"{backend} forward"
        if self._dispatch_count:
            graph_txt += f" · {self._dispatch_count} dispatches / forward"
        flops = aznet_flops_per_sample(ch, blk)
        params = aznet_param_count(ch, blk)
        model_txt = (
            f"{ch}ch × {blk} blocks · {params:,} params · "
            f"{flops / 1e6:.1f} MFLOP / sample ({flops * 256 / 1e9:.1f} GFLOP @ batch 256)"
        )
        facts = [
            (t("Device", "裝置"), device_txt),
            (t("Conv path", "卷積路徑"), conv_txt),
            (t("Graph", "計算圖"), graph_txt),
            (t("Model", "模型"), model_txt),
        ]
        for (k_lbl, v_lbl), (k, v) in zip(self._stack_rows, facts, strict=True):
            k_lbl.setText(k)
            v_lbl.setText(v)

    def ensure_profile(self):
        """Auto-run on first entry: the page is useless without numbers."""
        if self._data is not None or not self._can_run():
            return
        if self._worker is not None and self._worker.isRunning():
            return
        self._on_run()

    def _can_run(self):
        return self._info is not None

    def _on_run(self):
        if not self._can_run():
            return
        if self._worker is not None and self._worker.isRunning():
            return
        self.run_btn.setEnabled(False)
        self.status_lbl.setText(t("profiling…", "量測中…"))
        worker = _TelemetryWorker(self)
        worker.done.connect(self._on_done)
        worker.failed.connect(self._on_failed)
        worker.finished.connect(self._reap)
        self._worker = worker
        worker.start()

    def stop(self):
        """Join the worker on window close (QThread must outlive its run)."""
        w = self._worker
        if w is not None and w.isRunning():
            w.wait(3000)

    def _reap(self):
        worker = self.sender()
        if worker is self._worker:
            self._worker = None
        if worker is not None:
            worker.deleteLater()

    def _on_done(self, data):
        if data is None:
            self._on_failed(t("native worker unavailable", "原生 worker 不可用"))
            return
        self._apply_telemetry(data)

    def _on_failed(self, message):
        self.run_btn.setEnabled(self._can_run())
        self.status_lbl.setText(t("profile failed: ", "量測失敗：") + message)

    def _apply_telemetry(self, data):
        """Fill every readout from one alphazero_telemetry() result."""
        self._data = data
        rows = data.get("batches") or []
        info = data.get("info") or self._info or {}
        coop = bool(info.get("coopmat"))
        backend = info.get("backend") or "native"
        conv = "fp16 coopmat" if coop else ("fp32" if backend == "vulkan" else backend)

        b256 = next((r for r in rows if r["batch"] == 256), rows[-1] if rows else None)
        if b256 is not None:
            _, v, u, cap = self.stat_fwd
            v.setText(f"{b256['ms']:.2f}")
            u.setText("ms")
            cap.setText(t("Forward · batch 256 · end-to-end", "前向推論 · 批次 256 · 端到端"))
            _, v, u, cap = self.stat_tf
            v.setText(f"{b256['tflops']:.1f}")
            u.setText("TFLOP/s")
            cap.setText(t(f"Achieved · {conv}", f"實測 · {conv}"))
            ops = b256["ops"]
            self._dispatch_count = len(ops)
            self._fill_ops(ops)
        _, v, u, cap = self.stat_search
        v.setText(f"{data['search_ms']:.2f}")
        u.setText("ms")
        cap.setText(t(f"Search · {data['sims']} sims", f"搜索 · {data['sims']} 次模擬"))
        _, v, u, cap = self.stat_priors
        v.setText(f"{data['priors_ms']:.2f}")
        u.setText("ms")
        cap.setText(t("Priors · 1 network forward", "先驗 · 1 次網路前向"))

        parts = [f"b{r['batch']} {r['ms']:.2f} ms" for r in rows]
        if rows:
            parts.append(f"{data['sims_per_sec'] / 1000:.1f}k sims/s")
            parts.append(f"{data['params']:,} params")
        self.detail_lbl.setText(" · ".join(parts))
        self.refresh_stack()
        self.run_btn.setEnabled(self._can_run())
        self.status_lbl.setText(
            t(
                f"measured {time.strftime('%H:%M:%S')}",
                f"量測於 {time.strftime('%H:%M:%S')}",
            )
        )

    def _fill_ops(self, ops):
        """Replace the placeholder with one row per dispatch, two columns.

        The widest op sets the bar scale; percentages are shares of the kernel
        total (the sum of the dispatch timestamps)."""
        grid = self._ops_grid
        while grid.count():
            item = grid.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self._op_bars = []
        if not ops:
            lbl = QLabel(
                t(
                    "This backend does not report per-dispatch timestamps.",
                    "此後端不提供逐層時間戳。",
                )
            )
            lbl.setObjectName("muted")
            grid.addWidget(lbl, 0, 0, 1, 2)
            return
        total = sum(ms for _, ms in ops) or 1.0
        peak = max(ms for _, ms in ops) or 1.0
        half = (len(ops) + 1) // 2
        for idx, (name, ms) in enumerate(ops):
            row, col = (idx % half, 0) if idx < half else (idx - half, 1)
            cell = QWidget()
            h = QHBoxLayout(cell)
            h.setContentsMargins(0, 0, 0, 0)
            h.setSpacing(8)
            n_lbl = qtui.deck_label(name, size=11)
            n_lbl.setMinimumWidth(118)
            n_lbl.setMaximumWidth(118)
            bar = MeterBar()
            bar.set_fraction(ms / peak)
            ms_lbl = QLabel(f"{ms:.3f}")
            ms_lbl.setFont(qtui._mono_font(11))
            ms_lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            ms_lbl.setMinimumWidth(48)
            pct_lbl = QLabel(f"{ms / total * 100:.1f}%")
            pct_lbl.setObjectName("muted")
            pct_lbl.setFont(qtui._mono_font(11))
            pct_lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            pct_lbl.setMinimumWidth(44)
            h.addWidget(n_lbl)
            h.addWidget(bar, 1)
            h.addWidget(ms_lbl)
            h.addWidget(pct_lbl)
            grid.addWidget(cell, row, col)
            self._op_bars.append(bar)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
