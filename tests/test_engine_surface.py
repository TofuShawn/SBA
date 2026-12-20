# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""Surfacing the native AlphaZero engine in the UI.

The Vulkan/CoopMat engine is only a claim until the UI names what actually
ran — these tests pin the pipeline end to end: the ready banner the Rust
worker prints, the Python probe that caches it (no second spawn), the session
labels, and every place the frontends show them (menu eyebrow, model status
line, settings inference card + live measurement, post-move status line, TUI
menu note).
"""

import asyncio
import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("TERM", "xterm-256color")

import pytest  # noqa: E402

from az import rustinfer  # noqa: E402
from az.rustbridge import RustUltimateGame  # noqa: E402
from engines import ai  # noqa: E402
from session import SBA  # noqa: E402

# Synthetic device: no test here needs (or runs on) real hardware. The banner
# fields are pinned against the Rust `ready_banner` unit test in sba_debug.rs.
_TEST_DEVICE = "Test GPU"
_VULKAN_INFO = {
    "backend": "vulkan",
    "device": _TEST_DEVICE,
    "coopmat": True,
    "channels": 128,
    "blocks": 5,
}
_VULKAN_LABEL = f"Vulkan · {_TEST_DEVICE} · fp16 CoopMat"


def _banner(backend="vulkan", device=_TEST_DEVICE, coopmat=True, channels=128, blocks=5):
    """One `sba_debug serve` stdout ready line: a single JSON object + newline,
    same keys/types as `ready_banner()` in src/sba-core/src/sba_debug.rs."""
    return (
        json.dumps(
            {
                "type": "ready",
                "channels": channels,
                "blocks": blocks,
                "backend": backend,
                "device": device,
                "coopmat": coopmat,
            }
        )
        + "\n"
    )


def _fake_exe_and_weights(tmp_path):
    exe = tmp_path / "sba_debug.exe"
    exe.write_bytes(b"")
    w = tmp_path / "az_ultimate.safetensors"
    w.write_bytes(b"x")
    return exe, w


class _Done:
    def __init__(self, stdout="", stderr="", returncode=0):
        self.stdout = stdout
        self.stderr = stderr
        self.returncode = returncode


# -- ready banner -> probe cache ---------------------------------------------


def test_runtime_info_reads_backend_device_and_coopmat_from_the_banner(monkeypatch, tmp_path):
    exe, w = _fake_exe_and_weights(tmp_path)
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        return _Done(stdout=_banner())

    monkeypatch.setattr(rustinfer.subprocess, "run", fake_run)
    info = rustinfer.runtime_info(str(w), exe=str(exe))
    assert info == _VULKAN_INFO
    # the probe cache answers the second call: no second spawn
    assert rustinfer.runtime_info(str(w), exe=str(exe)) == info
    assert len(calls) == 1


def test_runtime_info_is_none_when_the_worker_cannot_start(monkeypatch, tmp_path):
    exe, w = _fake_exe_and_weights(tmp_path)
    monkeypatch.setattr(
        rustinfer.subprocess,
        "run",
        lambda cmd, **kw: _Done(stderr="vulkan init failed: loader unavailable\n", returncode=4),
    )
    assert rustinfer.runtime_info(str(w), exe=str(exe)) is None


def test_old_banner_without_backend_fields_still_parses(monkeypatch, tmp_path):
    """An older sba_debug prints only channels/blocks: the probe still
    succeeds and runtime_info reports the fields it has, no invented ones."""
    exe, w = _fake_exe_and_weights(tmp_path)
    monkeypatch.setattr(
        rustinfer.subprocess,
        "run",
        lambda cmd, **kw: _Done(stdout='{"type":"ready","channels":8,"blocks":1}\n'),
    )
    assert rustinfer.probe_runtime(str(w), exe=str(exe)) == (True, None)
    info = rustinfer.runtime_info(str(w), exe=str(exe))
    assert info["backend"] is None and info["device"] is None and info["coopmat"] is False


# -- live measurement ---------------------------------------------------------


class _FakeClient:
    def __init__(self):
        self.priors = 0
        self.searches = []

    def policy_priors(self, game):
        self.priors += 1
        return {}

    def search(self, game, sims=800, tree_reuse=None):
        self.searches.append((sims, tree_reuse))
        return (0, 0)


def test_benchmark_warms_up_then_times_priors_and_fresh_search():
    client = _FakeClient()
    out = rustinfer.benchmark(None, sims=64, priors_runs=4, search_runs=2, client=client, game=1)
    assert client.priors == 3 + 4  # 3 warm-up calls, then the measured ones
    # tree reuse off: the measurement is the cost of a FRESH position
    assert client.searches == [(64, False), (64, False)]
    assert out["sims"] == 64 and out["priors_runs"] == 4 and out["search_runs"] == 2
    assert out["priors_ms"] >= 0.0 and out["search_ms"] >= 0.0


# -- session labels -----------------------------------------------------------


@pytest.fixture
def _native_weights(tmp_path, monkeypatch):
    """Point the session helpers at a tmp checkpoint + exe without a real
    binary: runtime_info itself is monkeypatched at the rustinfer edge."""
    models = tmp_path / "models"
    models.mkdir()
    (models / "az_ultimate.safetensors").write_bytes(b"x")
    monkeypatch.setattr(SBA, "ROOT", str(tmp_path))
    monkeypatch.setattr(rustinfer, "find_exe", lambda root=None: str(tmp_path / "sba_debug.exe"))


def test_engine_label_names_backend_device_and_coopmat(_native_weights, monkeypatch):
    monkeypatch.setattr(
        rustinfer,
        "runtime_info",
        lambda weights, exe=None: dict(_VULKAN_INFO),
    )
    assert SBA.alphazero_runtime("ultimate")["backend"] == "vulkan"
    assert SBA.alphazero_engine_label("ultimate") == _VULKAN_LABEL


def test_engine_label_fp32_vulkan_and_burn_fallbacks(_native_weights, monkeypatch):
    monkeypatch.setattr(
        rustinfer,
        "runtime_info",
        lambda weights, exe=None: {"backend": "vulkan", "device": _TEST_DEVICE, "coopmat": False},
    )
    assert SBA.alphazero_engine_label("ultimate") == f"Vulkan · {_TEST_DEVICE}"
    monkeypatch.setattr(
        rustinfer,
        "runtime_info",
        lambda weights, exe=None: {"backend": "burn/wgpu", "device": "Default", "coopmat": False},
    )
    assert SBA.alphazero_engine_label("ultimate") == "burn/wgpu · Default"


def test_engine_label_falls_back_to_torch_then_none(_native_weights, monkeypatch):
    monkeypatch.setattr(rustinfer, "runtime_info", lambda weights, exe=None: None)
    monkeypatch.setattr(SBA.importlib.util, "find_spec", lambda name: object())
    assert SBA.alphazero_engine_label("ultimate") == "torch"
    monkeypatch.setattr(SBA.importlib.util, "find_spec", lambda name: None)
    assert SBA.alphazero_engine_label("ultimate") is None
    assert SBA.alphazero_engine_label("normal") is None


# -- Qt frontend --------------------------------------------------------------


def _qapp():
    try:
        pytest.importorskip("PySide6")
        from PySide6.QtWidgets import QApplication
    except ImportError as exc:  # pragma: no cover - GL-less environments
        pytest.skip(f"PySide6/OpenGL stack unavailable: {exc}")
    return QApplication.instance() or QApplication([])


@pytest.fixture
def _vulkan_ui(monkeypatch):
    """Both Qt pages see a Vulkan + CoopMat engine, with no probe spawn."""
    import ui.qt_pages as qt_pages

    info = dict(_VULKAN_INFO)
    monkeypatch.setattr(qt_pages, "alphazero_runtime", lambda gt="ultimate": info)
    monkeypatch.setattr(
        qt_pages,
        "alphazero_engine_label",
        lambda gt="ultimate": _VULKAN_LABEL,
    )
    monkeypatch.setattr(
        qt_pages, "alphazero_model_label", lambda gt="ultimate": "128ch×5 · b5289b4b"
    )
    monkeypatch.setattr(qt_pages, "_NN_MEASURED", None)
    monkeypatch.setattr(SBA, "alphazero_report", lambda gt: None)  # no probe from the menu decor
    return info


def test_menu_eyebrow_and_model_line_name_the_native_engine(_vulkan_ui):
    _qapp()
    from ui.qtui import MenuPage

    page = MenuPage()
    assert page.engine_eyebrow.text() == "8 ENGINES │ NATIVE C ENGINE │ NATIVE VULKAN NN"
    line = page.az_model_label.text()
    assert "128ch×5 · b5289b4b" in line
    assert _VULKAN_LABEL in line


def test_menu_eyebrow_does_not_claim_vulkan_without_it(_vulkan_ui, monkeypatch):
    _qapp()
    import ui.qt_pages as qt_pages
    from ui.qtui import MenuPage

    monkeypatch.setattr(qt_pages, "alphazero_runtime", lambda gt="ultimate": None)
    monkeypatch.setattr(qt_pages, "alphazero_engine_label", lambda gt="ultimate": None)
    assert MenuPage().engine_eyebrow.text() == "8 ENGINES │ NATIVE C ENGINE"


def test_settings_inference_card_shows_engine_then_live_measurement(_vulkan_ui):
    _qapp()
    import ui.qt_pages as qt_pages

    page = qt_pages.SettingsPage()
    assert _VULKAN_LABEL in page.nn_engine_label.text()
    assert page.nn_bench_btn.isEnabled()
    assert "not yet" in page.nn_measured_label.text()

    page._on_nn_bench_done(
        {"priors_ms": 0.5, "search_ms": 10.68, "sims": 800, "priors_runs": 15, "search_runs": 3}
    )
    measured = page.nn_measured_label.text()
    assert "priors 0.50 ms" in measured and "800 sims 10.68 ms" in measured
    assert page.nn_bench_btn.isEnabled()

    # the measurement is per-process state shared by later SettingsPage instances
    assert "priors 0.50 ms" in qt_pages.SettingsPage().nn_measured_label.text()


def test_settings_inference_card_disables_measure_without_native_worker(_vulkan_ui, monkeypatch):
    _qapp()
    import ui.qt_pages as qt_pages

    monkeypatch.setattr(qt_pages, "alphazero_runtime", lambda gt="ultimate": None)
    monkeypatch.setattr(qt_pages, "alphazero_engine_label", lambda gt="ultimate": "torch")
    page = qt_pages.SettingsPage()
    assert "torch" in page.nn_engine_label.text()
    assert not page.nn_bench_btn.isEnabled()


def test_settings_measure_failure_is_shown_and_button_recovers(_vulkan_ui):
    _qapp()
    import ui.qt_pages as qt_pages

    page = qt_pages.SettingsPage()
    page._on_nn_bench_failed("vulkan init failed")
    assert "vulkan init failed" in page.nn_measured_label.text()
    assert page.nn_bench_btn.isEnabled()


def test_bench_worker_emits_done_or_failure(monkeypatch):
    _qapp()
    import ui.qt_pages as qt_pages

    monkeypatch.setattr(
        qt_pages,
        "alphazero_benchmark",
        lambda: {"priors_ms": 1.0, "search_ms": 2.0, "sims": 800},
    )
    got = []
    w = qt_pages._NNBenchWorker()
    w.done.connect(got.append)
    w.run()
    assert got and got[0]["priors_ms"] == 1.0

    def boom():
        raise RuntimeError("vulkan init failed")

    monkeypatch.setattr(qt_pages, "alphazero_benchmark", boom)
    errs = []
    w2 = qt_pages._NNBenchWorker()
    w2.failed.connect(errs.append)
    w2.run()
    assert errs == ["vulkan init failed"]


def test_alphazero_done_line_names_backend_and_sims(monkeypatch):
    _qapp()
    import ui.qt_game as qt_game

    monkeypatch.setattr(
        qt_game,
        "alphazero_engine_label",
        lambda gt="ultimate": _VULKAN_LABEL,
    )
    line = qt_game._thinking_done_text({"engine": "AlphaZero", "budget": 800}, 0.421)
    assert line == f"AlphaZero · {_VULKAN_LABEL} · 800 sims · 0.42 s"
    # other engines keep the short form
    other = qt_game._thinking_done_text({"engine": "MCTS"}, 1.24)
    assert other.startswith("MCTS ") and other.endswith("1.2s")


# -- engine hooks --------------------------------------------------------------


def test_alphazero_emits_a_leading_progress_tick(monkeypatch):
    """The search is one synchronous request; one leading tick lets the game
    page show engine + budget while it runs."""
    g = RustUltimateGame()
    monkeypatch.setattr(ai, "alphazero_move", lambda game, budget: (0, 0))
    events = []
    assert ai.get_ai_move(g, "AlphaZero", 800, on_progress=events.append) == (0, 0)
    assert events == [{"it": 0, "iterations": 800}]


# -- TUI frontend ---------------------------------------------------------------


def _whole_native(monkeypatch):
    from az import rustbridge
    from engines import cengine

    monkeypatch.setattr(rustbridge, "available", lambda: True)
    monkeypatch.setattr(cengine, "available", lambda engine=False: True)
    monkeypatch.setattr(SBA, "alphazero_report", lambda gt: None)


def test_tui_menu_names_the_native_nn_engine(monkeypatch):
    pytest.importorskip("textual")
    import ui.tui as tui_mod

    _whole_native(monkeypatch)
    monkeypatch.setattr(
        tui_mod,
        "alphazero_runtime",
        lambda gt="ultimate": dict(_VULKAN_INFO),
    )
    monkeypatch.setattr(
        tui_mod,
        "alphazero_engine_label",
        lambda gt="ultimate": _VULKAN_LABEL,
    )
    monkeypatch.setattr(
        tui_mod, "alphazero_model_label", lambda gt="ultimate": "128ch×5 · b5289b4b"
    )

    async def _run():
        app = tui_mod.SBATUI()
        async with app.run_test(size=(110, 40)) as pilot:
            await pilot.pause()
            note = app.screen.query_one("#nn-engine")
            assert note.display is True
            text = str(note.render())
            assert _VULKAN_LABEL in text
            assert "128ch×5 · b5289b4b" in text

    asyncio.run(_run())


def test_tui_engine_note_hidden_without_native_worker(monkeypatch):
    pytest.importorskip("textual")
    import ui.tui as tui_mod

    _whole_native(monkeypatch)
    monkeypatch.setattr(tui_mod, "alphazero_runtime", lambda gt="ultimate": None)

    async def _run():
        app = tui_mod.SBATUI()
        async with app.run_test(size=(110, 40)) as pilot:
            await pilot.pause()
            note = app.screen.query_one("#nn-engine")
            assert note.display is False

    asyncio.run(_run())


# -- Engine Lab: analysis + profile op + page ----------------------------------


def test_aznet_param_and_flop_formulas():
    """The displayed model size comes from these formulas, so pin them:
    128ch x 5 blocks is 1,607,770 params / 245,121,680 FLOPs per sample."""
    assert SBA.aznet_param_count(128, 5) == 1_607_770
    assert SBA.aznet_flops_per_sample(128, 5) == 245_121_680
    # smaller networks shrink monotonically (a 32ch/3-block net is ~16x fewer flops)
    assert SBA.aznet_flops_per_sample(32, 3) < SBA.aznet_flops_per_sample(128, 5)
    assert SBA.aznet_param_count(32, 3) < SBA.aznet_param_count(64, 3)


def _native_weights_unused():  # pragma: no cover - helper kept for symmetry
    return None


def test_rustinfer_profile_sends_bench_and_parses_ops():
    class _Client:
        def __init__(self):
            self.payload = None

        def request(self, payload):
            self.payload = payload
            return {
                "ok": True,
                "batches": [
                    {"batch": 1, "ms": 0.4, "ops": []},
                    {"batch": 256, "ms": 2.05, "ops": [["conv_in", 0.08], ["pack", 0.002]]},
                ],
            }

    client = _Client()
    out = rustinfer.profile("w", batches=(1, 256), iters=3, profile_batch=256, client=client)
    assert client.payload == {"op": "bench", "batches": [1, 256], "iters": 3, "profile_batch": 256}
    assert [r["batch"] for r in out] == [1, 256]
    assert out[0]["ops"] == []
    assert out[1]["ops"] == [("conv_in", 0.08), ("pack", 0.002)]
    assert out[1]["ms"] == 2.05


def test_telemetry_turns_measurements_into_throughput(_native_weights, monkeypatch):
    info = dict(_VULKAN_INFO)
    monkeypatch.setattr(rustinfer, "runtime_info", lambda weights, exe=None: info)
    monkeypatch.setattr(
        rustinfer,
        "profile",
        lambda weights, batches=(1, 16, 64, 256), iters=5, profile_batch=256: [
            {"batch": 1, "ms": 0.4, "ops": []},
            {"batch": 256, "ms": 2.0, "ops": [("conv_in", 0.08), ("pack", 0.002)]},
        ],
    )
    monkeypatch.setattr(
        rustinfer,
        "benchmark",
        lambda weights, sims=800: {
            "priors_ms": 0.5,
            "search_ms": 10.0,
            "sims": sims,
            "priors_runs": 15,
            "search_runs": 3,
        },
    )
    d = SBA.alphazero_telemetry()
    flops = SBA.aznet_flops_per_sample(128, 5)
    row256 = d["batches"][1]
    assert row256["ms"] == 2.0 and len(row256["ops"]) == 2
    assert row256["tflops"] == flops * 256 / 2.0e-3 / 1e12
    assert d["priors_ms"] == 0.5 and d["search_ms"] == 10.0 and d["sims"] == 800
    assert d["sims_per_sec"] == 800 / 0.01
    assert d["params"] == 1_607_770 and d["flops_per_sample"] == flops
    assert d["engine"] == _VULKAN_LABEL


def test_telemetry_is_none_without_native_worker(monkeypatch):
    monkeypatch.setattr(SBA, "alphazero_runtime", lambda gt="ultimate": None)
    assert SBA.alphazero_telemetry() is None


_LAB_DEFAULT = object()


def _lab_page(monkeypatch, info=_LAB_DEFAULT):
    _qapp()
    import ui.qt_lab as qt_lab

    info = info if info is not _LAB_DEFAULT else dict(_VULKAN_INFO)
    monkeypatch.setattr(qt_lab, "alphazero_runtime", lambda gt="ultimate": info)
    return qt_lab.EnginePage()


_TELEMETRY = {
    "engine": _VULKAN_LABEL,
    "info": dict(_VULKAN_INFO),
    "channels": 128,
    "blocks": 5,
    "params": 1_607_770,
    "flops_per_sample": 245_121_680,
    "batches": [
        {"batch": 1, "ms": 0.4, "tflops": 0.6, "ops": []},
        {"batch": 16, "ms": 0.9, "tflops": 4.4, "ops": []},
        {"batch": 64, "ms": 1.3, "tflops": 12.1, "ops": []},
        {
            "batch": 256,
            "ms": 2.0,
            "tflops": 31.4,
            "ops": [
                ("pack", 0.002),
                ("conv_in", 0.08),
                ("block0.conv1", 0.17),
                ("block0.conv2", 0.17),
                ("pol_fc", 0.01),
                ("val_fc", 0.01),
            ],
        },
    ],
    "priors_ms": 0.5,
    "search_ms": 8.0,
    "sims": 800,
    "sims_per_sec": 100_000.0,
}


def test_lab_page_stack_facts_before_measuring(monkeypatch):
    page = _lab_page(monkeypatch)
    vals = [v.text() for _, v in page._stack_rows]
    assert f"{_TEST_DEVICE} · Vulkan" in vals[0]
    assert "cooperative matrix 16×16×16" in vals[1]
    assert "BatchNorm folded at load" in vals[2]
    assert "dispatches / forward" not in vals[2]  # only after a profile
    assert "1,607,770 params" in vals[3]
    assert page.run_btn.isEnabled()
    assert "—" in [page.stat_fwd[1].text()]


def test_lab_page_apply_telemetry_fills_stats_ops_and_stack(monkeypatch):
    page = _lab_page(monkeypatch)
    page._apply_telemetry(_TELEMETRY)
    assert page.stat_fwd[1].text() == "2.00" and page.stat_fwd[2].text() == "ms"
    assert page.stat_tf[1].text() == "31.4" and page.stat_tf[2].text() == "TFLOP/s"
    assert page.stat_search[1].text() == "8.00"
    assert page.stat_priors[1].text() == "0.50"
    detail = page.detail_lbl.text()
    assert "b256 2.00 ms" in detail and "100.0k sims/s" in detail and "1,607,770 params" in detail
    # one bar per dispatch, widest op = full scale
    assert len(page._op_bars) == 6
    assert max(b.fraction() for b in page._op_bars) == 1.0
    assert min(b.fraction() for b in page._op_bars) < 0.02
    # the stack card picks up the live dispatch count
    assert "6 dispatches / forward" in page._stack_rows[2][1].text()
    assert "measured" in page.status_lbl.text()


def test_lab_page_unavailable_worker_disables_profile(monkeypatch):
    page = _lab_page(monkeypatch, info=None)
    assert not page.run_btn.isEnabled()
    assert (
        "unavailable" in page._stack_rows[0][1].text() or "不可用" in page._stack_rows[0][1].text()
    )


def test_lab_failure_is_shown_and_button_recovers(monkeypatch):
    page = _lab_page(monkeypatch)
    page._on_failed("driver lost")
    assert "driver lost" in page.status_lbl.text()
    assert page.run_btn.isEnabled()


def test_lab_worker_emits_done_or_failure(monkeypatch):
    _qapp()
    import ui.qt_lab as qt_lab

    monkeypatch.setattr(qt_lab, "alphazero_telemetry", lambda: {"ok": True})
    got = []
    w = qt_lab._TelemetryWorker()
    w.done.connect(got.append)
    w.run()
    assert got == [{"ok": True}]

    def boom():
        raise RuntimeError("no gpu")

    monkeypatch.setattr(qt_lab, "alphazero_telemetry", boom)
    errs = []
    w2 = qt_lab._TelemetryWorker()
    w2.failed.connect(errs.append)
    w2.run()
    assert errs == ["no gpu"]


def test_lab_ensure_profile_runs_once(monkeypatch):
    page = _lab_page(monkeypatch)
    calls = []
    monkeypatch.setattr(page, "_on_run", lambda: calls.append(1))
    page.ensure_profile()
    assert calls == [1]
    page._data = {"batches": []}  # already measured: entry must not re-run
    page.ensure_profile()
    assert calls == [1]


def test_menu_engine_lab_button_opens_the_page_signal(_vulkan_ui):
    _qapp()
    from ui.qtui import MenuPage

    page = MenuPage()
    seen = []
    page.lab_requested.connect(lambda: seen.append(True))
    page.lab_btn.click()
    assert seen == [True]
