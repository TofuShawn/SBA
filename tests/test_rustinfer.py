# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""Phase 1 Rust runtime inference tests (torch-free play & policy priors)."""

import contextlib
import io
import json
import os

import pytest

from az import rustinfer
from az.rustbridge import RustUltimateGame
from core.game import NormalGame
from engines import ai


class _FakePipe:
    def __init__(self, lines):
        self._buf = io.StringIO(lines)
        self.closed = False

    def __iter__(self):
        return self._buf

    def read(self, n=-1):
        return self._buf.read(n)

    def close(self):
        self.closed = True


class _FakeStdin:
    def __init__(self, on_line):
        self._buf = ""
        self._on_line = on_line
        self.closed = False

    def write(self, data):
        self._buf += data
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            self._on_line(line)

    def flush(self):
        pass

    def close(self):
        self.closed = True


class _FakeProc:
    def __init__(self, replies, *, banner='{"type":"ready","channels":8,"blocks":1}\n', rc=None):
        self._rc = rc
        self.calls = []
        self._replies = list(replies)
        self._out_r, self._out_w = os.pipe()
        self.stdout = os.fdopen(self._out_r, "r", encoding="utf-8", buffering=1)
        self._writer = os.fdopen(self._out_w, "w", encoding="utf-8", buffering=1)
        self.stderr = _FakePipe("")
        self.stdin = _FakeStdin(self._handle_line)
        if banner:
            self._writer.write(banner)
            self._writer.flush()

    def _handle_line(self, line):
        self.calls.append(json.loads(line))
        if self._replies:
            reply = self._replies.pop(0)
            self._writer.write(json.dumps(reply) + "\n")
            self._writer.flush()
        else:
            self._rc = 1
            self._writer.close()

    def poll(self):
        return self._rc

    def terminate(self):
        if self._rc is None:
            self._rc = 0
        with contextlib.suppress(OSError):
            self._writer.close()

    def kill(self):
        self.terminate()

    def wait(self, timeout=None):
        return 0 if self._rc is None else self._rc


def test_rustinfer_client_search_and_priors(tmp_path):
    w = tmp_path / "w.safetensors"
    w.write_bytes(b"stub")
    proc = _FakeProc(
        [
            {"ok": True, "move": 40, "value": 0.25, "counts": [[40, 12.0]]},
            {"ok": True, "priors": [[40, 0.75], [41, 0.25]]},
            {"ok": True},
        ]
    )
    client = rustinfer.RustInferClient(str(w), exe="/fake/sba_debug", popen=lambda *a, **k: proc)
    try:
        g = RustUltimateGame()
        assert client.search(g, sims=20, tree_reuse=False) == (4, 4)
        assert proc.calls[0]["op"] == "search"
        assert proc.calls[0]["sims"] == 20
        assert proc.calls[0]["batch_size"] == 0
        assert proc.calls[0]["tree_reuse"] is False
        assert len(proc.calls[0]["px"]) == 9

        priors = client.policy_priors(g)
        assert priors == {(4, 4): 0.75, (4, 5): 0.25}
        assert proc.calls[1]["op"] == "priors"

        client.reset_tree()
        assert proc.calls[2]["op"] == "reset"
    finally:
        client.close()


@pytest.mark.parametrize("batch_size", [None, 32])
def test_search_and_analysis_send_auto_batch_or_explicit_override(
    monkeypatch, tmp_path, batch_size
):
    weights = tmp_path / "w.safetensors"
    weights.write_bytes(b"stub")
    proc = _FakeProc([{"ok": True, "move": 40}, {"ok": True}])
    client = rustinfer.RustInferClient(
        str(weights), exe="/fake/sba_debug", popen=lambda *a, **k: proc
    )
    monkeypatch.setattr(rustinfer, "get_client", lambda path: client)
    opts = {} if batch_size is None else {"batch_size": batch_size}
    try:
        game = RustUltimateGame()
        rustinfer.search_move(game, weights, **opts)
        rustinfer.analyze(game, weights, **opts)
        assert [(req["op"], req["batch_size"]) for req in proc.calls] == [
            ("search", batch_size or 0),
            ("analyze", batch_size or 0),
        ]
    finally:
        client.close()


def test_probe_runtime_reports_vulkan_stderr_and_caches(monkeypatch, tmp_path):
    """A driverless machine's sba_debug exits before the ready banner: the probe
    keeps the real stderr reason and caches it per file signature."""
    exe = tmp_path / "sba_debug.exe"
    exe.write_bytes(b"")
    w = tmp_path / "az_ultimate.safetensors"
    w.write_bytes(b"x")
    calls = []

    class _Done:
        returncode = 4
        stdout = ""
        stderr = "vulkan init failed: vulkan loader unavailable\n"

    def fake_run(cmd, **kw):
        calls.append(cmd)
        return _Done()

    monkeypatch.setattr(rustinfer.subprocess, "run", fake_run)
    ok, reason = rustinfer.probe_runtime(str(w), exe=str(exe))
    assert ok is False
    assert reason == "vulkan init failed: vulkan loader unavailable"
    # second call hits the cache (same exe/weights mtime + size)
    assert rustinfer.probe_runtime(str(w), exe=str(exe)) == (False, reason)
    assert len(calls) == 1


def test_probe_runtime_accepts_clean_ready_banner(monkeypatch, tmp_path):
    exe = tmp_path / "sba_debug.exe"
    exe.write_bytes(b"")
    w = tmp_path / "az_ultimate.safetensors"
    w.write_bytes(b"x")

    class _Done:
        returncode = 0
        stdout = '{"type":"ready","channels":128,"blocks":5}\n'
        stderr = ""

    monkeypatch.setattr(rustinfer.subprocess, "run", lambda cmd, **kw: _Done())
    ok, reason = rustinfer.probe_runtime(str(w), exe=str(exe))
    assert (ok, reason) == (True, None)


def test_ai_routes_to_rustinfer_without_torch(monkeypatch, tmp_path):
    """When sba_debug + .safetensors exist, ai never touches torch/alphazero."""
    (tmp_path / "models").mkdir()
    st = tmp_path / "models" / "az_ultimate.safetensors"
    st.write_bytes(b"weights")

    monkeypatch.setattr(rustinfer, "available", lambda root=None: True)
    monkeypatch.setattr(rustinfer, "safetensors_path", lambda gt="ultimate", root=None: str(st))
    monkeypatch.setattr(rustinfer, "search_move", lambda game, path, sims=800: (2, 3))
    monkeypatch.setattr(rustinfer, "policy_priors", lambda game, path: {(2, 3): 0.6, (2, 4): 0.4})

    g = RustUltimateGame()
    assert ai.alphazero_move(g, budget=123) == (2, 3)
    assert ai.az_policy_priors(g) == {(2, 3): 0.6, (2, 4): 0.4}
    assert ai.az_policy_priors(NormalGame()) is None


def test_save_model_writes_single_safetensors(tmp_path):
    torch = pytest.importorskip("torch")
    from az import alphazero

    model = alphazero.AZNet(9, channels=8, blocks=1).eval()
    st_path = tmp_path / "az_ultimate.safetensors"
    alphazero._save_model(model, 9, 8, 1, str(st_path))
    assert st_path.exists()
    assert not (tmp_path / "az_ultimate.pt").exists()
    loaded, size, ch, blk = alphazero.load_checkpoint(str(st_path), device="cpu")
    assert (size, ch, blk) == (9, 8, 1)
    assert len(loaded.state_dict()) == len(model.state_dict())

    # Normal (3x3) also writes a single .safetensors checkpoint
    st3 = tmp_path / "az_normal.safetensors"
    m3 = alphazero.AZNet(3, channels=8, blocks=1).eval()
    alphazero._save_model(m3, 3, 8, 1, str(st3))
    assert st3.exists() and not (tmp_path / "az_normal.pt").exists()
    _, size3, ch3, blk3 = alphazero.load_checkpoint(str(st3), device="cpu")
    assert (size3, ch3, blk3) == (3, 8, 1)

    # Legacy .pt remains readable via load_checkpoint for backwards compatibility
    legacy_pt = tmp_path / "legacy.pt"
    torch.save({"state_dict": model.state_dict(), "size": 9, "channels": 8, "blocks": 1}, legacy_pt)
    _, sl, cl, bl = alphazero.load_checkpoint(str(legacy_pt), device="cpu")
    assert (sl, cl, bl) == (9, 8, 1)
