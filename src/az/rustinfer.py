# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""Persistent Rust inference bridge for runtime AlphaZero play and priors.

Drives ``sba_debug serve --weights <path.safetensors>`` over stdin/stdout JSONL so
playing Ultimate AlphaZero and rendering the assistant policy-prior heatmap run on
the pure-Rust burn/wgpu (or cpu) stack without importing ``torch`` or ``numpy``.
"""

import atexit
import contextlib
import json
import logging
import os
import queue
import statistics
import subprocess
import threading
import time

import eventlog
from config import (
    DEFAULT_C_PUCT,
    MIN_VISIT_DIVISOR,
    MIN_VISIT_FLOOR,
    ROOT,
    cfg_engine,
)

_MODEL_STEMS = {"normal": "az_normal", "ultimate": "az_ultimate"}
log = logging.getLogger("sba.infer")
_READY_TIMEOUT = 30.0
_REQ_TIMEOUT = 120.0
_STDERR_KEEP = 8192
_STDOUT_EOF = object()

_CLIENT_LOCK = threading.Lock()
_CLIENT = None


def _probe_paths(name):
    """Probe order for native Rust binaries: WSL mingw cross-build, cargo
    release/debug, then prebuilt bin/ shipped inside release packages."""
    return (
        f"target/x86_64-pc-windows-gnu/release/{name}.exe",
        f"target/release/{name}.exe",
        f"target/release/{name}",
        f"target/debug/{name}.exe",
        f"target/debug/{name}",
        f"bin/{name}.exe",
        f"bin/{name}",
    )


def safetensors_path(game_type="ultimate", root=None):
    """Canonical .safetensors weight path for ``game_type``."""
    base = ROOT if root is None else root
    stem = _MODEL_STEMS.get(game_type, f"az_{game_type}")
    return os.path.join(base, "models", f"{stem}.safetensors")


def find_exe(explicit=None, name="sba_debug", root=None):
    """Locate a native Rust binary (`sba_debug`, `sba_train`, `sba_tui`, etc.),
    or None if not built."""
    if explicit:
        return explicit if os.path.isfile(explicit) else None
    base = ROOT if root is None else root
    for rel in _probe_paths(name):
        cand = os.path.normpath(os.path.join(base, rel))
        if os.path.isfile(cand):
            return cand
    return None


def available(root=None):
    """True when the Rust inference executable is present."""
    return find_exe(root=root) is not None


_PROBE_LOCK = threading.Lock()
_PROBE_CACHE = {}
# Ready-banner facts (backend / device / coopmat) captured by the same probe
# run that fills _PROBE_CACHE, so naming the engine costs no extra spawn.
_BANNER_CACHE = {}
_MISSING = object()


def _probe_sig(path):
    if not path:
        return None
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (os.path.abspath(path), st.st_mtime_ns, st.st_size)


def _parse_banner(stdout):
    """The ready-banner JSON object from a `serve` run's stdout, or None."""
    for line in (stdout or "").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and obj.get("type") == "ready":
            return obj
    return None


def probe_runtime(weights_path, exe=None, timeout=_READY_TIMEOUT):
    """Check that ``sba_debug serve`` can actually initialize inference.

    Returns ``(True, None)`` when the server prints its ready banner and
    exits cleanly on EOF, or ``(False, reason)`` with the cleaned stderr tail
    (e.g. a Vulkan loader/driver failure). Results are cached per
    (exe, weights) file signature. A spawn OSError (e.g. missing execute
    permission or corrupt binary) is reported as ``(False, reason)``.
    """
    exe = exe or find_exe()
    sig = (exe, _probe_sig(exe), _probe_sig(weights_path))
    with _PROBE_LOCK:
        if sig in _PROBE_CACHE:
            return _PROBE_CACHE[sig]
    result, banner = _probe_runtime(exe, weights_path, timeout)
    with _PROBE_LOCK:
        _PROBE_CACHE[sig] = result
        _BANNER_CACHE[sig] = banner
    return result


def _probe_runtime(exe, weights_path, timeout):
    """Return ``((ok, reason), banner)``; banner is the parsed ready object."""
    if not exe:
        return (False, "sba_debug executable not built (`python dev.py build`)"), None
    try:
        done = subprocess.run(
            [exe, "serve", "--weights", os.path.abspath(weights_path)],
            input="",
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return (False, f"sba_debug did not initialize within {timeout:.0f}s"), None
    except OSError as exc:
        return (False, f"sba_debug failed to start: {exc}"), None
    banner = _parse_banner(done.stdout) if done.returncode == 0 else None
    if done.returncode == 0 and (
        banner is not None or '"type":"ready"' in (done.stdout or "").replace(" ", "")
    ):
        # older binaries (or stubs) may print a banner without the new fields
        return (True, None), (banner if banner is not None else {"type": "ready"})
    stderr = " ".join((done.stderr or "").split())
    if stderr:
        return (False, stderr[-400:]), None
    return (False, f"sba_debug exited with code {done.returncode}"), None


def runtime_info(weights_path=None, exe=None):
    """What actually runs the network on this machine, from the ready banner.

    Returns ``{'backend', 'device', 'coopmat', 'channels', 'blocks'}`` (None
    for fields an older binary did not report) or None when the native server
    cannot initialize here. Populated by the cached probe — calling this after
    a probe spawns nothing new.
    """
    exe = exe or find_exe()
    if not exe or not weights_path:
        return None
    sig = (exe, _probe_sig(exe), _probe_sig(weights_path))
    with _PROBE_LOCK:
        banner = _BANNER_CACHE.get(sig, _MISSING)
    if banner is _MISSING:
        probe_runtime(weights_path, exe=exe)
        with _PROBE_LOCK:
            banner = _BANNER_CACHE.get(sig)
    if not banner:
        return None
    return {
        "backend": banner.get("backend"),
        "device": banner.get("device"),
        "coopmat": bool(banner.get("coopmat", False)),
        "channels": banner.get("channels"),
        "blocks": banner.get("blocks"),
    }


def _file_sig(path):
    st = os.stat(path)
    return (os.path.abspath(path), st.st_mtime_ns, st.st_size)


def _board_payload(game):
    px, po, mx, mo, current, active = game.sba_bits()
    return {
        "px": px,
        "po": po,
        "mx": mx,
        "mo": mo,
        "current": current,
        "active": active,
    }


def _readline_with_timeout(proc, line_q, timeout, stderr_tail_fn=None):
    try:
        item = line_q.get(timeout=timeout)
    except queue.Empty as exc:
        raise RuntimeError(f"Rust inference server timed out after {timeout:.0f}s") from exc
    if item is _STDOUT_EOF:
        rc = proc.poll()
        stderr = stderr_tail_fn() if stderr_tail_fn is not None else ""
        if stderr:
            stderr = " ".join(stderr.split())
        detail = f" ({stderr})" if stderr else ""
        raise RuntimeError(f"Rust inference server exited unexpectedly (rc={rc}){detail}")
    return item


class RustInferClient:
    """Thread-safe persistent client for ``sba_debug serve``."""

    def __init__(self, weights_path, *, exe=None, popen=None):
        self.exe = exe or find_exe()
        if not self.exe:
            raise RuntimeError("sba_debug executable not built (`python dev.py build`)")
        self.weights_path = os.path.abspath(weights_path)
        self.sig = _file_sig(self.weights_path)
        self._lock = threading.Lock()
        self._closed = False
        spawn = popen or subprocess.Popen
        self.proc = spawn(
            [self.exe, "serve", "--weights", self.weights_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        self._lines = queue.Queue()
        self._stderr_buf = ""
        self._stderr_lock = threading.Lock()
        self._reader = threading.Thread(
            target=self._pump_stdout, name="sba-infer-stdout", daemon=True
        )
        self._drainer = threading.Thread(
            target=self._drain_stderr, name="sba-infer-stderr", daemon=True
        )
        self._reader.start()
        self._drainer.start()
        try:
            raw = _readline_with_timeout(self.proc, self._lines, _READY_TIMEOUT, self._stderr_tail)
            banner = json.loads(raw)
        except Exception:
            self.close()
            raise
        if not isinstance(banner, dict) or banner.get("type") != "ready":
            self.close()
            raise RuntimeError(f"unexpected Rust inference banner: {banner!r}")
        # backend / device / coopmat when the binary reports them (newer builds)
        self.banner = banner
        backend = banner.get("backend") or "native"
        device = banner.get("device") or "unknown"
        coop = " | fp16 CoopMat" if banner.get("coopmat") else ""
        ch, blk = banner.get("channels"), banner.get("blocks")
        arch = f" ({ch}ch×{blk}b)" if ch and blk else ""
        log.info("Infer server ready: %s | %s%s%s", backend, device, coop, arch)

    def _pump_stdout(self):
        try:
            if self.proc.stdout is not None:
                for line in self.proc.stdout:
                    self._lines.put(line)
        except (OSError, ValueError):
            pass
        finally:
            self._lines.put(_STDOUT_EOF)

    def _drain_stderr(self):
        try:
            if self.proc.stderr is not None:
                while True:
                    chunk = self.proc.stderr.read(4096)
                    if not chunk:
                        break
                    with self._stderr_lock:
                        self._stderr_buf = (self._stderr_buf + chunk)[-_STDERR_KEEP:]
        except (OSError, ValueError):
            pass

    def _stderr_tail(self):
        self._drainer.join(timeout=0.5)
        with self._stderr_lock:
            return self._stderr_buf.strip()[-400:]

    def matches(self, weights_path):
        try:
            return (
                not self._closed
                and self.proc.poll() is None
                and _file_sig(weights_path) == self.sig
            )
        except OSError:
            return False

    def request(self, payload, timeout=_REQ_TIMEOUT):
        """Send one JSON request and wait for its JSON reply."""
        closed_on_error = False
        try:
            with self._lock:
                if self._closed or self.proc.poll() is not None or self.proc.stdin is None:
                    raise RuntimeError("Rust inference server is not running")
                line = json.dumps(payload, separators=(",", ":")) + "\n"
                try:
                    self.proc.stdin.write(line)
                    self.proc.stdin.flush()
                except (OSError, ValueError) as exc:
                    self._close_locked()
                    closed_on_error = True
                    raise RuntimeError(f"failed writing to Rust inference server: {exc}") from exc
                try:
                    raw = _readline_with_timeout(self.proc, self._lines, timeout, self._stderr_tail)
                except Exception:
                    self._close_locked()
                    closed_on_error = True
                    raise
                try:
                    resp = json.loads(raw)
                except json.JSONDecodeError as exc:
                    self._close_locked()
                    closed_on_error = True
                    raise RuntimeError(f"bad JSON from Rust inference server: {raw!r}") from exc
                if not isinstance(resp, dict) or not resp.get("ok"):
                    err = resp.get("error") if isinstance(resp, dict) else resp
                    raise RuntimeError(f"Rust inference error: {err}")
                return resp
        finally:
            if closed_on_error:
                self._reader.join(timeout=1.0)
                self._drainer.join(timeout=1.0)

    def search(self, game, sims=800, c_puct=DEFAULT_C_PUCT, batch_size=0, tree_reuse=None):
        """Return best move ``(m, i)`` from deterministic wave MCTS, or None."""
        reuse = bool(cfg_engine("tree_reuse")) if tree_reuse is None else bool(tree_reuse)
        payload = _board_payload(game)
        payload.update(
            {
                "op": "search",
                "sims": int(sims),
                "c_puct": float(c_puct),
                "batch_size": int(batch_size),
                "min_visit_floor": int(MIN_VISIT_FLOOR),
                "min_visit_divisor": int(MIN_VISIT_DIVISOR),
                "tree_reuse": reuse,
            }
        )
        t0 = time.perf_counter()
        backend = str(self.banner.get("backend") or "unknown")
        device = self.banner.get("device")
        coopmat = bool(self.banner.get("coopmat", False))
        try:
            mv = self.request(payload).get("move")
        except Exception as exc:
            eventlog.log_infer(
                "infer",
                op="search",
                backend=backend,
                device=device,
                coopmat=coopmat,
                sims=int(sims),
                tree_reuse=reuse,
                elapsed_ms=(time.perf_counter() - t0) * 1e3,
                ok=False,
                error=str(exc),
            )
            raise
        eventlog.log_infer(
            "infer",
            op="search",
            backend=backend,
            device=device,
            coopmat=coopmat,
            sims=int(sims),
            tree_reuse=reuse,
            elapsed_ms=(time.perf_counter() - t0) * 1e3,
            ok=True,
        )
        return None if mv is None else (int(mv) // 9, int(mv) % 9)

    def reset_tree(self):
        """Drop any cached search tree in the worker without respawning it.

        Note: Rust's SearchCache::prepare validates positions via
        find_descendant automatically during normal play, so this helper is
        only needed for explicit cache clears (e.g. tests).
        """
        self.request({"op": "reset"})

    def policy_priors(self, game):
        """Return ``{(m, i): prob}`` over legal moves, or None."""
        if game.is_over():
            return None
        payload = _board_payload(game)
        payload["op"] = "priors"
        t0 = time.perf_counter()
        backend = str(self.banner.get("backend") or "unknown")
        device = self.banner.get("device")
        coopmat = bool(self.banner.get("coopmat", False))
        try:
            raw = self.request(payload).get("priors")
        except Exception as exc:
            eventlog.log_infer(
                "infer",
                op="priors",
                backend=backend,
                device=device,
                coopmat=coopmat,
                elapsed_ms=(time.perf_counter() - t0) * 1e3,
                ok=False,
                error=str(exc),
            )
            raise
        eventlog.log_infer(
            "infer",
            op="priors",
            backend=backend,
            device=device,
            coopmat=coopmat,
            elapsed_ms=(time.perf_counter() - t0) * 1e3,
            ok=True,
        )
        if not raw:
            return None
        return {(int(k) // 9, int(k) % 9): float(p) for k, p in raw if float(p) > 0.0}

    def _close_locked(self):
        self._closed = True
        proc = self.proc
        if proc.stdin is not None:
            with contextlib.suppress(OSError, ValueError):
                proc.stdin.close()
        if proc.poll() is None:
            with contextlib.suppress(OSError):
                proc.terminate()
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(OSError):
                    proc.kill()
                with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                    proc.wait(timeout=1.0)
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                with contextlib.suppress(OSError, ValueError):
                    pipe.close()

    def close(self):
        with self._lock:
            self._close_locked()
        self._reader.join(timeout=1.0)
        self._drainer.join(timeout=1.0)


def get_client(weights_path):
    """Return a cached live client matching ``weights_path`` (respawning on change)."""
    global _CLIENT
    with _CLIENT_LOCK:
        if _CLIENT is not None and _CLIENT.matches(weights_path):
            return _CLIENT
        old, _CLIENT = _CLIENT, None
    if old is not None:
        old.close()
    new_client = RustInferClient(weights_path)
    with _CLIENT_LOCK:
        if _CLIENT is not None and _CLIENT.matches(weights_path):
            existing = _CLIENT
            replaced = None
        else:
            replaced, _CLIENT = _CLIENT, new_client
            existing = None
    if existing is not None:
        new_client.close()
        return existing
    if replaced is not None:
        replaced.close()
    return new_client


def active_backend():
    """Return the live client's backend name (e.g. 'vulkan'), or None."""
    with _CLIENT_LOCK:
        client = _CLIENT
    if client is None or client._closed:
        return None
    return client.banner.get("backend")


def reset():
    """Shut down any cached inference subprocess."""
    global _CLIENT
    with _CLIENT_LOCK:
        old, _CLIENT = _CLIENT, None
    if old is not None:
        old.close()


atexit.register(reset)


def search_move(game, weights_path, sims=800, c_puct=DEFAULT_C_PUCT, batch_size=0):
    """Run Rust wave-MCTS for one move using the cached worker. A batch size of 0 lets Rust choose."""
    return get_client(weights_path).search(game, sims=sims, c_puct=c_puct, batch_size=batch_size)


def analyze(game, weights_path, sims=800, top_k=9, c_puct=DEFAULT_C_PUCT, batch_size=0):
    """Return Rust wave-MCTS ``(items, rates)``. A batch size of 0 lets Rust choose."""
    client = get_client(weights_path)
    payload = _board_payload(game)
    payload.update(
        {
            "op": "analyze",
            "sims": int(sims),
            "top_k": int(top_k),
            "c_puct": float(c_puct),
            "batch_size": int(batch_size),
        }
    )
    resp = client.request(payload)
    raw_rates = resp.get("rates") or [0.5, 0.0, 0.5]
    rates = (float(raw_rates[0]), float(raw_rates[1]), float(raw_rates[2]))
    items = []
    for it in resp.get("items") or []:
        mv = it.get("move")
        if isinstance(mv, list) and len(mv) == 2:
            items.append(
                {
                    "move": (int(mv[0]), int(mv[1])),
                    "pct": float(it.get("pct", 0.0)),
                    "reason": str(it.get("reason", "")),
                }
            )
    return items, rates


def policy_priors(game, weights_path):
    """Query raw policy priors for ``game`` using the cached inference worker."""
    return get_client(weights_path).policy_priors(game)


def profile(weights_path, batches=(1, 16, 64, 256), iters=5, profile_batch=256, client=None):
    """Live forward profile through the native worker.

    Returns a list of ``{'batch', 'ms', 'ops'}`` (one per batch size): ``ms``
    is the median end-to-end forward latency and ``ops`` the per-dispatch GPU
    timestamps [(op_name, ms), ...] captured for ``profile_batch`` (empty on
    backends without timestamp support, e.g. burn).
    """
    if client is None:
        client = get_client(weights_path)
    resp = client.request(
        {
            "op": "bench",
            "batches": [int(b) for b in batches],
            "iters": int(iters),
            "profile_batch": int(profile_batch),
        }
    )
    return [
        {
            "batch": int(item.get("batch", 0)),
            "ms": float(item.get("ms", 0.0)),
            "ops": [(str(n), float(dt)) for n, dt in (item.get("ops") or [])],
        }
        for item in resp.get("batches") or []
    ]


def benchmark(weights_path, sims=800, *, priors_runs=15, search_runs=3, client=None, game=None):
    """Measure the native worker on this machine's GPU.

    Returns ``{'priors_ms', 'search_ms', 'sims', 'priors_runs', 'search_runs'}``:
    the median wall time of one ``priors`` round trip (after 3 warm-up calls so
    process spawn / pipeline setup are excluded) and of one deterministic
    ``search`` request at ``sims`` with tree reuse off — the cost of a fresh
    position. Raises RuntimeError when the worker cannot run.
    """
    if client is None:
        client = get_client(weights_path)
    if game is None:
        from az.rustbridge import RustUltimateGame

        game = RustUltimateGame()
    for _ in range(3):
        client.policy_priors(game)
    priors = []
    for _ in range(max(1, int(priors_runs))):
        t0 = time.perf_counter()
        client.policy_priors(game)
        priors.append((time.perf_counter() - t0) * 1e3)
    searches = []
    for _ in range(max(1, int(search_runs))):
        t0 = time.perf_counter()
        client.search(game, sims=int(sims), tree_reuse=False)
        searches.append((time.perf_counter() - t0) * 1e3)
    return {
        "priors_ms": round(statistics.median(priors), 3),
        "search_ms": round(statistics.median(searches), 3),
        "sims": int(sims),
        "priors_runs": int(priors_runs),
        "search_runs": int(search_runs),
    }
