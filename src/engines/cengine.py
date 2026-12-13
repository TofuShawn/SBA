# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""ctypes interop with the native engine (built to bin/ by
src/tools/build.py) — the single boundary between the Python AI layer and the
C backends.

The artifact is `sba_engine.dll` on Windows and `sba_engine.so` elsewhere; both
are dlopen-able, so the extension only has to be honest about where it was
built — see _ENGINE_LIB.

Owns: library discovery/loading, the ABI signatures, state serialization
(the Rust state layer -> the flat C encoding, via sba_ffi) and thin
wrappers: rollout, full MCTS (with root stats), minimax (normal/ultimate),
flat MCTS. The C engine IS the search backend (the pure-Python engines
retired with the removal project).

SbaSearchOpts carries the search switches into C, and the MCTS arena
is owned by the DLL. _CTree wraps the opaque handle and releases it on GC,
so tree reuse still works without Python ever touching C memory.
"""

import contextlib
import ctypes
import logging
import os
import random
import threading
import weakref

# this file lives in src/engines/, so three dirnames up to the repo root
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Build artifacts live in bin/ at the repo root, never beside the sources.
# The artifact is named after the BUILD host, so the suffix has to match it:
# dlopen does not care about extensions, but a ".dll" that is really an ELF
# object makes `file` and every packaging script lie about what they hold.
_LIB_SUFFIX = ".dll" if os.name == "nt" else ".so"
_ENGINE_LIB = os.path.join(_ROOT, "bin", "sba_engine" + _LIB_SUFFIX)
_LEGACY_LIB = os.path.join(_ROOT, "bin", "sba_rollout" + _LIB_SUFFIX)

# The full-engine test keys off the stem: a legacy rollout-only library must
# not be mistaken for the full engine whatever suffix it carries.
_ENGINE_STEM = "sba_engine"

# Module-local indirection: a test that swaps the loader must not reach
# through the shared `ctypes` module, or every other ctypes user in the
# process (rustbridge loads the Rust state layer the same way) inherits the
# fake library. Patching `ctypes.CDLL` globally is what made test_c_legacy
# pass only when a later test had already cached the real library.
_cdll = ctypes.CDLL

_lib = None
_has_engine = False
log = logging.getLogger("sba.cengine")
_load_lock = threading.Lock()

_XO = {1: "X", 2: "O", 3: "D"}


class SearchOpts(ctypes.Structure):
    """Mirror of SbaSearchOpts in sba_ultt.h. Keep the field order in sync."""

    _fields_ = [
        ("uct_c", ctypes.c_double),
        ("dynamic_uct", ctypes.c_int32),
        ("rollout_heuristic", ctypes.c_int32),
        ("micro_tablebase", ctypes.c_int32),
        ("symmetry", ctypes.c_int32),
        ("use_pattern", ctypes.c_int32),
    ]


class ProOpts(ctypes.Structure):
    """Mirror of SbaProOpts in sba_ultt.h (Minimax Pro). Keep the field
    order in sync."""

    _fields_ = [
        ("use_lmr", ctypes.c_int32),
        ("use_killers", ctypes.c_int32),
        ("use_aspiration", ctypes.c_int32),
        ("use_eval_ordering", ctypes.c_int32),
        ("micro_tablebase", ctypes.c_int32),
        ("tt_max", ctypes.c_int32),
    ]


DEFAULT_OPTS = {
    "uct_c": 1.4,
    "dynamic_uct": True,
    "rollout_heuristic": True,
    "micro_tablebase": True,
    "symmetry": True,
    "use_pattern": False,
}


def make_opts(values=None, **overrides):
    """Build a SearchOpts from a dict; unknown keys are ignored."""
    merged = dict(DEFAULT_OPTS)
    if values:
        merged.update({k: v for k, v in values.items() if k in merged})
    merged.update({k: v for k, v in overrides.items() if k in merged})
    return SearchOpts(
        float(merged["uct_c"]),
        int(bool(merged["dynamic_uct"])),
        int(bool(merged["rollout_heuristic"])),
        int(bool(merged["micro_tablebase"])),
        int(bool(merged["symmetry"])),
        int(bool(merged["use_pattern"])),
    )


def _free_tree(handle, lib=None):
    target = lib if lib is not None else _lib
    if target is None or not handle:
        return
    with contextlib.suppress(AttributeError, OSError):
        target.sba_tree_free(ctypes.c_void_p(handle))


class _CTree:
    """Owner of one C-allocated search tree. The handle is released when the
    wrapper is garbage-collected, so analysis searches that discard their
    tree do not leak the arena."""

    __slots__ = ("_handle", "_finalizer", "__weakref__")

    def __init__(self, handle):
        self._handle = ctypes.c_void_p(handle)
        self._finalizer = weakref.finalize(self, _free_tree, handle, _lib)

    def close(self):
        self._finalizer()
        self._handle = ctypes.c_void_p(0)


def _bind(lib, name, restype, argtypes):
    fn = getattr(lib, name)
    fn.restype = restype
    fn.argtypes = argtypes
    return fn


def _load():
    """Load the engine library (or the legacy rollout-only DLL); idempotent and
    thread-safe (the UI runs the assistant and the AI move search in two
    threads that can reach here simultaneously)."""
    global _lib, _has_engine
    if _lib is not None:
        return _lib
    with _load_lock:
        if _lib is not None:
            return _lib
        # load AND bind under the lock: a second thread entering mid-bind
        # would otherwise call symbols whose argtypes are not declared yet
        path = (
            _ENGINE_LIB
            if os.path.isfile(_ENGINE_LIB)
            else (_LEGACY_LIB if os.path.isfile(_LEGACY_LIB) else None)
        )
        if path is None:
            return None
        try:
            lib = _cdll(path)
            ptr = ctypes.POINTER(ctypes.c_int32)
            dbl = ctypes.POINTER(ctypes.c_double)
            void = ctypes.c_void_p
            opts_ptr = ctypes.POINTER(SearchOpts)
            rollout_args = [ptr, ptr, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64]
            state_args = [ptr, ptr, ctypes.c_int32, ctypes.c_int32]
            _bind(lib, "sba_rollout", ctypes.c_int32, rollout_args)
            if os.path.splitext(os.path.basename(path))[0] == _ENGINE_STEM:
                # the pattern / random / trace kernels only exist in the full
                # engine. Binding them unconditionally made the documented
                # legacy-DLL fallback die on the very first _bind with an
                # AttributeError that `except OSError` could not catch.
                _bind(lib, "sba_rollout_pattern", ctypes.c_int32, rollout_args)
                _bind(lib, "sba_rollout_random", ctypes.c_int32, rollout_args)
                _bind(
                    lib,
                    "sba_rollout_trace",
                    ctypes.c_int32,
                    state_args + [ctypes.c_uint64, ptr, ptr, opts_ptr],
                )
                # cells, macro, player, active, iterations, seed, opts,
                # out_best, out_count, out_moves, out_visits, out_wins,
                # out_mover, out_draws, out_tree, prev_tree   (16 args)
                _bind(
                    lib,
                    "sba_mcts_search",
                    ctypes.c_int32,
                    state_args
                    + [
                        ctypes.c_int32,
                        ctypes.c_uint64,
                        opts_ptr,
                        ptr,
                        ptr,
                        ptr,
                        dbl,
                        dbl,
                        ptr,
                        ptr,
                        ctypes.POINTER(void),
                        void,
                    ],
                )
                _bind(lib, "sba_tree_free", ctypes.c_int32, [void])
                _bind(lib, "sba_minimax_normal", ctypes.c_int32, [ptr, ctypes.c_int32, ptr, dbl])
                _bind(
                    lib,
                    "sba_minimax_ultimate",
                    ctypes.c_int32,
                    state_args + [ctypes.c_int32, opts_ptr, ptr],
                )
                _bind(
                    lib,
                    "sba_flat_mcts",
                    ctypes.c_int32,
                    state_args + [ctypes.c_int32, ctypes.c_uint64, opts_ptr, ptr],
                )
                # rave/grave: cells, macro, player, active, iterations, seed,
                # k, opts, out_best, out_count, out_moves, out_visits,
                # out_wins, out_mover, out_draws, out_tree, prev (17 args)
                _bind(
                    lib,
                    "sba_rave_search",
                    ctypes.c_int32,
                    state_args
                    + [
                        ctypes.c_int32,
                        ctypes.c_uint64,
                        ctypes.c_int32,
                        opts_ptr,
                        ptr,
                        ptr,
                        ptr,
                        dbl,
                        dbl,
                        ptr,
                        ptr,
                        ctypes.POINTER(void),
                        void,
                    ],
                )
                _bind(
                    lib,
                    "sba_grave_search",
                    ctypes.c_int32,
                    state_args
                    + [
                        ctypes.c_int32,
                        ctypes.c_uint64,
                        ctypes.c_int32,
                        opts_ptr,
                        ptr,
                        ptr,
                        ptr,
                        dbl,
                        dbl,
                        ptr,
                        ptr,
                        ctypes.POINTER(void),
                        void,
                    ],
                )
                _bind(
                    lib,
                    "sba_minimax_pro",
                    ctypes.c_int32,
                    state_args
                    + [ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(ProOpts), ptr, dbl],
                )
                # build the minimax micro tablebase at load instead of on
                # the first search, so the atomic-CAS guard never sits on the hot path.
                tb_boot = getattr(lib, "sba_minimax_tb_init", None)
                if tb_boot is not None:
                    tb_boot.restype = ctypes.c_int32
                    tb_boot.argtypes = []
                    tb_boot()
                _has_engine = True
            _lib = lib
        except (OSError, AttributeError) as exc:
            # AttributeError = a symbol this DLL does not export. Leaving a
            # half-bound lib in _lib would make every later call fail in a
            # different place; drop it so the Python engines take over.
            log.warning("native load failed (%s); falling back to Python", exc)
            _lib = None
            _has_engine = False
        return _lib


def available(engine=False):
    """True when a DLL is loaded; engine=True additionally requires the full
    sba_engine library (not just the legacy rollout DLL)."""
    _load()
    return _lib is not None and (_has_engine or not engine)


def serialize_ultimate(state):
    """Flatten an ultimate game state into the C ABI:
    (cells[81], macro[9], player 1/2, active -1..8).

    The Rust state layer takes the sba_ffi fast path (see
    _serialized_arrays); this list-contract walk remains the generic
    fallback for any duck-typed implementation."""
    cells = [0] * 81
    macro = [0] * 9
    for m in range(9):
        row = state.micro[m]
        base = m * 9
        for i in range(9):
            c = row[i]
            if c == "X":
                cells[base + i] = 1
            elif c == "O":
                cells[base + i] = 2
        w = state.macro[m]
        if w == "X":
            macro[m] = 1
        elif w == "O":
            macro[m] = 2
        elif w == "D":
            macro[m] = 3
    active = -1 if state.active_macro is None else state.active_macro
    player = 1 if state.current == "X" else 2
    return cells, macro, player, active


def _arrays(cells, macro):
    return (ctypes.c_int32 * 81)(*cells), (ctypes.c_int32 * 9)(*macro)


def _serialized_arrays(state):
    """(ca, ma, player, active) FFI-ready. The fast path hands ctypes
    arrays straight from the Rust wrapper (one sba_game_serialize call);
    every other game implementation packs through the list contract."""
    if type(state).__name__ == "RustUltimateGame":
        return state.sba_ffi()
    cells, macro, player, active = serialize_ultimate(state)
    ca, ma = _arrays(cells, macro)
    return ca, ma, player, active


def rollout_state(state, pattern=False, rng_seed=None, opts=None):
    """One native rollout to terminal; returns 'X' / 'O' / 'D' (None if the
    DLL is missing, or when a legacy DLL cannot serve an opts-driven policy:
    ai.py then falls back to the Python rollout)."""
    lib = _load()
    if lib is None:
        return None
    cfg = dict(DEFAULT_OPTS)
    if opts:
        cfg.update({k: v for k, v in opts.items() if k in cfg})
    if pattern:
        cfg["use_pattern"] = True
    if not cfg["rollout_heuristic"]:
        if not _has_engine:
            return None
        fn = lib.sba_rollout_random
    else:
        # the legacy DLL only exports the plain kernel; asking for the
        # pattern policy must degrade to it instead of AttributeError
        use_pattern = cfg["use_pattern"] and _has_engine
        fn = lib.sba_rollout_pattern if use_pattern else lib.sba_rollout
    ca, ma, player, active = _serialized_arrays(state)
    seed = rng_seed if rng_seed is not None else random.getrandbits(64)
    return _XO[fn(ca, ma, player, active, seed)]


def rollout_trace(state, rng_seed=None, pattern=False, opts=None):
    """Native rollout that also returns the move sequence (for the RAVE/GRAVE
    AMAF statistics). The playout policy comes from opts: uniform random when
    rollout_heuristic is off, else plain / pattern. Returns
    (result, [moves]) or (None, [])."""
    lib = _load()
    if lib is None or not _has_engine:
        return None, []
    cfg = dict(DEFAULT_OPTS)
    if opts:
        cfg.update({k: v for k, v in opts.items() if k in cfg})
    if pattern:
        cfg["use_pattern"] = True
    c_opts = make_opts(cfg)
    ca, ma, player, active = _serialized_arrays(state)
    out_moves = (ctypes.c_int32 * 256)()
    out_len = ctypes.c_int32(0)
    seed = rng_seed if rng_seed is not None else random.getrandbits(64)
    res = lib.sba_rollout_trace(
        ca, ma, player, active, seed, out_moves, ctypes.byref(out_len), ctypes.byref(c_opts)
    )
    seq = [(out_moves[k] // 9, out_moves[k] % 9) for k in range(out_len.value)]
    return _XO[res], seq


def mcts_search(state, iterations, use_pattern=False, rng_seed=None, prev=None, opts=None):
    """Full native MCTS. Returns (best_move, stats, tree) where stats is a
    list of (move, visits, wins, mover, draws) for the root children, and
    tree is a _CTree owning the C-allocated arena (pass it back as `prev`
    on the next search to reuse it). Returns (None, [], None) when the
    full engine DLL is unavailable.

    The arena lives inside the DLL and is allocated per call, so the
    assistant analysis and the AI move search can run concurrently without
    sharing writable memory. Handles are released by _CTree's finalizer.
    """
    lib = _load()
    if lib is None or not _has_engine:
        return None, [], None
    cfg = dict(DEFAULT_OPTS)
    if opts:
        cfg.update({k: v for k, v in opts.items() if k in cfg})
    if use_pattern:
        cfg["use_pattern"] = True
    c_opts = make_opts(cfg)
    ca, ma, player, active = _serialized_arrays(state)
    best = ctypes.c_int32(-1)
    count = ctypes.c_int32(0)
    moves = (ctypes.c_int32 * 81)()
    visits = (ctypes.c_double * 81)()
    wins = (ctypes.c_double * 81)()
    mover = (ctypes.c_int32 * 81)()
    draws = (ctypes.c_int32 * 81)()
    out_tree = ctypes.c_void_p()
    prev_handle = prev._handle if (prev is not None and prev._handle) else None
    seed = rng_seed if rng_seed is not None else random.getrandbits(64)
    r = lib.sba_mcts_search(
        ca,
        ma,
        player,
        active,
        iterations,
        seed,
        ctypes.byref(c_opts),
        ctypes.byref(best),
        ctypes.byref(count),
        moves,
        visits,
        wins,
        mover,
        draws,
        ctypes.byref(out_tree),
        prev_handle,
    )
    if r < 0:
        if out_tree.value:
            _free_tree(out_tree.value)
        return None, [], None
    stats = [(moves[k], visits[k], wins[k], mover[k], draws[k]) for k in range(count.value)]
    mv = best.value if best.value >= 0 else None
    tree = _CTree(out_tree.value) if out_tree.value else None
    return mv, stats, tree


def _rave_grave_search(
    state, iterations, k, grave, use_pattern=False, rng_seed=None, prev=None, opts=None
):
    """Native RAVE (grave=False) / GRAVE (grave=True) tree. Same
    return contract as mcts_search: (best_move, stats, _CTree)."""
    lib = _load()
    if lib is None or not _has_engine:
        return None, [], None
    cfg = dict(DEFAULT_OPTS)
    if opts:
        cfg.update({kk: v for kk, v in opts.items() if kk in cfg})
    if use_pattern:
        cfg["use_pattern"] = True
    c_opts = make_opts(cfg)
    ca, ma, player, active = _serialized_arrays(state)
    best = ctypes.c_int32(-1)
    count = ctypes.c_int32(0)
    moves = (ctypes.c_int32 * 81)()
    visits = (ctypes.c_double * 81)()
    wins = (ctypes.c_double * 81)()
    mover = (ctypes.c_int32 * 81)()
    draws = (ctypes.c_int32 * 81)()
    out_tree = ctypes.c_void_p()
    prev_handle = prev._handle if (prev is not None and prev._handle) else None
    seed = rng_seed if rng_seed is not None else random.getrandbits(64)
    fn = lib.sba_grave_search if grave else lib.sba_rave_search
    r = fn(
        ca,
        ma,
        player,
        active,
        iterations,
        seed,
        int(k),
        ctypes.byref(c_opts),
        ctypes.byref(best),
        ctypes.byref(count),
        moves,
        visits,
        wins,
        mover,
        draws,
        ctypes.byref(out_tree),
        prev_handle,
    )
    if r < 0:
        if out_tree.value:
            _free_tree(out_tree.value)
        return None, [], None
    stats = [(moves[kk], visits[kk], wins[kk], mover[kk], draws[kk]) for kk in range(count.value)]
    mv = best.value if best.value >= 0 else None
    tree = _CTree(out_tree.value) if out_tree.value else None
    if mv is None:
        return None, stats, tree
    return (mv // 9, mv % 9), stats, tree


def rave_search(state, iterations, k=None, use_pattern=False, rng_seed=None, prev=None, opts=None):
    # k defaults to the config's rave_k default (150); cbridge passes the
    # live cfg value explicitly
    return _rave_grave_search(
        state, iterations, 150 if k is None else k, False, use_pattern, rng_seed, prev, opts
    )


def grave_search(state, iterations, k=None, use_pattern=False, rng_seed=None, prev=None, opts=None):
    return _rave_grave_search(
        state, iterations, 150 if k is None else k, True, use_pattern, rng_seed, prev, opts
    )


def minimax_normal(board9, player):
    """Full 3x3 solve; returns (move, score). None if unavailable."""
    lib = _load()
    if lib is None or not _has_engine:
        return None
    b = (ctypes.c_int32 * 9)(*[1 if c == "X" else (2 if c == "O" else 0) for c in board9])
    best = ctypes.c_int32(-1)
    score = ctypes.c_double(0.0)
    lib.sba_minimax_normal(b, 1 if player == "X" else 2, ctypes.byref(best), ctypes.byref(score))
    return (best.value if best.value >= 0 else None), score.value


def minimax_ultimate(state, depth, opts=None):
    """Depth-limited alpha-beta; returns the best move or None."""
    lib = _load()
    if lib is None or not _has_engine:
        return None
    c_opts = make_opts(opts)
    ca, ma, player, active = _serialized_arrays(state)
    best = ctypes.c_int32(-1)
    lib.sba_minimax_ultimate(
        ca, ma, player, active, depth, ctypes.byref(c_opts), ctypes.byref(best)
    )
    mv = best.value
    if mv < 0:
        return None
    return (mv // 9, mv % 9)


def minimax_pro(
    state,
    depth,
    time_limit_ms=8000,
    use_tb=None,
    use_lmr=True,
    use_killers=True,
    use_aspiration=True,
    use_eval_ordering=True,
    tt_max=None,
):
    """Minimax Pro: negamax + TT + killers + LMR + ID + aspiration +
    time cap. Returns the best move or None."""
    lib = _load()
    if lib is None or not _has_engine:
        return None
    from config import cfg_engine

    p_opts = ProOpts(
        use_lmr=int(bool(use_lmr)),
        use_killers=int(bool(use_killers)),
        use_aspiration=int(bool(use_aspiration)),
        use_eval_ordering=int(bool(use_eval_ordering)),
        micro_tablebase=int(
            bool(cfg_engine("micro_tablebase", True) if use_tb is None else use_tb)
        ),
        tt_max=int(cfg_engine("tt_max", 300000) if tt_max is None else tt_max),
    )
    ca, ma, player, active = _serialized_arrays(state)
    best = ctypes.c_int32(-1)
    score = ctypes.c_double(0.0)
    lib.sba_minimax_pro(
        ca,
        ma,
        player,
        active,
        int(depth),
        int(time_limit_ms),
        ctypes.byref(p_opts),
        ctypes.byref(best),
        ctypes.byref(score),
    )
    mv = best.value
    if mv < 0:
        return None
    return (mv // 9, mv % 9)


def flat_mcts(state, per_move, use_pattern=False, rng_seed=None, opts=None):
    """Root-level playouts per legal move; returns the best move or None."""
    lib = _load()
    if lib is None or not _has_engine:
        return None
    cfg = dict(DEFAULT_OPTS)
    if opts:
        cfg.update({k: v for k, v in opts.items() if k in cfg})
    if use_pattern:
        cfg["use_pattern"] = True
    c_opts = make_opts(cfg)
    ca, ma, player, active = _serialized_arrays(state)
    best = ctypes.c_int32(-1)
    seed = rng_seed if rng_seed is not None else random.getrandbits(64)
    lib.sba_flat_mcts(
        ca, ma, player, active, per_move, seed, ctypes.byref(c_opts), ctypes.byref(best)
    )
    mv = best.value
    if mv < 0:
        return None
    return (mv // 9, mv % 9)
