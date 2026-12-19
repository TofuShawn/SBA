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
from typing import Any

from config import _CFG_DEFAULTS, MIN_VISIT_DIVISOR, MIN_VISIT_FLOOR, cfg_engine
from core.game import NormalGame, apply_move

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


# Derive fallback SearchOpts defaults from config._CFG_DEFAULTS so the two
# tables never drift (config.toml's c_rollout_pattern maps to use_pattern).
_ENGINE_DEFAULTS: Any = _CFG_DEFAULTS["engine"]
DEFAULT_OPTS = {
    "uct_c": _ENGINE_DEFAULTS["uct_c"],
    "dynamic_uct": _ENGINE_DEFAULTS["dynamic_uct"],
    "rollout_heuristic": _ENGINE_DEFAULTS["rollout_heuristic"],
    "micro_tablebase": _ENGINE_DEFAULTS["micro_tablebase"],
    "symmetry": _ENGINE_DEFAULTS["symmetry"],
    "use_pattern": _ENGINE_DEFAULTS["c_rollout_pattern"],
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


def _bind_engine_exports(lib):
    """Declare ABI signatures for the full sba_engine DLL."""
    ptr = ctypes.POINTER(ctypes.c_int32)
    dbl = ctypes.POINTER(ctypes.c_double)
    void = ctypes.c_void_p
    u64 = ctypes.c_uint64
    i32 = ctypes.c_int32
    opts_ptr = ctypes.POINTER(SearchOpts)
    pro_ptr = ctypes.POINTER(ProOpts)
    state_args = [ptr, ptr, i32, i32]
    rollout_args = [ptr, ptr, i32, i32, u64]
    tree_common = [opts_ptr, ptr, ptr, ptr, dbl, dbl, ptr, ptr, ctypes.POINTER(void), void]

    exports = [
        ("sba_rollout_pattern", i32, rollout_args),
        ("sba_rollout_random", i32, rollout_args),
        ("sba_rollout_trace", i32, state_args + [u64, ptr, ptr, opts_ptr]),
        ("sba_mcts_search", i32, state_args + [i32, u64, *tree_common]),
        ("sba_tree_free", i32, [void]),
        ("sba_minimax_normal", i32, [ptr, i32, ptr, dbl]),
        ("sba_minimax_ultimate", i32, state_args + [i32, opts_ptr, ptr]),
        ("sba_flat_mcts", i32, state_args + [i32, u64, opts_ptr, ptr]),
        ("sba_rave_search", i32, state_args + [i32, u64, i32, *tree_common]),
        ("sba_grave_search", i32, state_args + [i32, u64, i32, *tree_common]),
        ("sba_minimax_pro", i32, state_args + [i32, i32, pro_ptr, ptr, dbl]),
    ]
    for name, restype, argtypes in exports:
        _bind(lib, name, restype, argtypes)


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
            _bind(
                lib,
                "sba_rollout",
                ctypes.c_int32,
                [ptr, ptr, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64],
            )
            if os.path.splitext(os.path.basename(path))[0] == _ENGINE_STEM:
                # legacy rollout-only DLLs lack the extra symbols; only bind
                # them on the full engine so AttributeError still falls back.
                _bind_engine_exports(lib)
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


def _build_opts(opts=None, use_pattern=False):
    """Merge `opts` over `DEFAULT_OPTS`, force pattern if requested, return (cfg, SearchOpts)."""
    cfg = dict(DEFAULT_OPTS)
    if opts:
        cfg.update({k: v for k, v in opts.items() if k in cfg})
    if use_pattern:
        cfg["use_pattern"] = True
    return cfg, make_opts(cfg)


def _tree_search_call(fn, state, mid_args, opts=None, use_pattern=False, prev=None):
    """Shared ctypes wrapper for C tree searches (MCTS, RAVE, GRAVE).

    Returns ``(best_move_idx_or_None, stats, _CTree_or_None)``.
    """
    lib = _load()
    if lib is None or not _has_engine:
        return None, [], None
    _, c_opts = _build_opts(opts, use_pattern=use_pattern)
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
    r = getattr(lib, fn)(
        ca,
        ma,
        player,
        active,
        *mid_args,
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


def rollout_state(state, pattern=False, rng_seed=None, opts=None):
    """One native rollout to terminal; returns 'X' / 'O' / 'D' (None if the
    DLL is missing, or when a legacy DLL cannot serve an opts-driven policy:
    ai.py then falls back to the Python rollout)."""
    lib = _load()
    if lib is None:
        return None
    cfg, _ = _build_opts(opts, use_pattern=pattern)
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
    _, c_opts = _build_opts(opts, use_pattern=pattern)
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
    seed = rng_seed if rng_seed is not None else random.getrandbits(64)
    return _tree_search_call(
        "sba_mcts_search", state, (iterations, seed), opts=opts, use_pattern=use_pattern, prev=prev
    )


def _rave_grave_search(
    state, iterations, k, grave, use_pattern=False, rng_seed=None, prev=None, opts=None
):
    """Native RAVE (grave=False) / GRAVE (grave=True) tree. Same
    return contract as mcts_search: (best_move_tuple, stats, _CTree)."""
    seed = rng_seed if rng_seed is not None else random.getrandbits(64)
    fn = "sba_grave_search" if grave else "sba_rave_search"
    mv, stats, tree = _tree_search_call(
        fn, state, (iterations, seed, int(k)), opts=opts, use_pattern=use_pattern, prev=prev
    )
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
    _, c_opts = _build_opts(opts)
    ca, ma, player, active = _serialized_arrays(state)
    best = ctypes.c_int32(-1)
    lib.sba_minimax_ultimate(
        ca, ma, player, active, depth, ctypes.byref(c_opts), ctypes.byref(best)
    )
    return None if best.value < 0 else (best.value // 9, best.value % 9)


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
    return None if best.value < 0 else (best.value // 9, best.value % 9)


def flat_mcts(state, per_move, use_pattern=False, rng_seed=None, opts=None):
    """Root-level playouts per legal move; returns the best move or None."""
    lib = _load()
    if lib is None or not _has_engine:
        return None
    _, c_opts = _build_opts(opts, use_pattern=use_pattern)
    ca, ma, player, active = _serialized_arrays(state)
    best = ctypes.c_int32(-1)
    seed = rng_seed if rng_seed is not None else random.getrandbits(64)
    lib.sba_flat_mcts(
        ca, ma, player, active, per_move, seed, ctypes.byref(c_opts), ctypes.byref(best)
    )
    return None if best.value < 0 else (best.value // 9, best.value % 9)


# ---------------------------------------------------------------
# High-level dispatch wrappers (tree reuse, parallel MCTS, Pro opts)
# ---------------------------------------------------------------

_C_PREV: dict[str, Any] = {}  # ai_type -> previous C search tree buffer (tree reuse)

# a popped tree is owned exclusively until write-back; the lock guards only
# the cache bookkeeping, never the searches themselves (C arenas are reentrant).
_TREE_REUSE_LOCK = threading.Lock()


def move_text(move):
    if isinstance(move, int):
        r, c = divmod(move, 3)
        return f"({r + 1},{c + 1})"
    m, i = move
    r, c = divmod(i, 3)
    return f"B{m + 1} ({r + 1},{c + 1})"


def _tt_key(game):
    if isinstance(game, NormalGame):
        return "".join(c or "." for c in game.board)
    return (
        "".join(c or "." for row in game.micro for c in row)
        + "|"
        + str(game.active_macro)
        + game.current
    )


def _get_c_rollout():
    """Compat wrapper — used by tests/test_c_rollout.py."""
    return True if available() else None


def _get_c_rollout_pattern():
    """Compat wrapper — used by tests/test_c_rollout.py."""
    _load()
    if _lib is not None and _has_engine:
        return getattr(_lib, "sba_rollout_pattern", None)
    return None


def _serialize_ultimate(state):
    """Compat wrapper — used by tests; delegates to serialize_ultimate."""
    return serialize_ultimate(state)


def _c_rollout_state(state):
    """One native rollout to terminal; returns X / O / 'D' (None if no DLL)."""
    return rollout_state(state, opts=_c_search_opts())


def _c_search_opts():
    """Snapshot of every switch the C backends consume. Built once per
    search rather than per simulation, so it stays off the hot path. Keeping
    this the single source of truth is what stops a switch from being
    "promised" in config.toml but ignored by the C tree."""
    return {
        "uct_c": float(cfg_engine("uct_c")),
        "dynamic_uct": bool(cfg_engine("dynamic_uct")),
        "rollout_heuristic": bool(cfg_engine("rollout_heuristic")),
        "micro_tablebase": bool(cfg_engine("micro_tablebase")),
        "symmetry": bool(cfg_engine("symmetry")),
        "use_pattern": bool(cfg_engine("c_rollout_pattern")),
    }


def _pop_prev(key, reuse):
    if not reuse:
        return None
    with _TREE_REUSE_LOCK:
        return _C_PREV.pop(key, None)


def _park_prev(key, tree, prev, reuse):
    """Store `tree` in `_C_PREV[key]`, or restore `prev` if the slot stays empty."""
    if not reuse:
        return
    if tree is not None:
        with _TREE_REUSE_LOCK:
            _C_PREV[key] = tree
    elif prev is not None:
        with _TREE_REUSE_LOCK:
            if key not in _C_PREV:
                _C_PREV[key] = prev


def _emit_search_hooks(stats, best_move, budget, trace, on_progress):
    if trace is not None:
        root_visits = sum(s[1] for s in stats) or 1
        top = sorted(stats, key=lambda s: -s[1])[:3]
        trace["top"] = [
            (move_text((s[0] // 9, s[0] % 9)), s[1] / root_visits, s[2] / s[1] if s[1] else 0.0)
            for s in top
        ]
    if on_progress is not None:
        packed = best_move[0] * 9 + best_move[1]
        picked = next((s for s in stats if s[0] == packed), None)
        on_progress(
            {
                "it": budget,
                "iterations": budget,
                "best_text": move_text(best_move),
                "share": 1.0,
                "wr": (picked[2] / picked[1]) if picked and picked[1] else 0.0,
            }
        )


def _merge_mcts_results(results):
    merged: dict[int, list[Any]] = {}
    tree = None
    for _mv_idx, stats, buf in results:
        if buf is not None and tree is None:
            tree = buf
        for mi, v, w, mo, dr in stats:
            e = merged.get(mi)
            if e is None:
                merged[mi] = [v, w, mo, dr]
            else:
                e[0] += v
                e[1] += w
                e[3] += dr
    return [(mi, v[0], v[1], v[2], v[3]) for mi, v in merged.items()], tree


def _pick_merged_move(game, stats, budget):
    min_visits = max(MIN_VISIT_FLOOR, budget // MIN_VISIT_DIVISOR)
    cands = [s for s in stats if s[1] >= min_visits] or stats
    best = max(cands, key=lambda s: s[2] / s[1] if s[1] else 0.0)
    move_idx = best[0]
    best_wr = best[2] / max(1, best[1])
    for s in cands:
        if s[2] / max(1, s[1]) != best_wr:
            continue
        g = game.clone()
        apply_move(g, (s[0] // 9, s[0] % 9))
        if g.result() == game.current:
            return s[0]
    return move_idx


def _c_mcts_move(game, budget, on_progress=None, trace=None):
    """Full-tree MCTS in C, with root parallelization + tree reuse.

    - threads = min(workers, budget // 400): enough sims per thread for a
      meaningful tree; each thread has its own arena so they scale across
      cores (ctypes releases the GIL inside the C call).
    - thread 0 carries the reused subtree from the previous search; the
      other threads start fresh. Merging therefore never double-counts.
    - the warm arena is POPPED under _TREE_REUSE_LOCK: the search
      owns it exclusively, and a concurrent analysis misses the slot and
      builds its own arena instead of reading a tree mid-search.
    """
    c_opts = _c_search_opts()
    # the multithreaded switch gates root parallelization; workers caps it
    threads = int(cfg_engine("workers", 8) or 1) if cfg_engine("multithreaded", False) else 1
    threads = max(1, min(threads, max(1, budget // 400)))
    # the switch gates BOTH ends of the reuse cycle: no prev passed in, and
    # the fresh arena is dropped on return (the _CTree finalizer frees it) —
    # storing it would pin a dead arena between moves
    reuse = bool(cfg_engine("tree_reuse", True))
    prev = _pop_prev("MCTS", reuse)
    results: list[Any] = []
    parked = False
    try:
        if threads <= 1:
            results = [mcts_search(game, budget, opts=c_opts, prev=prev)]
        else:
            per = max(100, budget // threads)
            slots: list[Any] = [None] * threads
            errors: list[BaseException | None] = [None] * threads

            def _work(k):
                try:
                    slots[k] = mcts_search(game, per, opts=c_opts, prev=prev if k == 0 else None)
                except BaseException as exc:
                    errors[k] = exc

            workers = [threading.Thread(target=_work, args=(k,)) for k in range(threads)]
            for w in workers:
                w.start()
            for w in workers:
                w.join()
            first_err = next((e for e in errors if e is not None), None)
            if first_err is not None:
                raise first_err
            results = [r for r in slots if r]

        stats, tree = _merge_mcts_results(results)
        _park_prev("MCTS", tree, prev if not stats else None, reuse)
        parked = True
    finally:
        if not parked:
            _park_prev("MCTS", None, prev, reuse)
    if not stats:
        return None

    single_mv = results[0][0] if threads <= 1 and len(results) == 1 else None
    move_idx = single_mv if single_mv is not None else _pick_merged_move(game, stats, budget)
    best_move = (move_idx // 9, move_idx % 9)
    _emit_search_hooks(stats, best_move, budget, trace, on_progress)
    return best_move


def _c_rave_grave_move(game, budget, grave, on_progress=None, trace=None):
    """Full RAVE/GRAVE tree in C. Single-threaded — root parallelization over
    RAVE statistics is a separate project. Tree reuse rides the same _C_PREV
    slots ('RAVE'/'GRAVE')."""
    if not available(engine=True):
        return None
    key = "GRAVE" if grave else "RAVE"
    # tree_reuse gates both ends here too (same contract as _c_mcts_move);
    # the pop hands this thread exclusive ownership of the slot
    reuse = bool(cfg_engine("tree_reuse", True))
    prev = _pop_prev(key, reuse)
    fn = grave_search if grave else rave_search
    try:
        res = fn(game, budget, k=int(cfg_engine("rave_k", 150)), opts=_c_search_opts(), prev=prev)
    except BaseException:
        _park_prev(key, None, prev, reuse)
        raise
    if res is None or res[0] is None:
        _park_prev(key, None, prev, reuse)
        return None
    best_move, stats, tree = res
    _park_prev(key, tree, None, reuse)
    _emit_search_hooks(stats, best_move, budget, trace, on_progress)
    return best_move


def _c_minimax_pro(game, depth):
    """Minimax Pro via the C backend; None -> Python fallback.

    The four pruning switches are C-side capabilities too (sba_minimax_pro
    reads o->use_*), but minimax_pro defaults them all to True. Passing them
    explicitly is what keeps the MINIMAX PRUNING group on the settings page
    from being a no-op whenever c_minimax is on.
    """
    if not available(engine=True):
        return None
    return minimax_pro(
        game,
        depth,
        time_limit_ms=int(cfg_engine("pro_time_ms", 8000)),
        use_lmr=bool(cfg_engine("use_lmr", True)),
        use_killers=bool(cfg_engine("use_killers", True)),
        use_aspiration=bool(cfg_engine("use_aspiration", True)),
        use_eval_ordering=bool(cfg_engine("use_eval_ordering", True)),
    )
