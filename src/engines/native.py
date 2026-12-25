# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""native — the single boundary to the Rust native engine (D97).

Replaces the hand-written ctypes bridge (`cengine.py`) and the Python
dispatch / analysis layer: `sba_engine.dll` (or `.so`) is now a Rust cdylib
that links the C search kernels and owns everything below the UI — move
dispatch for every non-AlphaZero engine, the tree-reuse cache, the 3x3
tablebase, opening books, the Basic heuristic and position analysis.

The whole surface is one FFI call: JSON in, JSON out (`sba_engine_request`).
The library is loaded once; its own mutexes serialize the tree-reuse cache
while searches run concurrently (ctypes releases the GIL inside the call).
"""

import ctypes
import json
import logging
import os
import sys
import threading

log = logging.getLogger("sba.native")

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_LIB_SUFFIX = ".dll" if os.name == "nt" else (".dylib" if sys.platform == "darwin" else ".so")
_ENGINE_LIB = os.path.join(_ROOT, "bin", "sba_engine" + _LIB_SUFFIX)
ABI = 2

_cdll = ctypes.CDLL
_lib = None
_load_lock = threading.Lock()
_tried = False


def _load():
    """Load and bind the native engine library (idempotent, thread-safe)."""
    global _lib, _tried
    if _lib is not None:
        return _lib
    with _load_lock:
        if _lib is not None:
            return _lib
        if _tried:
            return None
        _tried = True
        if not os.path.isfile(_ENGINE_LIB):
            return None
        try:
            lib = _cdll(_ENGINE_LIB)
            lib.sba_engine_abi.argtypes = []
            lib.sba_engine_abi.restype = ctypes.c_int32
            lib.sba_engine_request.argtypes = [ctypes.c_char_p]
            lib.sba_engine_request.restype = ctypes.c_void_p
            lib.sba_engine_free.argtypes = [ctypes.c_void_p]
            lib.sba_engine_free.restype = None
            if lib.sba_engine_abi() != ABI:
                log.warning("sba_engine ABI mismatch (%s != %s)", lib.sba_engine_abi(), ABI)
                return None
            _lib = lib
        except (OSError, AttributeError) as exc:
            log.warning("native engine load failed (%s)", exc)
            _lib = None
        return _lib


def available(engine=False):
    """True when the native engine library is built and ABI-compatible.

    `engine` is kept for API compatibility (the retired ctypes bridge needed
    it to distinguish the legacy rollout-only DLL); there is only one library
    now, and every engine beyond Random/Basic needs it.
    """
    return _load() is not None


def reset_cache():
    """Forget the load attempt (tests that repoint `_ENGINE_LIB`)."""
    global _lib, _tried
    with _load_lock:
        _lib = None
        _tried = False


def request(payload):
    """Send one JSON request to the native engine and return the reply dict."""
    if not available():
        raise RuntimeError(
            "native engine library not available — looked for %s. "
            "From a source checkout: `python dev.py build`." % _ENGINE_LIB
        )
    line = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    ptr = _lib.sba_engine_request(line)  # type: ignore[union-attr]
    if not ptr:
        raise RuntimeError("native engine returned no reply")
    try:
        raw = ctypes.string_at(ptr).decode("utf-8")
    finally:
        _lib.sba_engine_free(ptr)  # type: ignore[union-attr]
    try:
        resp = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"bad reply from native engine: {raw!r}") from exc
    if not isinstance(resp, dict) or not resp.get("ok"):
        err = resp.get("error") if isinstance(resp, dict) else resp
        raise RuntimeError(f"native engine error: {err}")
    return resp


# ---------------------------------------------------------------------------
# Wire encoding of game states
# ---------------------------------------------------------------------------


def serialize_ultimate(state):
    """Flatten an ultimate game state into the C ABI layout:
    (cells[81], macro[9], player 1/2, active -1..8).

    Kept as the duck-typed fallback for games that are not RustUltimateGame;
    the Rust wrapper's `sba_bits()` is the fast path.
    """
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


def board_string(board):
    """Nine-character wire board: 'X'/'O', '.' for empty (lists or strings)."""
    if isinstance(board, str):
        return board
    return "".join(c if c in ("X", "O") else "." for c in board)


def game_payload(game):
    """The JSON `game` object for `game` (Ultimate or Normal)."""
    if hasattr(game, "sba_bits"):
        px, po, mx, mo, current, active = game.sba_bits()
        return {
            "kind": "ultimate",
            "px": px,
            "po": po,
            "mx": mx,
            "mo": mo,
            "current": current,
            "active": active,
        }
    from core.game import NormalGame

    if isinstance(game, NormalGame):
        return {
            "kind": "normal",
            "board": board_string(game.board),
            "current": 0 if game.current == "X" else 1,
        }
    cells, macro, player, active = serialize_ultimate(game)
    px = [0] * 9
    po = [0] * 9
    for m in range(9):
        x = o = 0
        for i in range(9):
            v = cells[m * 9 + i]
            if v == 1:
                x |= 1 << i
            elif v == 2:
                o |= 1 << i
        px[m], po[m] = x, o
    mx = mo = 0
    for m in range(9):
        if macro[m] == 1:
            mx |= 1 << m
        elif macro[m] == 2:
            mo |= 1 << m
    return {
        "kind": "ultimate",
        "px": px,
        "po": po,
        "mx": mx,
        "mo": mo,
        "current": 0 if player == 1 else 1,
        "active": active,
    }


def _decode_move(mv):
    if mv is None:
        return None
    if isinstance(mv, list):
        return (int(mv[0]), int(mv[1]))
    return int(mv)


def move_text(move):
    """Engine-layer text for a decoded move: '(r,c)' on Normal boards,
    'B{m} (r,c)' on Ultimate — the same format the native `Move::text()` uses."""
    if move is None:
        return ""
    if isinstance(move, int):
        r, c = divmod(move, 3)
        return f"({r + 1},{c + 1})"
    m, i = move
    r, c = divmod(i, 3)
    return f"B{m + 1} ({r + 1},{c + 1})"


# ---------------------------------------------------------------------------
# Public wrappers
# ---------------------------------------------------------------------------


def move(
    game,
    ai_type,
    budget=800,
    depth=3,
    *,
    opts=None,
    rave_k=150,
    tree_reuse=True,
    opening_book=True,
    multithreaded=False,
    workers=8,
    pro=None,
    book=None,
):
    """Run one engine move; returns {'move', 'note', 'top', 'progress'}.

    `move` is decoded to `(m, i)` / int / None; `top` is a list of
    `(text, share, wr)` or None; `progress` is the final thinking event dict
    or None.
    """
    payload = {
        "op": "move",
        "game": game_payload(game),
        "ai_type": ai_type,
        "budget": int(budget),
        "depth": int(depth),
        "opts": opts
        if opts is not None
        else {
            "uct_c": 1.4,
            "dynamic_uct": True,
            "rollout_heuristic": True,
            "micro_tablebase": True,
            "symmetry": True,
            "use_pattern": False,
        },
        "rave_k": int(rave_k),
        "tree_reuse": bool(tree_reuse),
        "opening_book": bool(opening_book),
        "multithreaded": bool(multithreaded),
        "workers": int(workers),
        "pro": pro
        if pro is not None
        else {
            "use_lmr": True,
            "use_killers": True,
            "use_aspiration": True,
            "use_eval_ordering": True,
            "micro_tablebase": True,
            "tt_max": 300000,
            "time_limit_ms": 8000,
        },
        "book": book,
    }
    resp = request(payload)
    top = resp.get("top")
    return {
        "move": _decode_move(resp.get("move")),
        "note": resp.get("note"),
        "top": None if top is None else [(str(t[0]), float(t[1]), float(t[2])) for t in top],
        "progress": resp.get("progress"),
    }


def analyze(game, budget=2000, *, opts=None, tree_reuse=True, multithreaded=False, workers=8):
    """(items, rates) for `game`: top moves with reasons + (X, draw, O)."""
    payload = {
        "op": "analyze",
        "game": game_payload(game),
        "budget": int(budget),
        "tree_reuse": bool(tree_reuse),
        "multithreaded": bool(multithreaded),
        "workers": int(workers),
        "opts": opts
        if opts is not None
        else {
            "uct_c": 1.4,
            "dynamic_uct": True,
            "rollout_heuristic": True,
            "micro_tablebase": True,
            "symmetry": True,
            "use_pattern": False,
        },
    }
    resp = request(payload)
    items = [
        {
            "move": _decode_move(it["move"]),
            "pct": float(it["pct"]),
            "reason": str(it["reason"]),
        }
        for it in resp.get("items") or []
    ]
    rates = tuple(float(v) for v in resp.get("rates") or (0.5, 0.0, 0.5))
    return items, (rates[0], rates[1], rates[2])


def basic_move(game):
    """The Basic heuristic's move for `game` (None on a decided board)."""
    resp = request({"op": "basic", "game": game_payload(game)})
    return _decode_move(resp.get("move"))


def opening_book_move(game, book=None):
    """Curated early-game move, or None when out of book."""
    resp = request({"op": "opening_book", "game": game_payload(game), "book": book})
    return _decode_move(resp.get("move"))


def reset_caches():
    request({"op": "reset"})


def tables(write_path=None):
    """Normal tablebase stats; with `write_path`, persist the byte table."""
    payload = {"op": "tables"}
    if write_path is not None:
        payload["write"] = str(write_path)
    return request(payload)["stats"]


def tablebase_value(board, current):
    """Tablebase value for side to move on a 3x3 board (None if unreachable)."""
    cur = 0 if current in ("X", 0) else 1
    resp = request({"op": "tablebase_value", "board": board_string(board), "current": cur})
    return resp.get("value")


# ---------------------------------------------------------------------------
# Low-level search wrappers (engine tests / diagnostics)
# ---------------------------------------------------------------------------


def _stats_from_json(raw):
    return [(int(s[0]), float(s[1]), float(s[2]), int(s[3]), int(s[4])) for s in (raw or [])]


def search_tree(game, algo, iterations=300, *, opts=None, k=None, seed=None):
    """Run one MCTS / RAVE / GRAVE search (no reuse, no book).

    Returns `(move_tuple_or_None, stats)` with stats tuples
    `(move_code, visits, wins, mover, draws)`.
    """
    payload = {
        "op": "search",
        "game": game_payload(game),
        "algo": algo,
        "iterations": int(iterations),
        "opts": opts,
    }
    if k is not None:
        payload["k"] = int(k)
    if seed is not None:
        payload["seed"] = int(seed)
    resp = request(payload)
    return _decode_move(resp.get("move")), _stats_from_json(resp.get("stats"))


def minimax_ultimate(game, depth, *, opts=None):
    resp = request(
        {
            "op": "search",
            "game": game_payload(game),
            "algo": "minimax_ultimate",
            "depth": int(depth),
            "opts": opts,
        }
    )
    return _decode_move(resp.get("move"))


def minimax_pro(
    game,
    depth,
    *,
    time_limit_ms=8000,
    use_tb=None,
    use_lmr=True,
    use_killers=True,
    use_aspiration=True,
    use_eval_ordering=True,
    tt_max=None,
):
    pro = {
        "use_lmr": bool(use_lmr),
        "use_killers": bool(use_killers),
        "use_aspiration": bool(use_aspiration),
        "use_eval_ordering": bool(use_eval_ordering),
        "micro_tablebase": bool(use_tb) if use_tb is not None else True,
        "tt_max": int(tt_max) if tt_max is not None else 300000,
        "time_limit_ms": int(time_limit_ms),
    }
    resp = request(
        {
            "op": "search",
            "game": game_payload(game),
            "algo": "minimax_pro",
            "depth": int(depth),
            "pro": pro,
        }
    )
    return _decode_move(resp.get("move"))


def minimax_normal(board9, player):
    """Full 3x3 solve for a board list/string; returns (move, score)."""
    payload = {
        "op": "search",
        "game": {
            "kind": "normal",
            "board": board_string(board9),
            "current": 0 if player == "X" else 1,
        },
        "algo": "minimax_normal",
    }
    resp = request(payload)
    mv = resp.get("move")
    return (None if mv is None else int(mv)), float(resp.get("score") or 0.0)


def flat_mcts(game, per_move, *, opts=None, seed=None):
    payload = {
        "op": "search",
        "game": game_payload(game),
        "algo": "flat_mcts",
        "per_move": int(per_move),
        "opts": opts,
    }
    if seed is not None:
        payload["seed"] = int(seed)
    resp = request(payload)
    return _decode_move(resp.get("move"))


def rollout(game, *, seed=None, opts=None, trace=False):
    """One native rollout: returns (result_char_or_None, move_list_or_None)."""
    payload = {
        "op": "search",
        "game": game_payload(game),
        "algo": "rollout",
        "opts": opts,
        "trace": bool(trace),
    }
    if seed is not None:
        payload["seed"] = int(seed)
    resp = request(payload)
    seq = resp.get("trace")
    moves = None if seq is None else [(int(m[0]), int(m[1])) for m in seq]
    return resp.get("result"), moves


# ---------------------------------------------------------------------------
# Shared runtime ops (config, i18n, eventlog) owned by sba-engine
# ---------------------------------------------------------------------------


def config_load():
    """Load config.toml via sba-engine's canonical TOML parser."""
    resp = request({"op": "config_load"})
    return resp.get("config"), resp.get("path")


def i18n_tr(lang, key):
    """Translate one locale key via sba-engine's embedded locale catalogs."""
    resp = request({"op": "i18n_tr", "lang": str(lang), "key": str(key)})
    return str(resp.get("text", key))


def eventlog_append(record, *, enabled=True):
    """Append a structured JSONL event record through sba-engine's canonical log sink."""
    resp = request({"op": "eventlog_append", "enabled": bool(enabled), "record": dict(record)})
    return bool(resp.get("written", False))
