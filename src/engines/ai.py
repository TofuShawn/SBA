# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""ai — the engine facade.

Every computer opponent and the assistant surface start here:
get_ai_move dispatches to the engines. The whole classic stack (MCTS /
RAVE / GRAVE / Minimax / Basic / books / 3x3 tablebase / analysis) lives
inside the `sba_engine` cdylib (D97) — `engines.native` is the only
boundary. AlphaZero runs solely through the native Rust inference worker
(rustinfer); torch is a training-only dependency (D94). This module keeps
the cross-engine dispatch, the config snapshot each search consumes, and
the trace / on_progress hooks the UIs read; it re-exports the config
surface so the historical `from ai import ...` imports keep working.
"""

import os
import random
import time

import eventlog
from az import rustinfer

from config import (
    _CFG_DEFAULTS,
    cfg_engine,
    cfg_session,
    save_engine_config,
    set_engine_config,
    writable_path,
)
from core.game import NormalGame, X
from engines import native
from engines.native import move_text  # noqa: F401  (UI display helper)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_TABLEBASE_PATH = os.path.join(ROOT, "data", "tt_normal.bin")

# The engines that consult the opening book before searching (D97: the
# same set the native engine gates on — `engine_uses_book` in engine.rs).
_BOOK_ENGINES = {
    "Basic",
    "Minimax",
    "Minimax Pro",
    "MCTS",
    "MCTS+RAVE",
    "MCTS+GRAVE",
    "MCTS+MCPS",
    "MCTS+Hybrid",
    "UBFM",
    "Descent",
}


def reset_engine_caches():
    """Drop the native tree-reuse cache and the inference client cache
    (used by self-tests/bench)."""
    native.reset_caches()
    rustinfer.reset()


# ---------------------------------------------------------------
# AlphaZero bridge (the training/network module owns the recipe)
# ---------------------------------------------------------------


def _rust_weights_for(game):
    """Return the Ultimate .safetensors path when Rust inference can serve `game`."""
    if isinstance(game, NormalGame) or not rustinfer.available():
        return None
    st_path = rustinfer.safetensors_path("ultimate")
    return st_path if os.path.isfile(st_path) else None


def alphazero_move(game, budget=800):
    """Pick an AlphaZero move through the native Rust inference worker."""
    weights = _rust_weights_for(game)
    if weights is None:
        if isinstance(game, NormalGame):
            raise RuntimeError("AlphaZero applies to Ultimate boards only (native inference)")
        raise RuntimeError(
            "AlphaZero needs the native inference binary and models/az_ultimate.safetensors "
            "(build with `python dev.py build`, train with `python sba.py --train-az`)"
        )
    return rustinfer.search_move(game, weights, sims=budget)


def az_policy_priors(game):
    """AZNet policy priors over the legal moves of the current position:
    {(m, i): p} renormalised across legal moves (mover's view). Uses the
    native Rust inference worker; returns None when no runtime/weights are
    available — callers treat None as "no heat"."""
    if isinstance(game, NormalGame) or game.is_over():
        return None
    weights = _rust_weights_for(game)
    if weights is None:
        return None
    return rustinfer.policy_priors(game, weights)


# ---------------------------------------------------------------
# Classic engines (the native cdylib IS the search backend)
# ---------------------------------------------------------------


def _search_opts():
    """Snapshot of every switch the C backends consume — one source of
    truth so a switch cannot be promised in config.toml and ignored."""
    return {
        "uct_c": float(cfg_engine("uct_c")),
        "dynamic_uct": bool(cfg_engine("dynamic_uct")),
        "rollout_heuristic": bool(cfg_engine("rollout_heuristic")),
        "micro_tablebase": bool(cfg_engine("micro_tablebase")),
        "symmetry": bool(cfg_engine("symmetry")),
        "use_pattern": bool(cfg_engine("c_rollout_pattern")),
    }


def _pro_opts():
    return {
        "use_lmr": bool(cfg_engine("use_lmr", True)),
        "use_killers": bool(cfg_engine("use_killers", True)),
        "use_aspiration": bool(cfg_engine("use_aspiration", True)),
        "use_eval_ordering": bool(cfg_engine("use_eval_ordering", True)),
        "micro_tablebase": bool(cfg_engine("micro_tablebase", True)),
        "tt_max": int(cfg_engine("tt_max", 300000)),
        "time_limit_ms": int(cfg_engine("pro_time_ms", 8000)),
    }


def _book_payload():
    """Wire form of a config-supplied book override, or None for the
    native default book. Accepts tuple or 'm,i' keys."""
    raw = cfg_engine("opening_book_ultimate", None)
    if not raw:
        return None
    out = []
    for k, v in raw.items():
        if isinstance(k, str):
            m, i = (int(x.strip()) for x in k.split(","))
        else:
            m, i = int(k[0]), int(k[1])
        out.append([m, i, [[int(a), int(b)] for a, b in v]])
    return out


def get_basic_move(game):
    """The Basic heuristic's move (None on a decided board)."""
    return native.basic_move(game)


def opening_book_move(game):
    """Curated early-game move, or None when out of book."""
    return native.opening_book_move(game, book=_book_payload())


def solver_move(game, mcts_budget=800):
    """Perfect play on Normal boards (Ultimate solvers route through the
    native tree search — see _get_ai_move_impl)."""
    if not isinstance(game, NormalGame):
        raise RuntimeError("solver_move applies to Normal boards only")
    return native.move(game, "Solver", budget=mcts_budget)["move"]


def write_tablebase_file(path=None):
    """Persist the solved Normal tablebase to data/tt_normal.bin
    (idempotent). Returns (path, stats)."""
    path = writable_path(path or _TABLEBASE_PATH)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    stats = native.tables(write_path=path)
    return path, stats


def _cfg_workers():
    """Configured C-tree worker count; 0 means auto-detect CPU cores."""
    raw = cfg_engine("workers", 8)
    return 8 if raw is None else int(raw)


def analyze_position(game, mcts_budget):
    """(items, rates) for the current position from ONE analysis.

    ``items`` is the top-moves list used by the assistant panel and ``rates``
    is the (X win, draw, O win) triplet used by the win-rate chart. Both are
    derived from the same search (tablebase on Normal, AlphaZero wave-MCTS when
    ``assistant_engine == "AlphaZero"`` on Ultimate, or C MCTS otherwise)."""
    if (
        str(cfg_engine("assistant_engine", "MCTS")).strip().lower() == "alphazero"
        and hasattr(game, "macro")
        and not game.is_over()
    ):
        weights = rustinfer.safetensors_path("ultimate")
        if rustinfer.available() and os.path.isfile(weights):
            try:
                return rustinfer.analyze(game, weights, sims=mcts_budget)
            except Exception as exc:  # noqa: BLE001 - fall back cleanly to C MCTS
                eventlog.log_error("ai", category="az_assistant", message=str(exc))
    return native.analyze(
        game,
        mcts_budget,
        opts=_search_opts(),
        tree_reuse=bool(cfg_engine("tree_reuse", True)),
        multithreaded=bool(cfg_engine("multithreaded", False)),
        workers=_cfg_workers(),
    )


def position_win_rates(game, mcts_budget):
    """(X win, draw, O win) probabilities for the current position.

    Normal uses the perfect tablebase; Ultimate derives the three rates from
    a single MCTS root search. Terminal positions are exact and never reach
    the engine.
    """
    result = game.result()
    if result is not None:
        if result == X:
            return (1.0, 0.0, 0.0)
        if result == "D":
            return (0.0, 1.0, 0.0)
        return (0.0, 0.0, 1.0)
    return analyze_position(game, mcts_budget)[1]


def position_win_rate(game, mcts_budget):
    """Whole-game win rate (draw counts 0.5) for the side to move, 0..1."""
    x, d, o = position_win_rates(game, mcts_budget)
    return (x + 0.5 * d) if game.current == X else (o + 0.5 * d)


def get_ai_move(game, ai_type, mcts_budget=800, minimax_depth=3, on_progress=None, trace=None):
    """Pick a move for `ai_type`.

    Optional hooks for showing the engine's thinking:
    - `on_progress(info)` — one event after the search with
      {'it', 'iterations', 'best_text', 'share', 'wr'} (AlphaZero emits a
      leading tick instead: one synchronous request, no per-step events).
    - `trace` — a dict the caller owns; filled after the search with
      {'engine', 'budget', 'depth', 'picked_text', 'top': [(text, share, wr)],
      'note'} so UIs can display what the engine considered.
    """
    if game.is_over():
        # no move exists on a finished board: return None instead of letting
        # Random index an empty list. Callers already treat None as "no move".
        if trace is not None:
            trace.setdefault("engine", ai_type)
            trace["picked_text"] = ""
            trace["note"] = "game over"
        return None
    side = game.current
    game_type = "normal" if isinstance(game, NormalGame) else "ultimate"
    t0 = time.perf_counter()
    try:
        move = _get_ai_move_impl(game, ai_type, mcts_budget, minimax_depth, on_progress, trace)
    except Exception as exc:
        eventlog.log_ai_search(
            "engine",
            engine=ai_type,
            game_type=game_type,
            side=side,
            budget=mcts_budget,
            depth=minimax_depth,
            elapsed_ms=(time.perf_counter() - t0) * 1e3,
            error=str(exc),
        )
        raise
    elapsed_ms = (time.perf_counter() - t0) * 1e3
    if move is None:
        # last-resort fallback: never hand the UI a None move on a live board
        legal = game.legal_moves()
        move = random.choice(legal) if legal else None
    mv_text = move_text(move) if move is not None else ""
    if trace is not None:
        trace.setdefault("engine", ai_type)
        trace["picked_text"] = mv_text
    eventlog.log_ai_search(
        "engine",
        engine=ai_type,
        game_type=game_type,
        side=side,
        budget=mcts_budget,
        depth=minimax_depth,
        elapsed_ms=elapsed_ms,
        move=move,
        move_text=mv_text,
        note=trace.get("note") if trace is not None else None,
        backend=rustinfer.active_backend() if ai_type == "AlphaZero" else None,
    )
    return move


def _get_ai_move_impl(
    game, ai_type, mcts_budget=800, minimax_depth=3, on_progress=None, trace=None
):
    # a zero/negative budget is a legal setting (the UI slider, --iters 0)
    # but it means "no search at all". Clamp so every engine sees a usable
    # budget; Random never searches and stays pure Python so a checkout
    # without the native engine can still play.
    mcts_budget = max(1, int(mcts_budget))
    minimax_depth = max(1, int(minimax_depth))
    if trace is not None:
        trace["budget"] = mcts_budget
        trace["depth"] = minimax_depth
    if ai_type == "AlphaZero":
        if on_progress is not None:
            # one synchronous request to the inference worker: emit a
            # leading tick so the UI shows which engine is thinking
            on_progress({"it": 0, "iterations": mcts_budget})
        return alphazero_move(game, mcts_budget)
    if ai_type == "Random":
        moves = game.legal_moves()
        return random.choice(moves) if moves else None
    resp = native.move(
        game,
        ai_type,
        budget=mcts_budget,
        depth=minimax_depth,
        opts=_search_opts(),
        rave_k=int(cfg_engine("rave_k", 150)),
        tree_reuse=bool(cfg_engine("tree_reuse", True)),
        opening_book=bool(cfg_engine("opening_book", True)) and ai_type in _BOOK_ENGINES,
        multithreaded=bool(cfg_engine("multithreaded", False)),
        workers=_cfg_workers(),
        pro=_pro_opts(),
        book=_book_payload(),
    )
    if trace is not None:
        if resp.get("note"):
            trace["note"] = resp["note"]
        if resp.get("top"):
            trace["top"] = resp["top"]
    if on_progress is not None and resp.get("progress"):
        on_progress(resp["progress"])
    return resp["move"]
