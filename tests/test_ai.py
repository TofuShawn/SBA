# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""AI engine correctness, sanity, and termination tests.

The pure-Python search stack (mcts.py / minimax.py) retired with the
removal project — every search-type test drives the engines through
get_ai_move and the native C backend, on the RustUltimateGame blood the
UIs now run.
"""

import random

import pytest

from engines import ai, native
from engines.ai import (
    get_basic_move,
    solver_move,
    get_ai_move,
    opening_book_move,
    position_win_rate,
    position_win_rates,
    set_engine_config,
)
from az.rustbridge import RustUltimateGame
from core.game import (
    X,
    O,
    EMPTY,
    NormalGame,
    apply_move,
)


def test_basic_takes_winning_move():
    g = NormalGame()
    g.board = [X, X, EMPTY] + [EMPTY] * 6
    g.current = X
    assert get_basic_move(g) == 2


def test_basic_blocks_opponent_win():
    g = NormalGame()
    g.board = [EMPTY] * 3 + [O, O, EMPTY] + [EMPTY] * 3
    g.current = X
    assert get_basic_move(g) == 5


def test_minimax_never_loses_on_normal():
    """Normal Minimax routes through the C perfect solver (minimax_normal) —
    perfect but not necessarily fastest, so the pin is 'X never loses to
    random', not a specific move."""
    wins = draws = 0
    for _ in range(6):
        g = NormalGame()
        while not g.is_over():
            move = (
                get_ai_move(g, "Minimax", 300) if g.current == X else random.choice(g.legal_moves())
            )
            g.make_move(move)
        if g.result() == X:
            wins += 1
        elif g.result() == "D":
            draws += 1
    assert wins + draws == 6


def test_mcts_legal_move_on_empty_ultimate():
    g = RustUltimateGame()
    assert get_ai_move(g, "MCTS", 300) in g.legal_moves()


def test_flat_mcts_legal_move_on_ultimate():
    g = RustUltimateGame()
    assert get_ai_move(g, "Flat MCTS", 600) in g.legal_moves()


def test_mcts_normal_works_but_ultimate_only_variants_reject_normal_boards():
    """Plain MCTS has a self-contained 3x3 Rust UCT backend; the C tree
    kernels still serialize Ultimate layouts only (opening book off so the
    book cannot answer)."""
    set_engine_config({"engine": {"opening_book": False}})
    try:
        g = NormalGame()
        assert get_ai_move(g, "MCTS", 300) in g.legal_moves()
        for engine in (
            "MCTS+RAVE",
            "MCTS+GRAVE",
            "MCTS+MCPS",
            "MCTS+Hybrid",
            "UBFM",
            "Descent",
            "Flat MCTS",
        ):
            with pytest.raises(RuntimeError):
                get_ai_move(g, engine, 300)
    finally:
        set_engine_config()


def test_solver_winning_move_and_tablebase():
    g = NormalGame()
    g.board = [X, X, EMPTY] + [EMPTY, O, O] + [EMPTY] * 3
    g.current = X
    mv = solver_move(g)
    b = g.board[:]
    b[mv] = g.current
    assert -native.tablebase_value(b, 0) == 1
    assert native.tables()["reachable"] > 5000
    g2 = NormalGame()
    assert get_ai_move(g2, "Solver", 300) in g2.legal_moves()


def test_immediate_win_across_engines():
    """Normal Minimax Pro routes through the C perfect solver; the RAVE/
    GRAVE variants live inside the C tree (covered by the c-engine tests)."""
    g = NormalGame()
    g.board = [X, X, EMPTY] + [EMPTY, O, O] + [EMPTY] * 3
    g.current = X
    assert get_ai_move(g, "Minimax Pro", 300, 9) == 2


def test_opening_book():
    g = NormalGame()
    assert opening_book_move(g) in (0, 2, 4, 6, 8)
    # after X's opener it is O's turn (filled == 1, current == O): the book
    # answers 4 unless X took 4, then a corner
    g2 = NormalGame()
    g2.board[4] = X
    g2.current = O
    assert opening_book_move(g2) in (0, 2, 6, 8)
    g3 = NormalGame()
    g3.board[0] = X
    g3.current = O
    assert opening_book_move(g3) == 4
    g4 = NormalGame()
    g4.board = [X, O] + [EMPTY] * 7
    g4.current = X
    assert opening_book_move(g4) is None  # past the book
    gu = RustUltimateGame()
    assert opening_book_move(gu) in gu.legal_moves()


def test_ultimate_opening_book_responses():
    # the per-entry legality/routing check lives in sba-engine's books.rs
    # (book_default_entries_are_legal_and_routed); here we pin the behavior
    # at the facade: a real game follows the book for the first two plies,
    # then falls back.
    gu = RustUltimateGame()
    first = opening_book_move(gu)
    assert first in gu.legal_moves()
    gu.make_move(*first)
    resp = opening_book_move(gu)
    assert resp in gu.legal_moves()
    gu.make_move(*resp)
    assert opening_book_move(gu) is None


def test_micro_tablebase():
    assert native.tablebase_value([EMPTY] * 9, 0) == 0
    assert native.tablebase_value([X, X, EMPTY, O, EMPTY, O, EMPTY, EMPTY, EMPTY], 0) == 1


def test_engine_raise_paths_without_the_dll(monkeypatch):
    """The removal contract: every search-type raises a CLEAR RuntimeError
    when the native engine is unavailable — no silent degradation, no
    python fallback. The DLL is present here, so the gate is forced off
    (and the opening book is disabled so it cannot answer first)."""
    monkeypatch.setattr(native, "available", lambda engine=False: False)
    set_engine_config({"engine": {"opening_book": False}})
    try:
        g = RustUltimateGame()
        for engine, depth in (
            ("Minimax", 3),
            ("Minimax Pro", 3),
            ("MCTS", 100),
            ("MCTS+RAVE", 100),
            ("MCTS+GRAVE", 100),
            ("MCTS+MCPS", 100),
            ("MCTS+Hybrid", 100),
            ("UBFM", 100),
            ("Descent", 100),
            ("Flat MCTS", 100),
            ("Solver", 100),
        ):
            with pytest.raises(RuntimeError):
                get_ai_move(g, engine, 100, depth)
    finally:
        set_engine_config()


def test_minimax_pro_legal_with_refinements():
    gu = RustUltimateGame()
    assert get_ai_move(gu, "Minimax Pro", 300, 3) in gu.legal_moves()


def test_win_rates():
    g = NormalGame()
    assert position_win_rate(g, 0) == 0.5
    assert position_win_rates(g, 0) == (0.0, 1.0, 0.0)
    g2 = NormalGame()
    g2.board = [X, X, X, EMPTY, O, EMPTY, EMPTY, EMPTY, O]
    g2.current = X
    assert position_win_rate(g2, 0) == 1.0
    assert position_win_rates(g2, 0) == (1.0, 0.0, 0.0)
    gu = RustUltimateGame()
    assert 0.0 <= position_win_rate(gu, 200) <= 1.0
    xr, dr, oro = position_win_rates(gu, 200)
    assert abs(xr + dr + oro - 1.0) < 1e-6


def test_ultimate_game_winning_moves():
    """Forced-win position (bit-seeded on the rust layer): the C engines
    (pro / rave / grave) must all find the immediate game win."""
    from conftest import rust_game_from_bits

    gu = rust_game_from_bits(px={2: 3}, mx=0b000000011, current=0, active=2)
    assert get_ai_move(gu, "Minimax Pro", 300, 4) == (2, 2)
    assert get_ai_move(gu, "MCTS+RAVE", 2000) == (2, 2)
    assert get_ai_move(gu, "MCTS+GRAVE", 2000) == (2, 2)
    assert get_ai_move(gu, "MCTS+MCPS", 2000) == (2, 2)
    assert get_ai_move(gu, "MCTS+Hybrid", 1200) == (2, 2)
    assert get_ai_move(gu, "UBFM", 400) == (2, 2)
    assert get_ai_move(gu, "Descent", 400) == (2, 2)


def test_cvc_termination():
    for gt, ax, ao in (
        ("normal", "Random", "Random"),
        ("ultimate", "Random", "Random"),
        ("ultimate", "Minimax", "Random"),
        ("normal", "Solver", "Random"),
        ("ultimate", "Minimax Pro", "Random"),
        ("ultimate", "MCTS+RAVE", "Random"),
        ("ultimate", "MCTS+GRAVE", "Random"),
        ("ultimate", "MCTS+MCPS", "Random"),
        ("ultimate", "MCTS+Hybrid", "Random"),
        ("ultimate", "UBFM", "Random"),
        ("ultimate", "Descent", "Random"),
    ):
        game = NormalGame() if gt == "normal" else RustUltimateGame()
        guard = 0
        while not game.is_over() and guard < 500:
            engine = ax if game.current == X else ao
            apply_move(game, get_ai_move(game, engine, 300))
            guard += 1
        assert game.is_over() and guard <= 500


def test_pvc_termination():
    # the engine lists follow the capability matrix: the MCTS family has no
    # Normal backend (the C kernels serialize Ultimate layouts only)
    for gt, engines in (
        ("normal", ("Random", "Basic", "Minimax", "Minimax Pro", "Solver")),
        (
            "ultimate",
            (
                "Random",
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
                "Solver",
            ),
        ),
    ):
        for engine in engines:
            game = NormalGame() if gt == "normal" else RustUltimateGame()
            guard = 0
            while not game.is_over() and guard < 500:
                if game.current == X:
                    apply_move(game, random.choice(game.legal_moves()))
                else:
                    apply_move(game, get_ai_move(game, engine, 300))
                guard += 1
            assert game.is_over() and guard <= 500


def test_alphazero_requires_native_runtime_and_weights(monkeypatch):
    """No native runtime/weights → a clear RuntimeError; priors degrade to None.
    (D94: torch is training-only, there is no Python runtime fallback.)"""
    monkeypatch.setattr(ai, "_rust_weights_for", lambda game: None)
    g = RustUltimateGame()
    apply_move(g, (4, 4))
    with pytest.raises(RuntimeError, match="native inference"):
        get_ai_move(g, "AlphaZero", 30)
    assert ai.az_policy_priors(g) is None
    with pytest.raises(RuntimeError, match="Ultimate boards only"):
        get_ai_move(NormalGame(), "AlphaZero", 30)


def test_get_ai_move_returns_none_on_a_finished_board():
    """No engine may be asked for a move on a decided board: Random/Basic/
    Solver used to IndexError on the empty legal list, and MCTS reported a
    misleading "Ultimate boards only". None means "no move"."""
    from core.game import NormalGame, apply_move

    n = NormalGame()
    for mv in (0, 3, 1, 4, 2):
        apply_move(n, mv)
    assert n.result() == "X"
    trace = {}
    for name in ("Random", "Basic", "Minimax", "Minimax Pro", "MCTS", "Solver"):
        assert ai.get_ai_move(n, name, 40, 2, trace=trace) is None, name
        assert trace.get("note") == "game over"


def test_c_mcts_d4_symmetry_empty_board_has_15_classes():
    """Empty Ultimate board has 81 moves = 15 exact D4 equivalence classes;
    after X plays (4, 4), active macro 4 has 8 moves = 2 D4 classes (corner/edge)."""
    for algo in ("mcts", "rave", "grave"):
        for seed in range(1, 6):
            g = RustUltimateGame()
            mv, stats = native.search_tree(
                g, algo, 100, opts={"symmetry": True}, k=81, seed=seed
            )
            assert mv is not None and divmod(mv, 9) in g.legal_moves()
            assert len(stats) == 15, f"{algo} seed={seed}: expected 15 D4 classes, got {len(stats)}"

        g2 = RustUltimateGame()
        apply_move(g2, (4, 4))
        mv2, stats2 = native.search_tree(
            g2, algo, 60, opts={"symmetry": True}, k=81, seed=42
        )
        assert mv2 is not None and divmod(mv2, 9) in g2.legal_moves()
        assert len(stats2) == 2, f"{algo} after (4,4): expected 2 D4 classes, got {len(stats2)}"
