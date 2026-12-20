# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""Persisted Normal tablebase (data/tt_normal.bin) seen through the native
bridge (D97): the committed file matches a fresh solve, the write is
idempotent, and solver_move stays optimal on random positions."""

import hashlib
import os
import random

import pytest

from core.game import NormalGame, apply_move
from engines import native
from engines.ai import (
    _TABLEBASE_PATH,
    get_ai_move,
    solver_move,
    write_tablebase_file,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

pytestmark = pytest.mark.skipif(not native.available(), reason="native engine not built")


def _child_board(g, m):
    board = g.board[:]
    board[m] = g.current
    return board


def _val(board):
    """Tablebase value for the side to move at `board` (None = unreachable)."""
    return native.tablebase_value(board, 0)


def test_committed_file_matches_a_fresh_solve(tmp_path):
    out = tmp_path / "fresh.bin"
    write_tablebase_file(str(out))
    raw = out.read_bytes()
    assert len(raw) == 3**9
    with open(_TABLEBASE_PATH, "rb") as fh:
        committed = fh.read()
    assert hashlib.sha256(raw).hexdigest() == hashlib.sha256(committed).hexdigest()
    assert _val([None] * 9) == 0  # empty board: theoretical draw


def test_write_is_idempotent_and_matches_committed(tmp_path):
    p1, p2 = tmp_path / "a.bin", tmp_path / "b.bin"
    write_tablebase_file(str(p1))
    write_tablebase_file(str(p2))
    b1 = p1.read_bytes()
    assert b1 == p2.read_bytes()
    with open(_TABLEBASE_PATH, "rb") as fh:
        committed = fh.read()
    assert hashlib.sha256(b1).hexdigest() == hashlib.sha256(committed).hexdigest()


def test_solver_move_is_optimal_on_random_positions():
    """Mover value = max over children of (-child value); whichever move
    solver_move picks must realise it (draws included, value 0)."""
    rng = random.Random(20261114)
    checked = 0
    for _ in range(200):
        g = NormalGame()
        for _ in range(rng.randint(0, 8)):
            if g.is_over():
                break
            apply_move(g, rng.choice(g.legal_moves()))
        if g.is_over():
            continue
        lm = g.legal_moves()
        best = max(-_val(_child_board(g, m)) for m in lm)
        mv = solver_move(g.clone())
        assert -_val(_child_board(g, mv)) == best, g.board
        checked += 1
    assert checked > 50


def test_menu_solver_path_stays_optimal():
    """get_ai_move('Solver') on Normal is a pure table lookup — perfect play
    wherever the tablebase solves (D97: the solve lives in sba_engine)."""
    g = NormalGame()
    apply_move(g, 4)
    apply_move(g, 0)
    mv = get_ai_move(g, "Solver", 300)
    lm = g.legal_moves()
    best = max(-_val(_child_board(g, m)) for m in lm)
    assert mv in lm
    assert -_val(_child_board(g, mv)) == best


def test_tablebase_stats_report_the_committed_counts():
    stats = native.tables()
    assert stats["bytes"] == 3**9
    assert stats["reachable"] == 5478  # literature figure for legal 3x3 states
    assert stats["empty_board"] == 0  # theoretical draw
