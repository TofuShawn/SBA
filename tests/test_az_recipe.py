# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""Recipe unit tests: D4 flip augmentation and root-mean value target."""

import pytest

pytest.importorskip("numpy")
pytest.importorskip("torch")

import numpy as np
import torch

from az import alphazero


def _one_hot_state(size, idx, plane=0):
    s = torch.zeros(4, size, size)
    r, c = divmod(idx, size)
    s[plane, r, c] = 1.0
    return s


def test_d4_policy_perms_are_bijections():
    for size in (3, 9):
        perms = alphazero._aug_perms(size)
        assert len(perms) == 8
        for perm in perms:
            assert sorted(perm) == list(range(size * size))


def test_d4_state_and_policy_transform_together():
    for size in (3, 9):
        perms = alphazero._aug_perms(size)
        for t in range(8):
            idx = 7  # arbitrary cell
            state = _one_hot_state(size, idx)
            target = np.zeros(size * size, dtype=np.float32)
            target[idx] = 1.0
            s2, t2 = alphazero._augment_sample(state, target, t, size)
            expected_idx = perms[t][idx]
            assert np.argmax(t2) == expected_idx
            r, c = divmod(expected_idx, size)
            assert s2[0, r, c].item() == 1.0
            assert s2[0].sum().item() == 1.0


def test_root_value_weighted_mean():
    class FakeChild:
        def __init__(self, visits, wins):
            self.visits = visits
            self.wins = wins

    class FakeRoot:
        mover = None

        def __init__(self):
            # SearchNode.wins is stored in the child's (opponent's) frame
            self.children = [FakeChild(10, -8.0), FakeChild(5, -2.0), FakeChild(0, 0.0)]

    v = alphazero._root_value(FakeRoot())
    expected = (10 * 0.8 + 5 * 0.4) / 15
    assert abs(v - expected) < 1e-9
    assert alphazero._root_value(type("R", (), {"children": []})()) == 0.0

    # End-to-end sanity: a side with an immediate winning move must get a
    # positive root value (not inverted to negative).
    from core.game import EMPTY, X, O, NormalGame

    g = NormalGame()
    g.board = [X, X, EMPTY, O, O, EMPTY, EMPTY, EMPTY, EMPTY]
    g.current = X
    net = alphazero.AZNet(3, channels=8, blocks=1).to(alphazero.DEVICE)
    root, _ = alphazero.mcts_search(g, net, budget=32, batch_size=8)
    assert alphazero._root_value(root) > 0.5


def test_self_play_target_is_unsharpened_at_low_temp():
    """Sampling temp sharpens move choice only; stored policy target stays raw N / sum N."""
    from core.game import NormalGame

    net = alphazero.AZNet(3, channels=8, blocks=1).to(alphazero.DEVICE).eval()
    _states, targets, _zs = alphazero.self_play_game(NormalGame, net, sims=32, temp=0.0)
    assert targets
    # With temp=0.0, a sharpened target would be exact one-hot (max == 1.0).
    assert any(float(t.max()) < 0.99 for t in targets)
    assert all(abs(float(t.sum()) - 1.0) < 1e-5 for t in targets)
