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
    # Normal (3x3): flat cell index matches spatial row-major.
    perms3 = alphazero._aug_perms(3)
    for t in range(8):
        for idx in range(9):
            state = _one_hot_state(3, idx)
            target = np.zeros(9, dtype=np.float32)
            target[idx] = 1.0
            s2, t2 = alphazero._augment_sample(state, target, t, 3)
            expected_idx = perms3[t][idx]
            assert np.argmax(t2) == expected_idx
            r, c = divmod(expected_idx, 3)
            assert s2[0, r, c].item() == 1.0
            assert s2[0].sum().item() == 1.0

    # Ultimate (9x9): move_index is macro-major (m * 9 + i), NOT r * 9 + c.
    perms9 = alphazero._aug_perms(9)
    for t in range(8):
        for m in range(9):
            mr, mc = divmod(m, 3)
            for cell in range(9):
                ir, ic = divmod(cell, 3)
                idx = m * 9 + cell
                r, c = mr * 3 + ir, mc * 3 + ic
                state = torch.zeros(4, 9, 9)
                state[0, r, c] = 1.0
                target = np.zeros(81, dtype=np.float32)
                target[idx] = 1.0
                s2, t2 = alphazero._augment_sample(state, target, t, 9)
                new_idx = int(np.argmax(t2))
                assert new_idx == perms9[t][idx]
                m2, cell2 = divmod(new_idx, 9)
                mr2, mc2 = divmod(m2, 3)
                ir2, ic2 = divmod(cell2, 3)
                r2, c2 = mr2 * 3 + ir2, mc2 * 3 + ic2
                assert s2[0, r2, c2].item() == 1.0
                assert s2[0].sum().item() == 1.0


def test_legal_mask_from_states_matches_games():
    import random
    from core.game import NormalGame

    rng = random.Random(2026)
    # Normal 3x3
    for _ in range(25):
        g = NormalGame()
        while not g.is_over():
            st = alphazero.encode(g).unsqueeze(0)
            mask = alphazero.legal_mask_from_states(st)[0].tolist()
            expected = [i in g.legal_moves() for i in range(9)]
            assert mask == expected
            g.make_move(rng.choice(g.legal_moves()))

    # Ultimate 9x9 (skipped only if native sba_game library is absent)
    try:
        probe = alphazero.make_game("ultimate")
    except Exception:
        return
    assert probe is not None
    saw_wildcard = False
    for _ in range(40):
        g = alphazero.make_game("ultimate")
        while not g.is_over():
            st = alphazero.encode(g).unsqueeze(0)
            if float(st[0, 3].sum()) == 0.0 and (float(st[0, 0].sum()) + float(st[0, 1].sum()) > 0):
                saw_wildcard = True
            mask = alphazero.legal_mask_from_states(st)[0].tolist()
            legal = {alphazero.move_index(g, mv) for mv in g.legal_moves()}
            expected = [i in legal for i in range(81)]
            assert mask == expected
            # Check D4-augmented state + target preserve legal alignment
            t = rng.randrange(1, 8)
            tgt = np.zeros(81, dtype=np.float32)
            for idx in legal:
                tgt[idx] = 1.0 / len(legal)
            st_aug, tgt_aug = alphazero._augment_sample(st[0], tgt, t, 9)
            mask_aug = alphazero.legal_mask_from_states(st_aug.unsqueeze(0))[0].numpy()
            assert (tgt_aug[~mask_aug] == 0).all()
            assert abs(float(tgt_aug[mask_aug].sum()) - 1.0) < 1e-5
            alphazero.apply_move(g, rng.choice(g.legal_moves()))
    assert saw_wildcard


@pytest.mark.parametrize("policy_loss", ["kl", "ce"])
def test_optimize_step_masks_illegal_logits_and_keeps_finite_grads(policy_loss):
    from core.game import NormalGame

    g = NormalGame()
    g.make_move(0)
    g.make_move(4)
    st = alphazero.encode(g)
    legal = g.legal_moves()
    tgt = np.zeros(9, dtype=np.float32)
    for m in legal:
        tgt[m] = 1.0 / len(legal)

    class ConstNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.logits = torch.nn.Parameter(
                torch.tensor([[50.0, 0.0, 0.0, 0.0, 50.0, 0.0, 0.0, 0.0, 0.0]])
            )
            self.val = torch.nn.Parameter(torch.zeros(1, 1))

        def forward(self, x):
            b = x.shape[0]
            return self.logits.expand(b, -1), torch.tanh(self.val.expand(b, -1))

    net = ConstNet().to(alphazero.DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-2)
    replay = [([st], [tgt], [0.0])]
    total_loss, lp, lv = alphazero._optimize_step(net, opt, replay, 1, False, 3, policy_loss)
    assert np.isfinite(total_loss)
    assert np.isfinite(lp)
    assert np.isfinite(lv)
    # Huge illegal logits (cells 0 and 4) must not affect masked loss
    assert abs(lp - (0.0 if policy_loss == "kl" else np.log(len(legal)))) < 1e-4
    # Gradients on illegal logits must be exactly 0
    assert net.logits.grad is not None
    assert float(net.logits.grad[0, 0]) == 0.0
    assert float(net.logits.grad[0, 4]) == 0.0


def test_mcts_search_renormalizes_legal_priors_before_dirichlet():
    from core.game import NormalGame

    g = NormalGame()
    g.make_move(0)
    g.make_move(4)

    class SkewedNet(torch.nn.Module):
        def forward(self, x):
            b = x.shape[0]
            logits = torch.zeros((b, 9), device=x.device)
            logits[:, 0] = 30.0  # illegal
            logits[:, 4] = 30.0  # illegal
            return logits, torch.zeros((b, 1), device=x.device)

    net = SkewedNet().to(alphazero.DEVICE).eval()
    root_no_noise, _ = alphazero.mcts_search(g, net, budget=8, batch_size=4, dirichlet_alpha=None)
    assert abs(sum(root_no_noise.priors.values()) - 1.0) < 1e-5
    root_noise, _ = alphazero.mcts_search(
        g, net, budget=8, batch_size=4, dirichlet_alpha="auto", dirichlet_eps=0.25
    )
    assert abs(sum(root_noise.priors.values()) - 1.0) < 1e-5


def test_train_defaults_and_adamw():
    from pathlib import Path

    cfg = alphazero.TrainCfg()
    assert cfg.steps_per_game == 1
    assert cfg.replay_cap == 3000
    assert "torch.optim.AdamW" in Path(alphazero.__file__).read_text(encoding="utf-8")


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
