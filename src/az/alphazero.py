# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""AlphaZero-style neural-guided MCTS for Tic Tac Toe.

Self-contained: works with any game object exposing the SBA.py interface
(NormalGame / UltimateGame): board/micro+macro, legal_moves(), is_over(),
result(), clone(), make_move(...), current.

The CLI trains/evaluates the Ultimate model (recommended — Normal Tic Tac
Toe is a solved game); the train()/load_model() functions also accept
'normal' and will use models/az_normal.safetensors:

    python alphazero.py train --games 400 --sims 80

Evaluation vs random:
    python alphazero.py eval --games 30 --sims 200

Models are saved to ./models/az_<game>.safetensors

Maintenance notes:
- The CLI targets Ultimate (decision D4); Normal support is kept in the
  library functions only, for experimentation on a solved game.
- Without a trained model in models/, the engine falls back to MCTS.
"""

import argparse
from collections import deque
import csv
import math
import os
import queue
import random
import shutil
import sys
import tempfile
import time

# Pin MIOpen caches to the project disk: a slow TEMP drive makes the first
# conv2d hang or raise miopenStatusUnknownError. Three dirnames up to the root
# also let `python src/az/alphazero.py` resolve the packages.
HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if os.path.join(HERE, "src") not in sys.path:
    sys.path.insert(0, os.path.join(HERE, "src"))
if os.name == "nt":
    os.environ.setdefault("MIOPEN_USER_DB_PATH", os.path.join(HERE, ".miopen"))
    os.environ.setdefault("MIOPEN_CUSTOM_CACHE_DIR", os.path.join(HERE, ".miopen_cache"))
    # MIOpen's runtime kernel benchmarking is unreliable on Windows (it can
    # report "Invalid elapsed time" and occasionally crash the process), so
    # use the persistent find-db without re-benchmarking. Combined with the
    # fixed search batch shape, each conv config is looked up once.
    os.environ.setdefault("MIOPEN_FIND_MODE", "1")
    os.environ.setdefault("MIOPEN_FIND_ENFORCE", "NONE")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from az import rustbridge
from az import rustselfplay
from dataclasses import dataclass, replace

import config
from config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_C_PUCT,
    DEFAULT_DIRICHLET_EPS,
    DEFAULT_EVAL_AZ_SIMS,
    DEFAULT_EVAL_OPENING_PLIES,
    DEFAULT_EVAL_SIMS,
    DEFAULT_TEMP_MOVES,
    MIN_VISIT_DIVISOR,
    MIN_VISIT_FLOOR,
    TEMP_MIN,
    VALUE_TARGETS,
    normalize_value_target,
    sampling_temp,
    temp_at_game,
    writable_path,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# The value lives in config.py (the leaf of the import graph): Task 9 makes
# alphazero import rustselfplay, so rustselfplay cannot import this constant
# back from here without a cycle. This alias keeps every existing consumer
# of alphazero.MP_GAME_TIMEOUT untouched.
MP_GAME_TIMEOUT = config.MP_GAME_TIMEOUT

MODEL_DIR = os.path.join(HERE, "models")
X = "X"
O = "O"
EMPTY = ""


# ---------------------------------------------------------------
# Game helpers (duck-typed against SBA.NormalGame / SBA.UltimateGame)
# ---------------------------------------------------------------


def is_normal(game):
    return hasattr(game, "board")


def size_of(game):
    return 3 if is_normal(game) else 9


def move_index(game, move):
    if is_normal(game):
        return move
    m, i = move
    return m * 9 + i


def encode(game):
    """Return tensor [4, size, size]:
    plane 0 = X marks, plane 1 = O marks, plane 2 = turn (1.0 if X to move),
    plane 3 = active macro cell block (ultimate only, 0 everywhere if free).

    Ultimate games fill the whole tensor in ONE FFI call (the Rust state
    layer IS the implementation — the pure-Python numpy walk retired with
    the removal project); Normal keeps the numpy path."""
    if not is_normal(game):
        return torch.as_tensor(game.sba_planes_tensor())
    size = size_of(game)
    planes = np.zeros((4, size, size), dtype=np.float32)
    for i, mark in enumerate(game.board):
        if mark:
            r, c = divmod(i, 3)
            planes[0 if mark == X else 1, r, c] = 1.0
    if game.current == X:
        planes[2, :, :] = 1.0
    return torch.as_tensor(planes)  # zero-copy: planes is float32 & contiguous


def apply_move(game, move):
    if is_normal(game):
        game.make_move(move)
    else:
        game.make_move(*move)


def terminal_value(game):
    # Value from the perspective of the player who would move next: at a
    # game-over state that player is always the loser, so a win is -1.0 and a
    # draw is 0.0 (matches the network's current-player value convention).
    if game.result() == "D":
        return 0.0
    return -1.0


# ---------------------------------------------------------------
# Network
# ---------------------------------------------------------------


class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return F.relu(x + y)


class AZNet(nn.Module):
    def __init__(self, size, channels=32, blocks=3):
        super().__init__()
        self.size = size
        n_out = size * size
        self.conv_in = nn.Conv2d(4, channels, 3, padding=1)
        self.bn_in = nn.BatchNorm2d(channels)
        self.blocks = nn.ModuleList([ResBlock(channels) for _ in range(blocks)])
        self.pol_conv = nn.Conv2d(channels, 8, 1)
        self.pol_bn = nn.BatchNorm2d(8)
        self.pol_fc = nn.Linear(8 * n_out, n_out)
        self.val_conv = nn.Conv2d(channels, 8, 1)
        self.val_bn = nn.BatchNorm2d(8)
        self.val_fc1 = nn.Linear(8 * n_out, 64)
        self.val_fc2 = nn.Linear(64, 1)

    def forward(self, x):
        x = F.relu(self.bn_in(self.conv_in(x)))
        for b in self.blocks:
            x = b(x)
        p = F.relu(self.pol_bn(self.pol_conv(x)))
        p = self.pol_fc(p.flatten(1))
        v = F.relu(self.val_bn(self.val_conv(x)))
        v = F.relu(self.val_fc1(v.flatten(1)))
        return p, torch.tanh(self.val_fc2(v))


# ---------------------------------------------------------------
# Neural-guided MCTS
# ---------------------------------------------------------------

VIRTUAL_LOSS = 2.0  # applied during batched selection so parallel workers diverge
BATCH_SIZE = DEFAULT_BATCH_SIZE  # default leaf-parallel batch size for network inference
DIRICHLET_EPS = DEFAULT_DIRICHLET_EPS  # root-prior noise weight in self-play (standard AZ value)


class SearchNode:
    """Node with plain-MCTS style incremental expansion and UCB exploration.

    Children are created one at a time (untried list) and unvisited children
    always win selection, which gives much stronger exploration than expanding
    every child at once -- important for Ultimate's wide branching factor.
    q is stored from the perspective of the player to move at this state.
    """

    __slots__ = (
        "state",
        "move",
        "children",
        "visits",
        "wins",
        "q",
        "untried",
        "priors",
        "v_visits",
        "v_wins",
    )

    def __init__(self, state, move):
        self.state = state
        self.move = move
        self.children = []
        self.visits = 0
        self.wins = 0.0
        self.q = 0.0
        # Order never matters here: children are chosen via best_child(), and
        # expansion iterates untried in place, so no shuffle is needed.
        self.untried = state.legal_moves() if not state.is_over() else []
        self.priors = None  # {move: prior} filled once by the policy head
        self.v_visits = 0  # virtual statistics for batched (leaf-parallel) search
        self.v_wins = 0.0

    def best_child(self, c_puct):
        # AlphaZero PUCT: Q(s,a) + c_puct * P(s,a) * sqrt(sum_b N(s,b)) / (1 + N(s,a)).
        # The numerator sqrt(sum of sibling visits) equals sqrt(visits to this node).
        sqrt_parent = math.sqrt(self.visits + self.v_visits)
        best, best_val = None, -math.inf
        for child in self.children:
            visits = child.visits + child.v_visits
            if visits == 0:
                uct = math.inf
            else:
                prior = self.priors.get(child.move, 1.0) if self.priors else 1.0
                q = (child.wins + child.v_wins) / visits
                uct = -q + c_puct * prior * sqrt_parent / (1.0 + visits)
            if uct > best_val:
                best, best_val = child, uct
        return best


def _legal_priors(probs, state, moves):
    """Slice ``probs`` to ``moves`` and renormalize over legal moves.

    Falls back to uniform 1/len(moves) when the legal probability sum is
    non-positive or non-finite, matching ``tree.rs::expand_with_priors``.
    """
    n = len(moves)
    if n == 0:
        return []
    raw = [float(probs[move_index(state, m)]) for m in moves]
    total = sum(raw)
    if total > 0.0 and math.isfinite(total):
        inv = 1.0 / total
        return [p * inv for p in raw]
    return [1.0 / n] * n


def _macro_won_mask(blk):
    """Return [B, 9] bool tensor marking 3x3 macro boards with 3 in a row."""
    b = blk > 0.5
    rows = b.all(dim=3).any(dim=2)
    cols = b.all(dim=2).any(dim=2)
    d1 = b[:, :, 0, 0] & b[:, :, 1, 1] & b[:, :, 2, 2]
    d2 = b[:, :, 0, 2] & b[:, :, 1, 1] & b[:, :, 2, 0]
    return rows | cols | d1 | d2


def legal_mask_from_states(states):
    """Derive exact legal-move bool mask [B, size*size] from [B, 4, size, size].

    Output indices match ``move_index(game, move)``: cell index ``0..8`` for
    Normal (3x3) and macro-major ``m * 9 + i`` for Ultimate (9x9).
    """
    bsz, _ch, h, _w = states.shape
    if h == 3:
        return ((states[:, 0] == 0) & (states[:, 1] == 0)).reshape(bsz, 9)
    # Reshape spatial [B, 9, 9] -> macro-major [B, 9, 3, 3] (m, ir, ic).
    x_blk = states[:, 0].view(bsz, 3, 3, 3, 3).permute(0, 1, 3, 2, 4).reshape(bsz, 9, 3, 3)
    o_blk = states[:, 1].view(bsz, 3, 3, 3, 3).permute(0, 1, 3, 2, 4).reshape(bsz, 9, 3, 3)
    empty_blk = (x_blk == 0) & (o_blk == 0)
    open_macro = ~(_macro_won_mask(x_blk) | _macro_won_mask(o_blk))
    active_blk = (
        (states[:, 3] > 0.5).view(bsz, 3, 3, 3, 3).permute(0, 1, 3, 2, 4).reshape(bsz, 9, 3, 3)
    )
    has_active = active_blk.reshape(bsz, 81).any(dim=1).view(bsz, 1, 1, 1)
    allowed_blk = torch.where(
        has_active, active_blk, open_macro.view(bsz, 9, 1, 1).expand_as(x_blk)
    )
    return (empty_blk & allowed_blk).reshape(bsz, 81)


@torch.no_grad()
def mcts_search(
    game,
    model,
    budget,
    c_puct=1.5,
    batch_size=BATCH_SIZE,
    dirichlet_alpha=None,
    dirichlet_eps=DIRICHLET_EPS,
):
    """Neural-guided MCTS with leaf-parallel batched inference (standard AZ).

    Every node is expanded in full (all children created with priors) on its
    first visit, so selection always descends to an unexpanded leaf. Up to
    ``batch_size`` leaves are selected per round (virtual loss keeps parallel
    workers on different branches) and evaluated with one batched network call,
    cutting per-iteration kernel-launch overhead on ROCm/CUDA.

    Returns (root SearchNode, {move: visit_count}).

    ``dirichlet_alpha`` adds exploration noise to the root's priors on its
    first expansion: pass ``'auto'`` for 10/len(moves) (standard AZ scaling)
    or a float for a fixed concentration; None (default) means no noise.

    The leaf value is the pure network's (D58, the recipe the exe trains
    on) — the heuristic-rollout blend retired with the Python MCTS stack.
    """
    model.eval()  # inference: BatchNorm must use running stats, not batch stats
    root_state = game.clone()
    root = SearchNode(root_state, None)

    def backprop(path, value):
        for n in path:
            n.v_visits -= 1
            n.v_wins -= VIRTUAL_LOSS
        for n in reversed(path):
            n.visits += 1
            n.wins += value
            n.q = n.wins / n.visits
            value = -value

    iterations = 0
    while iterations < budget:
        leaves = []  # (path, node) unexpanded leaves -> value batch
        queued = set()  # node ids already collected this round
        while iterations < budget and len(leaves) < batch_size:
            node = root
            path = [root]
            while node.children:
                node = node.best_child(c_puct)
                path.append(node)
            if node.untried and id(node) in queued:
                break  # every reachable leaf is already queued: evaluate now
            queued.add(id(node))
            for n in path:
                n.v_visits += 1
                n.v_wins += VIRTUAL_LOSS
            iterations += 1
            if node.untried == []:
                backprop(path, terminal_value(node.state))
            else:
                leaves.append((path, node))

        # One batched forward, padded to a fixed shape so MIOpen keeps one kernel.
        if leaves:
            n_real = len(leaves)
            pad = batch_size - n_real
            states = torch.stack([encode(node.state) for _, node in leaves]).to(DEVICE)
            if pad:
                # Tile to exactly batch_size rows: odd shapes hit a slow MIOpen kernel.
                reps = -(-batch_size // n_real)  # ceil
                states = states.repeat((reps,) + (1,) * (states.dim() - 1))
                states = states[:batch_size]
            policies, values = model(states)
            joined = (
                torch.cat((F.softmax(policies[:n_real], dim=1), values[:n_real]), dim=1)
                .cpu()
                .numpy()
            )
            probs_batch = joined[:, :-1]
            values_batch = joined[:, -1]
            for (path, node), probs, value in zip(leaves, probs_batch, values_batch, strict=False):
                backprop(path, float(value))
                if node.untried:
                    # expand in full (idempotent: duplicate leaves skip)
                    moves = node.untried
                    legal_p = _legal_priors(probs, node.state, moves)
                    if dirichlet_alpha is not None and node is root:
                        alpha = 10.0 / len(moves) if dirichlet_alpha == "auto" else dirichlet_alpha
                        eta = np.random.dirichlet([alpha] * len(moves))
                        node.priors = {
                            m: (1.0 - dirichlet_eps) * p + dirichlet_eps * float(e)
                            for m, p, e in zip(moves, legal_p, eta, strict=False)
                        }
                    else:
                        node.priors = dict(zip(moves, legal_p, strict=False))
                    for m in moves:
                        if isinstance(node.state, rustbridge.RustUltimateGame):
                            # clone + apply in one FFI round trip
                            child_state = node.state.clone_apply(*m)
                        else:
                            child_state = node.state.clone()
                            apply_move(child_state, m)
                        node.children.append(SearchNode(child_state, m))
                    node.untried = []
    counts = {child.move: child.visits for child in root.children}
    return root, counts


def mcts_visit_counts(
    game,
    model,
    budget,
    c_puct=1.5,
    batch_size=BATCH_SIZE,
    dirichlet_alpha=None,
    dirichlet_eps=DIRICHLET_EPS,
):
    _, counts = mcts_search(
        game,
        model,
        budget,
        c_puct,
        batch_size=batch_size,
        dirichlet_alpha=dirichlet_alpha,
        dirichlet_eps=dirichlet_eps,
    )
    return counts


# ---------------------------------------------------------------
# Policy inspection: the raw priors, no search
# ---------------------------------------------------------------


@torch.no_grad()
def policy_vector(game, model):
    """Raw policy head for `game`: an 81-dim vector masked to the legal
    moves and renormalised (mover's view — the net is state-only). Returns
    None when no usable model output lands on a legal move (e.g. an
    untrained net that prefers only illegal moves). One forward pass, no
    search — this is what the assistant's board heat shows, distinct from
    the visit-share ranking the MCTS analysis lists."""
    model.eval()  # BatchNorm running stats, same as the search path
    state = encode(game).unsqueeze(0).to(DEVICE)
    policies, _values = model(state)
    probs = F.softmax(policies, dim=1)[0].cpu().numpy()
    mask = np.zeros(81, dtype=np.float32)
    for m, i in game.legal_moves():
        mask[m * 9 + i] = 1.0
    probs = probs * mask
    total = probs.sum()
    if total <= 0:
        return None
    return probs / total


def select_move(game, model, budget=800, temp=0.0, c_puct=1.5, batch_size=BATCH_SIZE):
    model = model.to(DEVICE)  # callers may pass a CPU model
    root, counts = mcts_search(game, model, budget, c_puct, batch_size=batch_size)
    if not counts:
        legal = game.legal_moves()
        return random.choice(legal) if legal else None
    moves = list(counts.keys())
    n = np.array([counts[m] for m in moves], dtype=np.float64)
    if temp <= 0.01:
        # Robust pick: among sufficiently visited children choose the move with
        # the best value for the side to move; fall back to the most visited.
        pool = [m for m in moves if counts[m] >= max(MIN_VISIT_FLOOR, budget // MIN_VISIT_DIVISOR)]
        if not pool:
            pool = moves
        if len(pool) > 1:
            child_by_move = {c.move: c for c in root.children}
            best_m, best_q = pool[0], -float("inf")
            for move in pool:
                q = -child_by_move[move].q
                if q > best_q:
                    best_q, best_m = q, move
            return best_m
        return pool[0]
    p = n ** (1.0 / temp)
    total = p.sum()
    if total <= 0:
        return random.choice(moves)
    p /= total
    return moves[int(np.random.choice(len(moves), p=p))]


def alphazero_move(game, model, budget=800, batch_size=BATCH_SIZE):
    return select_move(game, model, budget, temp=0.0, batch_size=batch_size)


# ---------------------------------------------------------------
# Training (self-play)
# ---------------------------------------------------------------


def model_path(game_type):
    return os.path.join(MODEL_DIR, "az_%s.safetensors" % game_type)


def alphazero_model_dir():
    return MODEL_DIR


def make_game(game_type):
    if game_type == "normal":
        from core.game import NormalGame

        return NormalGame()
    # the Rust state layer IS the ultimate game implementation (D-removal:
    # the pure-Python UltimateGame retired); the cdylib is a hard
    # prerequisite and RustUltimateGame.__init__ raises without it
    return rustbridge.RustUltimateGame()


def _save_model(model, size, channels, blocks, path):
    export_safetensors(model, path, size=size, channels=channels, blocks=blocks)


def _infer_arch_from_sd(sd, default_channels=32, default_blocks=3):
    pol_w = sd.get("pol_fc.weight")
    size = (9 if int(pol_w.shape[0]) == 81 else 3) if pol_w is not None else 9
    conv_w = sd.get("conv_in.weight")
    channels = int(conv_w.shape[0]) if conv_w is not None else default_channels
    block_ids = set()
    for k in sd:
        if k.startswith("blocks."):
            parts = k.split(".")
            if len(parts) >= 2 and parts[1].isdigit():
                block_ids.add(int(parts[1]))
    blocks = (max(block_ids) + 1) if block_ids else default_blocks
    return size, channels, blocks


def load_checkpoint(path, *, device=None, default_channels=32, default_blocks=3):
    """Load an AZNet checkpoint from `.safetensors` (canonical) or legacy `.pt`.

    Returns ``(model, size, channels, blocks)`` in eval mode on ``device``.
    """
    target = DEVICE if device is None else device
    safe = writable_path(path)
    if safe.endswith(".safetensors"):
        from safetensors import safe_open

        with safe_open(safe, framework="pt", device="cpu") as fh:
            meta = fh.metadata() or {}
            sd = {k: fh.get_tensor(k) for k in fh.keys()}  # noqa: SIM118  # safe_open isn't iterable
        inf_size, inf_ch, inf_blk = _infer_arch_from_sd(
            sd, default_channels=default_channels, default_blocks=default_blocks
        )
        size = int(meta.get("size", inf_size))
        channels = int(meta.get("channels", inf_ch))
        blocks = int(meta.get("blocks", inf_blk))
        model = AZNet(size, channels, blocks).to(target)
        incompatible = model.load_state_dict(sd, strict=False)
        bad_missing = [
            k for k in incompatible.missing_keys if not k.endswith(".num_batches_tracked")
        ]
        if bad_missing or incompatible.unexpected_keys:
            raise ValueError(
                f"{safe}: incompatible weights (missing={bad_missing}, "
                f"unexpected={incompatible.unexpected_keys})"
            )
    else:
        ckpt = torch.load(safe, map_location="cpu", weights_only=True)
        if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
            raise ValueError(f"{safe}: not a _save_model checkpoint (state_dict/size/...)")
        size = ckpt["size"]
        channels = ckpt.get("channels", default_channels)
        blocks = ckpt.get("blocks", default_blocks)
        model = AZNet(size, channels, blocks).to(target)
        model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, size, channels, blocks


def export_safetensors(model, path, *, size=None, channels=None, blocks=None):
    """Save eval weights in the single canonical `.safetensors` format shared by
    PyTorch and Rust (`sba-core` net.rs reads tensor names 1:1). Returns the
    file's sha256 so self-play records trace to the exact weights used."""
    import hashlib

    from safetensors.torch import save_file

    sd = {
        k: v.detach().cpu().contiguous()
        for k, v in model.state_dict().items()
        if v.dtype.is_floating_point  # int64 num_batches_tracked is torch-only
    }
    meta = {"format_version": "1"}
    if size is not None:
        meta["size"] = str(int(size))
    if channels is not None:
        meta["channels"] = str(int(channels))
    if blocks is not None:
        meta["blocks"] = str(int(blocks))
    safe = writable_path(path)
    os.makedirs(os.path.dirname(safe) or ".", exist_ok=True)
    save_file(sd, safe, metadata=meta)
    with open(safe, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def _ckpt_path(save_path, game):
    """Numbered checkpoint next to the canonical model file: the
    scale curve needs EVERY ckpt_every point on disk — the old code
    overwrote one path and the 600/2000/6000 curve points were lost."""
    stem, ext = os.path.splitext(save_path)
    return "%s_%04d%s" % (stem, game, ext or ".safetensors")


class _TrainingCsv:
    """Per-iteration training-curve logger: one CSV row per completed
    game, flushed immediately so a killed run still leaves usable data.

    One file = one run lineage: a fresh run overwrites, a resumed run
    appends without a second header, so the report's single-run curve can
    span both stages of the recipe."""

    HEADER = [
        "stage",
        "game",
        "elapsed_s",
        "lr",
        "loss",
        "positions",
        "temp",
        "eval_w",
        "eval_d",
        "eval_l",
        "ckpt",
        "loss_p",
        "loss_v",
    ]

    def __init__(self, path, resume=False):
        self._append = bool(resume) and os.path.exists(path)
        safe = writable_path(path)
        # Kept open for the whole training run (flushed per row, closed by
        # _TrainingCsv.close) — a `with` block would close it immediately.
        self._f = open(  # noqa: SIM115 - long-lived handle, closed by close()
            safe, "a" if self._append else "w", newline="", encoding="utf-8"
        )
        self._w = csv.writer(self._f)
        if not self._append:
            self._w.writerow(self.HEADER)

    def write(
        self,
        stage,
        game,
        elapsed_s,
        lr,
        loss,
        positions,
        temp,
        ev=None,
        ckpt="",
        loss_p=None,
        loss_v=None,
    ):
        self._w.writerow(
            [
                stage,
                game,
                f"{elapsed_s:.1f}",
                f"{lr:.6f}",
                "" if loss is None else f"{loss:.4f}",
                positions,
                f"{temp:.3f}",
                ev[0] if ev else "",
                ev[1] if ev else "",
                ev[2] if ev else "",
                ckpt,
                "" if loss_p is None else f"{loss_p:.4f}",
                "" if loss_v is None else f"{loss_v:.4f}",
            ]
        )
        self._f.flush()

    def close(self):
        if self._f is not None:
            self._f.close()
            self._f = None


# ---------------------------------------------------------------
# Recipe helpers: D4 flip augmentation and root-mean value target
# ---------------------------------------------------------------


def _aug_state(state, t):
    """Apply D4 transform t (0..7) to the spatial planes of an encoded state."""
    if t == 0:
        return state
    s = state
    if t == 1:
        s = torch.rot90(s, -1, dims=(1, 2))
    elif t == 2:
        s = torch.rot90(s, 2, dims=(1, 2))
    elif t == 3:
        s = torch.rot90(s, 1, dims=(1, 2))
    elif t == 4:
        s = torch.flip(s, dims=(2,))
    elif t == 5:
        s = torch.flip(s, dims=(1,))
    elif t == 6:
        s = torch.transpose(s, 1, 2)
    else:  # t == 7: anti-diagonal reflection
        s = torch.flip(torch.transpose(s, 1, 2), dims=(1, 2))
    return s


def _aug_perms(size):
    """Policy-index permutations of the 8 D4 transforms of an NxN board.

    Derived by simulating ``_aug_state`` on one-hot grids in ``move_index``
    order (flat ``0..8`` for 3x3; macro-major ``m * 9 + i`` for 9x9), so the
    policy permutation matches the spatial tensor transform for both modes.
    """
    perms = []
    for t in range(8):
        perm = []
        for idx in range(size * size):
            if size == 9:
                m, cell = divmod(idx, 9)
                mr, mc = divmod(m, 3)
                ir, ic = divmod(cell, 3)
                r, c = mr * 3 + ir, mc * 3 + ic
            else:
                r, c = divmod(idx, size)
            grid = torch.zeros(1, size, size)
            grid[0, r, c] = 1.0
            moved = _aug_state(grid, t)
            rr, cc = torch.nonzero(moved[0])[0].tolist()
            if size == 9:
                mr2, ir2 = divmod(rr, 3)
                mc2, ic2 = divmod(cc, 3)
                perm.append((mr2 * 3 + mc2) * 9 + (ir2 * 3 + ic2))
            else:
                perm.append(rr * size + cc)
        perms.append(perm)
    return perms


_AUG_POLICY = {}


def _augment_sample(state, target, t, size):
    """Apply D4 transform t (0..7) to an encoded state tensor and policy.

    Both the spatial op and the policy permutation come from ``_aug_state``,
    so the active-macro plane and macro routing stay consistent. ``target``
    is a 1-D numpy array over all cells.
    """
    if t == 0:
        return state, target
    perms = _AUG_POLICY.get(size)
    if perms is None:
        perms = _aug_perms(size)
        _AUG_POLICY[size] = perms
    # Scatter: the probability at old cell i moves to new cell perms[t][i]
    # (the forward map), matching the spatial transform direction.
    moved = np.empty_like(target)
    moved[perms[t]] = target
    return _aug_state(state, t), moved


def _root_value(root):
    """Mean value for the side to move, weighted by root children visits.

    Each child's wins are recorded in the child's own side-to-move frame
    (backprop flips sign per ply), so the root side-to-move's value for a
    child is -child.wins / child.visits (same sign as SearchNode.best_child).
    """
    tot_v = tot = 0.0
    for child in root.children:
        if child.visits:
            tot_v += child.visits * (-child.wins / child.visits)
            tot += child.visits
    return tot_v / tot if tot else 0.0


def self_play_game(
    make_game_fn,
    model,
    sims,
    temp,
    dirichlet_eps=DIRICHLET_EPS,
    value_target="root_mean",
    temp_moves=0,
):
    game = make_game_fn()
    states, targets, players, values = [], [], [], []
    ply = 0
    while not game.is_over():
        legal = game.legal_moves()
        root, counts = mcts_search(
            game, model, sims, dirichlet_alpha="auto", dirichlet_eps=dirichlet_eps
        )
        value = _root_value(root)
        n = np.array([counts.get(m, 0) for m in legal], dtype=np.float64)
        n = n + 1e-8
        # Standard AlphaZero: train on raw visit proportions (temp=1.0); apply
        # sampling temperature ONLY when selecting the move to play.
        target_p = n / n.sum()
        eff_temp = sampling_temp(ply, temp, temp_moves, TEMP_MIN)
        if eff_temp > 0.01:
            sample_p = n ** (1.0 / eff_temp)
            sample_p = sample_p / sample_p.sum()
        else:
            sample_p = np.zeros_like(n)
            sample_p[int(np.argmax(n))] = 1.0
        states.append(encode(game))
        target = np.zeros(size_of(game) ** 2, dtype=np.float32)
        for mv, pr in zip(legal, target_p, strict=False):
            target[move_index(game, mv)] = pr
        targets.append(target)
        players.append(game.current)
        values.append(value)
        idx = int(np.random.choice(len(legal), p=sample_p))
        apply_move(game, legal[idx])
        ply += 1
    result = game.result()
    if value_target == "root_mean":
        zs = list(values)
    else:
        zs = []
        for p in players:
            zs.append(0.0 if result == "D" else (1.0 if p == result else -1.0))
    return states, targets, zs


# Multi-process self-play (spawn-safe): each worker owns a GIL and a model copy,
# takes the latest weights per task and stays stateless; only the parent optimizes.

_MP_RESULTS_Q = None


def _mp_worker_init(results_q):
    global _MP_RESULTS_Q
    _MP_RESULTS_Q = results_q
    # spawn children inherit the parent's console; 8 of them spamming
    # MIOpen/torch warnings tears apart a fullscreen TUI - divert to a file
    try:
        log_path = os.path.join(MODEL_DIR, "..", "logs", "mp-worker-%d.log" % os.getpid())
        os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
        safe_log = writable_path(os.path.abspath(log_path))
        # stdout/stderr stay redirected for the worker's lifetime; atexit
        # closes it — a `with` block would restore the streams at once.
        sink = open(safe_log, "w", buffering=1)  # noqa: SIM115
        sys.stdout = sink
        sys.stderr = sink
    except OSError as exc:
        # the sink is the only thing that keeps 8 workers from tearing
        # apart a fullscreen TUI; when it cannot be created say so on the
        # console we failed to redirect, instead of failing silently
        print("[worker %d] log redirect failed: %s" % (os.getpid(), exc), file=sys.stderr)


def _mp_play_game(
    idx,
    weights,
    size,
    channels,
    blocks,
    sims,
    dirichlet_eps,
    games,
    game_type,
    value_target,
    temp_moves=0,
):
    model = AZNet(size, channels, blocks).to(DEVICE)
    model.load_state_dict(weights)
    model.eval()
    temp = temp_at_game(idx - 1, games)
    try:
        states, targets, zs = self_play_game(
            lambda: make_game(game_type),
            model,
            sims,
            temp,
            dirichlet_eps,
            value_target=value_target,
            temp_moves=temp_moves,
        )
        _MP_RESULTS_Q.put((idx, (states, targets, zs)))
    except Exception as e:  # noqa: BLE001 - keep the run alive
        _MP_RESULTS_Q.put((idx, e))


def _save_ckpt(
    model, size, channels, blocks, save_path, at, games, on_event, quiet, progress, game_type
):
    """Write the numbered checkpoint and announce it.

    Both trainers call this; the event used to report `save_path` while the
    file actually written was `ckpt_at`, so the UI listed the same path for
    every checkpoint.
    """
    ckpt_at = _ckpt_path(save_path, at)
    _save_model(model, size, channels, blocks, ckpt_at)
    if on_event:
        on_event({"type": "ckpt", "game": at, "path": ckpt_at})
    if not quiet:
        line = "checkpoint %d/%d -> %s" % (at, games, ckpt_at)
        if progress:
            progress.console.print("[yellow]" + line + "[/yellow]")
        else:
            print("[%s] checkpoint %d/%d -> %s" % (game_type, at, games, ckpt_at), flush=True)
    return ckpt_at


def _optimize_step(model, optimizer, replay, steps_per_game, augment, size, policy_loss):
    """One game's worth of SGD steps on a replay batch.

    Shared by the single-process and the multiprocess trainer: the two copies
    used to be identical apart from variable names, so every change to the
    loss or the augmentation had to be made twice.
    """
    model.train()
    total_loss = 0.0
    total_lp = 0.0
    total_lv = 0.0
    lengths = np.array([len(g[0]) for g in replay], dtype=np.int64)
    total_pos = int(lengths.sum())
    if total_pos <= 0:
        model.eval()
        return 0.0, 0.0, 0.0
    # Uniform over POSITIONS: sample a flat index into the concatenated replay
    # and map it back to (game, position) with a cumulative offset. The old
    # loop drew a game ∝ its length and then a position inside it — the same
    # marginal distribution, but 128 Python-level draws per step instead of
    # one vectorised call. Offsets are rebuilt per step because the replay
    # changes between games.
    offsets = np.zeros(len(lengths), dtype=np.int64)
    if len(lengths) > 1:
        np.cumsum(lengths[:-1], out=offsets[1:])
    for _ in range(steps_per_game):
        # Fixed batch size (with replacement when replay is small) keeps one
        # tensor shape per process: MIOpen only looks up kernels once.
        flat = np.random.randint(0, total_pos, 128)
        gi = np.searchsorted(offsets, flat, side="right") - 1
        pi = flat - offsets[gi]
        states_batch = []
        targets_batch = []
        zs_batch = []
        for g_idx, p_idx in zip(gi.tolist(), pi.tolist(), strict=True):
            g_states, g_targets, g_zs = replay[g_idx]
            st_i = g_states[p_idx]
            tg_i = g_targets[p_idx]
            if augment:
                t = random.randrange(8)
                if t:
                    st_i, tg_i = _augment_sample(st_i, tg_i, t, size)
            states_batch.append(st_i)
            targets_batch.append(tg_i)
            zs_batch.append(g_zs[p_idx])
        batch = torch.stack(states_batch).to(DEVICE)
        target = torch.stack([torch.as_tensor(tg) for tg in targets_batch]).to(DEVICE)
        z = torch.tensor(zs_batch, dtype=torch.float32).to(DEVICE)
        optimizer.zero_grad()
        pred_p, pred_v = model(batch)
        legal_mask = legal_mask_from_states(batch)
        has_legal = legal_mask.any(dim=1, keepdim=True)
        safe_mask = torch.where(has_legal, legal_mask, torch.ones_like(legal_mask))
        masked_logits = pred_p.masked_fill(~safe_mask, -1e9)
        logp = F.log_softmax(masked_logits, dim=1)
        if policy_loss == "kl":
            kl_terms = torch.where(
                target > 0,
                target * (target.clamp_min(1e-8).log() - logp),
                torch.zeros_like(logp),
            )
            loss_p = kl_terms.sum(dim=1).mean()
        else:
            ce_terms = torch.where(target > 0, -(logp * target), torch.zeros_like(logp))
            loss_p = ce_terms.sum(dim=1).mean()
        loss_v = F.mse_loss(pred_v[:, 0], z)
        (loss_p + loss_v).backward()
        optimizer.step()
        lp = float(loss_p.detach())
        lv = float(loss_v.detach())
        total_lp += lp
        total_lv += lv
        total_loss += lp + lv
    model.eval()
    return total_loss, total_lp, total_lv


def _absorb_records(replay, records, *, replay_cap):
    """Append self-play records (replay-ready tuples) to the replay buffer,
    trimming to the cap. Returns total positions absorbed.

    Shared by the single-process and rust self-play paths: the rust bridge
    hands back one tuple per record file, the python path one per game —
    the replay semantics are identical."""
    total = 0
    for states, targets, zs in records:
        replay.append((states, targets, zs))
        if len(replay) > replay_cap:
            replay.pop(0)
        total += len(states)
    return total


def _make_eval_openings(cfg, make_game_fn):
    """Fixed paired openings for the in-training gauge.

    A fixed seed so every eval checkpoint across the run faces the exact same
    openings (cuts variance vs unseeded empty-board repeats).
    """
    rng = random.Random(2026)
    openings = []
    for _ in range(cfg.eval_games):
        g = make_game_fn()
        seq = []
        for _p in range(max(0, cfg.eval_opening_plies)):
            if g.is_over():
                break
            mv = rng.choice(g.legal_moves())
            seq.append(mv)
            apply_move(g, mv)
        openings.append(seq)
    return openings


def _make_evaluate(cfg, model, eval_openings, make_game_fn):
    """Return the in-training gauge: paired openings, same-budget AZ vs eval_ai."""

    def evaluate():
        from engines.ai import get_ai_move

        wins = draws = losses = 0
        for opening in eval_openings:
            for az_first in (True, False):
                game = make_game_fn()
                for mv in opening:
                    if game.is_over():
                        break
                    apply_move(game, mv)
                while not game.is_over():
                    az_turn = game.current == X if az_first else game.current == O
                    if az_turn:
                        apply_move(game, alphazero_move(game, model, cfg.eval_az_sims))
                    else:
                        apply_move(game, get_ai_move(game, cfg.eval_ai, cfg.eval_sims))
                r = game.result()
                az_won = (r == X and az_first) or (r == O and not az_first)
                if az_won:
                    wins += 1
                elif r == "D":
                    draws += 1
                else:
                    losses += 1
        return wins, draws, losses

    return evaluate


def train(cfg, ctx=None, hooks=None):
    """One training run on the shared config shape.

    `cfg` is a TrainCfg (the one config BOTH trainer paths consume — this
    signature and _train_multiprocess(cfg, ctx, hooks) below are the same
    shape); `ctx`, when given, receives the live objects train() builds
    (model/optimizer/evaluate/replay/start — construction stays here, the
    caller only opts into observing them); `hooks` carries the optional
    observers (on_event today, csv_log/progress/task filled in here).

    The body is unchanged from the keyword-signature era: the unpack below
    IS the signature change — the engine arbitration, the rust round loop /
    retry, the guard and the seed-base arithmetic are verbatim.
    """
    hooks = hooks or TrainHooks()
    ctx = ctx or TrainCtx()
    on_event = hooks.on_event
    (
        game_type,
        games,
        sims,
        eval_every,
        lr,
        seed,
        save,
        quiet,
        steps_per_game,
        replay_cap,
        channels,
        blocks,
        ckpt_every,
        dirichlet_eps,
        workers,
        weight_decay,
        value_target,
        policy_loss,
        augment,
        stage,
        resume,
        save_path,
        eval_ai,
        eval_sims,
        eval_az_sims,
        eval_opening_plies,
        temp_moves,
        csv_path,
        selfplay_engine,
        selfplay_exe,
        round_games,
        selfplay_procs,
    ) = (
        cfg.game_type,
        cfg.games,
        cfg.sims,
        cfg.eval_every,
        cfg.lr,
        cfg.seed,
        cfg.save,
        cfg.quiet,
        cfg.steps_per_game,
        cfg.replay_cap,
        cfg.channels,
        cfg.blocks,
        cfg.ckpt_every,
        cfg.dirichlet_eps,
        cfg.workers,
        cfg.weight_decay,
        cfg.value_target,
        cfg.policy_loss,
        cfg.augment,
        cfg.stage,
        cfg.resume,
        cfg.save_path,
        cfg.eval_ai,
        cfg.eval_sims,
        cfg.eval_az_sims,
        cfg.eval_opening_plies,
        cfg.temp_moves,
        cfg.csv_path,
        cfg.selfplay_engine,
        cfg.selfplay_exe,
        cfg.round_games,
        cfg.selfplay_procs,
    )
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
    size = 3 if game_type == "normal" else 9
    if resume:
        model, size, channels, blocks = load_checkpoint(
            resume, device=DEVICE, default_channels=128, default_blocks=5
        )
        if not quiet:
            print(
                "[%s] resumed from %s (channels=%d blocks=%d)"
                % (game_type, resume, channels, blocks),
                flush=True,
            )
    else:
        model = AZNet(size, channels, blocks).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    def make_game_fn():
        return make_game(game_type)

    start = time.time()
    save_path = save_path or model_path(game_type)
    use_network = stage == 2
    # the training curve defaults to next to the model; explicit
    # --csv wins, save=False without --csv means no file at all
    if csv_path is None and save:
        csv_path = os.path.splitext(save_path)[0] + ".csv"
    csv_log = _TrainingCsv(csv_path, resume) if csv_path else None
    positions_total = 0
    # rich progress on a real terminal; plain milestone prints elsewhere
    # (CI logs, pipes, quiet runs). The CSV is the data record either way.
    progress = None
    task = None
    if not quiet:
        try:
            from ui import cli_output

            con = cli_output.console()
        except ImportError:
            con = None
        if con is not None and sys.stdout.isatty():
            from rich.progress import (
                BarColumn,
                Progress,
                SpinnerColumn,
                TaskProgressColumn,
                TextColumn,
                TimeElapsedColumn,
                TimeRemainingColumn,
            )

            progress = Progress(
                SpinnerColumn(),
                TextColumn("[bold]{task.description}"),
                BarColumn(bar_width=None),
                TaskProgressColumn(),
                TextColumn("{task.completed}/{task.total} games"),
                TimeElapsedColumn(),
                TimeRemainingColumn(),
                console=con,
            )
            progress.start()
            task = progress.add_task(f"train {game_type} @ {sims} sims/move", total=games)

    eval_openings = _make_eval_openings(cfg, make_game_fn)
    evaluate = _make_evaluate(cfg, model, eval_openings, make_game_fn)

    replay = deque(maxlen=replay_cap)
    # Self-play engine arbitration (Route B):
    # - Stage 1 (pure-MCTS) on Ultimate ALWAYS runs inside native sba_selfplay
    #   (--mode pure-mcts); no duplicate Python C-wrapper path remains.
    # - Stage 2 (neural) prefers rust when built/requested, and keeps the
    #   PyTorch ROCm 256-batch channel for training throughput + Normal 3x3.
    engine, exe = rustselfplay.resolve_engine(selfplay_engine, selfplay_exe)
    if stage == 1:
        if game_type != "ultimate":
            raise ValueError("stage 1 pure-MCTS self-play supports ultimate only")
        if selfplay_engine == "python":
            raise ValueError(
                "stage 1 pure-MCTS self-play runs via native sba_selfplay only "
                "(use --selfplay-engine auto or rust)"
            )
        if engine != "rust" or not exe:
            raise RuntimeError(
                "stage 1 pure-MCTS self-play requires sba_selfplay "
                "(build sba-core via `python dev.py build` or pass --selfplay-exe)"
            )
    elif engine == "rust" and not exe:
        raise RuntimeError(
            "selfplay-engine=rust: no sba_selfplay exe found "
            "(build sba-core via `python dev.py build` or pass --selfplay-exe)"
        )
    if on_event:
        on_event({"type": "selfplay_engine", "engine": engine, "workers": workers})
    # sba_selfplay supports both stage 1 (pure C MCTS) and stage 2 (network)
    # on Ultimate boards with root_mean or terminal value targets; only Normal
    # or unknown combinations reject/downgrade (stage 2 only).
    rust_unsupported = (
        game_type != "ultimate" or stage not in (1, 2) or value_target not in VALUE_TARGETS
    )
    if engine == "rust" and rust_unsupported:
        if selfplay_engine == "rust":
            raise ValueError(
                "--selfplay-engine rust is incompatible with --game-type %s / "
                "--stage %d / --value-target %s (rust exe supports ultimate "
                "stage 1-2 with root_mean or terminal)" % (game_type, stage, value_target)
            )
        engine = "python"
        if on_event:
            on_event(
                {
                    "type": "selfplay_engine",
                    "engine": "python",
                    "reason": "game_type/stage/value_target unsupported by rust path",
                }
            )

    def _absorb_game(records, it, temp):
        """One game's post-processing, shared verbatim by the single-process
        and the rust self-play paths (audit M12 — one copy, not two): absorb
        the records into the replay, anneal the LR, run one optimize step,
        then the checkpoint / eval-gauge / CSV / game-event bookkeeping.
        Returns the step's total loss."""
        nonlocal positions_total
        positions_total += _absorb_records(replay, records, replay_cap=replay_cap)
        # Linear LR annealing: full rate early, a 5x drop by the final game.
        optimizer.param_groups[0]["lr"] = lr * max(0.2, 1.0 - it / games)
        total_loss, total_lp, total_lv = _optimize_step(
            model, optimizer, replay, steps_per_game, augment, size, policy_loss
        )
        ckpt_at = ""
        if save and ckpt_every and it % ckpt_every == 0:
            ckpt_at = _save_ckpt(
                model,
                size,
                channels,
                blocks,
                save_path,
                it,
                games,
                on_event,
                quiet,
                progress,
                game_type,
            )
        if (it % max(1, eval_every) == 0 or it == games) and on_event:
            on_event({"type": "eval_start", "game": it})
        ev = None
        # the gauge runs regardless of quiet — quiet mutes the PRINT, not
        # the data: the CSV curve needs the win-rate column
        if it % max(1, eval_every) == 0 or it == games:
            el = time.time() - start
            ev = evaluate()
            w, d, loss = ev
            if not quiet:
                line = (
                    "eval game %d/%d - win=%d draw=%d loss=%d - loss=%.3f (p=%.3f v=%.3f)"
                    " - %.0fs - AZ@%d vs %s@%d (open=%d)"
                    % (
                        it,
                        games,
                        w,
                        d,
                        loss,
                        total_loss / steps_per_game,
                        total_lp / steps_per_game,
                        total_lv / steps_per_game,
                        el,
                        eval_az_sims,
                        eval_ai,
                        eval_sims,
                        eval_opening_plies,
                    )
                )
                if progress:
                    progress.console.print(line)
                else:
                    print(
                        "[%s] game %d/%d  win=%d draw=%d loss=%d  loss=%.3f (p=%.3f v=%.3f)  (%.0fs)"
                        "  [eval: AZ@%d vs %s@%d open=%d]"
                        % (
                            game_type,
                            it,
                            games,
                            w,
                            d,
                            loss,
                            total_loss / steps_per_game,
                            total_lp / steps_per_game,
                            total_lv / steps_per_game,
                            el,
                            eval_az_sims,
                            eval_ai,
                            eval_sims,
                            eval_opening_plies,
                        ),
                        flush=True,
                    )
        if csv_log:
            csv_log.write(
                stage,
                it,
                time.time() - start,
                optimizer.param_groups[0]["lr"],
                total_loss / steps_per_game,
                positions_total,
                temp,
                ev,
                ckpt_at,
                loss_p=total_lp / steps_per_game,
                loss_v=total_lv / steps_per_game,
            )

        if progress:
            progress.advance(task)
        if on_event:
            on_event(
                {
                    "type": "game",
                    "game": it,
                    "games": games,
                    "stage": stage,
                    "lr": optimizer.param_groups[0]["lr"],
                    "loss": total_loss / steps_per_game,
                    "loss_p": total_lp / steps_per_game,
                    "loss_v": total_lv / steps_per_game,
                    "positions": positions_total,
                    "temp": temp,
                    "eval": ev,
                    "elapsed": time.time() - start,
                }
            )
        return total_loss

    try:
        if engine == "rust":
            # Phase A: rounds of exe self-play. Weights are exported per
            # round, the exe writes one safetensors record per game, and the
            # records are absorbed IN ORDER — one optimize step + one `game`
            # event per game, the same semantics as the python path.
            logs_dir = os.path.normpath(os.path.join(MODEL_DIR, "..", "logs"))
            os.makedirs(logs_dir, exist_ok=True)
            it = 1
            while it <= games:
                r_end = min(it + round_games - 1, games)
                round_games_n = r_end - it + 1
                # round schedule endpoint (ruling: computed once before the
                # first run_round call, reused by the retry so both calls of
                # this round interpolate to the same end temperature)
                temp_end = temp_at_game(r_end - 1, games)
                out_dir = writable_path(tempfile.mkdtemp(prefix=f"selfplay-r{it}-", dir=logs_dir))
                weights_path = (
                    writable_path(os.path.join(out_dir, "weights.safetensors"))
                    if use_network
                    else None
                )
                retry_dir = out_dir + "-retry"
                try:
                    if use_network:
                        export_safetensors(model, weights_path)
                    round_args = rustselfplay.RoundArgs(
                        weights_path=weights_path,
                        out_dir=out_dir,
                        games=round_games_n,
                        sims=sims,
                        threads=workers,
                        # spec §3.4: seed = --seed-base + game index. The exe adds
                        # the round-local idx (sba_selfplay.rs), so each round
                        # starts one past the previous round's last absolute game
                        # index — no seed stream is ever replayed across rounds
                        seed_base=(seed or 0) + (it - 1),
                        temp_start=temp_at_game(it - 1, games),
                        temp_end=temp_end,
                        temp_min=TEMP_MIN,
                        temp_moves=temp_moves,
                        c_puct=DEFAULT_C_PUCT,
                        dirichlet_eps=dirichlet_eps,
                        mode="network" if use_network else "pure-mcts",
                        value_target=value_target,
                        uct_c=float(config.cfg_engine("uct_c", 1.4)),
                        dynamic_uct=bool(config.cfg_engine("dynamic_uct", True)),
                        rollout_heuristic=bool(config.cfg_engine("rollout_heuristic", True)),
                        symmetry=bool(config.cfg_engine("symmetry", True)),
                        use_pattern=bool(config.cfg_engine("c_rollout_pattern", False)),
                    )
                    res = rustselfplay.run_round(
                        round_args,
                        exe=exe,
                        on_event=on_event,
                        # round deadline, not a per-line gap: a legitimate large
                        # round (games x 2min floor) is never falsely killed
                        timeout=max(config.MP_GAME_TIMEOUT, round_games * 120),
                        # K exe processes share the round (disjoint seed
                        # ranges + record indices, merged watchdog) — the merged
                        # round stays ONE round for the retry below, which
                        # re-dispatches the missing games single-process
                        procs=selfplay_procs,
                    )
                    # B4 temp truth: the exe's game_done events report each
                    # game's ACTUAL sampling temp; the CSV/event temp is that
                    # report (keyed by the round-game index the record names
                    # carry), never a Python recomputation of the schedule
                    round_temps = res.get("temps") or {}
                    first_idx = rustselfplay.record_indices(out_dir)
                    first_set = set(first_idx)
                    retry_records = []
                    retry_temps = []
                    if res["crashed"]:
                        if on_event:
                            on_event({"type": "worker_lost", "game": it})
                        # one re-dispatch per missing contiguous index span so
                        # K-process gaps never duplicate or skip seeds
                        missing_indices = [k for k in range(round_games_n) if k not in first_set]
                        if not first_idx and res["games_done"] > 0:
                            missing_indices = list(
                                range(min(res["games_done"], round_games_n), round_games_n)
                            )
                        spans = []
                        for k in missing_indices:
                            if spans and k == spans[-1][0] + spans[-1][1]:
                                spans[-1] = (spans[-1][0], spans[-1][1] + 1)
                            else:
                                spans.append((k, 1))
                        for span_i, (span_start, span_len) in enumerate(spans):
                            span_dir = retry_dir if span_i == 0 else f"{retry_dir}-{span_i}"
                            span_args = replace(
                                round_args,
                                out_dir=span_dir,
                                games=span_len,
                                seed_base=(seed or 0) + (it - 1) + span_start,
                                temp_start=temp_at_game(it - 1 + span_start, games),
                                temp_end=temp_at_game(it - 1 + span_start + span_len - 1, games),
                            )
                            res = rustselfplay.run_round(
                                span_args,
                                exe=exe,
                                on_event=on_event,
                                timeout=max(config.MP_GAME_TIMEOUT, round_games * 120),
                            )
                            if res["crashed"]:
                                raise RuntimeError(
                                    "rust self-play died twice: %s" % res["stderr_tail"]
                                )
                            sp_temps = res.get("temps") or {}
                            sp_idx = rustselfplay.record_indices(span_dir)
                            sp_recs = rustselfplay.load_records(span_dir)
                            for j, rec in enumerate(sp_recs):
                                retry_records.append(rec)
                                retry_temps.append(
                                    sp_temps.get(sp_idx[j]) if j < len(sp_idx) else None
                                )
                            if span_i > 0:
                                shutil.rmtree(span_dir, ignore_errors=True)
                    # record_indices pairs position-for-position with
                    # load_records, so each record finds its exe-reported temp
                    records = rustselfplay.load_records(out_dir) + retry_records
                    if not records:
                        raise RuntimeError(
                            "rust self-play produced no records for round starting at game %d" % it
                        )
                    for pos, (g_states, g_targets, g_zs) in enumerate(records):
                        if pos < len(first_idx):
                            temp = round_temps.get(first_idx[pos])
                        else:
                            temp = retry_temps[pos - len(first_idx)]
                        if temp is None:
                            # no exe-reported temp for this record (an exe older
                            # than the game_done temp field): keep the historical
                            # round-schedule estimate for exactly that game
                            temp = temp_at_game(it - 1, games)
                        _absorb_game([(g_states, g_targets, g_zs)], it, temp)
                        it += 1
                finally:
                    shutil.rmtree(out_dir, ignore_errors=True)
                    shutil.rmtree(retry_dir, ignore_errors=True)
        elif workers > 1:
            # the handoff keeps one config shape: the caller's cfg plus the
            # fields train() derives (size / use_network / save_path), the
            # caller's ctx filled with the live objects, the caller's hooks
            # filled with the loggers built here
            ctx.model = model
            ctx.optimizer = optimizer
            ctx.evaluate = evaluate
            ctx.replay = replay
            ctx.start = start
            hooks.csv_log = csv_log
            hooks.progress = progress
            hooks.task = task
            return _train_multiprocess(
                replace(cfg, size=size, save_path=save_path),
                ctx,
                hooks,
            )
        else:
            for it in range(1, games + 1):
                temp = temp_at_game(it - 1, games)
                states, targets, zs = self_play_game(
                    make_game_fn,
                    model,
                    sims,
                    temp,
                    dirichlet_eps,
                    value_target=value_target,
                    temp_moves=temp_moves,
                )
                _absorb_game([(states, targets, zs)], it, temp)

        if save:
            _save_model(model, size, channels, blocks, save_path)
            if not quiet:
                print("saved", save_path)
            if on_event:
                on_event({"type": "saved", "path": save_path})
        return model
    finally:
        if csv_log:
            csv_log.close()
        if progress:
            progress.stop()


@dataclass
class TrainCfg:
    """What to train: the one config BOTH trainer paths consume.

    The 22 knobs the multiprocess path needed (they used to be positional
    arguments — with 28 of them, passing `sims` where `eval_every` belonged
    silently changed the schedule and no type check could catch it) merged
    with the tunables train()'s keyword signature carried, so `train(cfg,
    ctx)` and `_train_multiprocess(cfg, ctx, hooks)` finally share one shape.

    Keyword construction is the point. `size` and `save_path`
    are derivation targets: train() fills them in (from game_type / resume)
    before handing the cfg to the multiprocess path.
    """

    games: int = 300
    sims: int = 80
    eval_every: int = 25
    lr: float = 1e-3
    save: bool = True
    quiet: bool = False
    steps_per_game: int = 1
    replay_cap: int = 3000
    size: int = 9
    channels: int = 128
    blocks: int = 5
    ckpt_every: int | None = None
    dirichlet_eps: float = DIRICHLET_EPS
    workers: int = 1
    game_type: str = "ultimate"
    value_target: str = "root_mean"
    policy_loss: str = "kl"
    augment: bool = True
    save_path: str | None = None
    eval_games: int = 20
    seed: int | None = None
    weight_decay: float = 1e-4
    stage: int = 2
    resume: str | None = None
    eval_ai: str = "MCTS"
    eval_sims: int = DEFAULT_EVAL_SIMS
    eval_az_sims: int = DEFAULT_EVAL_AZ_SIMS
    eval_opening_plies: int = DEFAULT_EVAL_OPENING_PLIES
    temp_moves: int = DEFAULT_TEMP_MOVES
    csv_path: str | None = None
    selfplay_engine: str = "auto"
    selfplay_exe: str | None = None
    round_games: int = 32
    selfplay_procs: int = 1  # exe processes per rust round (stream overlap attempt)

    def __post_init__(self):
        self.value_target = normalize_value_target(self.value_target)


@dataclass
class TrainCtx:
    """The live objects a trainer mutates.

    train() constructs all of them itself and fills a passed-in ctx (callers
    opt into observing, not into building); _train_multiprocess consumes the
    same object, so the handoff keeps one shape."""

    model: object = None
    optimizer: object = None
    evaluate: object = None
    replay: list = None
    start: float = None


@dataclass
class TrainHooks:
    """Optional observers; every field defaults to "nothing"."""

    csv_log: object = None
    progress: object = None
    task: object = None
    on_event: object = None


def _train_multiprocess(cfg, ctx, hooks=None):
    """Multi-process self-play.

    A worker pool plays the games (each task carries the latest weights and
    uses its own GPU model copy); the main process collects results, runs the
    optimizer, checkpoints and evaluates. Spawn context is required on
    Windows; the pool transparently replaces crashed workers.
    """
    import multiprocessing as mp

    hooks = hooks or TrainHooks()
    # Unpacked once, for readability only: the signature is the contract,
    # so the body below stays identical to the single-process trainer.
    (
        games,
        sims,
        eval_every,
        lr,
        save,
        quiet,
        steps_per_game,
        replay_cap,
        size,
        channels,
        blocks,
        ckpt_every,
        dirichlet_eps,
        workers,
        game_type,
        value_target,
        policy_loss,
        augment,
        save_path,
    ) = (
        cfg.games,
        cfg.sims,
        cfg.eval_every,
        cfg.lr,
        cfg.save,
        cfg.quiet,
        cfg.steps_per_game,
        cfg.replay_cap,
        cfg.size,
        cfg.channels,
        cfg.blocks,
        cfg.ckpt_every,
        cfg.dirichlet_eps,
        cfg.workers,
        cfg.game_type,
        cfg.value_target,
        cfg.policy_loss,
        cfg.augment,
        cfg.save_path,
    )
    model, optimizer = ctx.model, ctx.optimizer
    evaluate, replay, start = ctx.evaluate, ctx.replay, ctx.start
    csv_log, progress = hooks.csv_log, hooks.progress
    task, on_event = hooks.task, hooks.on_event

    mpctx = mp.get_context("spawn")
    results_q = mpctx.Queue()
    pool = mpctx.Pool(workers, initializer=_mp_worker_init, initargs=(results_q,))

    def submit(idx):
        weights = {k: v.cpu() for k, v in model.state_dict().items()}
        return pool.apply_async(
            _mp_play_game,
            (
                idx,
                weights,
                size,
                channels,
                blocks,
                sims,
                dirichlet_eps,
                games,
                game_type,
                value_target,
                cfg.temp_moves,
            ),
        )

    next_idx = 1
    first_wave = min(workers, games)
    for k in range(min(workers * 2, games)):
        if 0 < k < first_wave:
            # every first task makes its worker build a HIP/CUDA context;
            # 8 simultaneous inits crashed the whole GPU stack (explorer
            # died with python) - stagger them so contexts come up one by
            # one; later tasks reuse warm workers
            time.sleep(1.5)
        submit(next_idx)
        next_idx += 1

    done = 0
    pos_total = 0
    stage = 2
    # every game still waiting for a result. A worker that dies mid-game
    # (GPU OOM, driver reset) never puts anything on the queue, so a bare
    # get() would block the whole run forever; the timeout turns that into
    # a resubmission instead.
    pending = set(range(1, games + 1))
    try:
        while done < games:
            try:
                idx, data = results_q.get(timeout=MP_GAME_TIMEOUT)
            except queue.Empty:
                lost = min(pending) if pending else None
                if lost is None:
                    break
                if on_event:
                    on_event({"type": "worker_lost", "game": lost})
                else:
                    print(
                        "[%s] no result for game %d after %ds; resubmitting"
                        % (game_type, lost, MP_GAME_TIMEOUT),
                        flush=True,
                    )
                submit(lost)
                continue
            if idx not in pending:
                # a duplicate produced by a resubmitted game: the first result
                # for this index already counted, do not count it twice
                continue
            pending.discard(idx)
            done += 1
            if progress:
                progress.advance(task)
            if isinstance(data, Exception):
                if on_event:
                    on_event({"type": "worker_failed", "game": idx, "error": str(data)})
                else:
                    print(
                        "[%s] self-play worker failed game %d: %s" % (game_type, idx, data),
                        flush=True,
                    )
            else:
                states, targets, zs = data
                pos_total += len(states)
                replay.append((states, targets, zs))
                if len(replay) > replay_cap:
                    if isinstance(replay, deque):
                        replay.popleft()
                    else:
                        replay.pop(0)
                optimizer.param_groups[0]["lr"] = lr * max(0.2, 1.0 - done / games)
                total_loss, total_lp, total_lv = _optimize_step(
                    model, optimizer, replay, steps_per_game, augment, size, policy_loss
                )
                ckpt_at = ""
                if save and ckpt_every and done % ckpt_every == 0:
                    ckpt_at = _save_ckpt(
                        model,
                        size,
                        channels,
                        blocks,
                        save_path,
                        done,
                        games,
                        on_event,
                        quiet,
                        progress,
                        game_type,
                    )
                ev = None
                # gauge runs regardless of quiet — quiet mutes the print only
                if done % max(1, eval_every) == 0 or done == games:
                    if on_event:
                        on_event({"type": "eval_start", "game": done})
                    el = time.time() - start
                    ev = evaluate()
                    w, d, loss = ev
                    if not quiet:
                        line = (
                            "eval game %d/%d - win=%d draw=%d loss=%d - loss=%.3f "
                            "(p=%.3f v=%.3f) - %.0fs"
                            % (
                                done,
                                games,
                                w,
                                d,
                                loss,
                                total_loss / steps_per_game,
                                total_lp / steps_per_game,
                                total_lv / steps_per_game,
                                el,
                            )
                        )
                        if progress:
                            progress.console.print(line)
                        else:
                            print(
                                "[%s] game %d/%d  win=%d draw=%d loss=%d  "
                                "loss=%.3f (p=%.3f v=%.3f)  (%.0fs)"
                                % (
                                    game_type,
                                    done,
                                    games,
                                    w,
                                    d,
                                    loss,
                                    total_loss / steps_per_game,
                                    total_lp / steps_per_game,
                                    total_lv / steps_per_game,
                                    el,
                                ),
                                flush=True,
                            )
                if csv_log:
                    # workers report the per-task index; its temperature schedule
                    # mirrors _mp_play_game's
                    csv_log.write(
                        stage,
                        done,
                        time.time() - start,
                        optimizer.param_groups[0]["lr"],
                        total_loss / steps_per_game,
                        pos_total,
                        temp_at_game(idx - 1, games),
                        ev,
                        ckpt_at,
                        loss_p=total_lp / steps_per_game,
                        loss_v=total_lv / steps_per_game,
                    )
                if on_event:
                    on_event(
                        {
                            "type": "game",
                            "game": done,
                            "games": games,
                            "stage": stage,
                            "lr": optimizer.param_groups[0]["lr"],
                            "loss": total_loss / steps_per_game,
                            "loss_p": total_lp / steps_per_game,
                            "loss_v": total_lv / steps_per_game,
                            "positions": pos_total,
                            "temp": temp_at_game(idx - 1, games),
                            "eval": ev,
                            "elapsed": time.time() - start,
                        }
                    )
            if next_idx <= games:
                submit(next_idx)
                next_idx += 1

    except Exception:
        pool.terminate()
        pool.join()
        raise
    else:
        pool.close()
        pool.join()
    finally:
        results_q.close()
        results_q.join_thread()
    if save:
        _save_model(model, size, channels, blocks, save_path)
        if on_event:
            on_event({"type": "saved", "path": save_path})
        if not quiet:
            print("saved", save_path)
    return model


def load_model(game_type):
    path = model_path(game_type)
    if not os.path.exists(path):
        legacy = os.path.join(MODEL_DIR, "az_%s.pt" % game_type)
        if not os.path.exists(legacy):
            return None
        path = legacy
    model, _size, _channels, _blocks = load_checkpoint(path, device=DEVICE)
    return model


# ---------------------------------------------------------------
# CLI
# ---------------------------------------------------------------


def main(argv=None):
    ap = argparse.ArgumentParser(description="AlphaZero for (Ultimate) Tic Tac Toe")
    sub = ap.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train", help="self-play + optimization (the two-stage recipe)")
    tr.add_argument(
        "--games",
        type=int,
        default=300,
        help="self-play games to train on (default: 300; the scale curve used 600/2000/6000)",
    )
    tr.add_argument(
        "--sims",
        type=int,
        default=80,
        help="MCTS simulations per move in self-play (default: 80; "
        "stage 1 typically 800, see --stage)",
    )
    tr.add_argument(
        "--eval-every",
        type=int,
        default=25,
        help="run the eval gauge every N games (default: 25; long "
        "runs should raise it - the gauge costs real search "
        "time, roughly the self-play time at the default)",
    )
    tr.add_argument(
        "--eval-games",
        type=int,
        default=20,
        help="games per eval event, doubled for both first players (default: 20)",
    )
    tr.add_argument(
        "--eval-ai",
        type=str,
        default="MCTS",
        help="in-training eval opponent (default: MCTS via the C tree)",
    )
    tr.add_argument(
        "--eval-sims",
        type=int,
        default=DEFAULT_EVAL_SIMS,
        help="sim budget of the in-training eval opponent (default: 200)",
    )
    tr.add_argument(
        "--eval-az-sims",
        type=int,
        default=DEFAULT_EVAL_AZ_SIMS,
        help="sim budget of AlphaZero during in-training eval (default: 200)",
    )
    tr.add_argument(
        "--eval-opening-plies",
        type=int,
        default=DEFAULT_EVAL_OPENING_PLIES,
        help="paired random opening plies per eval pair (default: 2, 0=empty board)",
    )
    tr.add_argument(
        "--temp-moves",
        type=int,
        default=DEFAULT_TEMP_MOVES,
        help="per-ply exploration cutoff: sample at temp=1.0 for first N plies "
        "(default: 16; 0=legacy per-game schedule)",
    )
    tr.add_argument(
        "--csv",
        type=str,
        default=None,
        help="training-curve CSV (one row per game; default: "
        "next to the model, <model>.csv; fresh run "
        "overwrites, resume appends)",
    )
    tr.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="AdamW learning rate, linearly annealed to 1/5 by the last game (default: 1e-3)",
    )
    tr.add_argument(
        "--seed", type=int, default=None, help="random seed for reproducible runs (default: None)"
    )
    tr.add_argument(
        "--channels",
        type=int,
        default=128,
        help="conv channels of the residual tower (default: 128)",
    )
    tr.add_argument("--blocks", type=int, default=5, help="number of residual blocks (default: 5)")
    tr.add_argument(
        "--ckpt-every", type=int, default=25, help="save a checkpoint every N games (default: 25)"
    )
    tr.add_argument(
        "--dirichlet-eps",
        type=float,
        default=DIRICHLET_EPS,
        help="root-prior exploration noise weight (0 disables)",
    )
    tr.add_argument(
        "--workers",
        type=int,
        default=1,
        help="parallel self-play processes, each with its own GPU model copy (default: 1)",
    )
    tr.add_argument(
        "--selfplay-engine",
        choices=["auto", "rust", "python"],
        default="auto",
        help="self-play source: rust exe (default when built), python mp.Pool, auto=probe",
    )
    tr.add_argument(
        "--selfplay-exe",
        default=None,
        help="explicit path to sba_selfplay (default: probe target/ at the repo root)",
    )
    tr.add_argument(
        "--round-games",
        type=int,
        default=32,
        help="games per rust self-play round (default: 32)",
    )
    tr.add_argument(
        "--selfplay-procs",
        type=int,
        default=1,
        help="exe processes per rust round, disjoint seed ranges merged into "
        "one round (default: 1). Round game threads split across them.",
    )
    tr.add_argument(
        "--steps-per-game",
        type=int,
        default=1,
        help="optimizer steps per completed game (default: 1)",
    )
    tr.add_argument(
        "--replay-cap", type=int, default=3000, help="replay buffer cap (default: 3000)"
    )
    tr.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
        help="AdamW decoupled weight decay (default: 1e-4)",
    )
    tr.add_argument(
        "--value-target",
        choices=("outcome", "terminal", "root_mean"),
        default="root_mean",
        help="value target: final outcome/terminal or MCTS root mean value",
    )
    tr.add_argument(
        "--policy-loss",
        choices=("ce", "kl"),
        default="kl",
        help="policy head loss: cross entropy or masked KL",
    )
    tr.add_argument("--no-augment", action="store_true", help="disable D4 flip augmentation")
    tr.add_argument(
        "--stage",
        type=int,
        choices=(1, 2),
        default=2,
        help="1 = pure-MCTS self-play data, 2 = neural self-play",
    )
    tr.add_argument(
        "--resume", type=str, default=None, help="path to a checkpoint to continue training from"
    )
    tr.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="where to save the model (default: models/az_<game>.safetensors)",
    )
    ev = sub.add_parser(
        "eval",
        help="play a trained model against Random (quick "
        "sanity gauge; the in-training gauge plays MCTS)",
    )
    ev.add_argument(
        "--games",
        type=int,
        default=20,
        help="games to play, doubled for both first players (default: 20)",
    )
    ev.add_argument("--sims", type=int, default=200, help="AZ MCTS budget per move (default: 200)")
    args = ap.parse_args(argv)
    if args.cmd == "train":
        # argparse → cfg fields 1:1 (flags and defaults unchanged); train()
        # consumes the one TrainCfg shape from here on
        train(
            TrainCfg(
                game_type="ultimate",
                games=args.games,
                sims=args.sims,
                eval_every=args.eval_every,
                eval_games=args.eval_games,
                lr=args.lr,
                seed=args.seed,
                channels=args.channels,
                blocks=args.blocks,
                ckpt_every=args.ckpt_every,
                dirichlet_eps=args.dirichlet_eps,
                workers=args.workers,
                steps_per_game=args.steps_per_game,
                replay_cap=args.replay_cap,
                weight_decay=args.weight_decay,
                value_target=normalize_value_target(args.value_target),
                policy_loss=args.policy_loss,
                augment=not args.no_augment,
                stage=args.stage,
                resume=args.resume,
                save_path=args.model_path,
                eval_ai=args.eval_ai,
                eval_sims=args.eval_sims,
                eval_az_sims=args.eval_az_sims,
                eval_opening_plies=args.eval_opening_plies,
                temp_moves=args.temp_moves,
                csv_path=args.csv,
                selfplay_engine=args.selfplay_engine,
                selfplay_exe=args.selfplay_exe,
                round_games=args.round_games,
                selfplay_procs=args.selfplay_procs,
            )
        )
    else:
        model = load_model("ultimate")
        if model is None:
            print("no trained model; run: python alphazero.py train", file=sys.stderr)
            return 1
        wins = draws = losses = 0
        for _ in range(args.games):
            for az_first in (True, False):
                game = make_game("ultimate")
                while not game.is_over():
                    az_turn = game.current == X if az_first else game.current == O
                    if az_turn:
                        apply_move(game, alphazero_move(game, model, args.sims))
                    else:
                        apply_move(game, random.choice(game.legal_moves()))
                r = game.result()
                az_won = (r == X and az_first) or (r == O and not az_first)
                if az_won:
                    wins += 1
                elif r == "D":
                    draws += 1
                else:
                    losses += 1
        print(
            "AlphaZero(ultimate) vs Random over %d games: win=%d draw=%d loss=%d"
            % (args.games * 2, wins, draws, losses)
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
