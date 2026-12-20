# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""AlphaZero training smoke tests (tiny nets / native self-play faked).

Self-play is native-only (D94): these tests fake the sba_selfplay round so
the train() loop, record absorption, checkpoints and the CSV curve run
without an exe or a GPU. The Python search/self-play path is gone.
"""

import os
import random

import pytest

pytest.importorskip("numpy")
pytest.importorskip("torch")

import numpy as np

from az import alphazero
from az import rustselfplay
from core.game import NormalGame


def _write_records(out_dir, games, seed_base, sims):
    from safetensors.numpy import save_file

    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed_base + 1)
    for g in range(games):
        save_file(
            {
                "states": rng.standard_normal((1, 4, 9, 9), dtype=np.float32),
                "policy": rng.random((1, 81), dtype=np.float32),
                "z": rng.uniform(-1, 1, (1,)).astype(np.float32),
            },
            os.path.join(out_dir, "g%05d.safetensors" % g),
            metadata={
                "format_version": "1",
                "game_type": "ultimate",
                "seed": str(seed_base + g),
                "result": "D",
                "sims": str(sims),
                "weights_sha": "x",
            },
        )


@pytest.fixture
def fake_rust(monkeypatch, tmp_path):
    """Fake one native self-play round and the eval gauge's AZ seat."""
    calls = []

    def fake_run_round(args, **kw):
        calls.append(args)
        _write_records(args.out_dir, args.games, args.seed_base, args.sims)
        return {
            "games_done": args.games,
            "crashed": False,
            "stderr_tail": "",
            "temps": {g: 1.0 for g in range(args.games)},
        }

    monkeypatch.setattr(rustselfplay, "run_round", fake_run_round)
    monkeypatch.setattr(rustselfplay, "find_exe", lambda explicit=None: "/fake/exe")
    monkeypatch.setattr(rustselfplay, "resolve_engine", lambda arg, exe: ("rust", "/fake/exe"))
    monkeypatch.setattr(alphazero, "MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(
        alphazero,
        "_eval_az_move",
        lambda game, weights_path, budget: random.choice(game.legal_moves()),
    )
    return calls


def test_az_smoke_train_native_round(fake_rust):
    events = []
    model = alphazero.train(
        alphazero.TrainCfg(
            games=2,
            sims=6,
            quiet=True,
            save=False,
            eval_games=1,
            eval_sims=32,
            channels=32,
            blocks=2,
        ),
        hooks=alphazero.TrainHooks(on_event=events.append),
    )
    assert model is not None
    assert len(fake_rust) == 1
    assert [e for e in events if e["type"] == "selfplay_engine"] == [
        {"type": "selfplay_engine", "engine": "rust", "workers": 1}
    ]
    assert [e["game"] for e in events if e["type"] == "game"] == [1, 2]


def test_train_rejects_the_retired_python_engine(fake_rust):
    with pytest.raises(ValueError, match="retired"):
        alphazero.train(
            alphazero.TrainCfg(
                games=1,
                sims=2,
                quiet=True,
                save=False,
                channels=8,
                blocks=1,
                selfplay_engine="python",
            )
        )
    assert fake_rust == []


def test_train_eval_every_schedule(fake_rust, capsys):
    alphazero.train(
        alphazero.TrainCfg(
            games=6,
            sims=3,
            eval_every=2,
            eval_games=1,
            quiet=False,
            save=False,
            channels=32,
            blocks=2,
        )
    )
    out = capsys.readouterr().out
    assert out.count("win=") == 3


def test_train_ckpt_every_saves(fake_rust, monkeypatch, tmp_path):
    """D46: ckpt_every writes NUMBERED `.safetensors` checkpoints (the scale
    curve needs every point on disk) and the final save lands on the canonical
    path; a numbered file round-trips cleanly through load_checkpoint."""
    target = tmp_path / "az_ultimate.safetensors"
    ck2 = tmp_path / "az_ultimate_0002.safetensors"
    monkeypatch.setattr(alphazero, "model_path", lambda game_type: str(target))
    alphazero.train(
        alphazero.TrainCfg(
            games=3,
            sims=2,
            eval_every=99,
            eval_games=1,
            quiet=True,
            save=True,
            ckpt_every=2,
            channels=32,
            blocks=2,
        )
    )
    assert target.exists()  # final canonical save
    assert ck2.exists()  # the game-2 curve point
    assert not (tmp_path / "az_ultimate.pt").exists()
    model, size, channels, blocks = alphazero.load_checkpoint(str(ck2))
    assert (size, channels, blocks) == (9, 32, 2)
    assert len(model.state_dict()) > 0


def test_az_policy_priors_guards(monkeypatch):
    """No heat for Normal boards, decided boards, or without a native model."""
    from engines import ai

    assert ai.az_policy_priors(NormalGame()) is None
    from conftest import rust_game_from_bits

    gu = rust_game_from_bits(mx=0b000000111)
    assert gu.is_over() and ai.az_policy_priors(gu) is None
    monkeypatch.setattr(ai, "_rust_weights_for", lambda game: None)
    assert ai.az_policy_priors(rust_game_from_bits()) is None


def test_training_csv_curve(fake_rust, tmp_path):
    """D41: one CSV row per completed game; a fresh run overwrites, a
    resumed run appends without a second header; the eval gauge fills the
    win/draw/loss columns even on quiet runs."""
    import csv as _csv

    csv_p = tmp_path / "curve.csv"
    model_p = tmp_path / "m.safetensors"
    alphazero.train(
        alphazero.TrainCfg(
            games=2,
            sims=4,
            eval_every=1,
            eval_games=1,
            quiet=True,
            save=True,
            save_path=str(model_p),
            csv_path=str(csv_p),
            channels=32,
            blocks=2,
        )
    )
    rows = list(_csv.reader(csv_p.read_text(encoding="utf-8").splitlines()))
    assert rows[0][:2] == ["stage", "game"]
    assert len(rows) == 3  # header + 2 games
    assert [r[1] for r in rows[1:]] == ["1", "2"]
    assert all(r[0] == "2" for r in rows[1:])  # stage 2 = neural
    assert all(r[7:10] != ["", "", ""] for r in rows[1:])  # eval ran (quiet!)
    assert rows[1][10] == ""  # no checkpoint at game 1

    # resume appends to the same curve, no duplicated header
    alphazero.train(
        alphazero.TrainCfg(
            games=1,
            sims=4,
            eval_every=99,
            eval_games=1,
            quiet=True,
            save=False,
            resume=str(model_p),
            csv_path=str(csv_p),
            channels=32,
            blocks=2,
        )
    )
    rows2 = list(_csv.reader(csv_p.read_text(encoding="utf-8").splitlines()))
    assert len(rows2) == 4  # header + 2 + 1
    assert rows2[3][1] == "1"  # game numbering restarts


def test_training_csv_disabled_without_save(fake_rust, tmp_path):
    """save=False and no explicit --csv -> no file (smoke runs stay clean)."""
    default_csv = tmp_path / "models" / "az_ultimate.csv"
    alphazero.train(
        alphazero.TrainCfg(
            games=1,
            sims=3,
            eval_every=99,
            eval_games=1,
            quiet=True,
            save=False,
            channels=32,
            blocks=2,
        )
    )
    assert not default_csv.exists()
