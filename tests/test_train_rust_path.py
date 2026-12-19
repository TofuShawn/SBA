# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""Task 9: train() --selfplay-engine wiring (rust rounds, retry-once, auto).

The fakes never spawn the real exe: run_round / find_exe / resolve_engine are
patched on the rustselfplay module (train() must consume them THROUGH that
module for the patches to bite), and the fake run_round writes real
safetensors records so load_records returns them.
"""

import csv as _csv
import os

import numpy as np
import pytest

# torch is optional (requirements.txt deliberately omits it): skip the whole
# module on a bare install — every test drives alphazero.train.
alphazero = pytest.importorskip("az.alphazero")
from az import rustselfplay  # noqa: E402


def _write_records(out_dir, games, seed_base, sims):
    """Ruling 1 fake shape: ONE record file PER GAME (games files, 1 row
    each) — a round of N games yields N records, so train() absorbs exactly
    N games and fires exactly N `game` events."""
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
    """Patch the bridge so train() sees a rust engine without any exe."""
    calls = []

    def fake_run_round(args, **kw):
        calls.append(
            {
                "exe": kw["exe"],
                "weights_path": args.weights_path,
                "mode": args.mode,
                "value_target": args.value_target,
                "games": args.games,
                "seed_base": args.seed_base,
                "out_dir": args.out_dir,
                "procs": kw.get("procs", 1),  # D59: the merged-round dimension
            }
        )
        _write_records(args.out_dir, args.games, args.seed_base, args.sims)
        res = {
            "games_done": args.games,
            "crashed": False,
            "stderr_tail": "",
            # B4: the exe reports each game's ACTUAL sampling temp in its
            # game_done events; the bridge surfaces it keyed by round index
            "temps": {g: 1.0 - 0.25 * g for g in range(args.games)},
        }
        # the real bridge announces the round once at the end (Task 8 contract)
        if kw.get("on_event"):
            kw["on_event"](
                {"type": "selfplay_round", "games_done": res["games_done"], "crashed": False}
            )
        return res

    monkeypatch.setattr(rustselfplay, "run_round", fake_run_round)
    monkeypatch.setattr(rustselfplay, "find_exe", lambda explicit=None: "/fake/exe")
    monkeypatch.setattr(rustselfplay, "resolve_engine", lambda arg, exe: ("rust", "/fake/exe"))
    # round artifacts under the test's tmp_path (the repo logs/ tree stays clean)
    monkeypatch.setattr(alphazero, "MODEL_DIR", str(tmp_path / "models"))
    return calls


def test_train_rust_engine_runs_and_emits(fake_rust, tmp_path):
    events = []
    model = alphazero.train(
        alphazero.TrainCfg(
            games=4,
            sims=2,
            eval_every=100,
            eval_games=1,
            eval_sims=32,
            lr=1e-4,
            steps_per_game=1,
            channels=8,
            blocks=1,
            save=False,
            quiet=True,
            replay_cap=10,
            csv_path=str(tmp_path / "curve.csv"),
            selfplay_engine="rust",
            round_games=2,
        ),
        hooks=alphazero.TrainHooks(on_event=events.append),
    )
    assert model is not None
    # two rounds of 2 games; the seed stream continues across rounds (spec
    # §3.4: seed = --seed-base + absolute game index — round 2 must NOT
    # replay round 1's stream; with seed=None, round 1 starts at 0 and round
    # 2 at round_games)
    assert [c["games"] for c in fake_rust] == [2, 2]
    assert [c["seed_base"] for c in fake_rust] == [0, 2]
    types = [e["type"] for e in events]
    assert types.count("game") == 4  # one optimize step + one event per game
    assert [e["game"] for e in events if e["type"] == "game"] == [1, 2, 3, 4]
    assert types.count("selfplay_round") == 2
    # engine arbitration is announced once, with the TUI's workers value
    assert [e for e in events if e["type"] == "selfplay_engine"] == [
        {"type": "selfplay_engine", "engine": "rust", "workers": 1}
    ]
    # CSV: one row per game (D41 contract holds through the rust path), and
    # B4 temp truth: the temp column is the exe's reported sampling temp,
    # NOT a recomputation of the round schedule
    with open(tmp_path / "curve.csv") as f:
        rows = list(_csv.DictReader(f))
    assert len(rows) == 4
    assert [r["temp"] for r in rows] == ["1.000", "0.750", "1.000", "0.750"]


def test_train_rust_retry_after_crash(fake_rust, monkeypatch):
    state = {"n": 0}
    calls = fake_rust

    def flaky_run_round(args, **kw):
        state["n"] += 1
        calls.append(
            {
                "exe": kw["exe"],
                "games": args.games,
                "seed_base": args.seed_base,
                "out_dir": args.out_dir,
            }
        )
        if state["n"] == 1:
            # game 1 completed (its record landed) before the exe died
            _write_records(args.out_dir, 1, args.seed_base, args.sims)
            res = {"games_done": 1, "crashed": True, "stderr_tail": "boom"}
        else:
            _write_records(args.out_dir, args.games, args.seed_base, args.sims)
            res = {"games_done": args.games, "crashed": False, "stderr_tail": ""}
        # the real bridge announces the round once at the end (Task 8 contract)
        if kw.get("on_event"):
            kw["on_event"](
                {
                    "type": "selfplay_round",
                    "games_done": res["games_done"],
                    "crashed": res["crashed"],
                }
            )
        return res

    monkeypatch.setattr(rustselfplay, "run_round", flaky_run_round)
    events = []
    alphazero.train(
        alphazero.TrainCfg(
            games=2,
            sims=2,
            eval_every=100,
            eval_games=1,
            eval_sims=32,
            lr=1e-4,
            steps_per_game=1,
            channels=8,
            blocks=1,
            save=False,
            quiet=True,
            replay_cap=10,
            selfplay_engine="rust",
            round_games=2,
        ),
        hooks=alphazero.TrainHooks(on_event=events.append),
    )
    assert state["n"] == 2  # one retry, exactly
    # retry spawn (ruling 4): the round's MISSING games only, seed advanced
    # by the completed count, records landing in a fresh -retry dir
    assert calls[0]["games"] == 2 and calls[0]["seed_base"] == 0
    assert calls[1]["games"] == 1
    assert calls[1]["seed_base"] == 1
    assert calls[1]["out_dir"] == calls[0]["out_dir"] + "-retry"
    types = [e["type"] for e in events]
    assert types.count("worker_lost") == 1
    assert [e["game"] for e in events if e["type"] == "worker_lost"] == [1]
    # the worker_lost sits between the crashed round and the retry
    rounds = [i for i, t in enumerate(types) if t == "selfplay_round"]
    lost = types.index("worker_lost")
    assert rounds[0] < lost < rounds[1]
    # records came from BOTH dirs and were absorbed in order
    assert [e["game"] for e in events if e["type"] == "game"] == [1, 2]


def test_train_rust_procs_passthrough(fake_rust, tmp_path):
    """D59: cfg.selfplay_procs rides into the merged round's run_round call;
    the K-process round is ONE round (one selfplay_round event per round,
    games_done = the round's games), and the seed formula is untouched (the
    round args still carry seed_base = (seed or 0) + (it - 1) — the
    per-process offsets live INSIDE run_round's partition)."""
    calls = fake_rust
    events = []
    alphazero.train(
        alphazero.TrainCfg(
            games=8,
            sims=2,
            eval_every=100,
            eval_games=1,
            eval_sims=32,
            lr=1e-4,
            steps_per_game=1,
            channels=8,
            blocks=1,
            save=False,
            quiet=True,
            replay_cap=10,
            csv_path=str(tmp_path / "curve.csv"),
            seed=7,
            selfplay_engine="rust",
            round_games=8,
            selfplay_procs=4,
        ),
        hooks=alphazero.TrainHooks(on_event=events.append),
    )
    # one merged round of 8 games, dispatched with procs=4 and the D57
    # round-level seed base (seed + it - 1 = 7 + 0)
    assert len(calls) == 1
    assert calls[0]["games"] == 8
    assert calls[0]["seed_base"] == 7
    assert calls[0]["procs"] == 4
    types = [e["type"] for e in events]
    assert types.count("game") == 8  # the merged round is 8 absorbed games
    assert types.count("selfplay_round") == 1  # ONE round event, not K


def test_train_rust_procs_retry_is_single_process(fake_rust, monkeypatch):
    """A crashed K-process round re-dispatches as ONE single-process round:
    the retry's run_round call carries NO procs (default 1), the seed base
    advances by the merged games_done, records land in the -retry dir —
    the T9 contract is untouched by the process dimension."""
    calls = fake_rust
    state = {"n": 0}

    def flaky_procs_run_round(args, **kw):
        state["n"] += 1
        calls.append(
            {
                "exe": kw["exe"],
                "games": args.games,
                "seed_base": args.seed_base,
                "out_dir": args.out_dir,
                "procs": kw.get("procs", 1),
            }
        )
        if state["n"] == 1:
            # 5 of 8 games completed across the K processes before one died
            _write_records(args.out_dir, 5, args.seed_base, args.sims)
            res = {"games_done": 5, "crashed": True, "stderr_tail": "boom"}
        else:
            _write_records(args.out_dir, args.games, args.seed_base, args.sims)
            res = {"games_done": args.games, "crashed": False, "stderr_tail": ""}
        if kw.get("on_event"):
            kw["on_event"](
                {
                    "type": "selfplay_round",
                    "games_done": res["games_done"],
                    "crashed": res["crashed"],
                }
            )
        return res

    monkeypatch.setattr(rustselfplay, "run_round", flaky_procs_run_round)
    events = []
    alphazero.train(
        alphazero.TrainCfg(
            games=8,
            sims=2,
            eval_every=100,
            eval_games=1,
            eval_sims=32,
            lr=1e-4,
            steps_per_game=1,
            channels=8,
            blocks=1,
            save=False,
            quiet=True,
            replay_cap=10,
            selfplay_engine="rust",
            round_games=8,
            selfplay_procs=4,
        ),
        hooks=alphazero.TrainHooks(on_event=events.append),
    )
    assert state["n"] == 2  # one retry, exactly
    # attempt 1: the merged K-process round (procs=4); retry: single process
    assert calls[0]["procs"] == 4 and calls[0]["games"] == 8
    assert calls[1]["procs"] == 1
    assert calls[1]["games"] == 3  # 8 - 5 missing
    assert calls[1]["seed_base"] == 5  # advanced past the merged games_done
    assert calls[1]["out_dir"] == calls[0]["out_dir"] + "-retry"
    assert [e["game"] for e in events if e["type"] == "game"] == list(range(1, 9))


def test_train_rust_second_crash_raises(fake_rust, monkeypatch):
    def always_crash(args, **kw):
        return {"games_done": 0, "crashed": True, "stderr_tail": "panic: nope"}

    monkeypatch.setattr(rustselfplay, "run_round", always_crash)
    # the exe's stderr tail rides along in the message (spec §5.4: "then raise")
    with pytest.raises(RuntimeError, match=r"died twice.*panic: nope"):
        alphazero.train(
            alphazero.TrainCfg(
                games=2,
                sims=2,
                eval_every=100,
                eval_games=1,
                eval_sims=32,
                lr=1e-4,
                steps_per_game=1,
                channels=8,
                blocks=1,
                save=False,
                quiet=True,
                selfplay_engine="rust",
                round_games=2,
            ),
        )


def test_train_rust_stage1_and_terminal_use_native_exe(fake_rust):
    # stage=1 dispatches via mode="pure-mcts" with weights_path=None; terminal
    # value_target also executes inside the native exe without Python fallback.
    events = []
    model = alphazero.train(
        alphazero.TrainCfg(
            games=2,
            sims=4,
            eval_every=100,
            eval_games=1,
            eval_sims=32,
            lr=1e-4,
            steps_per_game=1,
            channels=8,
            blocks=1,
            save=False,
            quiet=True,
            replay_cap=10,
            stage=1,
            value_target="terminal",
            selfplay_engine="rust",
            round_games=2,
        ),
        hooks=alphazero.TrainHooks(on_event=events.append),
    )
    assert model is not None
    assert len(fake_rust) == 1
    assert fake_rust[0]["mode"] == "pure-mcts"
    assert fake_rust[0]["value_target"] == "terminal"
    assert fake_rust[0]["weights_path"] is None
    assert [e["game"] for e in events if e["type"] == "game"] == [1, 2]


def test_train_explicit_rust_normal_raises(fake_rust):
    # sba_selfplay supports Ultimate only; explicit --selfplay-engine rust on
    # normal is rejected up front instead of failing inside the spawned exe.
    with pytest.raises(ValueError, match=r"--selfplay-engine rust.*--game-type normal"):
        alphazero.train(
            alphazero.TrainCfg(
                games=2,
                sims=2,
                eval_every=100,
                eval_games=1,
                eval_sims=32,
                lr=1e-4,
                steps_per_game=1,
                channels=8,
                blocks=1,
                save=False,
                quiet=True,
                game_type="normal",
                selfplay_engine="rust",
                round_games=2,
            )
        )
    assert fake_rust == []


def test_train_auto_normal_downgrades_to_python(fake_rust):
    # rust resolved via auto + normal: silently falls back to Python with a
    # reason event after the rust announcement fires first.
    events = []
    model = alphazero.train(
        alphazero.TrainCfg(
            games=2,
            sims=2,
            eval_every=100,
            eval_games=1,
            eval_sims=32,
            lr=1e-4,
            steps_per_game=1,
            channels=8,
            blocks=1,
            save=False,
            quiet=True,
            replay_cap=10,
            game_type="normal",
            eval_ai="Random",
            selfplay_engine="auto",
            round_games=2,
        ),
        hooks=alphazero.TrainHooks(on_event=events.append),
    )
    assert model is not None
    assert fake_rust == []
    engines = [e for e in events if e["type"] == "selfplay_engine"]
    assert engines[0] == {"type": "selfplay_engine", "engine": "rust", "workers": 1}
    assert engines[1] == {
        "type": "selfplay_engine",
        "engine": "python",
        "reason": "game_type/stage/value_target unsupported by rust path",
    }
    assert [e["game"] for e in events if e["type"] == "game"] == [1, 2]


def test_auto_downgrades_to_python_without_exe(monkeypatch):
    monkeypatch.setattr(rustselfplay, "find_exe", lambda explicit=None: None)
    assert rustselfplay.resolve_engine("auto", None) == ("python", None)


def test_main_parses_selfplay_flags():
    # alphazero.main argv parse accepts the new flags (argparse SystemExit=2
    # on garbage is the negative case)
    with pytest.raises(SystemExit):
        alphazero.main(["train", "--selfplay-engine", "bogus"])


def test_train_rust_retry_fills_middle_gap_without_duplicating_seeds(monkeypatch, tmp_path):
    """Regression: if procs > 1 lands [0, 3] (missing [1, 2]), retry must target
    start=1 len=2 (seed_base + 1) instead of duplicating seed 2 and skipping 1."""
    from safetensors.numpy import save_file

    calls = []

    def fake_run_round(args, **kw):
        calls.append((args.seed_base, args.games, args.out_dir))
        os.makedirs(args.out_dir, exist_ok=True)
        indices = [0, 3] if len(calls) == 1 else list(range(args.games))
        for idx in indices:
            save_file(
                {
                    "states": np.zeros((1, 4, 9, 9), dtype=np.float32),
                    "policy": np.full((1, 81), 1.0 / 81, dtype=np.float32),
                    "z": np.zeros((1,), dtype=np.float32),
                },
                os.path.join(args.out_dir, f"g{idx:05d}.safetensors"),
            )
        return {
            "games_done": len(indices),
            "crashed": len(calls) == 1,
            "stderr_tail": "boom" if len(calls) == 1 else "",
            "temps": {idx: 1.0 for idx in indices},
        }

    monkeypatch.setattr(rustselfplay, "run_round", fake_run_round)
    monkeypatch.setattr(rustselfplay, "find_exe", lambda explicit=None: "/fake/exe")
    monkeypatch.setattr(rustselfplay, "resolve_engine", lambda arg, exe: ("rust", "/fake/exe"))
    monkeypatch.setattr(alphazero, "MODEL_DIR", str(tmp_path / "models"))
    alphazero.train(
        alphazero.TrainCfg(
            games=4,
            sims=2,
            eval_every=100,
            eval_games=1,
            eval_sims=32,
            lr=1e-4,
            steps_per_game=1,
            channels=8,
            blocks=1,
            save=False,
            quiet=True,
            replay_cap=10,
            seed=10,
            value_target="outcome",
            selfplay_engine="rust",
            round_games=4,
            selfplay_procs=2,
        )
    )
    assert [(s, g) for s, g, _ in calls] == [(10, 4), (11, 2)]


def test_stage1_requires_native_sba_selfplay(monkeypatch):
    """Route B: Stage 1 pure-MCTS Ultimate self-play runs solely in sba_selfplay."""
    with pytest.raises(ValueError, match="native sba_selfplay only"):
        alphazero.train(
            alphazero.TrainCfg(
                games=1,
                sims=2,
                eval_every=100,
                eval_games=1,
                eval_sims=32,
                channels=8,
                blocks=1,
                save=False,
                quiet=True,
                stage=1,
                selfplay_engine="python",
            )
        )
    monkeypatch.setattr(rustselfplay, "resolve_engine", lambda arg, exe: ("python", None))
    with pytest.raises(RuntimeError, match="requires sba_selfplay"):
        alphazero.train(
            alphazero.TrainCfg(
                games=1,
                sims=2,
                eval_every=100,
                eval_games=1,
                eval_sims=32,
                channels=8,
                blocks=1,
                save=False,
                quiet=True,
                stage=1,
                selfplay_engine="auto",
            )
        )


def test_train_rust_empty_records_raises_instead_of_looping(monkeypatch, tmp_path):
    """Regression: zero landed records must raise RuntimeError rather than
    spinning forever in `while it <= games:`."""
    monkeypatch.setattr(
        rustselfplay,
        "run_round",
        lambda args, **kw: {
            "games_done": args.games,
            "crashed": False,
            "stderr_tail": "",
            "temps": {},
        },
    )
    monkeypatch.setattr(rustselfplay, "find_exe", lambda explicit=None: "/fake/exe")
    monkeypatch.setattr(rustselfplay, "resolve_engine", lambda arg, exe: ("rust", "/fake/exe"))
    monkeypatch.setattr(alphazero, "MODEL_DIR", str(tmp_path / "models"))
    with pytest.raises(RuntimeError, match="produced no records"):
        alphazero.train(
            alphazero.TrainCfg(
                games=2,
                sims=2,
                eval_every=100,
                eval_games=1,
                eval_sims=32,
                lr=1e-4,
                steps_per_game=1,
                channels=8,
                blocks=1,
                save=False,
                quiet=True,
                selfplay_engine="rust",
                round_games=2,
            )
        )
