# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""Session helpers, CLI plumbing and config persistence."""

import logging
import os
import tomllib

import pytest

from engines import ai
import config
from session.SBA import ai_options_for, bench, new_session, side_types
from engines.ai import cfg_session, set_engine_config, save_engine_config


def test_ai_options_capability_matrix():
    """The engine menu follows the board size: Normal includes MCTS + Solver,
    while Ultimate hides Solver (no 9x9 tablebase) and adds AlphaZero/GRAVE."""
    assert set(ai_options_for("ultimate")) == {
        "AlphaZero",
        "Random",
        "Basic",
        "Minimax",
        "Minimax Pro",
        "MCTS",
        "MCTS+GRAVE",
    }
    assert set(ai_options_for("normal")) == {
        "Random",
        "Basic",
        "Minimax",
        "Minimax Pro",
        "Solver",
        "MCTS",
    }


def test_ai_options_experimental_engines_toggle():
    """[engine].experimental_engines exposes MCPS/RAVE/Flat MCTS on Ultimate
    only while keeping Normal unaffected."""
    set_engine_config({"engine": {"experimental_engines": True}})
    try:
        ult = ai_options_for("ultimate")
        assert {
            "MCTS+Hybrid",
            "MCTS+MCPS",
            "UBFM",
            "Descent",
            "MCTS+RAVE",
            "Flat MCTS",
        }.issubset(ult)
        assert "Solver" not in ult
        assert set(ai_options_for("normal")) == {
            "Random",
            "Basic",
            "Minimax",
            "Minimax Pro",
            "Solver",
            "MCTS",
        }
    finally:
        set_engine_config()


def test_bench_rejects_normal_mcts_family():
    """bench on Normal with an Ultimate-only MCTS variant must fail fast with
    the capability message, not crash inside get_ai_move."""
    rc = bench(
        games=1,
        iterations=4,
        game_type="normal",
        ai_a="MCTS+GRAVE",
        ai_b="Random",
        quiet=True,
    )
    assert rc == 2


def test_bench_normal_default_matchups_run():
    """No explicit pair on Normal: the capability-valid defaults run to
    completion (Minimax Pro / Minimax / Solver are all C-served)."""
    calls = []
    rc = bench(
        games=1,
        iterations=4,
        game_type="normal",
        on_progress=calls.append,
        quiet=True,
    )
    assert rc == 0
    assert len(calls) == 2  # one default matchup pair, doubled for colors


def test_session_defaults():
    s = new_session()
    assert s["mcts"] == cfg_session("mcts_budget", 800)
    assert s["minimax_depth"] == cfg_session("minimax_depth", 4)
    assert s["moves"] == [] and s["history"] == [] and s["step"] == 0
    assert s["cvc_paused"] is False


def test_side_types_pvc_computer_first():
    s = new_session()
    s["mode"] = "pvc"
    s["first_player"] = "computer"
    assert side_types(s) == (s["ai_o"], "Human")


def test_config_override_and_reset():
    set_engine_config({"engine": {"rollout_heuristic": False}})
    from engines.ai import cfg_engine

    assert cfg_engine("rollout_heuristic") is False
    set_engine_config({})
    assert cfg_engine("rollout_heuristic") is True


def _config_file(tmp_path, text):
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    return path


_HAND_MANAGED = (
    "[engine]\n"
    "uct_c = 2.0\n"
    "symmetry = false\n"
    "workers = 8\n"
    "[engine.opening_book_ultimate]\n"
    '"4,4" = [[4,0],[4,2]]\n'
    "[session]\n"
    "mcts_budget = 1234\n"
)


def test_save_only_rewrites_explicit_keys(tmp_path, monkeypatch):
    """A Settings save must not silently reset floats, the opening-book
    table or [session] values it was never given — and the in-memory CONFIG
    must agree with the file immediately (no split until restart)."""
    path = _config_file(tmp_path, _HAND_MANAGED)
    monkeypatch.setattr(config, "_CONFIG_PATH", str(path))
    save_engine_config({"engine": {"symmetry": True, "workers": 4}})
    disk = tomllib.loads(path.read_text(encoding="utf-8"))
    assert disk["engine"]["uct_c"] == 2.0
    assert disk["engine"]["symmetry"] is True
    assert disk["engine"]["workers"] == 4
    assert disk["session"]["mcts_budget"] == 1234
    assert len(disk["engine"]["opening_book_ultimate"]) == 1
    assert ai.cfg_engine("uct_c") == 2.0
    assert ai.cfg_session("mcts_budget") == 1234
    assert len(ai.cfg_engine("opening_book_ultimate")) == 1
    assert not list(tmp_path.glob("*.tmp"))


def test_save_rewrites_floats(tmp_path, monkeypatch):
    path = _config_file(tmp_path, _HAND_MANAGED)
    monkeypatch.setattr(config, "_CONFIG_PATH", str(path))
    save_engine_config({"engine": {"uct_c": 2.5}})
    disk = tomllib.loads(path.read_text(encoding="utf-8"))
    assert disk["engine"]["uct_c"] == 2.5
    assert ai.cfg_engine("uct_c") == 2.5


def test_restore_defaults_keeps_hand_managed_tables(tmp_path, monkeypatch):
    path = _config_file(tmp_path, _HAND_MANAGED)
    monkeypatch.setattr(config, "_CONFIG_PATH", str(path))
    save_engine_config()  # "Restore Defaults"
    disk = tomllib.loads(path.read_text(encoding="utf-8"))
    assert disk["engine"]["opening_book_ultimate"] == {"4,4": [[4, 0], [4, 2]]}
    assert disk["engine"]["symmetry"] is ai._CFG_DEFAULTS["engine"]["symmetry"]
    assert not list(tmp_path.glob("*.tmp"))


def test_save_refuses_to_overwrite_broken_toml(tmp_path, monkeypatch, caplog):
    broken = "BROKEN = = =\n"
    path = _config_file(tmp_path, broken)
    monkeypatch.setattr(config, "_CONFIG_PATH", str(path))
    with caplog.at_level(logging.WARNING):
        save_engine_config({"engine": {"symmetry": False}})
    assert path.read_text(encoding="utf-8") == broken
    assert "refusing to overwrite" in caplog.text
    assert not list(tmp_path.glob("*.tmp"))


def test_save_preserves_toml_digit_separators(tmp_path, monkeypatch):
    """A hand-written `300_000` is a legal TOML int. The rewriter must
    recognise it as the existing value instead of treating the key as
    missing and appending a duplicate (which used to make the whole file
    unparsable and silently reset every engine setting)."""
    path = _config_file(tmp_path, "[engine]\ntt_max = 300_000\nworkers = 8\n")
    monkeypatch.setattr(config, "_CONFIG_PATH", str(path))
    save_engine_config({"engine": {"tt_max": 200000}})

    text = path.read_text(encoding="utf-8")
    disk = tomllib.loads(text)  # must still parse
    assert disk["engine"]["tt_max"] == 200000
    assert text.count("tt_max") == 1


def test_save_rewrites_the_key_in_its_own_section_only(tmp_path, monkeypatch):
    """The rewrite is section-bounded: a same-named key in another table
    must not be touched."""
    path = _config_file(tmp_path, "[engine]\nworkers = 8\n[session]\nworkers = 4\n")
    monkeypatch.setattr(config, "_CONFIG_PATH", str(path))
    save_engine_config({"engine": {"workers": 2}})

    disk = tomllib.loads(path.read_text(encoding="utf-8"))
    assert disk["engine"]["workers"] == 2
    assert disk["session"]["workers"] == 4


def test_save_refuses_to_write_an_unverified_rewrite(tmp_path, monkeypatch, caplog):
    """If the rewritten text does not parse or does not carry the values we
    asked for, the save must abort with the original file intact."""
    path = _config_file(tmp_path, _HAND_MANAGED)
    monkeypatch.setattr(config, "_CONFIG_PATH", str(path))
    monkeypatch.setattr(config, "_rewrite_text", lambda text, overrides: "[engine\nbroken")
    with caplog.at_level(logging.ERROR):
        save_engine_config({"engine": {"symmetry": True}})
    assert path.read_text(encoding="utf-8") == _HAND_MANAGED
    assert "refusing to write" in caplog.text
    assert not list(tmp_path.glob("*.tmp"))


class _OsProxy:
    """Forward everything to the real os but let a test swap replace().

    Patching config.os (rather than the global os module) keeps pytest's own
    file operations out of the way.
    """

    def __init__(self, replace):
        self._replace = replace

    def __getattr__(self, name):
        return getattr(os, name)

    def replace(self, src, dst):
        return self._replace(src, dst)


def test_save_is_an_atomic_replace(tmp_path, monkeypatch):
    """The write must go through a sibling temp file + os.replace, never a
    bare open(path, 'w') that can leave a half-written TOML behind."""
    path = _config_file(tmp_path, _HAND_MANAGED)
    monkeypatch.setattr(config, "_CONFIG_PATH", str(path))
    calls = []
    real_replace = os.replace

    def patched(src, dst):
        calls.append((src, dst))
        return real_replace(src, dst)

    monkeypatch.setattr(config, "os", _OsProxy(patched))
    save_engine_config({"engine": {"symmetry": True}})
    assert len(calls) == 1
    src, dst = calls[0]
    assert src != str(path) and os.path.dirname(src) == str(tmp_path)
    assert os.path.samefile(dst, str(path))
    assert tomllib.loads(path.read_text(encoding="utf-8"))["engine"]["symmetry"] is True
    assert not list(tmp_path.glob("*.tmp"))


def test_save_failure_leaves_the_original_file_intact(tmp_path, monkeypatch):
    """A crash before the replace must not truncate the user's config, and
    no stray temp file may survive."""
    path = _config_file(tmp_path, _HAND_MANAGED)
    monkeypatch.setattr(config, "_CONFIG_PATH", str(path))

    def boom(_src, _dst):
        raise OSError("simulated crash before replace")

    monkeypatch.setattr(config, "os", _OsProxy(boom))
    with pytest.raises(OSError, match="simulated crash"):
        save_engine_config({"engine": {"symmetry": True}})
    assert path.read_text(encoding="utf-8") == _HAND_MANAGED
    assert not list(tmp_path.glob("*.tmp"))


def test_bench_smoke_table(capsys):
    """--bench renders its results (rich table on a console, plain text
    in capture) and the score line keeps the documented semantics."""
    from session import SBA

    rc = SBA.bench(games=2, iterations=4, game_type="normal", ai_a="Random", ai_b="Basic", depth=2)
    assert rc == 0
    out = capsys.readouterr().out
    assert "Benchmark" in out and "Random" in out and "Basic" in out
    assert "A score%" in out


def test_main_routes_tui(monkeypatch):
    """The unified entry forwards --tui to the native Rust sba_tui binary
    without touching the desktop stack (no QApplication)."""
    import types
    import pytest
    from az import rustselfplay
    from session import SBA

    seen = []
    monkeypatch.setattr(rustselfplay, "find_exe", lambda name="sba_tui", root=None: "/fake/sba_tui")
    monkeypatch.setattr(
        SBA.subprocess,
        "run",
        lambda cmd, cwd=None: seen.append((cmd, cwd)) or types.SimpleNamespace(returncode=0),
    )
    with pytest.raises(SystemExit) as ei:
        SBA.main(["--tui"])
    assert seen == [(["/fake/sba_tui"], SBA.ROOT)] and ei.value.code == 0


def test_main_forwards_az_subcommands(monkeypatch):
    """--train-az / --eval-az forward the remaining argv to
    alphazero.main with the right subcommand; the trigger flag is
    stripped, everything else passes through."""
    import types
    import sys as _sys
    import pytest
    import az
    from session import SBA

    seen = []
    stub = types.SimpleNamespace(main=lambda argv: seen.append(argv) or 7)
    # the routing imports az.alphazero (D61): stub both the module table and
    # the package attribute so the fake wins whichever path the import takes
    monkeypatch.setitem(_sys.modules, "az.alphazero", stub)
    monkeypatch.setattr(az, "alphazero", stub, raising=False)
    with pytest.raises(SystemExit) as ei:
        SBA.main(["--train-az", "--games", "5"])
    assert seen == [["train", "--games", "5"]] and ei.value.code == 7
    seen.clear()
    with pytest.raises(SystemExit):
        SBA.main(["--eval-az", "--games", "30", "--sims", "200"])
    assert seen == [["eval", "--games", "30", "--sims", "200"]]


def test_main_bench_flags_read_argv(monkeypatch):
    """bench() reads its flags from the argv LIST passed to main() —
    the root shim forwards them; a wrong-engine error still exits 2."""
    import pytest
    from session import SBA

    with pytest.raises(SystemExit) as ei:
        SBA.main(["--bench", "--ai-a", "Nope"])
    assert ei.value.code == 2


def test_bench_progress_fires_every_game():
    """M1 regression: on_progress fires once per game with a monotonically
    rising cumulative counter — it used to fire once per MATCHUP with
    game == total, freezing the dashboard bar at the first pair's end."""
    calls = []
    rc = bench(
        games=3,
        iterations=8,
        game_type="normal",
        seed=7,
        ai_a="Basic",
        ai_b="Random",
        on_progress=calls.append,
        quiet=True,
    )
    assert rc == 0
    assert len(calls) == 3
    assert [c["game"] for c in calls] == [1, 2, 3]
    assert all(c["total"] == 3 for c in calls)
    assert all(c["pct"] >= 0 for c in calls)

    # cumulative across matchups: 3 pairs x 2 games -> 1..6, monotone
    calls.clear()
    rc = bench(
        games=2,
        iterations=8,
        game_type="ultimate",
        seed=7,
        on_progress=calls.append,
        quiet=True,
    )
    assert rc == 0
    assert [c["game"] for c in calls] == [1, 2, 3, 4, 5, 6]
    assert all(c["total"] == 6 for c in calls)

    # games < 1 is rejected before any loop runs (no leaked loop variable)
    calls.clear()
    assert (
        bench(
            games=0,
            iterations=8,
            game_type="normal",
            seed=7,
            ai_a="Basic",
            ai_b="Random",
            on_progress=calls.append,
            quiet=True,
        )
        == 2
    )
    assert calls == []


def test_native_report_names_the_missing_library_and_the_way_out(monkeypatch):
    """A release-package user has no gcc and no cargo, so the diagnosis must
    name the file, list where it was looked for, and offer an exit that does
    not require a compiler. Before this, a missing sba_game surfaced as a
    RuntimeError inside a Qt slot: stderr only, menu left looking frozen."""
    from az import rustbridge
    from engines import native
    from session import SBA

    monkeypatch.setattr(rustbridge, "_LIB_PATHS", ("Z:/nope/sba_game.dll",))
    monkeypatch.setattr(rustbridge, "_TRIED", False)
    monkeypatch.setattr(rustbridge, "_LIB", None)
    monkeypatch.setattr(native, "available", lambda: True)

    # source checkout: point at dev.py
    monkeypatch.setattr(SBA, "_is_checkout", lambda: True)
    report = SBA.native_report()
    assert report is not None
    assert report["missing"] == ["sba_game"]
    text = report["text"]
    assert "sba_game" in text
    assert "Z:/nope/sba_game.dll" in text  # where it looked
    assert "dev.py build" in text
    # the one-line form drives the persistent banner in both UIs; it must name
    # the consequence, not just the filename, or the strip reads like a file
    # listing and users assume the app still works
    assert report["summary"].startswith("Ultimate mode unavailable")
    assert "sba_game" in report["summary"]
    assert "\n" not in report["summary"]

    # release package: no compiler exists there, so the only honest exit is a
    # re-download. Both branches are asserted because _is_checkout() is True in
    # this repo and the packaged path would otherwise never be exercised.
    monkeypatch.setattr(SBA, "_is_checkout", lambda: False)
    packaged = SBA.native_report()["text"]
    assert "Re-download" in packaged
    assert "dev.py build" not in packaged


def test_native_report_is_none_when_both_libraries_load(monkeypatch):
    from az import rustbridge
    from engines import native
    from session import SBA

    monkeypatch.setattr(rustbridge, "available", lambda: True)
    monkeypatch.setattr(native, "available", lambda engine=False: True)
    assert SBA.native_report() is None


def test_bench_refuses_ultimate_without_the_native_layer(monkeypatch, capsys):
    """--bench defaults to Ultimate. Refuse with rc=2 and the diagnosis on
    stderr instead of dying on the first RustUltimateGame()."""
    import pytest
    from az import rustbridge
    from session import SBA

    monkeypatch.setattr(rustbridge, "available", lambda: False)
    with pytest.raises(SystemExit) as ei:
        SBA.main(["--bench", "--games", "1", "--iters", "8"])
    assert ei.value.code == 2
    assert "sba_game" in capsys.readouterr().err


def test_alphazero_report_names_the_native_runtime_and_checkpoint(monkeypatch, tmp_path):
    """AlphaZero runs solely on native sba_debug + a trained checkpoint (D92:
    torch is training-only). Both must be named, and the way out has to be
    one this install can actually follow."""
    from session import SBA

    monkeypatch.setattr(SBA, "ROOT", str(tmp_path))
    # tmp_path has no .git and no dev.py, so _is_checkout() would answer False
    # on its own; pin both branches explicitly rather than relying on cwd.
    monkeypatch.setattr(SBA, "_is_checkout", lambda: True)

    report = SBA.alphazero_report("ultimate")
    assert report is not None
    assert report["missing"] == ["sba_debug", "az_ultimate.safetensors"]
    text = report["text"]
    assert "sba_debug" in text
    assert "az_ultimate.safetensors" in text
    assert "dev.py build" in text  # checkout branch
    assert "train-az" in text
    assert "torch" not in text.lower()  # no Python runtime fallback exists
    assert report["summary"].startswith("AlphaZero unavailable")

    # Normal boards have no native AlphaZero runtime at all
    assert SBA.alphazero_report("normal")["missing"] == ["ultimate-only"]

    # a packaged install has no compiler and no trainer, so it must not be
    # told to run either — the honest advice is to pick another engine
    monkeypatch.setattr(SBA, "_is_checkout", lambda: False)
    packaged = SBA.alphazero_report("ultimate")["text"]
    assert "dev.py build" not in packaged
    assert "other engines are unaffected" in packaged


def test_alphazero_report_surfaces_rust_vulkan_failure(monkeypatch, tmp_path):
    """When sba_debug exists but cannot initialize Vulkan, the report carries
    its stderr reason — not a misleading torch/missing-binary message."""
    from az import rustinfer
    from session import SBA

    monkeypatch.setattr(SBA, "ROOT", str(tmp_path))
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "az_ultimate.safetensors").write_bytes(b"x")
    exe = tmp_path / "target" / "release" / "sba_debug"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"")
    monkeypatch.setattr(SBA, "_is_checkout", lambda: True)
    monkeypatch.setattr(
        rustinfer,
        "probe_runtime",
        lambda path, exe=None, timeout=0: (False, "vulkan init failed: no Vulkan physical devices"),
    )
    report = SBA.alphazero_report("ultimate")
    assert report is not None
    assert "vulkan init failed: no Vulkan physical devices" in report["text"]
    assert "torch" not in report["text"].lower()
    assert report["summary"].startswith("AlphaZero unavailable")


def test_alphazero_report_is_none_with_rust_exe_and_safetensors(monkeypatch, tmp_path):
    from az import rustinfer
    from session import SBA

    monkeypatch.setattr(SBA, "ROOT", str(tmp_path))
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "az_ultimate.safetensors").write_bytes(b"x")
    exe = tmp_path / "target" / "release" / "sba_debug"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"")
    monkeypatch.setattr(rustinfer, "probe_runtime", lambda path, exe=None, timeout=0: (True, None))
    assert SBA.alphazero_report("ultimate") is None


def test_ai_options_annotated_marks_only_the_engine_this_install_cannot_run(monkeypatch):
    """The capability matrix says what an engine supports on a board size; it
    cannot say whether THIS install has torch and a checkpoint. The menu needs
    both answers, so the label carries the second one — keys must stay
    untouched because the session stores the key."""
    from session import SBA

    monkeypatch.setattr(SBA, "alphazero_report", lambda game_type: {"missing": ["sba_debug"]})
    marked = SBA.ai_options_annotated("ultimate")
    assert SBA.t("unavailable", "不可用") in marked["AlphaZero"]
    assert marked["Minimax"] == SBA.ai_options_for("ultimate")["Minimax"]
    assert list(marked) == list(SBA.ai_options_for("ultimate"))  # keys unchanged

    # Normal never offers AlphaZero at all, so nothing is marked there
    assert SBA.ai_options_annotated("normal") == SBA.ai_options_for("normal")

    monkeypatch.setattr(SBA, "alphazero_report", lambda game_type: None)
    assert SBA.ai_options_annotated("ultimate") == SBA.ai_options_for("ultimate")


def test_alphazero_model_label_reads_header_and_sha(monkeypatch, tmp_path):
    """UI readout shows `<channels>ch×<blocks> · <sha256[:8]>` without importing torch."""
    import hashlib
    import json
    import struct
    from session import SBA

    monkeypatch.setattr(SBA, "ROOT", str(tmp_path))
    assert SBA.alphazero_model_label("ultimate") is None

    models = tmp_path / "models"
    models.mkdir()
    p = models / "az_ultimate.safetensors"
    hdr = json.dumps({"__metadata__": {"channels": "128", "blocks": "5"}}).encode("utf-8")
    blob = struct.pack("<Q", len(hdr)) + hdr
    p.write_bytes(blob)
    want_sha = hashlib.sha256(blob).hexdigest()[:8]
    assert SBA.alphazero_model_label("ultimate") == f"128ch×5 · {want_sha}"

    p.write_bytes(b"short")
    assert SBA.alphazero_model_label("ultimate") is None
