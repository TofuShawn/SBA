# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""Cross-language recipe contract guards between Python and sba-core.

Mirrors test_abi_contract.py for AlphaZero training/search hyperparameters:
flags, value-target names, default constants, temperature interpolation, and
min-visit thresholds are defined in both Python (config.py / rustselfplay.py /
rustinfer.py) and Rust (sba_selfplay.rs / sba_debug.rs / wave.rs). Editing one
side without the other fails here immediately instead of drifting silently.
"""

import re
import subprocess
from pathlib import Path

import pytest

import config
from az import rustinfer, rustselfplay

ROOT = Path(__file__).resolve().parents[1]
SELFPLAY_RS = (ROOT / "crates" / "sba-core" / "src" / "sba_selfplay.rs").read_text(encoding="utf-8")
DEBUG_RS = (ROOT / "crates" / "sba-core" / "src" / "sba_debug.rs").read_text(encoding="utf-8")
WAVE_RS = (ROOT / "crates" / "sba-core" / "src" / "wave.rs").read_text(encoding="utf-8")


def _rust_arg_defaults(src):
    """Parse `#[arg(long, ... default_value_t = X)] field: ty` from clap Args."""
    pat = re.compile(
        r"#\[arg\([^\]]*default_value_t\s*=\s*([^,\)]+)[^\]]*\)\]\s*(\w+)\s*:",
    )
    return {m.group(2): m.group(1).strip() for m in pat.finditer(src)}


def _rust_long_flags(src):
    """Parse all `--kebab-case` flags declared in `struct Args { ... }`."""
    m = re.search(r"struct Args\s*\{(.*?)\n\}", src, re.S)
    assert m is not None, "struct Args not found in sba_selfplay.rs"
    flags = set()
    for field in re.finditer(r"^\s*(\w+)\s*:", m.group(1), re.M):
        flags.add("--" + field.group(1).replace("_", "-"))
    return flags


def _camel_to_kebab(name):
    return re.sub(r"(?<!^)(?=[A-Z])", "-", name).lower()


def _rust_enum_kebab(src, enum_name):
    m = re.search(rf"enum {enum_name}\s*\{{(.*?)\}}", src, re.S)
    assert m is not None, f"enum {enum_name} not found"
    return {
        _camel_to_kebab(line.strip().rstrip(","))
        for line in m.group(1).splitlines()
        if line.strip() and not line.strip().startswith("//")
    }


def _extract_flags(argv):
    return [tok for tok in argv if tok.startswith("--")]


def test_shared_defaults_match_across_python_and_rust():
    sp = _rust_arg_defaults(SELFPLAY_RS)
    assert float(sp["c_puct"]) == pytest.approx(config.DEFAULT_C_PUCT)
    assert float(sp["dirichlet_eps"]) == pytest.approx(config.DEFAULT_DIRICHLET_EPS)
    assert float(sp["temp_min"]) == pytest.approx(config.TEMP_MIN)

    # RoundArgs defaults track config.py
    ra = rustselfplay.RoundArgs(
        weights_path="w.safetensors",
        out_dir="out",
        games=1,
        sims=10,
        threads=1,
        seed_base=0,
        temp_start=1.0,
        temp_end=1.0,
    )
    assert ra.c_puct == config.DEFAULT_C_PUCT
    assert ra.dirichlet_eps == config.DEFAULT_DIRICHLET_EPS
    assert ra.temp_min == config.TEMP_MIN

    # wave.rs DEFAULT_BATCH_SIZE matches config.DEFAULT_BATCH_SIZE
    m_bs = re.search(r"pub const DEFAULT_BATCH_SIZE:\s*usize\s*=\s*(\d+);", WAVE_RS)
    assert m_bs is not None
    assert int(m_bs.group(1)) == config.DEFAULT_BATCH_SIZE

    # sba_debug.rs serve JSON defaults match config.py
    def _debug_default(key):
        m = re.search(rf'\.get\("{key}"\).*?\.unwrap_or\(([^)]+)\);', DEBUG_RS, re.S)
        assert m is not None, f"default for {key} not found in sba_debug.rs"
        return float(m.group(1))

    assert _debug_default("c_puct") == pytest.approx(config.DEFAULT_C_PUCT)
    assert int(_debug_default("min_visit_floor")) == config.MIN_VISIT_FLOOR
    assert int(_debug_default("min_visit_divisor")) == config.MIN_VISIT_DIVISOR

    # Search uses the shared exploration constant and the Rust auto batch sentinel.
    import inspect

    sig = inspect.signature(rustinfer.RustInferClient.search)
    assert sig.parameters["c_puct"].default == config.DEFAULT_C_PUCT
    assert sig.parameters["batch_size"].default == 0


def test_value_target_canonical_contract():
    assert config.VALUE_TARGETS == ("root_mean", "terminal")
    assert config.normalize_value_target("root_mean") == "root_mean"
    assert config.normalize_value_target("terminal") == "terminal"
    assert config.normalize_value_target("outcome") == "terminal"
    with pytest.raises(ValueError, match="unsupported value_target"):
        config.normalize_value_target("bogus")

    # Bridge only accepts canonical names; legacy alias "outcome" is rejected inside
    assert tuple(rustselfplay._VALUE_TARGET_FLAGS) == config.VALUE_TARGETS
    rust_vt = _rust_enum_kebab(SELFPLAY_RS, "ValueTargetArg")
    assert set(rustselfplay._VALUE_TARGET_FLAGS.values()) == rust_vt

    bad = rustselfplay.RoundArgs(
        weights_path="w.safetensors",
        out_dir="out",
        games=1,
        sims=10,
        threads=1,
        seed_base=0,
        temp_start=1.0,
        temp_end=1.0,
        value_target="outcome",
    )
    with pytest.raises(ValueError, match="unsupported value_target"):
        rustselfplay.build_round_cmd(bad)


def test_round_cmd_flags_match_sba_selfplay_args():
    rs_flags = _rust_long_flags(SELFPLAY_RS)
    cases = [
        rustselfplay.RoundArgs(
            weights_path="w.safetensors",
            out_dir="out",
            games=4,
            sims=16,
            threads=2,
            seed_base=42,
            temp_start=1.0,
            temp_end=0.5,
            start_idx=2,
            mode="network",
            value_target="terminal",
        ),
        rustselfplay.RoundArgs(
            weights_path=None,
            out_dir="out",
            games=4,
            sims=16,
            threads=2,
            seed_base=42,
            temp_start=1.0,
            temp_end=0.5,
            mode="pure-mcts",
            value_target="terminal",
            uct_c=1.2,
            dynamic_uct=False,
            rollout_heuristic=False,
            symmetry=False,
            use_pattern=True,
        ),
    ]
    emitted = set()
    for case in cases:
        argv = rustselfplay.build_round_cmd(case)
        emitted.update(_extract_flags(argv))
    assert emitted <= rs_flags, f"Python emits unknown Rust flags: {emitted - rs_flags}"

    # Verify mode spellings match Rust Mode enum
    rust_modes = _rust_enum_kebab(SELFPLAY_RS, "Mode")
    assert {"network", "pure-mcts"} == rust_modes

    # If the native binary is built, verify clap --help actually lists every flag
    exe = rustselfplay.find_exe()
    if exe:
        res = subprocess.run([exe, "--help"], capture_output=True, encoding="utf-8", timeout=10)
        assert res.returncode == 0
        for flag in emitted:
            assert flag in res.stdout, f"{flag} missing from {exe} --help"


def _rust_round_temp(temp_start, temp_end, temp_min, games, idx):
    denom = max(1.0, float(games) - 1.0)
    frac = float(idx) / denom
    return max(temp_min, temp_start + (temp_end - temp_start) * frac)


@pytest.mark.parametrize("games,procs", [(1, 1), (2, 1), (4, 2), (17, 3), (17, 5)])
def test_temp_schedule_matches_partition_and_rust_interpolation(games, procs):
    expected = [config.temp_at_game(i, games) for i in range(games)]
    base = rustselfplay.RoundArgs(
        weights_path="w.safetensors",
        out_dir="out",
        games=games,
        sims=10,
        threads=4,
        seed_base=100,
        temp_start=config.temp_at_game(0, games),
        temp_end=config.temp_at_game(games - 1, games),
        temp_min=config.TEMP_MIN,
    )
    specs = [base] if procs == 1 else rustselfplay._partition_round(base, procs)
    observed = [
        _rust_round_temp(spec.temp_start, spec.temp_end, spec.temp_min, spec.games, i)
        for spec in specs
        for i in range(spec.games)
    ]
    assert len(observed) == len(expected)
    for idx, (got, want) in enumerate(zip(observed, expected, strict=True)):
        assert got == pytest.approx(want, abs=1e-6), f"games={games} procs={procs} idx={idx}"


def test_min_visit_threshold_formula_matches_wave_rs():
    # Ensure the two Rust users of the visit threshold — wave.rs (AlphaZero
    # wave search) and sba-engine's engine.rs (merged root stats) — agree on
    # the floor.max(budget / div) formula with a zero-div guard. The Python
    # wrapper that shared it retired with D97.
    assert "let div = min_visit_divisor.max(1);" in WAVE_RS
    assert "let threshold = (min_visit_floor.max(budget / div)) as f32;" in WAVE_RS
    engine_rs = (ROOT / "crates" / "sba-engine" / "src" / "engine.rs").read_text(encoding="utf-8")
    assert "let eff_budget = (budget as f64).min(total_visits.max(1.0));" in engine_rs
    assert "let min_visits = (eff_budget / MIN_VISIT_DIVISOR as f64)" in engine_rs
    assert ".floor()\n        .max(MIN_VISIT_FLOOR as f64);" in engine_rs
    assert re.search(r"const MIN_VISIT_FLOOR:\s*u32\s*=\s*%d;" % config.MIN_VISIT_FLOOR, engine_rs)
    assert re.search(
        r"const MIN_VISIT_DIVISOR:\s*u32\s*=\s*%d;" % config.MIN_VISIT_DIVISOR, engine_rs
    )


def test_temp_moves_per_ply_contract():
    runner_rs = (ROOT / "crates" / "sba-core" / "src" / "runner.rs").read_text(encoding="utf-8")
    assert (
        "pub fn sampling_temp(ply: usize, base_temp: f32, temp_moves: usize, temp_min: f32)"
        in runner_rs
    )
    assert config.sampling_temp(0, 0.2, 0, 0.05) == 0.2
    assert config.sampling_temp(0, 0.2, 16, 0.05) == 1.0
    assert config.sampling_temp(15, 0.2, 16, 0.05) == 1.0
    assert config.sampling_temp(16, 0.2, 16, 0.05) == 0.05
    # build_round_cmd emits --temp-moves only when nonzero
    rargs = rustselfplay.RoundArgs(
        weights_path="w.safetensors",
        out_dir="out",
        games=2,
        sims=10,
        threads=1,
        seed_base=0,
        temp_start=1.0,
        temp_end=0.5,
        temp_moves=16,
    )
    cmd = rustselfplay.build_round_cmd(rargs)
    assert "--temp-moves" in cmd
    assert cmd[cmd.index("--temp-moves") + 1] == "16"
    assert "--temp-moves" in _rust_long_flags(SELFPLAY_RS)
