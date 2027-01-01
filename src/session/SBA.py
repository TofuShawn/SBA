# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""Ultimate Tic Tac Toe — entry point, session state, and self-tests.

Game rules live in core/game.py and the AI engines in engines/ai.py.
This module wires them together, keeps the per-session UI state, runs the
headless self-tests, and provides the CLI entry point.

Run:
    python sba.py                     # root shim (same surface, src/ on path)
    python src/session/SBA.py         # start the PySide6 desktop app (default)
    python src/session/SBA.py --qt    # start the desktop app explicitly
    python src/session/SBA.py --self-test  # run headless checks
    python src/session/SBA.py --debug      # verbose backend logs

Maintenance notes:
- The desktop app is the default entry.
- Session state lives here; the module is aliased as 'session.SBA' so
  ui/qtui.py reuses it instead of importing a second copy.
"""

import logging
import os
import random
import subprocess
import sys

# direct `python src/session/SBA.py` invocation: put src/ (the package root)
# on sys.path before the repo imports - the sba.py shim does the same
_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

# repo root, three levels above src/session/SBA.py — used by native_report to
# tell a source checkout (rebuildable) from an unpacked release package
ROOT = os.path.dirname(_SRC)

from core.game import (  # noqa: E402
    X,
    O,
    NormalGame,
    apply_move,
)
from az import rustbridge, rustinfer  # noqa: E402
from az.rustbridge import RustUltimateGame  # noqa: E402
from engines import native  # noqa: E402
from engines.ai import (  # noqa: E402
    cfg_engine,
    cfg_session,
    get_ai_move,
    position_win_rates,
)

log = logging.getLogger("SBA")


def _configure_logging(debug=False):
    """Set up the console handler for a real CLI run.

    Deliberately NOT done at import time: qtui.py and every test
    import this module, and `logging.basicConfig` on import would take over
    the root logger for the whole process — the desktop app would get
    timestamped INFO lines on stderr it never asked for, and a test that
    installs caplog would find the root handler already occupied.
    """
    logging.basicConfig(
        level=logging.DEBUG if debug else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )


# Session state helpers (shared with the UI front ends and self-tests)


def new_session():
    return {
        "screen": "menu",
        "game_type": "normal",
        "mode": "pvp",
        "first_player": "human",
        "cvc_speed": 0.4,
        "cvc_auto": True,
        "cvc_paused": False,
        "ai_x": "Minimax",
        "ai_o": "MCTS",
        "mcts": cfg_session("mcts_budget", 800),
        "minimax_depth": cfg_session("minimax_depth", 4),
        "moves": [],
        "history": [],
        "step": 0,
        "game_id": 0,
        "assistant_enabled": True,
        "analyzing": False,
        "reanalyze": False,
        "analysis_gen": 0,
        "game": None,
    }


def history_point(game):
    """(X win, draw, O win) for the current position, or None.

    Exact (Normal tablebase, or any terminal position) is computed inline;
    a live Ultimate position defers to the assistant's full-budget search,
    whose result fills the None placeholder when it completes. Both front
    ends call this, so they cannot drift apart.
    """
    if isinstance(game, NormalGame) or game.is_over():
        return tuple(position_win_rates(game, 0))
    return None


def replay_to(session, k):
    """Rebuild the position at history step `k`: returns (game, k).

    Pure session arithmetic — the front ends keep their own side effects
    (timers, tokens, repaints) but must not re-implement the replay.
    """
    moves = session["moves"]
    k = max(0, min(k, len(moves)))
    game = NormalGame() if session["game_type"] == "normal" else RustUltimateGame()
    for mv in moves[:k]:
        apply_move(game, mv)
    return game, k


def side_types(s):
    if s["mode"] == "pvp":
        return "Human", "Human"
    if s["mode"] == "pvc":
        if s.get("first_player", "human") == "computer":
            return s["ai_o"], "Human"
        return "Human", s["ai_o"]
    return s["ai_x"], s["ai_o"]


def current_side_type(s):
    x_type, o_type = side_types(s)
    return x_type if s["game"].current == X else o_type


def is_ai_turn(s):
    return current_side_type(s) != "Human"


# ============================================================
# Shared UI helpers (imported by qtui.py)
# ============================================================

_AI_OPTION_PAIRS = {
    "AlphaZero": ("AlphaZero — Neural MCTS", "AlphaZero — 神經網路 MCTS"),
    "Random": ("Random", "Random — 隨機"),
    "Basic": ("Basic", "Basic — 基礎"),
    "Minimax": ("Minimax", "Minimax — 極小化極大"),
    "Minimax Pro": ("Minimax Pro (TT + ID)", "Minimax Pro — 進階極小化極大（置換表加速）"),
    "Solver": ("Solver (3×3 tablebase)", "Solver — 完美解（3×3 殘局表）"),
    "MCTS": ("MCTS", "MCTS — 蒙地卡羅"),
    "MCTS+GRAVE": ("MCTS+GRAVE", "MCTS+GRAVE — 蒙地卡羅+GRAVE"),
}

# Research / experimental engines gated behind [engine].experimental_engines
# (default False) so the standard menu stays focused while keeping them
# one toggle away in Settings and always reachable via get_ai_move / bench.
_EXPERIMENTAL_AI_OPTION_PAIRS = {
    "MCTS+Hybrid": (
        "MCTS+Hybrid (experimental)",
        "MCTS+Hybrid — 隱式極小化極大+GRAVE+Solver（實驗性）",
    ),
    "MCTS+MCPS": ("MCTS+MCPS (experimental)", "MCTS+MCPS — 蒙地卡羅+MCPS（實驗性置換搜尋）"),
    "UBFM": ("UBFM (experimental)", "UBFM — 最佳優先極小化極大（實驗性）"),
    "Descent": ("Descent (experimental)", "Descent — 深度下降極小化極大（實驗性）"),
    "MCTS+RAVE": ("MCTS+RAVE (experimental)", "MCTS+RAVE — 蒙地卡羅+RAVE（實驗性）"),
    "Flat MCTS": ("Flat MCTS (experimental baseline)", "Flat MCTS — 扁平蒙地卡羅（實驗性基線）"),
}

AI_OPTIONS = {k: v[0] for k, v in _AI_OPTION_PAIRS.items()}
EXPERIMENTAL_AI_OPTIONS = {k: v[0] for k, v in _EXPERIMENTAL_AI_OPTION_PAIRS.items()}

# the removal's capability matrix (D65): the MCTS family has no Normal
# backend — the C kernels serialize Ultimate layouts only — and
# AlphaZero-on-Normal has no trained model to serve. The menu helpers keep
# the UIs from offering a combination that get_ai_move would reject.
_NORMAL_EXCLUDED = (
    "AlphaZero",
    "MCTS+GRAVE",
    "MCTS+Hybrid",
    "MCTS+MCPS",
    "UBFM",
    "Descent",
    "MCTS+RAVE",
    "Flat MCTS",
)

# Solver on Ultimate is an alias to MCTS (no 9x9 tablebase exists), so hide it
# from Ultimate menus while keeping it callable directly for backward compat.
_ULTIMATE_EXCLUDED = ("Solver",)


def ai_options_for(game_type):
    """The engine menu for a board size. Ultimate offers all Ultimate engines
    except Solver (plus EXPERIMENTAL_AI_OPTIONS when [engine].experimental_engines
    is enabled); Normal offers Random/Basic/Minimax/Minimax Pro/Solver/MCTS."""
    if game_type == "ultimate":
        opts = {k: t(*pair) for k, pair in _AI_OPTION_PAIRS.items() if k not in _ULTIMATE_EXCLUDED}
        if cfg_engine("experimental_engines"):
            opts.update({k: t(*pair) for k, pair in _EXPERIMENTAL_AI_OPTION_PAIRS.items()})
        return opts
    return {k: t(*pair) for k, pair in _AI_OPTION_PAIRS.items() if k not in _NORMAL_EXCLUDED}


def az_engines_in(session):
    """Every engine seat a session would actually use.

    CvC has two computers, so both sides count — checking only one lets the
    other fail in a worker after the board exists, which is the whole failure
    this pre-flight exists to prevent. PvP has no engine seats at all.
    """
    mode = session.get("mode")
    if mode == "pvc":
        # the computer sits on O unless it was given the first move
        return (
            [session.get("ai_x")]
            if session.get("first_player") == "computer"
            else [session.get("ai_o")]
        )
    if mode == "cvc":
        return [session.get("ai_x"), session.get("ai_o")]
    return []


def _az_engine_unavailable(session):
    """The alphazero_report() for a seat that cannot run, or None.

    None also covers pvp and every session where no seat is AlphaZero.
    """
    if "AlphaZero" not in az_engines_in(session):
        return None
    return alphazero_report(session.get("game_type"))


def ai_options_annotated(game_type):
    """ai_options_for() with a suffix on engines this install cannot run.

    Kept separate from the capability matrix because the two are different
    questions: ai_options_for() says what the ENGINE supports on this board
    size, this says what THIS INSTALL can actually execute. AlphaZero is the
    only engine in the second category today — it is offered by the matrix on
    Ultimate but needs torch and a trained checkpoint, neither of which ships.
    Marking the label is the difference between a choice and a trap: without
    it the menu looks like it will work until the first AI move raises.
    """
    opts = ai_options_for(game_type)
    if alphazero_report(game_type) is None:
        return opts
    key = "AlphaZero"
    if key in opts:
        opts[key] = f"{opts[key]} ({t('unavailable', '不可用')})"
    return opts


# Engines that cannot run without sba_engine. Kept as a set rather than
# derived from ai.py's guards because the menu has to answer this before any
# search runs — the guard text lives at the raise sites, not in a table.
# D97: Basic, the books and the Normal tablebase all moved into the Rust
# cdylib, so Random is the only engine left that needs no native library.
_ENGINE_DEPENDENT = frozenset(
    {
        "Basic",
        "Minimax",
        "Minimax Pro",
        "Solver",
        "MCTS",
        "MCTS+RAVE",
        "MCTS+GRAVE",
        "MCTS+Hybrid",
        "MCTS+MCPS",
        "UBFM",
        "Descent",
        "Flat MCTS",
    }
)


def engines_needing_native(session):
    """The seats whose engine raises without sba_engine (every engine but
    Random — see _ENGINE_DEPENDENT)."""
    return [name for name in az_engines_in(session) if name in _ENGINE_DEPENDENT]


def board_report(game_type):
    """Diagnose what the BOARD needs, ignoring the engines. None when fine.

    Separate from native_report() because the two libraries gate different
    things: Ultimate cannot be created without sba_game, but it plays fine
    with Random or Basic when only sba_engine is missing. The whole-mode
    native_report() conflated them, so an Ultimate game with no search engine
    was refused even though it could be played — the same over-blocking the
    engine check exists to avoid on the Normal side.
    """
    if game_type == "normal" or rustbridge.available():
        return None
    suffix = ".dll" if os.name == "nt" else ".so"
    lines = ["Ultimate needs the native game layer, and it did not load."]
    lines += ["  sba_game%s — without it the board cannot be created" % suffix]
    lines += ["", "Looked for:"] + ["  " + p for p in rustbridge._LIB_PATHS]
    lines += [""]
    if _is_checkout():
        lines += ["From this source tree:   python dev.py build", "  (needs cargo)"]
    else:
        lines += [
            "This install is missing a binary that should have shipped with it.",
            "Re-download the release package and unpack it whole.",
        ]
    return {
        "missing": ["sba_game"],
        "text": "\n".join(lines),
        "summary": "Ultimate mode unavailable — sba_game.",
    }


def engine_dependency_report(session):
    """Diagnose the seats that need sba_engine. None when every seat is fine.

    The third diagnosis, and the one the whole-mode check used to miss: on
    Normal the board builds without any native library, so a session using
    Minimax looked startable and then raised on the first move. Same dict
    shape as native_report() so the UIs share one dialog path.
    """
    stuck = engines_needing_native(session)
    if not stuck:
        return None
    missing = ["sba_engine"]
    suffix = ".dll" if os.name == "nt" else ".so"
    lines = ["The engine you picked needs the native C core, and it did not load."]
    lines += ["  sba_engine%s — %s cannot run without it" % (suffix, " and ".join(stuck))]
    lines += ["", "Looked for:", "  " + native._ENGINE_LIB]
    lines += [""]
    if _is_checkout():
        lines += [
            "From this source tree:   python dev.py build",
            "  (the C engine needs gcc — see docs/development.md)",
        ]
    else:
        lines += [
            "This install is missing a binary that should have shipped with it.",
            "Re-download the release package and unpack it whole.",
        ]
    lines += ["", "Only Random works without it."]
    return {
        "missing": missing,
        "text": "\n".join(lines),
        "summary": "%s unavailable — sba_engine." % " / ".join(stuck),
    }


from i18n import t  # noqa: E402,F401 - re-exported for UI callers


# ---------------------------------------------------------------- native layer
# Both native libraries are load-bearing since D65: the C engine IS the search
# backend and sba_game IS the only Ultimate implementation, so a package that
# ships without them can start the menu and then fail on the first move. The
# failure used to surface as a bare RuntimeError whose advice ("build it with
# python dev.py build") only applies to a source checkout — a user of the
# release zip has no compiler, no cargo, and no way to follow it. Everything
# that can hit this now goes through native_report() so the message names the
# file, why it is missing, and what THIS user can actually do.


def _is_checkout():
    """True when this tree can be rebuilt locally (.git present + dev.py)."""
    return os.path.isdir(os.path.join(ROOT, ".git")) and os.path.isfile(
        os.path.join(ROOT, "dev.py")
    )


def native_report():
    """Diagnose the native layer. None when both libraries load.

    Returns {'missing': [...], 'text': str, 'summary': str} where text is a
    complete, ready to show message: what is missing, why it matters, and the
    two ways out — rebuilt locally for a source checkout, re-download for a
    release package. summary is the same diagnosis squeezed to one line, for
    a persistent banner where the paragraphs would crowd the menu.
    """
    have_game = rustbridge.available()
    have_engine = native.available()
    if have_game and have_engine:
        return None

    missing, reasons = [], []
    if not have_game:
        missing.append("sba_game")
        reasons.append(
            "  sba_game%s — Ultimate needs it; without it the board cannot be created"
            % (".dll" if os.name == "nt" else ".so")
        )
    if not have_engine:
        missing.append("sba_engine")
        reasons.append(
            "  sba_engine%s — every engine beyond Random needs it"
            % (".dll" if os.name == "nt" else ".so")
        )

    # Distinguish "not built" from "built but unusable": the second one is the
    # confusing case, and it is invisible if the message only says "missing".
    probed = []
    if not have_game:
        probed += list(rustbridge._LIB_PATHS)
    if not have_engine:
        probed += [native._ENGINE_LIB]
    hints = []
    if any(os.path.isfile(p) for p in probed):
        hints.append("The file exists but did not load — it is probably built for another")
        hints.append("architecture, or by an older toolchain that predates the current ABI.")

    if _is_checkout():
        fix = [
            "From this source tree:   python dev.py build",
            "  (needs cargo for sba_game; the C engine needs gcc — see docs/development.md)",
        ]
    else:
        fix = [
            "This install is missing a binary that should have shipped with it.",
            "Re-download the release package from the releases page and unpack it whole —",
            "do not copy the .py files out of the zip on their own.",
        ]

    lines = ["The native layer is incomplete."]
    lines += reasons
    if hints:
        lines += [""] + hints
    if probed:
        lines += ["", "Looked for:"] + ["  " + p for p in probed]
    lines += [""] + fix

    # A one-line form for a persistent banner: the full text is several
    # paragraphs, which is right for a dialog and wrong for a strip that must
    # not push the menu down. Both UIs show this and offer the full text
    # behind the same button/binding, so the two never drift apart. It carries
    # no headline of its own — each UI supplies its own bilingual one.
    lost = []
    if not have_game:
        lost.append("Ultimate mode")
    if not have_engine:
        lost.append("every engine beyond Random")
    summary = "%s unavailable — %s." % (" and ".join(lost), " / ".join(missing))
    return {"missing": missing, "text": "\n".join(lines), "summary": summary}


# --------------------------------------------------------------- AlphaZero
# The native report above covers the two libraries every game needs. AlphaZero
# needs two more things on top — the native Rust inference binary (sba_debug)
# and a trained checkpoint for THIS board size — and models/ is gitignored,
# so a fresh clone has no az_ultimate.safetensors. AlphaZero runs only through
# the native worker (D72/D94: the Python search and torch runtime fallback
# retired); torch is a training-only dependency now. The menu used to offer
# AlphaZero anyway and say nothing, which meant the choice looked free until
# the first AI move raised inside a worker thread.

_AZ_MODEL_NAME = {"normal": "az_normal.safetensors", "ultimate": "az_ultimate.safetensors"}


def _rust_runtime_report(st_model, reason):
    """AlphaZero report for an sba_debug binary that exists but cannot init
    its inference backend (e.g. missing Vulkan loader/driver)."""
    reason = reason or "sba_debug initialization failed"
    lines = [
        "AlphaZero is not available on this install.",
        f"  sba_debug failed to initialize inference: {reason}",
        "",
        "Looked for:",
        "  " + st_model,
    ]
    if _is_checkout():
        lines += [
            "",
            "From this source tree:",
            "  update your GPU driver / Vulkan runtime, or rebuild with",
            "  cargo build --release -p sba-core --no-default-features --features cpu",
        ]
    else:
        lines += [
            "",
            "This install cannot run AlphaZero as shipped.",
            "The other engines are unaffected — pick one of those.",
        ]
    return {
        "missing": ["vulkan"],
        "text": "\n".join(lines),
        "summary": "AlphaZero unavailable — " + reason.splitlines()[0],
    }


def alphazero_report(game_type):
    """Diagnose the AlphaZero engine for one board size. None when it can run.

    AlphaZero runs solely through the native Rust inference binary
    (sba_debug) on the Ultimate `.safetensors` checkpoint (D72); the binary is
    probed with the model so a driverless machine surfaces the real stderr
    reason here instead of failing on the first move. Normal boards have no
    native AlphaZero runtime (the menu never offers it).
    """
    key = "normal" if game_type == "normal" else "ultimate"
    st_model = os.path.join(ROOT, "models", _AZ_MODEL_NAME[key])
    has_st = os.path.isfile(st_model)
    exe = rustinfer.find_exe(root=ROOT) if key == "ultimate" else None

    if exe is not None and has_st:
        ok, reason = rustinfer.probe_runtime(st_model, exe=exe)
        if ok:
            return None
        return _rust_runtime_report(st_model, reason)

    missing, reasons = [], []
    if key != "ultimate":
        missing.append("ultimate-only")
        reasons.append("  AlphaZero runs only on Ultimate boards (native sba_debug inference)")
    else:
        if exe is None:
            missing.append("sba_debug")
            reasons.append("  sba_debug — the native inference binary is not built")
        if not has_st:
            missing.append(_AZ_MODEL_NAME[key])
            reasons.append("  %s — no trained checkpoint for %s yet" % (_AZ_MODEL_NAME[key], key))

    if _is_checkout():
        fix = ["From this source tree:"]
        if key == "ultimate" and exe is None:
            fix.append("  python dev.py build           (builds bin/sba_debug)")
        if (key == "ultimate" and not has_st) or key != "ultimate":
            fix.append("  python sba.py --train-az      (writes models/%s)" % _AZ_MODEL_NAME[key])
    else:
        fix = [
            "This install cannot run AlphaZero as shipped.",
            "The other engines are unaffected — pick one of those.",
        ]

    lines = ["AlphaZero is not available on this install."]
    lines += reasons
    lines += ["", "Looked for:"] + ["  " + st_model] + [""] + fix
    summary = "AlphaZero unavailable — %s." % " / ".join(missing)
    return {"missing": missing, "text": "\n".join(lines), "summary": summary}


def alphazero_model_label(game_type="ultimate"):
    """Compact identity string for the active `.safetensors` model, or None.

    Reads only the safetensors JSON header (no `torch` import) plus SHA256[:8]
    so the UI can display e.g. ``128ch×5 · b5289b4b`` matching release checksums.
    """
    import hashlib
    import json
    import struct

    key = "normal" if game_type == "normal" else "ultimate"
    path = os.path.join(ROOT, "models", _AZ_MODEL_NAME[key])
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "rb") as fh:
            raw_len = fh.read(8)
            if len(raw_len) < 8:
                return None
            header_len = struct.unpack("<Q", raw_len)[0]
            header = (
                json.loads(fh.read(header_len).decode("utf-8"))
                if 0 < header_len <= 16_777_216
                else {}
            )
            fh.seek(0)
            digest = hashlib.file_digest(fh, "sha256").hexdigest()[:8]
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    meta = header.get("__metadata__") if isinstance(header, dict) else None
    ch = meta.get("channels") if isinstance(meta, dict) else None
    blk = meta.get("blocks") if isinstance(meta, dict) else None
    if ch and blk:
        return f"{ch}ch×{blk} · {digest}"
    return digest


_BACKEND_LABELS = {"vulkan": "Vulkan", "burn/wgpu": "burn/wgpu", "burn/cpu": "burn/cpu"}


def alphazero_runtime(game_type="ultimate"):
    """What actually runs the AlphaZero network on this machine.

    Returns the native worker's ready-banner facts ({'backend', 'device',
    'coopmat', 'channels', 'blocks'}) when `sba_debug` + the Ultimate
    checkpoint serve it, or None when the native runtime is unavailable
    (D72/D94: there is no Python/torch runtime fallback). Cached per
    exe/weights signature by the probe.
    """
    if game_type == "normal":
        return None
    weights = rustinfer.safetensors_path("ultimate", root=ROOT)
    exe = rustinfer.find_exe(root=ROOT)
    if exe is None or not os.path.isfile(weights):
        return None
    return rustinfer.runtime_info(weights, exe=exe)


def alphazero_engine_label(game_type="ultimate"):
    """One-line identity of the engine that runs AlphaZero's network, e.g.
    'Vulkan · AMD Radeon RX 7900 XTX · fp16 CoopMat' or 'burn/wgpu'.
    None when AlphaZero is unavailable."""
    info = alphazero_runtime(game_type)
    if info is None:
        return None
    backend = _BACKEND_LABELS.get(info.get("backend"), info.get("backend") or "native")
    parts = [backend]
    if info.get("device"):
        parts.append(info["device"])
    if info.get("coopmat"):
        parts.append("fp16 CoopMat")
    return " · ".join(parts)


def alphazero_benchmark(sims=800):
    """Measure the native AlphaZero worker on this GPU (median ms per priors
    round trip and per fresh search at `sims`). See rustinfer.benchmark."""
    weights = rustinfer.safetensors_path("ultimate", root=ROOT)
    return rustinfer.benchmark(weights, sims=sims)


def aznet_flops_per_sample(channels=128, blocks=5):
    """Analytic FLOPs of one 9x9 AzNet forward (one multiply-add = 2 FLOPs):
    4->ch conv_in, `blocks` x two ch->ch 3x3 convs, two ch->8 1x1 heads, and
    the three linear layers (648->81, 648->64, 64->1)."""
    ch = int(channels)
    flops = 81 * 2 * 4 * ch * 9  # conv_in (3x3, 4 -> ch)
    flops += 2 * int(blocks) * 81 * 2 * ch * ch * 9  # backbone 3x3 convs
    flops += 2 * 81 * 2 * ch * 8  # pol_conv + val_conv (1x1, ch -> 8)
    flops += 2 * 81 * 648  # pol_fc
    flops += 2 * 64 * 648  # val_fc1
    flops += 2 * 64  # val_fc2
    return flops


def aznet_param_count(channels=128, blocks=5):
    """Parameter count (weights + biases; BatchNorm is folded away) of AzNet."""
    ch = int(channels)
    n = 4 * ch * 9 + ch  # conv_in
    n += 2 * int(blocks) * (ch * ch * 9 + ch)  # two 3x3 convs per block
    n += 2 * (8 * ch + 8)  # pol_conv + val_conv (1x1, ch -> 8)
    n += (81 * 648 + 81) + (64 * 648 + 64) + (64 + 1)  # pol_fc, val_fc1, val_fc2
    return n


def alphazero_telemetry(sims=800, batches=(1, 16, 64, 256), profile_batch=256):
    """Live profile of the native engine for the Engine Lab page.

    Measures the forward (median ms per batch + GPU-timestamp per-op breakdown
    at `profile_batch`), then times priors and a fresh `sims`-search. Returns
    None when no native worker serves AlphaZero here.
    """
    info = alphazero_runtime("ultimate")
    if info is None:
        return None
    weights = rustinfer.safetensors_path("ultimate", root=ROOT)
    prof = rustinfer.profile(weights, batches=batches, profile_batch=profile_batch)
    bench = rustinfer.benchmark(weights, sims=sims)
    ch = info.get("channels") or 128
    blk = info.get("blocks") or 5
    flops = aznet_flops_per_sample(ch, blk)
    rows = []
    for item in prof:
        ms = item["ms"]
        rows.append(
            {
                "batch": item["batch"],
                "ms": ms,
                "tflops": (flops * item["batch"]) / (ms * 1e-3) / 1e12 if ms > 0 else 0.0,
                "ops": item["ops"],
            }
        )
    search_ms = bench["search_ms"]
    return {
        "engine": alphazero_engine_label("ultimate"),
        "info": info,
        "channels": int(ch),
        "blocks": int(blk),
        "params": aznet_param_count(ch, blk),
        "flops_per_sample": flops,
        "batches": rows,
        "priors_ms": bench["priors_ms"],
        "search_ms": search_ms,
        "sims": bench["sims"],
        "sims_per_sec": (bench["sims"] / (search_ms / 1e3)) if search_ms > 0 else 0.0,
    }


def side_label(kind):
    if kind == "Human":
        return t("Human (You)", "玩家 (你)")
    return t(f"Computer ({kind})", f"電腦 ({kind})")


# Assistant move reasons: code -> bilingual label. Codes come from
# ai.reason_for_move; both UIs translate via this map so ai.py stays
# language-free.
REASON_TEXT = {
    "Win": ("Win", "致勝"),
    "Block": ("Block", "阻擋"),
    "Fork": ("Fork", "雙威脅"),
    "Center": ("Center", "中心"),
    "Corner": ("Corner", "角落"),
    "Search": ("Search", "分析"),
    "Positional": ("Positional", "位置"),
}


# ============================================================
# Self-test
# ============================================================


def _flag_arg(name, args, default=None):
    """Return the string following --name, or default when absent."""
    if name not in args:
        return default
    i = args.index(name)
    if i + 1 < len(args):
        return args[i + 1]
    return default


def _flag_value(name, default, args):
    """Return the integer following --name, or default.

    A non-integer value is a user error, not something to paper over: the
    old fallback silently ran `--games 20` for `--games abc`, so a benchmark
    conclusion could rest on a sample size the user never asked for.
    """
    raw = _flag_arg(name, args)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        flag = name if name.startswith("--") else f"--{name}"
        print("invalid value for %s: %r" % (flag, raw), file=sys.stderr)
        raise SystemExit(2) from None


BENCH_AI_NAMES = (
    "Random",
    "Basic",
    "Minimax",
    "Minimax Pro",
    "MCTS",
    "MCTS+RAVE",
    "MCTS+GRAVE",
    "MCTS+Hybrid",
    "MCTS+MCPS",
    "UBFM",
    "Descent",
    "Flat MCTS",
    "Solver",
    "AlphaZero",
)


def _play_match(x_ai, o_ai, game_type, iterations, depth):
    game = NormalGame() if game_type == "normal" else RustUltimateGame()
    guard = 0
    while not game.is_over() and guard < 1000:
        ai = x_ai if game.current == X else o_ai
        apply_move(game, get_ai_move(game, ai, iterations, depth))
        guard += 1
    return game.result()


def bench(
    games=20,
    iterations=1600,
    game_type="ultimate",
    seed=12345,
    ai_a=None,
    ai_b=None,
    depth=4,
    on_progress=None,
    quiet=False,
):
    """Head-to-head score comparison: win = 1, draw = 0.5.

    ``A score%`` = (A wins + draws/2) / games, so draws are not ignored like a
    plain win rate would. Useful for ranking engines that mostly draw.
    / 對戰得分比較：勝 = 1、和 = 0.5。``A score%`` =（勝場 + 和局/2）/ 總局數，
    和局不會被當作無效樣本，適合比較「多半和棋」的引擎強度。

    ``on_progress(dict)`` fires after every game with the running score
    (a, b, game, total, aw, dw, bw, pct). ``game`` is the cumulative game
    number across all matchups and ``total`` is games x matchups, so a
    progress bar advances monotonically; the plain CLI ignores it.
    """
    random.seed(seed)
    if (ai_a is None) != (ai_b is None):
        print("--ai-a and --ai-b must be given together", file=sys.stderr)
        return 2
    if games < 1:
        print("--games must be at least 1", file=sys.stderr)
        return 2
    if ai_a is not None:
        for name in (ai_a, ai_b):
            if name not in BENCH_AI_NAMES:
                print(
                    f"Unknown AI: {name!r}. Choose from: {', '.join(BENCH_AI_NAMES)}",
                    file=sys.stderr,
                )
                return 2
            if game_type == "normal" and name in _NORMAL_EXCLUDED:
                print(
                    f"{name!r} has no Normal backend — pick Minimax/Minimax Pro/MCTS/Solver/"
                    "Basic/Random, or omit --normal for Ultimate",
                    file=sys.stderr,
                )
                return 2
        matchups = [(ai_a, ai_b)]
    elif game_type == "normal":
        matchups = [("Minimax Pro", "Minimax"), ("Minimax Pro", "Solver")]
    else:
        matchups = [("MCTS", "MCTS+RAVE"), ("MCTS", "MCTS+GRAVE"), ("MCTS+RAVE", "MCTS+GRAVE")]
    if len(matchups) == 1:
        a, b = matchups[0]
        title = (
            f"Benchmark — {a} vs {b} · {game_type} · {games} games · "
            f"{iterations} sims/move · depth {depth}"
        )
    else:
        title = f"MCTS family benchmark — {game_type} · {games} games/pair · {iterations} sims/move"
    header = ("A", "B", "A wins", "draws", "B wins", "A score%")
    rows = []
    total_games = games * len(matchups)
    played = 0
    progress_ctx = None
    progress_task = None
    if not quiet and on_progress is None:
        try:
            from ui import cli_output

            if cli_output.have_rich():
                from rich.progress import (
                    BarColumn,
                    MofNCompleteColumn,
                    Progress,
                    SpinnerColumn,
                    TextColumn,
                    TimeElapsedColumn,
                    TimeRemainingColumn,
                )

                progress_ctx = Progress(
                    SpinnerColumn(),
                    TextColumn("[bold]{task.description}"),
                    BarColumn(bar_width=24),
                    MofNCompleteColumn(),
                    TextColumn("{task.fields[live]}"),
                    TimeElapsedColumn(),
                    TimeRemainingColumn(),
                    console=cli_output.console(),
                    transient=True,
                )
        except ImportError:
            progress_ctx = None

    def _run_matchups():
        nonlocal played
        for a, b in matchups:
            aw = dw = bw = 0
            for k in range(games):
                a_first = k % 2 == 0  # alternate who moves first per game
                x_ai, o_ai = (a, b) if a_first else (b, a)
                r = _play_match(x_ai, o_ai, game_type, iterations, depth)
                if (r == X and a_first) or (r == O and not a_first):
                    aw += 1
                elif r == "D":
                    dw += 1
                elif (r == O and a_first) or (r == X and not a_first):
                    bw += 1
                else:
                    raise RuntimeError(f"Match aborted without terminal result: {r!r}")
                played += 1
                live_pct = 100.0 * (aw + 0.5 * dw) / (k + 1)
                if progress_ctx is not None and progress_task is not None:
                    progress_ctx.update(
                        progress_task,
                        advance=1,
                        description=f"{a} vs {b}",
                        live=f"[cyan]{aw}W-{dw}D-{bw}L ({live_pct:.1f}%)[/cyan]",
                    )
                if on_progress:
                    on_progress(
                        {
                            "a": a,
                            "b": b,
                            "game": played,
                            "total": total_games,
                            "aw": aw,
                            "dw": dw,
                            "bw": bw,
                            "pct": live_pct,
                        }
                    )
            pct = 100.0 * (aw + 0.5 * dw) / games
            pct_cell = (
                f"{pct:.1f}%",
                "bold green" if pct > 55 else ("bold red" if pct < 45 else "bold"),
            )
            rows.append([a, b, str(aw), str(dw), str(bw), pct_cell])

    if progress_ctx is not None:
        with progress_ctx:
            first_a, first_b = matchups[0]
            progress_task = progress_ctx.add_task(
                f"{first_a} vs {first_b}", total=total_games, live=""
            )
            _run_matchups()
    else:
        _run_matchups()
    try:
        from ui import cli_output

        con = cli_output.console()
        table = cli_output.bench_table(title, header, rows)
    except ImportError:
        con, table = None, None
    if quiet:
        return 0  # the TUI consumes on_progress instead
    if table is not None and con is not None:
        con.print(table)
    else:
        print(title)
        print(f"{'A':<14}{'B':<14}{'A wins':>7}{'draws':>6}{'B wins':>7}{'A score%':>9}")
        print("-" * 57)
        for a, b, aw, dw, bw, pct_cell in rows:
            print(
                f"{a:<14}{b:<14}{int(aw):7d}{int(dw):6d}{int(bw):7d}{float(pct_cell[0][:-1]):8.1f}%"
            )
    return 0


def _build_tables():
    """--build-tables: persist the solved Normal tablebase to
    data/tt_normal.bin (idempotent; ships tracked so no rebuild needed)."""
    import hashlib
    from engines import ai

    path, stats = ai.write_tablebase_file()
    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    empty = {0: "draw (theoretical result)", 1: "X win", -1: "O loss"}
    try:
        from ui import cli_output

        con = cli_output.console()
    except ImportError:
        con = None
    if con is not None:
        from rich import box
        from rich.table import Table

        t = Table(
            title="Normal tablebase — data/tt_normal.bin",
            box=box.SIMPLE_HEAVY,
            title_justify="left",
            pad_edge=False,
        )
        t.add_column("field", justify="left")
        t.add_column("value", justify="left")
        t.add_row("file", str(path))
        t.add_row("size", f"{stats['bytes']} bytes")
        t.add_row("reachable", f"{stats['reachable']} positions ({stats['terminal']} terminal)")
        t.add_row("empty board", empty.get(stats["empty_board"], "?"))
        t.add_row("sha256", digest)
        con.print(t)
    else:
        print(f"tablebase -> {path}")
        print(
            f"  {stats['bytes']} bytes, {stats['reachable']} reachable "
            f"positions ({stats['terminal']} terminal)"
        )
        print(f"  empty board: {empty.get(stats['empty_board'], '?')}")
        print(f"  sha256  {digest}")
    return 0


def main(argv=None):
    """Unified CLI entry: every command starts here.

    argv defaults to sys.argv[1:]; the root sba.py shim forwards its own
    argv, so `python sba.py ...` and `python src/session/SBA.py ...` are the same
    surface: --tui / --bench / --build-tables / --self-test /
    --train-az, default = the PySide6 desktop app.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    _configure_logging("--debug" in args)
    if "--build-tables" in args:
        return _build_tables()
    if "--self-test" in args:
        try:
            import pytest
        except ImportError:
            print(
                "pytest is required for --self-test:  python -m pip install pytest",
                file=sys.stderr,
            )
            return 1
        # this file lives in src/session/: three dirnames up to the
        # repo root, where tests/ lives
        tests = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "tests",
        )
        sys.exit(pytest.main(["-q", tests]))
    if "--train-az" in args:
        exe = rustinfer.find_exe(name="sba_train", root=ROOT)
        if exe is None:
            print(
                "Native Rust Vulkan trainer (sba_train) is not built.\n"
                "Build it with: cargo build --release -p sba-core --bin sba_train",
                file=sys.stderr,
            )
            sys.exit(2)
        forwarded = [a for a in args if a != "--train-az"]
        sys.exit(subprocess.run([exe, *forwarded], cwd=ROOT).returncode)
    if "--eval-az" in args:
        print(
            "--eval-az was retired with the Python/PyTorch stack.\n"
            "Evaluate AlphaZero with: python sba.py --bench --ai-a AlphaZero --ai-b MCTS --games 30 --iters 200",
            file=sys.stderr,
        )
        sys.exit(2)
    if "--tui" in args:
        exe = rustinfer.find_exe(name="sba_tui", root=ROOT)
        if exe is None:
            print(
                "Native Rust TUI (sba_tui) is not built.\n"
                "Build it with: python dev.py build  (or: cargo build --release -p sba-tui)",
                file=sys.stderr,
            )
            sys.exit(2)
        forwarded = [a for a in args if a != "--tui"]
        sys.exit(subprocess.run([exe, *forwarded], cwd=ROOT).returncode)
    if "--bench" in args:
        game_type = "normal" if "--normal" in args else "ultimate"
        # Ultimate needs both libraries before the first position exists. On
        # Normal only Random-vs-Random survives a bare checkout (D97: Basic and
        # the tablebase live in sba_engine too), and a missing engine there
        # surfaces as the usual clear RuntimeError on the first move.
        if game_type == "ultimate" and (not rustbridge.available() or not native.available()):
            print(native_report()["text"], file=sys.stderr)
            sys.exit(2)
        sys.exit(
            bench(
                games=_flag_value("--games", 20, args),
                iterations=_flag_value("--iters", 1600, args),
                game_type=game_type,
                ai_a=_flag_arg("--ai-a", args),
                ai_b=_flag_arg("--ai-b", args),
                depth=_flag_value("--depth", 4, args),
                seed=_flag_value("--seed", 12345, args),
            )
        )
    # When session/SBA.py is the entry script it is '__main__'; register it
    # under the canonical package name so ui/qtui.py reuses this
    # module instead of importing a second copy.
    sys.modules.setdefault("session.SBA", sys.modules["__main__"])
    # Default entry (also explicit via --qt): PySide6 desktop app.
    try:
        from ui import qtui
    except ImportError as exc:
        print(exc)
        sys.exit(1)

    qtui.main(args)


if __name__ == "__main__":
    main()
