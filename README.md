# SBA - Basically Awful (Qt + TUI)

[![CI](https://github.com/TofuShawn/SBA/actions/workflows/ci.yml/badge.svg)](https://github.com/TofuShawn/SBA/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/tag/TofuShawn/SBA?label=release)](https://github.com/TofuShawn/SBA/releases)

English | [繁體中文](README.zh-Hant.md)

**SBA** (*"SBA, Basically Awful"*) is a Tic Tac Toe and Ultimate Tic Tac Toe
application with a PySide6 **desktop app** (default) and a Textual **terminal
app**, styled after the Arknights: Endfield industrial console theme, with
an IKB (white × Klein blue) skin beside it. Ships with **8 selectable AI
opponents** (engine hot paths sunk into C — see Native C engine), an AI
analysis panel, and three play modes.

> The name is a joke. The game is actually (mostly) fine.

---

## Features

- **Two game types**: classic 3x3 Tic Tac Toe and 9x9 Ultimate Tic Tac Toe
- **Three modes**: Player vs Player, Player vs Computer, Computer vs Computer
- **8 selectable AI engines**:
  - `Random` — random legal move
  - `Basic` — win if possible, block, prefer center/corners
  - `Minimax` — classic alpha-beta search (perfect on Normal, depth-limited on Ultimate)
  - `Minimax Pro` — negamax + transposition table + iterative deepening
  - `MCTS` — Monte Carlo Tree Search with UCT (strength adjustable)
  - `MCTS+GRAVE` — Generalized RAVE (Cazenave 2015): shares stats through reference nodes, lower memory
  - ~~`MCTS+RAVE`~~ — hidden in the menu (superseded by MCTS+GRAVE; engine kept for tests and `--bench`)
  - ~~`Flat MCTS`~~ — hidden in the menu (research baseline: root-level playouts, no tree)
  - `Solver` — perfect Normal play from the persisted tablebase (`data/tt_normal.bin`, rebuilt by `--build-tables`); MCTS fallback on Ultimate
  - `AlphaZero` — neural-guided MCTS (Ultimate only)
- **AI Assistant panel**: analyses the position, shows the best 3-5 moves,
  win rates and a one-line reason (win/block/fork/center/corner/positional);
  clickable highlights on the board; optional **policy heat map** (AZ policy
  tinted over empty cells, needs a trained model)
- **Adjustable AI strength**: MCTS iterations (200-30000) and Minimax depth (2-6)
- **Engine optimizations** (toggleable in `config.toml`): opening book, micro
  endgame table, heuristic rollout, pattern rollout variant (off by default),
  tree reuse, dynamic UCT, killer/LMR/aspiration/eval root ordering, D4
  symmetry, multithreaded MCTS
- **CvC controls**: speed (0.1-2.0s), auto-play, manual "next move"
- **First-player choice**: human (X) or computer first in PvC
- **Arknights: Endfield field-console theme**: signal yellow × charcoal,
  deck labels, targeting brackets, stamp placement and win-line animation
  ("reduce motion" available)
- **Two desktop skins, switched live**: the Endfield console theme and
  **IKB** (white paper, black ink, Klein-blue elements, X in washed blue, O in
  yellow) — picked on the Settings page, applied to the open window at
  once and saved to `config.toml` (`[session] theme`)
- **Draw masks**: a full drawn Ultimate chunk shows a grey mask with a hash
  / 3×3 grid (`#`) badge, like the X/O win masks; any number of chunks can
  stay revealed at once, with an `R` key / `Reveal all` button to open or
  mask them all
- **Settings page**: every engine switch graphical, saved back to `config.toml`
- **Win-rate chart**: scrub by x column, turning-point value chips, largest-swing
  badge, a ✕/○ move-side band and three slope-colour modes
- **History card**: click any move to replay that position; the Replay / Re-move
  toggle decides whether a rewound AI turn replays the recorded move or re-searches
- **Desktop keyboard shortcuts (TUI parity)**: `b` revert, `p` pause/resume
  (CvC), `[`/`]` step through history, `Home`/`End` jump to first/latest,
  `1`-`9` move the cursor onto a best move and highlight it until the next
  position change, the arrow keys / `WASD` move the board cursor over every
  grid cell (legal cells get a solid yellow frame, refused cells a dashed
  muted frame; `Space` explains a refusal in the status line), `Space` plays
  the cursor cell (after a rewind it sits on the next recorded move), `R`
  reveals or masks every sealed chunk, `?` (or the button under the chart)
  toggles the full key panel, and `Esc` returns to the menu
- **Headless pytest suite** (rules, engines, UI smoke, ABI contracts; size via
  `pytest tests --collect-only -q`)

---

## Requirements

- Python **3.12** — the version CI builds and tests with (the training extras
  `numpy>=2.5.5` require `>=3.12`).
- Runtime deps (`requirements.txt`): `pyside6-essentials>=6.12,<7` (desktop —
  no `pyside6-addons`/QtWebEngine; the win-rate chart is self-drawn),
  `textual>=8.2.8,<9` (terminal), `rich>=15,<16`.
- Training / evaluation extras (`requirements-train.txt`): `numpy>=2.5.5,<3`,
  `safetensors>=0.8.0,<2` (AlphaZero weights / self-play record format).

```bash
pip install -r requirements.txt
# only to train / evaluate AlphaZero or load self-play records:
pip install -r requirements-train.txt
```

The native C engine core builds via `python src/tools/build.py` into
`bin/sba_engine.dll` (Windows) or `bin/sba_engine.so` (anywhere else) — local
gcc, or a WSL mingw cross-compile for a Windows artifact; CI builds it
automatically. `bin/` holds nothing but build outputs and is gitignored
wholesale, so the artifact never lands beside the sources. The artifact is
named after the build host, and `dlopen`/`LoadLibrary` only care that it is a
shared object. Without it only Random and Basic work: every other engine needs
the native backend (since D65).

**Optional — AlphaZero**: playing Ultimate AlphaZero and viewing UI policy
priors run **without `torch`** via the Rust `sba_debug serve` worker (native
Vulkan enabled by default, D76–D79) as long as
`models/az_ultimate.safetensors` is present (training writes a single
`.safetensors` file — D74). Prebuilt Windows/Linux release packages already
bundle `bin/sba_debug[.exe]` (requires a Vulkan-capable driver); when building
from source, run `cargo build --release -p sba-core --bin sba_debug` (add
`--no-default-features --features cpu` on GPU-less hosts). `torch` is only
needed to **train or evaluate** (`--train-az` / `--eval-az`) — runtime play and
priors never import it (D94: the Python inference fallback retired); training
also needs the training extras (`numpy`, `safetensors`) from
`requirements-train.txt`:

```bash
pip install -r requirements-train.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Trained AlphaZero weights are distributed via GitHub Releases. For AMD GPU
training on Windows (TheRock wheels or WSL2), see
[`docs/rocm-wsl2.md`](docs/rocm-wsl2.md). Training methodology and
performance analysis: [`docs/AlphaZero_UTTT_Technical_Report.html`](docs/AlphaZero_UTTT_Technical_Report.html).

New to the codebase? Follow the Architecture map's reading route (1 → 5)
below; a from-zero tutorial lives at
[`docs/tutorial-zh.md`](docs/tutorial-zh.md) (Simplified) /
[`docs/tutorial-zh-Hant.md`](docs/tutorial-zh-Hant.md) (Traditional).

Working on the repo? `python dev.py` is the task runner (build / test /
test-rust / lint / format / clippy / clippy-core / cgate / self-test); the branch model and prerequisites live in
[`docs/development.md`](docs/development.md), and PR/licensing guidelines are
in [`CONTRIBUTING.md`](CONTRIBUTING.md).

---

## Usage

### 1. Desktop app (default)

```bash
# Unified entry: every command starts at the root shim
python sba.py

# equivalent module paths (kept for compatibility)
python src/session/SBA.py
python src/session/SBA.py --qt
```

The desktop app uses the Endfield industrial console theme
(`static/endfield.qss` + custom board painting) or the IKB skin
(`static/ikb.qss`); the menu page opens the Settings deck for the theme
and the engine switches.

### 2. Terminal UI (TUI)

```bash
python sba.py --tui                 # Python Textual TUI
cargo run --release -p sba-tui      # Native Rust TUI (src/sba-tui, in-process sba-engine)
```

Both terminal front ends share `config.toml`, the same engines, and the same
HUD/board layout (the native Rust TUI has zero Python overhead and auto-switches
to ASCII borders on legacy Windows `conhost.exe`); good for SSH / headless boxes.

CLI flags (identical for `python sba.py` and `python src/session/SBA.py`):

| Flag | Description |
| --- | --- |
| `--qt` | Start the PySide6 desktop app (default) |
| `--tui` | Start the Textual terminal app instead |
| `--debug` | Verbose backend logging |
| `--self-test` | Run headless tests and exit |
| `--bench [--ai-a A] [--ai-b B] [--games N] [--iters N] [--depth N] [--normal]` | Win-rate benchmark (default: MCTS family round-robin) |
| `--build-tables` | Rebuild `data/tt_normal.bin` — the persisted perfect-play table for Normal mode (all 5,478 reachable positions) |
| `--train-az` | Alias for `src/az/alphazero.py train` |
| `--eval-az` | Alias for `src/az/alphazero.py eval` |
| `--bench-tui` | Interactive benchmark dashboard (pick engines, live per-game scores) |
| `--train-tui` | Interactive training dashboard (progress, loss/win-rate sparklines, milestone log) |

### 3. Self-test

```bash
python sba.py --self-test
# Windows: start.bat --self-test (local launcher, not tracked in git)
```

Runs the pytest suite covering rules, AI sanity, termination, and AlphaZero
smoke tests (needs `pip install -r requirements-train.txt -r
requirements-dev.txt`: pytest is a dev tool, not a runtime dependency).

### 3b. MCTS benchmark

```bash
# default: MCTS vs MCTS+RAVE vs MCTS+GRAVE round-robin on Ultimate
python sba.py --bench
# pick your own matchup
python sba.py --bench --ai-a MCTS --ai-b MCTS+GRAVE --games 40 --iters 400
python sba.py --bench --ai-a Minimax --ai-b MCTS+GRAVE --depth 4
# smaller / faster, or Normal board
python sba.py --bench --games 10 --iters 200 --normal
```

Available engines for `--ai-a`/`--ai-b`: Random, Basic, Minimax, Minimax Pro,
MCTS, MCTS+RAVE, MCTS+GRAVE, Flat MCTS, Solver, AlphaZero. The first player
alternates per game; per-match scores (win = 1, draw = 0.5) are printed.

### 4. Train / evaluate AlphaZero

```bash
# train a neural net for Ultimate (Normal is solved and not supported)
python sba.py --train-az --games 400 --sims 80
# or via the module directly
python src/az/alphazero.py train --games 400 --sims 80

# evaluate a trained model vs MCTS
python sba.py --eval-az --games 30 --sims 200
```

Training extras: `--ckpt-every 25` (checkpoint every N games),
`--dirichlet-eps 0.25` (root exploration noise, 0 disables), `--lr 1e-3`
(linear annealing to 1/5), `--workers 8` (self-play game threads inside
`sba_selfplay`), `--selfplay-engine auto|rust` (native `sba_selfplay` only —
D74/D94: the Python mp.Pool self-play path retired), `--selfplay-procs N`
(K exe processes splitting the
games), `--csv` (training-curve CSV — one row per game: loss / LR / temp /
eval result / checkpoint; defaults to `<model>.csv`; new runs overwrite,
resume appends), `--channels 128`, `--blocks 5`. Self-play temp anneals
linearly from 1.0 to 0.05 — late games play near-strongest moves.

## Configuration

All engine switches and parameters live in **`config.toml`** (repo root):
MCTS rollout heuristic, pattern rollout variant, tree reuse, dynamic UCT,
opening book, micro tablebase, LMR/killer/aspiration/eval root ordering, D4
symmetry, multithreaded MCTS, UCT/RAVE constants, and session defaults
(`mcts_budget`, `minimax_depth`, `theme`). Missing keys fall back to code
defaults. `$SBA_CONFIG`
points every entry at another file to override; because that file is both
read and written, the override must live **inside this repo or the system
temp directory** (the same path guard covers config saves).

---

## Architecture map

```
      UI LAYER (pick one — three front ends, shared native backend)
  +--------------------+  +--------------------+  +--------------------+
  | src/ui/qtui.py [5a]|  | src/ui/tui.py [5b] |  | src/sba-tui/  [5c] |
  | PySide6 desktop    |  | Textual terminal   |  | Native Rust TUI    |
  +---------+----------+  +---------+----------+  +---------+----------+
            |                       |
            +-------------+---------+
                          |
      GLUE LAYER          v
  +------------------------------------------------------+
  | src/session/SBA.py  [4]                              |
  | CLI entry · session state · bilingual strings        |
  | --tui / --bench-tui / --train-tui / --train-az       |
  +---------------------------+--------------------------+
                              |
      ENGINE LAYER            v
  +------------------------------------------------------+
  | src/engines/ai.py  [2]  facade (D47): get_ai_move    |
  |   dispatch, the AlphaZero bridge, cache reset        |
  |   engine modules (the native C engine IS the search  |
  |   backend — the python trees retired):               |
  |   src/config.py            ROOT, config.toml, guard  |
  |   src/engines/native.py    JSON boundary (the DLL)   |
  |   books / tablebase / analysis live inside the       |
  |   sba_engine cdylib (D97) — one boundary, one owner   |
  +---------+--------------------------------------------+
            |
            |  rustinfer (native play/priors; torch-free, D94)
            v
  +------------------------------------------------------+
  | src/az/alphazero.py  [3]                             |
  | neural-guided MCTS: AZNet policy+value heads,        |
  | self-play workers, replay buffer, LR/temp annealing  |
  | Ultimate only (D4)                                   |
  +---------------------------+--------------------------+
                              |
      RULES LAYER             v
  +------------------------------------------------------+
  | src/core/game.py  [1]                                |
  | NormalGame (3x3 rules & shared board helpers)        |
  | Ultimate rules live in Rust: src/az/rustbridge.py  |
  | (RustUltimateGame — D65 retired Python Ultimate)   |
  +------------------------------------------------------+

  SIDE CAR (no layer — loads in from the side)
    config.toml -------------- > src/config.py  every engine switch + session defaults (D11)
    src/engines/*.c + dll --- > src/engines/native.py   native engine (D25-D30, D37, D97):
                                              full MCTS tree, rollouts, the minimax family,
                                              Basic/books and the Normal tablebase live in
                                              bin/sba_engine.dll (Rust cdylib linking the C
                                              kernels; built via src/tools/build.py)
    src/sba-core (Rust) --- > src/az/rustselfplay.py  self-play exe (D55-D59): stage-2 wave search +
                                              batched burn inference and stage-1 C MCTS (`--mode
                                              pure-mcts`), safetensors records; links
                                              src/engines/*.c statically (`c_engines.rs`)
                            > src/az/rustinfer.py     persistent `sba_debug serve` bridge:
                                              torch-free play & UI priors over .safetensors
    src/sba-game (Rust) --- > src/az/rustbridge.py  state layer (D48):
                                              clone/apply/legal/result on packed
                                              bitboards in bin/sba_game.dll|so
    static/ (qss·fonts·bg) --- > src/ui/qtui.py  stylesheets, bundled OFL fonts, backdrops
    tests/ -------------------                headless pytest: rules, AI sanity,
                                              C engine, AZ recipe, Rust parity,
                                              golden vectors
```

Reading-route highlights:

- **[1] `src/core/game.py` & `src/az/rustbridge.py`** — Normal 3×3 rules live
  in `game.py` (`NormalGame`), while Ultimate 9×9 rules live in the Rust state
  layer `rustbridge.py` (`RustUltimateGame`, backed by `src/sba-game/`;
  pure-Python `UltimateGame` / `BitUltimateGame` retired in D65). Start with
  the "played cell routes the opponent into that macro" rule.
- **[2] `src/engines/ai.py` (facade)** — everything below the facade is the
  `sba_engine` cdylib, reached through `engines/native.py` (JSON in/JSON out):
  move dispatch, the C search kernels, Basic/books and the Normal tablebase
  all live in `src/sba-engine/` (D97). Skim the order
  `get_ai_move` → `native.move` (engine.rs dispatch) → `analyze_position`.
- **[3] `src/az/alphazero.py`** — if you read one function, read
  `self_play_game()`; the D75 recipe overhaul and `s1v4` equal-budget wins
  (70.0% at 800v800, 63.3% at 1600v1600 vs C MCTS) are documented in
  `docs/AlphaZero_UTTT_Technical_Report.html`.
- **[4] `src/session/SBA.py`** — the overview map; read last.
- **[5] UI** — both front ends share [1]–[4]; `src/ui/qtui.py`'s
  `BoardWidget` self-painting is the most complex single point — grab
  `MenuPage` / `GamePage` first.
- Decision log with the full "why" per entry:
  [`docs/decisions.md`](docs/decisions.md)

---

## Ultimate Tic Tac Toe rules

- The big board is a 3x3 grid of 3x3 micro boards.
- Playing in micro-cell `(r, c)` forces the opponent's next move into
  macro-cell `(r, c)`.
- If that macro cell is won or full, the player may play any open macro cell.
- Winning a micro board claims that macro cell; a full micro board with no
  winner is a neutral draw.
- Win the game by claiming 3 macro cells in a line; otherwise a full board
  is a draw.

---

## Native C engine

All engine hot paths run in C since D25–D51 (`python src/tools/build.py`
builds `bin/sba_engine.dll` on Windows, `bin/sba_engine.so` elsewhere;
WSL mingw cross-compile or any local gcc; CI builds it automatically) and the
game state runs in Rust since D48/D50 (`bin/sba_game.dll`, cargo; since
D65 this is the only Ultimate implementation — build it or Ultimate mode will
not run). Measured on this machine:

| Metric | Python | C (1 thread) | C (threads, D30) |
|---|---|---|---|
| MCTS rollout (per playout) | 0.51 ms | 0.029 ms (17.7x) | — |
| MCTS 800 sims (full search, symmetry on) | ~530 ms | 12.9 ms (41x) | 3.4 ms @ 8T (3.6x wall) |
| MCTS 3200 sims | — | 51.2 ms | 9.2 ms @ 8T (5.8x wall) |
| Heuristic rollout (AZ leaf value) | 0.47 ms | 0.028 ms (16.9x) | — |

| Rust state layer (D52) | vs Python game |
|---|---|
| playout loop (state ops) | 2.14x |
| fullgame (legal + encode + clone per ply) | 1.64x |
| AZ self-play stage-1 (C-tree dominated) | ~parity (1.04x) |

| Rust self-play core (D57) | vs Python mp.Pool path |
|---|---|
| end-to-end self-play @800 sims, 8 threads | 6.1 vs 23.7 pos/s (0.26x — Phase A ≥4x bar NOT met) |

Phase A parity records (D57): the Python wave search is ported 1:1 into
`search.rs`; layer-3 parity 200/200 top-1 (100%) / KL 0.0000 — byte-equal
visit vectors on all 200 positions; batch fill 0.894 (~229 rows per
dispatch). The remaining throughput gap is backend-bound: the burn/cubecl
forward costs ~37 ms per 229-row batch on RDNA3 Vulkan vs torch/ROCm-HIP's
2.84 ms per 256-row batch (≈13x kernel gap), so even a multi-queue pipeline
caps at ≈1.4x on this hardware (details in docs/decisions.md D57). The one-off
A/B harnesses (`bench_selfplay.py`, `parity_search.py`) retired with D94; the
Python wave-search reference lives on as frozen golden vectors (`tests/golden/`)
— the parity anchor survives the retirement of the Python implementation. On RX 7900 XTX the native Vulkan backend (default since
D78; D76–D77) removes that `burn/wgpu` bottleneck: `batch-256` dropped to
`4.48 ms`, `search sims=800` to `16.13 ms`, and `sba_selfplay` (`16` games ×
`800` sims × `8` threads) improved from `106.25 s` to `14.61 s` (`7.27×`,
`8`-game probe `7.5 → 46.2 pos/s`). With `VK_KHR_cooperative_matrix` (D79) the
channels=128 3×3 convs run fp16×fp16→fp32 (fp32 fallback on devices without
it): `batch-256` `4.48 → 2.05 ms` (~`35.6 TFLOP/s` fp16), self-play `14.45 →
8.52 s` (`1.70×`; `12.5×` vs wgpu) with the seed-100 moves/results unchanged;
policy/value error vs torch rises from ~`1e-6` to ~`5e-4`/`1.7e-4` (softmax
~`3e-5`), and `SBA_VK_FP32_CONV=1` forces the fp32 kernels. The UI reports
what actually runs (D85): the menu eyebrow shows `NATIVE VULKAN NN` when the
probe says Vulkan, the model line reads `Vulkan · <device> · fp16 CoopMat`,
Settings → INFERENCE names the engine and has a **Measure NN speed** button
(live median priors round trip + fresh 800-sim search), and the post-move
line shows `AlphaZero · Vulkan · … · 800 sims · 0.02 s`. The menu's **Engine
Lab** page (`ui/qt_lab.py`, D86) goes further: it runs a live profile and draws
the per-dispatch GPU-timestamp breakdown (16 dispatches at batch 256, 10 backbone
convs ≈ 91%), achieved end-to-end TFLOP/s, per-batch latencies, sims/s, params /
FLOPs from analytic formulas, and the conv path (fp16×fp16→fp32 cooperative
matrix 16×16×16, subgroup 64).

AZ self-play runs ~7–9 s/game @80 sims (128ch/5blocks, 1 worker) — the loop
is NN-forward-bound, so state-layer gains are bounded by Amdahl.

Extras: tree reuse carries the warm subtree between moves on BOTH the C and
Python paths (the `tree_reuse` switch gates both ends, D53); settings page
toggles every switch (D28); pattern rollout variant kept off by default
(D26; re-validated 2026-11-15 on the current C trees — 85% vs 92.5%
vs-Basic, 3.9x rollout cost: still no gain).

---

## Benchmarks

n = 20; the 95% CI is roughly ±22% — for ranking only. Re-measured
2026-11-15 on the C engines (D51)

### All engines vs Basic (Ultimate, 20 games, MCTS@1600)

| Engine | W / D / L | Score |
|---|---|---|
| Solver\*@1600 | 20 / 0 / 0 | **100%** |
| MCTS+GRAVE@1600 | 20 / 0 / 0 | **100%** |
| MCTS@1600 | 20 / 0 / 0 | **100%** |
| Minimax (depth 4) | 19 / 1 / 0 | **97.5%** |
| MCTS+RAVE@1600 | 19 / 1 / 0 | **97.5%** |
| Flat MCTS@1600 | 18 / 2 / 0 | **95.0%** |
| Minimax Pro (depth 4) | 17 / 3 / 0 | 92.5% |
| Random | 1 / 2 / 17 | 10.0% |

\* On Ultimate, Solver is a plain MCTS fallback — it only truly solves Normal.

### All engines vs Basic (Normal, 20 games, MCTS@1600)

| Engine | W / D / L | Score |
|---|---|---|
| Flat MCTS@1600 | 8 / 10 / 2 | 65.0% |
| Minimax (depth 4) | 2 / 18 / 0 | 55.0% |
| Solver (exact) | 2 / 18 / 0 | 55.0% |
| Minimax Pro (depth 4) | 0 / 20 / 0 | 50.0% |
| MCTS@1600 | 0 / 20 / 0 | 50.0% |
| MCTS+GRAVE@1600 | 0 / 20 / 0 | 50.0% |
| MCTS+RAVE@1600 | 0 / 20 / 0 | 50.0% |
| Random | 0 / 1 / 19 | 2.5% |

### MCTS scales with budget (vs Minimax depth 4, Ultimate)

| Matchup (30 games) | Score |
|---|---|
| Minimax vs MCTS@800 | **48.3% (Minimax)** |
| Minimax vs MCTS@2000 | **23.3% (MCTS 76.7%)** |

At 800 sims the matchup is a coin flip; by 2000 MCTS wins ~77% — with the C
trees (D51) the crossover sits near 600–800 sims (D20).

### MCTS family round-robin (Ultimate, 20 games/pair, all engines@1600)

All three share one playout policy: the plain win/block heuristic kernel
(`c_rollout_pattern = false`).

| A vs B | W / D / L | Score |
|---|---|---|
| MCTS vs MCTS+RAVE | 13 / 3 / 4 | **72.5%** |
| MCTS vs MCTS+GRAVE | 17 / 1 / 2 | **87.5%** |
| MCTS+RAVE vs MCTS+GRAVE | 3 / 8 / 9 | 35.0% |

---

## Credits

- [Qt for Python (PySide6)](https://github.com/qtproject/pyside-pyside-setup) — the desktop UI framework
- [Textual](https://github.com/Textualize/textual) — the terminal UI framework
- [Rich](https://github.com/Textualize/rich) — CLI tables, progress bars and gauges
- [PyTorch](https://github.com/pytorch/pytorch) — neural networks for the AlphaZero trainer
- [NumPy](https://github.com/numpy/numpy) — tensor utilities in the AlphaZero trainer
- [safetensors](https://github.com/huggingface/safetensors) — the self-play record format, and the weight handoff to the Rust exe
- [burn + cubecl](https://github.com/tracel-ai/burn) — the pure-Rust inference engine behind burn/cpu/wgpu builds of the self-play exe (default builds use the native Vulkan engine below)
- and the Rust crates that keep the exe small: [ash](https://github.com/ash-rs/ash) (default native Vulkan compute backend), [clap](https://github.com/clap-rs/clap), [rand/rand_distr](https://github.com/rust-random/rand), [serde_json](https://github.com/serde-rs/json), [sha2](https://github.com/RustCrypto/hashes), [bytemuck](https://github.com/Lokathor/bytemuck)

### Algorithm sources

The engines reimplement these published methods:

- [AlphaZero](https://www.science.org/doi/10.1126/science.aar6404) — Silver et al., *Science* 2018: neural-guided MCTS with policy and value heads, trained by self-play
- [MCTS](https://link.springer.com/chapter/10.1007/978-3-540-75538-8_7) — Coulom 2006: Monte-Carlo tree search with efficient selectivity and backup operators
- [UCT](https://link.springer.com/chapter/10.1007/11871842_29) — Kocsis & Szepesvári 2006: the UCB1-based tree policy
- [RAVE](https://doi.org/10.1145/1273496.1273531) — Gelly & Silver 2007, ICML: all-moves-as-first statistics inside UCT
- [GRAVE](https://www.ijcai.org/proceedings/2015/0112.pdf) — Cazenave 2015, IJCAI 754–760: AMAF statistics shared through reference nodes
- [Alpha-beta pruning](https://doi.org/10.1016/0004-3702(75)90019-3) — Knuth & Moore 1975: the minimax search backbone

---

## License

Copyright (C) 2026 TofuShawn. The split below is also recorded in
[NOTICE](NOTICE); the legal texts themselves are the unmodified
publishers' versions: [LICENSE](LICENSE) (GPL-3.0),
[LICENSE.docs](LICENSE.docs) (CC BY-NC 4.0) and
[LICENSE.models](LICENSE.models) (Apache-2.0).

**Code** — `src/`, `tests/`, the C engines and both Rust crates, plus the
build and release scripts at the repository root (`dev.py`, `sba.py`,
`Cargo.toml`, `pyproject.toml`, `config.toml`, `.github/workflows/`) — is
released under the **GNU General Public License, version 3 or later
(GPL-3.0-or-later)** — see the [LICENSE](LICENSE) file.

**Documents & artwork — the authored works**: the technical report
(`docs/AlphaZero_UTTT_Technical_Report.html` and its released HTML/PDF
renditions, stylesheets included), the tutorials
(`docs/tutorial-zh*.md`), and the UI background SVGs
(`static/backgrounds/*.svg`) are licensed under **Creative Commons
Attribution-NonCommercial 4.0** ([CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/));
the full legal text ships in [LICENSE.docs](LICENSE.docs). Attribution:
TofuShawn, *SBA — Basically Awful*. Embedded components keep their own licenses: Noto Sans TC (SIL OFL 1.1 —
[docs/assets/fonts/OFL.txt](docs/assets/fonts/OFL.txt)), the highlight.js theme
(BSD-3-Clause), MathJax 3 (Apache-2.0, build-time SVG).

**Engineering records** — `docs/decisions.md` (the decision log),
`docs/development.md`, `docs/PROPOSAL.md`, `CONTRIBUTING.md`,
`docs/releases/*.md` and `docs/rocm-wsl2.md` — are technical records of a
GPL project and stay under **GPL-3.0-or-later** with the code.

**Trained model weights** — `.pt` and `.safetensors` weight files, if and
when they are published, are released under the **Apache License 2.0**; the
full text ships in [LICENSE.models](LICENSE.models). The weights are
licensed apart from the code: GPLv3 §2 covers a program's output only when
that output itself constitutes a covered work, and a weight file is a
`state_dict` of numbers, not a copy of the trainer. No weight file is
shipped today — `models/` is gitignored.

### Third-party licenses

The bundled UI and report fonts are distributed under the **SIL Open Font License 1.1**;
the full license texts ship in `static/fonts/` (`OFL-Inter.txt`,
`OFL-JetBrainsMono.txt`) and `docs/assets/fonts/` (`OFL.txt`):

- [Inter](https://github.com/rsms/inter) — © 2020 The Inter Project Authors (`static/fonts/Inter-*.ttf`)
- [JetBrains Mono](https://github.com/JetBrains/JetBrainsMono) — © 2020 The JetBrains Mono Project Authors (`static/fonts/JetBrainsMono-*.ttf`)
- [Noto Sans TC](https://github.com/notofonts/noto-cjk) — © 2014–2021 Adobe, with Reserved Font Name 'Source' (`docs/assets/fonts/NotoSansTC-VF.ttf`, [docs/assets/fonts/OFL.txt](docs/assets/fonts/OFL.txt))
