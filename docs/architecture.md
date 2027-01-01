# Architecture & Reading Route

This document maps SBA's layered architecture, native crate boundaries, and a recommended 5-step reading route for contributors.

For the full engineering decision history (`D1`–`D98+`), see [`docs/decisions.md`](decisions.md).

---

## Layered Architecture Map

```
      UI LAYER (pick one — two front ends, shared native backend)
  +------------------------+      +------------------------+
  | src/ui/qtui.py   [5a]  |      | crates/sba-tui/  [5b]  |
  | PySide6 desktop app    |      | Native Rust TUI        |
  | (qt_game / qt_lab)     |      | (ratatui + crossterm)  |
  +-----------+------------+      +-----------+------------+
              |                               | (in-process Rust)
      GLUE LAYER                              |
  +-----------v-------------------------------+------------+
  | src/session/SBA.py  [4]                                |
  | CLI entry · session state · bilingual strings          |
  | --qt / --tui / --bench / --train-az / --eval-az        |
  +---------------------------+----------------------------+
                              |
      ENGINE LAYER            v
  +------------------------------------------------------+
  | src/engines/ai.py  [2]  facade (D47): get_ai_move    |
  |   dispatch, AlphaZero bridge, cache reset            |
  |   src/config.py            ROOT, config.toml, guard  |
  |   src/engines/native.py    JSON boundary (the DLL)   |
  |   books / tablebase / analysis live inside the       |
  |   sba_engine cdylib (D97) — one boundary, one owner  |
  +---------+--------------------------------------------+
            |
            |  rustinfer (native play/priors; torch-free, D94)
            v
  +------------------------------------------------------+
  | src/az/alphazero.py  [3]                             |
  | neural-guided MCTS: AZNet policy+value heads,        |
  | self-play orchestration, replay buffer, LR/temp      |
  | Ultimate only (D4)                                   |
  +---------------------------+--------------------------+
                              |
      RULES LAYER             v
  +------------------------------------------------------+
  | src/core/game.py  [1]                                |
  | NormalGame (3x3 rules & shared board helpers)        |
  | Ultimate rules live in Rust: src/az/rustbridge.py    |
  | (RustUltimateGame — D65 retired Python Ultimate)     |
  +------------------------------------------------------+

  SIDE CAR (loads in from the side)
    config.toml -------------- > src/config.py         engine switches + session defaults (D11)
    src/eventlog.py + rs ----- > logs/sba.jsonl        structured JSONL telemetry (QtUI + Rust TUI)
    crates/sba-engine (Rust+C) > bin/sba_engine.dll|so C11 MCTS/GRAVE/Minimax, Basic/books, Normal tablebase (D97)
    crates/sba-game (Rust) --- > bin/sba_game.dll|so   packed bitboard state layer (D48)
    crates/sba-core (Rust+VK)  > bin/sba_debug[.exe]   torch-free Vulkan AlphaZero IPC worker (`serve`)
                               > bin/sba_selfplay[.exe] wave-batched self-play + safetensors records
    crates/sba-tui (Rust) ---- > bin/sba_tui[.exe]     zero-Python standalone terminal client
    static/ (qss·fonts·bg) --- > src/ui/qtui.py        Endfield & IKB stylesheets, OFL fonts, backdrops
    tests/ -------------------                         headless pytest: rules, AI, C/Rust parity, golden vectors
```

---

## Reading Route (1 → 5)

1. **`src/core/game.py` & `src/az/rustbridge.py`** — Normal 3×3 rules live in `game.py` (`NormalGame`), while Ultimate 9×9 rules live in the Rust state layer `rustbridge.py` (`RustUltimateGame`, backed by `crates/sba-game/`). Start with the forced-macro routing rule.
2. **`src/engines/ai.py` (facade)** — Everything below the facade is the `sba_engine` cdylib reached through `engines/native.py` (JSON in / JSON out): move dispatch, C search kernels, Basic/books, Normal tablebase, and position analysis all live in `crates/sba-engine/` (D97). Skim `get_ai_move` → `native.move` → `analyze_position`.
3. **`src/az/alphazero.py`** — Read `train()` and `self_play_game()`; self-play runs through `src/az/rustselfplay.py` → `sba_selfplay`, and runtime play/priors go through `src/az/rustinfer.py` → `sba_debug serve` (zero `torch` at runtime).
4. **`src/session/SBA.py`** — Session state, unified CLI routing (`--qt`, `--tui`, `--bench`, `--train-az`, `--eval-az`, `--self-test`, `--build-tables`), and engine capability matrix.
5. **UI front ends** — Both front ends share `config.toml`, `logs/sba.jsonl`, and the native engines:
   - Desktop: `src/ui/qtui.py` (facade), `src/ui/qt_game.py` (`GamePage` + win-rate chart), `src/ui/qt_board.py` (`BoardWidget`), `src/ui/qt_lab.py` (`EnginePage` GPU profiler).
   - Terminal: `crates/sba-tui/src/` (`main.rs`, `state.rs`, `theme.rs`, `ui/menu.rs`, `ui/board.rs`, `ui/hud.rs`, `eventlog.rs`).

---

## Ultimate Tic Tac Toe Rules

- The macro board is a 3×3 grid of 3×3 micro boards (`B1`–`B9`).
- Playing in micro-cell `(r, c)` forces the opponent's next move into macro-cell `(r, c)`.
- If that target macro board is already won or full (sealed), the opponent may play in any open macro board.
- Winning a micro board claims that macro cell; a full micro board with no 3-in-a-row is a neutral draw (`D`).
- Claiming 3 macro cells in a line wins the game; if all macro boards are resolved with no 3-in-a-row, the game is a draw.
