# CLI & Configuration Reference

Every command starts from the root entry shim `python sba.py` (identical to `python src/session/SBA.py`).

---

## CLI Flags

| Flag | Description |
| --- | --- |
| `--qt` | Start the PySide6 desktop app (default) |
| `--tui` | Launch the standalone native Rust terminal app (`bin/sba_tui[.exe]`) |
| `--bench [options]` | Run live-progress engine win-rate benchmarks (Rich progress bar + table) |
| `--train-az [options]` | Train an Ultimate AlphaZero model (`src/az/alphazero.py train`) |
| `--eval-az [options]` | Evaluate a trained AlphaZero model vs MCTS (`src/az/alphazero.py eval`) |
| `--build-tables` | Rebuild `data/tt_normal.bin` (exact 3×3 tablebase, 5,478 reachable states) |
| `--self-test` | Run the headless pytest suite and exit |
| `--debug` | Enable verbose backend logging |

---

## Benchmark CLI (`--bench`)

Runs with a live Rich progress bar (current matchup, W-D-L, live score %, elapsed & ETA) followed by a formatted summary table:

```bash
# Default: MCTS vs MCTS+RAVE vs MCTS+GRAVE round-robin on Ultimate
python sba.py --bench

# Custom matchup
python sba.py --bench --ai-a MCTS --ai-b MCTS+GRAVE --games 40 --iters 400
python sba.py --bench --ai-a Minimax --ai-b MCTS+GRAVE --depth 4

# Normal 3x3 board
python sba.py --bench --games 10 --iters 200 --normal
```

Supported `--ai-a` / `--ai-b` names: `Random`, `Basic`, `Minimax`, `Minimax Pro`, `MCTS`, `MCTS+RAVE`, `MCTS+GRAVE`, `Flat MCTS`, `Solver`, `AlphaZero`. First player alternates every game (win = 1, draw = 0.5).

---

## AlphaZero Training & Evaluation (`--train-az` / `--eval-az`)

Training requires the optional extras (`pip install -r requirements-train.txt` + `torch`):

```bash
# Train Ultimate AlphaZero (Normal is solved and not supported)
python sba.py --train-az --games 400 --sims 80

# Evaluate a trained checkpoint against C MCTS
python sba.py --eval-az --games 30 --sims 200
```

Common training options:
- `--games N`, `--sims N` — self-play games and MCTS simulations per move
- `--workers N` — self-play game threads inside native `sba_selfplay`
- `--selfplay-procs N` — split self-play across `N` native processes
- `--ckpt-every N` — save checkpoint every `N` games
- `--dirichlet-eps 0.25` — root exploration noise (`0` disables)
- `--lr 1e-3` — learning rate (linear annealing to `1/5`)
- `--channels 128`, `--blocks 5` — ResNet architecture width/depth
- `--csv <path>` — training-curve CSV (defaults to `<model>.csv`; new runs overwrite, resume appends)

---

## Native Rust TUI (`--tui`)

```bash
start-tui.bat                       # Windows zero-Python launcher (bin/sba_tui.exe)
./start-tui.sh                      # Linux / macOS zero-Python launcher (bin/sba_tui)
python sba.py --tui                 # Launches bin/sba_tui[.exe] via sba.py
cargo run --release -p sba-tui      # Direct zero-Python launch from source
```

Key highlights:
- Full keyboard + mouse support (clickable menu options, sliders, board cells, best-moves, history rows, topbar controls, and sealed micro-board reveal)
- `T` switches between **Endfield Dark** and **IKB Light** live
- `N` on the Menu opens the **Native Engine Info** modal (`sba-game`, `sba-engine`, Vulkan GPU / CoopMat, config & log paths)
- `?` on the Game screen toggles the keybinding overlay
- Set `SBA_ASCII=1` to force legacy ASCII box-drawing (`+-|`)

---

## Configuration (`config.toml`)

All engine toggles and session defaults live in `config.toml` at the repository root (editable graphically from Desktop Settings or directly in `sba_tui` with `Shift+S`):

- **Engine toggles**: opening book, micro endgame table, heuristic rollout, pattern rollout variant, tree reuse, dynamic UCT, killer/LMR/aspiration/eval root ordering, D4 symmetry, multithreaded MCTS, UCT/RAVE constants, `experimental_engines`
- **Session defaults**: `mcts_budget`, `minimax_depth`, `theme` (`DARK` / `IKB`), `rewind_continue` (`replay` / `research`)
- **Override**: set `$SBA_CONFIG` to another TOML file located inside this repository or the system temp directory
- **Telemetry**: both QtUI and Rust TUI append structured JSONL events (`game_start`, `move`, `macro_win`, `macro_draw`, `ai_search`, `infer_priors`, `game_over`) to `logs/sba.jsonl`
