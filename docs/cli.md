# CLI & Configuration Reference

Every command starts from the root entry shim `python sba.py` (identical to `python src/session/SBA.py`).

---

## CLI Flags

| Flag | Description |
| --- | --- |
| `--qt` | Start the PySide6 desktop app (default) |
| `--tui` | Launch the standalone native Rust terminal app (`bin/sba_tui[.exe]`) |
| `--bench [options]` | Run live-progress engine win-rate benchmarks (Rich progress bar + table) |
| `--train-az [options]` | Launch the pure-Rust native Vulkan AlphaZero trainer (`bin/sba_train[.exe]`) |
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

## AlphaZero Training (`--train-az`) & Evaluation (`--bench`)

Training runs directly on the pure-Rust native Vulkan 1.1 GPU trainer (`sba_train`, zero PyTorch):

```bash
# End-to-end self-play + Vulkan GPU training (Ultimate only)
python sba.py --train-az --selfplay-games 1000 --round-games 64 --sims 200 --out models/az_ultimate.safetensors

# Offline training on existing .safetensors self-play records
python sba.py --train-az --records-dir runs/iter01/games --epochs 5 --batch-size 256 --out models/az_ultimate.safetensors

# Evaluate a trained checkpoint against C MCTS
python sba.py --bench --ai-a AlphaZero --ai-b MCTS --games 30 --iters 200
```

Common `sba_train` options:
- `--selfplay-games N`, `--round-games N`, `--sims N` — end-to-end self-play budget and hot-reload interval
- `--records-dir <dir>`, `--epochs N` — offline training over pre-generated `.safetensors` game records
- `--threads N` — concurrent self-play game threads sharing the batched `VulkanNet` worker
- `--batch-size 256`, `--lr 1e-3`, `--weight-decay 1e-4` — AdamW hyperparameters (linear LR annealing to `0.2 * lr`)
- `--channels 128`, `--blocks 5` — ResNet architecture width/depth (when `--weights` is omitted)
- `--out <path>` — output `.safetensors` checkpoint path (written atomically after each round)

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
