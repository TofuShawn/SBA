# Benchmarks & Performance

All numbers below are measured directly on real hardware. Deep technical methodology, GPU timestamp breakdowns, and training curves live in:

- [`docs/Vulkan_Technical_Report.html`](Vulkan_Technical_Report.html) — Native Vulkan compute backend & Cooperative Matrix engineering report
- [`docs/AlphaZero_UTTT_Technical_Report.html`](AlphaZero_UTTT_Technical_Report.html) — AlphaZero UTTT training recipe & equal-budget evaluation

---

## 1. Native Vulkan AlphaZero Inference (FP16 Cooperative Matrix)

`sba-core` compiles with `default = ["vulkan"]` (zero `burn` / `wgpu` / `torch` / CUDA / ROCm dependencies; cold Windows release cross-compile takes **~19 s**). It uses `ash 0.38` + embedded SPIR-V shaders with automatic cross-vendor `VK_KHR_cooperative_matrix` dispatch (`wave64` on AMD RDNA3, `wave32` on NVIDIA / Intel / Apple).

### AMD Radeon RX 7900 XTX (`wave64`, `AZNet(9, 128, 5)`, `61.48 GFLOPs` / batch-256)

| Backend / Stage | Batch 256 | Achieved TFLOP/s | Infer Speedup | 16g × 800 sims Self-Play | Self-Play Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| `burn/wgpu` (D57 baseline) | 35.38 ms | 1.74 TFLOP/s | 1.0× | 106.31 s (6.1 pos/s) | 1.0× |
| PyTorch ROCm (FP32) | 3.76 ms | 16.4 TFLOP/s | 9.4× | — | — |
| Native Vulkan Step 1 (FP32) | 4.72 ms | 13.0 TFLOP/s | 7.5× | 14.62 s (44.2 pos/s) | 7.3× |
| Native Vulkan Step 2 (FP16 CoopMat, D79) | 2.05 ms | 30.0 TFLOP/s | 17.3× | 8.52 s (75.8 pos/s) | 12.5× |
| Native Vulkan + Kernel Fusion (Phase A, D106) | 1.63 ms (`1.51 ms` min) | 37.7 TFLOP/s (`40.7` peak) | 21.7× | 4.67 s (`139.0 pos/s` · `155.3 pos/s` @ 64g×16t) | 22.8× |
| Native Vulkan + Dual Head CoopMat (D110) | 1.44 ms med (`1.38 ms` min) | 42.7 TFLOP/s (`44.6` peak) | 24.6× | — | — |
| **Native Vulkan + Winograd CoopMat (D111)** | **`1.12 ms` min** (`0.100 ms`/conv) | **54.9 TFLOP/s** (equiv. peak) | **31.6×** | — | — |

> Analytic FLOPs for `AZNet(9, 128, 5)` are `240,145,040 FLOPs/pos` (`61.48 GFLOPs` at `N = 256`, pinned in `D86` / `test_qt_lab.py`).

### NVIDIA L4 (`wave32`, Google Colab, `AZNet(9, 128, 5)`)

| Metric | Native Vulkan (`wave32` CoopMat + D110/D111) | PyTorch CUDA (FP16) | Speedup |
| --- | ---: | ---: | ---: |
| Single-position latency (`N = 1`) | **0.167 ms** (D106: `0.182 ms`) | 2.412 ms | **14.4×** |
| Batch-256 latency (`N = 256`) | **1.776 ms med** (D106: `1.72 min / 2.03 avg`) | 2.64 ms | **1.49×** |
| Dual Head 1×1 Conv (`N = 256`) | **0.013 ms** (16×16×16 CoopMat) | — | — |
| Wave search (`sims = 800`) | **7.26 ms** | — | — |
| Self-play (`16 games × 8 threads`) | **4.94 s** | — | — |
| Self-play (`64 games × 16 threads`) | **156.1 pos/s** | — | — |

- Parity: **256/256** top-1 move parity vs FP32 (`policy_max = 1.757e-04`, `value_max = 8.609e-04`) for Winograd CoopMat; `SBA_VK_FP32_CONV=1` forces FP32 kernels, `SBA_VK_NO_WINOGRAD=1` disables Winograd, and per-GPU autotuning (`sba_vk_autotune_v2`) caches optimal kernel selection per batch bucket.
- Native CPU SIMD (`--features simd`, D107, Ryzen 9 9950X 32T): L2-fused Winograd `F(2×2, 3×3)` reaches **21.10 ms min / 21.79 ms avg** at batch-256 (~2.82 TFLOPS FP32) and **0.43 ms min** at batch-1 (`1.94e-7` policy / `1.04e-6` value parity vs direct `im2col`).
- On-device profiling: Desktop **Engine Lab** page runs live `vkCmdWriteTimestamp` per-dispatch profiling.

---

## 2. Native C11 Engine (`SbaBB` Bitboard) & Rust State Layer

Re-measured `2026-12-25` on local workstation (`bin/sba_engine.dll` + `bin/sba_game.dll`, canonical default config: `rollout_heuristic = true`, `c_rollout_pattern = false`, `micro_tablebase = true`, `symmetry = true`, fresh Ultimate board, median of 10–15 runs):

| Engine / Operation | Python (legacy) | C11 `SbaBB` (1 thread) | C11 `SbaBB` (8 threads) |
| --- | ---: | ---: | ---: |
| Rollout (avg / 500 playouts) | 0.51 ms | **0.0142 ms** (35.9×) | — |
| MCTS 800 sims | ~530 ms | **0.634 ms** (~835×) | **0.522 ms** |
| MCTS 3200 sims | — | **2.631 ms** | **0.758 ms** (3.5× wall) |
| MCTS+GRAVE 800 sims | — | **0.882 ms** | **0.775 ms** |
| MCTS+RAVE 800 sims | — | **0.900 ms** | **0.781 ms** |
| MCTS+Hybrid 800 sims | — | **0.958 ms** | — |
| MCTS+MCPS 800 sims | — | **0.983 ms** | — |
| UBFM 800 sims | — | **0.712 ms** | — |
| Descent 800 sims | — | **0.389 ms** | — |
| Minimax (depth 4 / depth 5) | — | **0.083 ms** / **0.427 ms** | — |
| Minimax Pro (depth 4 / depth 5, D101 PVS + 40B TT) | — | **0.254 ms** / **1.345 ms** | — |

> Note: `Minimax Pro` allocates a per-move TT (`calloc`) and runs iterative deepening (`d = 1..depth`), so at shallow `depth = 4` its fixed overhead exceeds plain alpha-beta (`0.254 ms` vs `0.083 ms`); it is designed for time-bounded anytime search (`pro_time_ms`) and deeper mid-game positions. Minor latency differences (~0.003–0.03 ms) between Section 2 and Section 5 reflect normal CPU turbo-boost variance across separate runs.

| Rust state layer (`sba-game`, D52) | vs Python game |
| --- | ---: |
| Playout loop (state ops) | 2.14× |
| Full game (`legal` + `encode` + `clone` per ply) | 1.64× |

---

## 3. AlphaZero Strength (`v3` vs `v2c` & Equal-Budget Ladder Benchmarks)

### `v3` Post-Fix Checkpoint (D109–D112, Measured `2026-12-27`)

Trained for `10,000` Stage-2 games @ `1600` sims resuming from `v2c` on Colab NVIDIA L4 (`110.4 min`, `terminal` value target, `kl` policy loss, `replay_cap = 100k`, `lr = 1e-4`, SHA-256 `1cba3342…`) with **D109 search fixes** (`VL = 1.0`, terminal-revisit wave flush, adaptive wave size `128`/tree coalesced to `256` on GPU, visited-only fallback, and C MCTS D4 fix). All matches use paired 2-ply openings (`open = 2, seed = 2026`), alternating first player, `tree_reuse = false`, `opening_book = false`:

| Matchup (Ultimate, `v3` vs Classical / `v2c`) | Samples | W / D / L | Score | Elo | Previous `v2c` |
| --- | ---: | ---: | ---: | ---: | ---: |
| **AlphaZero (`v3`) @ 1 (Raw) vs Random** | `n = 100` | 100 / 0 / 0 | **100.00%** | $+\infty$ | 100.0% ($n=40$) |
| **AlphaZero (`v3`) @ 200 vs Heuristic MCTS @ 200** | `n = 100` | 99 / 0 / 1 | **99.00%** | **+798.3** | — |
| **AlphaZero (`v3`) @ 800 vs Plain MCTS @ 800** | `n = 100` | 99 / 1 / 0 | **99.50%** | **+919.5** | 89.5% |
| **AlphaZero (`v3`) @ 800 vs Heuristic C MCTS @ 800** | `n = 100` | 97 / 3 / 0 | **98.50%** | **+726.9** | 92.5% ($n=40$) |
| **AlphaZero (`v3`) @ 1600 vs Plain MCTS @ 800** | `n = 100` | 97 / 2 / 1 | **98.00%** | **+676.1** | 94.5% |
| **AlphaZero (`v3`) @ 1600 vs Heuristic C MCTS @ 1600** | `n = 100` | 94 / 5 / 1 | **96.50%** | **+576.2** | 81.2% ($n=40$) |
| **AlphaZero (`v3`) @ 1600 vs MCTS+GRAVE @ 1600** | `n = 100` | 85 / 8 / 7 | **89.00%** | **+363.2** | 78.8% ($n=40$) |
| **AlphaZero (`v3`) @ 800 vs AlphaZero (`v2c`) @ 800** (same engine) | **`n = 200`** | **104 / 60 / 36** | **67.00% ± 6.52%** | **+123.0** | $>5\sigma$ pure weight gain |

### Historical `v2c` vs `s1v4` Baseline (`v2.0.0`, Measured `2026-12-25`)

Measured on `v2c` (`13,000` Stage-2 games @ `1600` sims from `s1v4`, SHA-256 `242f3f33…`), paired 2-ply openings, alternating first player, `tree_reuse = false`, `opening_book = false`. Full Stage-1 recipe in [`docs/AlphaZero_UTTT_Technical_Report.html`](AlphaZero_UTTT_Technical_Report.html):

| Matchup (Ultimate, `v2c` vs Classical / Baseline) | W / D / L | Score | Notes |
| --- | ---: | ---: | --- |
| **AlphaZero (`v2c`) @ 1600 vs Plain MCTS @ 800** (`n = 100`) | 92 / 5 / 3 | **94.5%** | #1 overall on the §4 ladder (vs `MCTS+GRAVE` 85.0%) |
| **AlphaZero (`v2c`) @ 800 vs Plain MCTS @ 800** (`n = 100`) | 86 / 7 / 7 | **89.5%** | Beats every 1600-sim classical engine at half budget |
| **AlphaZero (`v2c`) @ 1600 vs Plain MCTS @ 1600** (`n = 50`) | 44 / 1 / 5 | **89.0%** | Equal-budget vs Plain MCTS (`s1v4`: 83.0%) |
| **AlphaZero (`v2c`) @ 800 vs C MCTS (Heuristic) @ 800** (`n = 40`) | 36 / 2 / 2 | **92.5%** | Equal-budget (`s1v4` baseline: 70.0%) |
| **AlphaZero (`v2c`) @ 1600 vs C MCTS (Heuristic) @ 1600** (`n = 40`) | 31 / 3 / 6 | **81.2%** | Equal-budget (`s1v4` baseline: 63.3%) |
| **AlphaZero (`v2c`) @ 1600 vs MCTS+GRAVE (Heuristic) @ 1600** (`n = 40`) | 27 / 9 / 4 | **78.8%** | Equal-budget vs strongest classical engine |
| **AlphaZero (`v2c`) @ 800 vs AlphaZero (`s1v4`) @ 800** (`n = 40`) | 20 / 9 / 11 | **61.2%** | Direct head-to-head (+79 Elo over `s1v4`) |

---

## 4. Classical Engine Strength Benchmarks

Re-measured `2026-12-25` on the `SbaBB` C11 engines (`D98`–`D104`, canonical default config, `seed = 12345`, alternating first player; `n = 20–40` games/pair, 95% CI ≈ ±15%–22% as noted per table).

### All Engines vs Plain MCTS @ 800 (Ultimate · 40 games · 1600 sims / depth 5)

Baseline is **Plain MCTS @ 800** (`rollout_heuristic = false`, `c_rollout_pattern = false`, `opening_book = false`, `tree_reuse = false`, 8 threads); `n = 40` games/pair (95% CI ≈ ±15%).

#### Rollout-based Engines (`1600 sims`)

| Engine | Plain Rollout | Heuristic Rollout (default) | Pattern Rollout |
| --- | ---: | ---: | ---: |
| MCTS+GRAVE @ 1600 | **76.2%** (26/9/5) | **85.0%** (33/2/5) | 73.8% (27/5/8) |
| MCTS+RAVE @ 1600 | 57.5% (22/2/16) | **80.0%** (31/2/7) | 62.5% (21/8/11) |
| MCTS+MCPS @ 1600 | 73.8% (25/9/6) | **77.5%** (28/6/6) | 72.5% (26/6/8) |
| MCTS @ 1600 | 55.0% (19/6/15) | 71.2% (26/5/9) | **75.0%** (27/6/7) |
| Flat MCTS @ 1600 | 36.2% (11/7/22) | **68.8%** (25/5/10) | 58.8% (21/5/14) |
| MCTS+Hybrid @ 1600 | 58.8% (22/3/15) | **61.2%** (22/5/13) | **61.2%** (23/3/14) |

#### Eval-based & Classical Non-Rollout Engines

These engines evaluate positions via `sba_eval_ultt_bb` or tactical rules and do not use rollouts:

| Engine | W / D / L | Score vs Plain MCTS @ 800 |
| --- | ---: | ---: |
| **AlphaZero (`v2c`) @ 1600** (`n = 100`) | 92 / 5 / 3 | **94.5%** |
| Descent @ 1600 | 29 / 7 / 4 | **81.2%** |
| Minimax (depth 5) | 27 / 9 / 4 | **78.8%** |
| Minimax Pro (depth 5) | 27 / 7 / 6 | **76.2%** |
| UBFM @ 1600 | 26 / 7 / 7 | **73.8%** |
| Basic | 0 / 1 / 39 | 1.2% |
| Random | 0 / 0 / 40 | 0.0% |

> Takeaway: plain UCT `MCTS` benefits monotonically from heavier rollouts (`55.0% → 71.2% → 75.0%`), whereas AMAF-based variants (`GRAVE` / `RAVE` / `MCPS`) peak under **Heuristic** rollout (`85.0%` / `80.0%` / `77.5%`) because overly biased Pattern playouts reduce AMAF move diversity — confirming `rollout_heuristic = true, c_rollout_pattern = false` as the best default.

### All Engines vs Basic (Normal 3×3 · 20 games · 1600 sims / depth 4)

| Engine | W / D / L | Score |
| --- | ---: | ---: |
| Solver (exact tablebase) | 2 / 18 / 0 | **55.0%** |
| Minimax (depth 4) | 1 / 19 / 0 | 52.5% |
| Minimax Pro (depth 4) | 0 / 20 / 0 | 50.0% |
| MCTS @ 1600 | 0 / 20 / 0 | 50.0% |
| Random | 0 / 2 / 18 | 5.0% |

### MCTS Family Round-Robin (Ultimate · 20 games/pair · 1600 sims, post-D109 D4 fix)

| A vs B | W / D / L | A Score |
| --- | ---: | ---: |
| MCTS vs MCTS+RAVE | 8 / 2 / 10 | 45.0% (RAVE **55.0%**) |
| MCTS vs MCTS+GRAVE | 4 / 5 / 11 | 32.5% (GRAVE **67.5%**) |
| MCTS+RAVE vs MCTS+GRAVE | 2 / 5 / 13 | 22.5% (GRAVE **77.5%**) |

### Research Engines & Minimax Pro vs MCTS @ 1600 (Ultimate · 20 games/pair)

| Challenger vs MCTS @ 1600 | W / D / L | Challenger Score |
| --- | ---: | ---: |
| MCTS+MCPS @ 1600 | 13 / 3 / 4 | **72.5%** |
| UBFM @ 1600 | 13 / 3 / 4 | **72.5%** |
| MCTS+Hybrid @ 1600 | 12 / 4 / 4 | **70.0%** |
| Descent @ 1600 | 11 / 2 / 7 | **60.0%** |
| Minimax Pro (depth 4, post-LMR fix) | 9 / 3 / 8 | **52.5%** |

### MCTS Budget Scaling vs Minimax Depth 4 (Ultimate · 30 games)

| Matchup | W / D / L | Minimax Score |
| --- | ---: | ---: |
| Minimax (depth 4, D101 eval) vs MCTS @ 800 | 14 / 4 / 12 | 53.3% |
| Minimax (depth 4, D101 eval) vs MCTS @ 2000 | 13 / 6 / 11 | 53.3% |

---

## 5. Rollout Policy Ablation (Plain vs Heuristic vs Pattern)

Re-measured `2026-12-25` on the `SbaBB` bitboard kernels (`opening_book = false`, `tree_reuse = false`, `symmetry = true`, `micro_tablebase = true`, `seed = 12345`, `n = 40` games/pair, 1600 sims, 8 threads).

### Latency by Rollout Policy (fresh Ultimate board, median of 15 runs)

| Rollout Mode | Flags | Rollout (avg/500) | MCTS 800 (1T / 8T) | GRAVE 800 (1T / 8T) |
| --- | --- | ---: | ---: | ---: |
| **Plain** | `heuristic=false, pattern=false` | 0.0154 ms | 0.816 / 0.598 ms | 1.072 / 0.915 ms |
| **Heuristic** (default) | `heuristic=true, pattern=false` | **0.0106 ms** | **0.662 / 0.558 ms** | **0.933 / 0.833 ms** |
| **Pattern** | `heuristic=true, pattern=true` | **0.0105 ms** | 0.828 / 0.640 ms | 1.104 / 0.903 ms |

> With `SbaBB` bitboards (D98), **Heuristic** and **Pattern** rollouts terminate faster than **Plain** random playouts (`0.0105–0.0106 ms` vs `0.0154 ms`), overturning the pre-bitboard D26 `4.4×` cost penalty.

### Direct Head-to-Head MCTS Rollout Ablation (Ultimate · 40 games · 1600 sims)

| A vs B | W / D / L | A Score |
| --- | ---: | ---: |
| MCTS (Heuristic) vs MCTS (Plain) | 17 / 8 / 15 | **52.5%** |
| MCTS (Pattern) vs MCTS (Plain) | 26 / 5 / 9 | **71.2%** |
| MCTS (Pattern) vs MCTS (Heuristic) | 17 / 6 / 17 | 50.0% |

### Per-Mode Engine Strength (Ultimate · 40 games/pair · 1600 sims / Minimax depth 4)

| Matchup | Plain | Heuristic | Pattern |
| --- | ---: | ---: | ---: |
| MCTS vs Minimax (depth 4) | 31.2% (11/3/26) | 42.5% (12/10/18) | **48.8%** (18/3/19) |
| MCTS+GRAVE vs MCTS | **66.2%** (25/3/12) | **63.8%** (20/11/9) | **68.8%** (23/9/8) |
| MCTS+Hybrid vs MCTS | 38.8% (13/5/22) | 53.8% (19/5/16) | **70.0%** (24/8/8) |
