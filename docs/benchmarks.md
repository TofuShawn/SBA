# Benchmarks & Performance

All numbers below are measured directly on real hardware. Deep technical methodology, GPU timestamp breakdowns, and training curves live in:

- [`docs/Vulkan_Technical_Report.html`](Vulkan_Technical_Report.html) — Native Vulkan compute backend & Cooperative Matrix engineering report
- [`docs/AlphaZero_UTTT_Technical_Report.html`](AlphaZero_UTTT_Technical_Report.html) — AlphaZero UTTT training recipe & equal-budget evaluation

---

## 1. Native Vulkan AlphaZero Inference (FP16 Cooperative Matrix)

`sba-core` compiles with `default = ["vulkan"]` (zero `burn` / `wgpu` / `torch` / CUDA / ROCm dependencies; cold Windows release cross-compile takes **~19 s**). It uses `ash 0.38` + embedded SPIR-V shaders with automatic cross-vendor `VK_KHR_cooperative_matrix` dispatch (`wave64` on AMD RDNA3, `wave32` on NVIDIA / Intel / Apple).

### AMD Radeon RX 7900 XTX (`wave64`, `AZNet(9, 128, 5)`)

| Backend / Stage | Batch 256 | Throughput | 16g × 800 sims Self-Play | Speedup vs `burn/wgpu` |
| --- | ---: | ---: | ---: | ---: |
| `burn/wgpu` (D57 baseline) | 34.0 ms | ~0.7 TFLOP/s | 106.31 s (6.1 pos/s) | 1.0× |
| PyTorch ROCm (FP32) | 3.76 ms | ~19.4 TFLOP/s | — | 9.0× (infer) |
| Native Vulkan Step 1 (FP32) | 4.72 ms | ~15.5 TFLOP/s | 14.62 s (44.2 pos/s) | 7.3× |
| Native Vulkan Step 2 (FP16 CoopMat, D79) | 2.05 ms | ~35.6 TFLOP/s | 8.52 s (75.8 pos/s) | 12.5× |
| **Native Vulkan + Kernel Fusion (Phase A)** | **1.66 ms** | **~44.0 TFLOP/s** | **4.67 s (139.0 pos/s)** | **22.7×** |

### NVIDIA L4 (`wave32`, Google Colab, `AZNet(9, 128, 5)`)

| Metric | Native Vulkan (`wave32` CoopMat) | PyTorch CUDA (FP16) | Speedup |
| --- | ---: | ---: | ---: |
| Single-position latency (`N = 1`) | **0.182 ms** | 2.42 ms | **13.3×** |
| Batch-256 latency (`N = 256`) | **1.72 ms min / 2.03 ms avg** | 2.64 ms | **1.30×** |
| Wave search (`sims = 800`) | **7.26 ms** | — | — |
| Self-play (`16 games × 8 threads`) | **4.94 s** | — | — |
| Self-play (`64 games × 16 threads`) | **156.1 pos/s** | — | — |

- Parity: 200/200 top-1 move parity (`KL = 0.0000`) pinned in `tests/golden/`; `SBA_VK_FP32_CONV=1` forces FP32 kernels if needed.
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
| Minimax (depth 4) | — | **0.083 ms** | — |
| Minimax Pro (depth 4, D101 PVS + 40B TT) | — | **0.238 ms** | — |

| Rust state layer (`sba-game`, D52) | vs Python game |
| --- | ---: |
| Playout loop (state ops) | 2.14× |
| Full game (`legal` + `encode` + `clone` per ply) | 1.64× |

---

## 3. AlphaZero Strength (`s1v4` Equal-Budget vs C MCTS)

Full training details in [`docs/AlphaZero_UTTT_Technical_Report.html`](AlphaZero_UTTT_Technical_Report.html):

| Matchup (Ultimate, equal simulation budget) | AlphaZero (`s1v4`) Score |
| --- | ---: |
| AlphaZero @ 800 sims vs C MCTS @ 800 sims | **70.0%** |
| AlphaZero @ 1600 sims vs C MCTS @ 1600 sims | **63.3%** |

---

## 4. Classical Engine Strength Benchmarks

Re-measured `2026-12-25` on the `SbaBB` C11 engines (`D98`–`D104`, canonical default config, `seed = 12345`, alternating first player; `n = 20` 95% CI ≈ ±22%, for ranking only).

### All Engines vs Basic (Ultimate · 20 games · 1600 sims / depth 4)

| Engine | W / D / L | Score |
| --- | ---: | ---: |
| MCTS @ 1600 | 20 / 0 / 0 | **100.0%** |
| MCTS+GRAVE @ 1600 | 20 / 0 / 0 | **100.0%** |
| MCTS+Hybrid @ 1600 | 20 / 0 / 0 | **100.0%** |
| MCTS+MCPS @ 1600 | 20 / 0 / 0 | **100.0%** |
| UBFM @ 1600 | 20 / 0 / 0 | **100.0%** |
| Descent @ 1600 | 20 / 0 / 0 | **100.0%** |
| Minimax Pro (depth 4) | 20 / 0 / 0 | **100.0%** |
| MCTS+RAVE @ 1600 | 19 / 1 / 0 | **97.5%** |
| Minimax (depth 4) | 19 / 1 / 0 | **97.5%** |
| Flat MCTS @ 1600 | 16 / 2 / 2 | 85.0% |
| Random | 0 / 3 / 17 | 7.5% |

### All Engines vs Basic (Normal 3×3 · 20 games · 1600 sims / depth 4)

| Engine | W / D / L | Score |
| --- | ---: | ---: |
| Solver (exact tablebase) | 2 / 18 / 0 | **55.0%** |
| Minimax (depth 4) | 1 / 19 / 0 | 52.5% |
| Minimax Pro (depth 4) | 0 / 20 / 0 | 50.0% |
| MCTS @ 1600 | 0 / 20 / 0 | 50.0% |
| Random | 0 / 2 / 18 | 5.0% |

### MCTS Family Round-Robin (Ultimate · 20 games/pair · 1600 sims)

| A vs B | W / D / L | A Score |
| --- | ---: | ---: |
| MCTS vs MCTS+RAVE | 11 / 6 / 3 | **70.0%** |
| MCTS vs MCTS+GRAVE | 4 / 6 / 10 | 35.0% (GRAVE **65.0%**) |
| MCTS+RAVE vs MCTS+GRAVE | 4 / 5 / 11 | 32.5% (GRAVE **67.5%**) |

### Research Engines & Minimax Pro vs MCTS @ 1600 (Ultimate · 20 games/pair)

| Challenger vs MCTS @ 1600 | W / D / L | Challenger Score |
| --- | ---: | ---: |
| MCTS+MCPS @ 1600 | 13 / 3 / 4 | **72.5%** |
| UBFM @ 1600 | 13 / 3 / 4 | **72.5%** |
| MCTS+Hybrid @ 1600 | 12 / 4 / 4 | **70.0%** |
| Descent @ 1600 | 11 / 2 / 7 | **60.0%** |
| Minimax Pro (depth 4) | 6 / 3 / 11 | 37.5% |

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
