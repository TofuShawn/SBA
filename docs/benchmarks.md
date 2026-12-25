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

## 2. Native C11 Engine & Rust State Layer

Measured on local workstation (`bin/sba_engine.dll` + `bin/sba_game.dll`):

| Metric | Python | C (1 thread) | C (8 threads, D30) |
| --- | ---: | ---: | ---: |
| MCTS rollout (per playout) | 0.51 ms | 0.029 ms (17.7×) | — |
| MCTS 800 sims (full search, symmetry on) | ~530 ms | 12.9 ms (41×) | **3.4 ms** (3.6× wall) |
| MCTS 3200 sims | — | 51.2 ms | **9.2 ms** (5.8× wall) |
| Heuristic rollout (AZ leaf value) | 0.47 ms | 0.028 ms (16.9×) | — |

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

## 4. Classical Engine Benchmarks

`n = 20` games per pairing (95% CI ≈ ±22%, for ranking only; measured on C engines, D51).

### All Engines vs Basic (Ultimate · 20 games · MCTS @ 1600)

| Engine | W / D / L | Score |
| --- | ---: | ---: |
| Solver\* @ 1600 | 20 / 0 / 0 | **100%** |
| MCTS+GRAVE @ 1600 | 20 / 0 / 0 | **100%** |
| MCTS @ 1600 | 20 / 0 / 0 | **100%** |
| Minimax (depth 4) | 19 / 1 / 0 | **97.5%** |
| MCTS+RAVE @ 1600 | 19 / 1 / 0 | **97.5%** |
| Flat MCTS @ 1600 | 18 / 2 / 0 | **95.0%** |
| Minimax Pro (depth 4) | 17 / 3 / 0 | 92.5% |
| Random | 1 / 2 / 17 | 10.0% |

\* `Solver` on Ultimate falls back to MCTS (exact solving is Normal 3×3 only).

### All Engines vs Basic (Normal 3×3 · 20 games · MCTS @ 1600)

| Engine | W / D / L | Score |
| --- | ---: | ---: |
| Flat MCTS @ 1600 | 8 / 10 / 2 | 65.0% |
| Minimax (depth 4) | 2 / 18 / 0 | 55.0% |
| Solver (exact) | 2 / 18 / 0 | 55.0% |
| Minimax Pro (depth 4) | 0 / 20 / 0 | 50.0% |
| MCTS @ 1600 | 0 / 20 / 0 | 50.0% |
| MCTS+GRAVE @ 1600 | 0 / 20 / 0 | 50.0% |
| MCTS+RAVE @ 1600 | 0 / 20 / 0 | 50.0% |
| Random | 0 / 1 / 19 | 2.5% |

### MCTS Budget Scaling vs Minimax Depth 4 (Ultimate · 30 games)

| Matchup | Score |
| --- | ---: |
| Minimax vs MCTS @ 800 | **48.3%** (Minimax) |
| Minimax vs MCTS @ 2000 | **23.3%** (MCTS **76.7%**) |

### MCTS Family Round-Robin (Ultimate · 20 games/pair · 1600 sims)

Shared rollout policy (`c_rollout_pattern = false`):

| A vs B | W / D / L | A Score |
| --- | ---: | ---: |
| MCTS vs MCTS+RAVE | 13 / 3 / 4 | **72.5%** |
| MCTS vs MCTS+GRAVE | 17 / 1 / 2 | **87.5%** |
| MCTS+RAVE vs MCTS+GRAVE | 3 / 8 / 9 | 35.0% |
