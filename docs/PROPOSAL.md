<!--
Copyright (c) 2026 TofuShawn
SPDX-License-Identifier: GPL-3.0-or-later
-->

# Proposal: Custom Native Inference Pipeline (Replacing `burn/wgpu`)

Status: **Step 0–1 Implemented — Default `vulkan` feature（[`docs/decisions.md`](decisions.md) D76–D78）** — `weights.rs` 靜態折疊、`vulkan.rs` 單一 `CommandBuffer` + 內嵌預編譯 `.spv`（`ash 0.38`）已於 RX 7900 XTX 實測達標；Step 2（`VK_KHR_cooperative_matrix`）暫緩；`default = ["wgpu", "vulkan"]`，`sba_debug`、`bench_burn` 與 `sba_selfplay`（經 `worker::BatchNet`）預設皆走原生 Vulkan 引擎（`--no-default-features --features cpu` 維持零 `ash`/Vulkan）。

> [!NOTE]
> **Step 1 實測結果（RX 7900 XTX，`AZNet(9, 128, 5)`，無 CoopMat）**：
> - Warm `priors`（`serve` 往返）：**`0.83 ms`**（min `0.58` / median `0.74 ms`，對標 `wgpu` `4.11 ms` / ROCm `1.56 ms`）
> - `batch=16`：**`0.86 ms`**（ROCm `1.51 ms`）；`batch=64`：**`1.49 ms`**（ROCm `2.02 ms`）；`batch=256`：**`4.72 ms`**（`wgpu` `35.38 ms`、ROCm `3.75 ms`）
> - `search sims=100`：**`3.43 ms`**（`wgpu` `24.5 ms` / 舊基線 `123.97 ms`）；`search sims=800`：**`16.72 ms`**（`wgpu` `126.7 ms` / 舊基線 `372.51 ms`）
> - 數值誤差：`test_infer_parity.py`（`9, 8, 1`, `batch=64`）`err_p = 9.31e-9`、`err_v = 1.27e-7`；真實 `(128, 5)` `softmax` ≤ `2.24e-8`、`value` ≤ `1.24e-6`（皆 `< 1e-5`）。
> - 建置指令：`cargo build --release -p sba-core --features vulkan --bin bench_burn --bin sba_debug --bin sba_selfplay`（免 Vulkan SDK / `glslc`）。

## 1. Why This Is Worth Doing / 動機

Phase 1（[`docs/decisions.md`](decisions.md) **D72**）已經打通免 `torch` 執行 Ultimate AlphaZero 的路徑（[`src/az/rustinfer.py`](../src/az/rustinfer.py) + `sba_debug serve`），但受限於 `burn 0.16 / wgpu / cubecl` 的底層計算能力，目前推論延遲與吞吐離硬體實測上限差距很大：

- **不是單純 Vulkan driver 指令排程的問題（D57 / D64）**：
  - Wave search 已將平均 batch fill 拉到 `0.894`，吞吐仍只有 PyTorch ROCm 的 `0.26×`（`~13×` kernel gap，D57）。
  - 換成 DX12 後端一樣踩坑：FXC 對 `cubecl` shader 直接 panic，DXC 讓純 GEMM 快 `5×` 但完整 `AzNet` 模型反而慢 `1.5×`（D64）。
- **核心卡在 `cubecl` WGSL kernel**：
  - AMD Windows 的 `wgpu` 不暴露 Cooperative Matrix，`cmma` 無法在 WGSL 執行，所有捲積與矩陣乘皆退化為一般 SIMT 計算，上限僅 **~720 GFLOP/s**（RX 7900 XTX 硬體峰值約 `1%`，D64）。
  - `cubecl-linalg` 在 `vertical_block_check.rs:32`（`K % 32 != 0 && N % 64 == 0`）出現 `~1e3` 相對誤差，迫使 [`src/sba-core/src/net.rs`](../src/sba-core/src/net.rs#L98-L100) 將 `val_fc1` 拆成兩次 `N = 32` matmul 繞開。
- **加上執行路徑上的固定成本**：
  - `AzNet`（`channels = 128`, `blocks = 5`）共有 **13 層未融合的 `BatchNorm<B, 2>`**（[`net.rs`](../src/sba-core/src/net.rs#L22-L49)）。
  - [`worker.rs`](../src/sba-core/src/worker.rs#L21-L162) 採用 `BUCKETS = [16, 64, 256]` 與 `MAX_WAIT = 2 ms`；單一 caller 送出 `1`～`15` 列（如 `priors` 或未滿波次）時，會睡滿 `2 ms` 且被 pad 成 `16` 列計算，隨後每次再做 `into_data().to_vec::<f32>()` 同步讀回。

## 2. Target Workload & Baselines / 模型規模與實測基線

`AzNet`（Ultimate `9×9`、`128 ch × 5 blocks`）的規模非常小且完全固定：

- **張量形狀與大小**：輸入 `[N, 4, 9, 9]`；每筆單一特徵圖 `128 × 9 × 9`（`f32`）僅 **`41,472` bytes（~40.5 KiB）**，可完整駐留 GPU LDS（shared memory）或 CPU L1d/L2 cache。
- **計算量**：主幹 10 層 `3×3` conv（`128 -> 128`）合計 `119,439,360` MACs（`≈ 238.9M` FLOPs）；含 `conv_in` 與 policy/value heads 約 **`~0.24 GFLOPs` / 筆**，**`batch = 256` 約 `~61.4 GFLOPs`**。

| 實作 / 後端 | Batch-256 Forward（`bench_burn.rs` / 實測） | Warm `priors`（1 row） | Warm `search` `sims=100` | Warm `search` `sims=800` | 來源 |
|---|---|---|---|---|---|
| PyTorch ROCm / HIP（7900 XTX） | `2.84 ms` | `1.56 ms` | `29.94 ms` | `89.56 ms` | `bench_burn.rs`、D72 |
| PyTorch DirectML | `1.92 ms` | — | — | — | `bench_burn.rs` |
| PyTorch CPU（oneDNN，9950X） | `27`–`35.64 ms` | `8.68 ms` | — | — | `bench_burn.rs`、D72 |
| Rust `burn 0.16 / wgpu` | `~85 ms`（D64 SIMT 理論推估） | `15.97 ms` | `123.97 ms` | `372.51 ms` | D64、D72 |

冷啟動對比：`import torch` 為 `1458.4 ms`；`sba_debug serve` 冷啟動 spawn 為 `237.0 ms` + 首次 shader 編譯 `28.0 ms`（D72）。

## 3. Core Proposal: Custom Native Vulkan Compute (`ash` + SPIR-V)

**目標**：在維持純 Rust / 無 Python 執行期（D55）與跨 GPU 可攜前提下，**手寫針對 `9×9` `AzNet` 特化的推論管線**，取代 `burn/wgpu`（未來若延伸反向傳播 shader，亦可打開純原生訓練／自對弈的空間）。

### 核心設計重點
1. **繞開 `wgpu`，直接走 `ash`（原生 Vulkan Compute）**：
   - 依裝置能力偵測並啟用 `VK_KHR_cooperative_matrix`（AMD RDNA3 WMMA / NVIDIA Tensor Core）執行 `Conv2d` 與 `Linear`；無 CoopMat 的裝置走 subgroup scalar/vector fallback 或轉交 CPU 管線。
2. **載入期靜態折疊 `BatchNorm`**：
   - 讀取 `.safetensors`（`net.rs` / `export_safetensors` 合約）時將 13 層 `BatchNorm`（`weight`, `bias`, `running_mean`, `running_var` 與 `eps = 1e-5`）數學折疊進前置 `Conv2d` 權重與偏置，推論圖只剩 `Conv(+ReLU)`、Residual Add 與三個 `Linear`。
3. **`9×9` LDS 常駐與運算融合**：
   - 利用單筆 `128 × 9 × 9` 僅 `~40.5 KiB` 的特性，將 `Conv3x3 + Bias + ReLU (+ Residual Add)` 在 compute shader 內盡量透過 shared memory（LDS）完成，大幅降低全域記憶體來回。
4. **單一 CommandBuffer 錄製與零人工等待**：
   - 針對單次 `forward(batch)` 一次錄製整張推論圖並僅於輸出端（policy `[N, 81]` + value `[N, 1]`）做單次 staging readback；
   - `sba_debug serve` 單一 caller 路徑直接執行實際 row 數（不經過 `2 ms` sleep 與 `1 → 16` padding）。

## 4. Short-Term & Portable Alternatives / 過渡與備援路線

在正式動工原生 Vulkan `ash` 之前（或作為沒有獨立顯卡裝置的備援），另外兩條輕量路線可獨立驗證：

1. **路線 A（短期 `burn/wgpu` 止血）**：
   - 在現有 [`net.rs`](../src/sba-core/src/net.rs) 實作載入期 `Conv+BN` 折疊（砍 13 次 BN dispatch），並為 `sba_debug serve` 補上跳過 `MAX_WAIT = 2 ms` 與 `1 → 16` padding 的直呼路徑（另評估 PR `#29` `burn 0.21` 的表現與 D64 問題是否仍在）。
2. **路線 B（純 CPU SIMD 推論線，完全去除 GPU 框架依賴）**：
   - 用 C11（AVX2 / AVX-512）或純 Rust 實作 `Conv+BN` 折疊 + Winograd `F(2×2, 3×3)` / `im2col` GEMM。PyTorch CPU 在 9950X 已能跑出 `8.68 ms`（1-row）與 `27–35.64 ms`（256-row）；`~40.5 KiB` 特徵圖駐留 L1/L2 cache 後，純 CPU 版本有希望在無顯卡環境下取得更穩定的 `priors` 延遲並大幅縮小二進位體積。

## 5. Acceptance Criteria / 動工後的驗收門檻

任何取代現有 `burn/wgpu` 後端的實作（`ash` Vulkan 或 CPU SIMD）需同時滿足：

1. **數值等價性**：沿用 [`tests/test_infer_parity.py`](../tests/test_infer_parity.py) 合約，隨機權重與 `az_ultimate` 權重相對 PyTorch `.eval()` 輸出之 `max_abs_err < 1e-5`（`policy` 與 `value` 皆然）。
2. **無退化搜尋契約**：`sba-core` 既有 Rust 測試（含 `wave_golden` 與 `sba_selfplay` 確定性／記錄測試）全數通過。
3. **實測基準顯著超越 `burn/wgpu`（RX 7900 XTX）**：
   - Warm `priors`（1 row）目標 `< 3 ms`（對標 ROCm `1.56 ms`、現行 Rust `15.97 ms`）；
   - `search sims=800` 目標逼近或優於 PyTorch ROCm `89.56 ms`（現行 Rust `372.51 ms`）；
   - `batch=256` 吞吐顯著超越現行 `~720 GFLOP/s`（`~85 ms`）上限。
4. **優雅降級**：無支援 GPU 或 headless CI 環境（`--no-default-features --features cpu`）仍可建置與通過 [`CONTRIBUTING.md`](../CONTRIBUTING.md) / `python dev.py check` 全部門檻。
