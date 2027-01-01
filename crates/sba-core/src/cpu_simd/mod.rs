// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! Zero-dependency, cross-platform native CPU SIMD inference backend for `AZNet`.
//!
//! Architecture & performance design:
//! - **Layout**: NHWC (`[N, 81, C]`) across the entire residual tower so every
//!   3×3 `im2col` tap is a contiguous `C`-element slice.
//! - **On-the-fly `im2col` + `pack_a`**: Instead of materializing an `[N*81, 9*C]`
//!   matrix (95 MB at N=256, C=128), each thread packs only one `MR`-row panel
//!   (`<= 37 KB`, L1/L2-resident) directly from NHWC input into `[K, MR]` and
//!   immediately sweeps all pre-packed `B` panels `[ceil(N_out/NR), K, NR]`.
//! - **Fused dual head**: `pol_conv` (`C -> 8`) and `val_conv` (`C -> 8`) are
//!   stacked into a single `C -> 16` 1×1 GEMM so the tower output is read once.
//! - **Pre-permuted FC weights**: `pol_fc` and `val_fc1` input columns are
//!   permuted from `[8, 81]` to `[81, 8]` at load time so the head outputs feed
//!   directly into GEMM with no spatial transpose.
//! - **Spin-park `ThreadPool`**: Created once in [`SimdNet::from_weights`],
//!   eliminating OS thread-spawn overhead across the 11+ layers per forward pass.
//! - **Full multi-ISA dispatch** (runtime-selected, overridable via `SBA_SIMD_ISA`):
//!   - `x86_64` AVX-512F: `8×32` hand-pinned `core::arch::asm!` ({1to16} embedded broadcast, 2× K-unrolled)
//!   - `x86_64` AVX2+FMA: `6×16` micro-kernel with hand-pinned `core::arch::asm!`
//!     2× K-unrolled loop (16/16 YMM registers locked, zero stack spills)
//!   - `x86_64` SSE2:     `4×8` micro-kernel (8 XMM accumulators)
//!   - `x86` (32-bit) AVX2+FMA: `4×8` micro-kernel (fits 8 YMM registers)
//!   - `x86` (32-bit) SSE2:     `2×8` micro-kernel (fits 8 XMM registers)
//!   - `aarch64` (ARMv8-A NEON): `8×12` hand-pinned `core::arch::asm!` (`ldp` + `fmla` + `prfm`, 29/32 V-regs)
//!   - Portable scalar fallback: `4×4` register-blocked kernel

mod kernels;
mod pool;
mod weights;
mod winograd;

use crate::search::Evaluator;
use crate::weights::{load_folded, AzNetWeights, ConvWeights, LinearWeights};
use crate::worker::{BatchNet, NetRows};
use kernels::{
    pack_a_conv3x3_nhwc, pack_a_conv_in_nchw4, pack_a_rowmajor, run_gemm_parallel, ResidualMode,
};
use pool::{AlignedVec, ThreadPool};
use std::time::Instant;
use weights::{use_winograd_env, PackedConv3x3, PackedResBlock, PackedWeights, PackedWinograd};
use winograd::run_winograd_conv3x3_parallel;

const ALIGN: usize = 64;
const MAX_MR: usize = 8;
const MAX_NR: usize = 32;
const BOARD_CELLS: usize = 81;
const WINO_TILES_PER_BOARD: usize = 25; // 5x5 tiles of 2x2 covering 9x9
const WINO_TILE_BATCH: usize = 48; // 2 * lcm(8, 6, 4); per-thread win_v+win_m = 786 KB (L2-resident)

// ---------------------------------------------------------------------------
// ISA detection & micro-kernel geometry
// ---------------------------------------------------------------------------

/// Active CPU SIMD instruction set selected at runtime.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Isa {
    #[cfg(target_arch = "x86_64")]
    Avx512F,
    #[cfg(target_arch = "x86_64")]
    Avx2Fma,
    #[cfg(target_arch = "x86_64")]
    Sse2X64,
    #[cfg(target_arch = "x86")]
    Avx2FmaX86,
    #[cfg(target_arch = "x86")]
    Sse2X86,
    #[cfg(target_arch = "aarch64")]
    NeonA64,
    Scalar,
}

impl Isa {
    fn is_supported(self) -> bool {
        match self {
            #[cfg(target_arch = "x86_64")]
            Self::Avx512F => std::arch::is_x86_feature_detected!("avx512f"),
            #[cfg(target_arch = "x86_64")]
            Self::Avx2Fma => {
                std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
            }
            #[cfg(target_arch = "x86_64")]
            Self::Sse2X64 => true,
            #[cfg(target_arch = "x86")]
            Self::Avx2FmaX86 => {
                std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
            }
            #[cfg(target_arch = "x86")]
            Self::Sse2X86 => std::arch::is_x86_feature_detected!("sse2"),
            #[cfg(target_arch = "aarch64")]
            Self::NeonA64 => std::arch::is_aarch64_feature_detected!("neon"),
            Self::Scalar => true,
        }
    }

    /// Detect the fastest supported ISA on this host (respecting `SBA_SIMD_ISA`
    /// override when set, e.g. `avx512`, `avx2`, `sse2`, `neon`, `scalar`).
    pub fn detect() -> Self {
        if let Ok(req) = std::env::var("SBA_SIMD_ISA") {
            let r = req.trim().to_ascii_lowercase();
            if r == "scalar" {
                return Self::Scalar;
            }
            #[cfg(target_arch = "x86_64")]
            {
                if (r == "avx512" || r == "avx512f") && Self::Avx512F.is_supported() {
                    return Self::Avx512F;
                }
                if (r == "avx2" || r == "avx2fma") && Self::Avx2Fma.is_supported() {
                    return Self::Avx2Fma;
                }
                if r == "sse2" {
                    return Self::Sse2X64;
                }
            }
            #[cfg(target_arch = "x86")]
            {
                if (r == "avx2" || r == "avx2fma") && Self::Avx2FmaX86.is_supported() {
                    return Self::Avx2FmaX86;
                }
                if r == "sse2" && Self::Sse2X86.is_supported() {
                    return Self::Sse2X86;
                }
            }
            #[cfg(target_arch = "aarch64")]
            {
                if r == "neon" && Self::NeonA64.is_supported() {
                    return Self::NeonA64;
                }
            }
        }

        #[cfg(target_arch = "x86_64")]
        {
            if Self::Avx512F.is_supported() {
                return Self::Avx512F;
            }
            if Self::Avx2Fma.is_supported() {
                return Self::Avx2Fma;
            }
            return Self::Sse2X64;
        }
        #[cfg(target_arch = "x86")]
        {
            if Self::Avx2FmaX86.is_supported() {
                return Self::Avx2FmaX86;
            }
            if Self::Sse2X86.is_supported() {
                return Self::Sse2X86;
            }
            return Self::Scalar;
        }
        #[cfg(target_arch = "aarch64")]
        if Self::NeonA64.is_supported() {
            return Self::NeonA64;
        }
        #[allow(unreachable_code)]
        Self::Scalar
    }

    pub const fn name(self) -> &'static str {
        match self {
            #[cfg(target_arch = "x86_64")]
            Self::Avx512F => "x86_64 AVX-512F asm (8x32)",
            #[cfg(target_arch = "x86_64")]
            Self::Avx2Fma => "x86_64 AVX2+FMA asm (6x16)",
            #[cfg(target_arch = "x86_64")]
            Self::Sse2X64 => "x86_64 SSE2 (4x8)",
            #[cfg(target_arch = "x86")]
            Self::Avx2FmaX86 => "x86 AVX2+FMA (4x8)",
            #[cfg(target_arch = "x86")]
            Self::Sse2X86 => "x86 SSE2 (2x8)",
            #[cfg(target_arch = "aarch64")]
            Self::NeonA64 => "aarch64 NEON asm (8x12)",
            Self::Scalar => "scalar (4x4)",
        }
    }

    #[inline]
    pub const fn mr(self) -> usize {
        match self {
            #[cfg(target_arch = "x86_64")]
            Self::Avx512F => 8,
            #[cfg(target_arch = "x86_64")]
            Self::Avx2Fma => 6,
            #[cfg(target_arch = "x86_64")]
            Self::Sse2X64 => 4,
            #[cfg(target_arch = "x86")]
            Self::Avx2FmaX86 => 4,
            #[cfg(target_arch = "x86")]
            Self::Sse2X86 => 2,
            #[cfg(target_arch = "aarch64")]
            Self::NeonA64 => 8,
            Self::Scalar => 4,
        }
    }

    #[inline]
    pub const fn nr(self) -> usize {
        match self {
            #[cfg(target_arch = "x86_64")]
            Self::Avx512F => 32,
            #[cfg(target_arch = "x86_64")]
            Self::Avx2Fma => 16,
            #[cfg(target_arch = "x86_64")]
            Self::Sse2X64 => 8,
            #[cfg(target_arch = "x86")]
            Self::Avx2FmaX86 => 8,
            #[cfg(target_arch = "x86")]
            Self::Sse2X86 => 8,
            #[cfg(target_arch = "aarch64")]
            Self::NeonA64 => 12,
            Self::Scalar => 4,
        }
    }
}

// ---------------------------------------------------------------------------
// SimdNet: reusable scratch buffers + BatchNet / Evaluator integration
// ---------------------------------------------------------------------------

struct Scratch {
    buf_a: AlignedVec,
    buf_b: AlignedVec,
    head_dual: AlignedVec,
    pol_flat: AlignedVec,
    val_flat: AlignedVec,
    val_hidden: AlignedVec,
    win_vs: Vec<AlignedVec>,
    win_ms: Vec<AlignedVec>,
    a_packs: Vec<AlignedVec>,
}

impl Scratch {
    fn batch_lengths(n: usize, channels: usize) -> Result<[usize; 5], String> {
        let overflow = || format!("batch size {n} exceeds addressable SIMD scratch space");
        let spatial = n.checked_mul(BOARD_CELLS).ok_or_else(overflow)?;
        let activations = AlignedVec::checked_len(&[spatial, channels]).ok_or_else(overflow)?;
        let head = AlignedVec::checked_len(&[spatial, 16]).ok_or_else(overflow)?;
        let flat = AlignedVec::checked_len(&[spatial, 8]).ok_or_else(overflow)?;
        let hidden = AlignedVec::checked_len(&[n, 64]).ok_or_else(overflow)?;
        Ok([spatial, activations, head, flat, hidden])
    }

    fn new(num_threads: usize) -> Self {
        let nt = num_threads.max(1);
        Self {
            buf_a: AlignedVec::new(),
            buf_b: AlignedVec::new(),
            head_dual: AlignedVec::new(),
            pol_flat: AlignedVec::new(),
            val_flat: AlignedVec::new(),
            val_hidden: AlignedVec::new(),
            win_vs: (0..nt).map(|_| AlignedVec::new()).collect(),
            win_ms: (0..nt).map(|_| AlignedVec::new()).collect(),
            a_packs: (0..nt).map(|_| AlignedVec::new()).collect(),
        }
    }
}

fn validate_simd_weights(weights: &AzNetWeights) -> Result<(), String> {
    let c = weights.channels;
    if c == 0 {
        return Err(String::from("channels must be positive"));
    }
    if weights.blocks != weights.res_blocks.len() {
        return Err(String::from("blocks must match the residual block count"));
    }
    let conv = |w: &ConvWeights, out: usize, input: usize, k: usize, name: &str| {
        if (w.out_channels, w.in_channels, w.kernel) != (out, input, k)
            || AlignedVec::checked_len(&[out, input, k, k]) != Some(w.weight.len())
            || w.bias.len() != out
        {
            return Err(format!(
                "{name} must have shape [{out}, {input}, {k}, {k}] and {out} biases"
            ));
        }
        Ok(())
    };
    let linear = |w: &LinearWeights, out: usize, input: usize, name: &str| {
        if (w.out_features, w.in_features) != (out, input)
            || w.weight.len() != out * input
            || w.bias.len() != out
        {
            return Err(format!(
                "{name} must have shape [{out}, {input}] and {out} biases"
            ));
        }
        Ok(())
    };

    conv(&weights.conv_in, c, 4, 3, "conv_in")?;
    for (idx, block) in weights.res_blocks.iter().enumerate() {
        conv(&block.conv1, c, c, 3, "conv1").map_err(|err| format!("block {idx}: {err}"))?;
        conv(&block.conv2, c, c, 3, "conv2").map_err(|err| format!("block {idx}: {err}"))?;
    }
    conv(&weights.pol_conv, 8, c, 1, "pol_conv")?;
    conv(&weights.val_conv, 8, c, 1, "val_conv")?;
    linear(&weights.pol_fc, 81, 8 * BOARD_CELLS, "pol_fc")?;
    linear(&weights.val_fc1, 64, 8 * BOARD_CELLS, "val_fc1")?;
    linear(&weights.val_fc2, 1, 64, "val_fc2")
}

/// Native zero-dependency CPU SIMD inference engine for `AZNet`.
pub struct SimdNet {
    isa: Isa,
    channels: usize,
    blocks: usize,
    device_label: String,
    pool: ThreadPool,
    conv_in: PackedWeights,
    res_blocks: Vec<PackedResBlock>,
    head_dual: PackedWeights,
    pol_fc: PackedWeights,
    val_fc1: PackedWeights,
    val_fc2_weight: [f32; 64],
    val_fc2_bias: f32,
    scratch: Scratch,
    profile: bool,
    last_profile: Vec<(String, f64)>,
}

impl SimdNet {
    /// Load and fold a `.safetensors` checkpoint directly into packed SIMD weights.
    pub fn from_safetensors(bytes: &[u8]) -> Result<Self, String> {
        let weights = load_folded(bytes)?;
        Self::from_weights(&weights)
    }

    /// Build from already-folded [`AzNetWeights`] using runtime-detected ISA and
    /// host thread count (overridable via `SBA_CPU_THREADS` and `SBA_SIMD_ISA`).
    pub fn from_weights(weights: &AzNetWeights) -> Result<Self, String> {
        let isa = Isa::detect();
        let threads = std::env::var("SBA_CPU_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(1)
            });
        Self::from_weights_with(weights, isa, threads)
    }

    /// Build with an explicit [`Isa`] and thread count (useful for benchmarks & tests).
    pub fn from_weights_with(
        weights: &AzNetWeights,
        isa: Isa,
        num_threads: usize,
    ) -> Result<Self, String> {
        Self::from_weights_opts(weights, isa, num_threads, use_winograd_env())
    }

    /// Build with explicit [`Isa`], thread count, and Winograd `F(2×2, 3×3)` toggle.
    pub fn from_weights_opts(
        weights: &AzNetWeights,
        isa: Isa,
        num_threads: usize,
        winograd: bool,
    ) -> Result<Self, String> {
        if !isa.is_supported() {
            return Err(format!(
                "SIMD ISA {} is unsupported on this CPU",
                isa.name()
            ));
        }
        validate_simd_weights(weights)?;
        let nr = isa.nr();
        if winograd && weights.blocks > 0 {
            let mr = isa.mr();
            let groups = WINO_TILE_BATCH.div_ceil(mr);
            AlignedVec::checked_len(&[16, groups, mr, weights.channels])
                .ok_or_else(|| String::from("Winograd scratch exceeds addressable size"))?;
        }
        let conv_in = PackedWeights::from_conv3x3(&weights.conv_in, nr)?;
        let mut res_blocks = Vec::with_capacity(weights.res_blocks.len());
        for blk in &weights.res_blocks {
            let (conv1, conv2) = if winograd {
                (
                    PackedConv3x3::Winograd(PackedWinograd::from_conv3x3(&blk.conv1, nr)?),
                    PackedConv3x3::Winograd(PackedWinograd::from_conv3x3(&blk.conv2, nr)?),
                )
            } else {
                (
                    PackedConv3x3::Direct(PackedWeights::from_conv3x3(&blk.conv1, nr)?),
                    PackedConv3x3::Direct(PackedWeights::from_conv3x3(&blk.conv2, nr)?),
                )
            };
            res_blocks.push(PackedResBlock { conv1, conv2 });
        }
        let head_dual =
            PackedWeights::from_dual_head_1x1(&weights.pol_conv, &weights.val_conv, nr)?;
        let pol_fc = PackedWeights::from_head_linear_permuted(&weights.pol_fc, nr);
        let val_fc1 = PackedWeights::from_head_linear_permuted(&weights.val_fc1, nr);
        let mut val_fc2_weight = [0.0f32; 64];
        val_fc2_weight.copy_from_slice(&weights.val_fc2.weight);
        let val_fc2_bias = weights.val_fc2.bias[0];

        let pool = ThreadPool::new(num_threads);
        let actual_threads = pool.num_threads();
        let mode_tag = if winograd { " Winograd" } else { "" };
        let device_label = format!("{}{} ({}T)", isa.name(), mode_tag, actual_threads);

        Ok(Self {
            isa,
            channels: weights.channels,
            blocks: weights.blocks,
            device_label,
            pool,
            conv_in,
            res_blocks,
            head_dual,
            pol_fc,
            val_fc1,
            val_fc2_weight,
            val_fc2_bias,
            scratch: Scratch::new(actual_threads),
            profile: false,
            last_profile: Vec::new(),
        })
    }

    pub fn isa(&self) -> Isa {
        self.isa
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    pub fn blocks(&self) -> usize {
        self.blocks
    }

    pub fn device_name(&self) -> &str {
        &self.device_label
    }

    pub fn set_profile(&mut self, enable: bool) {
        self.profile = enable;
        if !enable {
            self.last_profile.clear();
        }
    }

    pub fn profile_ms(&self) -> &[(String, f64)] {
        &self.last_profile
    }

    /// Flat `[N * 324]` NCHW forward matching `VulkanNet::forward_flat`.
    pub fn forward_flat(&mut self, input: &[f32]) -> Result<(Vec<f32>, Vec<f32>), String> {
        let (planes, rem) = input.as_chunks::<324>();
        if !rem.is_empty() {
            return Err(format!(
                "flat input length {} is not a multiple of 324",
                input.len()
            ));
        }
        self.forward_batch(planes)
    }

    /// Batched forward pass: NCHW `[N, 4, 9, 9]` planes in, raw policy logits
    /// `[N * 81]` and `tanh` values `[N]` out.
    pub fn forward_batch(&mut self, planes: &[[f32; 324]]) -> Result<(Vec<f32>, Vec<f32>), String> {
        let n = planes.len();
        if n == 0 {
            return Ok((Vec::new(), Vec::new()));
        }

        let c = self.channels;
        let [m_spatial, activations, head, flat, hidden] = Scratch::batch_lengths(n, c)?;
        let prof = self.profile;
        if prof {
            self.last_profile.clear();
        }
        let isa = self.isa;
        let mr = isa.mr();

        self.scratch.buf_a.ensure_len(activations);
        self.scratch.buf_b.ensure_len(activations);
        self.scratch.head_dual.ensure_len(head);
        self.scratch.pol_flat.ensure_len(flat);
        self.scratch.val_flat.ensure_len(flat);
        self.scratch.val_hidden.ensure_len(hidden);

        // 1. Stem: conv_in (NCHW 4 -> NHWC C) + ReLU
        let t0 = prof.then(Instant::now);
        run_gemm_parallel(
            &self.pool,
            isa,
            m_spatial,
            &self.conv_in,
            ResidualMode::None,
            &mut self.scratch.buf_a[..m_spatial * c],
            &mut self.scratch.a_packs,
            true,
            |m0, rem_m, a_pack| pack_a_conv_in_nchw4(planes, m0, rem_m, mr, a_pack),
        );
        if let Some(t) = t0 {
            self.last_profile
                .push((String::from("conv_in"), t.elapsed().as_secs_f64() * 1e3));
        }

        // 2. Residual tower: conv1(+ReLU) writes into buf_b, then conv2 reads buf_b
        //    and adds buf_a in place (+ReLU) without allocating a third tensor.
        for (idx, blk) in self.res_blocks.iter().enumerate() {
            let t1 = prof.then(Instant::now);
            let buf_a_slice: &[f32] = &self.scratch.buf_a[..m_spatial * c];
            let buf_b_slice: &mut [f32] = &mut self.scratch.buf_b[..m_spatial * c];
            match &blk.conv1 {
                PackedConv3x3::Direct(w) => run_gemm_parallel(
                    &self.pool,
                    isa,
                    m_spatial,
                    w,
                    ResidualMode::None,
                    buf_b_slice,
                    &mut self.scratch.a_packs,
                    true,
                    |m0, rem_m, a_pack| pack_a_conv3x3_nhwc(buf_a_slice, c, m0, rem_m, mr, a_pack),
                ),
                PackedConv3x3::Winograd(w) => run_winograd_conv3x3_parallel(
                    &self.pool,
                    isa,
                    n,
                    w,
                    buf_a_slice,
                    ResidualMode::None,
                    buf_b_slice,
                    &mut self.scratch.win_vs,
                    &mut self.scratch.win_ms,
                    true,
                ),
            }
            if let Some(t) = t1 {
                self.last_profile
                    .push((format!("b{idx}_conv1"), t.elapsed().as_secs_f64() * 1e3));
            }

            let t2 = prof.then(Instant::now);
            let buf_b_ro: &[f32] = &self.scratch.buf_b[..m_spatial * c];
            let buf_a_out: &mut [f32] = &mut self.scratch.buf_a[..m_spatial * c];
            match &blk.conv2 {
                PackedConv3x3::Direct(w) => run_gemm_parallel(
                    &self.pool,
                    isa,
                    m_spatial,
                    w,
                    ResidualMode::InPlace,
                    buf_a_out,
                    &mut self.scratch.a_packs,
                    true,
                    |m0, rem_m, a_pack| pack_a_conv3x3_nhwc(buf_b_ro, c, m0, rem_m, mr, a_pack),
                ),
                PackedConv3x3::Winograd(w) => run_winograd_conv3x3_parallel(
                    &self.pool,
                    isa,
                    n,
                    w,
                    buf_b_ro,
                    ResidualMode::InPlace,
                    buf_a_out,
                    &mut self.scratch.win_vs,
                    &mut self.scratch.win_ms,
                    true,
                ),
            }
            if let Some(t) = t2 {
                self.last_profile
                    .push((format!("b{idx}_conv2"), t.elapsed().as_secs_f64() * 1e3));
            }
        }

        // 3. Fused dual 1×1 head conv (C -> 16) + ReLU
        let th = prof.then(Instant::now);
        let x_ro: &[f32] = &self.scratch.buf_a[..m_spatial * c];
        let head_out: &mut [f32] = &mut self.scratch.head_dual[..m_spatial * 16];
        run_gemm_parallel(
            &self.pool,
            isa,
            m_spatial,
            &self.head_dual,
            ResidualMode::None,
            head_out,
            &mut self.scratch.a_packs,
            true,
            |m0, rem_m, a_pack| pack_a_rowmajor(x_ro, c, m0, rem_m, mr, a_pack),
        );

        // Deinterleave `[N*81, 16]` -> `pol_flat[N, 648]` and `val_flat[N, 648]`
        // in NHWC `[81, 8]` order (matching our pre-permuted FC weights).
        for cell in 0..m_spatial {
            let src = &self.scratch.head_dual[cell * 16..(cell + 1) * 16];
            self.scratch.pol_flat[cell * 8..(cell + 1) * 8].copy_from_slice(&src[..8]);
            self.scratch.val_flat[cell * 8..(cell + 1) * 8].copy_from_slice(&src[8..16]);
        }
        if let Some(t) = th {
            self.last_profile
                .push((String::from("head_conv"), t.elapsed().as_secs_f64() * 1e3));
        }

        // 4. Policy FC (648 -> 81, raw logits) & Value FC1 (648 -> 64 + ReLU)
        let tfc = prof.then(Instant::now);
        let mut logits = vec![0.0f32; n * BOARD_CELLS];
        let pol_ro: &[f32] = &self.scratch.pol_flat[..n * 648];
        run_gemm_parallel(
            &self.pool,
            isa,
            n,
            &self.pol_fc,
            ResidualMode::None,
            &mut logits,
            &mut self.scratch.a_packs,
            false,
            |m0, rem_m, a_pack| pack_a_rowmajor(pol_ro, 648, m0, rem_m, mr, a_pack),
        );

        let val_ro: &[f32] = &self.scratch.val_flat[..n * 648];
        let val_hid: &mut [f32] = &mut self.scratch.val_hidden[..n * 64];
        run_gemm_parallel(
            &self.pool,
            isa,
            n,
            &self.val_fc1,
            ResidualMode::None,
            val_hid,
            &mut self.scratch.a_packs,
            true,
            |m0, rem_m, a_pack| pack_a_rowmajor(val_ro, 648, m0, rem_m, mr, a_pack),
        );

        // 5. Value FC2 (64 -> 1 + tanh)
        let mut values = Vec::with_capacity(n);
        for row in 0..n {
            let h = &self.scratch.val_hidden[row * 64..(row + 1) * 64];
            let mut acc0 = 0.0f32;
            let mut acc1 = 0.0f32;
            let mut acc2 = 0.0f32;
            let mut acc3 = 0.0f32;
            let mut i = 0;
            while i < 64 {
                acc0 = h[i].mul_add(self.val_fc2_weight[i], acc0);
                acc1 = h[i + 1].mul_add(self.val_fc2_weight[i + 1], acc1);
                acc2 = h[i + 2].mul_add(self.val_fc2_weight[i + 2], acc2);
                acc3 = h[i + 3].mul_add(self.val_fc2_weight[i + 3], acc3);
                i += 4;
            }
            let sum = self.val_fc2_bias + (acc0 + acc1) + (acc2 + acc3);
            values.push(sum.tanh());
        }
        if let Some(t) = tfc {
            self.last_profile
                .push((String::from("head_fc"), t.elapsed().as_secs_f64() * 1e3));
        }

        Ok((logits, values))
    }
}

impl BatchNet for SimdNet {
    fn forward(&mut self, planes: &[[f32; 324]]) -> Result<NetRows, String> {
        let n = planes.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let (logits, values) = self.forward_batch(planes)?;
        Ok((0..n)
            .map(|i| {
                let mut arr = [0.0f32; 81];
                arr.copy_from_slice(&logits[i * 81..(i + 1) * 81]);
                (arr, values[i])
            })
            .collect())
    }
}

/// Direct single-caller [`Evaluator`] wrapper for `sba_debug` when using `simd`.
pub struct SimdEvaluator {
    net: SimdNet,
}

impl SimdEvaluator {
    pub fn from_safetensors(bytes: &[u8]) -> Result<Self, String> {
        Ok(Self {
            net: SimdNet::from_safetensors(bytes)?,
        })
    }

    pub fn from_weights(weights: &AzNetWeights) -> Result<Self, String> {
        Ok(Self {
            net: SimdNet::from_weights(weights)?,
        })
    }

    pub fn net_mut(&mut self) -> &mut SimdNet {
        &mut self.net
    }

    pub fn device_name(&self) -> &str {
        self.net.device_name()
    }
}

impl Evaluator for SimdEvaluator {
    fn evaluate(&mut self, planes: [f32; 324]) -> Result<([f32; 81], f32), String> {
        let (logits, vals) = self.net.forward_batch(&[planes])?;
        let mut arr = [0.0f32; 81];
        arr.copy_from_slice(&logits[..81]);
        Ok((arr, vals[0]))
    }

    fn evaluate_batch(&mut self, planes: Vec<[f32; 324]>) -> Result<NetRows, String> {
        self.net.forward(&planes)
    }
}

// ---------------------------------------------------------------------------
// Parity & multi-ISA unit tests against `weights::AzNetWeights::forward_batch`
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::ResBlockWeights;
    use crate::weights::{ConvWeights, LinearWeights};

    struct Lcg(u64);
    impl Lcg {
        fn next_f32(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let bits = ((self.0 >> 40) as u32) as f32 / (1u32 << 24) as f32;
            (bits - 0.5) * 0.25
        }
    }

    fn synth_conv(rng: &mut Lcg, out_c: usize, in_c: usize, k: usize) -> ConvWeights {
        let mut weight = Vec::with_capacity(out_c * in_c * k * k);
        for _ in 0..out_c * in_c * k * k {
            weight.push(rng.next_f32());
        }
        let mut bias = Vec::with_capacity(out_c);
        for _ in 0..out_c {
            bias.push(rng.next_f32());
        }
        ConvWeights {
            out_channels: out_c,
            in_channels: in_c,
            kernel: k,
            weight,
            bias,
        }
    }

    fn synth_linear(rng: &mut Lcg, out_f: usize, in_f: usize) -> LinearWeights {
        let mut weight = Vec::with_capacity(out_f * in_f);
        for _ in 0..out_f * in_f {
            weight.push(rng.next_f32());
        }
        let mut bias = Vec::with_capacity(out_f);
        for _ in 0..out_f {
            bias.push(rng.next_f32());
        }
        LinearWeights {
            out_features: out_f,
            in_features: in_f,
            weight,
            bias,
        }
    }

    fn synth_weights(channels: usize, blocks: usize, seed: u64) -> AzNetWeights {
        let mut rng = Lcg(seed);
        let conv_in = synth_conv(&mut rng, channels, 4, 3);
        let mut res_blocks = Vec::with_capacity(blocks);
        for _ in 0..blocks {
            res_blocks.push(ResBlockWeights {
                conv1: synth_conv(&mut rng, channels, channels, 3),
                conv2: synth_conv(&mut rng, channels, channels, 3),
            });
        }
        AzNetWeights {
            channels,
            blocks,
            conv_in,
            res_blocks,
            pol_conv: synth_conv(&mut rng, 8, channels, 1),
            pol_fc: synth_linear(&mut rng, 81, 8 * 81),
            val_conv: synth_conv(&mut rng, 8, channels, 1),
            val_fc1: synth_linear(&mut rng, 64, 8 * 81),
            val_fc2: synth_linear(&mut rng, 1, 64),
        }
    }

    #[test]
    fn rejects_inconsistent_simd_weights_before_packing() {
        let mut weights = synth_weights(4, 1, 1);
        weights.channels = 3;
        assert!(SimdNet::from_weights_with(&weights, Isa::Scalar, 1)
            .err()
            .is_some_and(|err| err.contains("conv_in")));

        weights.channels = 4;
        weights.res_blocks[0].conv2.weight.pop();
        assert!(SimdNet::from_weights_opts(&weights, Isa::Scalar, 1, true)
            .err()
            .is_some_and(|err| err.contains("block 0: conv2")));

        let mut weights = synth_weights(4, 0, 1);
        weights.pol_fc.out_features = 82;
        assert!(SimdNet::from_weights_with(&weights, Isa::Scalar, 1)
            .err()
            .is_some_and(|err| err.contains("pol_fc")));
    }

    #[test]
    fn explicit_constructor_rejects_unsupported_isa() {
        let candidates = [
            #[cfg(target_arch = "x86_64")]
            Isa::Avx512F,
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2Fma,
            #[cfg(target_arch = "x86")]
            Isa::Avx2FmaX86,
            #[cfg(target_arch = "x86")]
            Isa::Sse2X86,
            #[cfg(target_arch = "aarch64")]
            Isa::NeonA64,
            Isa::Scalar,
        ];
        let weights = synth_weights(4, 0, 1);
        for isa in candidates.into_iter().filter(|isa| !isa.is_supported()) {
            assert!(SimdNet::from_weights_opts(&weights, isa, 1, false)
                .err()
                .is_some_and(|err| err.contains("unsupported on this CPU")));
        }
    }

    #[test]
    fn rejects_simd_allocation_size_overflow() {
        assert_eq!(
            Scratch::batch_lengths(1, 4).unwrap(),
            [81, 324, 1296, 648, 64]
        );
        assert!(Scratch::batch_lengths(usize::MAX, 4).is_err());
        assert!(Scratch::batch_lengths(1, usize::MAX).is_err());
        assert!(Scratch::batch_lengths(1, isize::MAX as usize / 81).is_err());
        assert!(AlignedVec::layout(usize::MAX / 4 + 1).is_none());
        assert_eq!(AlignedVec::zeroed(17).as_ptr().align_offset(ALIGN), 0);
    }

    fn synth_planes(n: usize, seed: u64) -> Vec<[f32; 324]> {
        let mut rng = Lcg(seed);
        (0..n)
            .map(|_| {
                let mut arr = [0.0f32; 324];
                for x in &mut arr {
                    *x = if rng.next_f32() > 0.0 { 1.0 } else { 0.0 };
                }
                arr
            })
            .collect()
    }

    fn assert_parity(weights: &AzNetWeights, planes: &[[f32; 324]], isa: Isa, threads: usize) {
        let (want_p, want_v) = weights.forward_batch(planes);
        let mut net = SimdNet::from_weights_with(weights, isa, threads).unwrap();
        let (got_p, got_v) = net.forward_batch(planes).unwrap();
        assert_eq!(got_p.len(), want_p.len());
        assert_eq!(got_v.len(), want_v.len());
        let max_p = got_p
            .iter()
            .zip(&want_p)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_v = got_v
            .iter()
            .zip(&want_v)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_p < 1e-4,
            "isa={isa:?} threads={threads} n={} policy max_err={max_p:.3e}",
            planes.len()
        );
        assert!(
            max_v < 1e-4,
            "isa={isa:?} threads={threads} n={} value max_err={max_v:.3e}",
            planes.len()
        );
    }

    #[test]
    fn parity_detected_isa_and_scalar_standard_shape() {
        let weights = synth_weights(64, 2, 0x1234_5678);
        let detected = Isa::detect();
        for n in [1, 3, 9] {
            let planes = synth_planes(n, 0xDEAD_BEEF + n as u64);
            assert_parity(&weights, &planes, Isa::Scalar, 1);
            assert_parity(&weights, &planes, detected, 1);
            assert_parity(&weights, &planes, detected, 4);
        }
    }

    #[test]
    fn parity_non_multiple_channels_tail_handling() {
        // 20 is not a multiple of 32, 16, 12, or 8 — exercises every tail path.
        let weights = synth_weights(20, 1, 0x9988_7766);
        let planes = synth_planes(5, 0x5544_3322);
        assert_parity(&weights, &planes, Isa::Scalar, 2);
        assert_parity(&weights, &planes, Isa::detect(), 4);
    }

    #[test]
    fn parity_all_host_isas() {
        let weights = synth_weights(36, 1, 0xCAFE_BABE);
        let planes = synth_planes(4, 0xFEED_FACE);
        assert_parity(&weights, &planes, Isa::Scalar, 2);
        #[cfg(target_arch = "x86_64")]
        {
            assert_parity(&weights, &planes, Isa::Sse2X64, 2);
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                assert_parity(&weights, &planes, Isa::Avx2Fma, 2);
            }
            if std::arch::is_x86_feature_detected!("avx512f") {
                assert_parity(&weights, &planes, Isa::Avx512F, 2);
            }
        }
        #[cfg(target_arch = "x86")]
        {
            if std::arch::is_x86_feature_detected!("sse2") {
                assert_parity(&weights, &planes, Isa::Sse2X86, 2);
            }
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                assert_parity(&weights, &planes, Isa::Avx2FmaX86, 2);
            }
        }
        #[cfg(target_arch = "aarch64")]
        if Isa::NeonA64.is_supported() {
            assert_parity(&weights, &planes, Isa::NeonA64, 2);
        }
    }

    #[test]
    fn parity_winograd_and_direct_modes() {
        // 35 boards = 875 tiles, exercising multiple WINO_TILE_BATCH (48) chunks and MR tails.
        let weights = synth_weights(32, 2, 0x1357_9BDF);
        let planes = synth_planes(35, 0x2468_ACE0);
        let (want_p, want_v) = weights.forward_batch(&planes);
        for winograd in [false, true] {
            let mut net = SimdNet::from_weights_opts(&weights, Isa::detect(), 4, winograd).unwrap();
            let (got_p, got_v) = net.forward_batch(&planes).unwrap();
            let max_p = got_p
                .iter()
                .zip(&want_p)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let max_v = got_v
                .iter()
                .zip(&want_v)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_p < 1e-4 && max_v < 1e-4,
                "winograd={winograd} policy_err={max_p:.3e} value_err={max_v:.3e}"
            );
        }
    }

    #[test]
    fn empty_batch_and_traits() {
        let weights = synth_weights(16, 1, 42);
        let mut net = SimdNet::from_weights(&weights).unwrap();
        let (p, v) = net.forward_batch(&[]).unwrap();
        assert!(p.is_empty() && v.is_empty());
        assert!(net.forward(&[]).unwrap().is_empty());

        let mut eval = SimdEvaluator::from_weights(&weights).unwrap();
        let planes = synth_planes(2, 99);
        let rows = eval.evaluate_batch(planes.clone()).unwrap();
        let (p0, v0) = eval.evaluate(planes[0]).unwrap();
        assert_eq!(rows.len(), 2);
        assert!((rows[0].1 - v0).abs() < 1e-6);
        assert!((rows[0].0[0] - p0[0]).abs() < 1e-6);
    }
}
