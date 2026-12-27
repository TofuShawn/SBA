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

use crate::search::Evaluator;
use crate::weights::{load_folded, AzNetWeights, ConvWeights, LinearWeights};
use crate::worker::{BatchNet, NetRows};
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::cell::UnsafeCell;
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

const ALIGN: usize = 64;
const MAX_MR: usize = 8;
const MAX_NR: usize = 32;
const BOARD_CELLS: usize = 81;
const WINO_TILES_PER_BOARD: usize = 25; // 5x5 tiles of 2x2 covering 9x9
const WINO_TILE_BATCH: usize = 48; // 2 * lcm(8, 6, 4); per-thread win_v+win_m = 786 KB (L2-resident)

// ---------------------------------------------------------------------------
// 64-byte aligned f32 buffer (zero cache-line splits for AVX2/AVX-512/NEON)
// ---------------------------------------------------------------------------

struct AlignedVec {
    ptr: NonNull<f32>,
    len: usize,
    cap: usize,
}

// SAFETY: `AlignedVec` exclusively owns its heap allocation, just like `Vec<f32>`.
unsafe impl Send for AlignedVec {}
unsafe impl Sync for AlignedVec {}

impl AlignedVec {
    fn checked_len(dimensions: &[usize]) -> Option<usize> {
        let len = dimensions
            .iter()
            .try_fold(1usize, |len, &dim| len.checked_mul(dim))?;
        Self::layout(len)?;
        Some(len)
    }

    fn new() -> Self {
        Self {
            ptr: NonNull::dangling(),
            len: 0,
            cap: 0,
        }
    }

    fn zeroed(len: usize) -> Self {
        let mut v = Self::new();
        v.resize_zeroed(len);
        v
    }

    fn resize_zeroed(&mut self, new_len: usize) {
        if new_len <= self.cap {
            if new_len > 0 {
                // SAFETY: `new_len <= self.cap` and `self.ptr` is valid for `self.cap` f32s.
                unsafe {
                    std::ptr::write_bytes(self.ptr.as_ptr(), 0, new_len);
                }
            }
            self.len = new_len;
            return;
        }
        let cap = new_len
            .checked_add(15)
            .expect("aligned f32 buffer capacity overflow")
            / 16
            * 16;
        let layout = Self::layout(cap).expect("aligned f32 buffer layout overflow");
        self.dealloc_buf();
        // SAFETY: `cap > 0` and `ALIGN` is a power of two >= align_of::<f32>().
        let raw = unsafe { alloc_zeroed(layout) as *mut f32 };
        let Some(ptr) = NonNull::new(raw) else {
            std::alloc::handle_alloc_error(layout);
        };
        self.ptr = ptr;
        self.len = new_len;
        self.cap = cap;
    }

    fn ensure_len(&mut self, new_len: usize) {
        if new_len <= self.cap {
            self.len = new_len;
            return;
        }
        self.resize_zeroed(new_len);
    }

    #[inline]
    fn layout(cap: usize) -> Option<Layout> {
        let bytes = cap.checked_mul(std::mem::size_of::<f32>())?;
        Layout::from_size_align(bytes, ALIGN).ok()
    }

    fn dealloc_buf(&mut self) {
        if self.cap > 0 {
            let layout = Self::layout(self.cap).expect("allocated buffer layout remains valid");
            // SAFETY: `self.ptr` was allocated with `Self::layout(self.cap)`.
            unsafe {
                dealloc(self.ptr.as_ptr() as *mut u8, layout);
            }
            self.ptr = NonNull::dangling();
            self.cap = 0;
            self.len = 0;
        }
    }
}

impl Drop for AlignedVec {
    fn drop(&mut self) {
        self.dealloc_buf();
    }
}

impl Deref for AlignedVec {
    type Target = [f32];
    #[inline]
    fn deref(&self) -> &[f32] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: `self.ptr` is valid for `self.len` initialized f32s.
            unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
        }
    }
}

impl DerefMut for AlignedVec {
    #[inline]
    fn deref_mut(&mut self) -> &mut [f32] {
        if self.len == 0 {
            &mut []
        } else {
            // SAFETY: `self.ptr` is uniquely owned and valid for `self.len` f32s.
            unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
        }
    }
}

// ---------------------------------------------------------------------------
// Zero-dependency spin-park ThreadPool
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct TaskDesc {
    func: unsafe fn(*const (), usize, usize),
    ctx: *const (),
    active_threads: usize,
}

// SAFETY: `parallel_for` blocks until all workers finish the task before
// returning, guaranteeing `ctx` outlives every worker invocation.
unsafe impl Send for TaskDesc {}

struct WorkerGate {
    epoch: AtomicU64,
    mu: Mutex<u64>,
    cv: Condvar,
}

struct PoolShared {
    task: UnsafeCell<Option<TaskDesc>>,
    gates: Vec<WorkerGate>,
    done_mu: Mutex<()>,
    cv_done: Condvar,
    remaining: AtomicUsize,
    shutdown: AtomicBool,
}

// SAFETY: `task` is written exclusively by the coordinator before releasing each
// active worker's `WorkerGate::epoch`, and read only by woken workers before
// decrementing `remaining` to 0.
unsafe impl Sync for PoolShared {}

struct ThreadPool {
    shared: Arc<PoolShared>,
    workers: Vec<std::thread::JoinHandle<()>>,
    num_threads: usize,
}

impl ThreadPool {
    fn new(num_threads: usize) -> Self {
        let num_threads = num_threads.max(1);
        let gates = (1..num_threads)
            .map(|_| WorkerGate {
                epoch: AtomicU64::new(0),
                mu: Mutex::new(0),
                cv: Condvar::new(),
            })
            .collect();
        let shared = Arc::new(PoolShared {
            task: UnsafeCell::new(None),
            gates,
            done_mu: Mutex::new(()),
            cv_done: Condvar::new(),
            remaining: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
        });
        let mut workers = Vec::with_capacity(num_threads - 1);
        for tid in 1..num_threads {
            let s = Arc::clone(&shared);
            let handle = std::thread::Builder::new()
                .name(format!("sba-simd-{tid}"))
                .spawn(move || Self::worker_loop(s, tid))
                .expect("spawn simd worker thread");
            workers.push(handle);
        }
        Self {
            shared,
            workers,
            num_threads,
        }
    }

    fn worker_loop(shared: Arc<PoolShared>, tid: usize) {
        let gate = &shared.gates[tid - 1];
        let mut my_epoch = 0u64;
        loop {
            // Short spin before entering kernel wait keeps back-to-back layer
            // dispatch latency under ~1 us while idling at 0% CPU between waves.
            let mut next_epoch = my_epoch;
            for _ in 0..1024 {
                let cur = gate.epoch.load(Ordering::Acquire);
                if cur != my_epoch || shared.shutdown.load(Ordering::Acquire) {
                    next_epoch = cur;
                    break;
                }
                std::hint::spin_loop();
            }
            if next_epoch == my_epoch {
                let mut g = gate.mu.lock().unwrap();
                while *g == my_epoch && !shared.shutdown.load(Ordering::Acquire) {
                    g = gate.cv.wait(g).unwrap();
                }
                next_epoch = *g;
            }
            if shared.shutdown.load(Ordering::Acquire) {
                return;
            }
            my_epoch = next_epoch;
            // SAFETY: `gate.epoch` Acquire pairs with coordinator's Release after
            // writing `task`; coordinator waits for `remaining == 0` before returning.
            let task = unsafe { *shared.task.get() };
            if let Some(t) = task {
                unsafe {
                    (t.func)(t.ctx, tid, t.active_threads);
                }
            }
            if shared.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                let _guard = shared.done_mu.lock().unwrap();
                shared.cv_done.notify_one();
            }
        }
    }

    #[inline]
    fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Execute `f(tid, active_threads)` concurrently on `active_threads` threads
    /// (including the calling thread as `tid = 0`) and wait until all finish.
    fn parallel_for<F: Fn(usize, usize) + Sync>(&self, max_useful: usize, f: F) {
        let active = max_useful.clamp(1, self.num_threads);
        if active == 1 || self.workers.is_empty() {
            f(0, 1);
            return;
        }
        unsafe fn trampoline<F: Fn(usize, usize) + Sync>(
            ctx: *const (),
            tid: usize,
            active: usize,
        ) {
            let func = &*(ctx as *const F);
            func(tid, active);
        }

        let wake_workers = active - 1;
        // SAFETY: No workers are running until their per-worker gate epoch is bumped below.
        unsafe {
            *self.shared.task.get() = Some(TaskDesc {
                func: trampoline::<F>,
                ctx: (&f as *const F) as *const (),
                active_threads: active,
            });
        }
        self.shared.remaining.store(wake_workers, Ordering::Release);
        for gate in &self.shared.gates[..wake_workers] {
            let mut g = gate.mu.lock().unwrap();
            *g = g.wrapping_add(1);
            gate.epoch.store(*g, Ordering::Release);
            gate.cv.notify_one();
        }

        // Calling thread executes slice 0 immediately.
        f(0, active);

        // Spin briefly, then park until all woken background workers complete.
        for _ in 0..512 {
            if self.shared.remaining.load(Ordering::Acquire) == 0 {
                return;
            }
            std::hint::spin_loop();
        }
        let mut guard = self.shared.done_mu.lock().unwrap();
        while self.shared.remaining.load(Ordering::Acquire) > 0 {
            guard = self.shared.cv_done.wait(guard).unwrap();
        }
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        for gate in &self.shared.gates {
            let mut g = gate.mu.lock().unwrap();
            *g = g.wrapping_add(1);
            gate.epoch.store(*g, Ordering::Release);
            gate.cv.notify_one();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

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
// Pre-packed B weight panels: [panels, K, NR] + padded bias [panels * NR]
// ---------------------------------------------------------------------------

struct PackedWeights {
    k: usize,
    n_out: usize,
    nr: usize,
    panels: usize,
    /// Layout: `b[(panel * k + p) * nr + lane]`, 64-byte aligned.
    b: AlignedVec,
    /// Length `panels * nr` (tail padded with 0.0).
    bias: AlignedVec,
}

impl PackedWeights {
    fn from_conv3x3(conv: &ConvWeights, nr: usize) -> Result<Self, String> {
        let c_out = conv.out_channels;
        let c_in = conv.in_channels;
        assert_eq!(conv.kernel, 3);
        let k = 9 * c_in;
        let panels = c_out.div_ceil(nr);
        let len = AlignedVec::checked_len(&[panels, k, nr])
            .ok_or_else(|| String::from("packed 3x3 convolution exceeds addressable size"))?;
        let mut b = AlignedVec::zeroed(len);
        let mut bias = AlignedVec::zeroed(panels * nr);
        bias[..c_out].copy_from_slice(&conv.bias);

        for p_idx in 0..panels {
            let oc_base = p_idx * nr;
            let panel_off = p_idx * k * nr;
            for tap in 0..9 {
                for ic in 0..c_in {
                    let k_idx = tap * c_in + ic;
                    let dst = panel_off + k_idx * nr;
                    for lane in 0..nr {
                        let oc = oc_base + lane;
                        if oc < c_out {
                            b[dst + lane] = conv.weight[(oc * c_in + ic) * 9 + tap];
                        }
                    }
                }
            }
        }
        Ok(Self {
            k,
            n_out: c_out,
            nr,
            panels,
            b,
            bias,
        })
    }

    /// Stack `pol_conv` (`C -> 8`) and `val_conv` (`C -> 8`) into one `C -> 16` 1×1 GEMM.
    fn from_dual_head_1x1(pol: &ConvWeights, val: &ConvWeights, nr: usize) -> Result<Self, String> {
        assert_eq!(pol.kernel, 1);
        assert_eq!(val.kernel, 1);
        assert_eq!(pol.in_channels, val.in_channels);
        assert_eq!(pol.out_channels, 8);
        assert_eq!(val.out_channels, 8);

        let c_in = pol.in_channels;
        let c_out: usize = 16;
        let panels = c_out.div_ceil(nr);
        let len = AlignedVec::checked_len(&[panels, c_in, nr])
            .ok_or_else(|| String::from("packed head convolution exceeds addressable size"))?;
        let mut b = AlignedVec::zeroed(len);
        let mut bias = AlignedVec::zeroed(panels * nr);
        bias[..8].copy_from_slice(&pol.bias);
        bias[8..16].copy_from_slice(&val.bias);

        for p_idx in 0..panels {
            let oc_base = p_idx * nr;
            let panel_off = p_idx * c_in * nr;
            for ic in 0..c_in {
                let dst = panel_off + ic * nr;
                for lane in 0..nr {
                    let oc = oc_base + lane;
                    if oc < 8 {
                        b[dst + lane] = pol.weight[oc * c_in + ic];
                    } else if oc < 16 {
                        b[dst + lane] = val.weight[(oc - 8) * c_in + ic];
                    }
                }
            }
        }
        Ok(Self {
            k: c_in,
            n_out: c_out,
            nr,
            panels,
            b,
            bias,
        })
    }

    /// Pack a `LinearWeights` (`[out, 648]`) while permuting input columns from
    /// PyTorch NCHW `[8, 81]` (`ch * 81 + cell`) into NHWC `[81, 8]` (`cell * 8 + ch`).
    fn from_head_linear_permuted(lin: &LinearWeights, nr: usize) -> Self {
        assert_eq!(lin.in_features, 8 * BOARD_CELLS);
        let k = lin.in_features;
        let n_out = lin.out_features;
        let panels = n_out.div_ceil(nr);
        let mut b = AlignedVec::zeroed(panels * k * nr);
        let mut bias = AlignedVec::zeroed(panels * nr);
        bias[..n_out].copy_from_slice(&lin.bias);

        for p_idx in 0..panels {
            let oc_base = p_idx * nr;
            let panel_off = p_idx * k * nr;
            for cell in 0..BOARD_CELLS {
                for ch in 0..8 {
                    let k_nhwc = cell * 8 + ch;
                    let k_nchw = ch * BOARD_CELLS + cell;
                    let dst = panel_off + k_nhwc * nr;
                    for lane in 0..nr {
                        let oc = oc_base + lane;
                        if oc < n_out {
                            b[dst + lane] = lin.weight[oc * k + k_nchw];
                        }
                    }
                }
            }
        }
        Self {
            k,
            n_out,
            nr,
            panels,
            b,
            bias,
        }
    }
}

struct PackedWinograd {
    c_in: usize,
    c_out: usize,
    nr: usize,
    panels: usize,
    /// 16 frequency planes of `[panels, c_in, nr]`, 64-byte aligned.
    u: AlignedVec,
    /// Output bias `[c_out]` applied during the inverse output transform.
    bias: AlignedVec,
}

impl PackedWinograd {
    /// Pre-transform 3×3 filter weights `g` into Winograd `F(2×2, 3×3)` domain
    /// `U = G g G^T` (4×4) and pack each of the 16 frequency planes into
    /// `[panels, c_in, nr]` for the active ISA's micro-kernel.
    fn from_conv3x3(conv: &ConvWeights, nr: usize) -> Result<Self, String> {
        assert_eq!(conv.kernel, 3);
        let c_out = conv.out_channels;
        let c_in = conv.in_channels;
        let panels = c_out.div_ceil(nr);
        let len = AlignedVec::checked_len(&[16, panels, c_in, nr])
            .ok_or_else(|| String::from("packed Winograd convolution exceeds addressable size"))?;
        let plane_stride = len / 16;
        let mut u = AlignedVec::zeroed(len);
        let mut bias = AlignedVec::zeroed(c_out);
        bias[..c_out].copy_from_slice(&conv.bias);

        for oc in 0..c_out {
            let p_idx = oc / nr;
            let lane = oc % nr;
            let panel_off = p_idx * c_in * nr;
            for ic in 0..c_in {
                let base = (oc * c_in + ic) * 9;
                let g = [
                    [
                        conv.weight[base],
                        conv.weight[base + 1],
                        conv.weight[base + 2],
                    ],
                    [
                        conv.weight[base + 3],
                        conv.weight[base + 4],
                        conv.weight[base + 5],
                    ],
                    [
                        conv.weight[base + 6],
                        conv.weight[base + 7],
                        conv.weight[base + 8],
                    ],
                ];
                // t = G * g (4×3)
                let mut t = [[0.0f32; 3]; 4];
                for j in 0..3 {
                    let g0 = g[0][j];
                    let g1 = g[1][j];
                    let g2 = g[2][j];
                    t[0][j] = g0;
                    t[1][j] = 0.5 * (g0 + g1 + g2);
                    t[2][j] = 0.5 * (g0 - g1 + g2);
                    t[3][j] = g2;
                }
                // U = t * G^T (4×4)
                let col_off = panel_off + ic * nr + lane;
                for (r, tr) in t.iter().enumerate() {
                    let t0 = tr[0];
                    let t1 = tr[1];
                    let t2 = tr[2];
                    let row = [t0, 0.5 * (t0 + t1 + t2), 0.5 * (t0 - t1 + t2), t2];
                    for (c, &val) in row.iter().enumerate() {
                        let s = r * 4 + c;
                        u[s * plane_stride + col_off] = val;
                    }
                }
            }
        }
        Ok(Self {
            c_in,
            c_out,
            nr,
            panels,
            u,
            bias,
        })
    }
}

enum PackedConv3x3 {
    Direct(PackedWeights),
    Winograd(PackedWinograd),
}

struct PackedResBlock {
    conv1: PackedConv3x3,
    conv2: PackedConv3x3,
}

fn use_winograd_env() -> bool {
    std::env::var("SBA_SIMD_WINOGRAD")
        .map(|v| {
            !matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "off" | "no"
            )
        })
        .unwrap_or(true)
}

// ---------------------------------------------------------------------------
// Micro-kernel dispatch & architecture-specific implementations
// ---------------------------------------------------------------------------

/// Invoke the active ISA's `MR × NR` micro-kernel on a full `MR × NR` output block
/// (or a `rem_m × rem_n` tail block via stack staging).
///
/// # Safety
/// - `a_pack` must point to at least `k * mr` valid f32s.
/// - `b_panel` must point to at least `k * nr` valid f32s.
/// - `bias` must point to at least `nr` valid f32s.
/// - `out` (and `residual` if `Some`) must be valid for `rem_m` rows of stride
///   `ldc` with at least `rem_n` elements per row.
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn run_microkernel(
    isa: Isa,
    k: usize,
    a_pack: *const f32,
    b_panel: *const f32,
    bias: *const f32,
    residual: Option<*const f32>,
    out: *mut f32,
    ldc: usize,
    rem_m: usize,
    rem_n: usize,
    relu: bool,
) {
    let mr = isa.mr();
    let nr = isa.nr();
    if rem_m == mr && rem_n == nr {
        dispatch_full_microkernel(isa, k, a_pack, b_panel, bias, residual, out, ldc, relu);
    } else {
        let mut tmp_out = [0.0f32; MAX_MR * MAX_NR];
        let mut tmp_res = [0.0f32; MAX_MR * MAX_NR];
        let res_ptr = if let Some(res) = residual {
            for r in 0..rem_m {
                std::ptr::copy_nonoverlapping(
                    res.add(r * ldc),
                    tmp_res.as_mut_ptr().add(r * nr),
                    rem_n,
                );
            }
            Some(tmp_res.as_ptr())
        } else {
            None
        };
        dispatch_full_microkernel(
            isa,
            k,
            a_pack,
            b_panel,
            bias,
            res_ptr,
            tmp_out.as_mut_ptr(),
            nr,
            relu,
        );
        for r in 0..rem_m {
            std::ptr::copy_nonoverlapping(tmp_out.as_ptr().add(r * nr), out.add(r * ldc), rem_n);
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn dispatch_full_microkernel(
    isa: Isa,
    k: usize,
    a_pack: *const f32,
    b_panel: *const f32,
    bias: *const f32,
    residual: Option<*const f32>,
    out: *mut f32,
    ldc: usize,
    relu: bool,
) {
    match isa {
        #[cfg(target_arch = "x86_64")]
        Isa::Avx512F => {
            microkernel_8x32_avx512(k, a_pack, b_panel, bias, residual, out, ldc, relu);
        }
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2Fma => {
            microkernel_6x16_avx2_asm(k, a_pack, b_panel, bias, residual, out, ldc, relu);
        }
        #[cfg(target_arch = "x86_64")]
        Isa::Sse2X64 => {
            microkernel_4x8_sse2_x64(k, a_pack, b_panel, bias, residual, out, ldc, relu);
        }
        #[cfg(target_arch = "x86")]
        Isa::Avx2FmaX86 => {
            microkernel_4x8_avx2_x86(k, a_pack, b_panel, bias, residual, out, ldc, relu);
        }
        #[cfg(target_arch = "x86")]
        Isa::Sse2X86 => {
            microkernel_2x8_sse2_x86(k, a_pack, b_panel, bias, residual, out, ldc, relu);
        }
        #[cfg(target_arch = "aarch64")]
        Isa::NeonA64 => {
            microkernel_8x12_neon(k, a_pack, b_panel, bias, residual, out, ldc, relu);
        }
        Isa::Scalar => {
            microkernel_4x4_scalar(k, a_pack, b_panel, bias, residual, out, ldc, relu);
        }
    }
}

// --- 1. x86_64 AVX-512F: 8×32 hand-pinned `core::arch::asm!` ({1to16} embedded broadcast) ---

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn microkernel_8x32_avx512(
    k: usize,
    mut a: *const f32,
    mut b: *const f32,
    bias: *const f32,
    residual: Option<*const f32>,
    out: *mut f32,
    ldc: usize,
    relu: bool,
) {
    use core::arch::{asm, x86_64::*};

    let b_lo = _mm512_loadu_ps(bias);
    let b_hi = _mm512_loadu_ps(bias.add(16));

    let (mut c00, mut c01) = (b_lo, b_hi);
    let (mut c10, mut c11) = (b_lo, b_hi);
    let (mut c20, mut c21) = (b_lo, b_hi);
    let (mut c30, mut c31) = (b_lo, b_hi);
    let (mut c40, mut c41) = (b_lo, b_hi);
    let (mut c50, mut c51) = (b_lo, b_hi);
    let (mut c60, mut c61) = (b_lo, b_hi);
    let (mut c70, mut c71) = (b_lo, b_hi);

    // 16 ZMM accumulators (zmm0..15) + 2 ZMM B-loads (zmm16..17).
    // Embedded EVEX memory broadcast `{1to16}` eliminates all 8 `vbroadcastss`
    // instructions per K-step: 2 loads + 16 FMAs = 512 FLOPs per K-step.
    let k2 = k >> 1;
    if k2 > 0 {
        asm!(
            "2:",
            "prefetcht0 [{b} + 512]",
            "prefetcht0 [{b} + 576]",
            // K-step 0
            "vmovups zmm16, [{b}]",
            "vmovups zmm17, [{b} + 64]",
            "vfmadd231ps zmm0,  zmm16, dword ptr [{a}]{{1to16}}",
            "vfmadd231ps zmm1,  zmm17, dword ptr [{a}]{{1to16}}",
            "vfmadd231ps zmm2,  zmm16, dword ptr [{a} + 4]{{1to16}}",
            "vfmadd231ps zmm3,  zmm17, dword ptr [{a} + 4]{{1to16}}",
            "vfmadd231ps zmm4,  zmm16, dword ptr [{a} + 8]{{1to16}}",
            "vfmadd231ps zmm5,  zmm17, dword ptr [{a} + 8]{{1to16}}",
            "vfmadd231ps zmm6,  zmm16, dword ptr [{a} + 12]{{1to16}}",
            "vfmadd231ps zmm7,  zmm17, dword ptr [{a} + 12]{{1to16}}",
            "vfmadd231ps zmm8,  zmm16, dword ptr [{a} + 16]{{1to16}}",
            "vfmadd231ps zmm9,  zmm17, dword ptr [{a} + 16]{{1to16}}",
            "vfmadd231ps zmm10, zmm16, dword ptr [{a} + 20]{{1to16}}",
            "vfmadd231ps zmm11, zmm17, dword ptr [{a} + 20]{{1to16}}",
            "vfmadd231ps zmm12, zmm16, dword ptr [{a} + 24]{{1to16}}",
            "vfmadd231ps zmm13, zmm17, dword ptr [{a} + 24]{{1to16}}",
            "vfmadd231ps zmm14, zmm16, dword ptr [{a} + 28]{{1to16}}",
            "vfmadd231ps zmm15, zmm17, dword ptr [{a} + 28]{{1to16}}",
            // K-step 1
            "vmovups zmm16, [{b} + 128]",
            "vmovups zmm17, [{b} + 192]",
            "vfmadd231ps zmm0,  zmm16, dword ptr [{a} + 32]{{1to16}}",
            "vfmadd231ps zmm1,  zmm17, dword ptr [{a} + 32]{{1to16}}",
            "vfmadd231ps zmm2,  zmm16, dword ptr [{a} + 36]{{1to16}}",
            "vfmadd231ps zmm3,  zmm17, dword ptr [{a} + 36]{{1to16}}",
            "vfmadd231ps zmm4,  zmm16, dword ptr [{a} + 40]{{1to16}}",
            "vfmadd231ps zmm5,  zmm17, dword ptr [{a} + 40]{{1to16}}",
            "vfmadd231ps zmm6,  zmm16, dword ptr [{a} + 44]{{1to16}}",
            "vfmadd231ps zmm7,  zmm17, dword ptr [{a} + 44]{{1to16}}",
            "vfmadd231ps zmm8,  zmm16, dword ptr [{a} + 48]{{1to16}}",
            "vfmadd231ps zmm9,  zmm17, dword ptr [{a} + 48]{{1to16}}",
            "vfmadd231ps zmm10, zmm16, dword ptr [{a} + 52]{{1to16}}",
            "vfmadd231ps zmm11, zmm17, dword ptr [{a} + 52]{{1to16}}",
            "vfmadd231ps zmm12, zmm16, dword ptr [{a} + 56]{{1to16}}",
            "vfmadd231ps zmm13, zmm17, dword ptr [{a} + 56]{{1to16}}",
            "vfmadd231ps zmm14, zmm16, dword ptr [{a} + 60]{{1to16}}",
            "vfmadd231ps zmm15, zmm17, dword ptr [{a} + 60]{{1to16}}",
            "add {a}, 64",
            "add {b}, 256",
            "dec {cnt}",
            "jnz 2b",
            a = inout(reg) a,
            b = inout(reg) b,
            cnt = inout(reg) k2 => _,
            inout("zmm0")  c00, inout("zmm1")  c01,
            inout("zmm2")  c10, inout("zmm3")  c11,
            inout("zmm4")  c20, inout("zmm5")  c21,
            inout("zmm6")  c30, inout("zmm7")  c31,
            inout("zmm8")  c40, inout("zmm9")  c41,
            inout("zmm10") c50, inout("zmm11") c51,
            inout("zmm12") c60, inout("zmm13") c61,
            inout("zmm14") c70, inout("zmm15") c71,
            out("zmm16") _, out("zmm17") _,
            options(nostack),
        );
    }

    if (k & 1) != 0 {
        asm!(
            "vmovups zmm16, [{b}]",
            "vmovups zmm17, [{b} + 64]",
            "vfmadd231ps zmm0,  zmm16, dword ptr [{a}]{{1to16}}",
            "vfmadd231ps zmm1,  zmm17, dword ptr [{a}]{{1to16}}",
            "vfmadd231ps zmm2,  zmm16, dword ptr [{a} + 4]{{1to16}}",
            "vfmadd231ps zmm3,  zmm17, dword ptr [{a} + 4]{{1to16}}",
            "vfmadd231ps zmm4,  zmm16, dword ptr [{a} + 8]{{1to16}}",
            "vfmadd231ps zmm5,  zmm17, dword ptr [{a} + 8]{{1to16}}",
            "vfmadd231ps zmm6,  zmm16, dword ptr [{a} + 12]{{1to16}}",
            "vfmadd231ps zmm7,  zmm17, dword ptr [{a} + 12]{{1to16}}",
            "vfmadd231ps zmm8,  zmm16, dword ptr [{a} + 16]{{1to16}}",
            "vfmadd231ps zmm9,  zmm17, dword ptr [{a} + 16]{{1to16}}",
            "vfmadd231ps zmm10, zmm16, dword ptr [{a} + 20]{{1to16}}",
            "vfmadd231ps zmm11, zmm17, dword ptr [{a} + 20]{{1to16}}",
            "vfmadd231ps zmm12, zmm16, dword ptr [{a} + 24]{{1to16}}",
            "vfmadd231ps zmm13, zmm17, dword ptr [{a} + 24]{{1to16}}",
            "vfmadd231ps zmm14, zmm16, dword ptr [{a} + 28]{{1to16}}",
            "vfmadd231ps zmm15, zmm17, dword ptr [{a} + 28]{{1to16}}",
            a = in(reg) a,
            b = in(reg) b,
            inout("zmm0")  c00, inout("zmm1")  c01,
            inout("zmm2")  c10, inout("zmm3")  c11,
            inout("zmm4")  c20, inout("zmm5")  c21,
            inout("zmm6")  c30, inout("zmm7")  c31,
            inout("zmm8")  c40, inout("zmm9")  c41,
            inout("zmm10") c50, inout("zmm11") c51,
            inout("zmm12") c60, inout("zmm13") c61,
            inout("zmm14") c70, inout("zmm15") c71,
            out("zmm16") _, out("zmm17") _,
            options(nostack, preserves_flags),
        );
    }

    let zero = _mm512_setzero_ps();
    let rows = [
        (c00, c01),
        (c10, c11),
        (c20, c21),
        (c30, c31),
        (c40, c41),
        (c50, c51),
        (c60, c61),
        (c70, c71),
    ];
    for (r, (mut lo, mut hi)) in rows.into_iter().enumerate() {
        let off = r * ldc;
        if let Some(res) = residual {
            lo = _mm512_add_ps(lo, _mm512_loadu_ps(res.add(off)));
            hi = _mm512_add_ps(hi, _mm512_loadu_ps(res.add(off + 16)));
        }
        if relu {
            lo = _mm512_max_ps(lo, zero);
            hi = _mm512_max_ps(hi, zero);
        }
        _mm512_storeu_ps(out.add(off), lo);
        _mm512_storeu_ps(out.add(off + 16), hi);
    }
}

// --- 2. x86_64 AVX2+FMA: 6×16 hand-pinned `core::arch::asm!` (2× K-unrolled) ---

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn microkernel_6x16_avx2_asm(
    k: usize,
    mut a: *const f32,
    mut b: *const f32,
    bias: *const f32,
    residual: Option<*const f32>,
    out: *mut f32,
    ldc: usize,
    relu: bool,
) {
    use core::arch::{asm, x86_64::*};

    let b_lo = _mm256_loadu_ps(bias);
    let b_hi = _mm256_loadu_ps(bias.add(8));

    let (mut c00, mut c01) = (b_lo, b_hi);
    let (mut c10, mut c11) = (b_lo, b_hi);
    let (mut c20, mut c21) = (b_lo, b_hi);
    let (mut c30, mut c31) = (b_lo, b_hi);
    let (mut c40, mut c41) = (b_lo, b_hi);
    let (mut c50, mut c51) = (b_lo, b_hi);

    let k2 = k >> 1;
    if k2 > 0 {
        asm!(
            "2:",
            "prefetcht0 [{b} + 384]",
            // K-step 0
            "vmovups ymm12, [{b}]",
            "vmovups ymm13, [{b} + 32]",
            "vbroadcastss ymm14, dword ptr [{a}]",
            "vbroadcastss ymm15, dword ptr [{a} + 4]",
            "vfmadd231ps ymm0,  ymm14, ymm12",
            "vfmadd231ps ymm1,  ymm14, ymm13",
            "vbroadcastss ymm14, dword ptr [{a} + 8]",
            "vfmadd231ps ymm2,  ymm15, ymm12",
            "vfmadd231ps ymm3,  ymm15, ymm13",
            "vbroadcastss ymm15, dword ptr [{a} + 12]",
            "vfmadd231ps ymm4,  ymm14, ymm12",
            "vfmadd231ps ymm5,  ymm14, ymm13",
            "vbroadcastss ymm14, dword ptr [{a} + 16]",
            "vfmadd231ps ymm6,  ymm15, ymm12",
            "vfmadd231ps ymm7,  ymm15, ymm13",
            "vbroadcastss ymm15, dword ptr [{a} + 20]",
            "vfmadd231ps ymm8,  ymm14, ymm12",
            "vfmadd231ps ymm9,  ymm14, ymm13",
            "vfmadd231ps ymm10, ymm15, ymm12",
            "vfmadd231ps ymm11, ymm15, ymm13",
            // K-step 1
            "vmovups ymm12, [{b} + 64]",
            "vmovups ymm13, [{b} + 96]",
            "vbroadcastss ymm14, dword ptr [{a} + 24]",
            "vbroadcastss ymm15, dword ptr [{a} + 28]",
            "vfmadd231ps ymm0,  ymm14, ymm12",
            "vfmadd231ps ymm1,  ymm14, ymm13",
            "vbroadcastss ymm14, dword ptr [{a} + 32]",
            "vfmadd231ps ymm2,  ymm15, ymm12",
            "vfmadd231ps ymm3,  ymm15, ymm13",
            "vbroadcastss ymm15, dword ptr [{a} + 36]",
            "vfmadd231ps ymm4,  ymm14, ymm12",
            "vfmadd231ps ymm5,  ymm14, ymm13",
            "vbroadcastss ymm14, dword ptr [{a} + 40]",
            "vfmadd231ps ymm6,  ymm15, ymm12",
            "vfmadd231ps ymm7,  ymm15, ymm13",
            "vbroadcastss ymm15, dword ptr [{a} + 44]",
            "vfmadd231ps ymm8,  ymm14, ymm12",
            "vfmadd231ps ymm9,  ymm14, ymm13",
            "vfmadd231ps ymm10, ymm15, ymm12",
            "vfmadd231ps ymm11, ymm15, ymm13",
            "add {a}, 48",
            "add {b}, 128",
            "dec {cnt}",
            "jnz 2b",
            a = inout(reg) a,
            b = inout(reg) b,
            cnt = inout(reg) k2 => _,
            inout("ymm0")  c00, inout("ymm1")  c01,
            inout("ymm2")  c10, inout("ymm3")  c11,
            inout("ymm4")  c20, inout("ymm5")  c21,
            inout("ymm6")  c30, inout("ymm7")  c31,
            inout("ymm8")  c40, inout("ymm9")  c41,
            inout("ymm10") c50, inout("ymm11") c51,
            out("ymm12") _, out("ymm13") _,
            out("ymm14") _, out("ymm15") _,
            options(nostack),
        );
    }

    if (k & 1) != 0 {
        asm!(
            "vmovups ymm12, [{b}]",
            "vmovups ymm13, [{b} + 32]",
            "vbroadcastss ymm14, dword ptr [{a}]",
            "vbroadcastss ymm15, dword ptr [{a} + 4]",
            "vfmadd231ps ymm0,  ymm14, ymm12",
            "vfmadd231ps ymm1,  ymm14, ymm13",
            "vbroadcastss ymm14, dword ptr [{a} + 8]",
            "vfmadd231ps ymm2,  ymm15, ymm12",
            "vfmadd231ps ymm3,  ymm15, ymm13",
            "vbroadcastss ymm15, dword ptr [{a} + 12]",
            "vfmadd231ps ymm4,  ymm14, ymm12",
            "vfmadd231ps ymm5,  ymm14, ymm13",
            "vbroadcastss ymm14, dword ptr [{a} + 16]",
            "vfmadd231ps ymm6,  ymm15, ymm12",
            "vfmadd231ps ymm7,  ymm15, ymm13",
            "vbroadcastss ymm15, dword ptr [{a} + 20]",
            "vfmadd231ps ymm8,  ymm14, ymm12",
            "vfmadd231ps ymm9,  ymm14, ymm13",
            "vfmadd231ps ymm10, ymm15, ymm12",
            "vfmadd231ps ymm11, ymm15, ymm13",
            a = in(reg) a,
            b = in(reg) b,
            inout("ymm0")  c00, inout("ymm1")  c01,
            inout("ymm2")  c10, inout("ymm3")  c11,
            inout("ymm4")  c20, inout("ymm5")  c21,
            inout("ymm6")  c30, inout("ymm7")  c31,
            inout("ymm8")  c40, inout("ymm9")  c41,
            inout("ymm10") c50, inout("ymm11") c51,
            out("ymm12") _, out("ymm13") _,
            out("ymm14") _, out("ymm15") _,
            options(nostack, preserves_flags),
        );
    }

    let zero = _mm256_setzero_ps();
    let rows = [
        (c00, c01),
        (c10, c11),
        (c20, c21),
        (c30, c31),
        (c40, c41),
        (c50, c51),
    ];
    for (r, (mut lo, mut hi)) in rows.into_iter().enumerate() {
        let off = r * ldc;
        if let Some(res) = residual {
            lo = _mm256_add_ps(lo, _mm256_loadu_ps(res.add(off)));
            hi = _mm256_add_ps(hi, _mm256_loadu_ps(res.add(off + 8)));
        }
        if relu {
            lo = _mm256_max_ps(lo, zero);
            hi = _mm256_max_ps(hi, zero);
        }
        _mm256_storeu_ps(out.add(off), lo);
        _mm256_storeu_ps(out.add(off + 8), hi);
    }
}

// --- 3. x86_64 SSE2 baseline: 4×8 (8 XMM accumulators + 2 B + 2 A = 12/16 XMMs) ---

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[allow(clippy::too_many_arguments)]
unsafe fn microkernel_4x8_sse2_x64(
    k: usize,
    mut a: *const f32,
    mut b: *const f32,
    bias: *const f32,
    residual: Option<*const f32>,
    out: *mut f32,
    ldc: usize,
    relu: bool,
) {
    use core::arch::x86_64::*;

    let b_lo = _mm_loadu_ps(bias);
    let b_hi = _mm_loadu_ps(bias.add(4));

    let (mut c00, mut c01) = (b_lo, b_hi);
    let (mut c10, mut c11) = (b_lo, b_hi);
    let (mut c20, mut c21) = (b_lo, b_hi);
    let (mut c30, mut c31) = (b_lo, b_hi);

    for _ in 0..k {
        let bv0 = _mm_loadu_ps(b);
        let bv1 = _mm_loadu_ps(b.add(4));
        let a0 = _mm_set1_ps(*a);
        let a1 = _mm_set1_ps(*a.add(1));
        c00 = _mm_add_ps(c00, _mm_mul_ps(a0, bv0));
        c01 = _mm_add_ps(c01, _mm_mul_ps(a0, bv1));
        let a2 = _mm_set1_ps(*a.add(2));
        c10 = _mm_add_ps(c10, _mm_mul_ps(a1, bv0));
        c11 = _mm_add_ps(c11, _mm_mul_ps(a1, bv1));
        let a3 = _mm_set1_ps(*a.add(3));
        c20 = _mm_add_ps(c20, _mm_mul_ps(a2, bv0));
        c21 = _mm_add_ps(c21, _mm_mul_ps(a2, bv1));
        c30 = _mm_add_ps(c30, _mm_mul_ps(a3, bv0));
        c31 = _mm_add_ps(c31, _mm_mul_ps(a3, bv1));
        a = a.add(4);
        b = b.add(8);
    }

    let zero = _mm_setzero_ps();
    let rows = [(c00, c01), (c10, c11), (c20, c21), (c30, c31)];
    for (r, (mut lo, mut hi)) in rows.into_iter().enumerate() {
        let off = r * ldc;
        if let Some(res) = residual {
            lo = _mm_add_ps(lo, _mm_loadu_ps(res.add(off)));
            hi = _mm_add_ps(hi, _mm_loadu_ps(res.add(off + 4)));
        }
        if relu {
            lo = _mm_max_ps(lo, zero);
            hi = _mm_max_ps(hi, zero);
        }
        _mm_storeu_ps(out.add(off), lo);
        _mm_storeu_ps(out.add(off + 4), hi);
    }
}

// --- 4. x86 (32-bit) AVX2+FMA: 4×8 (fits 8 YMM registers) ---

#[cfg(target_arch = "x86")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn microkernel_4x8_avx2_x86(
    k: usize,
    mut a: *const f32,
    mut b: *const f32,
    bias: *const f32,
    residual: Option<*const f32>,
    out: *mut f32,
    ldc: usize,
    relu: bool,
) {
    use core::arch::x86::*;

    let bv_init = _mm256_loadu_ps(bias);
    let mut c0 = bv_init;
    let mut c1 = bv_init;
    let mut c2 = bv_init;
    let mut c3 = bv_init;

    for _ in 0..k {
        let bv = _mm256_loadu_ps(b);
        c0 = _mm256_fmadd_ps(_mm256_set1_ps(*a), bv, c0);
        c1 = _mm256_fmadd_ps(_mm256_set1_ps(*a.add(1)), bv, c1);
        c2 = _mm256_fmadd_ps(_mm256_set1_ps(*a.add(2)), bv, c2);
        c3 = _mm256_fmadd_ps(_mm256_set1_ps(*a.add(3)), bv, c3);
        a = a.add(4);
        b = b.add(8);
    }

    let zero = _mm256_setzero_ps();
    for (r, mut v) in [c0, c1, c2, c3].into_iter().enumerate() {
        let off = r * ldc;
        if let Some(res) = residual {
            v = _mm256_add_ps(v, _mm256_loadu_ps(res.add(off)));
        }
        if relu {
            v = _mm256_max_ps(v, zero);
        }
        _mm256_storeu_ps(out.add(off), v);
    }
}

// --- 5. x86 (32-bit) SSE2: 2×8 (fits 8 XMM registers) ---

#[cfg(target_arch = "x86")]
#[target_feature(enable = "sse2")]
#[allow(clippy::too_many_arguments)]
unsafe fn microkernel_2x8_sse2_x86(
    k: usize,
    mut a: *const f32,
    mut b: *const f32,
    bias: *const f32,
    residual: Option<*const f32>,
    out: *mut f32,
    ldc: usize,
    relu: bool,
) {
    use core::arch::x86::*;

    let b_lo = _mm_loadu_ps(bias);
    let b_hi = _mm_loadu_ps(bias.add(4));
    let (mut c00, mut c01) = (b_lo, b_hi);
    let (mut c10, mut c11) = (b_lo, b_hi);

    for _ in 0..k {
        let bv0 = _mm_loadu_ps(b);
        let bv1 = _mm_loadu_ps(b.add(4));
        let a0 = _mm_set1_ps(*a);
        c00 = _mm_add_ps(c00, _mm_mul_ps(a0, bv0));
        c01 = _mm_add_ps(c01, _mm_mul_ps(a0, bv1));
        let a1 = _mm_set1_ps(*a.add(1));
        c10 = _mm_add_ps(c10, _mm_mul_ps(a1, bv0));
        c11 = _mm_add_ps(c11, _mm_mul_ps(a1, bv1));
        a = a.add(2);
        b = b.add(8);
    }

    let zero = _mm_setzero_ps();
    for (r, (mut lo, mut hi)) in [(c00, c01), (c10, c11)].into_iter().enumerate() {
        let off = r * ldc;
        if let Some(res) = residual {
            lo = _mm_add_ps(lo, _mm_loadu_ps(res.add(off)));
            hi = _mm_add_ps(hi, _mm_loadu_ps(res.add(off + 4)));
        }
        if relu {
            lo = _mm_max_ps(lo, zero);
            hi = _mm_max_ps(hi, zero);
        }
        _mm_storeu_ps(out.add(off), lo);
        _mm_storeu_ps(out.add(off + 4), hi);
    }
}

// --- 6. AArch64 (ARMv8-A NEON): 8×12 hand-pinned `core::arch::asm!` (ldp + fmla + prfm) ---

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
unsafe fn microkernel_8x12_neon(
    k: usize,
    mut a: *const f32,
    mut b: *const f32,
    bias: *const f32,
    residual: Option<*const f32>,
    out: *mut f32,
    ldc: usize,
    relu: bool,
) {
    use core::arch::{aarch64::*, asm};

    let b0_init = vld1q_f32(bias);
    let b1_init = vld1q_f32(bias.add(4));
    let b2_init = vld1q_f32(bias.add(8));

    let (mut c00, mut c01, mut c02) = (b0_init, b1_init, b2_init);
    let (mut c10, mut c11, mut c12) = (b0_init, b1_init, b2_init);
    let (mut c20, mut c21, mut c22) = (b0_init, b1_init, b2_init);
    let (mut c30, mut c31, mut c32) = (b0_init, b1_init, b2_init);
    let (mut c40, mut c41, mut c42) = (b0_init, b1_init, b2_init);
    let (mut c50, mut c51, mut c52) = (b0_init, b1_init, b2_init);
    let (mut c60, mut c61, mut c62) = (b0_init, b1_init, b2_init);
    let (mut c70, mut c71, mut c72) = (b0_init, b1_init, b2_init);

    // 24 Q-reg accumulators (v0..23) + 3 B-loads (v24..26) + 2 A-loads (v27..28) = 29/32 V-regs.
    // `ldp` loads 2 Q-regs per instruction; `fmla vX.4s, vY.4s, vZ.s[lane]` broadcasts
    // A lanes in-place with zero separate dup instructions (24 FMAs = 192 FLOPs per K-step).
    let k2 = k >> 1;
    if k2 > 0 {
        asm!(
            "2:",
            "prfm pldl1keep, [{b}, #384]",
            // K-step 0
            "ldp q24, q25, [{b}]",
            "ldr q26, [{b}, #32]",
            "ldp q27, q28, [{a}]",
            "fmla v0.4s,  v24.4s, v27.s[0]",
            "fmla v1.4s,  v25.4s, v27.s[0]",
            "fmla v2.4s,  v26.4s, v27.s[0]",
            "fmla v3.4s,  v24.4s, v27.s[1]",
            "fmla v4.4s,  v25.4s, v27.s[1]",
            "fmla v5.4s,  v26.4s, v27.s[1]",
            "fmla v6.4s,  v24.4s, v27.s[2]",
            "fmla v7.4s,  v25.4s, v27.s[2]",
            "fmla v8.4s,  v26.4s, v27.s[2]",
            "fmla v9.4s,  v24.4s, v27.s[3]",
            "fmla v10.4s, v25.4s, v27.s[3]",
            "fmla v11.4s, v26.4s, v27.s[3]",
            "fmla v12.4s, v24.4s, v28.s[0]",
            "fmla v13.4s, v25.4s, v28.s[0]",
            "fmla v14.4s, v26.4s, v28.s[0]",
            "fmla v15.4s, v24.4s, v28.s[1]",
            "fmla v16.4s, v25.4s, v28.s[1]",
            "fmla v17.4s, v26.4s, v28.s[1]",
            "fmla v18.4s, v24.4s, v28.s[2]",
            "fmla v19.4s, v25.4s, v28.s[2]",
            "fmla v20.4s, v26.4s, v28.s[2]",
            "fmla v21.4s, v24.4s, v28.s[3]",
            "fmla v22.4s, v25.4s, v28.s[3]",
            "fmla v23.4s, v26.4s, v28.s[3]",
            // K-step 1
            "ldp q24, q25, [{b}, #48]",
            "ldr q26, [{b}, #80]",
            "ldp q27, q28, [{a}, #32]",
            "fmla v0.4s,  v24.4s, v27.s[0]",
            "fmla v1.4s,  v25.4s, v27.s[0]",
            "fmla v2.4s,  v26.4s, v27.s[0]",
            "fmla v3.4s,  v24.4s, v27.s[1]",
            "fmla v4.4s,  v25.4s, v27.s[1]",
            "fmla v5.4s,  v26.4s, v27.s[1]",
            "fmla v6.4s,  v24.4s, v27.s[2]",
            "fmla v7.4s,  v25.4s, v27.s[2]",
            "fmla v8.4s,  v26.4s, v27.s[2]",
            "fmla v9.4s,  v24.4s, v27.s[3]",
            "fmla v10.4s, v25.4s, v27.s[3]",
            "fmla v11.4s, v26.4s, v27.s[3]",
            "fmla v12.4s, v24.4s, v28.s[0]",
            "fmla v13.4s, v25.4s, v28.s[0]",
            "fmla v14.4s, v26.4s, v28.s[0]",
            "fmla v15.4s, v24.4s, v28.s[1]",
            "fmla v16.4s, v25.4s, v28.s[1]",
            "fmla v17.4s, v26.4s, v28.s[1]",
            "fmla v18.4s, v24.4s, v28.s[2]",
            "fmla v19.4s, v25.4s, v28.s[2]",
            "fmla v20.4s, v26.4s, v28.s[2]",
            "fmla v21.4s, v24.4s, v28.s[3]",
            "fmla v22.4s, v25.4s, v28.s[3]",
            "fmla v23.4s, v26.4s, v28.s[3]",
            "add {a}, {a}, #64",
            "add {b}, {b}, #96",
            "subs {cnt}, {cnt}, #1",
            "b.ne 2b",
            a = inout(reg) a,
            b = inout(reg) b,
            cnt = inout(reg) k2 => _,
            inout("v0")  c00, inout("v1")  c01, inout("v2")  c02,
            inout("v3")  c10, inout("v4")  c11, inout("v5")  c12,
            inout("v6")  c20, inout("v7")  c21, inout("v8")  c22,
            inout("v9")  c30, inout("v10") c31, inout("v11") c32,
            inout("v12") c40, inout("v13") c41, inout("v14") c42,
            inout("v15") c50, inout("v16") c51, inout("v17") c52,
            inout("v18") c60, inout("v19") c61, inout("v20") c62,
            inout("v21") c70, inout("v22") c71, inout("v23") c72,
            out("v24") _, out("v25") _, out("v26") _,
            out("v27") _, out("v28") _,
            options(nostack),
        );
    }

    if (k & 1) != 0 {
        asm!(
            "ldp q24, q25, [{b}]",
            "ldr q26, [{b}, #32]",
            "ldp q27, q28, [{a}]",
            "fmla v0.4s,  v24.4s, v27.s[0]",
            "fmla v1.4s,  v25.4s, v27.s[0]",
            "fmla v2.4s,  v26.4s, v27.s[0]",
            "fmla v3.4s,  v24.4s, v27.s[1]",
            "fmla v4.4s,  v25.4s, v27.s[1]",
            "fmla v5.4s,  v26.4s, v27.s[1]",
            "fmla v6.4s,  v24.4s, v27.s[2]",
            "fmla v7.4s,  v25.4s, v27.s[2]",
            "fmla v8.4s,  v26.4s, v27.s[2]",
            "fmla v9.4s,  v24.4s, v27.s[3]",
            "fmla v10.4s, v25.4s, v27.s[3]",
            "fmla v11.4s, v26.4s, v27.s[3]",
            "fmla v12.4s, v24.4s, v28.s[0]",
            "fmla v13.4s, v25.4s, v28.s[0]",
            "fmla v14.4s, v26.4s, v28.s[0]",
            "fmla v15.4s, v24.4s, v28.s[1]",
            "fmla v16.4s, v25.4s, v28.s[1]",
            "fmla v17.4s, v26.4s, v28.s[1]",
            "fmla v18.4s, v24.4s, v28.s[2]",
            "fmla v19.4s, v25.4s, v28.s[2]",
            "fmla v20.4s, v26.4s, v28.s[2]",
            "fmla v21.4s, v24.4s, v28.s[3]",
            "fmla v22.4s, v25.4s, v28.s[3]",
            "fmla v23.4s, v26.4s, v28.s[3]",
            a = in(reg) a,
            b = in(reg) b,
            inout("v0")  c00, inout("v1")  c01, inout("v2")  c02,
            inout("v3")  c10, inout("v4")  c11, inout("v5")  c12,
            inout("v6")  c20, inout("v7")  c21, inout("v8")  c22,
            inout("v9")  c30, inout("v10") c31, inout("v11") c32,
            inout("v12") c40, inout("v13") c41, inout("v14") c42,
            inout("v15") c50, inout("v16") c51, inout("v17") c52,
            inout("v18") c60, inout("v19") c61, inout("v20") c62,
            inout("v21") c70, inout("v22") c71, inout("v23") c72,
            out("v24") _, out("v25") _, out("v26") _,
            out("v27") _, out("v28") _,
            options(nostack, preserves_flags),
        );
    }

    let zero = vdupq_n_f32(0.0);
    let rows = [
        (c00, c01, c02),
        (c10, c11, c12),
        (c20, c21, c22),
        (c30, c31, c32),
        (c40, c41, c42),
        (c50, c51, c52),
        (c60, c61, c62),
        (c70, c71, c72),
    ];
    for (r, (mut v0, mut v1, mut v2)) in rows.into_iter().enumerate() {
        let off = r * ldc;
        if let Some(res) = residual {
            v0 = vaddq_f32(v0, vld1q_f32(res.add(off)));
            v1 = vaddq_f32(v1, vld1q_f32(res.add(off + 4)));
            v2 = vaddq_f32(v2, vld1q_f32(res.add(off + 8)));
        }
        if relu {
            v0 = vmaxq_f32(v0, zero);
            v1 = vmaxq_f32(v1, zero);
            v2 = vmaxq_f32(v2, zero);
        }
        vst1q_f32(out.add(off), v0);
        vst1q_f32(out.add(off + 4), v1);
        vst1q_f32(out.add(off + 8), v2);
    }
}

// --- 7. Portable Scalar: 4×4 register-blocked fallback ---

#[allow(clippy::too_many_arguments)]
unsafe fn microkernel_4x4_scalar(
    k: usize,
    mut a: *const f32,
    mut b: *const f32,
    bias: *const f32,
    residual: Option<*const f32>,
    out: *mut f32,
    ldc: usize,
    relu: bool,
) {
    let b0 = *bias;
    let b1 = *bias.add(1);
    let b2 = *bias.add(2);
    let b3 = *bias.add(3);

    let mut c = [[b0, b1, b2, b3]; 4];
    for _ in 0..k {
        let bv0 = *b;
        let bv1 = *b.add(1);
        let bv2 = *b.add(2);
        let bv3 = *b.add(3);
        for (r, row) in c.iter_mut().enumerate() {
            let av = *a.add(r);
            row[0] += av * bv0;
            row[1] += av * bv1;
            row[2] += av * bv2;
            row[3] += av * bv3;
        }
        a = a.add(4);
        b = b.add(4);
    }
    for (r, row) in c.iter().enumerate() {
        let off = r * ldc;
        for (j, &val) in row.iter().enumerate() {
            let mut v = val;
            if let Some(res) = residual {
                v += *res.add(off + j);
            }
            if relu && v < 0.0 {
                v = 0.0;
            }
            *out.add(off + j) = v;
        }
    }
}

// ---------------------------------------------------------------------------
// On-the-fly A-panel packers (L1-resident `[K, MR]` per tile)
// ---------------------------------------------------------------------------

/// Pack `rem_m` spatial positions (starting at flat index `m_start = board * 81 + cell`)
/// directly from NCHW `[N, 4, 9, 9]` input planes into `[36, MR]`.
#[inline]
fn pack_a_conv_in_nchw4(
    planes: &[[f32; 324]],
    m_start: usize,
    rem_m: usize,
    mr: usize,
    dst: &mut [f32],
) {
    // 36 * mr <= 288 floats; zero-fill once so border taps and tail rows are exact 0.
    dst[..36 * mr].fill(0.0);
    for r in 0..rem_m {
        let idx = m_start + r;
        let board = idx / BOARD_CELLS;
        let cell = idx - board * BOARD_CELLS;
        let y = (cell / 9) as i32;
        let x = (cell % 9) as i32;
        let p = &planes[board];

        for ky in 0..3i32 {
            let iy = y + ky - 1;
            if !(0..9).contains(&iy) {
                continue;
            }
            for kx in 0..3i32 {
                let ix = x + kx - 1;
                if !(0..9).contains(&ix) {
                    continue;
                }
                let tap = (ky * 3 + kx) as usize;
                let sp = (iy as usize) * 9 + (ix as usize);
                let base = tap * 4;
                dst[base * mr + r] = p[sp];
                dst[(base + 1) * mr + r] = p[81 + sp];
                dst[(base + 2) * mr + r] = p[162 + sp];
                dst[(base + 3) * mr + r] = p[243 + sp];
            }
        }
    }
}

/// Pack `rem_m` spatial positions directly from NHWC `[N, 81, C]` into `[9 * C, MR]`.
/// Keeps each 3×3 tap's `C` channels contiguous in the source read.
#[inline]
fn pack_a_conv3x3_nhwc(
    nhwc: &[f32],
    c_in: usize,
    m_start: usize,
    rem_m: usize,
    mr: usize,
    dst: &mut [f32],
) {
    let mut boards = [0usize; MAX_MR];
    let mut ys = [0i32; MAX_MR];
    let mut xs = [0i32; MAX_MR];
    for r in 0..rem_m {
        let idx = m_start + r;
        let b = idx / BOARD_CELLS;
        let cell = idx - b * BOARD_CELLS;
        boards[r] = b;
        ys[r] = (cell / 9) as i32;
        xs[r] = (cell % 9) as i32;
    }

    let nhwc_ptr = nhwc.as_ptr();
    let dst_ptr = dst.as_mut_ptr();

    for ky in 0..3i32 {
        for kx in 0..3i32 {
            let tap = (ky * 3 + kx) as usize;
            let mut src_ptrs = [std::ptr::null::<f32>(); MAX_MR];
            for r in 0..rem_m {
                let iy = ys[r] + ky - 1;
                let ix = xs[r] + kx - 1;
                if (0..9).contains(&iy) && (0..9).contains(&ix) {
                    let pos = boards[r] * BOARD_CELLS + (iy as usize) * 9 + (ix as usize);
                    // SAFETY: `pos < N * 81` so `pos * c_in` is within `nhwc`.
                    src_ptrs[r] = unsafe { nhwc_ptr.add(pos * c_in) };
                }
            }

            let tap_dst = unsafe { dst_ptr.add(tap * c_in * mr) };
            // SAFETY: `dst` has length >= 9 * c_in * mr and each non-null `src_ptrs[r]`
            // points to `c_in` contiguous f32s.
            unsafe {
                pack_rows_to_panel(src_ptrs.as_ptr(), c_in, mr, tap_dst);
            }
        }
    }
}

/// Pack `rem_m` contiguous rows of length `k` from row-major `src[m_start..]`
/// into `[k, MR]`.
#[inline]
fn pack_a_rowmajor(
    src: &[f32],
    k: usize,
    m_start: usize,
    rem_m: usize,
    mr: usize,
    dst: &mut [f32],
) {
    let mut src_ptrs = [std::ptr::null::<f32>(); MAX_MR];
    let base = src.as_ptr();
    for (r, slot) in src_ptrs.iter_mut().enumerate().take(rem_m) {
        // SAFETY: `(m_start + r) * k + k <= src.len()`.
        *slot = unsafe { base.add((m_start + r) * k) };
    }
    unsafe {
        pack_rows_to_panel(src_ptrs.as_ptr(), k, mr, dst.as_mut_ptr());
    }
}

/// Transpose up to `mr` source rows of length `k` (null pointer = zero row)
/// into `[k, mr]` with 4× K-unrolling.
#[inline(always)]
unsafe fn pack_rows_to_panel(src_ptrs: *const *const f32, k: usize, mr: usize, dst: *mut f32) {
    // Fast specialized paths for the three primary `mr` widths (6, 8, 4).
    match mr {
        6 => {
            let p0 = *src_ptrs;
            let p1 = *src_ptrs.add(1);
            let p2 = *src_ptrs.add(2);
            let p3 = *src_ptrs.add(3);
            let p4 = *src_ptrs.add(4);
            let p5 = *src_ptrs.add(5);
            if !p0.is_null()
                && !p1.is_null()
                && !p2.is_null()
                && !p3.is_null()
                && !p4.is_null()
                && !p5.is_null()
            {
                let mut i = 0;
                while i + 4 <= k {
                    for u in 0..4 {
                        let d = dst.add((i + u) * 6);
                        *d = *p0.add(i + u);
                        *d.add(1) = *p1.add(i + u);
                        *d.add(2) = *p2.add(i + u);
                        *d.add(3) = *p3.add(i + u);
                        *d.add(4) = *p4.add(i + u);
                        *d.add(5) = *p5.add(i + u);
                    }
                    i += 4;
                }
                while i < k {
                    let d = dst.add(i * 6);
                    *d = *p0.add(i);
                    *d.add(1) = *p1.add(i);
                    *d.add(2) = *p2.add(i);
                    *d.add(3) = *p3.add(i);
                    *d.add(4) = *p4.add(i);
                    *d.add(5) = *p5.add(i);
                    i += 1;
                }
                return;
            }
            for i in 0..k {
                let d = dst.add(i * 6);
                *d = if p0.is_null() { 0.0 } else { *p0.add(i) };
                *d.add(1) = if p1.is_null() { 0.0 } else { *p1.add(i) };
                *d.add(2) = if p2.is_null() { 0.0 } else { *p2.add(i) };
                *d.add(3) = if p3.is_null() { 0.0 } else { *p3.add(i) };
                *d.add(4) = if p4.is_null() { 0.0 } else { *p4.add(i) };
                *d.add(5) = if p5.is_null() { 0.0 } else { *p5.add(i) };
            }
        }
        8 => {
            let p0 = *src_ptrs;
            let p1 = *src_ptrs.add(1);
            let p2 = *src_ptrs.add(2);
            let p3 = *src_ptrs.add(3);
            let p4 = *src_ptrs.add(4);
            let p5 = *src_ptrs.add(5);
            let p6 = *src_ptrs.add(6);
            let p7 = *src_ptrs.add(7);
            if !p0.is_null()
                && !p1.is_null()
                && !p2.is_null()
                && !p3.is_null()
                && !p4.is_null()
                && !p5.is_null()
                && !p6.is_null()
                && !p7.is_null()
            {
                let mut i = 0;
                while i + 4 <= k {
                    for u in 0..4 {
                        let d = dst.add((i + u) * 8);
                        *d = *p0.add(i + u);
                        *d.add(1) = *p1.add(i + u);
                        *d.add(2) = *p2.add(i + u);
                        *d.add(3) = *p3.add(i + u);
                        *d.add(4) = *p4.add(i + u);
                        *d.add(5) = *p5.add(i + u);
                        *d.add(6) = *p6.add(i + u);
                        *d.add(7) = *p7.add(i + u);
                    }
                    i += 4;
                }
                while i < k {
                    let d = dst.add(i * 8);
                    *d = *p0.add(i);
                    *d.add(1) = *p1.add(i);
                    *d.add(2) = *p2.add(i);
                    *d.add(3) = *p3.add(i);
                    *d.add(4) = *p4.add(i);
                    *d.add(5) = *p5.add(i);
                    *d.add(6) = *p6.add(i);
                    *d.add(7) = *p7.add(i);
                    i += 1;
                }
                return;
            }
            for i in 0..k {
                let d = dst.add(i * 8);
                *d = if p0.is_null() { 0.0 } else { *p0.add(i) };
                *d.add(1) = if p1.is_null() { 0.0 } else { *p1.add(i) };
                *d.add(2) = if p2.is_null() { 0.0 } else { *p2.add(i) };
                *d.add(3) = if p3.is_null() { 0.0 } else { *p3.add(i) };
                *d.add(4) = if p4.is_null() { 0.0 } else { *p4.add(i) };
                *d.add(5) = if p5.is_null() { 0.0 } else { *p5.add(i) };
                *d.add(6) = if p6.is_null() { 0.0 } else { *p6.add(i) };
                *d.add(7) = if p7.is_null() { 0.0 } else { *p7.add(i) };
            }
        }
        _ => {
            for i in 0..k {
                let d = dst.add(i * mr);
                for r in 0..mr {
                    let p = *src_ptrs.add(r);
                    *d.add(r) = if p.is_null() { 0.0 } else { *p.add(i) };
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Parallel GEMM driver (shared across conv_in, tower convs, heads, and FCs)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct SyncMutPtr(*mut f32);
// SAFETY: Each thread writes to a strictly disjoint `[m_begin..m_end]` row slab
// (or its own `tid`-indexed scratch buffer).
unsafe impl Sync for SyncMutPtr {}
impl SyncMutPtr {
    #[inline(always)]
    fn get(self) -> *mut f32 {
        self.0
    }
}

#[derive(Clone, Copy)]
struct SyncConstPtr(*const f32);
// SAFETY: Shared read-only pointer valid for the duration of `parallel_for`.
unsafe impl Sync for SyncConstPtr {}
impl SyncConstPtr {
    #[inline(always)]
    fn get(self) -> *const f32 {
        self.0
    }
}

#[derive(Clone, Copy)]
enum ResidualMode {
    None,
    /// Add the existing contents of `out` to the GEMM result in place before ReLU.
    /// Safe and alias-free because each tile reads its own `out_tile` only in the
    /// epilogue right before overwriting those exact elements.
    InPlace,
}

#[allow(clippy::too_many_arguments)]
fn run_gemm_parallel<PackA>(
    pool: &ThreadPool,
    isa: Isa,
    m: usize,
    weights: &PackedWeights,
    residual: ResidualMode,
    out: &mut [f32],
    a_packs: &mut [AlignedVec],
    relu: bool,
    pack_a: PackA,
) where
    PackA: Fn(usize, usize, &mut [f32]) + Sync,
{
    let mr = isa.mr();
    let nr = weights.nr;
    let k = weights.k;
    let n_out = weights.n_out;
    let total_tiles = m.div_ceil(mr);
    if total_tiles == 0 {
        return;
    }

    let need_a = k * mr;
    for buf in a_packs.iter_mut() {
        buf.ensure_len(need_a);
    }

    // Require at least 2 tiles per thread so small batches don't oversubscribe.
    let max_useful = (total_tiles / 2).max(1);
    let out_ptr = SyncMutPtr(out.as_mut_ptr());
    let b_base = SyncConstPtr(weights.b.as_ptr());
    let bias_base = SyncConstPtr(weights.bias.as_ptr());
    #[derive(Clone, Copy)]
    struct SyncPacks(*const AlignedVec);
    // SAFETY: Each thread exclusively accesses its own `tid`-indexed `AlignedVec`
    // buffer, which has already been resized to `>= need_a` before `parallel_for`.
    unsafe impl Sync for SyncPacks {}
    impl SyncPacks {
        #[inline(always)]
        unsafe fn pack_ptr(self, tid: usize) -> *mut f32 {
            (*self.0.add(tid)).ptr.as_ptr()
        }
    }
    let a_packs_ptr = SyncPacks(a_packs.as_ptr());
    let panels = weights.panels;

    pool.parallel_for(max_useful, |tid, active| {
        let tile_start = (total_tiles * tid) / active;
        let tile_end = (total_tiles * (tid + 1)) / active;
        if tile_start >= tile_end {
            return;
        }
        // L1/L2-resident pre-allocated per-thread packed A buffer (<= 37 KB for C=128, MR=8).
        let a_pack = unsafe { std::slice::from_raw_parts_mut(a_packs_ptr.pack_ptr(tid), need_a) };
        let b_ptr = b_base.get();
        let bias_ptr = bias_base.get();
        let o_ptr = out_ptr.get();

        for t in tile_start..tile_end {
            let m0 = t * mr;
            let rem_m = (m - m0).min(mr);
            pack_a(m0, rem_m, a_pack);

            for p in 0..panels {
                let n0 = p * nr;
                let rem_n = (n_out - n0).min(nr);
                let out_tile = unsafe { o_ptr.add(m0 * n_out + n0) };
                let res_tile = match residual {
                    ResidualMode::None => None,
                    ResidualMode::InPlace => Some(out_tile as *const f32),
                };
                let b_panel = unsafe { b_ptr.add(p * k * nr) };
                let bias_panel = unsafe { bias_ptr.add(n0) };
                unsafe {
                    run_microkernel(
                        isa,
                        k,
                        a_pack.as_ptr(),
                        b_panel,
                        bias_panel,
                        res_tile,
                        out_tile,
                        n_out,
                        rem_m,
                        rem_n,
                        relu,
                    );
                }
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Winograd F(2×2, 3×3) L1/L2-resident per-thread fused driver
// (9×9 board -> 5×5 = 25 tiles/board, 1 barrier per layer)
// ---------------------------------------------------------------------------

/// Stage 1: Input transform `V = B^T d B`, writing directly into packed
/// `[16, tile_groups, c_in, MR]` layout so Stage 2 skips `pack_a_rowmajor`.
#[inline(always)]
unsafe fn wino_input_transform_packed_impl(
    src_base: *const f32,
    v_base: *mut f32,
    tile_start: usize,
    batch_tiles: usize,
    c_in: usize,
    mr: usize,
) {
    static ZEROS: [f32; 16] = [0.0; 16];
    let tile_groups = batch_tiles.div_ceil(mr);
    let plane_stride = tile_groups * c_in * mr;

    // Zero-fill tail rows of the final tile group when `batch_tiles` is not a multiple of `mr`.
    let rem_tail = batch_tiles % mr;
    if rem_tail != 0 {
        let last_tg = tile_groups - 1;
        for s in 0..16 {
            let tg_base = v_base.add(s * plane_stride + last_tg * c_in * mr);
            for c in 0..c_in {
                let row = tg_base.add(c * mr);
                for r in rem_tail..mr {
                    *row.add(r) = 0.0;
                }
            }
        }
    }

    for local_t in 0..batch_tiles {
        let tile = tile_start + local_t;
        let board = tile / WINO_TILES_PER_BOARD;
        let rem = tile - board * WINO_TILES_PER_BOARD;
        let ty = (rem / 5) as i32;
        let tx = (rem % 5) as i32;
        let board_off = board * BOARD_CELLS * c_in;
        let tg = local_t / mr;
        let r_lane = local_t - tg * mr;
        let tg_off = tg * c_in * mr + r_lane;

        let mut cell_ptrs = [[std::ptr::null::<f32>(); 4]; 4];
        for dy in 0..4i32 {
            let iy = ty * 2 + dy - 1;
            if !(0..9).contains(&iy) {
                continue;
            }
            for dx in 0..4i32 {
                let ix = tx * 2 + dx - 1;
                if (0..9).contains(&ix) {
                    let pos = (iy as usize) * 9 + (ix as usize);
                    cell_ptrs[dy as usize][dx as usize] = src_base.add(board_off + pos * c_in);
                }
            }
        }

        let mut c0 = 0;
        while c0 + 16 <= c_in {
            let mut p = [[ZEROS.as_ptr(); 4]; 4];
            for dy in 0..4 {
                for dx in 0..4 {
                    if !cell_ptrs[dy][dx].is_null() {
                        p[dy][dx] = cell_ptrs[dy][dx].add(c0);
                    }
                }
            }
            let mut t = [[[0.0f32; 16]; 4]; 4];
            for dx in 0..4 {
                let d0 = std::slice::from_raw_parts(p[0][dx], 16);
                let d1 = std::slice::from_raw_parts(p[1][dx], 16);
                let d2 = std::slice::from_raw_parts(p[2][dx], 16);
                let d3 = std::slice::from_raw_parts(p[3][dx], 16);
                for l in 0..16 {
                    t[0][dx][l] = d0[l] - d2[l];
                    t[1][dx][l] = d1[l] + d2[l];
                    t[2][dx][l] = d2[l] - d1[l];
                    t[3][dx][l] = d1[l] - d3[l];
                }
            }
            let c_off = tg_off + c0 * mr;
            for (r, tr) in t.iter().enumerate() {
                let t0 = &tr[0];
                let t1 = &tr[1];
                let t2 = &tr[2];
                let t3 = &tr[3];
                let o0 = v_base.add((r * 4) * plane_stride + c_off);
                let o1 = v_base.add((r * 4 + 1) * plane_stride + c_off);
                let o2 = v_base.add((r * 4 + 2) * plane_stride + c_off);
                let o3 = v_base.add((r * 4 + 3) * plane_stride + c_off);
                for l in 0..16 {
                    let step = l * mr;
                    *o0.add(step) = t0[l] - t2[l];
                    *o1.add(step) = t1[l] + t2[l];
                    *o2.add(step) = t2[l] - t1[l];
                    *o3.add(step) = t1[l] - t3[l];
                }
            }
            c0 += 16;
        }

        for c in c0..c_in {
            let mut d = [[0.0f32; 4]; 4];
            for dy in 0..4 {
                for dx in 0..4 {
                    if !cell_ptrs[dy][dx].is_null() {
                        d[dy][dx] = *cell_ptrs[dy][dx].add(c);
                    }
                }
            }
            let mut t = [[0.0f32; 4]; 4];
            for dx in 0..4 {
                t[0][dx] = d[0][dx] - d[2][dx];
                t[1][dx] = d[1][dx] + d[2][dx];
                t[2][dx] = d[2][dx] - d[1][dx];
                t[3][dx] = d[1][dx] - d[3][dx];
            }
            let c_off = tg_off + c * mr;
            for (r, tr) in t.iter().enumerate() {
                let out_vals = [tr[0] - tr[2], tr[1] + tr[2], tr[2] - tr[1], tr[1] - tr[3]];
                for (col, &val) in out_vals.iter().enumerate() {
                    let s = r * 4 + col;
                    *v_base.add(s * plane_stride + c_off) = val;
                }
            }
        }
    }
}

/// Stage 3: Output transform `Y = A^T M A + bias (+ residual) + ReLU` with
/// compile-time `ADD_RESIDUAL` / `RELU` flags (zero branches in the inner loop).
#[inline(always)]
unsafe fn wino_output_transform_batch_impl<const ADD_RESIDUAL: bool, const RELU: bool>(
    m_base: *const f32,
    b_ptr: *const f32,
    o_base: *mut f32,
    tile_start: usize,
    batch_tiles: usize,
    c_out: usize,
) {
    for local_t in 0..batch_tiles {
        let tile = tile_start + local_t;
        let board = tile / WINO_TILES_PER_BOARD;
        let rem = tile - board * WINO_TILES_PER_BOARD;
        let ty = rem / 5;
        let tx = rem % 5;
        let y0 = ty * 2;
        let x0 = tx * 2;
        let has_y1 = y0 + 1 < 9;
        let has_x1 = x0 + 1 < 9;
        let board_off = board * BOARD_CELLS * c_out;

        let o00 = o_base.add(board_off + (y0 * 9 + x0) * c_out);
        let o01 = if has_x1 {
            o_base.add(board_off + (y0 * 9 + x0 + 1) * c_out)
        } else {
            std::ptr::null_mut()
        };
        let o10 = if has_y1 {
            o_base.add(board_off + ((y0 + 1) * 9 + x0) * c_out)
        } else {
            std::ptr::null_mut()
        };
        let o11 = if has_y1 && has_x1 {
            o_base.add(board_off + ((y0 + 1) * 9 + x0 + 1) * c_out)
        } else {
            std::ptr::null_mut()
        };

        let mut c0 = 0;
        while c0 + 16 <= c_out {
            let mut t0 = [[0.0f32; 16]; 4];
            let mut t1 = [[0.0f32; 16]; 4];
            for col in 0..4 {
                let m0 = std::slice::from_raw_parts(
                    m_base.add((col * batch_tiles + local_t) * c_out + c0),
                    16,
                );
                let m1 = std::slice::from_raw_parts(
                    m_base.add(((4 + col) * batch_tiles + local_t) * c_out + c0),
                    16,
                );
                let m2 = std::slice::from_raw_parts(
                    m_base.add(((8 + col) * batch_tiles + local_t) * c_out + c0),
                    16,
                );
                let m3 = std::slice::from_raw_parts(
                    m_base.add(((12 + col) * batch_tiles + local_t) * c_out + c0),
                    16,
                );
                for l in 0..16 {
                    t0[col][l] = m0[l] + m1[l] + m2[l];
                    t1[col][l] = m1[l] - m2[l] - m3[l];
                }
            }
            let bias_s = std::slice::from_raw_parts(b_ptr.add(c0), 16);
            let write_cell = |dst: *mut f32, v: [f32; 16]| {
                if dst.is_null() {
                    return;
                }
                let out_s = std::slice::from_raw_parts_mut(dst.add(c0), 16);
                for l in 0..16 {
                    let mut x = v[l] + bias_s[l];
                    if ADD_RESIDUAL {
                        x += out_s[l];
                    }
                    if RELU {
                        x = x.max(0.0);
                    }
                    out_s[l] = x;
                }
            };
            let mut y00 = [0.0f32; 16];
            let mut y01 = [0.0f32; 16];
            let mut y10 = [0.0f32; 16];
            let mut y11 = [0.0f32; 16];
            for l in 0..16 {
                y00[l] = t0[0][l] + t0[1][l] + t0[2][l];
                y01[l] = t0[1][l] - t0[2][l] - t0[3][l];
                y10[l] = t1[0][l] + t1[1][l] + t1[2][l];
                y11[l] = t1[1][l] - t1[2][l] - t1[3][l];
            }
            write_cell(o00, y00);
            write_cell(o01, y01);
            write_cell(o10, y10);
            write_cell(o11, y11);
            c0 += 16;
        }

        for c in c0..c_out {
            let mut t0 = [0.0f32; 4];
            let mut t1 = [0.0f32; 4];
            for col in 0..4 {
                let m0 = *m_base.add((col * batch_tiles + local_t) * c_out + c);
                let m1 = *m_base.add(((4 + col) * batch_tiles + local_t) * c_out + c);
                let m2 = *m_base.add(((8 + col) * batch_tiles + local_t) * c_out + c);
                let m3 = *m_base.add(((12 + col) * batch_tiles + local_t) * c_out + c);
                t0[col] = m0 + m1 + m2;
                t1[col] = m1 - m2 - m3;
            }
            let bv = *b_ptr.add(c);
            let write_scalar = |dst: *mut f32, val: f32| {
                if dst.is_null() {
                    return;
                }
                let p = dst.add(c);
                let mut x = val + bv;
                if ADD_RESIDUAL {
                    x += *p;
                }
                if RELU {
                    x = x.max(0.0);
                }
                *p = x;
            };
            write_scalar(o00, t0[0] + t0[1] + t0[2]);
            write_scalar(o01, t0[1] - t0[2] - t0[3]);
            write_scalar(o10, t1[0] + t1[1] + t1[2]);
            write_scalar(o11, t1[1] - t1[2] - t1[3]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn wino_input_avx512(s: *const f32, v: *mut f32, ts: usize, bt: usize, c: usize, mr: usize) {
    wino_input_transform_packed_impl(s, v, ts, bt, c, mr);
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn wino_input_avx2(s: *const f32, v: *mut f32, ts: usize, bt: usize, c: usize, mr: usize) {
    wino_input_transform_packed_impl(s, v, ts, bt, c, mr);
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn wino_output_avx512<const ADD_RESIDUAL: bool, const RELU: bool>(
    m: *const f32,
    b: *const f32,
    o: *mut f32,
    ts: usize,
    bt: usize,
    c: usize,
) {
    wino_output_transform_batch_impl::<ADD_RESIDUAL, RELU>(m, b, o, ts, bt, c);
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn wino_output_avx2<const ADD_RESIDUAL: bool, const RELU: bool>(
    m: *const f32,
    b: *const f32,
    o: *mut f32,
    ts: usize,
    bt: usize,
    c: usize,
) {
    wino_output_transform_batch_impl::<ADD_RESIDUAL, RELU>(m, b, o, ts, bt, c);
}

#[inline(always)]
unsafe fn dispatch_wino_output<const ADD_RESIDUAL: bool, const RELU: bool>(
    isa: Isa,
    m: *const f32,
    b: *const f32,
    o: *mut f32,
    ts: usize,
    bt: usize,
    c: usize,
) {
    match isa {
        #[cfg(target_arch = "x86_64")]
        Isa::Avx512F => wino_output_avx512::<ADD_RESIDUAL, RELU>(m, b, o, ts, bt, c),
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2Fma => wino_output_avx2::<ADD_RESIDUAL, RELU>(m, b, o, ts, bt, c),
        _ => wino_output_transform_batch_impl::<ADD_RESIDUAL, RELU>(m, b, o, ts, bt, c),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_winograd_conv3x3_parallel(
    pool: &ThreadPool,
    isa: Isa,
    n_boards: usize,
    wino: &PackedWinograd,
    input: &[f32],
    residual: ResidualMode,
    out: &mut [f32],
    win_vs: &mut [AlignedVec],
    win_ms: &mut [AlignedVec],
    relu: bool,
) {
    let c_in = wino.c_in;
    let c_out = wino.c_out;
    let mr = isa.mr();
    let nr = wino.nr;
    let panels = wino.panels;
    let u_plane_stride = panels * c_in * nr;
    let total_tiles = n_boards * WINO_TILES_PER_BOARD;

    let max_tile_groups = WINO_TILE_BATCH.div_ceil(mr);
    let need_v = 16 * max_tile_groups * c_in * mr;
    let need_m = 16 * WINO_TILE_BATCH * c_out;
    for buf in win_vs.iter_mut() {
        buf.ensure_len(need_v);
    }
    for buf in win_ms.iter_mut() {
        buf.ensure_len(need_m);
    }

    #[derive(Clone, Copy)]
    struct SyncPacks(*const AlignedVec);
    // SAFETY: Each thread exclusively accesses its own `tid`-indexed `AlignedVec`.
    unsafe impl Sync for SyncPacks {}
    impl SyncPacks {
        #[inline(always)]
        unsafe fn ptr(self, tid: usize) -> *mut f32 {
            (*self.0.add(tid)).ptr.as_ptr()
        }
    }

    let in_ptr = SyncConstPtr(input.as_ptr());
    let out_ptr = SyncMutPtr(out.as_mut_ptr());
    let u_base = SyncConstPtr(wino.u.as_ptr());
    let bias_base = SyncConstPtr(wino.bias.as_ptr());
    let win_vs_ptr = SyncPacks(win_vs.as_ptr());
    let win_ms_ptr = SyncPacks(win_ms.as_ptr());
    let zero_bias = [0.0f32; MAX_NR];
    let zero_bias_ptr = SyncConstPtr(zero_bias.as_ptr());
    let add_residual = matches!(residual, ResidualMode::InPlace);

    // Align thread partitioning to MR-tile groups so every worker except possibly
    // the last runs full MR-wide micro-kernels with zero stack-staging overhead.
    let total_groups = total_tiles.div_ceil(mr);
    let max_useful = total_groups.max(1);
    pool.parallel_for(max_useful, |tid, active| {
        let g_start = (total_groups * tid) / active;
        let g_end = (total_groups * (tid + 1)) / active;
        if g_start >= g_end {
            return;
        }
        let t_start = g_start * mr;
        let t_end = (g_end * mr).min(total_tiles);

        let src_base = in_ptr.get();
        let o_base = out_ptr.get();
        let u_ptr = u_base.get();
        let b_ptr = bias_base.get();
        let z_bias = zero_bias_ptr.get();
        let v_buf = unsafe { win_vs_ptr.ptr(tid) };
        let m_buf = unsafe { win_ms_ptr.ptr(tid) };

        let mut cur = t_start;
        while cur < t_end {
            let bt = (t_end - cur).min(WINO_TILE_BATCH);
            let tile_groups = bt.div_ceil(mr);
            let v_plane_stride = tile_groups * c_in * mr;

            // Stage 1: Input transform B^T d B -> pre-packed [16, tile_groups, c_in, MR]
            unsafe {
                match isa {
                    #[cfg(target_arch = "x86_64")]
                    Isa::Avx512F => wino_input_avx512(src_base, v_buf, cur, bt, c_in, mr),
                    #[cfg(target_arch = "x86_64")]
                    Isa::Avx2Fma => wino_input_avx2(src_base, v_buf, cur, bt, c_in, mr),
                    _ => wino_input_transform_packed_impl(src_base, v_buf, cur, bt, c_in, mr),
                }
            }

            // Stage 2: 16 frequency-plane GEMMs with `p` outer / `tg` inner so each
            // `b_panel` (8-16 KB) + `v_plane` (<= 24 KB) stays resident in L1d.
            for s in 0..16 {
                let v_plane = unsafe { v_buf.add(s * v_plane_stride) };
                let u_plane = unsafe { u_ptr.add(s * u_plane_stride) };
                let m_plane = unsafe { m_buf.add(s * bt * c_out) };

                for p in 0..panels {
                    let n0 = p * nr;
                    let rem_n = (c_out - n0).min(nr);
                    let b_panel = unsafe { u_plane.add(p * c_in * nr) };

                    for tg in 0..tile_groups {
                        let m0 = tg * mr;
                        let rem_m = (bt - m0).min(mr);
                        let a_pack = unsafe { v_plane.add(tg * c_in * mr) };
                        let out_tile = unsafe { m_plane.add(m0 * c_out + n0) };
                        unsafe {
                            run_microkernel(
                                isa, c_in, a_pack, b_panel, z_bias, None, out_tile, c_out, rem_m,
                                rem_n, false,
                            );
                        }
                    }
                }
            }

            // Stage 3: Output transform A^T M A + bias (+ residual) + ReLU -> out
            unsafe {
                match (add_residual, relu) {
                    (false, true) => dispatch_wino_output::<false, true>(
                        isa, m_buf, b_ptr, o_base, cur, bt, c_out,
                    ),
                    (true, true) => dispatch_wino_output::<true, true>(
                        isa, m_buf, b_ptr, o_base, cur, bt, c_out,
                    ),
                    (false, false) => dispatch_wino_output::<false, false>(
                        isa, m_buf, b_ptr, o_base, cur, bt, c_out,
                    ),
                    (true, false) => dispatch_wino_output::<true, false>(
                        isa, m_buf, b_ptr, o_base, cur, bt, c_out,
                    ),
                }
            }

            cur += bt;
        }
    });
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
