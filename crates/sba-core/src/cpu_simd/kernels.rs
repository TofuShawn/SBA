// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! Multi-ISA micro-kernels, on-the-fly im2col/A-packing, and parallel GEMM driver.

use super::pool::{AlignedVec, ThreadPool};
use super::weights::PackedWeights;
use super::{Isa, BOARD_CELLS, MAX_MR, MAX_NR};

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
pub(super) unsafe fn run_microkernel(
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
pub(super) unsafe fn dispatch_full_microkernel(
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
pub(super) fn pack_a_conv_in_nchw4(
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
pub(super) fn pack_a_conv3x3_nhwc(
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
pub(super) fn pack_a_rowmajor(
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
pub(super) struct SyncMutPtr(pub(super) *mut f32);
// SAFETY: Each thread writes to a strictly disjoint `[m_begin..m_end]` row slab
// (or its own `tid`-indexed scratch buffer).
unsafe impl Sync for SyncMutPtr {}
impl SyncMutPtr {
    #[inline(always)]
    pub(super) fn get(self) -> *mut f32 {
        self.0
    }
}

#[derive(Clone, Copy)]
pub(super) struct SyncConstPtr(pub(super) *const f32);
// SAFETY: Shared read-only pointer valid for the duration of `parallel_for`.
unsafe impl Sync for SyncConstPtr {}
impl SyncConstPtr {
    #[inline(always)]
    pub(super) fn get(self) -> *const f32 {
        self.0
    }
}

#[derive(Clone, Copy)]
pub(super) enum ResidualMode {
    None,
    /// Add the existing contents of `out` to the GEMM result in place before ReLU.
    /// Safe and alias-free because each tile reads its own `out_tile` only in the
    /// epilogue right before overwriting those exact elements.
    InPlace,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_gemm_parallel<PackA>(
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
