// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! Winograd F(2x2, 3x3) L1/L2-resident fused per-thread driver.

use super::kernels::{run_microkernel, ResidualMode, SyncConstPtr, SyncMutPtr};
use super::pool::{AlignedVec, ThreadPool};
use super::weights::PackedWinograd;
use super::{Isa, BOARD_CELLS, MAX_NR, WINO_TILES_PER_BOARD, WINO_TILE_BATCH};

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
pub(super) fn run_winograd_conv3x3_parallel(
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
