// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! Pre-packed B weight panels and Winograd filter transforms for [super::SimdNet].

use super::pool::AlignedVec;
use super::BOARD_CELLS;
use crate::weights::{ConvWeights, LinearWeights};

// ---------------------------------------------------------------------------
// Pre-packed B weight panels: [panels, K, NR] + padded bias [panels * NR]
// ---------------------------------------------------------------------------

pub(super) struct PackedWeights {
    pub(super) k: usize,
    pub(super) n_out: usize,
    pub(super) nr: usize,
    pub(super) panels: usize,
    /// Layout: `b[(panel * k + p) * nr + lane]`, 64-byte aligned.
    pub(super) b: AlignedVec,
    /// Length `panels * nr` (tail padded with 0.0).
    pub(super) bias: AlignedVec,
}

impl PackedWeights {
    pub(super) fn from_conv3x3(conv: &ConvWeights, nr: usize) -> Result<Self, String> {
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
    pub(super) fn from_dual_head_1x1(
        pol: &ConvWeights,
        val: &ConvWeights,
        nr: usize,
    ) -> Result<Self, String> {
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
    pub(super) fn from_head_linear_permuted(lin: &LinearWeights, nr: usize) -> Self {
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

pub(super) struct PackedWinograd {
    pub(super) c_in: usize,
    pub(super) c_out: usize,
    pub(super) nr: usize,
    pub(super) panels: usize,
    /// 16 frequency planes of `[panels, c_in, nr]`, 64-byte aligned.
    pub(super) u: AlignedVec,
    /// Output bias `[c_out]` applied during the inverse output transform.
    pub(super) bias: AlignedVec,
}

impl PackedWinograd {
    /// Pre-transform 3×3 filter weights `g` into Winograd `F(2×2, 3×3)` domain
    /// `U = G g G^T` (4×4) and pack each of the 16 frequency planes into
    /// `[panels, c_in, nr]` for the active ISA's micro-kernel.
    pub(super) fn from_conv3x3(conv: &ConvWeights, nr: usize) -> Result<Self, String> {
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

pub(super) enum PackedConv3x3 {
    Direct(PackedWeights),
    Winograd(PackedWinograd),
}

pub(super) struct PackedResBlock {
    pub(super) conv1: PackedConv3x3,
    pub(super) conv2: PackedConv3x3,
}

pub(super) fn use_winograd_env() -> bool {
    std::env::var("SBA_SIMD_WINOGRAD")
        .map(|v| {
            !matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "off" | "no"
            )
        })
        .unwrap_or(true)
}
