// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! Static Conv+BatchNorm weight packing and execution plan for [super::VulkanNet].

use crate::weights::{AzNetWeights, ConvWeights};

/// Winograd `F(2x2, 3x3)` filter transform `U = G * g * G^T`.
pub(super) fn winograd_transform_filter_3x3(g: [[f32; 3]; 3]) -> [[f32; 4]; 4] {
    let mut t = [[0.0f32; 3]; 4];
    for j in 0..3 {
        t[0][j] = g[0][j];
        t[1][j] = 0.5 * (g[0][j] + g[1][j] + g[2][j]);
        t[2][j] = 0.5 * (g[0][j] - g[1][j] + g[2][j]);
        t[3][j] = g[2][j];
    }
    let mut u = [[0.0f32; 4]; 4];
    for (i, row) in t.iter().enumerate() {
        u[i][0] = row[0];
        u[i][1] = 0.5 * (row[0] + row[1] + row[2]);
        u[i][2] = 0.5 * (row[0] - row[1] + row[2]);
        u[i][3] = row[2];
    }
    u
}

/// IEEE 754 binary32 -> binary16 with round-to-nearest-even (weights are
/// rounded once at plan build; the shader rounds activations with the same
/// mode).
pub(super) fn f32_to_f16(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let mant = x & 0x007f_ffff;
    let exp = ((x >> 23) & 0xff) as i32 - 127;
    if exp == 128 {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    if exp > 15 {
        return sign | 0x7c00;
    }
    if exp >= -14 {
        let mut h = (sign as u32) | (((exp + 15) as u32) << 10) | (mant >> 13);
        let rem = mant & 0x1fff;
        if rem > 0x1000 || (rem == 0x1000 && (h & 1) != 0) {
            h += 1;
        }
        return h as u16;
    }
    if exp >= -24 {
        let m = mant | 0x0080_0000;
        let shift = (-exp - 1) as u32;
        let mut h = m >> shift;
        let rem = m & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        if rem > half || (rem == half && (h & 1) != 0) {
            h += 1;
        }
        return sign | h as u16;
    }
    sign
}

#[derive(Clone, Copy, Debug)]
pub(super) enum BufId {
    Input,
    Packed,
    Act0,
    Act1,
    Act2,
    PolHead,
    ValHead,
    Out,
}

impl BufId {
    pub(super) fn act(i: usize) -> Self {
        match i {
            0 => BufId::Act0,
            1 => BufId::Act1,
            _ => BufId::Act2,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) enum OpKind {
    Pack,
    ConvGeneric {
        cin_pad: u32,
        cout_real: u32,
        cout_pad: u32,
        relu: bool,
        residual: bool,
    },
    ConvFast {
        relu: bool,
        residual: bool,
    },
    Head {
        cin_pad: u32,
    },
    PolFc,
    ValFc,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Op {
    pub(super) kind: OpKind,
    pub(super) src: BufId,
    pub(super) dst: BufId,
    pub(super) res: BufId,
    /// f32 weight offset (the fp32 fallback kernels); the f16 copy of a
    /// ConvFast op's weights sits at `w16_off`.
    pub(super) w_off: u32,
    pub(super) b_off: u32,
    /// f16 weight element offset in `coop_w16` (0 when the op has no f16 copy).
    pub(super) w16_off: u32,
    /// f16 Winograd F(2x2, 3x3) transformed filter U=[16][128][128] offset in `coop_w16`.
    pub(super) wino_w16_off: u32,
}

pub(super) struct PackedPlan {
    pub(super) data: Vec<f32>,
    /// fp16 copy of every ConvFast weight block ([K=1152][128] layout) for
    /// the cooperative-matrix kernel; empty when channels != 128.
    pub(super) coop_w16: Vec<u16>,
    pub(super) ops: Vec<Op>,
    pub(super) channels: usize,
    pub(super) blocks: usize,
}

struct Packer {
    data: Vec<f32>,
}

impl Packer {
    fn new() -> Self {
        Self { data: Vec::new() }
    }

    fn push_aligned(&mut self, vals: &[f32]) -> u32 {
        while !self.data.len().is_multiple_of(4) {
            self.data.push(0.0);
        }
        let off = self.data.len() as u32;
        self.data.extend_from_slice(vals);
        off
    }

    fn push_raw(&mut self, vals: &[f32]) -> u32 {
        let off = self.data.len() as u32;
        self.data.extend_from_slice(vals);
        off
    }

    /// Pack a conv (kernel 1 or 3, square) into [tap*cin_pad + ic][cout_pad],
    /// zero-padding channels to cin_pad/cout_pad. Returns (weight, bias) float offsets.
    fn conv(&mut self, conv: &ConvWeights, cin_pad: usize, cout_pad: usize) -> (u32, u32) {
        let k = conv.kernel;
        let rows = k * k * cin_pad;
        let mut w = vec![0.0f32; rows * cout_pad];
        for ky in 0..k {
            for kx in 0..k {
                for ic in 0..cin_pad {
                    let row = (ky * k + kx) * cin_pad + ic;
                    for oc in 0..cout_pad {
                        if ic < conv.in_channels && oc < conv.out_channels {
                            w[row * cout_pad + oc] =
                                conv.weight[((oc * conv.in_channels + ic) * k * k) + ky * k + kx];
                        }
                    }
                }
            }
        }
        let w_off = self.push_aligned(&w);
        let mut b = vec![0.0f32; cout_pad];
        b[..conv.out_channels].copy_from_slice(&conv.bias);
        let b_off = self.push_aligned(&b);
        (w_off, b_off)
    }
}

impl PackedPlan {
    pub(super) fn from_weights(w: &AzNetWeights) -> Result<Self, String> {
        let channels = w.channels;
        let cpad = channels.div_ceil(4) * 4;
        let fast = channels == 128;
        let mut p = Packer::new();
        let mut ops = Vec::with_capacity(2 * w.blocks + 6);

        ops.push(Op {
            kind: OpKind::Pack,
            src: BufId::Input,
            dst: BufId::Packed,
            res: BufId::Packed,
            w_off: 0,
            b_off: 0,
            w16_off: 0,
            wino_w16_off: 0,
        });

        let (w_off, b_off) = p.conv(&w.conv_in, 4, cpad);
        ops.push(Op {
            kind: OpKind::ConvGeneric {
                cin_pad: 4,
                cout_real: channels as u32,
                cout_pad: cpad as u32,
                relu: true,
                residual: false,
            },
            src: BufId::Packed,
            dst: BufId::Act0,
            res: BufId::Act0,
            w_off,
            b_off,
            w16_off: 0,
            wino_w16_off: 0,
        });

        let conv_kind = |relu: bool, residual: bool| {
            if fast {
                OpKind::ConvFast { relu, residual }
            } else {
                OpKind::ConvGeneric {
                    cin_pad: cpad as u32,
                    cout_real: channels as u32,
                    cout_pad: cpad as u32,
                    relu,
                    residual,
                }
            }
        };
        let conv_dim = if fast { 128 } else { cpad };
        let mut res_idx = 0usize;
        let mut spare_idx = 2usize;
        for block in &w.res_blocks {
            let (w1, b1) = p.conv(&block.conv1, conv_dim, conv_dim);
            ops.push(Op {
                kind: conv_kind(true, false),
                src: BufId::act(res_idx),
                dst: BufId::Act1,
                res: BufId::act(res_idx),
                w_off: w1,
                b_off: b1,
                w16_off: 0,
                wino_w16_off: 0,
            });
            let (w2, b2) = p.conv(&block.conv2, conv_dim, conv_dim);
            ops.push(Op {
                kind: conv_kind(true, true),
                src: BufId::Act1,
                dst: BufId::act(spare_idx),
                res: BufId::act(res_idx),
                w_off: w2,
                b_off: b2,
                w16_off: 0,
                wino_w16_off: 0,
            });
            std::mem::swap(&mut res_idx, &mut spare_idx);
        }
        let final_act = res_idx;

        let (pw, pb) = p.conv(&w.pol_conv, cpad, 8);
        ops.push(Op {
            kind: OpKind::Head {
                cin_pad: cpad as u32,
            },
            src: BufId::act(final_act),
            dst: BufId::PolHead,
            res: BufId::act(final_act),
            w_off: pw,
            b_off: pb,
            w16_off: 0,
            wino_w16_off: 0,
        });
        let (vw, vb) = p.conv(&w.val_conv, cpad, 8);
        ops.push(Op {
            kind: OpKind::Head {
                cin_pad: cpad as u32,
            },
            src: BufId::act(final_act),
            dst: BufId::ValHead,
            res: BufId::act(final_act),
            w_off: vw,
            b_off: vb,
            w16_off: 0,
            wino_w16_off: 0,
        });

        // pol_fc uses torch's row-major [out][in] layout directly: each output
        // row is 648 contiguous floats = 162 vec4 for the vec4 dot-product
        // kernel (no transpose, no strided weight reads).
        let fw = p.push_aligned(&w.pol_fc.weight);
        let fb = p.push_aligned(&w.pol_fc.bias);
        ops.push(Op {
            kind: OpKind::PolFc,
            src: BufId::PolHead,
            dst: BufId::Out,
            res: BufId::Out,
            w_off: fw,
            b_off: fb,
            w16_off: 0,
            wino_w16_off: 0,
        });

        // val_fc1 keeps torch's [64][648] row-major layout (162 vec4 per row).
        let w1_off = p.push_aligned(&w.val_fc1.weight);
        let w2_off = p.push_raw(&w.val_fc2.weight);
        debug_assert_eq!(w2_off as usize, w1_off as usize + 648 * 64);
        let b1_off = p.push_aligned(&w.val_fc1.bias);
        let b2_off = p.push_raw(&w.val_fc2.bias);
        debug_assert_eq!(b2_off as usize, b1_off as usize + 64);
        // Trailing pad so the vec4 bias reads (4 floats at a time) stay in range.
        p.push_raw(&[0.0f32; 4]);
        ops.push(Op {
            kind: OpKind::ValFc,
            src: BufId::ValHead,
            dst: BufId::Out,
            res: BufId::Out,
            w_off: w1_off,
            b_off: b1_off,
            w16_off: 0,
            wino_w16_off: 0,
        });

        // f16 copy of the 10 backbone conv weights. The leading 16 zero
        // elements keep every real offset non-zero (0 means "no f16 copy").
        let mut coop_w16: Vec<u16> = Vec::new();
        if fast {
            coop_w16.resize(16, 0);
            for op in ops.iter_mut() {
                if let OpKind::ConvFast { .. } = op.kind {
                    while !coop_w16.len().is_multiple_of(16) {
                        coop_w16.push(0);
                    }
                    op.w16_off = coop_w16.len() as u32;
                    let src = &p.data[op.w_off as usize..op.w_off as usize + 1152 * 128];
                    coop_w16.extend(src.iter().map(|&v| f32_to_f16(v)));
                    while !coop_w16.len().is_multiple_of(16) {
                        coop_w16.push(0);
                    }
                    op.wino_w16_off = coop_w16.len() as u32;
                    let mut u16_buf = vec![0u16; 16 * 128 * 128];
                    for ic in 0..128 {
                        for oc in 0..128 {
                            let mut g = [[0.0f32; 3]; 3];
                            for ky in 0..3 {
                                for kx in 0..3 {
                                    g[ky][kx] = src[((ky * 3 + kx) * 128 + ic) * 128 + oc];
                                }
                            }
                            let u = winograd_transform_filter_3x3(g);
                            for (i, row) in u.iter().enumerate() {
                                let base = (i * 4) * 128 * 128 + ic * 128 + oc;
                                u16_buf[base] = f32_to_f16(row[0]);
                                u16_buf[base + 128 * 128] = f32_to_f16(row[1]);
                                u16_buf[base + 2 * 128 * 128] = f32_to_f16(row[2]);
                                u16_buf[base + 3 * 128 * 128] = f32_to_f16(row[3]);
                            }
                        }
                    }
                    coop_w16.extend_from_slice(&u16_buf);
                }
            }
        }

        Ok(Self {
            data: p.data,
            coop_w16,
            ops,
            channels,
            blocks: w.blocks,
        })
    }
}
