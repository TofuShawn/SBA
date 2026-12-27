// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! Native Vulkan compute inference for `AzNet` (opt-in `vulkan` feature).
//!
//! Design (docs/Vulkan_Technical_Report.html):
//! - weights come from [`crate::weights::load_folded`] (all 13 BatchNorm layers
//!   folded at load time), packed once into one device-local buffer;
//! - the whole forward is recorded into a SINGLE command buffer with compute
//!   barriers between layers, and only the final policy logits `[N, 81]` plus
//!   values `[N]` are copied back through one staging buffer / one fence wait;
//! - `channels = 128` uses a specialized LDS-tiled implicit-GEMM 3x3 conv
//!   (large + small variants chosen by batch size), while arbitrary
//!   `(channels, blocks)` run on a generic direct conv shader (parity path);
//! - no shader compiler or Vulkan SDK is required at build time: the pinned
//!   SPIR-V blobs are embedded with `include_bytes!` (regenerate with
//!   `shaders/compile.sh` only when editing GLSL).

use crate::weights::{load_folded, AzNetWeights, ConvWeights};
use ash::vk;
use std::ffi::CStr;

const PUSH_SIZE: u32 = 32;

const PACK_SPV: &[u8] = include_bytes!("../shaders/pack_input.spv");
const CONV_GENERIC_SPV: &[u8] = include_bytes!("../shaders/conv_generic.spv");
const CONV_FAST_LARGE_SPV: &[u8] = include_bytes!("../shaders/conv3x3_c128_large.spv");
const CONV_FAST_SMALL_SPV: &[u8] = include_bytes!("../shaders/conv3x3_c128_small.spv");
const HEAD_SPV: &[u8] = include_bytes!("../shaders/head_conv1x1.spv");
const HEAD_C128_SPV: &[u8] = include_bytes!("../shaders/head_conv1x1_c128.spv");
const POL_FC_SPV: &[u8] = include_bytes!("../shaders/pol_fc.spv");
const VAL_FC_SPV: &[u8] = include_bytes!("../shaders/val_fc.spv");
const CONV_SPLIT_SPV: &[u8] = include_bytes!("../shaders/conv3x3_c128_splitk.spv");
const CONV_REDUCE_SPV: &[u8] = include_bytes!("../shaders/conv3x3_c128_reduce.spv");
const CONV_COOP_SPV: &[u8] = include_bytes!("../shaders/conv3x3_c128_coop.spv");
const CONV_COOP_W32_SPV: &[u8] = include_bytes!("../shaders/conv3x3_c128_coop_w32.spv");
const CONV_IN_F16_SPV: &[u8] = include_bytes!("../shaders/conv_in_c4_to_c128_f16.spv");
const HEAD_DUAL_F16_SPV: &[u8] = include_bytes!("../shaders/head_dual_c128_f16.spv");
const HEAD_DUAL_F16_W32_SPV: &[u8] = include_bytes!("../shaders/head_dual_c128_f16_w32.spv");
const WINO_IN_F16_SPV: &[u8] = include_bytes!("../shaders/wino_in_c128_f16.spv");
const WINO_GEMM_COOP_SPV: &[u8] = include_bytes!("../shaders/wino_gemm_c128_coop.spv");
const WINO_GEMM_COOP_W32_SPV: &[u8] = include_bytes!("../shaders/wino_gemm_c128_coop_w32.spv");
const WINO_OUT_F16_SPV: &[u8] = include_bytes!("../shaders/wino_out_c128_f16.spv");

// Batched path: 4x4 register tile per thread, 64x64 tile, 256 threads, K_TILE 16
// (conv3x3_c128_large.spv). Small-tile fallback: 4x4 tile per thread, 32x32
// tile, 64 threads, K_TILE 16 (conv3x3_c128_small.spv); for channels=128 at
// n <= 16, the split-K path below takes over instead.
const FAST_TILE_M_LARGE: u32 = 64;
const FAST_TILE_N_LARGE: u32 = 64;
const FAST_TILE_M_SMALL: u32 = 32;
const FAST_TILE_N_SMALL: u32 = 32;

// Split-K path for small batches (channels = 128 only): each of the 9 filter
// taps is its own 32x32-tile dispatch into a slice of the partial buffer, then
// the reduce pass sums the slices and applies bias / residual / ReLU. Slices
// the single-wave serial k chain of the small kernel 9 ways (n = 1: 12 -> 108
// workgroups). The partial buffer is fixed at SPLIT_MAX_BATCH samples.
const SPLIT_TAPS: u32 = 9;
const SPLIT_MAX_BATCH: usize = 16;
const SPLIT_TILE_M: u32 = 32;
const SPLIT_TILE_N: u32 = 32;
const SPLIT_TAP_WEIGHT_FLOATS: u32 = 128 * 128; // one tap: 128 rows x 128 floats
const SPLIT_TAP_STRIDE_VEC4: u32 = (SPLIT_MAX_BATCH * 81 * 32) as u32;

// Cooperative-matrix path (VK_KHR_cooperative_matrix, fp16 x fp16 -> fp32,
// 16x16x16, subgroup size 32 or 64). `COOP_TILE_M` must match M_TILE in
// conv3x3_c128_coop.comp (gy = 2 covers N_TILE = 64 x 2 = 128 channels).
const COOP_TILE_M: u32 = 64;
const WINO_TILES_PER_BOARD: usize = 25;
const WINO_TILE_M: u32 = 64;

/// Residual tower kernel path selected per batch bucket (autotuned on first
/// launch per GPU/driver and cached alongside the Vulkan pipeline cache).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TowerPath {
    SplitK,
    FastSmall,
    FastLarge,
    CoopMat,
    WinogradCoop,
}

impl TowerPath {
    const AUTOTUNE_CANDIDATES: [Self; 5] = [
        Self::SplitK,
        Self::FastSmall,
        Self::FastLarge,
        Self::CoopMat,
        Self::WinogradCoop,
    ];

    fn tag(self) -> &'static str {
        match self {
            Self::SplitK => "split",
            Self::FastSmall => "small",
            Self::FastLarge => "large",
            Self::CoopMat => "coop",
            Self::WinogradCoop => "wino_coop",
        }
    }

    fn from_tag(s: &str) -> Option<Self> {
        match s.trim() {
            "split" => Some(Self::SplitK),
            "small" => Some(Self::FastSmall),
            "large" => Some(Self::FastLarge),
            "coop" => Some(Self::CoopMat),
            "wino_coop" => Some(Self::WinogradCoop),
            _ => None,
        }
    }
}

const AUTOTUNE_BATCHES: [usize; 6] = [1, 8, 12, 16, 32, 64];

fn autotune_bucket(n: usize) -> usize {
    match n {
        0..=4 => 0,
        5..=8 => 1,
        9..=12 => 2,
        13..=16 => 3,
        17..=48 => 4,
        _ => 5,
    }
}

/// IEEE 754 binary32 -> binary16 with round-to-nearest-even (weights are
/// rounded once at plan build; the shader rounds activations with the same
/// mode).
fn f32_to_f16(v: f32) -> u16 {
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

fn ceil_div(a: u32, b: u32) -> u32 {
    a.div_ceil(b)
}

/// Push-constant payload (8 u32 = 32 bytes). Field meaning is per shader.
fn push_bytes(pc: &[u32; 8]) -> &[u8] {
    bytemuck::cast_slice(pc)
}

#[derive(Clone, Copy, Debug)]
enum BufId {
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
    fn act(i: usize) -> Self {
        match i {
            0 => BufId::Act0,
            1 => BufId::Act1,
            _ => BufId::Act2,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum OpKind {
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
struct Op {
    kind: OpKind,
    src: BufId,
    dst: BufId,
    res: BufId,
    /// f32 weight offset (the fp32 fallback kernels); the f16 copy of a
    /// ConvFast op's weights sits at `w16_off`.
    w_off: u32,
    b_off: u32,
    /// f16 weight element offset in `coop_w16` (0 when the op has no f16 copy).
    w16_off: u32,
    /// f16 Winograd F(2x2, 3x3) transformed filter U=[16][128][128] offset in `coop_w16`.
    wino_w16_off: u32,
}

struct PackedPlan {
    data: Vec<f32>,
    /// fp16 copy of every ConvFast weight block ([K=1152][128] layout) for
    /// the cooperative-matrix kernel; empty when channels != 128.
    coop_w16: Vec<u16>,
    ops: Vec<Op>,
    channels: usize,
    blocks: usize,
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
    fn from_weights(w: &AzNetWeights) -> Result<Self, String> {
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
                            let mut t = [[0.0f32; 3]; 4];
                            for j in 0..3 {
                                t[0][j] = g[0][j];
                                t[1][j] = 0.5 * (g[0][j] + g[1][j] + g[2][j]);
                                t[2][j] = 0.5 * (g[0][j] - g[1][j] + g[2][j]);
                                t[3][j] = g[2][j];
                            }
                            for (i, row) in t.iter().enumerate() {
                                let u0 = row[0];
                                let u1 = 0.5 * (row[0] + row[1] + row[2]);
                                let u2 = 0.5 * (row[0] - row[1] + row[2]);
                                let u3 = row[2];
                                let base = (i * 4) * 128 * 128 + ic * 128 + oc;
                                u16_buf[base] = f32_to_f16(u0);
                                u16_buf[base + 128 * 128] = f32_to_f16(u1);
                                u16_buf[base + 2 * 128 * 128] = f32_to_f16(u2);
                                u16_buf[base + 3 * 128 * 128] = f32_to_f16(u3);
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

struct GpuBuffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size: vk::DeviceSize,
    coherent: bool,
    /// Persistent host mapping for staging buffers (null when never mapped).
    map_ptr: *mut u8,
}

impl GpuBuffer {
    fn null() -> Self {
        Self {
            buffer: vk::Buffer::null(),
            memory: vk::DeviceMemory::null(),
            size: 0,
            coherent: false,
            map_ptr: std::ptr::null_mut(),
        }
    }
}

struct RuntimeBuffers {
    input: GpuBuffer,
    packed: GpuBuffer,
    act: [GpuBuffer; 3],
    pol_head: GpuBuffer,
    val_head: GpuBuffer,
    out: GpuBuffer,
    /// Split-K tap partials for the small-batch channels=128 conv path.
    partial: GpuBuffer,
    /// Winograd F(2x2, 3x3) FP16 scratch buffers V and M ([16][N*25][128]).
    wino_v: GpuBuffer,
    wino_m: GpuBuffer,
}

impl RuntimeBuffers {
    fn iter(&self) -> impl Iterator<Item = &GpuBuffer> {
        [
            &self.input,
            &self.packed,
            &self.act[0],
            &self.act[1],
            &self.act[2],
            &self.pol_head,
            &self.val_head,
            &self.out,
            &self.partial,
            &self.wino_v,
            &self.wino_m,
        ]
        .into_iter()
    }
}

struct RuntimeState {
    capacity: usize,
    /// True when `bufs.input` lives in ReBAR / unified
    /// `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` memory (fast CPU sequential
    /// writes, zero input staging copy).
    direct_in: bool,
    /// True ONLY when `bufs.out` lives in host-cached unified memory
    /// (`DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT | HOST_CACHED`). Never set
    /// on discrete GPU write-combined PCIe BAR memory, where CPU reads stall.
    direct_out: bool,
    bufs: RuntimeBuffers,
    staging_in: GpuBuffer,
    staging_out: GpuBuffer,
    desc_pool: vk::DescriptorPool,
    desc_sets: Vec<vk::DescriptorSet>,
}

#[cfg_attr(test, derive(Default))]
struct Pipelines {
    dsl: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline_cache: vk::PipelineCache,
    pack: vk::Pipeline,
    conv_generic: vk::Pipeline,
    fast_large: Option<vk::Pipeline>,
    fast_small: Option<vk::Pipeline>,
    head: vk::Pipeline,
    head_c128: Option<vk::Pipeline>,
    pol_fc: vk::Pipeline,
    val_fc: vk::Pipeline,
    split: Option<vk::Pipeline>,
    reduce: Option<vk::Pipeline>,
    conv_coop_plain: Option<vk::Pipeline>,
    conv_coop_res: Option<vk::Pipeline>,
    conv_in_f16: Option<vk::Pipeline>,
    head_dual_f16: Option<vk::Pipeline>,
    wino_in_f16: Option<vk::Pipeline>,
    wino_gemm_coop: Option<vk::Pipeline>,
    wino_out_plain: Option<vk::Pipeline>,
    wino_out_res: Option<vk::Pipeline>,
}

const CMD_CACHE_CAP: usize = 16;

struct PipeSlot {
    runtime: RuntimeState,
    cmd_cache: Vec<(usize, vk::CommandBuffer)>,
    fence: vk::Fence,
    in_flight_n: Option<usize>,
}

pub struct VulkanNet {
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
    queue: vk::Queue,
    cmd_pool: vk::CommandPool,
    cmd_buf: vk::CommandBuffer,
    cmd_cache: Vec<(usize, vk::CommandBuffer)>,
    fence: vk::Fence,
    in_flight_n: Option<usize>,
    in_flight_qp: Option<vk::QueryPool>,
    pipe_slot: Option<PipeSlot>,
    query_pool: Option<vk::QueryPool>,
    query_count: u32,
    timestamp_period: f32,
    timestamp_valid_bits: u32,
    timestamp_supported: bool,
    profile_enabled: bool,
    profile_ms: Vec<(String, f64)>,
    op_names: Vec<String>,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    max_storage_buffer_range: u64,
    max_compute_work_group_count: [u32; 3],
    weights_buf: GpuBuffer,
    weights_f16_buf: GpuBuffer,
    plan: PackedPlan,
    pipelines: Pipelines,
    runtime: RuntimeState,
    device_name: String,
    tower_table: [TowerPath; 6],
}

// SAFETY: `VulkanNet` exclusively owns every Vulkan handle it stores (it is
// neither `Clone` nor shared behind an `Arc`), and the only non-`Send` field
// is `GpuBuffer::map_ptr`, a host-visible persistent mapping that is only
// dereferenced through `&mut self`. Moving the whole net to the inference
// worker thread before first use (the `worker::spawn_net` path) therefore
// keeps every Vulkan call externally synchronized on one thread at a time.
unsafe impl Send for VulkanNet {}

impl VulkanNet {
    pub fn from_safetensors(bytes: &[u8]) -> Result<Self, String> {
        let weights = load_folded(bytes)?;
        Self::from_weights(&weights)
    }

    pub fn from_weights(weights: &AzNetWeights) -> Result<Self, String> {
        let plan = PackedPlan::from_weights(weights)?;
        unsafe { Self::build(plan) }
    }

    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    pub fn channels(&self) -> usize {
        self.plan.channels
    }

    pub fn blocks(&self) -> usize {
        self.plan.blocks
    }

    /// True when the channels=128 backbone convs run on cooperative
    /// matrices (VK_KHR_cooperative_matrix); false when the device fell
    /// back to the fp32 kernels (or SBA_VK_FP32_CONV forced them).
    pub fn cooperative_matrix(&self) -> bool {
        tower_path_supported(TowerPath::CoopMat, 1, &self.pipelines)
    }

    pub fn winograd_coop(&self) -> bool {
        tower_path_supported(TowerPath::WinogradCoop, 1, &self.pipelines)
    }

    /// Enable per-dispatch GPU timestamp capture (benchmark diagnostics).
    pub fn set_profile(&mut self, on: bool) {
        if on && (!self.timestamp_supported || self.query_pool.is_none()) {
            eprintln!(
                "[sba-core/vulkan] compute queue does not support timestamp queries (timestamp_valid_bits == 0); profiling disabled"
            );
            self.profile_enabled = false;
        } else {
            self.profile_enabled = on;
        }
    }

    /// Per-dispatch timings from the most recent profiled forward (ms).
    pub fn profile_ms(&self) -> &[(String, f64)] {
        &self.profile_ms
    }

    unsafe fn build(plan: PackedPlan) -> Result<Self, String> {
        let entry = ash::Entry::load().map_err(|e| format!("vulkan loader unavailable: {e}"))?;
        let app_info = vk::ApplicationInfo::default()
            .application_name(c"sba-core")
            .application_version(vk::make_api_version(0, 0, 1, 0))
            .engine_name(c"sba-core")
            .engine_version(vk::make_api_version(0, 0, 1, 0))
            .api_version(vk::API_VERSION_1_1);
        let ici = vk::InstanceCreateInfo {
            p_application_info: &app_info,
            ..Default::default()
        };
        let instance = entry
            .create_instance(&ici, None)
            .map_err(|e| format!("vkCreateInstance failed: {e:?}"))?;
        // Guards destroy every partially-created handle if a later init step
        // returns Err through `?` (instance, device, then device resources).
        let mut init = InitGuard {
            instance: Some(instance),
            device: None,
        };
        let instance = init.instance.as_ref().unwrap();

        let phys_devs = instance
            .enumerate_physical_devices()
            .map_err(|e| format!("vkEnumeratePhysicalDevices failed: {e:?}"))?;
        if phys_devs.is_empty() {
            return Err(String::from("no Vulkan physical devices"));
        }
        let mut chosen: Option<(vk::PhysicalDevice, u32, String, bool, u32)> = None;
        for pd in phys_devs {
            let props = instance.get_physical_device_properties(pd);
            let qf = instance.get_physical_device_queue_family_properties(pd);
            let Some(qidx) = qf
                .iter()
                .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            else {
                continue;
            };
            let ts_bits = qf[qidx].timestamp_valid_bits;
            let name = CStr::from_ptr(props.device_name.as_ptr())
                .to_string_lossy()
                .into_owned();
            let discrete = props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU;
            if chosen.as_ref().map(|c| !c.3 && discrete).unwrap_or(true) {
                chosen = Some((pd, qidx as u32, name, discrete, ts_bits));
            }
        }
        let (physical_device, queue_family, device_name, _, timestamp_valid_bits) =
            chosen.ok_or_else(|| String::from("no Vulkan device with a compute queue"))?;
        let timestamp_supported = timestamp_valid_bits != 0;
        let device_props = instance.get_physical_device_properties(physical_device);
        let timestamp_period = device_props.limits.timestamp_period;
        let max_storage_buffer_range = device_props.limits.max_storage_buffer_range as u64;
        let max_compute_work_group_count = device_props.limits.max_compute_work_group_count;

        let priority = [1.0f32];
        let qci = vk::DeviceQueueCreateInfo {
            queue_family_index: queue_family,
            queue_count: 1,
            p_queue_priorities: priority.as_ptr(),
            ..Default::default()
        };
        // Cooperative-matrix support is probed before device creation: the
        // extension + features must be enabled at create time, and a device
        // without them silently keeps the fp32 conv kernels.
        // SBA_VK_FP32_CONV=1 forces the exact fp32 conv kernels (A/B and
        // parity checks against the reference without rebuilding).
        let coopmat_caps = if plan.channels == 128 && std::env::var_os("SBA_VK_FP32_CONV").is_none()
        {
            detect_coopmat(&entry, instance, physical_device)
        } else {
            None
        };
        let coopmat = coopmat_caps.is_some();
        let coopmat_ssc = coopmat_caps.is_some_and(|c| c.subgroup_size_control);
        let mut f16_features = vk::PhysicalDeviceShaderFloat16Int8Features::default();
        let mut storage16_features = vk::PhysicalDevice16BitStorageFeatures::default();
        let mut cm_features = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
        let mut vmm_features = vk::PhysicalDeviceVulkanMemoryModelFeatures::default();
        let mut ssc_features = vk::PhysicalDeviceSubgroupSizeControlFeatures::default();
        let mut ext_names: Vec<*const std::ffi::c_char> = if coopmat {
            f16_features.shader_float16 = vk::TRUE;
            storage16_features.storage_buffer16_bit_access = vk::TRUE;
            cm_features.cooperative_matrix = vk::TRUE;
            vmm_features.vulkan_memory_model = vk::TRUE;
            vec![
                c"VK_KHR_cooperative_matrix".as_ptr(),
                c"VK_KHR_shader_float16_int8".as_ptr(),
                c"VK_KHR_vulkan_memory_model".as_ptr(),
            ]
        } else {
            Vec::new()
        };
        if coopmat_ssc {
            ssc_features.subgroup_size_control = vk::TRUE;
            ssc_features.compute_full_subgroups = vk::TRUE;
            ext_names.push(c"VK_EXT_subgroup_size_control".as_ptr());
        }
        let device = {
            let mut dci = vk::DeviceCreateInfo {
                queue_create_info_count: 1,
                p_queue_create_infos: &qci,
                enabled_extension_count: ext_names.len() as u32,
                pp_enabled_extension_names: if ext_names.is_empty() {
                    std::ptr::null()
                } else {
                    ext_names.as_ptr()
                },
                ..Default::default()
            };
            if coopmat {
                dci = dci
                    .push_next(&mut f16_features)
                    .push_next(&mut storage16_features)
                    .push_next(&mut cm_features)
                    .push_next(&mut vmm_features);
                if coopmat_ssc {
                    dci = dci.push_next(&mut ssc_features);
                }
            }
            instance
                .create_device(physical_device, &dci, None)
                .map_err(|e| format!("vkCreateDevice failed: {e:?}"))?
        };
        init.device = Some(device);
        let device = init.device.as_ref().unwrap();
        let queue = device.get_device_queue(queue_family, 0);
        let mem_props = instance.get_physical_device_memory_properties(physical_device);

        let mut guard = BuildGuard::new(device);
        let cmd_pool = device
            .create_command_pool(
                &vk::CommandPoolCreateInfo {
                    queue_family_index: queue_family,
                    flags: vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
                    ..Default::default()
                },
                None,
            )
            .map_err(|e| format!("vkCreateCommandPool failed: {e:?}"))?;
        guard.cmd_pool = Some(cmd_pool);
        let cmd_buf = device
            .allocate_command_buffers(&vk::CommandBufferAllocateInfo {
                command_pool: cmd_pool,
                level: vk::CommandBufferLevel::PRIMARY,
                command_buffer_count: 1,
                ..Default::default()
            })
            .map_err(|e| format!("vkAllocateCommandBuffers failed: {e:?}"))?[0];
        let fence = device
            .create_fence(&vk::FenceCreateInfo::default(), None)
            .map_err(|e| format!("vkCreateFence failed: {e:?}"))?;
        guard.fence = Some(fence);
        let query_count = plan.ops.len() as u32 + 1;
        let query_pool = if timestamp_supported {
            let qp = device
                .create_query_pool(
                    &vk::QueryPoolCreateInfo {
                        query_type: vk::QueryType::TIMESTAMP,
                        query_count,
                        ..Default::default()
                    },
                    None,
                )
                .map_err(|e| format!("vkCreateQueryPool failed: {e:?}"))?;
            guard.query_pool = Some(qp);
            Some(qp)
        } else {
            None
        };

        // Descriptor set layout: 0 src, 1 dst, 2 residual, 3 weights (f32),
        // 4 f16 weights (cooperative-matrix conv only; other shaders ignore it).
        let bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..5u32)
            .map(|b| vk::DescriptorSetLayoutBinding {
                binding: b,
                descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: vk::ShaderStageFlags::COMPUTE,
                p_immutable_samplers: std::ptr::null(),
                ..Default::default()
            })
            .collect();
        let dsl = device
            .create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo {
                    binding_count: bindings.len() as u32,
                    p_bindings: bindings.as_ptr(),
                    ..Default::default()
                },
                None,
            )
            .map_err(|e| format!("vkCreateDescriptorSetLayout failed: {e:?}"))?;
        guard.dsl = Some(dsl);
        let push_range = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::COMPUTE,
            offset: 0,
            size: PUSH_SIZE,
        }];
        let layout = device
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo {
                    set_layout_count: 1,
                    p_set_layouts: &dsl,
                    push_constant_range_count: 1,
                    p_push_constant_ranges: push_range.as_ptr(),
                    ..Default::default()
                },
                None,
            )
            .map_err(|e| format!("vkCreatePipelineLayout failed: {e:?}"))?;
        guard.layout = Some(layout);

        let cache_path = pipeline_cache_path(&device_props);
        let initial_cache = std::fs::read(&cache_path).unwrap_or_default();
        let pipeline_cache = device
            .create_pipeline_cache(
                &vk::PipelineCacheCreateInfo {
                    initial_data_size: initial_cache.len(),
                    p_initial_data: if initial_cache.is_empty() {
                        std::ptr::null()
                    } else {
                        initial_cache.as_ptr() as *const std::ffi::c_void
                    },
                    ..Default::default()
                },
                None,
            )
            .or_else(|e| {
                eprintln!(
                    "[sba-core/vulkan] pipeline cache load failed ({}): {e:?}; retrying empty",
                    cache_path.display()
                );
                // Retry with an empty cache if the on-disk file was corrupt so
                // save_pipeline_cache can cleanly overwrite it afterward.
                device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)
            })
            .unwrap_or_else(|e| {
                eprintln!(
                    "[sba-core/vulkan] vkCreatePipelineCache failed: {e:?}; continuing uncached"
                );
                vk::PipelineCache::null()
            });
        if pipeline_cache != vk::PipelineCache::null() {
            guard.pipeline_cache = Some(pipeline_cache);
        }

        let max_invocations = device_props.limits.max_compute_work_group_invocations;
        if max_invocations < 256 {
            return Err(format!(
                "Vulkan device maxComputeWorkGroupInvocations ({max_invocations}) < 256 required by pack_input shader"
            ));
        }
        let fast = plan.channels == 128;
        let pack = create_pipeline(device, layout, pipeline_cache, PACK_SPV)?;
        guard.pipelines.push(pack);
        let conv_generic = create_pipeline(device, layout, pipeline_cache, CONV_GENERIC_SPV)?;
        guard.pipelines.push(conv_generic);
        // Check device shared-memory limit before building high-shmem kernels
        // (Vulkan 1.1 only guarantees 16 KiB; fall back to smaller/generic kernels).
        const CONV_FAST_LARGE_SHMEM: u32 = 17_408;
        const HEAD_C128_SHMEM: u32 = 12_288;
        let max_shmem = device_props.limits.max_compute_shared_memory_size;
        let (fast_large, fast_small) = if fast {
            let large = if max_shmem >= CONV_FAST_LARGE_SHMEM {
                let p = create_pipeline(device, layout, pipeline_cache, CONV_FAST_LARGE_SPV)?;
                guard.pipelines.push(p);
                Some(p)
            } else {
                None
            };
            let small = create_pipeline(device, layout, pipeline_cache, CONV_FAST_SMALL_SPV)?;
            guard.pipelines.push(small);
            (large, Some(small))
        } else {
            (None, None)
        };
        let head = create_pipeline(device, layout, pipeline_cache, HEAD_SPV)?;
        guard.pipelines.push(head);
        let head_c128 = if fast && max_shmem >= HEAD_C128_SHMEM {
            let p = create_pipeline(device, layout, pipeline_cache, HEAD_C128_SPV)?;
            guard.pipelines.push(p);
            Some(p)
        } else {
            None
        };
        let (split, reduce) = if fast {
            let s = create_pipeline(device, layout, pipeline_cache, CONV_SPLIT_SPV)?;
            guard.pipelines.push(s);
            let r = create_pipeline(device, layout, pipeline_cache, CONV_REDUCE_SPV)?;
            guard.pipelines.push(r);
            (Some(s), Some(r))
        } else {
            (None, None)
        };
        let (coop_spv, head_dual_spv, wino_gemm_spv, conv_coop_shmem) =
            if coopmat_caps.map(|c| c.subgroup_size) == Some(32) {
                (
                    CONV_COOP_W32_SPV,
                    HEAD_DUAL_F16_W32_SPV,
                    WINO_GEMM_COOP_W32_SPV,
                    24_064u32,
                )
            } else {
                (
                    CONV_COOP_SPV,
                    HEAD_DUAL_F16_SPV,
                    WINO_GEMM_COOP_SPV,
                    22_016u32,
                )
            };
        let coop_req_sg =
            coopmat_caps.and_then(|c| c.subgroup_size_control.then_some(c.subgroup_size));
        const HEAD_DUAL_SHMEM: u32 = 15_360;
        let (conv_coop_plain, conv_coop_res, conv_in_f16, head_dual_f16) =
            if fast && coopmat && max_shmem >= conv_coop_shmem && max_shmem >= HEAD_DUAL_SHMEM {
                let p_plain = create_pipeline_spec(
                    device,
                    layout,
                    pipeline_cache,
                    coop_spv,
                    &[1, 0],
                    coop_req_sg,
                )?;
                guard.pipelines.push(p_plain);
                let p_res = create_pipeline_spec(
                    device,
                    layout,
                    pipeline_cache,
                    coop_spv,
                    &[1, 1],
                    coop_req_sg,
                )?;
                guard.pipelines.push(p_res);
                let p_in = create_pipeline(device, layout, pipeline_cache, CONV_IN_F16_SPV)?;
                guard.pipelines.push(p_in);
                let p_head = create_pipeline_spec(
                    device,
                    layout,
                    pipeline_cache,
                    head_dual_spv,
                    &[],
                    coop_req_sg,
                )?;
                guard.pipelines.push(p_head);
                (Some(p_plain), Some(p_res), Some(p_in), Some(p_head))
            } else {
                (None, None, None, None)
            };
        let (wino_in_f16, wino_gemm_coop, wino_out_plain, wino_out_res) =
            if conv_coop_plain.is_some() && std::env::var_os("SBA_VK_NO_WINOGRAD").is_none() {
                let p_win = create_pipeline(device, layout, pipeline_cache, WINO_IN_F16_SPV)?;
                guard.pipelines.push(p_win);
                let p_wgemm = create_pipeline_spec(
                    device,
                    layout,
                    pipeline_cache,
                    wino_gemm_spv,
                    &[],
                    coop_req_sg,
                )?;
                guard.pipelines.push(p_wgemm);
                let p_wout_plain = create_pipeline_spec(
                    device,
                    layout,
                    pipeline_cache,
                    WINO_OUT_F16_SPV,
                    &[1, 0],
                    None,
                )?;
                guard.pipelines.push(p_wout_plain);
                let p_wout_res = create_pipeline_spec(
                    device,
                    layout,
                    pipeline_cache,
                    WINO_OUT_F16_SPV,
                    &[1, 1],
                    None,
                )?;
                guard.pipelines.push(p_wout_res);
                (
                    Some(p_win),
                    Some(p_wgemm),
                    Some(p_wout_plain),
                    Some(p_wout_res),
                )
            } else {
                (None, None, None, None)
            };
        let pol_fc = create_pipeline(device, layout, pipeline_cache, POL_FC_SPV)?;
        guard.pipelines.push(pol_fc);
        let val_fc = create_pipeline(device, layout, pipeline_cache, VAL_FC_SPV)?;
        guard.pipelines.push(val_fc);
        if pipeline_cache != vk::PipelineCache::null() {
            save_pipeline_cache(device, pipeline_cache, &cache_path);
        }
        let pipelines = Pipelines {
            dsl,
            layout,
            pipeline_cache,
            pack,
            conv_generic,
            fast_large,
            fast_small,
            head,
            head_c128,
            pol_fc,
            val_fc,
            split,
            reduce,
            conv_coop_plain,
            conv_coop_res,
            conv_in_f16,
            head_dual_f16,
            wino_in_f16,
            wino_gemm_coop,
            wino_out_plain,
            wino_out_res,
        };

        let weights_buf = create_buffer(
            device,
            &mem_props,
            (plan.data.len() * 4).max(16) as vk::DeviceSize,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        guard.weights_buf = Some(weights_buf);
        upload_bytes(
            device,
            &mem_props,
            bytemuck::cast_slice(&plan.data),
            guard.weights_buf.as_ref().unwrap(),
            queue,
            queue_family,
        )?;
        let weights_f16_buf = create_buffer(
            device,
            &mem_props,
            (plan.coop_w16.len() * 2).max(16) as vk::DeviceSize,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        guard.weights_f16_buf = Some(weights_f16_buf);
        upload_bytes(
            device,
            &mem_props,
            bytemuck::cast_slice(&plan.coop_w16),
            guard.weights_f16_buf.as_ref().unwrap(),
            queue,
            queue_family,
        )?;

        let init_cap = if fast { 256 } else { 64 };
        let runtime = build_runtime(
            device,
            &mem_props,
            &plan,
            &pipelines,
            guard.weights_buf.as_ref().unwrap().buffer,
            guard.weights_f16_buf.as_ref().unwrap().buffer,
            guard.weights_f16_buf.as_ref().unwrap().size,
            init_cap,
            max_storage_buffer_range,
        )?;
        guard.runtime = Some(runtime);

        let mut op_names = Vec::with_capacity(plan.ops.len());
        op_names.push(String::from("pack"));
        op_names.push(String::from("conv_in"));
        for i in 0..plan.blocks {
            op_names.push(format!("block{i}.conv1"));
            op_names.push(format!("block{i}.conv2"));
        }
        op_names.push(String::from("pol_conv"));
        op_names.push(String::from("val_conv"));
        op_names.push(String::from("pol_fc"));
        op_names.push(String::from("val_fc"));
        debug_assert_eq!(op_names.len(), plan.ops.len());

        let weights_buf = guard.weights_buf.take().unwrap();
        let weights_f16_buf = guard.weights_f16_buf.take().unwrap();
        let runtime = guard.runtime.take().unwrap();
        guard.disarm();
        drop(guard);
        let device = init.device.take().unwrap();
        let instance = init.instance.take().unwrap();

        let default_table = default_tower_table(&pipelines);
        let autotune_path = autotune_cache_path(&device_props, &pipelines);
        let cached_table = if fast {
            load_autotune_table(&autotune_path, &pipelines)
        } else {
            None
        };
        let mut net = Self {
            _entry: entry,
            instance,
            device,
            queue,
            cmd_pool,
            cmd_buf,
            cmd_cache: Vec::new(),
            fence,
            in_flight_n: None,
            in_flight_qp: None,
            pipe_slot: None,
            query_pool,
            query_count,
            timestamp_period,
            timestamp_valid_bits,
            timestamp_supported,
            profile_enabled: false,
            profile_ms: Vec::new(),
            op_names,
            mem_props,
            max_storage_buffer_range,
            max_compute_work_group_count,
            weights_buf,
            weights_f16_buf,
            plan,
            pipelines,
            runtime,
            device_name,
            tower_table: cached_table.unwrap_or(default_table),
        };
        if fast && cached_table.is_none() && std::env::var_os("SBA_VK_NO_AUTOTUNE").is_none() {
            net.run_autotune(&autotune_path);
        }
        Ok(net)
    }

    pub fn forward_batch(&mut self, planes: &[[f32; 324]]) -> Result<(Vec<f32>, Vec<f32>), String> {
        let n = planes.len();
        self.forward_with(n, |dst| {
            for (i, p) in planes.iter().enumerate() {
                dst[i * 324..(i + 1) * 324].copy_from_slice(p);
            }
        })
    }

    pub fn forward_flat(&mut self, flat: &[f32]) -> Result<(Vec<f32>, Vec<f32>), String> {
        if !flat.len().is_multiple_of(324) {
            return Err(format!(
                "flat input length {} is not a multiple of 324",
                flat.len()
            ));
        }
        let n = flat.len() / 324;
        self.forward_with(n, |dst| dst.copy_from_slice(flat))
    }

    fn forward_with<F: FnOnce(&mut [f32])>(
        &mut self,
        n: usize,
        fill: F,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        if n == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        self.submit_slot_with(0, n, fill)?;
        self.collect_slot_raw(0)
    }

    fn ensure_pipe_slot(&mut self, init_cap: usize) -> Result<(), String> {
        if self.pipe_slot.is_some() {
            return Ok(());
        }
        let cap = init_cap
            .checked_next_power_of_two()
            .ok_or_else(|| format!("batch size {init_cap} overflows capacity rounding"))?
            .max(64);
        let runtime = unsafe {
            build_runtime(
                &self.device,
                &self.mem_props,
                &self.plan,
                &self.pipelines,
                self.weights_buf.buffer,
                self.weights_f16_buf.buffer,
                self.weights_f16_buf.size,
                cap,
                self.max_storage_buffer_range,
            )?
        };
        let fence = unsafe {
            match self
                .device
                .create_fence(&vk::FenceCreateInfo::default(), None)
            {
                Ok(f) => f,
                Err(e) => {
                    destroy_runtime(&self.device, &runtime);
                    return Err(format!("vkCreateFence(pipe) failed: {e:?}"));
                }
            }
        };
        self.pipe_slot = Some(PipeSlot {
            runtime,
            cmd_cache: Vec::new(),
            fence,
            in_flight_n: None,
        });
        Ok(())
    }

    fn grow_slot(&mut self, slot: usize, n: usize) -> Result<(), String> {
        let new_cap = n
            .checked_next_power_of_two()
            .ok_or_else(|| format!("batch size {n} overflows capacity rounding"))?
            .max(64);
        unsafe {
            self.device
                .device_wait_idle()
                .map_err(|e| format!("vkDeviceWaitIdle failed: {e:?}"))?;
        }
        let new_rt = unsafe {
            build_runtime(
                &self.device,
                &self.mem_props,
                &self.plan,
                &self.pipelines,
                self.weights_buf.buffer,
                self.weights_f16_buf.buffer,
                self.weights_f16_buf.size,
                new_cap,
                self.max_storage_buffer_range,
            )?
        };
        let (old, cache) = if slot == 0 {
            (
                std::mem::replace(&mut self.runtime, new_rt),
                std::mem::take(&mut self.cmd_cache),
            )
        } else {
            let ps = self.pipe_slot.as_mut().expect("pipe slot initialized");
            (
                std::mem::replace(&mut ps.runtime, new_rt),
                std::mem::take(&mut ps.cmd_cache),
            )
        };
        if !cache.is_empty() {
            let bufs: Vec<vk::CommandBuffer> = cache.into_iter().map(|(_, c)| c).collect();
            unsafe { self.device.free_command_buffers(self.cmd_pool, &bufs) };
        }
        unsafe { destroy_runtime(&self.device, &old) };
        Ok(())
    }

    fn submit_slot_with<F: FnOnce(&mut [f32])>(
        &mut self,
        slot: usize,
        n: usize,
        fill: F,
    ) -> Result<(), String> {
        if slot > 1 {
            return Err(format!("invalid Vulkan pipeline slot {slot}"));
        }
        if n == 0 {
            if slot == 0 {
                self.in_flight_n = Some(0);
                self.in_flight_qp = None;
            } else if let Some(ps) = self.pipe_slot.as_mut() {
                ps.in_flight_n = Some(0);
            }
            return Ok(());
        }
        let in_len = n
            .checked_mul(324)
            .ok_or_else(|| format!("batch size {n} overflows input element count"))?;
        let out_logits_len = n
            .checked_mul(81)
            .ok_or_else(|| format!("batch size {n} overflows policy element count"))?;
        let _ = n
            .checked_mul(82)
            .ok_or_else(|| format!("batch size {n} overflows output element count"))?;
        let _ = u32::try_from(out_logits_len)
            .map_err(|_| format!("batch size {n} exceeds u32 element index range"))?;
        if slot == 1 {
            self.ensure_pipe_slot(n)?;
        }
        let cap = if slot == 0 {
            self.runtime.capacity
        } else {
            self.pipe_slot.as_ref().unwrap().runtime.capacity
        };
        if n > cap {
            self.grow_slot(slot, n)?;
        }
        unsafe {
            let rt = if slot == 0 {
                &self.runtime
            } else {
                &self.pipe_slot.as_ref().unwrap().runtime
            };
            let in_buf = if rt.direct_in {
                &rt.bufs.input
            } else {
                &rt.staging_in
            };
            let ptr = in_buf.map_ptr as *mut f32;
            if ptr.is_null() {
                return Err(String::from("input buffer is not mapped"));
            }
            let dst = std::slice::from_raw_parts_mut(ptr, in_len);
            fill(dst);
        }
        let (cmd, active_qp) = self.get_or_record_slot_cmd(slot, n)?;
        let fence = if slot == 0 {
            self.fence
        } else {
            self.pipe_slot.as_ref().unwrap().fence
        };
        unsafe {
            let submit = vk::SubmitInfo {
                command_buffer_count: 1,
                p_command_buffers: &cmd,
                ..Default::default()
            };
            self.device
                .queue_submit(self.queue, &[submit], fence)
                .map_err(|e| format!("vkQueueSubmit failed: {e:?}"))?;
        }
        if slot == 0 {
            self.in_flight_n = Some(n);
            self.in_flight_qp = active_qp;
        } else {
            self.pipe_slot.as_mut().unwrap().in_flight_n = Some(n);
        }
        Ok(())
    }

    fn slot_ready(&self, slot: usize) -> bool {
        let (in_flight, fence) = if slot == 0 {
            (self.in_flight_n, self.fence)
        } else if let Some(ps) = self.pipe_slot.as_ref() {
            (ps.in_flight_n, ps.fence)
        } else {
            return true;
        };
        match in_flight {
            None | Some(0) => true,
            Some(_) => matches!(unsafe { self.device.get_fence_status(fence) }, Ok(true)),
        }
    }

    fn wait_slot_fence(&mut self, slot: usize) -> Result<usize, String> {
        let (n_opt, fence, active_qp) = if slot == 0 {
            (
                self.in_flight_n.take(),
                self.fence,
                self.in_flight_qp.take(),
            )
        } else if let Some(ps) = self.pipe_slot.as_mut() {
            (ps.in_flight_n.take(), ps.fence, None)
        } else {
            (None, vk::Fence::null(), None)
        };
        let n = match n_opt {
            None => {
                return Err(format!(
                    "collect_slot({slot}) called with no in-flight batch"
                ))
            }
            Some(0) => return Ok(0),
            Some(n) => n,
        };
        unsafe {
            let spin_deadline = std::time::Instant::now() + std::time::Duration::from_micros(1500);
            let wait_res: Result<(), String> = loop {
                match self.device.get_fence_status(fence) {
                    Ok(true) => break Ok(()),
                    Ok(false) => {
                        if std::time::Instant::now() >= spin_deadline {
                            break self
                                .device
                                .wait_for_fences(&[fence], true, u64::MAX)
                                .map_err(|e| format!("vkWaitForFences failed: {e:?}"));
                        }
                        std::hint::spin_loop();
                    }
                    Err(e) => break Err(format!("vkGetFenceStatus failed: {e:?}")),
                }
            };
            if let Err(err) = wait_res {
                let _ = self.device.device_wait_idle();
                let _ = self.device.reset_fences(&[fence]);
                return Err(err);
            }
            self.device
                .reset_fences(&[fence])
                .map_err(|e| format!("vkResetFences failed: {e:?}"))?;
            if let Some(qp) = active_qp {
                let mut raw = vec![0u64; self.query_count as usize];
                self.device
                    .get_query_pool_results(
                        qp,
                        0,
                        &mut raw,
                        vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                    )
                    .map_err(|e| format!("get_query_pool_results failed: {e:?}"))?;
                self.profile_ms.clear();
                let ts_mask = if self.timestamp_valid_bits >= 64 {
                    u64::MAX
                } else {
                    (1u64 << self.timestamp_valid_bits) - 1
                };
                for i in 0..self.op_names.len() {
                    let ticks = raw[i + 1].wrapping_sub(raw[i]) & ts_mask;
                    let dt = ticks as f64 * self.timestamp_period as f64 / 1.0e6;
                    self.profile_ms.push((self.op_names[i].clone(), dt));
                }
            }
        }
        Ok(n)
    }

    fn collect_slot_raw(&mut self, slot: usize) -> Result<(Vec<f32>, Vec<f32>), String> {
        let n = self.wait_slot_fence(slot)?;
        if n == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let out_logits_len = n * 81;
        let out_total_len = n * 82;
        let mut logits = vec![0.0f32; out_logits_len];
        let mut values = vec![0.0f32; n];
        unsafe {
            let rt = if slot == 0 {
                &self.runtime
            } else {
                &self.pipe_slot.as_ref().unwrap().runtime
            };
            let out_buf = if rt.direct_out {
                &rt.bufs.out
            } else {
                &rt.staging_out
            };
            let ptr = out_buf.map_ptr as *const f32;
            if ptr.is_null() {
                return Err(String::from("output buffer is not mapped"));
            }
            let src = std::slice::from_raw_parts(ptr, out_total_len);
            logits.copy_from_slice(&src[..out_logits_len]);
            values.copy_from_slice(&src[out_logits_len..]);
        }
        Ok((logits, values))
    }

    fn collect_slot_rows(&mut self, slot: usize) -> Result<crate::worker::NetRows, String> {
        let n = self.wait_slot_fence(slot)?;
        if n == 0 {
            return Ok(Vec::new());
        }
        let out_logits_len = n * 81;
        let out_total_len = n * 82;
        let mut rows = Vec::with_capacity(n);
        unsafe {
            let rt = if slot == 0 {
                &self.runtime
            } else {
                &self.pipe_slot.as_ref().unwrap().runtime
            };
            let out_buf = if rt.direct_out {
                &rt.bufs.out
            } else {
                &rt.staging_out
            };
            let ptr = out_buf.map_ptr as *const f32;
            if ptr.is_null() {
                return Err(String::from("output buffer is not mapped"));
            }
            let src = std::slice::from_raw_parts(ptr, out_total_len);
            for i in 0..n {
                let mut arr = [0.0f32; 81];
                arr.copy_from_slice(&src[i * 81..(i + 1) * 81]);
                rows.push((arr, src[out_logits_len + i]));
            }
        }
        Ok(rows)
    }

    fn get_or_record_slot_cmd(
        &mut self,
        slot: usize,
        n: usize,
    ) -> Result<(vk::CommandBuffer, Option<vk::QueryPool>), String> {
        let active_qp = if slot == 0 && self.profile_enabled && self.timestamp_supported {
            self.query_pool
        } else {
            None
        };
        if active_qp.is_some() {
            let cmd = self.cmd_buf;
            self.record_slot_cmd(&self.runtime, cmd, n, active_qp, true, None)?;
            return Ok((cmd, active_qp));
        }
        let existing = {
            let cache = if slot == 0 {
                &mut self.cmd_cache
            } else {
                &mut self.pipe_slot.as_mut().unwrap().cmd_cache
            };
            if let Some(pos) = cache.iter().position(|&(k, _)| k == n) {
                let entry = cache.remove(pos);
                cache.push(entry);
                Some(entry.1)
            } else {
                None
            }
        };
        if let Some(cmd) = existing {
            return Ok((cmd, None));
        }
        let cmd = {
            let cache = if slot == 0 {
                &mut self.cmd_cache
            } else {
                &mut self.pipe_slot.as_mut().unwrap().cmd_cache
            };
            if cache.len() >= CMD_CACHE_CAP {
                cache.remove(0).1
            } else {
                unsafe {
                    self.device
                        .allocate_command_buffers(&vk::CommandBufferAllocateInfo {
                            command_pool: self.cmd_pool,
                            level: vk::CommandBufferLevel::PRIMARY,
                            command_buffer_count: 1,
                            ..Default::default()
                        })
                        .map_err(|e| format!("vkAllocateCommandBuffers(cache) failed: {e:?}"))?
                        .remove(0)
                }
            }
        };
        let rt = if slot == 0 {
            &self.runtime
        } else {
            &self.pipe_slot.as_ref().unwrap().runtime
        };
        if let Err(e) = self.record_slot_cmd(rt, cmd, n, None, false, None) {
            unsafe { self.device.free_command_buffers(self.cmd_pool, &[cmd]) };
            return Err(e);
        }
        let cache = if slot == 0 {
            &mut self.cmd_cache
        } else {
            &mut self.pipe_slot.as_mut().unwrap().cmd_cache
        };
        cache.push((n, cmd));
        Ok((cmd, None))
    }

    fn check_dispatch(&self, gx: u32, gy: u32, gz: u32) -> Result<(), String> {
        let lim = self.max_compute_work_group_count;
        if gx > lim[0] || gy > lim[1] || gz > lim[2] {
            return Err(format!(
                "Vulkan dispatch ({gx}, {gy}, {gz}) exceeds device maxComputeWorkGroupCount ({}, {}, {})",
                lim[0], lim[1], lim[2]
            ));
        }
        Ok(())
    }

    fn record_slot_cmd(
        &self,
        runtime: &RuntimeState,
        cmd: vk::CommandBuffer,
        n: usize,
        active_qp: Option<vk::QueryPool>,
        one_time: bool,
        override_path: Option<TowerPath>,
    ) -> Result<(), String> {
        let total_m_usize = n
            .checked_mul(81)
            .ok_or_else(|| format!("batch size {n} overflows total_m"))?;
        let total_m = u32::try_from(total_m_usize)
            .map_err(|_| format!("total_m {total_m_usize} overflows u32"))?;
        let n_u32 = u32::try_from(n).map_err(|_| format!("batch size {n} overflows u32"))?;
        let path = override_path.unwrap_or_else(|| self.select_tower_path(n));
        let use_wino_coop = path == TowerPath::WinogradCoop && self.winograd_coop();
        let use_coop_tower =
            (path == TowerPath::CoopMat || use_wino_coop) && self.cooperative_matrix();
        let total_tiles = n_u32
            .checked_mul(WINO_TILES_PER_BOARD as u32)
            .ok_or_else(|| format!("batch size {n} overflows Winograd tile count"))?;
        let split_small =
            path == TowerPath::SplitK && self.pipelines.split.is_some() && n <= SPLIT_MAX_BATCH;
        // Pre-validate every actual compute dispatch dimension against device limits
        // before resetting/recording the command buffer.
        for op in &self.plan.ops {
            match op.kind {
                OpKind::Pack => {
                    if !use_coop_tower {
                        self.check_dispatch(ceil_div(total_m, 256), 1, 1)?;
                    }
                }
                OpKind::ConvGeneric { cout_pad, .. } => {
                    if use_coop_tower {
                        self.check_dispatch(n_u32, 1, 1)?;
                    } else {
                        let elems = total_m.checked_mul(cout_pad).ok_or_else(|| {
                            format!("batch size {n} overflows ConvGeneric work size")
                        })?;
                        self.check_dispatch(ceil_div(elems, 64), 1, 1)?;
                    }
                }
                OpKind::ConvFast { .. } if split_small => {
                    self.check_dispatch(
                        ceil_div(total_m, SPLIT_TILE_M),
                        ceil_div(128, SPLIT_TILE_N),
                        1,
                    )?;
                    let total_vec4 = total_m.checked_mul(32).ok_or_else(|| {
                        format!("batch size {n} overflows split-K reduce vec4 count")
                    })?;
                    self.check_dispatch(ceil_div(total_vec4, 64), 1, 1)?;
                }
                OpKind::ConvFast { .. } => {
                    if use_wino_coop && op.wino_w16_off != 0 {
                        self.check_dispatch(ceil_div(total_tiles, 2), 1, 1)?;
                        self.check_dispatch(ceil_div(total_tiles, WINO_TILE_M), 2, 16)?;
                    } else if use_coop_tower && op.w16_off != 0 {
                        self.check_dispatch(ceil_div(total_m, COOP_TILE_M), 2, 1)?;
                    } else if let Some((tile_m, tile_n, _)) = self.fast_variant_for_path(path, n) {
                        self.check_dispatch(ceil_div(total_m, tile_m), ceil_div(128, tile_n), 1)?;
                    } else {
                        let elems = total_m.checked_mul(128).ok_or_else(|| {
                            format!("batch size {n} overflows ConvGeneric fallback")
                        })?;
                        self.check_dispatch(ceil_div(elems, 64), 1, 1)?;
                    }
                }
                OpKind::Head { .. } => {
                    if use_coop_tower {
                        self.check_dispatch(ceil_div(total_m, COOP_TILE_M), 1, 1)?;
                    } else if self.pipelines.head_c128.is_some() {
                        self.check_dispatch(ceil_div(total_m, 16), 1, 1)?;
                    } else {
                        let elems = total_m
                            .checked_mul(8)
                            .ok_or_else(|| format!("batch size {n} overflows Head work size"))?;
                        self.check_dispatch(ceil_div(elems, 64), 1, 1)?;
                    }
                }
                OpKind::PolFc => self.check_dispatch(n_u32, 1, 1)?,
                OpKind::ValFc => self.check_dispatch(n_u32, 1, 1)?,
            }
        }
        let out_offset = total_m;
        unsafe {
            self.device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("vkResetCommandBuffer failed: {e:?}"))?;
            self.device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo {
                        flags: if one_time {
                            vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT
                        } else {
                            vk::CommandBufferUsageFlags::empty()
                        },
                        ..Default::default()
                    },
                )
                .map_err(|e| format!("vkBeginCommandBuffer failed: {e:?}"))?;
            if runtime.direct_in {
                self.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::HOST,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[vk::MemoryBarrier {
                        src_access_mask: vk::AccessFlags::HOST_WRITE,
                        dst_access_mask: vk::AccessFlags::SHADER_READ,
                        ..Default::default()
                    }],
                    &[],
                    &[],
                );
            } else {
                self.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::HOST,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[vk::MemoryBarrier {
                        src_access_mask: vk::AccessFlags::HOST_WRITE,
                        dst_access_mask: vk::AccessFlags::TRANSFER_READ,
                        ..Default::default()
                    }],
                    &[],
                    &[],
                );
                let in_bytes = (n * 324 * 4) as vk::DeviceSize;
                self.device.cmd_copy_buffer(
                    cmd,
                    runtime.staging_in.buffer,
                    runtime.bufs.input.buffer,
                    &[vk::BufferCopy {
                        src_offset: 0,
                        dst_offset: 0,
                        size: in_bytes,
                    }],
                );
                self.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[vk::MemoryBarrier {
                        src_access_mask: vk::AccessFlags::TRANSFER_WRITE,
                        dst_access_mask: vk::AccessFlags::SHADER_READ,
                        ..Default::default()
                    }],
                    &[],
                    &[],
                );
            }

            if let Some(qp) = active_qp {
                self.device
                    .cmd_reset_query_pool(cmd, qp, 0, self.query_count);
                self.device
                    .cmd_write_timestamp(cmd, vk::PipelineStageFlags::COMPUTE_SHADER, qp, 0);
            }
            let n_ops = self.plan.ops.len();
            for (idx, op) in self.plan.ops.iter().enumerate() {
                if use_coop_tower
                    && (matches!(op.kind, OpKind::Pack)
                        || (matches!(op.kind, OpKind::Head { .. })
                            && matches!(op.dst, BufId::ValHead)))
                {
                    if let Some(qp) = active_qp {
                        self.device.cmd_write_timestamp(
                            cmd,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            qp,
                            idx as u32 + 1,
                        );
                    }
                    continue;
                }
                if use_wino_coop && op.wino_w16_off != 0 {
                    if let OpKind::ConvFast { residual, .. } = op.kind {
                        let p_in = self.pipelines.wino_in_f16.unwrap();
                        let p_gemm = self.pipelines.wino_gemm_coop.unwrap();
                        let p_out = if residual {
                            self.pipelines.wino_out_res.unwrap()
                        } else {
                            self.pipelines.wino_out_plain.unwrap()
                        };
                        let gx_io = ceil_div(total_tiles, 2);
                        let gx_gemm = ceil_div(total_tiles, WINO_TILE_M);
                        let mem_barrier = [vk::MemoryBarrier {
                            src_access_mask: vk::AccessFlags::SHADER_WRITE,
                            dst_access_mask: vk::AccessFlags::SHADER_READ,
                            ..Default::default()
                        }];
                        // Stage 1: input transform V = B^T d B
                        let pc_in = [total_tiles, n_u32, 0, 0, 0, 0, 0, 0];
                        self.device
                            .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, p_in);
                        self.device.cmd_bind_descriptor_sets(
                            cmd,
                            vk::PipelineBindPoint::COMPUTE,
                            self.pipelines.layout,
                            0,
                            &[runtime.desc_sets[3 * n_ops + 3 + idx]],
                            &[],
                        );
                        self.device.cmd_push_constants(
                            cmd,
                            self.pipelines.layout,
                            vk::ShaderStageFlags::COMPUTE,
                            0,
                            push_bytes(&pc_in),
                        );
                        self.device.cmd_dispatch(cmd, gx_io, 1, 1);
                        self.device.cmd_pipeline_barrier(
                            cmd,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(),
                            &mem_barrier,
                            &[],
                            &[],
                        );
                        // Stage 2: 16-plane batched CoopMat GEMM M[p] = V[p] @ U[p]
                        let pc_gemm = [op.wino_w16_off, total_tiles, 0, 0, 0, 0, 0, 0];
                        self.device
                            .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, p_gemm);
                        self.device.cmd_bind_descriptor_sets(
                            cmd,
                            vk::PipelineBindPoint::COMPUTE,
                            self.pipelines.layout,
                            0,
                            &[runtime.desc_sets[3 * n_ops + 2]],
                            &[],
                        );
                        self.device.cmd_push_constants(
                            cmd,
                            self.pipelines.layout,
                            vk::ShaderStageFlags::COMPUTE,
                            0,
                            push_bytes(&pc_gemm),
                        );
                        self.device.cmd_dispatch(cmd, gx_gemm, 2, 16);
                        self.device.cmd_pipeline_barrier(
                            cmd,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(),
                            &mem_barrier,
                            &[],
                            &[],
                        );
                        // Stage 3: output transform Y = A^T M A + bias + residual + ReLU
                        let pc_out = [total_tiles, op.b_off, 0, 0, 0, 0, 0, 0];
                        self.device
                            .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, p_out);
                        self.device.cmd_bind_descriptor_sets(
                            cmd,
                            vk::PipelineBindPoint::COMPUTE,
                            self.pipelines.layout,
                            0,
                            &[runtime.desc_sets[4 * n_ops + 3 + idx]],
                            &[],
                        );
                        self.device.cmd_push_constants(
                            cmd,
                            self.pipelines.layout,
                            vk::ShaderStageFlags::COMPUTE,
                            0,
                            push_bytes(&pc_out),
                        );
                        self.device.cmd_dispatch(cmd, gx_io, 1, 1);
                        if idx + 1 < n_ops {
                            self.device.cmd_pipeline_barrier(
                                cmd,
                                vk::PipelineStageFlags::COMPUTE_SHADER,
                                vk::PipelineStageFlags::COMPUTE_SHADER,
                                vk::DependencyFlags::empty(),
                                &[vk::MemoryBarrier {
                                    src_access_mask: vk::AccessFlags::SHADER_WRITE,
                                    dst_access_mask: vk::AccessFlags::SHADER_READ
                                        | vk::AccessFlags::SHADER_WRITE,
                                    ..Default::default()
                                }],
                                &[],
                                &[],
                            );
                        }
                        if let Some(qp) = active_qp {
                            self.device.cmd_write_timestamp(
                                cmd,
                                vk::PipelineStageFlags::COMPUTE_SHADER,
                                qp,
                                idx as u32 + 1,
                            );
                        }
                        continue;
                    }
                }
                if split_small {
                    if let OpKind::ConvFast { relu, residual } = op.kind {
                        let sp = self.pipelines.split.unwrap();
                        let rp = self.pipelines.reduce.unwrap();
                        let gx = ceil_div(total_m, SPLIT_TILE_M);
                        let gy = ceil_div(128, SPLIT_TILE_N);
                        let flags = (relu as u32) | ((residual as u32) << 1);
                        self.device
                            .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, sp);
                        self.device.cmd_bind_descriptor_sets(
                            cmd,
                            vk::PipelineBindPoint::COMPUTE,
                            self.pipelines.layout,
                            0,
                            &[runtime.desc_sets[n_ops + idx]],
                            &[],
                        );
                        for tap in 0..SPLIT_TAPS {
                            let pc = [
                                op.w_off + tap * SPLIT_TAP_WEIGHT_FLOATS,
                                tap * SPLIT_TAP_STRIDE_VEC4,
                                total_m,
                                0,
                                tap,
                                0,
                                0,
                                0,
                            ];
                            self.device.cmd_push_constants(
                                cmd,
                                self.pipelines.layout,
                                vk::ShaderStageFlags::COMPUTE,
                                0,
                                push_bytes(&pc),
                            );
                            self.device.cmd_dispatch(cmd, gx, gy, 1);
                        }
                        // All 9 tap slices are in before the reduce reads them.
                        self.device.cmd_pipeline_barrier(
                            cmd,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(),
                            &[vk::MemoryBarrier {
                                src_access_mask: vk::AccessFlags::SHADER_WRITE,
                                dst_access_mask: vk::AccessFlags::SHADER_READ,
                                ..Default::default()
                            }],
                            &[],
                            &[],
                        );
                        let total_vec4 = total_m * 32;
                        let rpc = [
                            SPLIT_TAP_STRIDE_VEC4,
                            op.b_off,
                            total_vec4,
                            flags,
                            SPLIT_TAPS,
                            0,
                            0,
                            0,
                        ];
                        self.device
                            .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, rp);
                        self.device.cmd_bind_descriptor_sets(
                            cmd,
                            vk::PipelineBindPoint::COMPUTE,
                            self.pipelines.layout,
                            0,
                            &[runtime.desc_sets[2 * n_ops + idx]],
                            &[],
                        );
                        self.device.cmd_push_constants(
                            cmd,
                            self.pipelines.layout,
                            vk::ShaderStageFlags::COMPUTE,
                            0,
                            push_bytes(&rpc),
                        );
                        self.device
                            .cmd_dispatch(cmd, ceil_div(total_vec4, 64), 1, 1);
                        if idx + 1 < n_ops {
                            self.device.cmd_pipeline_barrier(
                                cmd,
                                vk::PipelineStageFlags::COMPUTE_SHADER,
                                vk::PipelineStageFlags::COMPUTE_SHADER,
                                vk::DependencyFlags::empty(),
                                &[vk::MemoryBarrier {
                                    src_access_mask: vk::AccessFlags::SHADER_WRITE,
                                    dst_access_mask: vk::AccessFlags::SHADER_READ
                                        | vk::AccessFlags::SHADER_WRITE,
                                    ..Default::default()
                                }],
                                &[],
                                &[],
                            );
                        }
                        if let Some(qp) = active_qp {
                            self.device.cmd_write_timestamp(
                                cmd,
                                vk::PipelineStageFlags::COMPUTE_SHADER,
                                qp,
                                idx as u32 + 1,
                            );
                        }
                        continue;
                    }
                }
                let (pipeline, desc_set, gx, gy, pc) = match op.kind {
                    OpKind::Pack => (
                        self.pipelines.pack,
                        runtime.desc_sets[idx],
                        ceil_div(total_m, 256),
                        1,
                        [total_m, 0, 0, 0, 0, 0, 0, 0],
                    ),
                    OpKind::ConvGeneric {
                        cin_pad,
                        cout_real,
                        cout_pad,
                        relu,
                        residual,
                    } => {
                        if use_coop_tower && idx == 1 {
                            (
                                self.pipelines.conv_in_f16.unwrap(),
                                runtime.desc_sets[3 * n_ops],
                                n_u32,
                                1,
                                [op.w_off, op.b_off, n_u32, 0, 0, 0, 0, 0],
                            )
                        } else {
                            (
                                self.pipelines.conv_generic,
                                runtime.desc_sets[idx],
                                ceil_div(total_m * cout_pad, 64),
                                1,
                                [
                                    op.w_off,
                                    op.b_off,
                                    n as u32,
                                    cin_pad,
                                    cout_real,
                                    cout_pad,
                                    (relu as u32) | ((residual as u32) << 1),
                                    0,
                                ],
                            )
                        }
                    }
                    OpKind::ConvFast { relu, residual } => {
                        if use_coop_tower && op.w16_off != 0 {
                            let cp = if residual {
                                self.pipelines.conv_coop_res.unwrap()
                            } else {
                                self.pipelines.conv_coop_plain.unwrap()
                            };
                            (
                                cp,
                                runtime.desc_sets[idx],
                                ceil_div(total_m, COOP_TILE_M),
                                2,
                                [op.w16_off, op.b_off, total_m, 0, 0, 0, 0, 0],
                            )
                        } else {
                            let flags = (relu as u32) | ((residual as u32) << 1);
                            if let Some((tile_m, tile_n, op_pipeline)) =
                                self.fast_variant_for_path(path, n)
                            {
                                (
                                    op_pipeline,
                                    runtime.desc_sets[idx],
                                    ceil_div(total_m, tile_m),
                                    ceil_div(128, tile_n),
                                    [op.w_off, op.b_off, total_m, flags, 0, 0, 0, 0],
                                )
                            } else {
                                (
                                    self.pipelines.conv_generic,
                                    runtime.desc_sets[idx],
                                    ceil_div(total_m * 128, 64),
                                    1,
                                    [op.w_off, op.b_off, n as u32, 128, 128, 128, flags, 0],
                                )
                            }
                        }
                    }
                    OpKind::Head { cin_pad } => {
                        if use_coop_tower && matches!(op.dst, BufId::PolHead) {
                            let val_op = &self.plan.ops[idx + 1];
                            (
                                self.pipelines.head_dual_f16.unwrap(),
                                runtime.desc_sets[3 * n_ops + 1],
                                ceil_div(total_m, COOP_TILE_M),
                                1,
                                [
                                    op.w_off,
                                    op.b_off,
                                    n_u32,
                                    val_op.w_off,
                                    val_op.b_off,
                                    0,
                                    0,
                                    0,
                                ],
                            )
                        } else if let Some(hp) = self.pipelines.head_c128 {
                            (
                                hp,
                                runtime.desc_sets[idx],
                                ceil_div(total_m, 16),
                                1,
                                [op.w_off, op.b_off, n as u32, cin_pad, 0, 0, 0, 0],
                            )
                        } else {
                            (
                                self.pipelines.head,
                                runtime.desc_sets[idx],
                                ceil_div(total_m * 8, 64),
                                1,
                                [op.w_off, op.b_off, n as u32, cin_pad, 0, 0, 0, 0],
                            )
                        }
                    }
                    OpKind::PolFc => (
                        self.pipelines.pol_fc,
                        runtime.desc_sets[idx],
                        n_u32,
                        1,
                        [op.w_off, op.b_off, n_u32, 0, 0, 0, 0, 0],
                    ),
                    OpKind::ValFc => (
                        self.pipelines.val_fc,
                        runtime.desc_sets[idx],
                        n_u32,
                        1,
                        [op.w_off, op.b_off, n_u32, out_offset, 0, 0, 0, 0],
                    ),
                };
                self.device
                    .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                self.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipelines.layout,
                    0,
                    &[desc_set],
                    &[],
                );
                self.device.cmd_push_constants(
                    cmd,
                    self.pipelines.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push_bytes(&pc),
                );
                self.device.cmd_dispatch(cmd, gx, gy, 1);
                // The final op is followed by the compute->transfer/host barrier
                // below. Independent pairs (PolHead+ValHead on FP32 path,
                // PolFc+ValFc) read read-only/disjoint buffers and write disjoint
                // ranges, so they can overlap without a pipeline barrier when not
                // profiling. When `use_coop_tower` is active, PolHead runs the
                // fused dual head (ValHead is skipped), so it MUST barrier before
                // PolFc/ValFc.
                let needs_barrier = idx + 1 < self.plan.ops.len()
                    && (self.profile_enabled
                        || (use_coop_tower && matches!(op.kind, OpKind::Head { .. }))
                        || !matches!(
                            (op.kind, self.plan.ops[idx + 1].kind),
                            (OpKind::Head { .. }, OpKind::Head { .. })
                                | (OpKind::PolFc, OpKind::ValFc)
                        ));
                if needs_barrier {
                    self.device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[vk::MemoryBarrier {
                            src_access_mask: vk::AccessFlags::SHADER_WRITE,
                            dst_access_mask: vk::AccessFlags::SHADER_READ
                                | vk::AccessFlags::SHADER_WRITE,
                            ..Default::default()
                        }],
                        &[],
                        &[],
                    );
                }
                if let Some(qp) = active_qp {
                    self.device.cmd_write_timestamp(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        qp,
                        idx as u32 + 1,
                    );
                }
            }
            if runtime.direct_out {
                self.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &[vk::MemoryBarrier {
                        src_access_mask: vk::AccessFlags::SHADER_WRITE,
                        dst_access_mask: vk::AccessFlags::HOST_READ,
                        ..Default::default()
                    }],
                    &[],
                    &[],
                );
            } else {
                self.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[vk::MemoryBarrier {
                        src_access_mask: vk::AccessFlags::SHADER_WRITE,
                        dst_access_mask: vk::AccessFlags::TRANSFER_READ,
                        ..Default::default()
                    }],
                    &[],
                    &[],
                );
                self.device.cmd_copy_buffer(
                    cmd,
                    runtime.bufs.out.buffer,
                    runtime.staging_out.buffer,
                    &[vk::BufferCopy {
                        src_offset: 0,
                        dst_offset: 0,
                        size: (n * 82 * 4) as vk::DeviceSize,
                    }],
                );
                // Make TRANSFER_WRITE visible to HOST_READ after fence wait (Vulkan spec §6.7.2).
                self.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &[vk::MemoryBarrier {
                        src_access_mask: vk::AccessFlags::TRANSFER_WRITE,
                        dst_access_mask: vk::AccessFlags::HOST_READ,
                        ..Default::default()
                    }],
                    &[],
                    &[],
                );
            }
            self.device
                .end_command_buffer(cmd)
                .map_err(|e| format!("vkEndCommandBuffer failed: {e:?}"))?;
        }
        Ok(())
    }

    fn select_tower_path(&self, n: usize) -> TowerPath {
        if std::env::var_os("SBA_VK_WINOGRAD").is_some() && self.winograd_coop() {
            return TowerPath::WinogradCoop;
        }
        let mut p = self.tower_table[autotune_bucket(n)];
        if p == TowerPath::SplitK && (n > SPLIT_MAX_BATCH || self.pipelines.split.is_none()) {
            p = if self.cooperative_matrix() {
                TowerPath::CoopMat
            } else {
                TowerPath::FastLarge
            };
        }
        if p == TowerPath::WinogradCoop && !self.winograd_coop() {
            p = if self.cooperative_matrix() {
                TowerPath::CoopMat
            } else {
                TowerPath::FastLarge
            };
        }
        if p == TowerPath::CoopMat && !self.cooperative_matrix() {
            p = if n <= SPLIT_MAX_BATCH && self.pipelines.split.is_some() {
                TowerPath::SplitK
            } else if n <= 16 {
                TowerPath::FastSmall
            } else {
                TowerPath::FastLarge
            };
        }
        p
    }

    fn fast_variant_for_path(&self, path: TowerPath, n: usize) -> Option<(u32, u32, vk::Pipeline)> {
        let prefer_small = match path {
            TowerPath::FastSmall => true,
            TowerPath::FastLarge => false,
            _ => n <= 16,
        };
        match (self.pipelines.fast_large, self.pipelines.fast_small) {
            (Some(large), Some(small)) => {
                if prefer_small {
                    Some((FAST_TILE_M_SMALL, FAST_TILE_N_SMALL, small))
                } else {
                    Some((FAST_TILE_M_LARGE, FAST_TILE_N_LARGE, large))
                }
            }
            (None, Some(small)) => Some((FAST_TILE_M_SMALL, FAST_TILE_N_SMALL, small)),
            (Some(large), None) => Some((FAST_TILE_M_LARGE, FAST_TILE_N_LARGE, large)),
            (None, None) => None,
        }
    }

    fn bench_tower_path(&self, n: usize, path: TowerPath) -> Option<u128> {
        self.record_slot_cmd(&self.runtime, self.cmd_buf, n, None, false, Some(path))
            .ok()?;
        let submit = vk::SubmitInfo {
            command_buffer_count: 1,
            p_command_buffers: &self.cmd_buf,
            ..Default::default()
        };
        let mut best_ns = u128::MAX;
        for run in 0..4 {
            let t0 = std::time::Instant::now();
            unsafe {
                self.device
                    .queue_submit(self.queue, &[submit], self.fence)
                    .ok()?;
                self.device
                    .wait_for_fences(&[self.fence], true, u64::MAX)
                    .ok()?;
                self.device.reset_fences(&[self.fence]).ok()?;
            }
            let elapsed = t0.elapsed().as_nanos();
            if run > 0 && elapsed < best_ns {
                best_ns = elapsed;
            }
        }
        Some(best_ns)
    }

    fn run_autotune(&mut self, cache_path: &std::path::Path) {
        for (idx, &n) in AUTOTUNE_BATCHES.iter().enumerate() {
            let candidates: Vec<_> = TowerPath::AUTOTUNE_CANDIDATES
                .into_iter()
                .filter(|&path| tower_path_supported(path, n, &self.pipelines))
                .collect();
            if candidates.len() <= 1 {
                if let Some(&only) = candidates.first() {
                    self.tower_table[idx] = only;
                }
                continue;
            }
            let mut best_path = self.tower_table[idx];
            let mut best_ns = u128::MAX;
            for cand in candidates {
                if let Some(ns) = self.bench_tower_path(n, cand) {
                    if ns < best_ns {
                        best_ns = ns;
                        best_path = cand;
                    }
                }
            }
            self.tower_table[idx] = best_path;
        }
        save_autotune_table(cache_path, &self.tower_table);
    }
}

impl Drop for VulkanNet {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            destroy_runtime(&self.device, &self.runtime);
            if let Some(ps) = &self.pipe_slot {
                destroy_runtime(&self.device, &ps.runtime);
                self.device.destroy_fence(ps.fence, None);
            }
            let p = &self.pipelines;
            for pipe in [
                Some(p.pack),
                Some(p.conv_generic),
                p.fast_large,
                p.fast_small,
                Some(p.head),
                p.head_c128,
                Some(p.pol_fc),
                Some(p.val_fc),
                p.split,
                p.reduce,
                p.conv_coop_plain,
                p.conv_coop_res,
                p.conv_in_f16,
                p.head_dual_f16,
                p.wino_in_f16,
                p.wino_gemm_coop,
                p.wino_out_plain,
                p.wino_out_res,
            ]
            .into_iter()
            .flatten()
            {
                self.device.destroy_pipeline(pipe, None);
            }
            if p.pipeline_cache != vk::PipelineCache::null() {
                self.device.destroy_pipeline_cache(p.pipeline_cache, None);
            }
            self.device.destroy_pipeline_layout(p.layout, None);
            self.device.destroy_descriptor_set_layout(p.dsl, None);
            destroy_buffer(&self.device, &self.weights_buf);
            destroy_buffer(&self.device, &self.weights_f16_buf);
            self.device.destroy_command_pool(self.cmd_pool, None);
            if let Some(qp) = self.query_pool {
                self.device.destroy_query_pool(qp, None);
            }
            self.device.destroy_fence(self.fence, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

/// Destroys the instance/device if anything after their creation fails.
struct InitGuard {
    instance: Option<ash::Instance>,
    device: Option<ash::Device>,
}

impl Drop for InitGuard {
    fn drop(&mut self) {
        unsafe {
            if let Some(device) = self.device.take() {
                device.destroy_device(None);
            }
            if let Some(instance) = self.instance.take() {
                instance.destroy_instance(None);
            }
        }
    }
}

/// Destroys device-owned initialization products if `VulkanNet::build`
/// returns early through `?`; disarmed once ownership moves into VulkanNet.
struct BuildGuard<'a> {
    device: &'a ash::Device,
    armed: bool,
    cmd_pool: Option<vk::CommandPool>,
    fence: Option<vk::Fence>,
    query_pool: Option<vk::QueryPool>,
    dsl: Option<vk::DescriptorSetLayout>,
    layout: Option<vk::PipelineLayout>,
    pipeline_cache: Option<vk::PipelineCache>,
    pipelines: Vec<vk::Pipeline>,
    weights_buf: Option<GpuBuffer>,
    weights_f16_buf: Option<GpuBuffer>,
    runtime: Option<RuntimeState>,
}

impl<'a> BuildGuard<'a> {
    fn new(device: &'a ash::Device) -> Self {
        Self {
            device,
            armed: true,
            cmd_pool: None,
            fence: None,
            query_pool: None,
            dsl: None,
            layout: None,
            pipeline_cache: None,
            pipelines: Vec::new(),
            weights_buf: None,
            weights_f16_buf: None,
            runtime: None,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for BuildGuard<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        unsafe {
            let _ = self.device.device_wait_idle();
            if let Some(rt) = self.runtime.take() {
                destroy_runtime(self.device, &rt);
            }
            if let Some(b) = self.weights_buf.take() {
                destroy_buffer(self.device, &b);
            }
            if let Some(b) = self.weights_f16_buf.take() {
                destroy_buffer(self.device, &b);
            }
            for p in self.pipelines.drain(..) {
                self.device.destroy_pipeline(p, None);
            }
            if let Some(cache) = self.pipeline_cache.take() {
                self.device.destroy_pipeline_cache(cache, None);
            }
            if let Some(layout) = self.layout.take() {
                self.device.destroy_pipeline_layout(layout, None);
            }
            if let Some(dsl) = self.dsl.take() {
                self.device.destroy_descriptor_set_layout(dsl, None);
            }
            if let Some(pool) = self.cmd_pool.take() {
                self.device.destroy_command_pool(pool, None);
            }
            if let Some(pool) = self.query_pool.take() {
                self.device.destroy_query_pool(pool, None);
            }
            if let Some(fence) = self.fence.take() {
                self.device.destroy_fence(fence, None);
            }
        }
    }
}

/// Drops a staging buffer on every return path of `upload_bytes`.
struct StagingGuard<'a> {
    device: &'a ash::Device,
    buffer: GpuBuffer,
}

impl Drop for StagingGuard<'_> {
    fn drop(&mut self) {
        unsafe { destroy_buffer(self.device, &self.buffer) };
    }
}

/// Drops the transient upload command pool/fence on every return path.
struct TempCmdGuard<'a> {
    device: &'a ash::Device,
    pool: vk::CommandPool,
    fence: Option<vk::Fence>,
    submitted: bool,
}

impl Drop for TempCmdGuard<'_> {
    fn drop(&mut self) {
        unsafe {
            if self.submitted {
                let _ = self.device.device_wait_idle();
            }
            if let Some(fence) = self.fence.take() {
                self.device.destroy_fence(fence, None);
            }
            self.device.destroy_command_pool(self.pool, None);
        }
    }
}

unsafe fn destroy_runtime(device: &ash::Device, rt: &RuntimeState) {
    if rt.desc_pool != vk::DescriptorPool::null() {
        device.destroy_descriptor_pool(rt.desc_pool, None);
    }
    for b in rt.bufs.iter() {
        destroy_buffer(device, b);
    }
    destroy_buffer(device, &rt.staging_in);
    destroy_buffer(device, &rt.staging_out);
}

unsafe fn destroy_buffer(device: &ash::Device, b: &GpuBuffer) {
    if b.buffer != vk::Buffer::null() {
        device.destroy_buffer(b.buffer, None);
    }
    if b.memory != vk::DeviceMemory::null() {
        if !b.map_ptr.is_null() {
            device.unmap_memory(b.memory);
        }
        device.free_memory(b.memory, None);
    }
}

#[derive(Clone, Copy, Debug)]
struct CoopMatCaps {
    subgroup_size: u32,
    subgroup_size_control: bool,
}

/// Returns `Some(CoopMatCaps)` when the cooperative-matrix conv path can run
/// on `pd`: the VK_KHR_cooperative_matrix + VK_KHR_shader_float16_int8 +
/// VK_KHR_vulkan_memory_model extensions are advertised, the 16-bit storage /
/// f16 / cooperative-matrix / Vulkan memory model features exist, compute
/// basic subgroup operations are supported with subgroup size 32 (NVIDIA
/// warp32 / Intel / Apple) or 64 (AMD RDNA wave64), and a 16x16x16
/// f16*f16->f32 subgroup-scoped shape is supported.
unsafe fn detect_coopmat(
    entry: &ash::Entry,
    instance: &ash::Instance,
    pd: vk::PhysicalDevice,
) -> Option<CoopMatCaps> {
    let Ok(exts) = instance.enumerate_device_extension_properties(pd) else {
        return None;
    };
    let (mut has_cm, mut has_f16, mut has_vmm, mut has_ssc) = (false, false, false, false);
    for e in &exts {
        let n = CStr::from_ptr(e.extension_name.as_ptr()).to_string_lossy();
        has_cm |= n == "VK_KHR_cooperative_matrix";
        has_f16 |= n == "VK_KHR_shader_float16_int8";
        has_vmm |= n == "VK_KHR_vulkan_memory_model";
        has_ssc |= n == "VK_EXT_subgroup_size_control";
    }
    if !has_cm || !has_f16 || !has_vmm {
        return None;
    }
    let mut sub = vk::PhysicalDeviceSubgroupProperties::default();
    let mut ssc_props = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut sub);
    if has_ssc {
        p2 = p2.push_next(&mut ssc_props);
    }
    instance.get_physical_device_properties2(pd, &mut p2);
    if (sub.subgroup_size != 32 && sub.subgroup_size != 64)
        || !sub.supported_stages.contains(vk::ShaderStageFlags::COMPUTE)
        || !sub
            .supported_operations
            .contains(vk::SubgroupFeatureFlags::BASIC)
    {
        return None;
    }
    let mut f16 = vk::PhysicalDeviceShaderFloat16Int8Features::default();
    let mut s16 = vk::PhysicalDevice16BitStorageFeatures::default();
    let mut cm = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
    let mut vmm = vk::PhysicalDeviceVulkanMemoryModelFeatures::default();
    let mut ssc_feat = vk::PhysicalDeviceSubgroupSizeControlFeatures::default();
    let mut f2 = vk::PhysicalDeviceFeatures2::default()
        .push_next(&mut f16)
        .push_next(&mut s16)
        .push_next(&mut cm)
        .push_next(&mut vmm);
    if has_ssc {
        f2 = f2.push_next(&mut ssc_feat);
    }
    instance.get_physical_device_features2(pd, &mut f2);
    if f16.shader_float16 == 0
        || s16.storage_buffer16_bit_access == 0
        || cm.cooperative_matrix == 0
        || vmm.vulkan_memory_model == 0
    {
        return None;
    }
    let loader = ash::khr::cooperative_matrix::Instance::new(entry, instance);
    let Ok(props) = loader.get_physical_device_cooperative_matrix_properties(pd) else {
        return None;
    };
    let ok = props.iter().any(|p| {
        p.m_size == 16
            && p.n_size == 16
            && p.k_size == 16
            && p.a_type == vk::ComponentTypeKHR::FLOAT16
            && p.b_type == vk::ComponentTypeKHR::FLOAT16
            && p.c_type == vk::ComponentTypeKHR::FLOAT32
            && p.result_type == vk::ComponentTypeKHR::FLOAT32
            && p.scope == vk::ScopeKHR::SUBGROUP
    });
    let subgroup_size_control = has_ssc
        && ssc_feat.subgroup_size_control != 0
        && ssc_feat.compute_full_subgroups != 0
        && ssc_props
            .required_subgroup_size_stages
            .contains(vk::ShaderStageFlags::COMPUTE)
        && ssc_props.min_subgroup_size <= sub.subgroup_size
        && sub.subgroup_size <= ssc_props.max_subgroup_size;
    ok.then_some(CoopMatCaps {
        subgroup_size: sub.subgroup_size,
        subgroup_size_control,
    })
}

fn pipeline_cache_dir() -> std::path::PathBuf {
    if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME") {
        if !xdg.is_empty() {
            return std::path::PathBuf::from(xdg).join("sba");
        }
    }
    #[cfg(windows)]
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        if !local.is_empty() {
            return std::path::PathBuf::from(local).join("sba");
        }
    }
    #[cfg(not(windows))]
    if let Some(home) = std::env::var_os("HOME") {
        if !home.is_empty() {
            return std::path::PathBuf::from(home).join(".cache").join("sba");
        }
    }
    std::env::temp_dir()
}

fn pipeline_cache_path(props: &vk::PhysicalDeviceProperties) -> std::path::PathBuf {
    let mut uuid_hex = String::with_capacity(props.pipeline_cache_uuid.len() * 2);
    for b in props.pipeline_cache_uuid {
        use std::fmt::Write as _;
        let _ = write!(&mut uuid_hex, "{b:02x}");
    }
    pipeline_cache_dir().join(format!(
        "sba_vk_cache_{:04x}_{:04x}_{:08x}_{uuid_hex}.bin",
        props.vendor_id, props.device_id, props.driver_version
    ))
}

fn autotune_cache_path(props: &vk::PhysicalDeviceProperties, p: &Pipelines) -> std::path::PathBuf {
    let kernels = TowerPath::AUTOTUNE_CANDIDATES
        .into_iter()
        .filter(|&path| tower_path_supported(path, AUTOTUNE_BATCHES[0], p))
        .map(TowerPath::tag)
        .collect::<Vec<_>>()
        .join("-");
    pipeline_cache_dir().join(format!(
        "sba_vk_autotune_v3_{:04x}_{:04x}_{:08x}_{kernels}.txt",
        props.vendor_id, props.device_id, props.driver_version
    ))
}

fn default_tower_table(p: &Pipelines) -> [TowerPath; 6] {
    let has_coop = tower_path_supported(TowerPath::CoopMat, 1, p);
    let has_split = p.split.is_some() && p.reduce.is_some();
    let small_or_large = if p.fast_small.is_some() {
        TowerPath::FastSmall
    } else {
        TowerPath::FastLarge
    };
    let s = if has_split {
        TowerPath::SplitK
    } else {
        small_or_large
    };
    if has_coop {
        [
            s,
            s,
            s,
            TowerPath::CoopMat,
            TowerPath::CoopMat,
            TowerPath::CoopMat,
        ]
    } else {
        [s, s, s, s, TowerPath::FastLarge, TowerPath::FastLarge]
    }
}

fn tower_path_supported(path: TowerPath, n: usize, p: &Pipelines) -> bool {
    match path {
        TowerPath::SplitK => n <= SPLIT_MAX_BATCH && p.split.is_some() && p.reduce.is_some(),
        TowerPath::FastSmall => p.fast_small.is_some(),
        TowerPath::FastLarge => p.fast_large.is_some(),
        TowerPath::CoopMat => {
            p.conv_coop_plain.is_some()
                && p.conv_coop_res.is_some()
                && p.conv_in_f16.is_some()
                && p.head_dual_f16.is_some()
        }
        TowerPath::WinogradCoop => {
            tower_path_supported(TowerPath::CoopMat, n, p)
                && p.wino_in_f16.is_some()
                && p.wino_gemm_coop.is_some()
                && p.wino_out_plain.is_some()
                && p.wino_out_res.is_some()
        }
    }
}

fn load_autotune_table(path: &std::path::Path, p: &Pipelines) -> Option<[TowerPath; 6]> {
    let raw = std::fs::read_to_string(path).ok()?;
    let parts: Vec<&str> = raw.trim().split(',').collect();
    if parts.len() != 6 {
        return None;
    }
    let mut out = [TowerPath::FastLarge; 6];
    for (i, s) in parts.iter().enumerate() {
        let tp = TowerPath::from_tag(s)?;
        if !tower_path_supported(tp, AUTOTUNE_BATCHES[i], p) {
            return None;
        }
        out[i] = tp;
    }
    Some(out)
}

fn save_autotune_table(path: &std::path::Path, table: &[TowerPath; 6]) {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let body = table.map(TowerPath::tag).join(",");
    let seq = CACHE_TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = path.with_extension(format!("tmp.{}.{seq}", std::process::id()));
    if std::fs::write(&tmp, body).is_ok() && std::fs::rename(&tmp, path).is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
}

static CACHE_TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

unsafe fn save_pipeline_cache(
    device: &ash::Device,
    cache: vk::PipelineCache,
    path: &std::path::Path,
) {
    if let Ok(bytes) = device.get_pipeline_cache_data(cache) {
        if !bytes.is_empty() {
            if let Some(parent) = path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            let seq = CACHE_TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let tmp = path.with_extension(format!("tmp.{}.{seq}", std::process::id()));
            if std::fs::write(&tmp, &bytes).is_ok() && std::fs::rename(&tmp, path).is_err() {
                let _ = std::fs::remove_file(&tmp);
            }
        }
    }
}

unsafe fn create_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    cache: vk::PipelineCache,
    spv: &[u8],
) -> Result<vk::Pipeline, String> {
    create_pipeline_spec(device, layout, cache, spv, &[], None)
}

unsafe fn create_pipeline_spec(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    cache: vk::PipelineCache,
    spv: &[u8],
    spec_u32s: &[u32],
    required_subgroup_size: Option<u32>,
) -> Result<vk::Pipeline, String> {
    if !spv.len().is_multiple_of(4) {
        return Err(format!(
            "SPIR-V byte length {} is not a multiple of 4",
            spv.len()
        ));
    }
    let words: Vec<u32> = spv
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let smci = vk::ShaderModuleCreateInfo {
        code_size: words.len() * 4,
        p_code: words.as_ptr(),
        ..Default::default()
    };
    let module = device
        .create_shader_module(&smci, None)
        .map_err(|e| format!("vkCreateShaderModule failed: {e:?}"))?;
    let map_entries: Vec<vk::SpecializationMapEntry> = (0..spec_u32s.len())
        .map(|i| vk::SpecializationMapEntry {
            constant_id: i as u32,
            offset: (i * 4) as u32,
            size: 4,
        })
        .collect();
    let spec_info = vk::SpecializationInfo {
        map_entry_count: map_entries.len() as u32,
        p_map_entries: map_entries.as_ptr(),
        data_size: std::mem::size_of_val(spec_u32s),
        p_data: spec_u32s.as_ptr() as *const std::ffi::c_void,
        ..Default::default()
    };
    let mut req_sg_info = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
    let mut stage = vk::PipelineShaderStageCreateInfo {
        stage: vk::ShaderStageFlags::COMPUTE,
        module,
        p_name: c"main".as_ptr(),
        p_specialization_info: if spec_u32s.is_empty() {
            std::ptr::null()
        } else {
            &spec_info
        },
        ..Default::default()
    };
    if let Some(sg_size) = required_subgroup_size {
        req_sg_info.required_subgroup_size = sg_size;
        stage.flags |= vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS;
        stage = stage.push_next(&mut req_sg_info);
    }
    let cpci = vk::ComputePipelineCreateInfo {
        stage,
        layout,
        ..Default::default()
    };
    let res = device.create_compute_pipelines(cache, &[cpci], None);
    device.destroy_shader_module(module, None);
    match res {
        Ok(mut v) => Ok(v.remove(0)),
        Err((_, e)) => Err(format!("vkCreateComputePipelines failed: {e:?}")),
    }
}

fn find_memory_type(
    props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    required: vk::MemoryPropertyFlags,
) -> Result<u32, String> {
    for i in 0..props.memory_type_count {
        let t = props.memory_types[i as usize];
        if (type_bits & (1 << i)) != 0 && t.property_flags.contains(required) {
            return Ok(i);
        }
    }
    Err(format!(
        "no memory type matching {required:?} (type_bits={type_bits:#x})"
    ))
}

fn create_buffer(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    size: vk::DeviceSize,
    usage: vk::BufferUsageFlags,
    required: vk::MemoryPropertyFlags,
) -> Result<GpuBuffer, String> {
    let size = size.max(16);
    let buf = unsafe {
        device
            .create_buffer(
                &vk::BufferCreateInfo {
                    size,
                    usage,
                    sharing_mode: vk::SharingMode::EXCLUSIVE,
                    ..Default::default()
                },
                None,
            )
            .map_err(|e| format!("vkCreateBuffer failed: {e:?}"))?
    };
    let req = unsafe { device.get_buffer_memory_requirements(buf) };
    let mem_type = match find_memory_type(mem_props, req.memory_type_bits, required) {
        Ok(t) => t,
        Err(e) => {
            unsafe { device.destroy_buffer(buf, None) };
            return Err(e);
        }
    };
    let memory = match unsafe {
        device.allocate_memory(
            &vk::MemoryAllocateInfo {
                allocation_size: req.size,
                memory_type_index: mem_type,
                ..Default::default()
            },
            None,
        )
    } {
        Ok(m) => m,
        Err(e) => {
            unsafe { device.destroy_buffer(buf, None) };
            return Err(format!("vkAllocateMemory failed: {e:?}"));
        }
    };
    if let Err(e) = unsafe { device.bind_buffer_memory(buf, memory, 0) } {
        unsafe {
            device.destroy_buffer(buf, None);
            device.free_memory(memory, None);
        }
        return Err(format!("vkBindBufferMemory failed: {e:?}"));
    }
    let coherent = mem_props.memory_types[mem_type as usize]
        .property_flags
        .contains(vk::MemoryPropertyFlags::HOST_COHERENT);
    Ok(GpuBuffer {
        buffer: buf,
        memory,
        size: req.size,
        coherent,
        map_ptr: std::ptr::null_mut(),
    })
}

/// Map a host-visible staging buffer once for the runtime's lifetime so each
/// forward skips the map/unmap round trip (coherent memory, no flush needed).
unsafe fn map_persistent(device: &ash::Device, b: &mut GpuBuffer) -> Result<(), String> {
    let ptr = device
        .map_memory(b.memory, 0, b.size, vk::MemoryMapFlags::empty())
        .map_err(|e| format!("vkMapMemory(staging) failed: {e:?}"))? as *mut u8;
    b.map_ptr = ptr;
    Ok(())
}

unsafe fn upload_bytes(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    bytes: &[u8],
    dst: &GpuBuffer,
    queue: vk::Queue,
    queue_family: u32,
) -> Result<(), String> {
    if bytes.is_empty() {
        return Ok(());
    }
    let staging = StagingGuard {
        device,
        buffer: create_buffer(
            device,
            mem_props,
            bytes.len() as vk::DeviceSize,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?,
    };
    {
        let ptr = device
            .map_memory(
                staging.buffer.memory,
                0,
                staging.buffer.size,
                vk::MemoryMapFlags::empty(),
            )
            .map_err(|e| format!("vkMapMemory(weights) failed: {e:?}"))?
            as *mut u8;
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len());
        device.unmap_memory(staging.buffer.memory);
    }
    let pool = device
        .create_command_pool(
            &vk::CommandPoolCreateInfo {
                queue_family_index: queue_family,
                flags: vk::CommandPoolCreateFlags::TRANSIENT,
                ..Default::default()
            },
            None,
        )
        .map_err(|e| format!("temp command pool failed: {e:?}"))?;
    let mut cmd_guard = TempCmdGuard {
        device,
        pool,
        fence: None,
        submitted: false,
    };
    let cmd = device
        .allocate_command_buffers(&vk::CommandBufferAllocateInfo {
            command_pool: pool,
            level: vk::CommandBufferLevel::PRIMARY,
            command_buffer_count: 1,
            ..Default::default()
        })
        .map_err(|e| format!("temp command buffer failed: {e:?}"))?[0];
    let fence = device
        .create_fence(&vk::FenceCreateInfo::default(), None)
        .map_err(|e| format!("temp fence failed: {e:?}"))?;
    cmd_guard.fence = Some(fence);
    (|| -> Result<(), String> {
        device
            .begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo {
                    flags: vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT,
                    ..Default::default()
                },
            )
            .map_err(|e| format!("temp begin failed: {e:?}"))?;
        device.cmd_copy_buffer(
            cmd,
            staging.buffer.buffer,
            dst.buffer,
            &[vk::BufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size: bytes.len() as vk::DeviceSize,
            }],
        );
        device
            .end_command_buffer(cmd)
            .map_err(|e| format!("temp end failed: {e:?}"))?;
        let submit = vk::SubmitInfo {
            command_buffer_count: 1,
            p_command_buffers: &cmd,
            ..Default::default()
        };
        device
            .queue_submit(queue, &[submit], fence)
            .map_err(|e| format!("weight upload submit failed: {e:?}"))?;
        cmd_guard.submitted = true;
        device
            .wait_for_fences(&[fence], true, u64::MAX)
            .map_err(|e| format!("weight upload wait failed: {e:?}"))?;
        cmd_guard.submitted = false;
        Ok(())
    })()
}

#[allow(clippy::too_many_arguments)]
unsafe fn build_runtime(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    plan: &PackedPlan,
    pipelines: &Pipelines,
    weights_buf: vk::Buffer,
    weights_f16_buf: vk::Buffer,
    weights_f16_size: vk::DeviceSize,
    capacity: usize,
    max_storage_range: u64,
) -> Result<RuntimeState, String> {
    let mut rt = RuntimeState {
        capacity,
        direct_in: false,
        direct_out: false,
        bufs: RuntimeBuffers {
            input: GpuBuffer::null(),
            packed: GpuBuffer::null(),
            act: [GpuBuffer::null(), GpuBuffer::null(), GpuBuffer::null()],
            pol_head: GpuBuffer::null(),
            val_head: GpuBuffer::null(),
            out: GpuBuffer::null(),
            partial: GpuBuffer::null(),
            wino_v: GpuBuffer::null(),
            wino_m: GpuBuffer::null(),
        },
        staging_in: GpuBuffer::null(),
        staging_out: GpuBuffer::null(),
        desc_pool: vk::DescriptorPool::null(),
        desc_sets: Vec::new(),
    };
    if let Err(err) = fill_runtime(
        device,
        mem_props,
        plan,
        pipelines,
        weights_buf,
        weights_f16_buf,
        weights_f16_size,
        capacity,
        max_storage_range,
        &mut rt,
    ) {
        destroy_runtime(device, &rt);
        return Err(err);
    }
    Ok(rt)
}

fn winograd_scratch_words(capacity: usize, cpad: usize, p: &Pipelines) -> Result<usize, String> {
    if !tower_path_supported(TowerPath::WinogradCoop, 1, p) {
        // The shared descriptor layout still needs valid storage buffers.
        return Ok(4);
    }
    // Each FP16 scratch buffer stores [16][capacity * 25][cpad] elements.
    capacity
        .checked_mul(16 * WINO_TILES_PER_BOARD * (cpad / 2))
        .ok_or_else(|| format!("capacity {capacity} overflows Winograd scratch buffer size"))
}

#[allow(clippy::too_many_arguments)]
unsafe fn fill_runtime(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    plan: &PackedPlan,
    pipelines: &Pipelines,
    weights_buf: vk::Buffer,
    weights_f16_buf: vk::Buffer,
    weights_f16_size: vk::DeviceSize,
    capacity: usize,
    max_storage_range: u64,
    rt: &mut RuntimeState,
) -> Result<(), String> {
    let cpad = plan.channels.div_ceil(4) * 4;
    let floats_to_bytes = |floats: usize, storage: bool| -> Result<vk::DeviceSize, String> {
        let bytes = (floats as u64)
            .checked_mul(4)
            .ok_or_else(|| format!("buffer byte size overflow for {floats} floats"))?;
        if storage && bytes > max_storage_range {
            return Err(format!(
                "storage buffer size {bytes} bytes exceeds device maxStorageBufferRange ({max_storage_range} bytes)"
            ));
        }
        Ok(bytes as vk::DeviceSize)
    };
    let in_floats = capacity
        .checked_mul(324)
        .ok_or_else(|| format!("capacity {capacity} overflows input buffer size"))?;
    let out_floats = capacity
        .checked_mul(82)
        .ok_or_else(|| format!("capacity {capacity} overflows output buffer size"))?;
    let packed_floats = capacity
        .checked_mul(81 * 4)
        .ok_or_else(|| format!("capacity {capacity} overflows packed buffer size"))?;
    let head_floats = capacity
        .checked_mul(648)
        .ok_or_else(|| format!("capacity {capacity} overflows head buffer size"))?;
    let act_floats = capacity
        .checked_mul(81)
        .and_then(|v| v.checked_mul(cpad))
        .ok_or_else(|| format!("capacity {capacity} overflows activation buffer size"))?;
    let in_bytes = floats_to_bytes(in_floats, true)?;
    let out_bytes = floats_to_bytes(out_floats, true)?;
    let dev_usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::TRANSFER_SRC;
    let mk_dev = |floats: usize| -> Result<GpuBuffer, String> {
        let bytes = floats_to_bytes(floats, true)?;
        create_buffer(
            device,
            mem_props,
            bytes,
            dev_usage,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )
    };
    let mk_host = |floats: usize, usage: vk::BufferUsageFlags| -> Result<GpuBuffer, String> {
        let bytes = floats_to_bytes(floats, false)?;
        let b = create_buffer(
            device,
            mem_props,
            bytes,
            usage,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        if !b.coherent {
            destroy_buffer(device, &b);
            return Err(String::from("host staging buffer is not HOST_COHERENT"));
        }
        Ok(b)
    };
    let try_rebar = std::env::var_os("SBA_VK_NO_REBAR").is_none();
    let rebar_write_flags = vk::MemoryPropertyFlags::DEVICE_LOCAL
        | vk::MemoryPropertyFlags::HOST_VISIBLE
        | vk::MemoryPropertyFlags::HOST_COHERENT;
    let uma_cached_flags = rebar_write_flags | vk::MemoryPropertyFlags::HOST_CACHED;

    // Input is CPU write-only: write-combined ReBAR memory avoids staging copy cleanly.
    let direct_in_buf = if try_rebar {
        create_buffer(
            device,
            mem_props,
            in_bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            rebar_write_flags,
        )
        .ok()
        .and_then(|mut bi| {
            if map_persistent(device, &mut bi).is_ok() {
                Some(bi)
            } else {
                destroy_buffer(device, &bi);
                None
            }
        })
    } else {
        None
    };
    if let Some(bi) = direct_in_buf {
        rt.direct_in = true;
        rt.bufs.input = bi;
    } else {
        rt.direct_in = false;
        rt.bufs.input = mk_dev(in_floats)?;
        rt.staging_in = mk_host(in_floats, vk::BufferUsageFlags::TRANSFER_SRC)?;
        map_persistent(device, &mut rt.staging_in)?;
    }

    // Output is CPU read-back: ONLY map directly on HOST_CACHED unified memory (APU/UMA).
    // On discrete GPUs, reading uncached write-combined PCIe BAR memory is 10-50x slower
    // than DMA-copying into a HOST_CACHED staging buffer in system RAM.
    let direct_out_buf = if try_rebar {
        create_buffer(
            device,
            mem_props,
            out_bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            uma_cached_flags,
        )
        .ok()
        .and_then(|mut bo| {
            if map_persistent(device, &mut bo).is_ok() {
                Some(bo)
            } else {
                destroy_buffer(device, &bo);
                None
            }
        })
    } else {
        None
    };
    if let Some(bo) = direct_out_buf {
        rt.direct_out = true;
        rt.bufs.out = bo;
    } else {
        rt.direct_out = false;
        rt.bufs.out = mk_dev(out_floats)?;
        let out_usage = vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC;
        let cached_host_flags = vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT
            | vk::MemoryPropertyFlags::HOST_CACHED;
        rt.staging_out = create_buffer(device, mem_props, out_bytes, out_usage, cached_host_flags)
            .or_else(|_| mk_host(out_floats, out_usage))?;
        map_persistent(device, &mut rt.staging_out)?;
    }
    rt.bufs.packed = mk_dev(packed_floats)?;
    rt.bufs.act[0] = mk_dev(act_floats)?;
    rt.bufs.act[1] = mk_dev(act_floats)?;
    rt.bufs.act[2] = mk_dev(act_floats)?;
    rt.bufs.pol_head = mk_dev(head_floats)?;
    rt.bufs.val_head = mk_dev(head_floats)?;
    rt.bufs.partial = mk_dev(SPLIT_TAPS as usize * SPLIT_MAX_BATCH * 81 * cpad)?;
    let wino_f32_words = winograd_scratch_words(capacity, cpad, pipelines)?;
    rt.bufs.wino_v = mk_dev(wino_f32_words)?;
    rt.bufs.wino_m = mk_dev(wino_f32_words)?;
    // Descriptor set layout:
    //   [0..n_ops]            main (src/dst/res)
    //   [n_ops..2*n_ops]      split-slice (src/partial)
    //   [2*n_ops..3*n_ops]    reduce (partial/dst/res)
    //   [3*n_ops]             fused conv_in_f16
    //   [3*n_ops+1]           fused head_dual_f16
    //   [3*n_ops+2]           shared wino_gemm_coop (wino_v -> wino_m)
    //   [3*n_ops+3..4*n_ops+3] wino_in_f16 (op.src -> wino_v)
    //   [4*n_ops+3..5*n_ops+3] wino_out_f16 (wino_m -> op.dst, res=op.res)
    let n_ops = plan.ops.len();
    let n_sets = n_ops * 5 + 3;
    let pool_sizes = [vk::DescriptorPoolSize {
        ty: vk::DescriptorType::STORAGE_BUFFER,
        descriptor_count: n_sets as u32 * 5,
    }];
    rt.desc_pool = device
        .create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo {
                max_sets: n_sets as u32,
                pool_size_count: 1,
                p_pool_sizes: pool_sizes.as_ptr(),
                ..Default::default()
            },
            None,
        )
        .map_err(|e| format!("vkCreateDescriptorPool failed: {e:?}"))?;
    let layouts = vec![pipelines.dsl; n_sets];
    rt.desc_sets = device
        .allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo {
            descriptor_pool: rt.desc_pool,
            descriptor_set_count: layouts.len() as u32,
            p_set_layouts: layouts.as_ptr(),
            ..Default::default()
        })
        .map_err(|e| format!("vkAllocateDescriptorSets failed: {e:?}"))?;

    let get_buf = |id: BufId| -> (&GpuBuffer, vk::DeviceSize) {
        match id {
            BufId::Input => (&rt.bufs.input, rt.bufs.input.size),
            BufId::Packed => (&rt.bufs.packed, rt.bufs.packed.size),
            BufId::Act0 => (&rt.bufs.act[0], rt.bufs.act[0].size),
            BufId::Act1 => (&rt.bufs.act[1], rt.bufs.act[1].size),
            BufId::Act2 => (&rt.bufs.act[2], rt.bufs.act[2].size),
            BufId::PolHead => (&rt.bufs.pol_head, rt.bufs.pol_head.size),
            BufId::ValHead => (&rt.bufs.val_head, rt.bufs.val_head.size),
            BufId::Out => (&rt.bufs.out, rt.bufs.out.size),
        }
    };
    let weights_size = (plan.data.len() * 4).max(16) as vk::DeviceSize;
    for (idx, op) in plan.ops.iter().enumerate() {
        let set = rt.desc_sets[idx];
        let ids = [op.src, op.dst, op.res];
        for (binding, id) in ids.iter().enumerate() {
            let (b, size) = get_buf(*id);
            write_desc(device, set, binding as u32, b.buffer, size);
        }
        write_desc(device, set, 3, weights_buf, weights_size);
        write_desc(device, set, 4, weights_f16_buf, weights_f16_size);

        // Split slice: src = activation in, dst = partial slice, res placeholder.
        let sset = rt.desc_sets[n_ops + idx];
        let (sb, ssz) = get_buf(op.src);
        write_desc(device, sset, 0, sb.buffer, ssz);
        write_desc(
            device,
            sset,
            1,
            rt.bufs.partial.buffer,
            rt.bufs.partial.size,
        );
        write_desc(device, sset, 2, sb.buffer, ssz);
        write_desc(device, sset, 3, weights_buf, weights_size);
        write_desc(device, sset, 4, weights_f16_buf, weights_f16_size);

        // Reduce: src = partial, dst = op.dst, res = op.res, w = bias source.
        let rset = rt.desc_sets[2 * n_ops + idx];
        write_desc(
            device,
            rset,
            0,
            rt.bufs.partial.buffer,
            rt.bufs.partial.size,
        );
        let (db, dsz) = get_buf(op.dst);
        write_desc(device, rset, 1, db.buffer, dsz);
        let (rb, rsz) = get_buf(op.res);
        write_desc(device, rset, 2, rb.buffer, rsz);
        write_desc(device, rset, 3, weights_buf, weights_size);
        write_desc(device, rset, 4, weights_f16_buf, weights_f16_size);
    }
    // Extra set [3*n_ops]: fused conv_in_f16 (input -> act[0]).
    let in_set = rt.desc_sets[3 * n_ops];
    write_desc(device, in_set, 0, rt.bufs.input.buffer, rt.bufs.input.size);
    write_desc(
        device,
        in_set,
        1,
        rt.bufs.act[0].buffer,
        rt.bufs.act[0].size,
    );
    write_desc(device, in_set, 2, rt.bufs.input.buffer, rt.bufs.input.size);
    write_desc(device, in_set, 3, weights_buf, weights_size);
    write_desc(device, in_set, 4, weights_f16_buf, weights_f16_size);

    // Extra set [3*n_ops + 1]: fused head_dual_f16 (last_act -> pol_head + val_head).
    let head_src = plan
        .ops
        .iter()
        .find(|o| matches!(o.kind, OpKind::Head { .. }) && matches!(o.dst, BufId::PolHead))
        .map(|o| o.src)
        .unwrap_or(BufId::Act0);
    let (hsb, hssz) = get_buf(head_src);
    let hd_set = rt.desc_sets[3 * n_ops + 1];
    write_desc(device, hd_set, 0, hsb.buffer, hssz);
    write_desc(
        device,
        hd_set,
        1,
        rt.bufs.pol_head.buffer,
        rt.bufs.pol_head.size,
    );
    write_desc(
        device,
        hd_set,
        2,
        rt.bufs.val_head.buffer,
        rt.bufs.val_head.size,
    );
    write_desc(device, hd_set, 3, weights_buf, weights_size);
    write_desc(device, hd_set, 4, weights_f16_buf, weights_f16_size);

    // Extra set [3*n_ops + 2]: shared wino_gemm_coop (wino_v -> wino_m, weights_f16).
    let wg_set = rt.desc_sets[3 * n_ops + 2];
    write_desc(
        device,
        wg_set,
        0,
        rt.bufs.wino_v.buffer,
        rt.bufs.wino_v.size,
    );
    write_desc(
        device,
        wg_set,
        1,
        rt.bufs.wino_m.buffer,
        rt.bufs.wino_m.size,
    );
    write_desc(
        device,
        wg_set,
        2,
        rt.bufs.wino_v.buffer,
        rt.bufs.wino_v.size,
    );
    write_desc(device, wg_set, 3, weights_buf, weights_size);
    write_desc(device, wg_set, 4, weights_f16_buf, weights_f16_size);

    // Per-op Winograd input/output descriptor sets.
    for (idx, op) in plan.ops.iter().enumerate() {
        let wi_set = rt.desc_sets[3 * n_ops + 3 + idx];
        let (sb, ssz) = get_buf(op.src);
        write_desc(device, wi_set, 0, sb.buffer, ssz);
        write_desc(
            device,
            wi_set,
            1,
            rt.bufs.wino_v.buffer,
            rt.bufs.wino_v.size,
        );
        write_desc(device, wi_set, 2, sb.buffer, ssz);
        write_desc(device, wi_set, 3, weights_buf, weights_size);
        write_desc(device, wi_set, 4, weights_f16_buf, weights_f16_size);

        let wo_set = rt.desc_sets[4 * n_ops + 3 + idx];
        let (db, dsz) = get_buf(op.dst);
        let (rb, rsz) = get_buf(op.res);
        write_desc(
            device,
            wo_set,
            0,
            rt.bufs.wino_m.buffer,
            rt.bufs.wino_m.size,
        );
        write_desc(device, wo_set, 1, db.buffer, dsz);
        write_desc(device, wo_set, 2, rb.buffer, rsz);
        write_desc(device, wo_set, 3, weights_buf, weights_size);
        write_desc(device, wo_set, 4, weights_f16_buf, weights_f16_size);
    }
    Ok(())
}

unsafe fn write_desc(
    device: &ash::Device,
    set: vk::DescriptorSet,
    binding: u32,
    buffer: vk::Buffer,
    range: vk::DeviceSize,
) {
    let info = vk::DescriptorBufferInfo {
        buffer,
        offset: 0,
        range,
    };
    let write = vk::WriteDescriptorSet {
        dst_set: set,
        dst_binding: binding,
        descriptor_count: 1,
        descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
        p_buffer_info: &info,
        ..Default::default()
    };
    device.update_descriptor_sets(&[write], &[]);
}

// Evaluator bridge used by sba_debug serve/search when the vulkan feature is on.
use crate::search::Evaluator;

pub struct VulkanEvaluator {
    net: VulkanNet,
}

impl VulkanEvaluator {
    pub fn from_safetensors(bytes: &[u8]) -> Result<Self, String> {
        Ok(Self {
            net: VulkanNet::from_safetensors(bytes)?,
        })
    }

    pub fn from_weights(weights: &crate::weights::AzNetWeights) -> Result<Self, String> {
        Ok(Self {
            net: VulkanNet::from_weights(weights)?,
        })
    }

    pub fn net_mut(&mut self) -> &mut VulkanNet {
        &mut self.net
    }

    /// GPU name the inference pipeline runs on (e.g. "AMD Radeon RX 7900 XTX").
    pub fn device_name(&self) -> &str {
        self.net.device_name()
    }

    /// Whether the fp16 cooperative-matrix conv path is active.
    pub fn cooperative_matrix(&self) -> bool {
        self.net.cooperative_matrix()
    }
}

impl Evaluator for VulkanEvaluator {
    fn evaluate(&mut self, planes: [f32; 324]) -> Result<([f32; 81], f32), String> {
        let (logits, vals) = self.net.forward_batch(&[planes])?;
        let mut arr = [0.0f32; 81];
        arr.copy_from_slice(&logits[..81]);
        Ok((arr, vals[0]))
    }

    fn evaluate_batch(&mut self, planes: Vec<[f32; 324]>) -> Result<Vec<([f32; 81], f32)>, String> {
        let n = planes.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let (logits, vals) = self.net.forward_batch(&planes)?;
        Ok((0..n)
            .map(|i| {
                let mut arr = [0.0f32; 81];
                arr.copy_from_slice(&logits[i * 81..(i + 1) * 81]);
                (arr, vals[i])
            })
            .collect())
    }
}

/// Worker-thread inference for `sba_selfplay --features vulkan`: the engine
/// runs the exact row count it is handed (no bucket padding — Vulkan tiles
/// over `n * 81` positions, and the split-K path already covers small n).
impl crate::worker::BatchNet for VulkanNet {
    fn forward(&mut self, planes: &[[f32; 324]]) -> Result<crate::worker::NetRows, String> {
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

    fn supports_pipeline(&self) -> bool {
        true
    }

    fn submit_slot(&mut self, slot: usize, planes: &[[f32; 324]]) -> Result<(), String> {
        let n = planes.len();
        self.submit_slot_with(slot, n, |dst| {
            for (i, p) in planes.iter().enumerate() {
                dst[i * 324..(i + 1) * 324].copy_from_slice(p);
            }
        })
    }

    fn slot_ready(&self, slot: usize) -> bool {
        VulkanNet::slot_ready(self, slot)
    }

    fn collect_slot(&mut self, slot: usize) -> Result<crate::worker::NetRows, String> {
        self.collect_slot_rows(slot)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn coop_pipelines() -> Pipelines {
        let present = Some(vk::Pipeline::null());
        Pipelines {
            fast_large: present,
            conv_coop_plain: present,
            conv_coop_res: present,
            conv_in_f16: present,
            head_dual_f16: present,
            ..Default::default()
        }
    }

    #[test]
    fn autotune_cache_keys_include_winograd_availability() {
        let props = vk::PhysicalDeviceProperties::default();
        let mut pipelines = coop_pipelines();
        let coop_path = autotune_cache_path(&props, &pipelines);
        let present = Some(vk::Pipeline::null());
        pipelines.wino_in_f16 = present;
        pipelines.wino_gemm_coop = present;
        pipelines.wino_out_plain = present;
        assert_eq!(autotune_cache_path(&props, &pipelines), coop_path);

        pipelines.wino_out_res = present;
        let wino_path = autotune_cache_path(&props, &pipelines);
        assert_ne!(wino_path, coop_path);
        assert_eq!(
            wino_path.file_name().and_then(|name| name.to_str()),
            Some("sba_vk_autotune_v3_0000_0000_00000000_large-coop-wino_coop.txt")
        );
    }

    #[test]
    fn winograd_scratch_requires_all_pipelines() {
        let mut pipelines = coop_pipelines();
        assert_eq!(winograd_scratch_words(256, 128, &pipelines).unwrap(), 4);
        assert_eq!(
            winograd_scratch_words(512, 128, &Pipelines::default()).unwrap(),
            4
        );

        let present = Some(vk::Pipeline::null());
        pipelines.wino_in_f16 = present;
        pipelines.wino_gemm_coop = present;
        pipelines.wino_out_plain = present;
        pipelines.wino_out_res = present;
        assert_eq!(
            winograd_scratch_words(256, 128, &pipelines).unwrap() * 4,
            25 * 1024 * 1024
        );
        assert!(winograd_scratch_words(usize::MAX, 128, &pipelines).is_err());

        pipelines.conv_in_f16 = None;
        assert_eq!(winograd_scratch_words(256, 128, &pipelines).unwrap(), 4);
    }
}
