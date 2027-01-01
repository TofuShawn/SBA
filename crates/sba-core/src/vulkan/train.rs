// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! Pure Vulkan 1.1 FP32 NCHW GPU trainer for `AZNet` (zero burn / PyTorch).
//!
//! Runs forward, BatchNorm2d (with Bessel-corrected running stats EMA),
//! masked policy KL/CE + value MSE loss, full analytical backward, global L2
//! gradient norm clipping, and decoupled AdamW in a single Vulkan command
//! buffer submission per mini-batch.

use super::memory::{
    create_buffer, destroy_buffer, map_persistent, upload_bytes, write_desc, GpuBuffer,
};
use crate::weights::{
    BnWeights, ConvWeights, LinearWeights, RawAzNetWeights, RawResBlockWeights, BN_EPS,
};
use ash::vk;
use std::ffi::CStr;

const TRAIN_PUSH_SIZE: u32 = 64;
const TRAIN_DESC_BINDINGS: u32 = 8;
const NORM_WORKGROUPS: u32 = 256;
const BN_MOMENTUM: f32 = 0.1;

const SPV_CONV_FWD: &[u8] = include_bytes!("../../shaders/spv/train_conv_fwd.spv");
const SPV_CONV_BWD_IN: &[u8] = include_bytes!("../../shaders/spv/train_conv_bwd_in.spv");
const SPV_CONV_BWD_W: &[u8] = include_bytes!("../../shaders/spv/train_conv_bwd_w.spv");
const SPV_CONV_BWD_W_REDUCE: &[u8] =
    include_bytes!("../../shaders/spv/train_conv_bwd_w_reduce.spv");
const SPV_WINO_FILTER: &[u8] = include_bytes!("../../shaders/spv/train_wino_filter.spv");
const SPV_WINO_IN: &[u8] = include_bytes!("../../shaders/spv/train_wino_in.spv");
const SPV_WINO_DY: &[u8] = include_bytes!("../../shaders/spv/train_wino_dy.spv");
const SPV_WINO_GEMM: &[u8] = include_bytes!("../../shaders/spv/train_wino_gemm.spv");
const SPV_WINO_GEMM_W: &[u8] = include_bytes!("../../shaders/spv/train_wino_gemm_w.spv");
const SPV_WINO_OUT: &[u8] = include_bytes!("../../shaders/spv/train_wino_out.spv");
const SPV_WINO_DW_OUT: &[u8] = include_bytes!("../../shaders/spv/train_wino_dw_out.spv");
const SPV_BIAS_BWD: &[u8] = include_bytes!("../../shaders/spv/train_bias_bwd.spv");
const SPV_BN_FWD: &[u8] = include_bytes!("../../shaders/spv/train_bn_fwd.spv");
const SPV_BN_BWD: &[u8] = include_bytes!("../../shaders/spv/train_bn_bwd.spv");
const SPV_LINEAR_FWD: &[u8] = include_bytes!("../../shaders/spv/train_linear_fwd.spv");
const SPV_LINEAR_BWD_IN: &[u8] = include_bytes!("../../shaders/spv/train_linear_bwd_in.spv");
const SPV_LINEAR_BWD_W: &[u8] = include_bytes!("../../shaders/spv/train_linear_bwd_w.spv");
const SPV_LOSS_BWD: &[u8] = include_bytes!("../../shaders/spv/train_loss_bwd.spv");
const SPV_GRAD_NORM: &[u8] = include_bytes!("../../shaders/spv/train_grad_norm.spv");
const SPV_ADAMW: &[u8] = include_bytes!("../../shaders/spv/train_adamw.spv");

/// Hyperparameters for a single optimizer step.
///
/// Defaults match `src/az/alphazero.py::_optimize_step` (KL policy loss,
/// AdamW `lr=1e-3`, `weight_decay=1e-4`, and `max_grad_norm=0.0` — no
/// gradient clipping unless explicitly enabled).
#[derive(Debug, Clone, Copy)]
pub struct TrainStepConfig {
    pub lr: f32,
    pub weight_decay: f32,
    /// Global L2 gradient clipping threshold (`<= 0.0` disables clipping,
    /// matching `alphazero.py::_optimize_step`).
    pub max_grad_norm: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub adam_eps: f32,
    /// `true` = KL divergence (matches `alphazero.py` default), `false` = cross-entropy.
    pub policy_kl: bool,
}

impl Default for TrainStepConfig {
    fn default() -> Self {
        Self {
            lr: 1e-3,
            weight_decay: 1e-4,
            max_grad_norm: 0.0,
            beta1: 0.9,
            beta2: 0.999,
            adam_eps: 1e-8,
            policy_kl: true,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct ConvOffsets {
    w_off: u32,
    b_off: u32,
}

#[derive(Debug, Clone, Copy)]
struct BnOffsets {
    gamma_off: u32,
    beta_off: u32,
    rm_off: u32,
    rv_off: u32,
    stats_off: u32,
}

#[derive(Debug, Clone, Copy)]
struct LinearOffsets {
    w_off: u32,
    b_off: u32,
}

#[derive(Debug, Clone, Copy)]
struct BlockOffsets {
    conv1: ConvOffsets,
    bn1: BnOffsets,
    conv2: ConvOffsets,
    bn2: BnOffsets,
}

/// Deterministic flat layout of all trainable parameters (`params_buf`),
/// BatchNorm running stats (`running_buf`), and forward BN stats (`save_stats_buf`).
#[derive(Debug, Clone)]
pub(crate) struct ParamLayout {
    pub channels: usize,
    pub blocks: usize,
    pub total_params: usize,
    pub total_running: usize,
    conv_in: ConvOffsets,
    bn_in: BnOffsets,
    res_blocks: Vec<BlockOffsets>,
    pol_conv: ConvOffsets,
    pol_bn: BnOffsets,
    pol_fc: LinearOffsets,
    val_conv: ConvOffsets,
    val_bn: BnOffsets,
    val_fc1: LinearOffsets,
    val_fc2: LinearOffsets,
}

impl ParamLayout {
    pub(crate) fn new(channels: usize, blocks: usize) -> Self {
        let mut p = 0u32;
        let mut r = 0u32;
        let alloc = |cursor: &mut u32, n: usize| -> u32 {
            let off = *cursor;
            *cursor += n as u32;
            off
        };
        let alloc_conv = |p: &mut u32, cin: usize, cout: usize, k: usize| -> ConvOffsets {
            let w_off = alloc(p, cout * cin * k * k);
            let b_off = alloc(p, cout);
            ConvOffsets { w_off, b_off }
        };
        let alloc_bn = |p: &mut u32, r: &mut u32, c: usize| -> BnOffsets {
            let gamma_off = alloc(p, c);
            let beta_off = alloc(p, c);
            let stats_off = *r;
            let rm_off = alloc(r, c);
            let rv_off = alloc(r, c);
            BnOffsets {
                gamma_off,
                beta_off,
                rm_off,
                rv_off,
                stats_off,
            }
        };
        let alloc_lin = |p: &mut u32, in_f: usize, out_f: usize| -> LinearOffsets {
            let w_off = alloc(p, out_f * in_f);
            let b_off = alloc(p, out_f);
            LinearOffsets { w_off, b_off }
        };

        let conv_in = alloc_conv(&mut p, 4, channels, 3);
        let bn_in = alloc_bn(&mut p, &mut r, channels);
        let mut res_blocks = Vec::with_capacity(blocks);
        for _ in 0..blocks {
            let conv1 = alloc_conv(&mut p, channels, channels, 3);
            let bn1 = alloc_bn(&mut p, &mut r, channels);
            let conv2 = alloc_conv(&mut p, channels, channels, 3);
            let bn2 = alloc_bn(&mut p, &mut r, channels);
            res_blocks.push(BlockOffsets {
                conv1,
                bn1,
                conv2,
                bn2,
            });
        }
        let pol_conv = alloc_conv(&mut p, channels, 8, 1);
        let pol_bn = alloc_bn(&mut p, &mut r, 8);
        let pol_fc = alloc_lin(&mut p, 8 * 81, 81);
        let val_conv = alloc_conv(&mut p, channels, 8, 1);
        let val_bn = alloc_bn(&mut p, &mut r, 8);
        let val_fc1 = alloc_lin(&mut p, 8 * 81, 64);
        let val_fc2 = alloc_lin(&mut p, 64, 1);

        Self {
            channels,
            blocks,
            total_params: p as usize,
            total_running: r as usize,
            conv_in,
            bn_in,
            res_blocks,
            pol_conv,
            pol_bn,
            pol_fc,
            val_conv,
            val_bn,
            val_fc1,
            val_fc2,
        }
    }

    pub(crate) fn pack(&self, w: &RawAzNetWeights) -> (Vec<f32>, Vec<f32>) {
        let mut params = vec![0.0f32; self.total_params];
        let mut running = vec![0.0f32; self.total_running];

        let put_conv = |params: &mut [f32], off: ConvOffsets, c: &ConvWeights| {
            let wo = off.w_off as usize;
            let bo = off.b_off as usize;
            params[wo..wo + c.weight.len()].copy_from_slice(&c.weight);
            params[bo..bo + c.bias.len()].copy_from_slice(&c.bias);
        };
        let put_bn = |params: &mut [f32], running: &mut [f32], off: BnOffsets, b: &BnWeights| {
            let go = off.gamma_off as usize;
            let bo = off.beta_off as usize;
            let rmo = off.rm_off as usize;
            let rvo = off.rv_off as usize;
            params[go..go + b.gamma.len()].copy_from_slice(&b.gamma);
            params[bo..bo + b.beta.len()].copy_from_slice(&b.beta);
            running[rmo..rmo + b.running_mean.len()].copy_from_slice(&b.running_mean);
            running[rvo..rvo + b.running_var.len()].copy_from_slice(&b.running_var);
        };
        let put_lin = |params: &mut [f32], off: LinearOffsets, l: &LinearWeights| {
            let wo = off.w_off as usize;
            let bo = off.b_off as usize;
            params[wo..wo + l.weight.len()].copy_from_slice(&l.weight);
            params[bo..bo + l.bias.len()].copy_from_slice(&l.bias);
        };

        put_conv(&mut params, self.conv_in, &w.conv_in);
        put_bn(&mut params, &mut running, self.bn_in, &w.bn_in);
        for (off, blk) in self.res_blocks.iter().zip(&w.res_blocks) {
            put_conv(&mut params, off.conv1, &blk.conv1);
            put_bn(&mut params, &mut running, off.bn1, &blk.bn1);
            put_conv(&mut params, off.conv2, &blk.conv2);
            put_bn(&mut params, &mut running, off.bn2, &blk.bn2);
        }
        put_conv(&mut params, self.pol_conv, &w.pol_conv);
        put_bn(&mut params, &mut running, self.pol_bn, &w.pol_bn);
        put_lin(&mut params, self.pol_fc, &w.pol_fc);
        put_conv(&mut params, self.val_conv, &w.val_conv);
        put_bn(&mut params, &mut running, self.val_bn, &w.val_bn);
        put_lin(&mut params, self.val_fc1, &w.val_fc1);
        put_lin(&mut params, self.val_fc2, &w.val_fc2);
        (params, running)
    }

    pub(crate) fn unpack(&self, params: &[f32], running: &[f32]) -> RawAzNetWeights {
        let c = self.channels;
        let get_conv = |off: ConvOffsets, cin: usize, cout: usize, k: usize| -> ConvWeights {
            let wo = off.w_off as usize;
            let bo = off.b_off as usize;
            ConvWeights {
                out_channels: cout,
                in_channels: cin,
                kernel: k,
                weight: params[wo..wo + cout * cin * k * k].to_vec(),
                bias: params[bo..bo + cout].to_vec(),
            }
        };
        let get_bn = |off: BnOffsets, ch: usize| -> BnWeights {
            let go = off.gamma_off as usize;
            let bo = off.beta_off as usize;
            let rmo = off.rm_off as usize;
            let rvo = off.rv_off as usize;
            BnWeights {
                gamma: params[go..go + ch].to_vec(),
                beta: params[bo..bo + ch].to_vec(),
                running_mean: running[rmo..rmo + ch].to_vec(),
                running_var: running[rvo..rvo + ch].to_vec(),
            }
        };
        let get_lin = |off: LinearOffsets, in_f: usize, out_f: usize| -> LinearWeights {
            let wo = off.w_off as usize;
            let bo = off.b_off as usize;
            LinearWeights {
                out_features: out_f,
                in_features: in_f,
                weight: params[wo..wo + out_f * in_f].to_vec(),
                bias: params[bo..bo + out_f].to_vec(),
            }
        };

        let conv_in = get_conv(self.conv_in, 4, c, 3);
        let bn_in = get_bn(self.bn_in, c);
        let mut res_blocks = Vec::with_capacity(self.blocks);
        for off in &self.res_blocks {
            res_blocks.push(RawResBlockWeights {
                conv1: get_conv(off.conv1, c, c, 3),
                bn1: get_bn(off.bn1, c),
                conv2: get_conv(off.conv2, c, c, 3),
                bn2: get_bn(off.bn2, c),
            });
        }
        RawAzNetWeights {
            channels: c,
            blocks: self.blocks,
            conv_in,
            bn_in,
            res_blocks,
            pol_conv: get_conv(self.pol_conv, c, 8, 1),
            pol_bn: get_bn(self.pol_bn, 8),
            pol_fc: get_lin(self.pol_fc, 8 * 81, 81),
            val_conv: get_conv(self.val_conv, c, 8, 1),
            val_bn: get_bn(self.val_bn, 8),
            val_fc1: get_lin(self.val_fc1, 8 * 81, 64),
            val_fc2: get_lin(self.val_fc2, 64, 1),
        }
    }
}

struct TrainPipelines {
    dsl: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    cache: vk::PipelineCache,
    conv_fwd: vk::Pipeline,
    conv_bwd_in: vk::Pipeline,
    conv_bwd_w: vk::Pipeline,
    conv_bwd_w_reduce: vk::Pipeline,
    wino_filter: vk::Pipeline,
    wino_in: vk::Pipeline,
    wino_dy: vk::Pipeline,
    wino_gemm: vk::Pipeline,
    wino_gemm_w: vk::Pipeline,
    wino_out: vk::Pipeline,
    wino_dw_out: vk::Pipeline,
    bias_bwd: vk::Pipeline,
    bn_fwd: vk::Pipeline,
    bn_bwd: vk::Pipeline,
    linear_fwd: vk::Pipeline,
    linear_bwd_in: vk::Pipeline,
    linear_bwd_w: vk::Pipeline,
    loss_bwd: vk::Pipeline,
    grad_norm: vk::Pipeline,
    adamw: vk::Pipeline,
}

#[derive(Clone, Copy)]
enum PipeKind {
    ConvFwd,
    ConvBwdIn,
    ConvBwdW,
    ConvBwdWReduce,
    WinoFilter,
    WinoIn,
    WinoDy,
    WinoGemm,
    WinoGemmW,
    WinoOut,
    WinoDwOut,
    BiasBwd,
    BnFwd,
    BnBwd,
    LinearFwd,
    LinearBwdIn,
    LinearBwdW,
    LossBwd,
    GradNorm,
    AdamW,
}

struct StepOp {
    pipe: PipeKind,
    desc_set: vk::DescriptorSet,
    push: [u32; 16],
    push_bytes: usize,
    gx: u32,
    gy: u32,
    gz: u32,
    barrier_before: bool,
}

/// Pure Vulkan 1.1 FP32 NCHW GPU trainer for `AZNet`.
pub struct VulkanTrainer {
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
    queue: vk::Queue,
    queue_family: u32,
    cmd_pool: vk::CommandPool,
    cmd_buf: vk::CommandBuffer,
    fence: vk::Fence,
    query_pool: Option<vk::QueryPool>,
    timestamp_period: f32,
    profile_enabled: bool,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    device_name: String,

    layout: ParamLayout,
    batch_size: usize,
    step: u64,

    pipes: TrainPipelines,
    desc_pool: vk::DescriptorPool,

    // Persistent parameter & optimizer state buffers (device-local).
    params_buf: GpuBuffer,
    grads_buf: GpuBuffer,
    m_buf: GpuBuffer,
    v_buf: GpuBuffer,
    running_buf: GpuBuffer,
    save_stats_buf: GpuBuffer,
    partial_norm_buf: GpuBuffer,

    // Batch I/O device-local buffers + host-visible staging buffers.
    x_in: GpuBuffer,
    target_p: GpuBuffer,
    mask_bias: GpuBuffer,
    target_z: GpuBuffer,
    loss_out: GpuBuffer,

    staging_x: GpuBuffer,
    staging_tp: GpuBuffer,
    staging_mb: GpuBuffer,
    staging_tz: GpuBuffer,
    staging_loss: GpuBuffer,

    // Forward activation cache + backward scratch buffers (owned for Drop).
    work_bufs: Vec<GpuBuffer>,

    // Pre-wired compute schedule for one full forward + loss + backward + AdamW step.
    ops: Vec<StepOp>,
    loss_op_idx: usize,
    adamw_op_idx: usize,
}

unsafe impl Send for VulkanTrainer {}

impl VulkanTrainer {
    /// Create a new Vulkan 1.1 trainer from unfolded weights and a fixed mini-batch size.
    pub fn new(weights: &RawAzNetWeights, batch_size: usize) -> Result<Self, String> {
        if batch_size == 0 {
            return Err(String::from("VulkanTrainer batch_size must be > 0"));
        }
        unsafe { Self::build(weights, batch_size) }
    }

    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    pub fn channels(&self) -> usize {
        self.layout.channels
    }

    pub fn blocks(&self) -> usize {
        self.layout.blocks
    }

    pub fn batch_size(&self) -> usize {
        self.batch_size
    }

    pub fn step_count(&self) -> u64 {
        self.step
    }

    /// Run one full forward + loss + backward + global grad-clip + AdamW update
    /// for a mini-batch of exactly `self.batch_size()` positions.
    ///
    /// Returns `(mean_policy_loss, mean_value_loss)`.
    pub fn train_step(
        &mut self,
        states: &[f32],
        target_p: &[f32],
        mask_bias: &[f32],
        target_z: &[f32],
        cfg: TrainStepConfig,
    ) -> Result<(f32, f32), String> {
        let n = self.batch_size;
        if states.len() != n * 324 {
            return Err(format!(
                "states len {} != batch_size*324 ({})",
                states.len(),
                n * 324
            ));
        }
        if target_p.len() != n * 81 || mask_bias.len() != n * 81 {
            return Err(format!("policy/mask len != batch_size*81 ({})", n * 81));
        }
        if target_z.len() != n {
            return Err(format!(
                "target_z len {} != batch_size ({n})",
                target_z.len()
            ));
        }

        self.step += 1;
        let t = self.step as i32;
        let bias_corr1 = 1.0 - cfg.beta1.powi(t);
        let bias_corr2 = 1.0 - cfg.beta2.powi(t);

        // Update dynamic push constants for loss & AdamW ops.
        self.ops[self.loss_op_idx].push[0] = n as u32;
        self.ops[self.loss_op_idx].push[1] = if cfg.policy_kl { 1 } else { 0 };

        let adam_p = &mut self.ops[self.adamw_op_idx].push;
        adam_p[0] = self.layout.total_params as u32;
        adam_p[1] = NORM_WORKGROUPS;
        adam_p[2] = cfg.lr.to_bits();
        adam_p[3] = cfg.beta1.to_bits();
        adam_p[4] = cfg.beta2.to_bits();
        adam_p[5] = cfg.adam_eps.to_bits();
        adam_p[6] = cfg.weight_decay.to_bits();
        adam_p[7] = cfg.max_grad_norm.to_bits();
        adam_p[8] = bias_corr1.to_bits();
        adam_p[9] = bias_corr2.to_bits();

        unsafe {
            // 1. Copy mini-batch inputs into persistent host-visible staging buffers.
            copy_f32_to_mapped(&self.staging_x, states);
            copy_f32_to_mapped(&self.staging_tp, target_p);
            copy_f32_to_mapped(&self.staging_mb, mask_bias);
            copy_f32_to_mapped(&self.staging_tz, target_z);

            // 2. Record one command buffer: upload -> forward/loss/bwd/adamw -> readback loss.
            self.device
                .reset_command_buffer(self.cmd_buf, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("vkResetCommandBuffer failed: {e:?}"))?;
            self.device
                .begin_command_buffer(
                    self.cmd_buf,
                    &vk::CommandBufferBeginInfo {
                        flags: vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT,
                        ..Default::default()
                    },
                )
                .map_err(|e| format!("vkBeginCommandBuffer failed: {e:?}"))?;

            cmd_copy_buf(
                &self.device,
                self.cmd_buf,
                &self.staging_x,
                &self.x_in,
                (states.len() * 4) as u64,
            );
            cmd_copy_buf(
                &self.device,
                self.cmd_buf,
                &self.staging_tp,
                &self.target_p,
                (target_p.len() * 4) as u64,
            );
            cmd_copy_buf(
                &self.device,
                self.cmd_buf,
                &self.staging_mb,
                &self.mask_bias,
                (mask_bias.len() * 4) as u64,
            );
            cmd_copy_buf(
                &self.device,
                self.cmd_buf,
                &self.staging_tz,
                &self.target_z,
                (target_z.len() * 4) as u64,
            );

            cmd_mem_barrier(
                &self.device,
                self.cmd_buf,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::SHADER_READ,
            );

            let mut dispatched_any = false;
            let profile_qp = if self.profile_enabled {
                self.query_pool
            } else {
                None
            };
            let mut active_ops: Vec<(PipeKind, u32)> = Vec::new();
            if let Some(qp) = profile_qp {
                self.device
                    .cmd_reset_query_pool(self.cmd_buf, qp, 0, (self.ops.len() as u32) * 2);
            }
            for op in &self.ops {
                if matches!(op.pipe, PipeKind::GradNorm) && cfg.max_grad_norm <= 0.0 {
                    continue;
                }
                if dispatched_any && op.barrier_before {
                    cmd_mem_barrier(
                        &self.device,
                        self.cmd_buf,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::AccessFlags::SHADER_WRITE,
                        vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                    );
                }
                let qidx = (active_ops.len() as u32) * 2;
                if let Some(qp) = profile_qp {
                    self.device.cmd_write_timestamp(
                        self.cmd_buf,
                        vk::PipelineStageFlags::TOP_OF_PIPE,
                        qp,
                        qidx,
                    );
                }
                let pipe = self.pipes.get(op.pipe);
                self.device
                    .cmd_bind_pipeline(self.cmd_buf, vk::PipelineBindPoint::COMPUTE, pipe);
                self.device.cmd_bind_descriptor_sets(
                    self.cmd_buf,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipes.layout,
                    0,
                    &[op.desc_set],
                    &[],
                );
                let bytes =
                    std::slice::from_raw_parts(op.push.as_ptr() as *const u8, op.push_bytes);
                self.device.cmd_push_constants(
                    self.cmd_buf,
                    self.pipes.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytes,
                );
                self.device.cmd_dispatch(self.cmd_buf, op.gx, op.gy, op.gz);
                if let Some(qp) = profile_qp {
                    self.device.cmd_write_timestamp(
                        self.cmd_buf,
                        vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                        qp,
                        qidx + 1,
                    );
                    active_ops.push((op.pipe, qidx));
                }
                dispatched_any = true;
            }

            cmd_mem_barrier(
                &self.device,
                self.cmd_buf,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::SHADER_WRITE,
                vk::AccessFlags::TRANSFER_READ,
            );
            cmd_copy_buf(
                &self.device,
                self.cmd_buf,
                &self.loss_out,
                &self.staging_loss,
                (2 * n * 4) as u64,
            );

            self.device
                .end_command_buffer(self.cmd_buf)
                .map_err(|e| format!("vkEndCommandBuffer failed: {e:?}"))?;

            // 3. Submit & wait once.
            self.device
                .reset_fences(&[self.fence])
                .map_err(|e| format!("vkResetFences failed: {e:?}"))?;
            let submit = vk::SubmitInfo {
                command_buffer_count: 1,
                p_command_buffers: &self.cmd_buf,
                ..Default::default()
            };
            self.device
                .queue_submit(self.queue, &[submit], self.fence)
                .map_err(|e| format!("vkQueueSubmit failed: {e:?}"))?;
            self.device
                .wait_for_fences(&[self.fence], true, u64::MAX)
                .map_err(|e| format!("vkWaitForFences failed: {e:?}"))?;

            // 4. Read back per-sample policy & value losses.
            if let Some(qp) = profile_qp {
                if self.step == 5 || self.step == 20 {
                    let count = active_ops.len() * 2;
                    let mut ts = vec![0u64; count];
                    if self
                        .device
                        .get_query_pool_results(
                            qp,
                            0,
                            &mut ts,
                            vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                        )
                        .is_ok()
                    {
                        let mut by_kind = [0.0f64; 20];
                        let scale_ms = (self.timestamp_period as f64) * 1e-6;
                        for &(kind, qi) in &active_ops {
                            let dt = ts[(qi + 1) as usize].saturating_sub(ts[qi as usize]);
                            by_kind[kind as usize] += (dt as f64) * scale_ms;
                        }
                        let total_ms = ts[count - 1].saturating_sub(ts[0]) as f64 * scale_ms;
                        let direct_conv = by_kind[0] + by_kind[1] + by_kind[2] + by_kind[3];
                        let wino_xform = by_kind[4]
                            + by_kind[5]
                            + by_kind[6]
                            + by_kind[9]
                            + by_kind[10]
                            + by_kind[11];
                        let wino_gemm = by_kind[7];
                        let wino_gemm_w = by_kind[8];
                        let bn_ms = by_kind[12] + by_kind[13];
                        let other_ms = by_kind[14]
                            + by_kind[15]
                            + by_kind[16]
                            + by_kind[17]
                            + by_kind[18]
                            + by_kind[19];
                        eprintln!(
                            "[vk-train-prof step={} N={}] total={:.2}ms | wino_gemm={:.2} wino_gemm_w={:.2} wino_xform={:.2} | direct_conv={:.2} | bn={:.2} | lin+loss+adamw={:.2}",
                            self.step, n, total_ms,
                            wino_gemm, wino_gemm_w, wino_xform,
                            direct_conv, bn_ms, other_ms
                        );
                    }
                }
            }
            let loss_slice =
                std::slice::from_raw_parts(self.staging_loss.map_ptr as *const f32, 2 * n);
            let sum_p: f64 = loss_slice[..n].iter().map(|&v| v as f64).sum();
            let sum_v: f64 = loss_slice[n..2 * n].iter().map(|&v| v as f64).sum();
            Ok(((sum_p / n as f64) as f32, (sum_v / n as f64) as f32))
        }
    }

    /// Download the current parameters and BatchNorm running stats from GPU.
    pub fn download_weights(&self) -> Result<RawAzNetWeights, String> {
        unsafe {
            let params = download_f32_buf(
                &self.device,
                &self.mem_props,
                &self.params_buf,
                self.layout.total_params,
                self.queue,
                self.queue_family,
            )?;
            let running = download_f32_buf(
                &self.device,
                &self.mem_props,
                &self.running_buf,
                self.layout.total_running,
                self.queue,
                self.queue_family,
            )?;
            Ok(self.layout.unpack(&params, &running))
        }
    }

    unsafe fn build(weights: &RawAzNetWeights, batch_size: usize) -> Result<Self, String> {
        let entry = ash::Entry::load().map_err(|e| format!("failed to load Vulkan: {e}"))?;
        let app_name = c"sba-train";
        let app_info = vk::ApplicationInfo {
            p_application_name: app_name.as_ptr(),
            api_version: vk::make_api_version(0, 1, 1, 0),
            ..Default::default()
        };
        let instance = entry
            .create_instance(
                &vk::InstanceCreateInfo {
                    p_application_info: &app_info,
                    ..Default::default()
                },
                None,
            )
            .map_err(|e| format!("vkCreateInstance failed: {e:?}"))?;

        let (phys, queue_family, device_name) = pick_compute_device(&instance)?;
        let phys_props = instance.get_physical_device_properties(phys);
        let timestamp_period = phys_props.limits.timestamp_period;
        let profile_enabled = std::env::var("SBA_VK_TRAIN_PROFILE")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let mem_props = instance.get_physical_device_memory_properties(phys);
        let priority = 1.0f32;
        let q_info = vk::DeviceQueueCreateInfo {
            queue_family_index: queue_family,
            queue_count: 1,
            p_queue_priorities: &priority,
            ..Default::default()
        };
        let device = instance
            .create_device(
                phys,
                &vk::DeviceCreateInfo {
                    queue_create_info_count: 1,
                    p_queue_create_infos: &q_info,
                    ..Default::default()
                },
                None,
            )
            .map_err(|e| {
                instance.destroy_instance(None);
                format!("vkCreateDevice failed: {e:?}")
            })?;
        let queue = device.get_device_queue(queue_family, 0);

        let cmd_pool = device
            .create_command_pool(
                &vk::CommandPoolCreateInfo {
                    flags: vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
                    queue_family_index: queue_family,
                    ..Default::default()
                },
                None,
            )
            .map_err(|e| format!("vkCreateCommandPool failed: {e:?}"))?;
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

        let pipes = build_train_pipelines(&device)?;

        let layout = ParamLayout::new(weights.channels, weights.blocks);
        let (init_params, init_running) = layout.pack(weights);
        let zeros_params = vec![0.0f32; layout.total_params];

        let dev_storage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC;
        let dev_mem = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        let host_mem =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;

        let mk_dev = |elems: usize| -> Result<GpuBuffer, String> {
            create_buffer(
                &device,
                &mem_props,
                (elems * 4) as vk::DeviceSize,
                dev_storage,
                dev_mem,
            )
        };
        let mk_staging = |elems: usize, usage: vk::BufferUsageFlags| -> Result<GpuBuffer, String> {
            let mut b = create_buffer(
                &device,
                &mem_props,
                (elems * 4) as vk::DeviceSize,
                usage,
                host_mem,
            )?;
            map_persistent(&device, &mut b)?;
            Ok(b)
        };

        let params_buf = mk_dev(layout.total_params)?;
        let grads_buf = mk_dev(layout.total_params)?;
        let m_buf = mk_dev(layout.total_params)?;
        let v_buf = mk_dev(layout.total_params)?;
        let running_buf = mk_dev(layout.total_running)?;
        let save_stats_buf = mk_dev(layout.total_running)?;
        let partial_norm_buf = mk_dev(NORM_WORKGROUPS as usize)?;

        upload_bytes(
            &device,
            &mem_props,
            bytemuck::cast_slice(&init_params),
            &params_buf,
            queue,
            queue_family,
        )?;
        upload_bytes(
            &device,
            &mem_props,
            bytemuck::cast_slice(&init_running),
            &running_buf,
            queue,
            queue_family,
        )?;
        upload_bytes(
            &device,
            &mem_props,
            bytemuck::cast_slice(&zeros_params),
            &m_buf,
            queue,
            queue_family,
        )?;
        upload_bytes(
            &device,
            &mem_props,
            bytemuck::cast_slice(&zeros_params),
            &v_buf,
            queue,
            queue_family,
        )?;

        let n = batch_size;
        let c = weights.channels;
        let b_cnt = weights.blocks;

        let x_in = mk_dev(n * 324)?;
        let target_p = mk_dev(n * 81)?;
        let mask_bias = mk_dev(n * 81)?;
        let target_z = mk_dev(n)?;
        let loss_out = mk_dev(2 * n)?;

        let staging_x = mk_staging(n * 324, vk::BufferUsageFlags::TRANSFER_SRC)?;
        let staging_tp = mk_staging(n * 81, vk::BufferUsageFlags::TRANSFER_SRC)?;
        let staging_mb = mk_staging(n * 81, vk::BufferUsageFlags::TRANSFER_SRC)?;
        let staging_tz = mk_staging(n, vk::BufferUsageFlags::TRANSFER_SRC)?;
        let staging_loss = mk_staging(2 * n, vk::BufferUsageFlags::TRANSFER_DST)?;

        // Allocate activation cache & gradient scratch buffers into `work_bufs`.
        let mut work_bufs: Vec<GpuBuffer> = Vec::new();
        let mut alloc_work = |elems: usize| -> Result<usize, String> {
            let idx = work_bufs.len();
            work_bufs.push(mk_dev(elems)?);
            Ok(idx)
        };

        let trunk_elems = n * c * 81;
        let head_elems = n * 8 * 81;

        let conv_in_pre = alloc_work(trunk_elems)?;
        let mut trunk = Vec::with_capacity(b_cnt + 1);
        for _ in 0..=b_cnt {
            trunk.push(alloc_work(trunk_elems)?);
        }
        let mut blk_c1_pre = Vec::with_capacity(b_cnt);
        let mut blk_c1_out = Vec::with_capacity(b_cnt);
        let mut blk_c2_pre = Vec::with_capacity(b_cnt);
        for _ in 0..b_cnt {
            blk_c1_pre.push(alloc_work(trunk_elems)?);
            blk_c1_out.push(alloc_work(trunk_elems)?);
            blk_c2_pre.push(alloc_work(trunk_elems)?);
        }
        let pol_c_pre = alloc_work(head_elems)?;
        let pol_c_out = alloc_work(head_elems)?;
        let logits = alloc_work(n * 81)?;
        let val_c_pre = alloc_work(head_elems)?;
        let val_c_out = alloc_work(head_elems)?;
        let val_h = alloc_work(n * 64)?;
        let val_out = alloc_work(n)?;

        let d_logits = alloc_work(n * 81)?;
        let d_val_pre = alloc_work(n)?;
        let d_val_h = alloc_work(n * 64)?;
        let d_pol_flat = alloc_work(head_elems)?;
        let d_val_flat = alloc_work(head_elems)?;
        let d_head_pre = alloc_work(head_elems)?;
        let d_trunk_a = alloc_work(trunk_elems)?;
        let d_trunk_b = alloc_work(trunk_elems)?;
        let d_trunk_c = alloc_work(trunk_elems)?;

        let split_m: u32 = if n >= 32 { 16 } else { 1 };
        let max_conv_w_plus_b = (c * c * 9 + c).max(4 * c * 9 + c).max(8 * c + 8);
        let partial_dw = alloc_work((split_m as usize) * max_conv_w_plus_b)?;

        // Winograd F(2x2, 3x3) FP32 scratch buffers shared across all C->C residual 3x3 convs.
        let wino_t = n * 25;
        let split_t: u32 = if n >= 64 {
            8
        } else if n >= 16 {
            4
        } else {
            1
        };
        let wino_u = alloc_work(16 * c * c)?;
        let wino_v = alloc_work(16 * wino_t * c)?;
        let wino_m = alloc_work(16 * wino_t * c)?;
        let wino_du = alloc_work((split_t as usize) * 16 * c * c)?;

        let bwd_w_dst = if split_m > 1 {
            &work_bufs[partial_dw]
        } else {
            &grads_buf
        };

        let max_sets = (40 + 36 * b_cnt) as u32;
        let pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: max_sets * TRAIN_DESC_BINDINGS,
        }];
        let desc_pool = device
            .create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo {
                    max_sets,
                    pool_size_count: 1,
                    p_pool_sizes: pool_sizes.as_ptr(),
                    ..Default::default()
                },
                None,
            )
            .map_err(|e| format!("vkCreateDescriptorPool(train) failed: {e:?}"))?;
        let dsl_vec = vec![pipes.dsl; max_sets as usize];
        let desc_sets = device
            .allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo {
                descriptor_pool: desc_pool,
                descriptor_set_count: max_sets,
                p_set_layouts: dsl_vec.as_ptr(),
                ..Default::default()
            })
            .map_err(|e| format!("vkAllocateDescriptorSets(train) failed: {e:?}"))?;

        let mut next_set = 0usize;
        let mut ops: Vec<StepOp> = Vec::with_capacity(max_sets as usize);
        let dummy = &params_buf;

        let mut push_op =
            |pipe: PipeKind, bufs: &[&GpuBuffer], push_slice: &[u32], gx: u32, gy: u32| -> usize {
                let set = desc_sets[next_set];
                next_set += 1;
                for b in 0..TRAIN_DESC_BINDINGS as usize {
                    let buf = if b < bufs.len() { bufs[b] } else { dummy };
                    write_desc(&device, set, b as u32, buf.buffer, buf.size);
                }
                let mut push = [0u32; 16];
                push[..push_slice.len()].copy_from_slice(push_slice);
                let idx = ops.len();
                // BwdIn immediately following its paired BwdW reads the same inputs and
                // writes disjoint buffers (grads_buf vs activation grad), so it can overlap.
                let barrier_before = match ops.last().map(|o| o.pipe) {
                    Some(PipeKind::ConvBwdIn) if matches!(pipe, PipeKind::ConvBwdW) => false,
                    Some(PipeKind::LinearBwdW) if matches!(pipe, PipeKind::LinearBwdIn) => false,
                    Some(PipeKind::WinoFilter) if matches!(pipe, PipeKind::WinoIn) => false,
                    Some(PipeKind::WinoOut) if matches!(pipe, PipeKind::WinoIn) => false,
                    Some(PipeKind::WinoDy) if matches!(pipe, PipeKind::BiasBwd) => false,
                    _ => true,
                };
                let gz = match pipe {
                    PipeKind::ConvBwdW if push_slice.len() >= 7 => push_slice[6].max(1),
                    PipeKind::WinoGemm => 16,
                    PipeKind::WinoGemmW => 16 * split_t,
                    _ => 1,
                };
                ops.push(StepOp {
                    pipe,
                    desc_set: set,
                    push,
                    push_bytes: push_slice.len() * 4,
                    gx,
                    gy,
                    gz,
                    barrier_before,
                });
                idx
            };

        let m_tiles = ((n * 81) as u32).div_ceil(64);
        let c_tiles = (c as u32).div_ceil(64);
        let h_tiles = 8u32.div_ceil(64);

        // ==================== FORWARD ====================
        // conv_in: x_in -> conv_in_pre
        push_op(
            PipeKind::ConvFwd,
            &[&x_in, &params_buf, &work_bufs[conv_in_pre]],
            &[
                n as u32,
                4,
                c as u32,
                3,
                layout.conv_in.w_off,
                layout.conv_in.b_off,
            ],
            m_tiles,
            c_tiles,
        );
        // bn_in + ReLU: conv_in_pre -> trunk[0]
        push_op(
            PipeKind::BnFwd,
            &[
                &work_bufs[conv_in_pre],
                &work_bufs[conv_in_pre],
                &params_buf,
                &running_buf,
                &save_stats_buf,
                &work_bufs[trunk[0]],
            ],
            &[
                n as u32,
                c as u32,
                0,
                1,
                layout.bn_in.gamma_off,
                layout.bn_in.beta_off,
                layout.bn_in.rm_off,
                layout.bn_in.rv_off,
                layout.bn_in.stats_off,
                BN_EPS.to_bits(),
                BN_MOMENTUM.to_bits(),
            ],
            c as u32,
            1,
        );

        // Residual blocks (Winograd F(2x2, 3x3) FP32)
        let wino_t_tiles = (wino_t as u32).div_ceil(64);
        let wino_xform_g = ((wino_t * c) as u32).div_ceil(64);
        let wino_filt_g = ((c * c) as u32).div_ceil(64);
        for i in 0..b_cnt {
            let bo = layout.res_blocks[i];
            // conv1 forward via Winograd
            push_op(
                PipeKind::WinoFilter,
                &[&params_buf, &work_bufs[wino_u]],
                &[c as u32, c as u32, bo.conv1.w_off, 0],
                wino_filt_g,
                1,
            );
            push_op(
                PipeKind::WinoIn,
                &[&work_bufs[trunk[i]], &work_bufs[wino_v]],
                &[n as u32, c as u32],
                wino_xform_g,
                1,
            );
            push_op(
                PipeKind::WinoGemm,
                &[&work_bufs[wino_v], &work_bufs[wino_u], &work_bufs[wino_m]],
                &[wino_t as u32, c as u32, c as u32],
                wino_t_tiles,
                c_tiles,
            );
            push_op(
                PipeKind::WinoOut,
                &[&work_bufs[wino_m], &params_buf, &work_bufs[blk_c1_pre[i]]],
                &[n as u32, c as u32, bo.conv1.b_off, 0],
                wino_xform_g,
                1,
            );
            push_op(
                PipeKind::BnFwd,
                &[
                    &work_bufs[blk_c1_pre[i]],
                    &work_bufs[blk_c1_pre[i]],
                    &params_buf,
                    &running_buf,
                    &save_stats_buf,
                    &work_bufs[blk_c1_out[i]],
                ],
                &[
                    n as u32,
                    c as u32,
                    0,
                    1,
                    bo.bn1.gamma_off,
                    bo.bn1.beta_off,
                    bo.bn1.rm_off,
                    bo.bn1.rv_off,
                    bo.bn1.stats_off,
                    BN_EPS.to_bits(),
                    BN_MOMENTUM.to_bits(),
                ],
                c as u32,
                1,
            );
            // conv2 forward via Winograd
            push_op(
                PipeKind::WinoFilter,
                &[&params_buf, &work_bufs[wino_u]],
                &[c as u32, c as u32, bo.conv2.w_off, 0],
                wino_filt_g,
                1,
            );
            push_op(
                PipeKind::WinoIn,
                &[&work_bufs[blk_c1_out[i]], &work_bufs[wino_v]],
                &[n as u32, c as u32],
                wino_xform_g,
                1,
            );
            push_op(
                PipeKind::WinoGemm,
                &[&work_bufs[wino_v], &work_bufs[wino_u], &work_bufs[wino_m]],
                &[wino_t as u32, c as u32, c as u32],
                wino_t_tiles,
                c_tiles,
            );
            push_op(
                PipeKind::WinoOut,
                &[&work_bufs[wino_m], &params_buf, &work_bufs[blk_c2_pre[i]]],
                &[n as u32, c as u32, bo.conv2.b_off, 0],
                wino_xform_g,
                1,
            );
            push_op(
                PipeKind::BnFwd,
                &[
                    &work_bufs[blk_c2_pre[i]],
                    &work_bufs[trunk[i]], // residual skip
                    &params_buf,
                    &running_buf,
                    &save_stats_buf,
                    &work_bufs[trunk[i + 1]],
                ],
                &[
                    n as u32,
                    c as u32,
                    1,
                    1,
                    bo.bn2.gamma_off,
                    bo.bn2.beta_off,
                    bo.bn2.rm_off,
                    bo.bn2.rv_off,
                    bo.bn2.stats_off,
                    BN_EPS.to_bits(),
                    BN_MOMENTUM.to_bits(),
                ],
                c as u32,
                1,
            );
        }

        // Policy head
        push_op(
            PipeKind::ConvFwd,
            &[&work_bufs[trunk[b_cnt]], &params_buf, &work_bufs[pol_c_pre]],
            &[
                n as u32,
                c as u32,
                8,
                1,
                layout.pol_conv.w_off,
                layout.pol_conv.b_off,
            ],
            m_tiles,
            h_tiles,
        );
        push_op(
            PipeKind::BnFwd,
            &[
                &work_bufs[pol_c_pre],
                &work_bufs[pol_c_pre],
                &params_buf,
                &running_buf,
                &save_stats_buf,
                &work_bufs[pol_c_out],
            ],
            &[
                n as u32,
                8,
                0,
                1,
                layout.pol_bn.gamma_off,
                layout.pol_bn.beta_off,
                layout.pol_bn.rm_off,
                layout.pol_bn.rv_off,
                layout.pol_bn.stats_off,
                BN_EPS.to_bits(),
                BN_MOMENTUM.to_bits(),
            ],
            8,
            1,
        );
        push_op(
            PipeKind::LinearFwd,
            &[&work_bufs[pol_c_out], &params_buf, &work_bufs[logits]],
            &[
                n as u32,
                648,
                81,
                0,
                layout.pol_fc.w_off,
                layout.pol_fc.b_off,
            ],
            ((n * 81) as u32).div_ceil(64),
            1,
        );

        // Value head
        push_op(
            PipeKind::ConvFwd,
            &[&work_bufs[trunk[b_cnt]], &params_buf, &work_bufs[val_c_pre]],
            &[
                n as u32,
                c as u32,
                8,
                1,
                layout.val_conv.w_off,
                layout.val_conv.b_off,
            ],
            m_tiles,
            h_tiles,
        );
        push_op(
            PipeKind::BnFwd,
            &[
                &work_bufs[val_c_pre],
                &work_bufs[val_c_pre],
                &params_buf,
                &running_buf,
                &save_stats_buf,
                &work_bufs[val_c_out],
            ],
            &[
                n as u32,
                8,
                0,
                1,
                layout.val_bn.gamma_off,
                layout.val_bn.beta_off,
                layout.val_bn.rm_off,
                layout.val_bn.rv_off,
                layout.val_bn.stats_off,
                BN_EPS.to_bits(),
                BN_MOMENTUM.to_bits(),
            ],
            8,
            1,
        );
        push_op(
            PipeKind::LinearFwd,
            &[&work_bufs[val_c_out], &params_buf, &work_bufs[val_h]],
            &[
                n as u32,
                648,
                64,
                1,
                layout.val_fc1.w_off,
                layout.val_fc1.b_off,
            ],
            ((n * 64) as u32).div_ceil(64),
            1,
        );
        push_op(
            PipeKind::LinearFwd,
            &[&work_bufs[val_h], &params_buf, &work_bufs[val_out]],
            &[
                n as u32,
                64,
                1,
                2,
                layout.val_fc2.w_off,
                layout.val_fc2.b_off,
            ],
            (n as u32).div_ceil(64),
            1,
        );

        // ==================== LOSS ====================
        let loss_op_idx = push_op(
            PipeKind::LossBwd,
            &[
                &work_bufs[logits],
                &target_p,
                &mask_bias,
                &work_bufs[val_out],
                &target_z,
                &work_bufs[d_logits],
                &work_bufs[d_val_pre],
                &loss_out,
            ],
            &[n as u32, 1],
            (n as u32).div_ceil(64),
            1,
        );

        // ==================== BACKWARD: HEADS ====================
        // val_fc2 bwd_w & bwd_in (with prev_relu on val_h)
        push_op(
            PipeKind::LinearBwdW,
            &[&work_bufs[val_h], &work_bufs[d_val_pre], &grads_buf],
            &[n as u32, 64, 1, layout.val_fc2.w_off, layout.val_fc2.b_off],
            64u32.div_ceil(64),
            1,
        );
        push_op(
            PipeKind::LinearBwdIn,
            &[
                &work_bufs[d_val_pre],
                &params_buf,
                &work_bufs[val_h],
                &work_bufs[d_val_h],
            ],
            &[n as u32, 64, 1, 1, layout.val_fc2.w_off],
            ((n * 64) as u32).div_ceil(64),
            1,
        );
        // val_fc1 bwd_w & bwd_in
        push_op(
            PipeKind::LinearBwdW,
            &[&work_bufs[val_c_out], &work_bufs[d_val_h], &grads_buf],
            &[
                n as u32,
                648,
                64,
                layout.val_fc1.w_off,
                layout.val_fc1.b_off,
            ],
            (64 * 648u32).div_ceil(64),
            1,
        );
        push_op(
            PipeKind::LinearBwdIn,
            &[
                &work_bufs[d_val_h],
                &params_buf,
                &work_bufs[val_c_out],
                &work_bufs[d_val_flat],
            ],
            &[n as u32, 648, 64, 0, layout.val_fc1.w_off],
            ((n * 648) as u32).div_ceil(64),
            1,
        );
        // val_bn bwd (applies ReLU mask using val_c_out)
        push_op(
            PipeKind::BnBwd,
            &[
                &work_bufs[d_val_flat],
                &work_bufs[val_c_out],
                &work_bufs[val_c_pre],
                &params_buf,
                &save_stats_buf,
                &work_bufs[d_head_pre],
                &grads_buf,
            ],
            &[
                n as u32,
                8,
                1,
                0,
                layout.val_bn.gamma_off,
                layout.val_bn.beta_off,
                layout.val_bn.stats_off,
            ],
            8,
            1,
        );
        // val_conv bwd_in & bwd_w -> writes d_trunk_a (accumulate = 0)
        push_op(
            PipeKind::ConvBwdIn,
            &[&work_bufs[d_head_pre], &params_buf, &work_bufs[d_trunk_a]],
            &[n as u32, c as u32, 8, 1, layout.val_conv.w_off, 0],
            m_tiles,
            c_tiles,
        );
        push_op(
            PipeKind::ConvBwdW,
            &[&work_bufs[trunk[b_cnt]], &work_bufs[d_head_pre], bwd_w_dst],
            &[
                n as u32,
                c as u32,
                8,
                1,
                layout.val_conv.w_off,
                layout.val_conv.b_off,
                split_m,
            ],
            (c as u32).div_ceil(64),
            8u32.div_ceil(64),
        );
        if split_m > 1 {
            push_op(
                PipeKind::ConvBwdWReduce,
                &[&work_bufs[partial_dw], &grads_buf],
                &[
                    (8 * c) as u32,
                    8,
                    layout.val_conv.w_off,
                    layout.val_conv.b_off,
                    split_m,
                ],
                ((8 * c + 8) as u32).div_ceil(256),
                1,
            );
        }

        // pol_fc bwd_w & bwd_in
        push_op(
            PipeKind::LinearBwdW,
            &[&work_bufs[pol_c_out], &work_bufs[d_logits], &grads_buf],
            &[n as u32, 648, 81, layout.pol_fc.w_off, layout.pol_fc.b_off],
            (81 * 648u32).div_ceil(64),
            1,
        );
        push_op(
            PipeKind::LinearBwdIn,
            &[
                &work_bufs[d_logits],
                &params_buf,
                &work_bufs[pol_c_out],
                &work_bufs[d_pol_flat],
            ],
            &[n as u32, 648, 81, 0, layout.pol_fc.w_off],
            ((n * 648) as u32).div_ceil(64),
            1,
        );
        // pol_bn bwd
        push_op(
            PipeKind::BnBwd,
            &[
                &work_bufs[d_pol_flat],
                &work_bufs[pol_c_out],
                &work_bufs[pol_c_pre],
                &params_buf,
                &save_stats_buf,
                &work_bufs[d_head_pre],
                &grads_buf,
            ],
            &[
                n as u32,
                8,
                1,
                0,
                layout.pol_bn.gamma_off,
                layout.pol_bn.beta_off,
                layout.pol_bn.stats_off,
            ],
            8,
            1,
        );
        // pol_conv bwd_in & bwd_w -> accumulates into d_trunk_a (accumulate = 1)
        push_op(
            PipeKind::ConvBwdIn,
            &[&work_bufs[d_head_pre], &params_buf, &work_bufs[d_trunk_a]],
            &[n as u32, c as u32, 8, 1, layout.pol_conv.w_off, 1],
            m_tiles,
            c_tiles,
        );
        push_op(
            PipeKind::ConvBwdW,
            &[&work_bufs[trunk[b_cnt]], &work_bufs[d_head_pre], bwd_w_dst],
            &[
                n as u32,
                c as u32,
                8,
                1,
                layout.pol_conv.w_off,
                layout.pol_conv.b_off,
                split_m,
            ],
            (c as u32).div_ceil(64),
            8u32.div_ceil(64),
        );
        if split_m > 1 {
            push_op(
                PipeKind::ConvBwdWReduce,
                &[&work_bufs[partial_dw], &grads_buf],
                &[
                    (8 * c) as u32,
                    8,
                    layout.pol_conv.w_off,
                    layout.pol_conv.b_off,
                    split_m,
                ],
                ((8 * c + 8) as u32).div_ceil(256),
                1,
            );
        }

        // ==================== BACKWARD: RESBLOCKS ====================
        for i in (0..b_cnt).rev() {
            let bo = layout.res_blocks[i];
            // bn2 bwd: masks d_trunk_a in-place (for skip), outputs d_trunk_b (for conv2)
            push_op(
                PipeKind::BnBwd,
                &[
                    &work_bufs[d_trunk_a],
                    &work_bufs[trunk[i + 1]],
                    &work_bufs[blk_c2_pre[i]],
                    &params_buf,
                    &save_stats_buf,
                    &work_bufs[d_trunk_b],
                    &grads_buf,
                ],
                &[
                    n as u32,
                    c as u32,
                    1,
                    1, // write_masked_dy = 1
                    bo.bn2.gamma_off,
                    bo.bn2.beta_off,
                    bo.bn2.stats_off,
                ],
                c as u32,
                1,
            );
            // conv2 backward via Winograd (d_trunk_b -> d_trunk_c, grads)
            push_op(
                PipeKind::WinoFilter,
                &[&params_buf, &work_bufs[wino_u]],
                &[c as u32, c as u32, bo.conv2.w_off, 1],
                wino_filt_g,
                1,
            );
            push_op(
                PipeKind::WinoIn,
                &[&work_bufs[d_trunk_b], &work_bufs[wino_v]],
                &[n as u32, c as u32],
                wino_xform_g,
                1,
            );
            push_op(
                PipeKind::WinoGemm,
                &[&work_bufs[wino_v], &work_bufs[wino_u], &work_bufs[wino_m]],
                &[wino_t as u32, c as u32, c as u32],
                wino_t_tiles,
                c_tiles,
            );
            push_op(
                PipeKind::WinoOut,
                &[&work_bufs[wino_m], &params_buf, &work_bufs[d_trunk_c]],
                &[n as u32, c as u32, 0, 1],
                wino_xform_g,
                1,
            );
            push_op(
                PipeKind::WinoIn,
                &[&work_bufs[blk_c1_out[i]], &work_bufs[wino_v]],
                &[n as u32, c as u32],
                wino_xform_g,
                1,
            );
            push_op(
                PipeKind::WinoDy,
                &[&work_bufs[d_trunk_b], &work_bufs[wino_m]],
                &[n as u32, c as u32],
                wino_xform_g,
                1,
            );
            push_op(
                PipeKind::BiasBwd,
                &[&work_bufs[d_trunk_b], &grads_buf],
                &[n as u32, c as u32, bo.conv2.b_off],
                c as u32,
                1,
            );
            push_op(
                PipeKind::WinoGemmW,
                &[&work_bufs[wino_m], &work_bufs[wino_v], &work_bufs[wino_du]],
                &[wino_t as u32, c as u32, c as u32, split_t],
                c_tiles,
                c_tiles,
            );
            push_op(
                PipeKind::WinoDwOut,
                &[&work_bufs[wino_du], &grads_buf],
                &[c as u32, c as u32, bo.conv2.w_off, split_t],
                wino_filt_g,
                1,
            );
            // bn1 bwd (d_trunk_c -> d_trunk_b)
            push_op(
                PipeKind::BnBwd,
                &[
                    &work_bufs[d_trunk_c],
                    &work_bufs[blk_c1_out[i]],
                    &work_bufs[blk_c1_pre[i]],
                    &params_buf,
                    &save_stats_buf,
                    &work_bufs[d_trunk_b],
                    &grads_buf,
                ],
                &[
                    n as u32,
                    c as u32,
                    1,
                    0,
                    bo.bn1.gamma_off,
                    bo.bn1.beta_off,
                    bo.bn1.stats_off,
                ],
                c as u32,
                1,
            );
            // conv1 backward via Winograd (accumulates into d_trunk_a which holds skip grad)
            push_op(
                PipeKind::WinoFilter,
                &[&params_buf, &work_bufs[wino_u]],
                &[c as u32, c as u32, bo.conv1.w_off, 1],
                wino_filt_g,
                1,
            );
            push_op(
                PipeKind::WinoIn,
                &[&work_bufs[d_trunk_b], &work_bufs[wino_v]],
                &[n as u32, c as u32],
                wino_xform_g,
                1,
            );
            push_op(
                PipeKind::WinoGemm,
                &[&work_bufs[wino_v], &work_bufs[wino_u], &work_bufs[wino_m]],
                &[wino_t as u32, c as u32, c as u32],
                wino_t_tiles,
                c_tiles,
            );
            push_op(
                PipeKind::WinoOut,
                &[&work_bufs[wino_m], &params_buf, &work_bufs[d_trunk_a]],
                &[n as u32, c as u32, 0, 2],
                wino_xform_g,
                1,
            );
            push_op(
                PipeKind::WinoIn,
                &[&work_bufs[trunk[i]], &work_bufs[wino_v]],
                &[n as u32, c as u32],
                wino_xform_g,
                1,
            );
            push_op(
                PipeKind::WinoDy,
                &[&work_bufs[d_trunk_b], &work_bufs[wino_m]],
                &[n as u32, c as u32],
                wino_xform_g,
                1,
            );
            push_op(
                PipeKind::BiasBwd,
                &[&work_bufs[d_trunk_b], &grads_buf],
                &[n as u32, c as u32, bo.conv1.b_off],
                c as u32,
                1,
            );
            push_op(
                PipeKind::WinoGemmW,
                &[&work_bufs[wino_m], &work_bufs[wino_v], &work_bufs[wino_du]],
                &[wino_t as u32, c as u32, c as u32, split_t],
                c_tiles,
                c_tiles,
            );
            push_op(
                PipeKind::WinoDwOut,
                &[&work_bufs[wino_du], &grads_buf],
                &[c as u32, c as u32, bo.conv1.w_off, split_t],
                wino_filt_g,
                1,
            );
        }

        // ==================== BACKWARD: INPUT STEM ====================
        push_op(
            PipeKind::BnBwd,
            &[
                &work_bufs[d_trunk_a],
                &work_bufs[trunk[0]],
                &work_bufs[conv_in_pre],
                &params_buf,
                &save_stats_buf,
                &work_bufs[d_trunk_b],
                &grads_buf,
            ],
            &[
                n as u32,
                c as u32,
                1,
                0,
                layout.bn_in.gamma_off,
                layout.bn_in.beta_off,
                layout.bn_in.stats_off,
            ],
            c as u32,
            1,
        );
        push_op(
            PipeKind::ConvBwdW,
            &[&x_in, &work_bufs[d_trunk_b], bwd_w_dst],
            &[
                n as u32,
                4,
                c as u32,
                3,
                layout.conv_in.w_off,
                layout.conv_in.b_off,
                split_m,
            ],
            (4u32 * 9).div_ceil(64),
            (c as u32).div_ceil(64),
        );
        if split_m > 1 {
            push_op(
                PipeKind::ConvBwdWReduce,
                &[&work_bufs[partial_dw], &grads_buf],
                &[
                    (c * 4 * 9) as u32,
                    c as u32,
                    layout.conv_in.w_off,
                    layout.conv_in.b_off,
                    split_m,
                ],
                ((c * 4 * 9 + c) as u32).div_ceil(256),
                1,
            );
        }

        // ==================== GRAD NORM + ADAMW ====================
        push_op(
            PipeKind::GradNorm,
            &[&grads_buf, &partial_norm_buf],
            &[layout.total_params as u32],
            NORM_WORKGROUPS,
            1,
        );
        let adamw_op_idx = push_op(
            PipeKind::AdamW,
            &[&params_buf, &grads_buf, &m_buf, &v_buf, &partial_norm_buf],
            &[
                layout.total_params as u32,
                NORM_WORKGROUPS,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            ],
            (layout.total_params as u32).div_ceil(256),
            1,
        );

        debug_assert!(next_set <= max_sets as usize);

        let query_pool = if profile_enabled {
            device
                .create_query_pool(
                    &vk::QueryPoolCreateInfo {
                        query_type: vk::QueryType::TIMESTAMP,
                        query_count: (ops.len() as u32) * 2,
                        ..Default::default()
                    },
                    None,
                )
                .ok()
        } else {
            None
        };

        Ok(Self {
            _entry: entry,
            instance,
            device,
            queue,
            queue_family,
            cmd_pool,
            cmd_buf,
            fence,
            query_pool,
            timestamp_period,
            profile_enabled,
            mem_props,
            device_name,
            layout,
            batch_size,
            step: 0,
            pipes,
            desc_pool,
            params_buf,
            grads_buf,
            m_buf,
            v_buf,
            running_buf,
            save_stats_buf,
            partial_norm_buf,
            x_in,
            target_p,
            mask_bias,
            target_z,
            loss_out,
            staging_x,
            staging_tp,
            staging_mb,
            staging_tz,
            staging_loss,
            work_bufs,
            ops,
            loss_op_idx,
            adamw_op_idx,
        })
    }
}

impl Drop for VulkanTrainer {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            for b in &self.work_bufs {
                destroy_buffer(&self.device, b);
            }
            for b in [
                &self.params_buf,
                &self.grads_buf,
                &self.m_buf,
                &self.v_buf,
                &self.running_buf,
                &self.save_stats_buf,
                &self.partial_norm_buf,
                &self.x_in,
                &self.target_p,
                &self.mask_bias,
                &self.target_z,
                &self.loss_out,
                &self.staging_x,
                &self.staging_tp,
                &self.staging_mb,
                &self.staging_tz,
                &self.staging_loss,
            ] {
                destroy_buffer(&self.device, b);
            }
            self.device.destroy_descriptor_pool(self.desc_pool, None);
            self.pipes.destroy(&self.device);
            if let Some(qp) = self.query_pool {
                self.device.destroy_query_pool(qp, None);
            }
            self.device.destroy_fence(self.fence, None);
            self.device.destroy_command_pool(self.cmd_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

impl TrainPipelines {
    fn get(&self, k: PipeKind) -> vk::Pipeline {
        match k {
            PipeKind::ConvFwd => self.conv_fwd,
            PipeKind::ConvBwdIn => self.conv_bwd_in,
            PipeKind::ConvBwdW => self.conv_bwd_w,
            PipeKind::ConvBwdWReduce => self.conv_bwd_w_reduce,
            PipeKind::WinoFilter => self.wino_filter,
            PipeKind::WinoIn => self.wino_in,
            PipeKind::WinoDy => self.wino_dy,
            PipeKind::WinoGemm => self.wino_gemm,
            PipeKind::WinoGemmW => self.wino_gemm_w,
            PipeKind::WinoOut => self.wino_out,
            PipeKind::WinoDwOut => self.wino_dw_out,
            PipeKind::BiasBwd => self.bias_bwd,
            PipeKind::BnFwd => self.bn_fwd,
            PipeKind::BnBwd => self.bn_bwd,
            PipeKind::LinearFwd => self.linear_fwd,
            PipeKind::LinearBwdIn => self.linear_bwd_in,
            PipeKind::LinearBwdW => self.linear_bwd_w,
            PipeKind::LossBwd => self.loss_bwd,
            PipeKind::GradNorm => self.grad_norm,
            PipeKind::AdamW => self.adamw,
        }
    }

    unsafe fn destroy(&self, device: &ash::Device) {
        for p in [
            self.conv_fwd,
            self.conv_bwd_in,
            self.conv_bwd_w,
            self.conv_bwd_w_reduce,
            self.wino_filter,
            self.wino_in,
            self.wino_dy,
            self.wino_gemm,
            self.wino_gemm_w,
            self.wino_out,
            self.wino_dw_out,
            self.bias_bwd,
            self.bn_fwd,
            self.bn_bwd,
            self.linear_fwd,
            self.linear_bwd_in,
            self.linear_bwd_w,
            self.loss_bwd,
            self.grad_norm,
            self.adamw,
        ] {
            if p != vk::Pipeline::null() {
                device.destroy_pipeline(p, None);
            }
        }
        device.destroy_pipeline_cache(self.cache, None);
        device.destroy_pipeline_layout(self.layout, None);
        device.destroy_descriptor_set_layout(self.dsl, None);
    }
}

unsafe fn build_train_pipelines(device: &ash::Device) -> Result<TrainPipelines, String> {
    let bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..TRAIN_DESC_BINDINGS)
        .map(|i| vk::DescriptorSetLayoutBinding {
            binding: i,
            descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: 1,
            stage_flags: vk::ShaderStageFlags::COMPUTE,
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
        .map_err(|e| format!("vkCreateDescriptorSetLayout(train) failed: {e:?}"))?;
    let push_range = vk::PushConstantRange {
        stage_flags: vk::ShaderStageFlags::COMPUTE,
        offset: 0,
        size: TRAIN_PUSH_SIZE,
    };
    let layout = device
        .create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo {
                set_layout_count: 1,
                p_set_layouts: &dsl,
                push_constant_range_count: 1,
                p_push_constant_ranges: &push_range,
                ..Default::default()
            },
            None,
        )
        .map_err(|e| format!("vkCreatePipelineLayout(train) failed: {e:?}"))?;
    let cache = device
        .create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)
        .map_err(|e| format!("vkCreatePipelineCache(train) failed: {e:?}"))?;

    let mk = |spv: &[u8]| create_train_pipeline(device, layout, cache, spv);
    Ok(TrainPipelines {
        dsl,
        layout,
        cache,
        conv_fwd: mk(SPV_CONV_FWD)?,
        conv_bwd_in: mk(SPV_CONV_BWD_IN)?,
        conv_bwd_w: mk(SPV_CONV_BWD_W)?,
        conv_bwd_w_reduce: mk(SPV_CONV_BWD_W_REDUCE)?,
        wino_filter: mk(SPV_WINO_FILTER)?,
        wino_in: mk(SPV_WINO_IN)?,
        wino_dy: mk(SPV_WINO_DY)?,
        wino_gemm: mk(SPV_WINO_GEMM)?,
        wino_gemm_w: mk(SPV_WINO_GEMM_W)?,
        wino_out: mk(SPV_WINO_OUT)?,
        wino_dw_out: mk(SPV_WINO_DW_OUT)?,
        bias_bwd: mk(SPV_BIAS_BWD)?,
        bn_fwd: mk(SPV_BN_FWD)?,
        bn_bwd: mk(SPV_BN_BWD)?,
        linear_fwd: mk(SPV_LINEAR_FWD)?,
        linear_bwd_in: mk(SPV_LINEAR_BWD_IN)?,
        linear_bwd_w: mk(SPV_LINEAR_BWD_W)?,
        loss_bwd: mk(SPV_LOSS_BWD)?,
        grad_norm: mk(SPV_GRAD_NORM)?,
        adamw: mk(SPV_ADAMW)?,
    })
}

unsafe fn create_train_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    cache: vk::PipelineCache,
    spv: &[u8],
) -> Result<vk::Pipeline, String> {
    if !spv.len().is_multiple_of(4) {
        return Err(String::from("SPIR-V length not a multiple of 4"));
    }
    let words: Vec<u32> = spv
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let module = device
        .create_shader_module(
            &vk::ShaderModuleCreateInfo {
                code_size: spv.len(),
                p_code: words.as_ptr(),
                ..Default::default()
            },
            None,
        )
        .map_err(|e| format!("vkCreateShaderModule(train) failed: {e:?}"))?;
    let entry = c"main";
    let info = vk::ComputePipelineCreateInfo {
        stage: vk::PipelineShaderStageCreateInfo {
            stage: vk::ShaderStageFlags::COMPUTE,
            module,
            p_name: entry.as_ptr(),
            ..Default::default()
        },
        layout,
        ..Default::default()
    };
    let res = device
        .create_compute_pipelines(cache, &[info], None)
        .map_err(|(_, e)| format!("vkCreateComputePipelines(train) failed: {e:?}"));
    device.destroy_shader_module(module, None);
    Ok(res?[0])
}

unsafe fn pick_compute_device(
    instance: &ash::Instance,
) -> Result<(vk::PhysicalDevice, u32, String), String> {
    let devices = instance
        .enumerate_physical_devices()
        .map_err(|e| format!("vkEnumeratePhysicalDevices failed: {e:?}"))?;
    let mut best: Option<(i32, vk::PhysicalDevice, u32, String)> = None;
    for phys in devices {
        let props = instance.get_physical_device_properties(phys);
        let qfams = instance.get_physical_device_queue_family_properties(phys);
        let Some(qf) = qfams
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
        else {
            continue;
        };
        let score = match props.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => 3,
            vk::PhysicalDeviceType::INTEGRATED_GPU => 2,
            vk::PhysicalDeviceType::VIRTUAL_GPU => 1,
            _ => 0,
        };
        let name = CStr::from_ptr(props.device_name.as_ptr())
            .to_string_lossy()
            .into_owned();
        if best.as_ref().is_none_or(|b| score > b.0) {
            best = Some((score, phys, qf as u32, name));
        }
    }
    best.map(|(_, p, q, n)| (p, q, n))
        .ok_or_else(|| String::from("no Vulkan compute physical device found"))
}

unsafe fn copy_f32_to_mapped(dst: &GpuBuffer, src: &[f32]) {
    let bytes: &[u8] = bytemuck::cast_slice(src);
    std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst.map_ptr, bytes.len());
}

unsafe fn cmd_copy_buf(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    src: &GpuBuffer,
    dst: &GpuBuffer,
    size: u64,
) {
    let region = vk::BufferCopy {
        src_offset: 0,
        dst_offset: 0,
        size,
    };
    device.cmd_copy_buffer(cmd, src.buffer, dst.buffer, &[region]);
}

unsafe fn cmd_mem_barrier(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    src_stage: vk::PipelineStageFlags,
    dst_stage: vk::PipelineStageFlags,
    src_access: vk::AccessFlags,
    dst_access: vk::AccessFlags,
) {
    let barrier = vk::MemoryBarrier {
        src_access_mask: src_access,
        dst_access_mask: dst_access,
        ..Default::default()
    };
    device.cmd_pipeline_barrier(
        cmd,
        src_stage,
        dst_stage,
        vk::DependencyFlags::empty(),
        &[barrier],
        &[],
        &[],
    );
}

unsafe fn download_f32_buf(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    src: &GpuBuffer,
    elems: usize,
    queue: vk::Queue,
    queue_family: u32,
) -> Result<Vec<f32>, String> {
    let byte_len = (elems * 4) as vk::DeviceSize;
    let staging = create_buffer(
        device,
        mem_props,
        byte_len,
        vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )?;
    let pool = device
        .create_command_pool(
            &vk::CommandPoolCreateInfo {
                queue_family_index: queue_family,
                ..Default::default()
            },
            None,
        )
        .map_err(|e| format!("vkCreateCommandPool(dl) failed: {e:?}"))?;
    let cmd = device
        .allocate_command_buffers(&vk::CommandBufferAllocateInfo {
            command_pool: pool,
            level: vk::CommandBufferLevel::PRIMARY,
            command_buffer_count: 1,
            ..Default::default()
        })
        .map_err(|e| format!("vkAllocateCommandBuffers(dl) failed: {e:?}"))?[0];
    let fence = device
        .create_fence(&vk::FenceCreateInfo::default(), None)
        .map_err(|e| format!("vkCreateFence(dl) failed: {e:?}"))?;

    device
        .begin_command_buffer(
            cmd,
            &vk::CommandBufferBeginInfo {
                flags: vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT,
                ..Default::default()
            },
        )
        .map_err(|e| format!("vkBeginCommandBuffer(dl) failed: {e:?}"))?;
    let region = vk::BufferCopy {
        src_offset: 0,
        dst_offset: 0,
        size: byte_len,
    };
    device.cmd_copy_buffer(cmd, src.buffer, staging.buffer, &[region]);
    device
        .end_command_buffer(cmd)
        .map_err(|e| format!("vkEndCommandBuffer(dl) failed: {e:?}"))?;
    let submit = vk::SubmitInfo {
        command_buffer_count: 1,
        p_command_buffers: &cmd,
        ..Default::default()
    };
    device
        .queue_submit(queue, &[submit], fence)
        .map_err(|e| format!("vkQueueSubmit(dl) failed: {e:?}"))?;
    device
        .wait_for_fences(&[fence], true, u64::MAX)
        .map_err(|e| format!("vkWaitForFences(dl) failed: {e:?}"))?;

    let ptr = device
        .map_memory(staging.memory, 0, byte_len, vk::MemoryMapFlags::empty())
        .map_err(|e| format!("vkMapMemory(dl) failed: {e:?}"))? as *const f32;
    let out = std::slice::from_raw_parts(ptr, elems).to_vec();
    device.unmap_memory(staging.memory);
    device.destroy_fence(fence, None);
    device.destroy_command_pool(pool, None);
    destroy_buffer(device, &staging);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn param_layout_pack_unpack_roundtrip() {
        let raw = RawAzNetWeights::new_random(16, 3, 0x12345);
        let layout = ParamLayout::new(16, 3);
        let (params, running) = layout.pack(&raw);
        let unpacked = layout.unpack(&params, &running);
        assert_eq!(unpacked.conv_in.weight, raw.conv_in.weight);
        assert_eq!(unpacked.bn_in.running_var, raw.bn_in.running_var);
        assert_eq!(
            unpacked.res_blocks[2].conv2.bias,
            raw.res_blocks[2].conv2.bias
        );
        assert_eq!(unpacked.pol_fc.weight, raw.pol_fc.weight);
        assert_eq!(unpacked.val_fc2.bias, raw.val_fc2.bias);
        // 128ch 5-block exact trainable parameter count (conv + BN gamma/beta + linear).
        let layout_128 = ParamLayout::new(128, 5);
        assert_eq!(layout_128.total_params, 1_579_658);
    }

    #[test]
    #[ignore = "requires a local Vulkan GPU; set SBA_TRAIN_PARITY_DIR for PyTorch parity"]
    fn vulkan_train_gpu_smoke_and_parity() {
        use crate::weights::load_unfolded;
        if let Ok(dir) = std::env::var("SBA_TRAIN_PARITY_DIR") {
            let dir = std::path::Path::new(&dir);
            let init_bytes = std::fs::read(dir.join("init.safetensors")).unwrap();
            let raw = load_unfolded(&init_bytes).unwrap();
            let batch_bytes = std::fs::read(dir.join("batch.safetensors")).unwrap();
            let st = safetensors::SafeTensors::deserialize(&batch_bytes).unwrap();
            let read_vec = |name: &str| -> Vec<f32> {
                st.tensor(name)
                    .unwrap()
                    .data()
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect()
            };
            let states = read_vec("states");
            let target_p = read_vec("target_p");
            let mask_bias = read_vec("mask_bias");
            let target_z = read_vec("target_z");
            let n = target_z.len();
            let mut trainer = VulkanTrainer::new(&raw, n).unwrap();
            let cfg = TrainStepConfig::default();
            let (lp1, lv1) = trainer
                .train_step(&states, &target_p, &mask_bias, &target_z, cfg)
                .unwrap();
            let (lp2, lv2) = trainer
                .train_step(&states, &target_p, &mask_bias, &target_z, cfg)
                .unwrap();
            let after = trainer.download_weights().unwrap();
            let out_blob = after.save_safetensors().unwrap();
            std::fs::write(dir.join("after_vk.safetensors"), out_blob).unwrap();
            std::fs::write(
                dir.join("losses_vk.txt"),
                format!("{lp1:.8} {lv1:.8}\n{lp2:.8} {lv2:.8}\n"),
            )
            .unwrap();
            return;
        }

        // Default local GPU smoke test: verify loss is finite and decreases on same batch.
        let raw = RawAzNetWeights::new_random(16, 2, 0x999);
        let n = 8usize;
        let states = vec![0.1f32; n * 324];
        let mut target_p = vec![0.0f32; n * 81];
        for i in 0..n {
            target_p[i * 81 + (i % 81)] = 1.0;
        }
        let mask_bias = vec![0.0f32; n * 81];
        let target_z = vec![1.0f32; n];
        let mut trainer = VulkanTrainer::new(&raw, n).unwrap();
        let cfg = TrainStepConfig::default();
        let (lp1, lv1) = trainer
            .train_step(&states, &target_p, &mask_bias, &target_z, cfg)
            .unwrap();
        let (lp2, lv2) = trainer
            .train_step(&states, &target_p, &mask_bias, &target_z, cfg)
            .unwrap();
        assert!(lp1.is_finite() && lv1.is_finite());
        assert!(
            lp2 + lv2 < lp1 + lv1,
            "expected loss to decrease: {lp1}+{lv1} -> {lp2}+{lv2}"
        );
    }
}
