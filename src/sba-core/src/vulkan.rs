// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! Native Vulkan compute inference for `AzNet` (opt-in `vulkan` feature).
//!
//! Design (docs/PROPOSAL.md):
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

use crate::weights::{load_folded, AzNetWeights, ConvWeights, LinearWeights};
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

const FAST_TILE_M_LARGE: u32 = 64;
const FAST_TILE_N_LARGE: u32 = 64;
const FAST_TILE_M_SMALL: u32 = 32;
const FAST_TILE_N_SMALL: u32 = 32;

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
    w_off: u32,
    b_off: u32,
}

struct PackedPlan {
    data: Vec<f32>,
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

    /// Pack torch linear [out][in] into GEMM [in][out] + aligned bias.
    fn linear_transposed(&mut self, lin: &LinearWeights) -> (u32, u32) {
        let (out_f, in_f) = (lin.out_features, lin.in_features);
        let mut w = vec![0.0f32; in_f * out_f];
        for o in 0..out_f {
            for k in 0..in_f {
                w[k * out_f + o] = lin.weight[o * in_f + k];
            }
        }
        let w_off = self.push_aligned(&w);
        let b_off = self.push_aligned(&lin.bias);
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
            });
            let (w2, b2) = p.conv(&block.conv2, conv_dim, conv_dim);
            ops.push(Op {
                kind: conv_kind(true, true),
                src: BufId::Act1,
                dst: BufId::act(spare_idx),
                res: BufId::act(res_idx),
                w_off: w2,
                b_off: b2,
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
        });

        let (fw, fb) = p.linear_transposed(&w.pol_fc);
        ops.push(Op {
            kind: OpKind::PolFc,
            src: BufId::PolHead,
            dst: BufId::Out,
            res: BufId::Out,
            w_off: fw,
            b_off: fb,
        });

        let w1_off = p.push_aligned(&transpose_linear(&w.val_fc1));
        let w2_off = p.push_raw(&w.val_fc2.weight);
        debug_assert_eq!(w2_off as usize, w1_off as usize + 648 * 64);
        let b1_off = p.push_aligned(&w.val_fc1.bias);
        let b2_off = p.push_raw(&w.val_fc2.bias);
        debug_assert_eq!(b2_off as usize, b1_off as usize + 64);
        ops.push(Op {
            kind: OpKind::ValFc,
            src: BufId::ValHead,
            dst: BufId::Out,
            res: BufId::Out,
            w_off: w1_off,
            b_off: b1_off,
        });

        Ok(Self {
            data: p.data,
            ops,
            channels,
            blocks: w.blocks,
        })
    }
}

fn transpose_linear(lin: &LinearWeights) -> Vec<f32> {
    let (out_f, in_f) = (lin.out_features, lin.in_features);
    let mut w = vec![0.0f32; in_f * out_f];
    for o in 0..out_f {
        for k in 0..in_f {
            w[k * out_f + o] = lin.weight[o * in_f + k];
        }
    }
    w
}

struct GpuBuffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size: vk::DeviceSize,
    coherent: bool,
}

struct RuntimeBuffers {
    input: GpuBuffer,
    packed: GpuBuffer,
    act: [GpuBuffer; 3],
    pol_head: GpuBuffer,
    val_head: GpuBuffer,
    out: GpuBuffer,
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
        ]
        .into_iter()
    }
}

struct RuntimeState {
    capacity: usize,
    bufs: RuntimeBuffers,
    staging_in: GpuBuffer,
    staging_out: GpuBuffer,
    desc_pool: vk::DescriptorPool,
    desc_sets: Vec<vk::DescriptorSet>,
}

struct Pipelines {
    dsl: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pack: vk::Pipeline,
    conv_generic: vk::Pipeline,
    fast_large: Option<vk::Pipeline>,
    fast_small: Option<vk::Pipeline>,
    head: vk::Pipeline,
    head_c128: Option<vk::Pipeline>,
    pol_fc: vk::Pipeline,
    val_fc: vk::Pipeline,
}

pub struct VulkanNet {
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
    queue: vk::Queue,
    cmd_pool: vk::CommandPool,
    cmd_buf: vk::CommandBuffer,
    fence: vk::Fence,
    query_pool: vk::QueryPool,
    query_count: u32,
    timestamp_period: f32,
    profile_enabled: bool,
    profile_ms: Vec<(String, f64)>,
    op_names: Vec<String>,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    weights_buf: GpuBuffer,
    plan: PackedPlan,
    pipelines: Pipelines,
    runtime: RuntimeState,
    device_name: String,
}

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

    /// Enable per-dispatch GPU timestamp capture (benchmark diagnostics).
    pub fn set_profile(&mut self, on: bool) {
        self.profile_enabled = on;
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

        let phys_devs = instance
            .enumerate_physical_devices()
            .map_err(|e| format!("vkEnumeratePhysicalDevices failed: {e:?}"))?;
        if phys_devs.is_empty() {
            return Err(String::from("no Vulkan physical devices"));
        }
        let mut chosen: Option<(vk::PhysicalDevice, u32, String, bool)> = None;
        for pd in phys_devs {
            let props = instance.get_physical_device_properties(pd);
            let qf = instance.get_physical_device_queue_family_properties(pd);
            let Some(qidx) = qf
                .iter()
                .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            else {
                continue;
            };
            let name = CStr::from_ptr(props.device_name.as_ptr())
                .to_string_lossy()
                .into_owned();
            let discrete = props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU;
            if chosen.as_ref().map(|c| !c.3 && discrete).unwrap_or(true) {
                chosen = Some((pd, qidx as u32, name, discrete));
            }
        }
        let (physical_device, queue_family, device_name, _) =
            chosen.ok_or_else(|| String::from("no Vulkan device with a compute queue"))?;
        let device_props = instance.get_physical_device_properties(physical_device);
        let timestamp_period = device_props.limits.timestamp_period;

        let priority = [1.0f32];
        let qci = vk::DeviceQueueCreateInfo {
            queue_family_index: queue_family,
            queue_count: 1,
            p_queue_priorities: priority.as_ptr(),
            ..Default::default()
        };
        let dci = vk::DeviceCreateInfo {
            queue_create_info_count: 1,
            p_queue_create_infos: &qci,
            ..Default::default()
        };
        let device = instance
            .create_device(physical_device, &dci, None)
            .map_err(|e| format!("vkCreateDevice failed: {e:?}"))?;
        let queue = device.get_device_queue(queue_family, 0);
        let mem_props = instance.get_physical_device_memory_properties(physical_device);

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
        let query_count = plan.ops.len() as u32 + 1;
        let query_pool = device
            .create_query_pool(
                &vk::QueryPoolCreateInfo {
                    query_type: vk::QueryType::TIMESTAMP,
                    query_count,
                    ..Default::default()
                },
                None,
            )
            .map_err(|e| format!("vkCreateQueryPool failed: {e:?}"))?;

        // Descriptor set layout: 0 src, 1 dst, 2 residual, 3 weights.
        let bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..4u32)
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

        let fast = plan.channels == 128;
        let pack = create_pipeline(&device, layout, PACK_SPV)?;
        let conv_generic = create_pipeline(&device, layout, CONV_GENERIC_SPV)?;
        let (fast_large, fast_small) = if fast {
            (
                Some(create_pipeline(&device, layout, CONV_FAST_LARGE_SPV)?),
                Some(create_pipeline(&device, layout, CONV_FAST_SMALL_SPV)?),
            )
        } else {
            (None, None)
        };
        let head = create_pipeline(&device, layout, HEAD_SPV)?;
        let head_c128 = if fast {
            Some(create_pipeline(&device, layout, HEAD_C128_SPV)?)
        } else {
            None
        };
        let pol_fc = create_pipeline(&device, layout, POL_FC_SPV)?;
        let val_fc = create_pipeline(&device, layout, VAL_FC_SPV)?;
        let pipelines = Pipelines {
            dsl,
            layout,
            pack,
            conv_generic,
            fast_large,
            fast_small,
            head,
            head_c128,
            pol_fc,
            val_fc,
        };

        let weights_buf = create_buffer(
            &device,
            &mem_props,
            (plan.data.len() * 4).max(16) as vk::DeviceSize,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        upload_weights(
            &device,
            &mem_props,
            &plan,
            &weights_buf,
            queue,
            queue_family,
        )?;

        let init_cap = if fast { 256 } else { 64 };
        let runtime = build_runtime(
            &device,
            &mem_props,
            &plan,
            pipelines.dsl,
            weights_buf.buffer,
            init_cap,
        )?;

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

        Ok(Self {
            _entry: entry,
            instance,
            device,
            queue,
            cmd_pool,
            cmd_buf,
            fence,
            query_pool,
            query_count,
            timestamp_period,
            profile_enabled: false,
            profile_ms: Vec::new(),
            op_names,
            mem_props,
            weights_buf,
            plan,
            pipelines,
            runtime,
            device_name,
        })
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
        if n > self.runtime.capacity {
            self.grow(n)?;
        }
        let in_len = n * 324;
        unsafe {
            let ptr = self
                .device
                .map_memory(
                    self.runtime.staging_in.memory,
                    0,
                    (self.runtime.staging_in.size) as vk::DeviceSize,
                    vk::MemoryMapFlags::empty(),
                )
                .map_err(|e| format!("vkMapMemory(input) failed: {e:?}"))?
                as *mut f32;
            let dst =
                std::slice::from_raw_parts_mut(ptr, self.runtime.staging_in.size as usize / 4);
            fill(&mut dst[..in_len]);
            self.device.unmap_memory(self.runtime.staging_in.memory);
        }
        self.record_and_submit(n)?;
        let total_out = n * 82;
        let mut logits = vec![0.0f32; n * 81];
        let mut values = vec![0.0f32; n];
        unsafe {
            let ptr = self
                .device
                .map_memory(
                    self.runtime.staging_out.memory,
                    0,
                    self.runtime.staging_out.size,
                    vk::MemoryMapFlags::empty(),
                )
                .map_err(|e| format!("vkMapMemory(output) failed: {e:?}"))?
                as *const f32;
            let src = std::slice::from_raw_parts(ptr, self.runtime.staging_out.size as usize / 4);
            logits.copy_from_slice(&src[..n * 81]);
            values.copy_from_slice(&src[n * 81..total_out]);
            self.device.unmap_memory(self.runtime.staging_out.memory);
        }
        Ok((logits, values))
    }

    fn grow(&mut self, n: usize) -> Result<(), String> {
        let new_cap = n.next_power_of_two().max(64);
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
                self.pipelines.dsl,
                self.weights_buf.buffer,
                new_cap,
            )?
        };
        let old = std::mem::replace(&mut self.runtime, new_rt);
        unsafe { destroy_runtime(&self.device, &old) };
        Ok(())
    }

    fn record_and_submit(&mut self, n: usize) -> Result<(), String> {
        let cmd = self.cmd_buf;
        let total_m = (n * 81) as u32;
        let out_offset = total_m;
        unsafe {
            self.device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("vkResetCommandBuffer failed: {e:?}"))?;
            self.device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo {
                        flags: vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT,
                        ..Default::default()
                    },
                )
                .map_err(|e| format!("vkBeginCommandBuffer failed: {e:?}"))?;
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
                self.runtime.staging_in.buffer,
                self.runtime.bufs.input.buffer,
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

            if self.profile_enabled {
                self.device
                    .cmd_reset_query_pool(cmd, self.query_pool, 0, self.query_count);
                self.device.cmd_write_timestamp(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    self.query_pool,
                    0,
                );
            }
            for (idx, op) in self.plan.ops.iter().enumerate() {
                let (pipeline, gx, gy, pc) = match op.kind {
                    OpKind::Pack => (
                        self.pipelines.pack,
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
                    } => (
                        self.pipelines.conv_generic,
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
                    ),
                    OpKind::ConvFast { relu, residual } => {
                        let (tile_m, tile_n, op_pipeline) = self.choose_fast_variant(n)?;
                        (
                            op_pipeline,
                            ceil_div(total_m, tile_m),
                            ceil_div(128, tile_n),
                            [
                                op.w_off,
                                op.b_off,
                                total_m,
                                (relu as u32) | ((residual as u32) << 1),
                                0,
                                0,
                                0,
                                0,
                            ],
                        )
                    }
                    OpKind::Head { cin_pad } => {
                        if let Some(hp) = self.pipelines.head_c128 {
                            (
                                hp,
                                n as u32,
                                1,
                                [op.w_off, op.b_off, n as u32, cin_pad, 0, 0, 0, 0],
                            )
                        } else {
                            (
                                self.pipelines.head,
                                ceil_div(total_m * 8, 64),
                                1,
                                [op.w_off, op.b_off, n as u32, cin_pad, 0, 0, 0, 0],
                            )
                        }
                    }
                    OpKind::PolFc => (
                        self.pipelines.pol_fc,
                        ceil_div(total_m, 64),
                        1,
                        [op.w_off, op.b_off, n as u32, 0, 0, 0, 0, 0],
                    ),
                    OpKind::ValFc => (
                        self.pipelines.val_fc,
                        n as u32,
                        1,
                        [op.w_off, op.b_off, n as u32, out_offset, 0, 0, 0, 0],
                    ),
                };
                self.device
                    .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                self.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipelines.layout,
                    0,
                    &[self.runtime.desc_sets[idx]],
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
                if self.profile_enabled {
                    self.device.cmd_write_timestamp(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        self.query_pool,
                        idx as u32 + 1,
                    );
                }
            }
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
                self.runtime.bufs.out.buffer,
                self.runtime.staging_out.buffer,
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
            self.device
                .end_command_buffer(cmd)
                .map_err(|e| format!("vkEndCommandBuffer failed: {e:?}"))?;
            let submit = vk::SubmitInfo {
                command_buffer_count: 1,
                p_command_buffers: &cmd,
                ..Default::default()
            };
            self.device
                .queue_submit(self.queue, &[submit], self.fence)
                .map_err(|e| format!("vkQueueSubmit failed: {e:?}"))?;
            self.device
                .wait_for_fences(&[self.fence], true, u64::MAX)
                .map_err(|e| format!("vkWaitForFences failed: {e:?}"))?;
            self.device
                .reset_fences(&[self.fence])
                .map_err(|e| format!("vkResetFences failed: {e:?}"))?;
            if self.profile_enabled {
                let mut raw = vec![0u64; self.query_count as usize];
                self.device
                    .get_query_pool_results(
                        self.query_pool,
                        0,
                        &mut raw,
                        vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                    )
                    .map_err(|e| format!("get_query_pool_results failed: {e:?}"))?;
                self.profile_ms.clear();
                for i in 0..self.op_names.len() {
                    let dt = raw[i + 1].saturating_sub(raw[i]) as f64
                        * self.timestamp_period as f64
                        / 1.0e6;
                    self.profile_ms.push((self.op_names[i].clone(), dt));
                }
            }
        }
        Ok(())
    }

    fn choose_fast_variant(&self, n: usize) -> Result<(u32, u32, vk::Pipeline), String> {
        let (large, small) = match (&self.pipelines.fast_large, &self.pipelines.fast_small) {
            (Some(a), Some(b)) => (a, b),
            _ => return Err(String::from("vulkan: channels=128 pipelines not built")),
        };
        let small_tile = n <= 16;
        if small_tile {
            Ok((FAST_TILE_M_SMALL, FAST_TILE_N_SMALL, *small))
        } else {
            Ok((FAST_TILE_M_LARGE, FAST_TILE_N_LARGE, *large))
        }
    }
}

impl Drop for VulkanNet {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            destroy_runtime(&self.device, &self.runtime);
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
            ]
            .into_iter()
            .flatten()
            {
                self.device.destroy_pipeline(pipe, None);
            }
            self.device.destroy_pipeline_layout(p.layout, None);
            self.device.destroy_descriptor_set_layout(p.dsl, None);
            destroy_buffer(&self.device, &self.weights_buf);
            self.device.destroy_command_pool(self.cmd_pool, None);
            self.device.destroy_query_pool(self.query_pool, None);
            self.device.destroy_fence(self.fence, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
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
        device.free_memory(b.memory, None);
    }
}

unsafe fn create_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    spv: &[u8],
) -> Result<vk::Pipeline, String> {
    let words: Vec<u32> = spv
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let smci = vk::ShaderModuleCreateInfo {
        code_size: spv.len(),
        p_code: words.as_ptr(),
        ..Default::default()
    };
    let module = device
        .create_shader_module(&smci, None)
        .map_err(|e| format!("vkCreateShaderModule failed: {e:?}"))?;
    let stage = vk::PipelineShaderStageCreateInfo {
        stage: vk::ShaderStageFlags::COMPUTE,
        module,
        p_name: c"main".as_ptr(),
        ..Default::default()
    };
    let cpci = vk::ComputePipelineCreateInfo {
        stage,
        layout,
        ..Default::default()
    };
    let res = device.create_compute_pipelines(vk::PipelineCache::null(), &[cpci], None);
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
    let mem_type = find_memory_type(mem_props, req.memory_type_bits, required)?;
    let memory = unsafe {
        device
            .allocate_memory(
                &vk::MemoryAllocateInfo {
                    allocation_size: req.size,
                    memory_type_index: mem_type,
                    ..Default::default()
                },
                None,
            )
            .map_err(|e| format!("vkAllocateMemory failed: {e:?}"))?
    };
    unsafe {
        device
            .bind_buffer_memory(buf, memory, 0)
            .map_err(|e| format!("vkBindBufferMemory failed: {e:?}"))?;
    }
    let coherent = mem_props.memory_types[mem_type as usize]
        .property_flags
        .contains(vk::MemoryPropertyFlags::HOST_COHERENT);
    Ok(GpuBuffer {
        buffer: buf,
        memory,
        size: req.size,
        coherent,
    })
}

unsafe fn upload_weights(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    plan: &PackedPlan,
    dst: &GpuBuffer,
    queue: vk::Queue,
    queue_family: u32,
) -> Result<(), String> {
    let bytes = bytemuck::cast_slice(&plan.data);
    let staging = create_buffer(
        device,
        mem_props,
        bytes.len() as vk::DeviceSize,
        vk::BufferUsageFlags::TRANSFER_SRC,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )?;
    {
        let ptr = device
            .map_memory(staging.memory, 0, staging.size, vk::MemoryMapFlags::empty())
            .map_err(|e| format!("vkMapMemory(weights) failed: {e:?}"))?
            as *mut u8;
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len());
        device.unmap_memory(staging.memory);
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
    let result = (|| -> Result<(), String> {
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
            staging.buffer,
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
        device
            .wait_for_fences(&[fence], true, u64::MAX)
            .map_err(|e| format!("weight upload wait failed: {e:?}"))?;
        Ok(())
    })();
    device.destroy_fence(fence, None);
    device.destroy_command_pool(pool, None);
    destroy_buffer(device, &staging);
    result
}

unsafe fn build_runtime(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    plan: &PackedPlan,
    dsl: vk::DescriptorSetLayout,
    weights_buf: vk::Buffer,
    capacity: usize,
) -> Result<RuntimeState, String> {
    let cap = capacity as vk::DeviceSize;
    let cpad = plan.channels.div_ceil(4) * 4;
    let dev_usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::TRANSFER_SRC;
    let mk_dev = |floats: usize| -> Result<GpuBuffer, String> {
        create_buffer(
            device,
            mem_props,
            (floats as vk::DeviceSize) * 4,
            dev_usage,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )
    };
    let mk_host = |floats: usize, usage: vk::BufferUsageFlags| -> Result<GpuBuffer, String> {
        let b = create_buffer(
            device,
            mem_props,
            (floats as vk::DeviceSize) * 4,
            usage,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        if !b.coherent {
            return Err(String::from("host staging buffer is not HOST_COHERENT"));
        }
        Ok(b)
    };
    let act_floats = (cap as usize) * 81 * cpad;
    let bufs = RuntimeBuffers {
        input: mk_dev(cap as usize * 324)?,
        packed: mk_dev(cap as usize * 81 * 4)?,
        act: [
            mk_dev(act_floats)?,
            mk_dev(act_floats)?,
            mk_dev(act_floats)?,
        ],
        pol_head: mk_dev(cap as usize * 648)?,
        val_head: mk_dev(cap as usize * 648)?,
        out: mk_dev(cap as usize * 82)?,
    };
    let staging_in = mk_host(cap as usize * 324, vk::BufferUsageFlags::TRANSFER_SRC)?;
    let staging_out = mk_host(
        cap as usize * 82,
        vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC,
    )?;
    let pool_sizes = [vk::DescriptorPoolSize {
        ty: vk::DescriptorType::STORAGE_BUFFER,
        descriptor_count: plan.ops.len() as u32 * 4,
    }];
    let desc_pool = device
        .create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo {
                max_sets: plan.ops.len() as u32,
                pool_size_count: 1,
                p_pool_sizes: pool_sizes.as_ptr(),
                ..Default::default()
            },
            None,
        )
        .map_err(|e| format!("vkCreateDescriptorPool failed: {e:?}"))?;
    let layouts = vec![dsl; plan.ops.len()];
    let desc_sets = device
        .allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo {
            descriptor_pool: desc_pool,
            descriptor_set_count: layouts.len() as u32,
            p_set_layouts: layouts.as_ptr(),
            ..Default::default()
        })
        .map_err(|e| format!("vkAllocateDescriptorSets failed: {e:?}"))?;

    let get_buf = |id: BufId| -> (&GpuBuffer, vk::DeviceSize) {
        match id {
            BufId::Input => (&bufs.input, bufs.input.size),
            BufId::Packed => (&bufs.packed, bufs.packed.size),
            BufId::Act0 => (&bufs.act[0], bufs.act[0].size),
            BufId::Act1 => (&bufs.act[1], bufs.act[1].size),
            BufId::Act2 => (&bufs.act[2], bufs.act[2].size),
            BufId::PolHead => (&bufs.pol_head, bufs.pol_head.size),
            BufId::ValHead => (&bufs.val_head, bufs.val_head.size),
            BufId::Out => (&bufs.out, bufs.out.size),
        }
    };
    let weights_size = (plan.data.len() * 4).max(16) as vk::DeviceSize;
    for (idx, op) in plan.ops.iter().enumerate() {
        let set = desc_sets[idx];
        let ids = [op.src, op.dst, op.res];
        for (binding, id) in ids.iter().enumerate() {
            let (b, size) = get_buf(*id);
            write_desc(device, set, binding as u32, b.buffer, size);
        }
        write_desc(device, set, 3, weights_buf, weights_size);
    }
    Ok(RuntimeState {
        capacity,
        bufs,
        staging_in,
        staging_out,
        desc_pool,
        desc_sets,
    })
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

    pub fn net_mut(&mut self) -> &mut VulkanNet {
        &mut self.net
    }
}

impl Evaluator for VulkanEvaluator {
    fn evaluate(&mut self, planes: [f32; 324]) -> Result<(Vec<f32>, f32), String> {
        let (logits, vals) = self.net.forward_batch(&[planes])?;
        let v = vals[0];
        Ok((logits[..81].to_vec(), v))
    }

    fn evaluate_batch(&mut self, planes: Vec<[f32; 324]>) -> Result<Vec<(Vec<f32>, f32)>, String> {
        let n = planes.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let (logits, vals) = self.net.forward_batch(&planes)?;
        Ok((0..n)
            .map(|i| (logits[i * 81..(i + 1) * 81].to_vec(), vals[i]))
            .collect())
    }
}
