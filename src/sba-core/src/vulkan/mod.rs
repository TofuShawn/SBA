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

use crate::weights::{load_folded, AzNetWeights};
use ash::vk;
use std::ffi::CStr;

mod autotune;
mod dispatch;
mod memory;
mod pipelines;
mod plan;

use autotune::{
    autotune_cache_path, default_tower_table, load_autotune_table, tower_path_supported, TowerPath,
};
use dispatch::PipeSlot;
use memory::{
    build_runtime, create_buffer, destroy_buffer, destroy_runtime, upload_bytes, BuildGuard,
    GpuBuffer, InitGuard, RuntimeState,
};
use pipelines::{
    create_pipeline, create_pipeline_spec, detect_coopmat, pipeline_cache_path,
    save_pipeline_cache, Pipelines, CONV_COOP_SPV, CONV_COOP_W32_SPV, CONV_FAST_LARGE_SPV,
    CONV_FAST_SMALL_SPV, CONV_GENERIC_SPV, CONV_IN_F16_SPV, CONV_REDUCE_SPV, CONV_SPLIT_SPV,
    HEAD_C128_SPV, HEAD_DUAL_F16_SPV, HEAD_DUAL_F16_W32_SPV, HEAD_SPV, PACK_SPV, POL_FC_SPV,
    PUSH_SIZE, VAL_FC_SPV, WINO_GEMM_COOP_SPV, WINO_GEMM_COOP_W32_SPV, WINO_IN_F16_SPV,
    WINO_OUT_F16_SPV,
};
use plan::PackedPlan;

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
    use super::memory::winograd_scratch_words;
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
