// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! Embedded SPIR-V compute shaders, cooperative-matrix detection, and pipeline cache.

use ash::vk;
use std::ffi::CStr;

pub(super) const PUSH_SIZE: u32 = 32;

/// Minimum `maxComputeSharedMemorySize` (bytes) required by each high-LDS shader.
/// Pinned against `shaders/glsl/*.comp` by `vulkan::tests::lds_constants_match_glsl_shaders`.
pub(super) const CONV_FAST_LARGE_SHMEM: u32 = 17_408; // conv3x3_c128.comp (TILE_M=64, TILE_N=64)
pub(super) const HEAD_C128_SHMEM: u32 = 12_288; // head_conv1x1_c128.comp
pub(super) const CONV_COOP_W32_SHMEM: u32 = 24_064; // conv3x3_c128_coop.comp (-DWAVE32)
pub(super) const CONV_COOP_W64_SHMEM: u32 = 22_016; // conv3x3_c128_coop.comp (wave64)
pub(super) const HEAD_DUAL_SHMEM: u32 = 15_360; // head_dual_c128_f16.comp

pub(super) const PACK_SPV: &[u8] = include_bytes!("../../shaders/spv/pack_input.spv");
pub(super) const CONV_GENERIC_SPV: &[u8] = include_bytes!("../../shaders/spv/conv_generic.spv");
pub(super) const CONV_FAST_LARGE_SPV: &[u8] =
    include_bytes!("../../shaders/spv/conv3x3_c128_large.spv");
pub(super) const CONV_FAST_SMALL_SPV: &[u8] =
    include_bytes!("../../shaders/spv/conv3x3_c128_small.spv");
pub(super) const HEAD_SPV: &[u8] = include_bytes!("../../shaders/spv/head_conv1x1.spv");
pub(super) const HEAD_C128_SPV: &[u8] = include_bytes!("../../shaders/spv/head_conv1x1_c128.spv");
pub(super) const POL_FC_SPV: &[u8] = include_bytes!("../../shaders/spv/pol_fc.spv");
pub(super) const VAL_FC_SPV: &[u8] = include_bytes!("../../shaders/spv/val_fc.spv");
pub(super) const CONV_SPLIT_SPV: &[u8] =
    include_bytes!("../../shaders/spv/conv3x3_c128_splitk.spv");
pub(super) const CONV_REDUCE_SPV: &[u8] =
    include_bytes!("../../shaders/spv/conv3x3_c128_reduce.spv");
pub(super) const CONV_COOP_SPV: &[u8] = include_bytes!("../../shaders/spv/conv3x3_c128_coop.spv");
pub(super) const CONV_COOP_W32_SPV: &[u8] =
    include_bytes!("../../shaders/spv/conv3x3_c128_coop_w32.spv");
pub(super) const CONV_IN_F16_SPV: &[u8] =
    include_bytes!("../../shaders/spv/conv_in_c4_to_c128_f16.spv");
pub(super) const HEAD_DUAL_F16_SPV: &[u8] =
    include_bytes!("../../shaders/spv/head_dual_c128_f16.spv");
pub(super) const HEAD_DUAL_F16_W32_SPV: &[u8] =
    include_bytes!("../../shaders/spv/head_dual_c128_f16_w32.spv");
pub(super) const WINO_IN_F16_SPV: &[u8] = include_bytes!("../../shaders/spv/wino_in_c128_f16.spv");
pub(super) const WINO_GEMM_COOP_SPV: &[u8] =
    include_bytes!("../../shaders/spv/wino_gemm_c128_coop.spv");
pub(super) const WINO_GEMM_COOP_W32_SPV: &[u8] =
    include_bytes!("../../shaders/spv/wino_gemm_c128_coop_w32.spv");
pub(super) const WINO_OUT_F16_SPV: &[u8] =
    include_bytes!("../../shaders/spv/wino_out_c128_f16.spv");

#[cfg_attr(test, derive(Default))]
pub(super) struct Pipelines {
    pub(super) dsl: vk::DescriptorSetLayout,
    pub(super) layout: vk::PipelineLayout,
    pub(super) pipeline_cache: vk::PipelineCache,
    pub(super) pack: vk::Pipeline,
    pub(super) conv_generic: vk::Pipeline,
    pub(super) fast_large: Option<vk::Pipeline>,
    pub(super) fast_small: Option<vk::Pipeline>,
    pub(super) head: vk::Pipeline,
    pub(super) head_c128: Option<vk::Pipeline>,
    pub(super) pol_fc: vk::Pipeline,
    pub(super) val_fc: vk::Pipeline,
    pub(super) split: Option<vk::Pipeline>,
    pub(super) reduce: Option<vk::Pipeline>,
    pub(super) conv_coop_plain: Option<vk::Pipeline>,
    pub(super) conv_coop_res: Option<vk::Pipeline>,
    pub(super) conv_in_f16: Option<vk::Pipeline>,
    pub(super) head_dual_f16: Option<vk::Pipeline>,
    pub(super) wino_in_f16: Option<vk::Pipeline>,
    pub(super) wino_gemm_coop: Option<vk::Pipeline>,
    pub(super) wino_out_plain: Option<vk::Pipeline>,
    pub(super) wino_out_res: Option<vk::Pipeline>,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct CoopMatCaps {
    pub(super) subgroup_size: u32,
    pub(super) subgroup_size_control: bool,
}

/// Returns `Some(CoopMatCaps)` when the cooperative-matrix conv path can run
/// on `pd`: the VK_KHR_cooperative_matrix + VK_KHR_shader_float16_int8 +
/// VK_KHR_vulkan_memory_model extensions are advertised, the 16-bit storage /
/// f16 / cooperative-matrix / Vulkan memory model features exist, compute
/// basic subgroup operations are supported with subgroup size 32 (NVIDIA
/// warp32 / Intel / Apple) or 64 (AMD RDNA wave64), and a 16x16x16
/// f16*f16->f32 subgroup-scoped shape is supported.
pub(super) unsafe fn detect_coopmat(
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

pub(super) fn pipeline_cache_dir() -> std::path::PathBuf {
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

pub(super) fn pipeline_cache_path(props: &vk::PhysicalDeviceProperties) -> std::path::PathBuf {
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

pub(super) static CACHE_TMP_SEQ: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

pub(super) unsafe fn save_pipeline_cache(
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

pub(super) unsafe fn create_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    cache: vk::PipelineCache,
    spv: &[u8],
) -> Result<vk::Pipeline, String> {
    create_pipeline_spec(device, layout, cache, spv, &[], None)
}

pub(super) unsafe fn create_pipeline_spec(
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

/// Build an optional group of 4 pipelines atomically: if any shader fails to
/// compile on the driver, destroy every already-built member of the group and
/// fall back cleanly instead of aborting `VulkanNet::build`.
unsafe fn try_build_optional_group(
    device: &ash::Device,
    label: &str,
    build: impl FnOnce(&mut Vec<vk::Pipeline>) -> Result<[vk::Pipeline; 4], String>,
) -> Option<[vk::Pipeline; 4]> {
    let mut created = Vec::with_capacity(4);
    match build(&mut created) {
        Ok(group) => Some(group),
        Err(e) => {
            eprintln!("[sba-core/vulkan] {label} pipeline build failed ({e}); falling back");
            for p in created {
                device.destroy_pipeline(p, None);
            }
            None
        }
    }
}

/// Build the full compute pipeline set (required FP32 base + optional C=128,
/// Split-K, FP16 CoopMat, and Winograd CoopMat pipelines) and persist the
/// Vulkan pipeline cache on disk.
pub(super) unsafe fn build_pipelines(
    device: &ash::Device,
    device_props: &vk::PhysicalDeviceProperties,
    dsl: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    fast: bool,
    coopmat_caps: Option<CoopMatCaps>,
    guard: &mut super::memory::BuildGuard<'_>,
) -> Result<Pipelines, String> {
    let cache_path = pipeline_cache_path(device_props);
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
            device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)
        })
        .unwrap_or_else(|e| {
            eprintln!("[sba-core/vulkan] vkCreatePipelineCache failed: {e:?}; continuing uncached");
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

    let pack = create_pipeline(device, layout, pipeline_cache, PACK_SPV)?;
    guard.pipelines.push(pack);
    let conv_generic = create_pipeline(device, layout, pipeline_cache, CONV_GENERIC_SPV)?;
    guard.pipelines.push(conv_generic);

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
                CONV_COOP_W32_SHMEM,
            )
        } else {
            (
                CONV_COOP_SPV,
                HEAD_DUAL_F16_SPV,
                WINO_GEMM_COOP_SPV,
                CONV_COOP_W64_SHMEM,
            )
        };
    let coop_req_sg = coopmat_caps.and_then(|c| c.subgroup_size_control.then_some(c.subgroup_size));

    let coop_group = if fast
        && coopmat_caps.is_some()
        && max_shmem >= conv_coop_shmem
        && max_shmem >= HEAD_DUAL_SHMEM
    {
        try_build_optional_group(device, "FP16 CoopMat", |created| {
            let p_plain = create_pipeline_spec(
                device,
                layout,
                pipeline_cache,
                coop_spv,
                &[1, 0],
                coop_req_sg,
            )?;
            created.push(p_plain);
            let p_res = create_pipeline_spec(
                device,
                layout,
                pipeline_cache,
                coop_spv,
                &[1, 1],
                coop_req_sg,
            )?;
            created.push(p_res);
            let p_in = create_pipeline(device, layout, pipeline_cache, CONV_IN_F16_SPV)?;
            created.push(p_in);
            let p_head = create_pipeline_spec(
                device,
                layout,
                pipeline_cache,
                head_dual_spv,
                &[],
                coop_req_sg,
            )?;
            created.push(p_head);
            Ok([p_plain, p_res, p_in, p_head])
        })
    } else {
        None
    };
    let (conv_coop_plain, conv_coop_res, conv_in_f16, head_dual_f16) =
        if let Some([p_plain, p_res, p_in, p_head]) = coop_group {
            guard.pipelines.extend([p_plain, p_res, p_in, p_head]);
            (Some(p_plain), Some(p_res), Some(p_in), Some(p_head))
        } else {
            (None, None, None, None)
        };

    let wino_group =
        if conv_coop_plain.is_some() && std::env::var_os("SBA_VK_NO_WINOGRAD").is_none() {
            try_build_optional_group(device, "Winograd CoopMat", |created| {
                let p_win = create_pipeline(device, layout, pipeline_cache, WINO_IN_F16_SPV)?;
                created.push(p_win);
                let p_wgemm = create_pipeline_spec(
                    device,
                    layout,
                    pipeline_cache,
                    wino_gemm_spv,
                    &[],
                    coop_req_sg,
                )?;
                created.push(p_wgemm);
                let p_wout_plain = create_pipeline_spec(
                    device,
                    layout,
                    pipeline_cache,
                    WINO_OUT_F16_SPV,
                    &[1, 0],
                    None,
                )?;
                created.push(p_wout_plain);
                let p_wout_res = create_pipeline_spec(
                    device,
                    layout,
                    pipeline_cache,
                    WINO_OUT_F16_SPV,
                    &[1, 1],
                    None,
                )?;
                created.push(p_wout_res);
                Ok([p_win, p_wgemm, p_wout_plain, p_wout_res])
            })
        } else {
            None
        };
    let (wino_in_f16, wino_gemm_coop, wino_out_plain, wino_out_res) =
        if let Some([p_win, p_wgemm, p_wout_plain, p_wout_res]) = wino_group {
            guard
                .pipelines
                .extend([p_win, p_wgemm, p_wout_plain, p_wout_res]);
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

    Ok(Pipelines {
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
    })
}
