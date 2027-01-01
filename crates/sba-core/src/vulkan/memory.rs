// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! Device/host buffer allocation, persistent staging, descriptor wiring, and RAII guards.

use super::autotune::{tower_path_supported, TowerPath};
use super::pipelines::Pipelines;
use super::plan::{BufId, OpKind, PackedPlan};
use super::{SPLIT_MAX_BATCH, SPLIT_TAPS, WINO_TILES_PER_BOARD};
use ash::vk;

pub(super) struct GpuBuffer {
    pub(super) buffer: vk::Buffer,
    pub(super) memory: vk::DeviceMemory,
    pub(super) size: vk::DeviceSize,
    pub(super) coherent: bool,
    /// Persistent host mapping for staging buffers (null when never mapped).
    pub(super) map_ptr: *mut u8,
}

impl GpuBuffer {
    pub(super) fn null() -> Self {
        Self {
            buffer: vk::Buffer::null(),
            memory: vk::DeviceMemory::null(),
            size: 0,
            coherent: false,
            map_ptr: std::ptr::null_mut(),
        }
    }
}

pub(super) struct RuntimeBuffers {
    pub(super) input: GpuBuffer,
    pub(super) packed: GpuBuffer,
    pub(super) act: [GpuBuffer; 3],
    pub(super) pol_head: GpuBuffer,
    pub(super) val_head: GpuBuffer,
    pub(super) out: GpuBuffer,
    /// Split-K tap partials for the small-batch channels=128 conv path.
    pub(super) partial: GpuBuffer,
    /// Winograd F(2x2, 3x3) FP16 scratch buffers V and M ([16][N*25][128]).
    pub(super) wino_v: GpuBuffer,
    pub(super) wino_m: GpuBuffer,
}

impl RuntimeBuffers {
    pub(super) fn iter(&self) -> impl Iterator<Item = &GpuBuffer> {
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

/// Single source of truth for per-runtime descriptor set indices.
#[derive(Clone, Copy, Debug)]
pub(super) struct DescLayout {
    n_ops: usize,
}

impl DescLayout {
    pub(super) const fn new(n_ops: usize) -> Self {
        Self { n_ops }
    }

    pub(super) const fn total_sets(self) -> usize {
        self.n_ops * 5 + 3
    }

    pub(super) const fn main(self, idx: usize) -> usize {
        idx
    }

    pub(super) const fn splitk(self, idx: usize) -> usize {
        self.n_ops + idx
    }

    pub(super) const fn reduce(self, idx: usize) -> usize {
        2 * self.n_ops + idx
    }

    pub(super) const fn conv_in_f16(self) -> usize {
        3 * self.n_ops
    }

    pub(super) const fn head_dual_f16(self) -> usize {
        3 * self.n_ops + 1
    }

    pub(super) const fn wino_gemm(self) -> usize {
        3 * self.n_ops + 2
    }

    pub(super) const fn wino_in(self, idx: usize) -> usize {
        3 * self.n_ops + 3 + idx
    }

    pub(super) const fn wino_out(self, idx: usize) -> usize {
        4 * self.n_ops + 3 + idx
    }
}

pub(super) struct RuntimeState {
    pub(super) capacity: usize,
    /// True when `bufs.input` lives in ReBAR / unified
    /// `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` memory (fast CPU sequential
    /// writes, zero input staging copy).
    pub(super) direct_in: bool,
    /// True ONLY when `bufs.out` lives in host-cached unified memory
    /// (`DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT | HOST_CACHED`). Never set
    /// on discrete GPU write-combined PCIe BAR memory, where CPU reads stall.
    pub(super) direct_out: bool,
    pub(super) bufs: RuntimeBuffers,
    pub(super) staging_in: GpuBuffer,
    pub(super) staging_out: GpuBuffer,
    pub(super) desc_pool: vk::DescriptorPool,
    pub(super) desc_sets: Vec<vk::DescriptorSet>,
}

impl RuntimeState {
    fn desc_layout(&self, n_ops: usize) -> DescLayout {
        let layout = DescLayout::new(n_ops);
        debug_assert_eq!(self.desc_sets.len(), layout.total_sets());
        layout
    }

    pub(super) fn main_desc(&self, n_ops: usize, idx: usize) -> vk::DescriptorSet {
        self.desc_sets[self.desc_layout(n_ops).main(idx)]
    }

    pub(super) fn splitk_desc(&self, n_ops: usize, idx: usize) -> vk::DescriptorSet {
        self.desc_sets[self.desc_layout(n_ops).splitk(idx)]
    }

    pub(super) fn reduce_desc(&self, n_ops: usize, idx: usize) -> vk::DescriptorSet {
        self.desc_sets[self.desc_layout(n_ops).reduce(idx)]
    }

    pub(super) fn conv_in_f16_desc(&self, n_ops: usize) -> vk::DescriptorSet {
        self.desc_sets[self.desc_layout(n_ops).conv_in_f16()]
    }

    pub(super) fn head_dual_f16_desc(&self, n_ops: usize) -> vk::DescriptorSet {
        self.desc_sets[self.desc_layout(n_ops).head_dual_f16()]
    }

    pub(super) fn wino_gemm_desc(&self, n_ops: usize) -> vk::DescriptorSet {
        self.desc_sets[self.desc_layout(n_ops).wino_gemm()]
    }

    pub(super) fn wino_in_desc(&self, n_ops: usize, idx: usize) -> vk::DescriptorSet {
        self.desc_sets[self.desc_layout(n_ops).wino_in(idx)]
    }

    pub(super) fn wino_out_desc(&self, n_ops: usize, idx: usize) -> vk::DescriptorSet {
        self.desc_sets[self.desc_layout(n_ops).wino_out(idx)]
    }
}

/// Destroys the instance/device if anything after their creation fails.
pub(super) struct InitGuard {
    pub(super) instance: Option<ash::Instance>,
    pub(super) device: Option<ash::Device>,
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
pub(super) struct BuildGuard<'a> {
    pub(super) device: &'a ash::Device,
    pub(super) armed: bool,
    pub(super) cmd_pool: Option<vk::CommandPool>,
    pub(super) fence: Option<vk::Fence>,
    pub(super) query_pool: Option<vk::QueryPool>,
    pub(super) dsl: Option<vk::DescriptorSetLayout>,
    pub(super) layout: Option<vk::PipelineLayout>,
    pub(super) pipeline_cache: Option<vk::PipelineCache>,
    pub(super) pipelines: Vec<vk::Pipeline>,
    pub(super) weights_buf: Option<GpuBuffer>,
    pub(super) weights_f16_buf: Option<GpuBuffer>,
    pub(super) runtime: Option<RuntimeState>,
}

impl<'a> BuildGuard<'a> {
    pub(super) fn new(device: &'a ash::Device) -> Self {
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

    pub(super) fn disarm(&mut self) {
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
pub(super) struct StagingGuard<'a> {
    pub(super) device: &'a ash::Device,
    pub(super) buffer: GpuBuffer,
}

impl Drop for StagingGuard<'_> {
    fn drop(&mut self) {
        unsafe { destroy_buffer(self.device, &self.buffer) };
    }
}

/// Drops the transient upload command pool/fence on every return path.
pub(super) struct TempCmdGuard<'a> {
    pub(super) device: &'a ash::Device,
    pub(super) pool: vk::CommandPool,
    pub(super) fence: Option<vk::Fence>,
    pub(super) submitted: bool,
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

pub(super) unsafe fn destroy_runtime(device: &ash::Device, rt: &RuntimeState) {
    if rt.desc_pool != vk::DescriptorPool::null() {
        device.destroy_descriptor_pool(rt.desc_pool, None);
    }
    for b in rt.bufs.iter() {
        destroy_buffer(device, b);
    }
    destroy_buffer(device, &rt.staging_in);
    destroy_buffer(device, &rt.staging_out);
}

pub(super) unsafe fn destroy_buffer(device: &ash::Device, b: &GpuBuffer) {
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

pub(super) fn find_memory_type(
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

pub(super) fn create_buffer(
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
pub(super) unsafe fn map_persistent(device: &ash::Device, b: &mut GpuBuffer) -> Result<(), String> {
    let ptr = device
        .map_memory(b.memory, 0, b.size, vk::MemoryMapFlags::empty())
        .map_err(|e| format!("vkMapMemory(staging) failed: {e:?}"))? as *mut u8;
    b.map_ptr = ptr;
    Ok(())
}

pub(super) unsafe fn upload_bytes(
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
pub(super) unsafe fn build_runtime(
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

pub(super) fn winograd_scratch_words(
    capacity: usize,
    cpad: usize,
    p: &Pipelines,
) -> Result<usize, String> {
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
pub(super) unsafe fn fill_runtime(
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
    let n_ops = plan.ops.len();
    let desc_layout = DescLayout::new(n_ops);
    let n_sets = desc_layout.total_sets();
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
        let set = rt.desc_sets[desc_layout.main(idx)];
        let ids = [op.src, op.dst, op.res];
        for (binding, id) in ids.iter().enumerate() {
            let (b, size) = get_buf(*id);
            write_desc(device, set, binding as u32, b.buffer, size);
        }
        write_desc(device, set, 3, weights_buf, weights_size);
        write_desc(device, set, 4, weights_f16_buf, weights_f16_size);

        // Split slice: src = activation in, dst = partial slice, res placeholder.
        let sset = rt.desc_sets[desc_layout.splitk(idx)];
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
        let rset = rt.desc_sets[desc_layout.reduce(idx)];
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
    // Fused conv_in_f16 (input -> act[0]).
    let in_set = rt.desc_sets[desc_layout.conv_in_f16()];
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
    let hd_set = rt.desc_sets[desc_layout.head_dual_f16()];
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
    let wg_set = rt.desc_sets[desc_layout.wino_gemm()];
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
        let wi_set = rt.desc_sets[desc_layout.wino_in(idx)];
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

        let wo_set = rt.desc_sets[desc_layout.wino_out(idx)];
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

pub(super) unsafe fn write_desc(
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
