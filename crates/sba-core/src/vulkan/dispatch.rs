// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! Command buffer recording, slot pipelining, and forward execution for [super::VulkanNet].

use super::autotune::TowerPath;
use super::memory::{build_runtime, destroy_runtime, RuntimeState};
use super::plan::{BufId, OpKind};
use super::{
    VulkanNet, COOP_TILE_M, SPLIT_MAX_BATCH, SPLIT_TAPS, SPLIT_TAP_STRIDE_VEC4,
    SPLIT_TAP_WEIGHT_FLOATS, SPLIT_TILE_M, SPLIT_TILE_N, WINO_TILES_PER_BOARD, WINO_TILE_M,
};
use ash::vk;

pub(super) fn ceil_div(a: u32, b: u32) -> u32 {
    a.div_ceil(b)
}

/// Push-constant payload (8 u32 = 32 bytes). Field meaning is per shader.
pub(super) fn push_bytes(pc: &[u32; 8]) -> &[u8] {
    bytemuck::cast_slice(pc)
}

pub(super) const CMD_CACHE_CAP: usize = 16;

pub(super) struct PipeSlot {
    pub(super) runtime: RuntimeState,
    pub(super) cmd_cache: Vec<(usize, vk::CommandBuffer)>,
    pub(super) fence: vk::Fence,
    pub(super) in_flight_n: Option<usize>,
}

impl VulkanNet {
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

    pub(super) fn submit_slot_with<F: FnOnce(&mut [f32])>(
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

    pub(super) fn slot_ready(&self, slot: usize) -> bool {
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

    pub(super) fn collect_slot_rows(
        &mut self,
        slot: usize,
    ) -> Result<crate::worker::NetRows, String> {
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

    pub(super) fn record_slot_cmd(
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
                        let (gx, gy, gz) = grid_pack(total_m);
                        self.check_dispatch(gx, gy, gz)?;
                    }
                }
                OpKind::ConvGeneric { cout_pad, .. } => {
                    if use_coop_tower {
                        self.check_dispatch(n_u32, 1, 1)?;
                    } else {
                        let (gx, gy, gz) = grid_conv_generic(total_m, cout_pad)?;
                        self.check_dispatch(gx, gy, gz)?;
                    }
                }
                OpKind::ConvFast { .. } if split_small => {
                    let (gx, gy, gz) = grid_splitk(total_m);
                    self.check_dispatch(gx, gy, gz)?;
                    let (rx, ry, rz) = grid_splitk_reduce(total_m)?;
                    self.check_dispatch(rx, ry, rz)?;
                }
                OpKind::ConvFast { .. } => {
                    if use_wino_coop && op.wino_w16_off != 0 {
                        let (ix, iy, iz) = grid_wino_io(total_tiles);
                        self.check_dispatch(ix, iy, iz)?;
                        let (gx, gy, gz) = grid_wino_gemm(total_tiles);
                        self.check_dispatch(gx, gy, gz)?;
                    } else if use_coop_tower && op.w16_off != 0 {
                        let (gx, gy, gz) = grid_conv_coop(total_m);
                        self.check_dispatch(gx, gy, gz)?;
                    } else if let Some((tile_m, tile_n, _)) = self.fast_variant_for_path(path, n) {
                        let (gx, gy, gz) = grid_conv_fast(total_m, tile_m, tile_n);
                        self.check_dispatch(gx, gy, gz)?;
                    } else {
                        let (gx, gy, gz) = grid_conv_generic(total_m, 128)?;
                        self.check_dispatch(gx, gy, gz)?;
                    }
                }
                OpKind::Head { .. } => {
                    if use_coop_tower {
                        let (gx, gy, gz) = grid_head_dual_f16(total_m);
                        self.check_dispatch(gx, gy, gz)?;
                    } else if self.pipelines.head_c128.is_some() {
                        let (gx, gy, gz) = grid_head_c128(total_m);
                        self.check_dispatch(gx, gy, gz)?;
                    } else {
                        let (gx, gy, gz) = grid_head_generic(total_m)?;
                        self.check_dispatch(gx, gy, gz)?;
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
                        let (gx_io, _, _) = grid_wino_io(total_tiles);
                        let (gx_gemm, _, _) = grid_wino_gemm(total_tiles);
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
                        let (gx, gy, _) = grid_splitk(total_m);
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
                        let (rx, ry, rz) = grid_splitk_reduce(total_m)?;
                        self.device.cmd_dispatch(cmd, rx, ry, rz);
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
                    OpKind::Pack => {
                        let (gx, gy, _) = grid_pack(total_m);
                        (
                            self.pipelines.pack,
                            runtime.desc_sets[idx],
                            gx,
                            gy,
                            [total_m, 0, 0, 0, 0, 0, 0, 0],
                        )
                    }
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
                            let (gx, gy, _) = grid_conv_generic(total_m, cout_pad)?;
                            (
                                self.pipelines.conv_generic,
                                runtime.desc_sets[idx],
                                gx,
                                gy,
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
                            let (gx, gy, _) = grid_conv_coop(total_m);
                            (
                                cp,
                                runtime.desc_sets[idx],
                                gx,
                                gy,
                                [op.w16_off, op.b_off, total_m, 0, 0, 0, 0, 0],
                            )
                        } else {
                            let flags = (relu as u32) | ((residual as u32) << 1);
                            if let Some((tile_m, tile_n, op_pipeline)) =
                                self.fast_variant_for_path(path, n)
                            {
                                let (gx, gy, _) = grid_conv_fast(total_m, tile_m, tile_n);
                                (
                                    op_pipeline,
                                    runtime.desc_sets[idx],
                                    gx,
                                    gy,
                                    [op.w_off, op.b_off, total_m, flags, 0, 0, 0, 0],
                                )
                            } else {
                                let (gx, gy, _) = grid_conv_generic(total_m, 128)?;
                                (
                                    self.pipelines.conv_generic,
                                    runtime.desc_sets[idx],
                                    gx,
                                    gy,
                                    [op.w_off, op.b_off, n as u32, 128, 128, 128, flags, 0],
                                )
                            }
                        }
                    }
                    OpKind::Head { cin_pad } => {
                        if use_coop_tower && matches!(op.dst, BufId::PolHead) {
                            let val_op = &self.plan.ops[idx + 1];
                            let (gx, gy, _) = grid_head_dual_f16(total_m);
                            (
                                self.pipelines.head_dual_f16.unwrap(),
                                runtime.desc_sets[3 * n_ops + 1],
                                gx,
                                gy,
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
                            let (gx, gy, _) = grid_head_c128(total_m);
                            (
                                hp,
                                runtime.desc_sets[idx],
                                gx,
                                gy,
                                [op.w_off, op.b_off, n as u32, cin_pad, 0, 0, 0, 0],
                            )
                        } else {
                            let (gx, gy, _) = grid_head_generic(total_m)?;
                            (
                                self.pipelines.head,
                                runtime.desc_sets[idx],
                                gx,
                                gy,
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
}

pub(super) fn grid_pack(total_m: u32) -> (u32, u32, u32) {
    (ceil_div(total_m, 256), 1, 1)
}

pub(super) fn grid_conv_generic(total_m: u32, cout_pad: u32) -> Result<(u32, u32, u32), String> {
    let elems = total_m
        .checked_mul(cout_pad)
        .ok_or_else(|| format!("work size {total_m}x{cout_pad} overflows u32"))?;
    Ok((ceil_div(elems, 64), 1, 1))
}

pub(super) fn grid_splitk(total_m: u32) -> (u32, u32, u32) {
    (
        ceil_div(total_m, SPLIT_TILE_M),
        ceil_div(128, SPLIT_TILE_N),
        1,
    )
}

pub(super) fn grid_splitk_reduce(total_m: u32) -> Result<(u32, u32, u32), String> {
    let total_vec4 = total_m
        .checked_mul(32)
        .ok_or_else(|| format!("split-K reduce vec4 count for {total_m} overflows u32"))?;
    Ok((ceil_div(total_vec4, 64), 1, 1))
}

pub(super) fn grid_wino_io(total_tiles: u32) -> (u32, u32, u32) {
    (ceil_div(total_tiles, 2), 1, 1)
}

pub(super) fn grid_wino_gemm(total_tiles: u32) -> (u32, u32, u32) {
    (ceil_div(total_tiles, WINO_TILE_M), 2, 16)
}

pub(super) fn grid_conv_coop(total_m: u32) -> (u32, u32, u32) {
    (ceil_div(total_m, COOP_TILE_M), 2, 1)
}

pub(super) fn grid_conv_fast(total_m: u32, tile_m: u32, tile_n: u32) -> (u32, u32, u32) {
    (ceil_div(total_m, tile_m), ceil_div(128, tile_n), 1)
}

pub(super) fn grid_head_dual_f16(total_m: u32) -> (u32, u32, u32) {
    (ceil_div(total_m, COOP_TILE_M), 1, 1)
}

pub(super) fn grid_head_c128(total_m: u32) -> (u32, u32, u32) {
    (ceil_div(total_m, 16), 1, 1)
}

pub(super) fn grid_head_generic(total_m: u32) -> Result<(u32, u32, u32), String> {
    let elems = total_m
        .checked_mul(8)
        .ok_or_else(|| format!("head work size for {total_m} overflows u32"))?;
    Ok((ceil_div(elems, 64), 1, 1))
}
