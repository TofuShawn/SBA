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
        let in_flight = if slot == 0 {
            self.in_flight_n.is_some()
        } else {
            self.pipe_slot
                .as_ref()
                .is_some_and(|ps| ps.in_flight_n.is_some())
        };
        if in_flight {
            return Err(format!(
                "Vulkan pipeline slot {slot} is still in flight; call collect_slot before submitting again"
            ));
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
        let path = override_path.unwrap_or_else(|| self.select_tower_path(n));
        let use_wino_coop = path == TowerPath::WinogradCoop && self.winograd_coop();
        let use_coop_tower =
            (path == TowerPath::CoopMat || use_wino_coop) && self.cooperative_matrix();
        let split_small =
            path == TowerPath::SplitK && self.pipelines.split.is_some() && n <= SPLIT_MAX_BATCH;
        let planned =
            self.plan_slot_ops(runtime, n, path, use_coop_tower, use_wino_coop, split_small)?;
        // Pre-validate every actual compute dispatch dimension against device limits
        // from the exact same PlannedOp list used for recording below.
        for step in &planned {
            step.validate(self)?;
        }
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
            self.record_input_sync(cmd, runtime, n);

            if let Some(qp) = active_qp {
                self.device
                    .cmd_reset_query_pool(cmd, qp, 0, self.query_count);
                self.device
                    .cmd_write_timestamp(cmd, vk::PipelineStageFlags::COMPUTE_SHADER, qp, 0);
            }
            for (idx, step) in planned.iter().enumerate() {
                self.record_planned_op(cmd, step, n, idx, use_coop_tower);
                if let Some(qp) = active_qp {
                    self.device.cmd_write_timestamp(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        qp,
                        idx as u32 + 1,
                    );
                }
            }
            self.record_output_sync(cmd, runtime, n);
            self.device
                .end_command_buffer(cmd)
                .map_err(|e| format!("vkEndCommandBuffer failed: {e:?}"))?;
        }
        Ok(())
    }

    fn plan_slot_ops(
        &self,
        runtime: &RuntimeState,
        n: usize,
        path: TowerPath,
        use_coop_tower: bool,
        use_wino_coop: bool,
        split_small: bool,
    ) -> Result<Vec<PlannedOp>, String> {
        let total_m_usize = n
            .checked_mul(81)
            .ok_or_else(|| format!("batch size {n} overflows total_m"))?;
        let total_m = u32::try_from(total_m_usize)
            .map_err(|_| format!("total_m {total_m_usize} overflows u32"))?;
        let n_u32 = u32::try_from(n).map_err(|_| format!("batch size {n} overflows u32"))?;
        let total_tiles = n_u32
            .checked_mul(WINO_TILES_PER_BOARD as u32)
            .ok_or_else(|| format!("batch size {n} overflows Winograd tile count"))?;
        let out_offset = total_m;
        let n_ops = self.plan.ops.len();
        let mut planned = Vec::with_capacity(n_ops);

        for (idx, op) in self.plan.ops.iter().enumerate() {
            if use_coop_tower
                && (matches!(op.kind, OpKind::Pack)
                    || (matches!(op.kind, OpKind::Head { .. }) && matches!(op.dst, BufId::ValHead)))
            {
                planned.push(PlannedOp::Skip);
                continue;
            }
            let step = match op.kind {
                OpKind::Pack => PlannedOp::Single {
                    pipeline: self.pipelines.pack,
                    desc_set: runtime.main_desc(n_ops, idx),
                    grid: grid_pack(total_m),
                    pc: [total_m, 0, 0, 0, 0, 0, 0, 0],
                },
                OpKind::ConvGeneric {
                    cin_pad,
                    cout_real,
                    cout_pad,
                    relu,
                    residual,
                } => {
                    if use_coop_tower && idx == 1 {
                        PlannedOp::Single {
                            pipeline: self.pipelines.conv_in_f16.unwrap(),
                            desc_set: runtime.conv_in_f16_desc(n_ops),
                            grid: (n_u32, 1, 1),
                            pc: [op.w_off, op.b_off, n_u32, 0, 0, 0, 0, 0],
                        }
                    } else {
                        PlannedOp::Single {
                            pipeline: self.pipelines.conv_generic,
                            desc_set: runtime.main_desc(n_ops, idx),
                            grid: grid_conv_generic(total_m, cout_pad)?,
                            pc: [
                                op.w_off,
                                op.b_off,
                                n_u32,
                                cin_pad,
                                cout_real,
                                cout_pad,
                                (relu as u32) | ((residual as u32) << 1),
                                0,
                            ],
                        }
                    }
                }
                OpKind::ConvFast { residual, .. } if use_wino_coop && op.wino_w16_off != 0 => {
                    let p_out = if residual {
                        self.pipelines.wino_out_res.unwrap()
                    } else {
                        self.pipelines.wino_out_plain.unwrap()
                    };
                    PlannedOp::Winograd {
                        p_in: self.pipelines.wino_in_f16.unwrap(),
                        p_gemm: self.pipelines.wino_gemm_coop.unwrap(),
                        p_out,
                        d_in: runtime.wino_in_desc(n_ops, idx),
                        d_gemm: runtime.wino_gemm_desc(n_ops),
                        d_out: runtime.wino_out_desc(n_ops, idx),
                        io_grid: grid_wino_io(total_tiles),
                        gemm_grid: grid_wino_gemm(total_tiles),
                        total_tiles,
                        wino_w16_off: op.wino_w16_off,
                        b_off: op.b_off,
                    }
                }
                OpKind::ConvFast { relu, residual } if split_small => PlannedOp::SplitK {
                    split_pipe: self.pipelines.split.unwrap(),
                    split_desc: runtime.splitk_desc(n_ops, idx),
                    reduce_pipe: self.pipelines.reduce.unwrap(),
                    reduce_desc: runtime.reduce_desc(n_ops, idx),
                    split_grid: grid_splitk(total_m),
                    reduce_grid: grid_splitk_reduce(total_m)?,
                    total_m,
                    w_off: op.w_off,
                    b_off: op.b_off,
                    flags: (relu as u32) | ((residual as u32) << 1),
                },
                OpKind::ConvFast { relu, residual } => {
                    if use_coop_tower && op.w16_off != 0 {
                        let cp = if residual {
                            self.pipelines.conv_coop_res.unwrap()
                        } else {
                            self.pipelines.conv_coop_plain.unwrap()
                        };
                        PlannedOp::Single {
                            pipeline: cp,
                            desc_set: runtime.main_desc(n_ops, idx),
                            grid: grid_conv_coop(total_m),
                            pc: [op.w16_off, op.b_off, total_m, 0, 0, 0, 0, 0],
                        }
                    } else {
                        let flags = (relu as u32) | ((residual as u32) << 1);
                        if let Some((tile_m, tile_n, op_pipeline)) =
                            self.fast_variant_for_path(path, n)
                        {
                            PlannedOp::Single {
                                pipeline: op_pipeline,
                                desc_set: runtime.main_desc(n_ops, idx),
                                grid: grid_conv_fast(total_m, tile_m, tile_n),
                                pc: [op.w_off, op.b_off, total_m, flags, 0, 0, 0, 0],
                            }
                        } else {
                            PlannedOp::Single {
                                pipeline: self.pipelines.conv_generic,
                                desc_set: runtime.main_desc(n_ops, idx),
                                grid: grid_conv_generic(total_m, 128)?,
                                pc: [op.w_off, op.b_off, n_u32, 128, 128, 128, flags, 0],
                            }
                        }
                    }
                }
                OpKind::Head { cin_pad } => {
                    if use_coop_tower && matches!(op.dst, BufId::PolHead) {
                        let val_op = &self.plan.ops[idx + 1];
                        PlannedOp::Single {
                            pipeline: self.pipelines.head_dual_f16.unwrap(),
                            desc_set: runtime.head_dual_f16_desc(n_ops),
                            grid: grid_head_dual_f16(total_m),
                            pc: [
                                op.w_off,
                                op.b_off,
                                n_u32,
                                val_op.w_off,
                                val_op.b_off,
                                0,
                                0,
                                0,
                            ],
                        }
                    } else if let Some(hp) = self.pipelines.head_c128 {
                        PlannedOp::Single {
                            pipeline: hp,
                            desc_set: runtime.main_desc(n_ops, idx),
                            grid: grid_head_c128(total_m),
                            pc: [op.w_off, op.b_off, n_u32, cin_pad, 0, 0, 0, 0],
                        }
                    } else {
                        PlannedOp::Single {
                            pipeline: self.pipelines.head,
                            desc_set: runtime.main_desc(n_ops, idx),
                            grid: grid_head_generic(total_m)?,
                            pc: [op.w_off, op.b_off, n_u32, cin_pad, 0, 0, 0, 0],
                        }
                    }
                }
                OpKind::PolFc => PlannedOp::Single {
                    pipeline: self.pipelines.pol_fc,
                    desc_set: runtime.main_desc(n_ops, idx),
                    grid: (n_u32, 1, 1),
                    pc: [op.w_off, op.b_off, n_u32, 0, 0, 0, 0, 0],
                },
                OpKind::ValFc => PlannedOp::Single {
                    pipeline: self.pipelines.val_fc,
                    desc_set: runtime.main_desc(n_ops, idx),
                    grid: (n_u32, 1, 1),
                    pc: [op.w_off, op.b_off, n_u32, out_offset, 0, 0, 0, 0],
                },
            };
            planned.push(step);
        }
        Ok(planned)
    }

    unsafe fn record_input_sync(&self, cmd: vk::CommandBuffer, runtime: &RuntimeState, n: usize) {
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
    }

    unsafe fn record_output_sync(&self, cmd: vk::CommandBuffer, runtime: &RuntimeState, n: usize) {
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
            let out_bytes = (n * 82 * 4) as vk::DeviceSize;
            self.device.cmd_copy_buffer(
                cmd,
                runtime.bufs.out.buffer,
                runtime.staging_out.buffer,
                &[vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: out_bytes,
                }],
            );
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
    }

    unsafe fn record_compute_barrier(&self, cmd: vk::CommandBuffer, dst_access: vk::AccessFlags) {
        self.device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            &[vk::MemoryBarrier {
                src_access_mask: vk::AccessFlags::SHADER_WRITE,
                dst_access_mask: dst_access,
                ..Default::default()
            }],
            &[],
            &[],
        );
    }

    unsafe fn record_planned_op(
        &self,
        cmd: vk::CommandBuffer,
        step: &PlannedOp,
        n: usize,
        idx: usize,
        use_coop_tower: bool,
    ) {
        let n_ops = self.plan.ops.len();
        let rw_barrier = vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE;
        match *step {
            PlannedOp::Skip => {}
            PlannedOp::Winograd {
                p_in,
                p_gemm,
                p_out,
                d_in,
                d_gemm,
                d_out,
                io_grid,
                gemm_grid,
                total_tiles,
                wino_w16_off,
                b_off,
            } => {
                self.dispatch_compute(
                    cmd,
                    p_in,
                    d_in,
                    &[total_tiles, n as u32, 0, 0, 0, 0, 0, 0],
                    io_grid,
                );
                self.record_compute_barrier(cmd, vk::AccessFlags::SHADER_READ);
                self.dispatch_compute(
                    cmd,
                    p_gemm,
                    d_gemm,
                    &[wino_w16_off, total_tiles, 0, 0, 0, 0, 0, 0],
                    gemm_grid,
                );
                self.record_compute_barrier(cmd, vk::AccessFlags::SHADER_READ);
                self.dispatch_compute(
                    cmd,
                    p_out,
                    d_out,
                    &[total_tiles, b_off, 0, 0, 0, 0, 0, 0],
                    io_grid,
                );
                if idx + 1 < n_ops {
                    self.record_compute_barrier(cmd, rw_barrier);
                }
            }
            PlannedOp::SplitK {
                split_pipe,
                split_desc,
                reduce_pipe,
                reduce_desc,
                split_grid,
                reduce_grid,
                total_m,
                w_off,
                b_off,
                flags,
            } => {
                self.device
                    .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, split_pipe);
                self.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipelines.layout,
                    0,
                    &[split_desc],
                    &[],
                );
                for tap in 0..SPLIT_TAPS {
                    let pc = [
                        w_off + tap * SPLIT_TAP_WEIGHT_FLOATS,
                        tap * SPLIT_TAP_STRIDE_VEC4,
                        total_m,
                        tap,
                        0,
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
                    self.device
                        .cmd_dispatch(cmd, split_grid.0, split_grid.1, split_grid.2);
                }
                self.record_compute_barrier(cmd, vk::AccessFlags::SHADER_READ);
                let total_vec4 = total_m * 32;
                let rpc = [b_off, total_vec4, SPLIT_TAP_STRIDE_VEC4, flags, 0, 0, 0, 0];
                self.dispatch_compute(cmd, reduce_pipe, reduce_desc, &rpc, reduce_grid);
                if idx + 1 < n_ops {
                    self.record_compute_barrier(cmd, rw_barrier);
                }
            }
            PlannedOp::Single {
                pipeline,
                desc_set,
                grid,
                pc,
            } => {
                self.dispatch_compute(cmd, pipeline, desc_set, &pc, grid);
                let op = &self.plan.ops[idx];
                let needs_barrier = idx + 1 < n_ops
                    && (self.profile_enabled
                        || (use_coop_tower && matches!(op.kind, OpKind::Head { .. }))
                        || !matches!(
                            (op.kind, self.plan.ops[idx + 1].kind),
                            (OpKind::Head { .. }, OpKind::Head { .. })
                                | (OpKind::PolFc, OpKind::ValFc)
                        ));
                if needs_barrier {
                    self.record_compute_barrier(cmd, rw_barrier);
                }
            }
        }
    }

    unsafe fn dispatch_compute(
        &self,
        cmd: vk::CommandBuffer,
        pipeline: vk::Pipeline,
        desc_set: vk::DescriptorSet,
        pc: &[u32; 8],
        grid: (u32, u32, u32),
    ) {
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
            push_bytes(pc),
        );
        self.device.cmd_dispatch(cmd, grid.0, grid.1, grid.2);
    }
}

enum PlannedOp {
    Skip,
    Single {
        pipeline: vk::Pipeline,
        desc_set: vk::DescriptorSet,
        grid: (u32, u32, u32),
        pc: [u32; 8],
    },
    SplitK {
        split_pipe: vk::Pipeline,
        split_desc: vk::DescriptorSet,
        reduce_pipe: vk::Pipeline,
        reduce_desc: vk::DescriptorSet,
        split_grid: (u32, u32, u32),
        reduce_grid: (u32, u32, u32),
        total_m: u32,
        w_off: u32,
        b_off: u32,
        flags: u32,
    },
    Winograd {
        p_in: vk::Pipeline,
        p_gemm: vk::Pipeline,
        p_out: vk::Pipeline,
        d_in: vk::DescriptorSet,
        d_gemm: vk::DescriptorSet,
        d_out: vk::DescriptorSet,
        io_grid: (u32, u32, u32),
        gemm_grid: (u32, u32, u32),
        total_tiles: u32,
        wino_w16_off: u32,
        b_off: u32,
    },
}

impl PlannedOp {
    fn validate(&self, net: &VulkanNet) -> Result<(), String> {
        match *self {
            Self::Skip => Ok(()),
            Self::Single { grid, .. } => net.check_dispatch(grid.0, grid.1, grid.2),
            Self::SplitK {
                split_grid,
                reduce_grid,
                ..
            } => {
                net.check_dispatch(split_grid.0, split_grid.1, split_grid.2)?;
                net.check_dispatch(reduce_grid.0, reduce_grid.1, reduce_grid.2)
            }
            Self::Winograd {
                io_grid, gemm_grid, ..
            } => {
                net.check_dispatch(io_grid.0, io_grid.1, io_grid.2)?;
                net.check_dispatch(gemm_grid.0, gemm_grid.1, gemm_grid.2)
            }
        }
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
