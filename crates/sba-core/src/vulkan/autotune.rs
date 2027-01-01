// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! Per-GPU 3x3 tower kernel selection and first-launch autotuning cache.

use super::pipelines::{pipeline_cache_dir, Pipelines, CACHE_TMP_SEQ};
use super::{
    VulkanNet, FAST_TILE_M_LARGE, FAST_TILE_M_SMALL, FAST_TILE_N_LARGE, FAST_TILE_N_SMALL,
    SPLIT_MAX_BATCH,
};
use ash::vk;

/// Residual tower kernel path selected per batch bucket (autotuned on first
/// launch per GPU/driver and cached alongside the Vulkan pipeline cache).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TowerPath {
    SplitK,
    FastSmall,
    FastLarge,
    CoopMat,
    WinogradCoop,
}

impl TowerPath {
    pub(super) const AUTOTUNE_CANDIDATES: [Self; 5] = [
        Self::SplitK,
        Self::FastSmall,
        Self::FastLarge,
        Self::CoopMat,
        Self::WinogradCoop,
    ];

    pub(super) fn tag(self) -> &'static str {
        match self {
            Self::SplitK => "split",
            Self::FastSmall => "small",
            Self::FastLarge => "large",
            Self::CoopMat => "coop",
            Self::WinogradCoop => "wino_coop",
        }
    }

    pub(super) fn from_tag(s: &str) -> Option<Self> {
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

pub(super) const AUTOTUNE_BUCKET_COUNT: usize = 8;
pub(super) const AUTOTUNE_BATCHES: [usize; AUTOTUNE_BUCKET_COUNT] =
    [1, 8, 12, 16, 32, 64, 128, 256];

pub(super) fn autotune_bucket(n: usize) -> usize {
    match n {
        0..=4 => 0,
        5..=8 => 1,
        9..=12 => 2,
        13..=16 => 3,
        17..=48 => 4,
        49..=96 => 5,
        97..=192 => 6,
        _ => 7,
    }
}

pub(super) fn autotune_cache_path(
    props: &vk::PhysicalDeviceProperties,
    p: &Pipelines,
) -> std::path::PathBuf {
    let kernels = TowerPath::AUTOTUNE_CANDIDATES
        .into_iter()
        .filter(|&path| tower_path_supported(path, AUTOTUNE_BATCHES[0], p))
        .map(TowerPath::tag)
        .collect::<Vec<_>>()
        .join("-");
    pipeline_cache_dir().join(format!(
        "sba_vk_autotune_v4_{:04x}_{:04x}_{:08x}_{kernels}.txt",
        props.vendor_id, props.device_id, props.driver_version
    ))
}

pub(super) fn default_tower_table(p: &Pipelines) -> [TowerPath; AUTOTUNE_BUCKET_COUNT] {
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
            TowerPath::CoopMat,
            TowerPath::CoopMat,
        ]
    } else {
        [
            s,
            s,
            s,
            s,
            TowerPath::FastLarge,
            TowerPath::FastLarge,
            TowerPath::FastLarge,
            TowerPath::FastLarge,
        ]
    }
}

pub(super) fn tower_path_supported(path: TowerPath, n: usize, p: &Pipelines) -> bool {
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

pub(super) fn load_autotune_table(
    path: &std::path::Path,
    p: &Pipelines,
) -> Option<[TowerPath; AUTOTUNE_BUCKET_COUNT]> {
    let raw = std::fs::read_to_string(path).ok()?;
    let parts: Vec<&str> = raw.trim().split(',').collect();
    if parts.len() != AUTOTUNE_BUCKET_COUNT {
        return None;
    }
    let mut out = [TowerPath::FastLarge; AUTOTUNE_BUCKET_COUNT];
    for (i, s) in parts.iter().enumerate() {
        let tp = TowerPath::from_tag(s)?;
        if !tower_path_supported(tp, AUTOTUNE_BATCHES[i], p) {
            return None;
        }
        out[i] = tp;
    }
    Some(out)
}

pub(super) fn save_autotune_table(
    path: &std::path::Path,
    table: &[TowerPath; AUTOTUNE_BUCKET_COUNT],
) {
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

impl VulkanNet {
    pub(super) fn select_tower_path(&self, n: usize) -> TowerPath {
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

    pub(super) fn fast_variant_for_path(
        &self,
        path: TowerPath,
        n: usize,
    ) -> Option<(u32, u32, vk::Pipeline)> {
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

    pub(super) fn bench_tower_path(&self, n: usize, path: TowerPath) -> Option<u128> {
        let use_gpu_ts = self.query_pool.is_some() && self.timestamp_period > 0.0;
        let active_qp = use_gpu_ts.then_some(self.query_pool).flatten();
        self.record_slot_cmd(&self.runtime, self.cmd_buf, n, active_qp, false, Some(path))
            .ok()?;
        let submit = vk::SubmitInfo {
            command_buffer_count: 1,
            p_command_buffers: &self.cmd_buf,
            ..Default::default()
        };
        let mut ts_buf = if active_qp.is_some() {
            vec![0u64; self.query_count as usize]
        } else {
            Vec::new()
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
            let host_ns = t0.elapsed().as_nanos();
            let elapsed_ns = if let Some(qp) = active_qp {
                let got_ts = unsafe {
                    self.device
                        .get_query_pool_results(qp, 0, &mut ts_buf, vk::QueryResultFlags::TYPE_64)
                        .is_ok()
                };
                if got_ts && ts_buf.len() >= 2 {
                    let delta_ticks = ts_buf[ts_buf.len() - 1].saturating_sub(ts_buf[0]);
                    ((delta_ticks as f64) * (self.timestamp_period as f64)) as u128
                } else {
                    host_ns
                }
            } else {
                host_ns
            };
            if run > 0 && elapsed_ns < best_ns {
                best_ns = elapsed_ns;
            }
        }
        Some(best_ns)
    }

    pub(super) fn run_autotune(&mut self, cache_path: &std::path::Path) {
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
