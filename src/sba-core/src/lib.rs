// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! sba-core — the Rust core: net.rs (AZNet/weights), records.rs (record format),
//! tree.rs (PUCT tree), wave.rs (search engine), runner.rs (self-play), worker.rs
//! (batched inference), search.rs (re-export shim). Bins: bench_burn, sba_selfplay,
//! sba_debug.

pub mod c_engines;
pub mod cpu_simd;
#[cfg(any(feature = "wgpu", feature = "cpu"))]
pub mod net;
pub mod records;
pub mod runner;
pub mod search;
pub mod tree;
#[cfg(feature = "vulkan")]
pub mod vulkan;
pub mod wave;
pub mod weights;
pub mod worker;

#[cfg(any(feature = "wgpu", feature = "cpu"))]
pub use net::{infer_arch, shape, AzNet, ResBlock};

/// Decode little-endian f32 bytes into a Vec<f32> (backend-agnostic helper).
pub fn read_f32s(bytes: &[u8]) -> Vec<f32> {
    assert!(
        bytes.len().is_multiple_of(4),
        "f32 byte length must be a multiple of 4"
    );
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect()
}

#[cfg(all(
    not(feature = "vulkan"),
    not(feature = "simd"),
    not(feature = "wgpu"),
    not(feature = "cpu")
))]
compile_error!("enable at least one backend feature: vulkan (default), simd, wgpu, or cpu");

#[cfg(feature = "wgpu")]
pub type DefaultBackend = burn::backend::Wgpu;
#[cfg(all(not(feature = "wgpu"), feature = "cpu"))]
pub type DefaultBackend = burn::backend::Candle<f32, i64>;

/// The device the selected burn backend starts on (wgpu default adapter / cpu).
#[cfg(any(feature = "wgpu", feature = "cpu"))]
pub fn default_device() -> <DefaultBackend as burn::tensor::backend::Backend>::Device {
    #[cfg(feature = "wgpu")]
    {
        burn::backend::wgpu::WgpuDevice::default()
    }
    #[cfg(all(not(feature = "wgpu"), feature = "cpu"))]
    {
        burn::backend::candle::CandleDevice::Cpu
    }
}
