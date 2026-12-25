// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! Native Vulkan/WGPU AlphaZero trainer (`sba_train`, opt-in `train` feature).
//!
//! Trains `sba_core::AzNet` directly on `Autodiff<DefaultBackend>` (Vulkan/DX12
//! via `burn/wgpu` by default, or CPU via `--no-default-features --features cpu,train`)
//! from the `.safetensors` game records produced by `sba_selfplay`, and writes
//! a PyTorch- and `VulkanNet`-compatible `.safetensors` checkpoint.
//!
//! Example:
//!   cargo run --release --features train --bin sba_train -- \
//!     --records-dir runs/iter01/games \
//!     --weights models/az_ultimate.safetensors \
//!     --out models/az_ultimate_next.safetensors \
//!     --epochs 5 --batch-size 256 --lr 1e-3

use burn::backend::Autodiff;
use burn::grad_clipping::GradientClippingConfig;
use burn::module::AutodiffModule;
use burn::optim::{AdamWConfig, GradientsParams, Optimizer};
use burn::tensor::activation::log_softmax;
use burn::tensor::{Tensor, TensorData};
use clap::Parser;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use sba_core::records::read_record;
use sba_core::{default_device, infer_arch, shape, AzNet, DefaultBackend};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

type TrainBackend = Autodiff<DefaultBackend>;

#[derive(Parser, Debug)]
#[command(
    name = "sba_train",
    about = "Native Vulkan/WGPU AlphaZero trainer for SBA (burn-autodiff)"
)]
struct Args {
    /// Directory containing self-play `*.safetensors` game records.
    #[arg(long)]
    records_dir: PathBuf,

    /// Optional starting `.safetensors` weights (fresh init if omitted).
    #[arg(long)]
    weights: Option<PathBuf>,

    /// Output `.safetensors` checkpoint path (written atomically).
    #[arg(long)]
    out: PathBuf,

    /// Residual trunk channels (used only when `--weights` is omitted).
    #[arg(long, default_value_t = 128)]
    channels: usize,

    /// Number of residual blocks (used only when `--weights` is omitted).
    #[arg(long, default_value_t = 5)]
    blocks: usize,

    /// Number of passes over the loaded replay positions.
    #[arg(long, default_value_t = 5)]
    epochs: usize,

    /// Mini-batch size.
    #[arg(long, default_value_t = 256)]
    batch_size: usize,

    /// Initial AdamW learning rate (linearly annealed down to 0.2 * lr).
    #[arg(long, default_value_t = 1e-3)]
    lr: f64,

    /// AdamW weight decay.
    #[arg(long, default_value_t = 1e-4)]
    weight_decay: f32,

    /// RNG seed for shuffling and D4 symmetry sampling.
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Disable D4 8-fold dihedral symmetry augmentation.
    #[arg(long, default_value_t = false)]
    no_augment: bool,
}

/// D4 transform `t in 0..8` matching `src/az/alphazero.py::_aug_state`:
/// maps source `(r, c)` on a 9x9 board to destination `(rr, cc)`.
#[inline]
fn d4_map(r: usize, c: usize, t: usize) -> (usize, usize) {
    match t {
        0 => (r, c),
        1 => (c, 8 - r),     // rot90(-1): 90 deg CW
        2 => (8 - r, 8 - c), // rot90(2): 180 deg
        3 => (8 - c, r),     // rot90(1): 90 deg CCW
        4 => (r, 8 - c),     // flip cols
        5 => (8 - r, c),     // flip rows
        6 => (c, r),         // main diagonal transpose
        _ => (8 - c, 8 - r), // anti-diagonal reflection
    }
}

/// Apply D4 transform `t` to a `[4, 9, 9]` spatial state and a macro-major
/// `[81]` policy vector (`m * 9 + i`), matching `alphazero.py::_aug_perms(9)`.
fn apply_d4(
    state_in: &[f32],
    pol_in: &[f32],
    t: usize,
    state_out: &mut [f32],
    pol_out: &mut [f32],
) {
    if t == 0 {
        state_out.copy_from_slice(state_in);
        pol_out.copy_from_slice(pol_in);
        return;
    }
    for ch in 0..4 {
        let base = ch * 81;
        for r in 0..9 {
            for c in 0..9 {
                let (rr, cc) = d4_map(r, c, t);
                state_out[base + rr * 9 + cc] = state_in[base + r * 9 + c];
            }
        }
    }
    for idx in 0..81 {
        let m = idx / 9;
        let cell = idx % 9;
        let r = (m / 3) * 3 + (cell / 3);
        let c = (m % 3) * 3 + (cell % 3);
        let (rr, cc) = d4_map(r, c, t);
        let dst_idx = ((rr / 3) * 3 + (cc / 3)) * 9 + ((rr % 3) * 3 + (cc % 3));
        pol_out[dst_idx] = pol_in[idx];
    }
}

struct Dataset {
    states: Vec<f32>, // N * 324
    policy: Vec<f32>, // N * 81
    z: Vec<f32>,      // N
}

impl Dataset {
    fn len(&self) -> usize {
        self.z.len()
    }

    fn load_dir(dir: &Path) -> Result<Self, String> {
        let mut files: Vec<PathBuf> = fs::read_dir(dir)
            .map_err(|e| format!("read_dir {}: {e}", dir.display()))?
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
            .collect();
        files.sort();
        if files.is_empty() {
            return Err(format!(
                "no .safetensors records found in {}",
                dir.display()
            ));
        }
        let mut states = Vec::new();
        let mut policy = Vec::new();
        let mut z = Vec::new();
        for f in &files {
            let rec = read_record(f).map_err(|e| format!("{}: {e}", f.display()))?;
            states.extend_from_slice(&rec.states);
            policy.extend_from_slice(&rec.policy);
            z.extend_from_slice(&rec.z);
        }
        Ok(Self { states, policy, z })
    }
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    fs::write(&tmp, bytes).map_err(|e| e.to_string())?;
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        e.to_string()
    })
}

fn run(args: Args) -> Result<(), String> {
    let t0 = Instant::now();
    let ds = Dataset::load_dir(&args.records_dir)?;
    let n = ds.len();
    if n == 0 {
        return Err(String::from("loaded dataset has 0 positions"));
    }

    let device = default_device();
    let mut model: AzNet<TrainBackend> = if let Some(wpath) = &args.weights {
        let bytes = fs::read(wpath).map_err(|e| format!("read {}: {e}", wpath.display()))?;
        let (ch, blk) = infer_arch(&bytes)?;
        let mut m = AzNet::new(&device, ch, blk);
        m.try_load_safetensors(&bytes, &device)?;
        eprintln!(
            "[sba_train] loaded weights {} (channels={ch}, blocks={blk})",
            wpath.display()
        );
        m
    } else {
        eprintln!(
            "[sba_train] fresh AzNet (channels={}, blocks={})",
            args.channels, args.blocks
        );
        AzNet::new(&device, args.channels, args.blocks)
    };

    let mut optim = AdamWConfig::new()
        .with_weight_decay(args.weight_decay)
        .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0)))
        .init();

    if !args.lr.is_finite() || args.lr <= 0.0 {
        return Err(format!("invalid learning rate: {}", args.lr));
    }
    if n < 2 {
        return Err(format!(
            "dataset has only {n} position(s); BatchNorm requires batch_size >= 2"
        ));
    }
    let batch_size = args.batch_size.max(2).min(n);
    let steps_per_epoch = n / batch_size;
    let total_steps = (args.epochs * steps_per_epoch.max(1)) as f64;
    let mut global_step = 0usize;
    let mut indices: Vec<usize> = (0..n).collect();
    let mut rng = StdRng::seed_from_u64(args.seed);

    let mut b_states = vec![0.0f32; batch_size * 324];
    let mut b_pol = vec![0.0f32; batch_size * 81];
    let mut b_mask_bias = vec![0.0f32; batch_size * 81];
    let mut b_z = vec![0.0f32; batch_size];
    const WIN_MASKS: [u16; 8] = [0o007, 0o070, 0o700, 0o111, 0o222, 0o444, 0o124, 0o421];
    let is_macro_won = |bits: u16| WIN_MASKS.iter().any(|&w| (bits & w) == w);

    eprintln!(
        "[sba_train] dataset={n} positions, epochs={}, batch_size={batch_size}, lr={}, augment={}",
        args.epochs, args.lr, !args.no_augment
    );

    for epoch in 0..args.epochs {
        let ep_t0 = Instant::now();
        indices.shuffle(&mut rng);
        let mut ep_lp_t = Tensor::<DefaultBackend, 1>::zeros(shape(&[1]), &device);
        let mut ep_lv_t = Tensor::<DefaultBackend, 1>::zeros(shape(&[1]), &device);
        let mut ep_steps = 0usize;

        for chunk in indices.chunks_exact(batch_size) {
            for (bi, &idx) in chunk.iter().enumerate() {
                let sym = if args.no_augment {
                    0
                } else {
                    rng.gen_range(0..8)
                };
                apply_d4(
                    &ds.states[idx * 324..(idx + 1) * 324],
                    &ds.policy[idx * 81..(idx + 1) * 81],
                    sym,
                    &mut b_states[bi * 324..(bi + 1) * 324],
                    &mut b_pol[bi * 81..(bi + 1) * 81],
                );
                // Derive exact legal-move mask from [4, 9, 9] planes (parity with alphazero.py)
                let st = &b_states[bi * 324..(bi + 1) * 324];
                let mut open_macro = [false; 9];
                let mut has_active = false;
                for m in 0..9 {
                    let (mr, mc) = (m / 3, m % 3);
                    let mut xb = 0u16;
                    let mut ob = 0u16;
                    for i in 0..9 {
                        let sp = (mr * 3 + i / 3) * 9 + (mc * 3 + i % 3);
                        if st[sp] > 0.5 {
                            xb |= 1u16 << i;
                        }
                        if st[81 + sp] > 0.5 {
                            ob |= 1u16 << i;
                        }
                        if st[3 * 81 + sp] > 0.5 {
                            has_active = true;
                        }
                    }
                    open_macro[m] = !(is_macro_won(xb) || is_macro_won(ob));
                }
                let row_bias = &mut b_mask_bias[bi * 81..(bi + 1) * 81];
                let mut any_legal = false;
                for m in 0..9 {
                    let (mr, mc) = (m / 3, m % 3);
                    for i in 0..9 {
                        let sp = (mr * 3 + i / 3) * 9 + (mc * 3 + i % 3);
                        let empty = st[sp] <= 0.5 && st[81 + sp] <= 0.5;
                        let in_active = !has_active || st[3 * 81 + sp] > 0.5;
                        let legal = empty && open_macro[m] && in_active;
                        if legal {
                            any_legal = true;
                            row_bias[m * 9 + i] = 0.0;
                        } else {
                            row_bias[m * 9 + i] = -1.0e9;
                        }
                    }
                }
                if !any_legal {
                    row_bias.fill(0.0);
                }
                b_z[bi] = ds.z[idx];
            }

            let x = Tensor::<TrainBackend, 4>::from_data(
                TensorData::new(b_states.clone(), shape(&[batch_size, 4, 9, 9])),
                &device,
            );
            let target_p = Tensor::<TrainBackend, 2>::from_data(
                TensorData::new(b_pol.clone(), shape(&[batch_size, 81])),
                &device,
            );
            let mask_bias = Tensor::<TrainBackend, 2>::from_data(
                TensorData::new(b_mask_bias.clone(), shape(&[batch_size, 81])),
                &device,
            );
            let target_z = Tensor::<TrainBackend, 1>::from_data(
                TensorData::new(b_z.clone(), shape(&[batch_size])),
                &device,
            );

            let (pred_p, pred_v) = model.forward(x);
            let logp = log_softmax(pred_p + mask_bias, 1);
            let safe_logp = logp.mask_fill(target_p.clone().lower_equal_elem(0.0), 0.0);
            let loss_p = (target_p * safe_logp).sum_dim(1).mean().neg();
            let diff = pred_v.squeeze::<1>(1) - target_z;
            let loss_v = diff.clone().mul(diff).mean();
            let loss = loss_p.clone() + loss_v.clone();

            // Accumulate detached inner tensors on-device to avoid per-step GPU->CPU syncs.
            ep_lp_t = ep_lp_t + loss_p.inner();
            ep_lv_t = ep_lv_t + loss_v.inner();

            let grads = loss.backward();
            let grads = GradientsParams::from_grads(grads, &model);
            let step_lr = args.lr * (1.0 - (global_step as f64) / total_steps).max(0.2);
            model = optim.step(step_lr, model, grads);

            global_step += 1;
            ep_steps += 1;
        }

        let denom = ep_steps.max(1) as f64;
        let ep_lp = ep_lp_t
            .into_data()
            .to_vec::<f32>()
            .ok()
            .and_then(|v| v.first().copied())
            .unwrap_or(0.0) as f64;
        let ep_lv = ep_lv_t
            .into_data()
            .to_vec::<f32>()
            .ok()
            .and_then(|v| v.first().copied())
            .unwrap_or(0.0) as f64;
        eprintln!(
            "[sba_train] epoch {}/{}: loss={:.4} (p={:.4}, v={:.4}) in {:.2}s",
            epoch + 1,
            args.epochs,
            (ep_lp + ep_lv) / denom,
            ep_lp / denom,
            ep_lv / denom,
            ep_t0.elapsed().as_secs_f64()
        );
    }

    let eval_model = model.valid();
    let blob = eval_model.try_save_safetensors()?;
    write_atomic(&args.out, &blob)?;
    eprintln!(
        "[sba_train] saved {} ({} bytes) in {:.2}s",
        args.out.display(),
        blob.len(),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn main() {
    let args = Args::parse();
    if let Err(e) = run(args) {
        eprintln!("[sba_train] error: {e}");
        std::process::exit(1);
    }
}
