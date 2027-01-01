// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! Pure-Rust native Vulkan AlphaZero trainer (`sba_train`, zero burn / PyTorch).
//!
//! Supports two modes:
//! 1. **Offline training** (`--records-dir <DIR>`): trains on existing
//!    `.safetensors` game records produced by `sba_selfplay`.
//! 2. **End-to-end self-play + training loop** (`--selfplay-games <N>`): runs
//!    multi-threaded `VulkanNet` self-play, absorbs positions into a sliding
//!    FIFO replay buffer, applies D4 8-fold symmetry augmentation + exact legal
//!    move masking, trains on `VulkanTrainer` (preserving AdamW momentum across
//!    rounds), atomically saves `.safetensors`, and hot-reloads folded weights
//!    into the next round's `VulkanNet` in memory.
//!
//! Examples:
//!   # End-to-end pure-Rust self-play + Vulkan training:
//!   sba_train --selfplay-games 1000 --round-games 64 --sims 200 --threads 8 \
//!     --out models/az_ultimate_next.safetensors
//!
//!   # Offline training on existing records:
//!   sba_train --records-dir runs/iter01/games \
//!     --weights models/az_ultimate.safetensors \
//!     --out models/az_ultimate_next.safetensors --epochs 5 --batch-size 256

use clap::{Parser, ValueEnum};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use sba_core::records::{read_record, GameRecord};
use sba_core::vulkan::{TrainStepConfig, VulkanNet, VulkanTrainer};
use sba_core::weights::{load_unfolded, RawAzNetWeights};
use sba_core::{search, worker};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum PolicyLossArg {
    Kl,
    Ce,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum ValueTargetArg {
    Terminal,
    RootMean,
}

impl From<ValueTargetArg> for search::ValueTarget {
    fn from(arg: ValueTargetArg) -> Self {
        match arg {
            ValueTargetArg::Terminal => search::ValueTarget::Terminal,
            ValueTargetArg::RootMean => search::ValueTarget::RootMean,
        }
    }
}

#[derive(Parser, Debug)]
#[command(
    name = "sba_train",
    about = "Pure-Rust native Vulkan AlphaZero self-play & training loop (zero burn / PyTorch)"
)]
struct Args {
    /// Offline mode: directory containing self-play `*.safetensors` game records.
    #[arg(long)]
    records_dir: Option<PathBuf>,

    /// End-to-end mode: total self-play games to generate and train on.
    #[arg(long, default_value_t = 0)]
    selfplay_games: usize,

    /// Optional starting `.safetensors` weights (fresh Kaiming init if omitted).
    #[arg(long)]
    weights: Option<PathBuf>,

    /// Output `.safetensors` checkpoint path (written atomically after each round).
    #[arg(long)]
    out: PathBuf,

    /// Optional directory to also save generated self-play game records.
    #[arg(long)]
    save_records_dir: Option<PathBuf>,

    /// Residual trunk channels (used only when `--weights` is omitted).
    #[arg(long, default_value_t = 128)]
    channels: usize,

    /// Number of residual blocks (used only when `--weights` is omitted).
    #[arg(long, default_value_t = 5)]
    blocks: usize,

    // ---- Self-play loop parameters ----
    /// Self-play games per round before running a GPU training burst & hot-reloading weights.
    #[arg(long, default_value_t = 64)]
    round_games: usize,

    /// MCTS simulations per move during self-play.
    #[arg(long, default_value_t = 200)]
    sims: u32,

    /// Per-tree leaf-parallel wave size (0 = adaptive from --sims).
    #[arg(long, default_value_t = 0)]
    wave_size: usize,

    /// Concurrent self-play game threads sharing the batched VulkanNet worker.
    #[arg(long, default_value_t = 8)]
    threads: usize,

    /// Sliding FIFO replay buffer capacity (positions).
    #[arg(long, default_value_t = 200_000)]
    replay_cap: usize,

    /// Gradient steps per newly generated self-play game.
    #[arg(long, default_value_t = 2.0)]
    steps_per_game: f64,

    /// Exploration temperature cutoff ply (temp=1.0 for ply < temp_moves, then temp_min).
    #[arg(long, default_value_t = 16)]
    temp_moves: usize,

    /// Post-cutoff sampling temperature.
    #[arg(long, default_value_t = 0.05)]
    temp_min: f32,

    /// PUCT exploration constant.
    #[arg(long, default_value_t = 1.5)]
    c_puct: f32,

    /// Root Dirichlet noise mixing weight.
    #[arg(long, default_value_t = 0.25)]
    dirichlet_eps: f32,

    /// Value target source for self-play games.
    #[arg(long, value_enum, default_value_t = ValueTargetArg::Terminal)]
    value_target: ValueTargetArg,

    // ---- Optimizer & training parameters ----
    /// Offline mode: number of passes over the loaded replay positions.
    #[arg(long, default_value_t = 5)]
    epochs: usize,

    /// Mini-batch size (must be >= 2 for BatchNorm).
    #[arg(long, default_value_t = 256)]
    batch_size: usize,

    /// Initial AdamW learning rate (linearly annealed down to 0.2 * lr).
    #[arg(long, default_value_t = 1e-3)]
    lr: f32,

    /// AdamW decoupled weight decay.
    #[arg(long, default_value_t = 1e-4)]
    weight_decay: f32,

    /// Global L2 gradient norm clipping threshold (0.0 disables clipping, matching alphazero.py).
    #[arg(long, default_value_t = 0.0)]
    max_grad_norm: f32,

    /// Policy loss formulation: KL divergence (default) or cross-entropy.
    #[arg(long, value_enum, default_value_t = PolicyLossArg::Kl)]
    policy_loss: PolicyLossArg,

    /// RNG seed for self-play, shuffling, and D4 symmetry sampling.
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
    for (idx, &val) in pol_in.iter().enumerate().take(81) {
        let m = idx / 9;
        let cell = idx % 9;
        let r = (m / 3) * 3 + (cell / 3);
        let c = (m % 3) * 3 + (cell % 3);
        let (rr, cc) = d4_map(r, c, t);
        let dst_idx = ((rr / 3) * 3 + (cc / 3)) * 9 + ((rr % 3) * 3 + (cc % 3));
        pol_out[dst_idx] = val;
    }
}

/// Derive exact legal-move mask bias (`0.0` legal, `-1e9` illegal) from `[4, 9, 9]` planes.
fn compute_legal_mask_bias(st: &[f32], row_bias: &mut [f32]) {
    const WIN_MASKS: [u16; 8] = [0o007, 0o070, 0o700, 0o111, 0o222, 0o444, 0o124, 0o421];
    let is_macro_won = |bits: u16| WIN_MASKS.iter().any(|&w| (bits & w) == w);

    let mut open_macro = [false; 9];
    let mut has_active = false;
    for (m, open) in open_macro.iter_mut().enumerate() {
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
        *open = !(is_macro_won(xb) || is_macro_won(ob));
    }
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
}

struct BatchScratch {
    states: Vec<f32>,
    pol: Vec<f32>,
    mask_bias: Vec<f32>,
    z: Vec<f32>,
}

impl BatchScratch {
    fn new(batch_size: usize) -> Self {
        Self {
            states: vec![0.0f32; batch_size * 324],
            pol: vec![0.0f32; batch_size * 81],
            mask_bias: vec![0.0f32; batch_size * 81],
            z: vec![0.0f32; batch_size],
        }
    }
}

/// Fixed-capacity sliding FIFO replay buffer storing `(state[324], policy[81], z)`.
struct ReplayBuffer {
    cap: usize,
    len: usize,
    head: usize,
    states: Vec<f32>,
    policy: Vec<f32>,
    z: Vec<f32>,
}

impl ReplayBuffer {
    fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1),
            len: 0,
            head: 0,
            states: Vec::new(),
            policy: Vec::new(),
            z: Vec::new(),
        }
    }

    fn len(&self) -> usize {
        self.len
    }

    fn push_record(&mut self, rec: &GameRecord) {
        let n = rec.z.len();
        for i in 0..n {
            let st = &rec.states[i * 324..(i + 1) * 324];
            let po = &rec.policy[i * 81..(i + 1) * 81];
            let zv = rec.z[i];
            if self.len < self.cap {
                self.states.extend_from_slice(st);
                self.policy.extend_from_slice(po);
                self.z.push(zv);
                self.len += 1;
                self.head = self.len % self.cap;
            } else {
                let slot = self.head;
                self.states[slot * 324..(slot + 1) * 324].copy_from_slice(st);
                self.policy[slot * 81..(slot + 1) * 81].copy_from_slice(po);
                self.z[slot] = zv;
                self.head = (self.head + 1) % self.cap;
            }
        }
    }

    fn load_dir(dir: &Path, cap: usize) -> Result<Self, String> {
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
        let mut buf = Self::new(cap);
        for f in &files {
            let rec = read_record(f).map_err(|e| format!("{}: {e}", f.display()))?;
            buf.push_record(&rec);
        }
        Ok(buf)
    }

    fn fill_batch(
        &self,
        indices: &[usize],
        augment: bool,
        rng: &mut StdRng,
        out: &mut BatchScratch,
    ) {
        for (bi, &idx) in indices.iter().enumerate() {
            let sym = if augment { rng.gen_range(0..8) } else { 0 };
            apply_d4(
                &self.states[idx * 324..(idx + 1) * 324],
                &self.policy[idx * 81..(idx + 1) * 81],
                sym,
                &mut out.states[bi * 324..(bi + 1) * 324],
                &mut out.pol[bi * 81..(bi + 1) * 81],
            );
            compute_legal_mask_bias(
                &out.states[bi * 324..(bi + 1) * 324],
                &mut out.mask_bias[bi * 81..(bi + 1) * 81],
            );
            out.z[bi] = self.z[idx];
        }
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

fn load_or_init_weights(args: &Args) -> Result<RawAzNetWeights, String> {
    if let Some(wpath) = &args.weights {
        let bytes = fs::read(wpath).map_err(|e| format!("read {}: {e}", wpath.display()))?;
        let raw = load_unfolded(&bytes)?;
        eprintln!(
            "[sba_train] loaded weights {} (channels={}, blocks={})",
            wpath.display(),
            raw.channels,
            raw.blocks
        );
        Ok(raw)
    } else {
        eprintln!(
            "[sba_train] fresh AzNet (channels={}, blocks={}, seed={})",
            args.channels, args.blocks, args.seed
        );
        Ok(RawAzNetWeights::new_random(
            args.channels,
            args.blocks,
            args.seed,
        ))
    }
}

fn run_selfplay_round(
    weights: &RawAzNetWeights,
    n_games: usize,
    game_offset: usize,
    args: &Args,
) -> Result<(Vec<GameRecord>, [usize; 3]), String> {
    let folded = weights.fold()?;
    let net = VulkanNet::from_weights(&folded)?;
    let (handle, _stats) = worker::spawn_net(net);

    let wave_size = if args.wave_size == 0 {
        search::adaptive_wave_size(args.sims)
    } else {
        args.wave_size
    };
    let limits = search::SearchLimits {
        sims: args.sims,
        c_puct: args.c_puct,
        dirichlet_eps: args.dirichlet_eps,
        batch_size: wave_size,
        fpu_reduction: search::default_fpu_reduction(),
    };
    let value_target: search::ValueTarget = args.value_target.into();

    let next = AtomicUsize::new(0);
    let results: Mutex<Vec<GameRecord>> = Mutex::new(Vec::with_capacity(n_games));
    let wld = [
        AtomicUsize::new(0),
        AtomicUsize::new(0),
        AtomicUsize::new(0),
    ];
    let first_err: Mutex<Option<String>> = Mutex::new(None);
    let n_threads = args.threads.max(1).min(n_games.max(1));

    std::thread::scope(|s| {
        for _ in 0..n_threads {
            let mut h = handle.clone();
            let limits_ref = &limits;
            let next_ref = &next;
            let results_ref = &results;
            let wld_ref = &wld;
            let err_ref = &first_err;
            s.spawn(move || loop {
                if err_ref.lock().unwrap().is_some() {
                    break;
                }
                let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                if idx >= n_games {
                    break;
                }
                let abs_idx = game_offset + idx;
                let mut rng = StdRng::seed_from_u64(
                    args.seed
                        .wrapping_add((abs_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                );
                let out = search::play_game_with_schedule(
                    sba_game::SbaGame::fresh(),
                    &mut h,
                    limits_ref,
                    1.0,
                    args.temp_moves,
                    args.temp_min,
                    value_target,
                    &mut rng,
                );
                match out {
                    Ok(mut outcome) => {
                        outcome.record.meta.seed = abs_idx as u64;
                        match outcome.result.as_str() {
                            "X" => wld_ref[0].fetch_add(1, Ordering::Relaxed),
                            "O" => wld_ref[1].fetch_add(1, Ordering::Relaxed),
                            _ => wld_ref[2].fetch_add(1, Ordering::Relaxed),
                        };
                        if let Some(dir) = &args.save_records_dir {
                            if let Err(e) = outcome.record.write(dir, abs_idx) {
                                *err_ref.lock().unwrap() = Some(format!("write record: {e}"));
                                break;
                            }
                        }
                        results_ref.lock().unwrap().push(outcome.record);
                    }
                    Err(e) => {
                        *err_ref.lock().unwrap() = Some(e);
                        break;
                    }
                }
            });
        }
    });
    drop(handle);

    if let Some(e) = first_err.into_inner().unwrap() {
        return Err(e);
    }
    let recs = results.into_inner().unwrap();
    let counts = [
        wld[0].load(Ordering::Relaxed),
        wld[1].load(Ordering::Relaxed),
        wld[2].load(Ordering::Relaxed),
    ];
    Ok((recs, counts))
}

fn run_offline(args: &Args, dir: &Path) -> Result<(), String> {
    let t0 = Instant::now();
    let replay = ReplayBuffer::load_dir(dir, usize::MAX)?;
    let n = replay.len();
    if n < 2 {
        return Err(format!(
            "dataset has only {n} position(s); BatchNorm requires batch_size >= 2"
        ));
    }
    let raw = load_or_init_weights(args)?;
    let batch_size = args.batch_size.max(2).min(n);
    let mut trainer = VulkanTrainer::new(&raw, batch_size)?;
    eprintln!(
        "[sba_train] VulkanTrainer on {} | offline dataset={n}, epochs={}, batch_size={batch_size}, lr={}, loss={:?}, augment={}",
        trainer.device_name(),
        args.epochs,
        args.lr,
        args.policy_loss,
        !args.no_augment
    );

    let steps_per_epoch = (n / batch_size).max(1);
    let total_steps = (args.epochs * steps_per_epoch) as f32;
    let mut global_step = 0usize;
    let mut indices: Vec<usize> = (0..n).collect();
    let mut rng = StdRng::seed_from_u64(args.seed);

    let mut batch = BatchScratch::new(batch_size);

    for epoch in 0..args.epochs {
        let ep_t0 = Instant::now();
        indices.shuffle(&mut rng);
        let mut ep_lp = 0.0f64;
        let mut ep_lv = 0.0f64;
        let mut ep_steps = 0usize;

        for chunk in indices.chunks_exact(batch_size) {
            replay.fill_batch(chunk, !args.no_augment, &mut rng, &mut batch);
            let step_lr = args.lr * (1.0 - (global_step as f32) / total_steps).max(0.2);
            let cfg = TrainStepConfig {
                lr: step_lr,
                weight_decay: args.weight_decay,
                max_grad_norm: args.max_grad_norm,
                policy_kl: args.policy_loss == PolicyLossArg::Kl,
                ..TrainStepConfig::default()
            };
            let (lp, lv) =
                trainer.train_step(&batch.states, &batch.pol, &batch.mask_bias, &batch.z, cfg)?;
            ep_lp += lp as f64;
            ep_lv += lv as f64;
            global_step += 1;
            ep_steps += 1;
        }
        let denom = ep_steps.max(1) as f64;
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

    let updated = trainer.download_weights()?;
    let blob = updated.save_safetensors()?;
    write_atomic(&args.out, &blob)?;
    eprintln!(
        "[sba_train] saved {} ({} bytes) in {:.2}s",
        args.out.display(),
        blob.len(),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn run_end_to_end(args: &Args) -> Result<(), String> {
    let t0 = Instant::now();
    if let Some(dir) = &args.save_records_dir {
        fs::create_dir_all(dir).map_err(|e| format!("create_dir_all {}: {e}", dir.display()))?;
    }
    let mut raw = load_or_init_weights(args)?;
    let mut replay = if let Some(dir) = &args.records_dir {
        let r = ReplayBuffer::load_dir(dir, args.replay_cap)?;
        eprintln!(
            "[sba_train] seeded replay buffer with {} positions from {}",
            r.len(),
            dir.display()
        );
        r
    } else {
        ReplayBuffer::new(args.replay_cap)
    };

    let batch_size = args.batch_size.max(2);
    let mut trainer = VulkanTrainer::new(&raw, batch_size)?;
    eprintln!(
        "[sba_train] end-to-end Vulkan loop on {} | total_games={}, round_games={}, sims={}, threads={}, batch_size={}, replay_cap={}",
        trainer.device_name(),
        args.selfplay_games,
        args.round_games,
        args.sims,
        args.threads,
        batch_size,
        args.replay_cap
    );

    let est_total_steps = ((args.selfplay_games as f64) * args.steps_per_game)
        .round()
        .max(1.0) as f32;
    let mut rng = StdRng::seed_from_u64(args.seed ^ 0x5A5A_A5A5);
    let mut sample_idx = vec![0usize; batch_size];
    let mut batch = BatchScratch::new(batch_size);

    let mut games_done = 0usize;
    let mut round = 0usize;
    let mut global_step = 0usize;

    while games_done < args.selfplay_games {
        round += 1;
        let this_round = args
            .round_games
            .max(1)
            .min(args.selfplay_games - games_done);

        // 1. Self-play burst using in-memory folded weights.
        let sp_t0 = Instant::now();
        let (records, wld) = run_selfplay_round(&raw, this_round, games_done, args)?;
        let sp_secs = sp_t0.elapsed().as_secs_f64();
        let mut new_pos = 0usize;
        for rec in &records {
            new_pos += rec.z.len();
            replay.push_record(rec);
        }
        games_done += this_round;

        // 2. Vulkan GPU training burst (preserving AdamW momentum across rounds).
        let tr_t0 = Instant::now();
        let n_steps = ((this_round as f64) * args.steps_per_game).round().max(1.0) as usize;
        let mut sum_lp = 0.0f64;
        let mut sum_lv = 0.0f64;
        let mut ran_steps = 0usize;
        let mut last_lr = args.lr;

        if replay.len() >= batch_size {
            for _ in 0..n_steps {
                for slot in &mut sample_idx {
                    *slot = rng.gen_range(0..replay.len());
                }
                replay.fill_batch(&sample_idx, !args.no_augment, &mut rng, &mut batch);
                let step_lr = args.lr * (1.0 - (global_step as f32) / est_total_steps).max(0.2);
                last_lr = step_lr;
                let cfg = TrainStepConfig {
                    lr: step_lr,
                    weight_decay: args.weight_decay,
                    max_grad_norm: args.max_grad_norm,
                    policy_kl: args.policy_loss == PolicyLossArg::Kl,
                    ..TrainStepConfig::default()
                };
                let (lp, lv) = trainer.train_step(
                    &batch.states,
                    &batch.pol,
                    &batch.mask_bias,
                    &batch.z,
                    cfg,
                )?;
                sum_lp += lp as f64;
                sum_lv += lv as f64;
                global_step += 1;
                ran_steps += 1;
            }
            // 3. Download updated weights & atomically save checkpoint.
            raw = trainer.download_weights()?;
            let blob = raw.save_safetensors()?;
            write_atomic(&args.out, &blob)?;
        }
        let tr_secs = tr_t0.elapsed().as_secs_f64();
        let denom = ran_steps.max(1) as f64;
        eprintln!(
            "[sba_train] round {round:03} | games {games_done}/{} (X:{} O:{} D:{}, +{new_pos} pos, replay={}) | sp={sp_secs:.2}s ({:.0} pos/s) | train {ran_steps} steps in {tr_secs:.2}s | loss={:.4} (p={:.4}, v={:.4}) lr={last_lr:.2e}",
            args.selfplay_games,
            wld[0],
            wld[1],
            wld[2],
            replay.len(),
            (new_pos as f64) / sp_secs.max(1e-6),
            (sum_lp + sum_lv) / denom,
            sum_lp / denom,
            sum_lv / denom,
        );
    }

    // Ensure final checkpoint exists even if total replay never reached batch_size.
    if !args.out.exists() {
        let blob = raw.save_safetensors()?;
        write_atomic(&args.out, &blob)?;
    }
    eprintln!(
        "[sba_train] finished {} games, {} optimizer steps -> {} in {:.2}s",
        games_done,
        global_step,
        args.out.display(),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn run(args: Args) -> Result<(), String> {
    if !args.lr.is_finite() || args.lr <= 0.0 {
        return Err(format!("invalid learning rate: {}", args.lr));
    }
    if args.selfplay_games > 0 {
        run_end_to_end(&args)
    } else if let Some(dir) = &args.records_dir {
        run_offline(&args, dir)
    } else {
        Err(String::from(
            "specify either --selfplay-games <N> (end-to-end) or --records-dir <DIR> (offline)",
        ))
    }
}

fn main() {
    let args = Args::parse();
    if let Err(e) = run(args) {
        eprintln!("[sba_train] error: {e}");
        std::process::exit(1);
    }
}
