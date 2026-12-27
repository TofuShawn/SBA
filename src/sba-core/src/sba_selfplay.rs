// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! sba_selfplay — root-parallel self-play orchestration: clap args -> model load ->
//! batched inference worker -> N game threads -> one JSONL event per stdout line and
//! one record per game (g%05d.safetensors); diagnostics go to stderr only.
//! Stream: start -> (game_done|batch_stats)* -> (error -> nonzero exit | clean exit).
//! Exit codes: 0 ok, 2 bad --game-type, 3 weights failure, 4 game/record/runtime failure.
//! RAW LOGITS contract: the worker replies with raw logits; softmax is in search.
//! Backend: native Vulkan (`sba_core::vulkan::VulkanNet`, D77) is enabled by
//! default inside the same batching worker; `--no-default-features --features
//! cpu` (or `wgpu`) switches to burn — same events, same seeded determinism.

use clap::{ArgAction, Parser, ValueEnum};
use rand::SeedableRng;
use sba_core::c_engines::CSearchOpts;
#[cfg(all(not(feature = "vulkan"), not(feature = "simd")))]
use sba_core::net::{infer_arch, AzNet};
#[cfg(all(not(feature = "vulkan"), not(feature = "simd")))]
use sba_core::{default_device, DefaultBackend};
use sba_core::{search, worker};
use sha2::{Digest, Sha256};

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum Mode {
    Network,
    PureMcts,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum ValueTargetArg {
    RootMean,
    Terminal,
}

impl From<ValueTargetArg> for search::ValueTarget {
    fn from(arg: ValueTargetArg) -> Self {
        match arg {
            ValueTargetArg::RootMean => search::ValueTarget::RootMean,
            ValueTargetArg::Terminal => search::ValueTarget::Terminal,
        }
    }
}

#[derive(Parser)]
struct Args {
    #[arg(long)]
    weights: Option<std::path::PathBuf>,
    #[arg(long)]
    out: std::path::PathBuf,
    #[arg(long)]
    games: usize,
    #[arg(long, default_value_t = 800)]
    sims: u32,
    /// Per-tree leaf-parallel wave size (0 = adaptive from --sims: 16/32/64/128;
    /// multiple concurrent game threads still coalesce up to 256 on the GPU).
    #[arg(long, default_value_t = 0)]
    wave_size: usize,
    #[arg(long, default_value_t = 8)]
    threads: usize,
    #[arg(long, default_value_t = 0)]
    seed_base: u64,
    /// First absolute round index for the record names — the K-process
    /// split (the Python bridge spawns K exes with disjoint slices) passes
    /// k*games_per_proc so every g%05d name is globally unique inside the
    /// shared out dir. Games/seeds are unaffected (seeds still come from
    /// --seed-base alone); 0 keeps the historical single-process naming.
    #[arg(long, default_value_t = 0)]
    start_idx: usize,
    #[arg(long, default_value = "ultimate")]
    game_type: String,
    #[arg(long, value_enum, default_value_t = Mode::Network)]
    mode: Mode,
    #[arg(long, value_enum, default_value_t = ValueTargetArg::RootMean)]
    value_target: ValueTargetArg,
    #[arg(long, default_value_t = 1.5)]
    c_puct: f32,
    #[arg(long, default_value_t = 0.25)]
    dirichlet_eps: f32,
    #[arg(long, default_value_t = 1.0)]
    temp_start: f32,
    #[arg(long, default_value_t = 1.0)]
    temp_end: f32,
    #[arg(long, default_value_t = 0.05)]
    temp_min: f32,
    /// Per-ply exploration cutoff: sample at temp=1.0 for ply < temp_moves,
    /// then temp_min (0 keeps legacy per-game temp_start->temp_end).
    #[arg(long, default_value_t = 0)]
    temp_moves: usize,
    #[arg(long, default_value_t = 1.4)]
    uct_c: f64,
    #[arg(long, default_value_t = true, action = ArgAction::Set)]
    dynamic_uct: bool,
    #[arg(long, default_value_t = true, action = ArgAction::Set)]
    rollout_heuristic: bool,
    #[arg(long, default_value_t = true, action = ArgAction::Set)]
    symmetry: bool,
    #[arg(long, default_value_t = false, action = ArgAction::Set)]
    use_pattern: bool,
}

/// One JSONL line on stdout (serde_json values never contain newlines;
/// println! holds the stdout lock per line, so concurrent game threads
/// cannot interleave mid-line).
fn event(v: serde_json::Value) {
    println!("{v}");
}

/// Diagnose on stderr AND emit the `error` JSONL event on stdout (a stdout
/// consumer must see the stream terminate with an error, not just stop),
/// then exit. `code` is 3 (weights read/parse) or 4 (game/record runtime).
fn fail(code: i32, message: &str) -> ! {
    eprintln!("{message}");
    event(serde_json::json!({
        "type": "error",
        "message": message,
    }));
    std::process::exit(code);
}

fn main() {
    let args = Args::parse();
    // validate the game type BEFORE any GPU work (exit code 2)
    if args.game_type != "ultimate" {
        eprintln!(
            "sba_selfplay supports --game-type ultimate only (got '{}')",
            args.game_type
        );
        std::process::exit(2);
    }
    if args.sims == 0
        || args.threads == 0
        || !(0.0..=1.0).contains(&args.dirichlet_eps)
        || !args.c_puct.is_finite()
        || args.c_puct < 0.0
        || !args.uct_c.is_finite()
        || args.uct_c < 0.0
        || !args.temp_start.is_finite()
        || args.temp_start < 0.0
        || !args.temp_end.is_finite()
        || args.temp_end < 0.0
        || !args.temp_min.is_finite()
        || args.temp_min < 0.0
    {
        eprintln!(
            "invalid arguments: sims={}, threads={}, dirichlet_eps={}, c_puct={}, uct_c={}, temp_start={}, temp_end={}, temp_min={}",
            args.sims, args.threads, args.dirichlet_eps, args.c_puct, args.uct_c, args.temp_start, args.temp_end, args.temp_min
        );
        std::process::exit(2);
    }
    let value_target: search::ValueTarget = args.value_target.into();
    let started = std::time::Instant::now();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let done = std::sync::atomic::AtomicUsize::new(0);
    let total_moves = std::sync::atomic::AtomicUsize::new(0);

    if args.mode == Mode::PureMcts {
        let c_opts = CSearchOpts {
            uct_c: args.uct_c,
            dynamic_uct: i32::from(args.dynamic_uct),
            rollout_heuristic: i32::from(args.rollout_heuristic),
            micro_tablebase: 1,
            symmetry: i32::from(args.symmetry),
            use_pattern: i32::from(args.use_pattern),
        };
        let weights_sha = String::from("pure-mcts");
        event(serde_json::json!({
            "type": "start", "games": args.games, "threads": args.threads,
            "sims": args.sims, "seed_base": args.seed_base,
            "start_idx": args.start_idx,
            "mode": "pure-mcts",
            "device": "cpu-c-mcts",
            "weights_sha": weights_sha,
        }));
        run_threads(
            &args,
            &next,
            &done,
            &total_moves,
            &started,
            &weights_sha,
            None,
            |temp, rng| {
                search::play_game_pure_mcts_with_schedule(
                    sba_game::SbaGame::fresh(),
                    args.sims,
                    &c_opts,
                    temp,
                    args.temp_moves,
                    args.temp_min,
                    value_target,
                    rng,
                )
            },
        );
        return;
    }

    let weights_path = args.weights.as_ref().unwrap_or_else(|| {
        eprintln!("--weights is required when --mode network");
        std::process::exit(2);
    });
    let weights_bytes = match std::fs::read(weights_path) {
        Ok(b) => b,
        Err(e) => fail(
            3,
            &format!("cannot read weights {}: {e}", weights_path.display()),
        ),
    };
    let weights_sha: String = Sha256::digest(&weights_bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    // Backend selection: with the `vulkan` feature the model is the native
    // Vulkan engine (weights folded by `weights::load_folded`); otherwise the
    // burn/wgpu AzNet. Weight problems stay exit code 3; a Vulkan device/driver
    // failure is a runtime failure (exit 4), still before any `start` event.
    #[cfg(feature = "vulkan")]
    let (handle, stats, dev_name) = {
        let folded = match sba_core::weights::load_folded(&weights_bytes) {
            Ok(f) => f,
            Err(e) => fail(3, &format!("weights load failed: {e}")),
        };
        let net = match sba_core::vulkan::VulkanNet::from_weights(&folded) {
            Ok(n) => n,
            Err(e) => fail(4, &format!("vulkan inference init failed: {e}")),
        };
        let dev_name = format!("vulkan ({})", net.device_name());
        let (h, st) = worker::spawn_net(net);
        (h, st, dev_name)
    };
    #[cfg(all(not(feature = "vulkan"), feature = "simd"))]
    let (handle, stats, dev_name) = {
        let folded = match sba_core::weights::load_folded(&weights_bytes) {
            Ok(f) => f,
            Err(e) => fail(3, &format!("weights load failed: {e}")),
        };
        let net = match sba_core::cpu_simd::SimdNet::from_weights(&folded) {
            Ok(n) => n,
            Err(e) => fail(4, &format!("cpu_simd inference init failed: {e}")),
        };
        let dev_name = format!("cpu_simd ({})", net.device_name());
        let (h, st) = worker::spawn_net(net);
        (h, st, dev_name)
    };
    #[cfg(all(not(feature = "vulkan"), not(feature = "simd")))]
    let (handle, stats, dev_name) = {
        let device = default_device();
        // capture the device string BEFORE worker::spawn moves the device into
        // the worker thread — the start event reports the real device
        let dev_name = format!("{device:?}");
        let model = {
            let (channels, blocks) = match infer_arch(&weights_bytes) {
                Ok(dims) => dims,
                Err(e) => fail(3, &format!("weights load failed: {e}")),
            };
            let mut model = AzNet::<DefaultBackend>::new(&device, channels, blocks);
            if let Err(e) = model.try_load_safetensors(&weights_bytes, &device) {
                fail(3, &format!("weights load failed: {e}"));
            }
            model
        };
        let (h, st) = worker::spawn(model, device);
        (h, st, dev_name)
    };
    let wave_size = if args.wave_size == 0 {
        search::adaptive_wave_size(args.sims)
    } else {
        args.wave_size
    };
    event(serde_json::json!({
        "type": "start", "games": args.games, "threads": args.threads,
        "sims": args.sims, "wave_size": wave_size, "seed_base": args.seed_base,
        "start_idx": args.start_idx,
        "device": dev_name,
        "weights_sha": weights_sha,
    }));
    let limits = search::SearchLimits {
        sims: args.sims,
        c_puct: args.c_puct,
        dirichlet_eps: args.dirichlet_eps,
        // Decoupled per-tree wave size: each game tree uses a compact adaptive
        // wave while `worker::spawn_net` coalesces waves across game threads
        // up to the GPU's full 256-row batch.
        batch_size: wave_size,
        fpu_reduction: search::default_fpu_reduction(),
    };
    run_threads(
        &args,
        &next,
        &done,
        &total_moves,
        &started,
        &weights_sha,
        Some(&stats),
        |temp, rng| {
            let mut h = handle.clone();
            search::play_game_with_schedule(
                sba_game::SbaGame::fresh(),
                &mut h,
                &limits,
                temp,
                args.temp_moves,
                args.temp_min,
                value_target,
                rng,
            )
        },
    );
}

#[allow(clippy::too_many_arguments)]
fn run_threads<F>(
    args: &Args,
    next: &std::sync::atomic::AtomicUsize,
    done: &std::sync::atomic::AtomicUsize,
    total_moves: &std::sync::atomic::AtomicUsize,
    started: &std::time::Instant,
    weights_sha: &str,
    stats: Option<&worker::WorkerStats>,
    play_one: F,
) where
    F: Fn(f32, &mut rand::rngs::StdRng) -> Result<search::GameOutcome, String> + Sync,
{
    let play_one = &play_one;
    let aborted = std::sync::atomic::AtomicBool::new(false);
    let first_err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
    let record_err = |msg: String| {
        aborted.store(true, std::sync::atomic::Ordering::SeqCst);
        if let Ok(mut guard) = first_err.lock() {
            if guard.is_none() {
                *guard = Some(msg);
            }
        }
    };
    let aborted_ref = &aborted;
    let record_err_ref = &record_err;
    std::thread::scope(|s| {
        for _ in 0..args.threads.min(args.games) {
            s.spawn(move || loop {
                if aborted_ref.load(std::sync::atomic::Ordering::SeqCst) {
                    break;
                }
                let idx = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                if idx >= args.games {
                    break;
                }
                let seed = args.seed_base.wrapping_add(idx as u64);
                // temp: linear start->end across the round, clamped at
                // temp_min (unless both start and end are explicitly 0.0 for greedy)
                let denom = (args.games as f32 - 1.0).max(1.0);
                let frac = idx as f32 / denom;
                let raw_temp = args.temp_start + (args.temp_end - args.temp_start) * frac;
                let temp = if args.temp_start == 0.0 && args.temp_end == 0.0 {
                    0.0
                } else {
                    raw_temp.max(args.temp_min)
                };
                let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
                let game = match play_one(temp, &mut rng) {
                    Ok(g) => g,
                    Err(e) => {
                        record_err_ref(format!("game {idx} failed: {e}"));
                        break;
                    }
                };
                let mut rec = game.record;
                rec.meta.seed = seed;
                rec.meta.result = game.result.clone();
                rec.meta.weights_sha = weights_sha.to_string();
                let Some(rec_idx) = args.start_idx.checked_add(idx) else {
                    record_err_ref(String::from("record index overflow"));
                    break;
                };
                if let Err(e) = rec.write(&args.out, rec_idx) {
                    record_err_ref(format!("record write failed: {e}"));
                    break;
                }
                total_moves.fetch_add(rec.moves(), std::sync::atomic::Ordering::SeqCst);
                let d = done.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
                event(serde_json::json!({
                    "type": "game_done", "game": idx, "moves": rec.moves(),
                    "result": game.result, "temp": temp,
                    "elapsed_s": started.elapsed().as_secs_f64(),
                }));
                if let (true, Some(st)) = (d.is_multiple_of(8), stats) {
                    let batches = st.batches.load(std::sync::atomic::Ordering::Relaxed);
                    let rows = st.real_rows.load(std::sync::atomic::Ordering::Relaxed);
                    let fill = if batches > 0 {
                        rows as f64 / (batches as f64 * 256.0)
                    } else {
                        0.0
                    };
                    let pos_per_sec = total_moves.load(std::sync::atomic::Ordering::Relaxed) as f64
                        / started.elapsed().as_secs_f64().max(1e-9);
                    event(serde_json::json!({
                        "type": "batch_stats", "batches": batches,
                        "avg_batch_fill": fill,
                        "pos_per_sec": pos_per_sec,
                    }));
                }
            });
        }
    });
    if let Ok(mut guard) = first_err.lock() {
        if let Some(msg) = guard.take() {
            fail(4, &msg);
        }
    };
}
