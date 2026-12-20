// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! sba_debug — the parity-harness debug bin. Two side-effect-free clap subcommands:
//! `planes --games N --seed S --moves K --out DIR` dumps `planes_g%05d.bin` (324 f32
//! LE from SbaGame::planes()) plus a meta JSON whose moves tests/test_encode_parity.py
//! replays on the pure-Python UltimateGame to compare encode() BITWISE; and
//! `search --weights W --moves "m,i;m,i" --sims N [--batch-size K]` prints one JSON
//! line of counts and root value with dirichlet_eps 0.0 (deterministic).
//! `--batch-size` mirrors python's `mcts_search(batch_size=...)`: 256 = wave, 1 = serial.
//! Exit codes: 0 ok, 1 runtime failure (moves, IO), 3 weights read/parse,
//! 4 Vulkan init, clap exits 2 on bad usage.

use clap::{Parser, Subcommand};
use rand::{Rng, SeedableRng};
use sba_core::net::infer_arch;
#[cfg(not(feature = "vulkan"))]
use sba_core::net::AzNet;
use sba_core::search;
#[cfg(not(feature = "vulkan"))]
use sba_core::{default_device, worker, DefaultBackend};
use std::io::{BufRead, Write};

#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Dump random-game planes + moves for the encode parity test.
    Planes {
        #[arg(long)]
        games: usize,
        #[arg(long)]
        seed: u64,
        #[arg(long)]
        moves: usize,
        #[arg(long)]
        out: std::path::PathBuf,
    },
    /// Search one position; print {"counts": {...}, "value": f} on stdout.
    Search {
        #[arg(long)]
        weights: std::path::PathBuf,
        /// The moves to reach the position, "m,i;m,i" (empty = fresh game).
        #[arg(long, default_value = "")]
        moves: String,
        #[arg(long)]
        sims: u32,
        /// Leaf-parallel wave width (python mcts_search batch_size mirror):
        /// default 256 = python's BATCH_SIZE; 1 = the serial mode.
        #[arg(long, default_value_t = search::DEFAULT_BATCH_SIZE)]
        batch_size: usize,
    },
    /// Persistent JSONL stdin/stdout server for inference & single-position search.
    Serve {
        #[arg(long)]
        weights: std::path::PathBuf,
    },
}

#[cfg(not(feature = "vulkan"))]
type Eval = worker::DirectEvaluator<DefaultBackend>;
#[cfg(feature = "vulkan")]
type Eval = sba_core::vulkan::VulkanEvaluator;

/// Load failure split by stage: weights read/parse exit 3, Vulkan init exit 4
/// (same convention as `sba_selfplay`), so `rustinfer.py` can surface the real
/// cause instead of a misleading torch/weights message.
struct LoadError {
    code: i32,
    message: String,
}

fn weights_failure(message: String) -> LoadError {
    LoadError {
        code: 3,
        message: format!("weights load failed: {message}"),
    }
}

/// Load the model into the single-caller direct evaluator (no 2 ms bucket
/// wait, no 1->16 padding): native Vulkan by default, or the selected burn
/// backend when built without `vulkan`.
fn load_eval(weights: &std::path::Path) -> Result<(Eval, usize, usize), LoadError> {
    let bytes = std::fs::read(weights)
        .map_err(|e| weights_failure(format!("cannot read weights {}: {e}", weights.display())))?;
    let (channels, blocks) = infer_arch(&bytes).map_err(weights_failure)?;
    #[cfg(not(feature = "vulkan"))]
    let eval = {
        let device = default_device();
        let mut model = AzNet::<DefaultBackend>::new(&device, channels, blocks);
        model
            .try_load_safetensors(&bytes, &device)
            .map_err(weights_failure)?;
        worker::DirectEvaluator::new(model, device)
    };
    #[cfg(feature = "vulkan")]
    let eval = {
        let folded = sba_core::weights::load_folded(&bytes).map_err(weights_failure)?;
        sba_core::vulkan::VulkanEvaluator::from_weights(&folded).map_err(|e| LoadError {
            code: 4,
            message: format!("vulkan init failed: {e}"),
        })?
    };
    Ok((eval, channels, blocks))
}

fn fail(message: &str) -> ! {
    eprintln!("{message}");
    std::process::exit(1);
}

fn fail_load(err: LoadError) -> ! {
    eprintln!("{}", err.message);
    std::process::exit(err.code);
}

fn cmd_planes(games: usize, seed: u64, moves: usize, out: &std::path::Path) {
    std::fs::create_dir_all(out)
        .unwrap_or_else(|e| fail(&format!("cannot create {}: {e}", out.display())));
    for idx in 0..games {
        let mut game = sba_game::SbaGame::fresh();
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed + idx as u64);
        let mut played: Vec<[i32; 2]> = Vec::new();
        for _ in 0..moves {
            let legal = game.legal();
            if legal.is_empty() {
                break; // the random run reached a terminal state — dump what we have
            }
            let k = legal[rng.gen_range(0..legal.len())];
            let (m, i) = (k / 9, k % 9);
            game.apply(m, i);
            played.push([m, i]);
        }
        let meta = serde_json::json!({ "moves": played, "seed": seed });
        let meta_path = out.join(format!("planes_g{idx:05}.meta.json"));
        std::fs::write(&meta_path, format!("{meta}\n"))
            .unwrap_or_else(|e| fail(&format!("cannot write {}: {e}", meta_path.display())));
        // 324 f32 little-endian, row-major 4x9x9 — the contract the python
        // side reads with np.fromfile(dtype="<f4")
        let mut bytes = Vec::with_capacity(324 * 4);
        for v in game.planes() {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let bin_path = out.join(format!("planes_g{idx:05}.bin"));
        std::fs::write(&bin_path, bytes)
            .unwrap_or_else(|e| fail(&format!("cannot write {}: {e}", bin_path.display())));
    }
}

fn cmd_search(weights: &std::path::Path, moves: &str, sims: u32, batch_size: usize) {
    let mut game = sba_game::SbaGame::fresh();
    if !moves.trim().is_empty() {
        for step in moves.split(';') {
            let (m, i) = step
                .split_once(',')
                .unwrap_or_else(|| fail(&format!("bad --moves step '{step}' (want m,i;m,i)")));
            let (m, i) = (
                m.trim()
                    .parse::<i32>()
                    .unwrap_or_else(|e| fail(&format!("bad m in '{step}': {e}"))),
                i.trim()
                    .parse::<i32>()
                    .unwrap_or_else(|e| fail(&format!("bad i in '{step}': {e}"))),
            );
            if game.apply(m, i) != sba_game::OK {
                fail(&format!("move ({m},{i}) is not legal here"));
            }
        }
    }

    let (mut eval, _channels, _blocks) = load_eval(weights).unwrap_or_else(|e| fail_load(e));
    let limits = search::SearchLimits {
        sims,
        c_puct: 1.5,
        dirichlet_eps: 0.0, // no prior noise: the search is fully deterministic
        batch_size,
    };
    let mut rng = rand::rngs::StdRng::seed_from_u64(0); // unused at eps 0.0
    let (counts, value) = search::search_position(game, &mut eval, &limits, &mut rng)
        .unwrap_or_else(|e| fail(&format!("search failed: {e}")));
    let counts: serde_json::Map<String, serde_json::Value> = counts
        .into_iter()
        .map(|(k, v)| (k.to_string(), serde_json::json!(v)))
        .collect();
    println!(
        "{}",
        serde_json::json!({ "counts": counts, "value": value })
    );
}

fn parse_u16_9(val: Option<&serde_json::Value>, name: &str) -> Result<[u16; 9], String> {
    let arr = val
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("missing or non-array field '{name}'"))?;
    if arr.len() != 9 {
        return Err(format!("field '{name}' must have length 9"));
    }
    let mut out = [0u16; 9];
    for (i, item) in arr.iter().enumerate() {
        let n = item
            .as_u64()
            .ok_or_else(|| format!("non-integer element in '{name}[{i}]'"))?;
        out[i] = u16::try_from(n).map_err(|_| format!("out-of-range u16 in '{name}[{i}]'"))?;
    }
    Ok(out)
}

fn game_from_json(v: &serde_json::Value) -> Result<sba_game::SbaGame, String> {
    let px = parse_u16_9(v.get("px"), "px")?;
    let po = parse_u16_9(v.get("po"), "po")?;
    let mx = v
        .get("mx")
        .and_then(|x| x.as_u64())
        .and_then(|n| u16::try_from(n).ok())
        .ok_or_else(|| String::from("invalid 'mx'"))?;
    let mo = v
        .get("mo")
        .and_then(|x| x.as_u64())
        .and_then(|n| u16::try_from(n).ok())
        .ok_or_else(|| String::from("invalid 'mo'"))?;
    let current = v
        .get("current")
        .and_then(|x| x.as_u64())
        .and_then(|n| u8::try_from(n).ok())
        .ok_or_else(|| String::from("invalid 'current'"))?;
    let active = v
        .get("active")
        .and_then(|x| x.as_i64())
        .and_then(|n| i32::try_from(n).ok())
        .ok_or_else(|| String::from("invalid 'active'"))?;
    sba_game::SbaGame::from_parts(px, po, mx, mo, current, active)
}

fn handle_serve_request(
    req: &serde_json::Value,
    eval: &mut dyn search::Evaluator,
    cache: &mut Option<search::SearchCache>,
) -> Result<serde_json::Value, String> {
    let op = req
        .get("op")
        .and_then(|x| x.as_str())
        .ok_or_else(|| String::from("missing 'op'"))?;
    match op {
        "ping" => Ok(serde_json::json!({ "ok": true })),
        "reset" => {
            *cache = None;
            Ok(serde_json::json!({ "ok": true }))
        }
        "priors" => {
            let game = game_from_json(req)?;
            let priors = search::policy_priors(&game, eval)?;
            let serialized = priors.map(|items| {
                items
                    .into_iter()
                    .map(|(k, p)| serde_json::json!([k, p]))
                    .collect::<Vec<_>>()
            });
            Ok(serde_json::json!({ "ok": true, "priors": serialized }))
        }
        "search" => {
            let game = game_from_json(req)?;
            if game.is_over() {
                return Ok(serde_json::json!({
                    "ok": true,
                    "move": null,
                    "value": 0.0,
                    "counts": [],
                }));
            }
            let sims = req
                .get("sims")
                .and_then(|x| x.as_u64())
                .and_then(|n| u32::try_from(n).ok())
                .unwrap_or(800);
            let c_puct = req
                .get("c_puct")
                .and_then(|x| x.as_f64())
                .map(|v| v as f32)
                .unwrap_or(1.5);
            let batch_size = req
                .get("batch_size")
                .and_then(|x| x.as_u64())
                .and_then(|n| usize::try_from(n).ok())
                .unwrap_or(search::DEFAULT_BATCH_SIZE);
            let min_visit_floor = req
                .get("min_visit_floor")
                .and_then(|x| x.as_u64())
                .and_then(|n| u32::try_from(n).ok())
                .unwrap_or(5);
            let min_visit_divisor = req
                .get("min_visit_divisor")
                .and_then(|x| x.as_u64())
                .and_then(|n| u32::try_from(n).ok())
                .unwrap_or(100);
            let tree_reuse = req
                .get("tree_reuse")
                .and_then(|x| x.as_bool())
                .unwrap_or(true);
            if sims == 0 {
                *cache = None;
                let mv = game.legal().into_iter().next();
                return Ok(serde_json::json!({
                    "ok": true,
                    "move": mv,
                    "value": 0.0,
                    "counts": [],
                }));
            }
            let limits = search::SearchLimits {
                sims,
                c_puct,
                dirichlet_eps: 0.0,
                batch_size,
            };
            let mut rng = rand::rngs::StdRng::seed_from_u64(0);
            let (stats, value, effective_budget) = if tree_reuse {
                let (stats, value, next_cache) =
                    search::search_position_cached(game, cache.as_ref(), eval, &limits, &mut rng)?;
                let visits = next_cache.root_visits().round().max(1.0) as u32;
                *cache = Some(next_cache);
                (stats, value, sims.max(visits))
            } else {
                *cache = None;
                let (stats, value) = search::search_position_full(game, eval, &limits, &mut rng)?;
                (stats, value, sims)
            };
            let mv = search::best_move_from_children(
                &stats,
                effective_budget,
                min_visit_floor,
                min_visit_divisor,
            )
            .or_else(|| game.legal().into_iter().next());
            let counts = stats
                .into_iter()
                .map(|c| serde_json::json!([c.move_code, c.visits]))
                .collect::<Vec<_>>();
            Ok(serde_json::json!({
                "ok": true,
                "move": mv,
                "value": value,
                "counts": counts,
            }))
        }
        other => Err(format!("unknown op '{other}'")),
    }
}

fn cmd_serve(weights: &std::path::Path) {
    let (mut eval, channels, blocks) = load_eval(weights).unwrap_or_else(|e| fail_load(e));
    let mut cache: Option<search::SearchCache> = None;
    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());
    let ready = serde_json::json!({
        "type": "ready",
        "channels": channels,
        "blocks": blocks,
    });
    if writeln!(out, "{ready}").is_err() || out.flush().is_err() {
        return;
    }
    let stdin = std::io::stdin();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let resp = match serde_json::from_str::<serde_json::Value>(trimmed) {
            Ok(req) => match handle_serve_request(&req, &mut eval, &mut cache) {
                Ok(v) => v,
                Err(msg) => serde_json::json!({ "ok": false, "error": msg }),
            },
            Err(e) => serde_json::json!({ "ok": false, "error": format!("bad json: {e}") }),
        };
        if writeln!(out, "{resp}").is_err() || out.flush().is_err() {
            break;
        }
    }
}

fn main() {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Planes {
            games,
            seed,
            moves,
            out,
        } => cmd_planes(games, seed, moves, &out),
        Cmd::Search {
            weights,
            moves,
            sims,
            batch_size,
        } => cmd_search(&weights, &moves, sims, batch_size),
        Cmd::Serve { weights } => cmd_serve(&weights),
    }
}
