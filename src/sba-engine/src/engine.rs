// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! The native engine request handler: one JSON in → one JSON out, covering
//! every non-AlphaZero engine (Random/Basic/Minimax/Minimax Pro/MCTS/RAVE/
//! GRAVE/Flat MCTS/Solver), position analysis and the Normal tablebase.
//!
//! This is the Rust replacement for the retired `engines/cengine.py` +
//! `engines/ai.py` dispatch + `analysis/` (D97). Tree reuse keeps the D63
//! ownership rule: a slot is POPPED under the cache mutex so the search owns
//! its arena exclusively, and parked back afterwards (an analysis borrow
//! returns the old tree only while the slot is still empty).

use crate::analysis::{self, Analysis};
use crate::books::{self, Book};
use crate::capi::{self, CProOpts, CRootStat, CSearchOpts, CTree};
use crate::game::{Game, Move};
use crate::normal::Normal;
use crate::tablebase;
use rand::Rng;
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

const MIN_VISIT_FLOOR: u32 = 5;
const MIN_VISIT_DIVISOR: u32 = 100;

struct ReuseCache {
    map: Mutex<HashMap<&'static str, CTree>>,
}

fn cache() -> &'static ReuseCache {
    static CACHE: OnceLock<ReuseCache> = OnceLock::new();
    CACHE.get_or_init(|| ReuseCache {
        map: Mutex::new(HashMap::new()),
    })
}

fn lock_cache() -> std::sync::MutexGuard<'static, HashMap<&'static str, CTree>> {
    cache()
        .map
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn pop_prev(key: &'static str, reuse: bool) -> Option<CTree> {
    if !reuse {
        return None;
    }
    lock_cache().remove(key)
}

/// Store `tree` in `key`'s slot, or restore `prev` when the slot stayed empty.
fn park_prev(key: &'static str, tree: Option<CTree>, prev: Option<CTree>, reuse: bool) {
    if !reuse {
        return;
    }
    let mut map = lock_cache();
    if let Some(t) = tree {
        map.insert(key, t);
    } else if let Some(p) = prev {
        map.entry(key).or_insert(p);
    }
}

pub fn clear_cache() {
    lock_cache().clear();
}

// Must match the `iterations > 10000000` guard in `src/engines/sba_{mcts,rave,mcps,ubfm,hybrid}.c`.
const MAX_C_ITERS: i64 = 10_000_000;

fn clamp_c_i32(v: i64) -> i32 {
    v.clamp(1, MAX_C_ITERS) as i32
}

fn truthy(v: &Value) -> Option<bool> {
    if let Some(b) = v.as_bool() {
        Some(b)
    } else if let Some(n) = v.as_i64() {
        Some(n != 0)
    } else {
        v.as_f64().map(|f| f != 0.0)
    }
}

fn field_bool(v: &Value, name: &str, default: bool) -> bool {
    v.get(name).and_then(truthy).unwrap_or(default)
}

fn parse_opts(v: Option<&Value>) -> CSearchOpts {
    let mut o = CSearchOpts::default();
    let Some(x) = v else { return o };
    if let Some(n) = x.get("uct_c").and_then(Value::as_f64) {
        if n.is_finite() {
            o.uct_c = n.clamp(0.0, 100.0);
        }
    }
    for (key, slot) in [
        ("dynamic_uct", 0usize),
        ("rollout_heuristic", 1),
        ("micro_tablebase", 2),
        ("symmetry", 3),
        ("use_pattern", 4),
    ] {
        if let Some(b) = x.get(key).and_then(truthy) {
            let val = b as i32;
            match slot {
                0 => o.dynamic_uct = val,
                1 => o.rollout_heuristic = val,
                2 => o.micro_tablebase = val,
                3 => o.symmetry = val,
                _ => o.use_pattern = val,
            }
        }
    }
    o
}

fn parse_pro(v: Option<&Value>) -> CProOpts {
    let mut o = CProOpts::default();
    let Some(x) = v else { return o };
    for (key, slot) in [
        ("use_lmr", 0usize),
        ("use_killers", 1),
        ("use_aspiration", 2),
        ("use_eval_ordering", 3),
        ("micro_tablebase", 4),
    ] {
        if let Some(b) = x.get(key).and_then(truthy) {
            let val = b as i32;
            match slot {
                0 => o.use_lmr = val,
                1 => o.use_killers = val,
                2 => o.use_aspiration = val,
                3 => o.use_eval_ordering = val,
                _ => o.micro_tablebase = val,
            }
        }
    }
    if let Some(n) = x.get("tt_max").and_then(Value::as_i64) {
        o.tt_max = n.clamp(0, i32::MAX as i64) as i32;
    }
    o
}

fn parse_pro_time(v: Option<&Value>) -> (CProOpts, i32) {
    let pro = parse_pro(v);
    let ms = v
        .and_then(|x| x.get("time_limit_ms"))
        .and_then(Value::as_i64)
        .unwrap_or(8000)
        .clamp(0, i32::MAX as i64) as i32;
    (pro, ms)
}

fn code_of(mv: Move) -> Option<i32> {
    match mv {
        Move::Ultimate(m, i) => Some((m as i32) * 9 + i as i32),
        Move::Normal(_) => None,
    }
}

fn from_code(code: i32) -> Move {
    Move::Ultimate((code / 9) as u8, (code % 9) as u8)
}

fn pick_merged_move(game: &sba_game::SbaGame, stats: &[CRootStat], budget: u32) -> Option<i32> {
    if stats.is_empty() {
        return None;
    }
    let total_visits: f64 = stats.iter().map(|s| s.visits).sum();
    let eff_budget = (budget as f64).min(total_visits.max(1.0));
    let min_visits = (eff_budget / MIN_VISIT_DIVISOR as f64)
        .floor()
        .max(MIN_VISIT_FLOOR as f64);
    let qualifies = |s: &CRootStat| s.visits >= min_visits;
    let cands: Vec<&CRootStat> = {
        let q: Vec<&CRootStat> = stats.iter().filter(|s| qualifies(s)).collect();
        if q.is_empty() {
            stats.iter().collect()
        } else {
            q
        }
    };
    let wr_of = |s: &CRootStat| {
        if s.visits != 0.0 {
            s.wins / s.visits
        } else {
            0.0
        }
    };
    let mut best = cands[0];
    let mut best_wr = wr_of(best);
    for s in &cands[1..] {
        let wr = wr_of(s);
        if wr > best_wr {
            best = s;
            best_wr = wr;
        }
    }
    let mover_code = if game.current() == 0 { 1 } else { 2 };
    for s in &cands {
        if wr_of(s) != best_wr {
            continue;
        }
        let mut child = *game;
        if child.apply(s.move_code / 9, s.move_code % 9) == sba_game::OK
            && child.result() == mover_code
        {
            return Some(s.move_code);
        }
    }
    Some(best.move_code)
}

const MAX_ROOT_THREADS: usize = 32;

/// Effective root-parallel thread count from `config.toml` (`multithreaded` + `workers`).
/// `workers <= 0` auto-detects available CPU cores; capped by `budget / 400` so each
/// independent tree keeps enough depth.
fn resolve_threads(budget: u32, multithreaded: bool, workers: i64) -> usize {
    if !multithreaded {
        return 1;
    }
    let requested = if workers <= 0 {
        std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
    } else {
        workers as usize
    };
    let max_useful = (budget / 400).max(1) as usize;
    requested.clamp(1, MAX_ROOT_THREADS).min(max_useful).max(1)
}

fn worker_budget(budget: u32, threads: usize, idx: usize) -> i32 {
    let t = threads as u32;
    let base = budget / t;
    let rem = budget % t;
    let iters = i64::from(base) + i64::from((idx as u32) < rem);
    iters.clamp(100, MAX_C_ITERS) as i32
}

fn merge_root_stats(merged: &mut Vec<CRootStat>, stats: Vec<CRootStat>) {
    for s in stats {
        if let Some(e) = merged.iter_mut().find(|e| e.move_code == s.move_code) {
            e.visits += s.visits;
            e.wins += s.wins;
            e.draws += s.draws;
        } else {
            merged.push(s);
        }
    }
}

/// MCTS with root parallelization + tree reuse (the `_c_mcts_move` port).
fn mcts_move(
    game: &sba_game::SbaGame,
    budget: u32,
    opts: &CSearchOpts,
    reuse: bool,
    multithreaded: bool,
    workers: i64,
) -> (Option<Move>, Vec<CRootStat>) {
    let threads = resolve_threads(budget, multithreaded, workers);
    let prev = pop_prev("MCTS", reuse);
    let mut merged: Vec<CRootStat> = Vec::new();
    let mut parked_tree: Option<CTree> = None;
    let mut single_mv: Option<i32> = None;

    if threads <= 1 {
        let seed = rand::thread_rng().gen::<u64>();
        if let Some((mv, stats, tree)) =
            capi::mcts_search(game, clamp_c_i32(budget as i64), seed, opts, prev.as_ref())
        {
            single_mv = mv;
            merged = stats;
            parked_tree = tree;
        }
    } else {
        type Slot = Option<(Option<i32>, Vec<CRootStat>, Option<CTree>)>;
        let results: Vec<Slot> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(threads);
            for k in 0..threads {
                let prev_ref = if k == 0 { prev.as_ref() } else { None };
                let per = worker_budget(budget, threads, k);
                handles.push(scope.spawn(move || {
                    let seed = rand::thread_rng().gen::<u64>();
                    capi::mcts_search(game, per, seed, opts, prev_ref)
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or(None))
                .collect()
        });
        for (_, stats, tree) in results.into_iter().flatten() {
            if parked_tree.is_none() {
                parked_tree = tree;
            }
            merge_root_stats(&mut merged, stats);
        }
    }

    let stats_empty = merged.is_empty();
    park_prev(
        "MCTS",
        parked_tree,
        if stats_empty { prev } else { None },
        reuse,
    );
    if stats_empty {
        return (None, merged);
    }
    let move_code = if threads <= 1 && single_mv.is_some() {
        single_mv
    } else {
        pick_merged_move(game, &merged, budget)
    };
    (move_code.map(from_code), merged)
}

/// RAVE / GRAVE with root parallelization + tree reuse (mirrors `mcts_move`).
#[allow(clippy::too_many_arguments)]
fn rave_grave_move(
    game: &sba_game::SbaGame,
    budget: u32,
    grave: bool,
    k: i32,
    opts: &CSearchOpts,
    reuse: bool,
    multithreaded: bool,
    workers: i64,
) -> (Option<Move>, Vec<CRootStat>) {
    let key = if grave { "GRAVE" } else { "RAVE" };
    let threads = resolve_threads(budget, multithreaded, workers);
    let prev = pop_prev(key, reuse);
    let mut merged: Vec<CRootStat> = Vec::new();
    let mut parked_tree: Option<CTree> = None;
    let mut single_mv: Option<i32> = None;

    if threads <= 1 {
        let seed = rand::thread_rng().gen::<u64>();
        if let Some((mv, stats, tree)) = capi::rave_grave_search(
            game,
            clamp_c_i32(budget as i64),
            seed,
            k,
            grave,
            opts,
            prev.as_ref(),
        ) {
            single_mv = mv;
            merged = stats;
            parked_tree = tree;
        }
    } else {
        type Slot = Option<(Option<i32>, Vec<CRootStat>, Option<CTree>)>;
        let results: Vec<Slot> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(threads);
            for tid in 0..threads {
                let prev_ref = if tid == 0 { prev.as_ref() } else { None };
                let per = worker_budget(budget, threads, tid);
                handles.push(scope.spawn(move || {
                    let seed = rand::thread_rng().gen::<u64>();
                    capi::rave_grave_search(game, per, seed, k, grave, opts, prev_ref)
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or(None))
                .collect()
        });
        for (_, stats, tree) in results.into_iter().flatten() {
            if parked_tree.is_none() {
                parked_tree = tree;
            }
            merge_root_stats(&mut merged, stats);
        }
    }

    let stats_empty = merged.is_empty();
    park_prev(
        key,
        parked_tree,
        if stats_empty { prev } else { None },
        reuse,
    );
    if stats_empty {
        return (None, merged);
    }
    let move_code = if threads <= 1 && single_mv.is_some() {
        single_mv
    } else {
        pick_merged_move(game, &merged, budget)
    };
    (move_code.map(from_code), merged)
}

/// Standalone MCPS with root parallelization + tree reuse (mirrors `mcts_move`).
fn mcps_move(
    game: &sba_game::SbaGame,
    budget: u32,
    opts: &CSearchOpts,
    reuse: bool,
    multithreaded: bool,
    workers: i64,
) -> (Option<Move>, Vec<CRootStat>) {
    let key = "MCPS";
    let threads = resolve_threads(budget, multithreaded, workers);
    let prev = pop_prev(key, reuse);
    let mut merged: Vec<CRootStat> = Vec::new();
    let mut parked_tree: Option<CTree> = None;
    let mut single_mv: Option<i32> = None;

    if threads <= 1 {
        let seed = rand::thread_rng().gen::<u64>();
        if let Some((mv, stats, tree)) =
            capi::mcps_search(game, clamp_c_i32(budget as i64), seed, opts, prev.as_ref())
        {
            single_mv = mv;
            merged = stats;
            parked_tree = tree;
        }
    } else {
        type Slot = Option<(Option<i32>, Vec<CRootStat>, Option<CTree>)>;
        let results: Vec<Slot> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(threads);
            for tid in 0..threads {
                let prev_ref = if tid == 0 { prev.as_ref() } else { None };
                let per = worker_budget(budget, threads, tid);
                handles.push(scope.spawn(move || {
                    let seed = rand::thread_rng().gen::<u64>();
                    capi::mcps_search(game, per, seed, opts, prev_ref)
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or(None))
                .collect()
        });
        for (_, stats, tree) in results.into_iter().flatten() {
            if parked_tree.is_none() {
                parked_tree = tree;
            }
            merge_root_stats(&mut merged, stats);
        }
    }

    let stats_empty = merged.is_empty();
    park_prev(
        key,
        parked_tree,
        if stats_empty { prev } else { None },
        reuse,
    );
    if stats_empty {
        return (None, merged);
    }
    let move_code = if threads <= 1 && single_mv.is_some() {
        single_mv
    } else {
        pick_merged_move(game, &merged, budget)
    };
    (move_code.map(from_code), merged)
}

/// Standalone UBFM (`descent == false`) or Descent (`descent == true`) with tree reuse.
fn ubfm_descent_move(
    game: &sba_game::SbaGame,
    budget: u32,
    descent: bool,
    opts: &CSearchOpts,
    reuse: bool,
) -> (Option<Move>, Vec<CRootStat>) {
    let key = if descent { "DESCENT" } else { "UBFM" };
    let prev = pop_prev(key, reuse);
    let seed = rand::thread_rng().gen::<u64>();
    let mut merged: Vec<CRootStat> = Vec::new();
    let mut parked_tree: Option<CTree> = None;
    let mut single_mv: Option<i32> = None;

    let res = if descent {
        capi::descent_search(game, clamp_c_i32(budget as i64), seed, opts, prev.as_ref())
    } else {
        capi::ubfm_search(game, clamp_c_i32(budget as i64), seed, opts, prev.as_ref())
    };
    if let Some((mv, stats, tree)) = res {
        single_mv = mv;
        merged = stats;
        parked_tree = tree;
    }

    let stats_empty = merged.is_empty();
    park_prev(
        key,
        parked_tree,
        if stats_empty { prev } else { None },
        reuse,
    );
    (single_mv.map(from_code), merged)
}

/// Standalone MCTS+Hybrid (Implicit Minimax + GRAVE + Solver) with root
/// parallelization + tree reuse.
#[allow(clippy::too_many_arguments)]
fn hybrid_move(
    game: &sba_game::SbaGame,
    budget: u32,
    k: i32,
    opts: &CSearchOpts,
    reuse: bool,
    multithreaded: bool,
    workers: i64,
) -> (Option<Move>, Vec<CRootStat>) {
    let key = "HYBRID";
    let threads = resolve_threads(budget, multithreaded, workers);
    let prev = pop_prev(key, reuse);
    let mut merged: Vec<CRootStat> = Vec::new();
    let mut parked_tree: Option<CTree> = None;
    let mut single_mv: Option<i32> = None;

    if threads <= 1 {
        let seed = rand::thread_rng().gen::<u64>();
        if let Some((mv, stats, tree)) = capi::hybrid_search(
            game,
            clamp_c_i32(budget as i64),
            seed,
            k,
            opts,
            prev.as_ref(),
        ) {
            single_mv = mv;
            merged = stats;
            parked_tree = tree;
        }
    } else {
        type Slot = Option<(Option<i32>, Vec<CRootStat>, Option<CTree>)>;
        let results: Vec<Slot> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(threads);
            for tid in 0..threads {
                let prev_ref = if tid == 0 { prev.as_ref() } else { None };
                let per = worker_budget(budget, threads, tid);
                handles.push(scope.spawn(move || {
                    let seed = rand::thread_rng().gen::<u64>();
                    capi::hybrid_search(game, per, seed, k, opts, prev_ref)
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or(None))
                .collect()
        });
        for (_, stats, tree) in results.into_iter().flatten() {
            if parked_tree.is_none() {
                parked_tree = tree;
            }
            merge_root_stats(&mut merged, stats);
        }
    }

    let stats_empty = merged.is_empty();
    park_prev(
        key,
        parked_tree,
        if stats_empty { prev } else { None },
        reuse,
    );
    if stats_empty {
        return (None, merged);
    }
    let move_code = if threads <= 1 && single_mv.is_some() {
        single_mv
    } else {
        pick_merged_move(game, &merged, budget)
    };
    (move_code.map(from_code), merged)
}

/// One native MCTS root search for the assistant: borrows the idle tree,
/// drops the fresh arena it built, and restores the old tree only while the
/// slot is still empty. Returns `None` when the search produced no stats.
pub fn analysis_mcts(
    game: &sba_game::SbaGame,
    budget: u32,
    opts: &CSearchOpts,
    reuse: bool,
    multithreaded: bool,
    workers: i64,
) -> Option<Vec<CRootStat>> {
    let threads = resolve_threads(budget, multithreaded, workers);
    let prev = pop_prev("MCTS", reuse);
    let mut merged: Vec<CRootStat> = Vec::new();

    if threads <= 1 {
        let seed = rand::thread_rng().gen::<u64>();
        if let Some((_, stats, _tree)) =
            capi::mcts_search(game, clamp_c_i32(budget as i64), seed, opts, prev.as_ref())
        {
            merged = stats;
        }
    } else {
        type Slot = Option<(Option<i32>, Vec<CRootStat>, Option<CTree>)>;
        let results: Vec<Slot> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(threads);
            for tid in 0..threads {
                let prev_ref = if tid == 0 { prev.as_ref() } else { None };
                let per = worker_budget(budget, threads, tid);
                handles.push(scope.spawn(move || {
                    let seed = rand::thread_rng().gen::<u64>();
                    capi::mcts_search(game, per, seed, opts, prev_ref)
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or(None))
                .collect()
        });
        for (_, stats, _tree) in results.into_iter().flatten() {
            merge_root_stats(&mut merged, stats);
        }
    }

    // drop the fresh arena(s) — the analysis never parks a new tree
    park_prev("MCTS", None, prev, reuse);
    if merged.is_empty() {
        None
    } else {
        Some(merged)
    }
}

fn engine_uses_book(ai_type: &str) -> bool {
    matches!(
        ai_type,
        "Basic"
            | "Minimax"
            | "Minimax Pro"
            | "MCTS"
            | "MCTS+RAVE"
            | "MCTS+GRAVE"
            | "MCTS+MCPS"
            | "MCTS+Hybrid"
            | "UBFM"
            | "Descent"
    )
}

/// Arena-based UCT MCTS for 3x3 Normal boards.
fn mcts_normal(n: &Normal, budget: u32, c_uct: f64) -> (Option<Move>, Vec<CRootStat>) {
    if n.is_over() {
        return (None, Vec::new());
    }
    let legal = n.legal();
    if legal.is_empty() {
        return (None, Vec::new());
    }
    if legal.len() == 1 {
        let mv = legal[0];
        let stat = CRootStat {
            move_code: mv as i32,
            visits: 1.0,
            wins: 0.5,
            mover: n.player() as i32,
            draws: 0,
        };
        return (Some(Move::Normal(mv as u8)), vec![stat]);
    }

    struct Node {
        state: Normal,
        untried: Vec<usize>,
        children: Vec<usize>,
        mv: usize,
        mover: u8,
        parent: Option<usize>,
        visits: u32,
        wins: f64,
        draws: u32,
    }

    let iters = budget.clamp(1, 200_000) as usize;
    let mut nodes: Vec<Node> = Vec::with_capacity(iters.min(8192) + 16);
    nodes.push(Node {
        state: *n,
        untried: legal,
        children: Vec::new(),
        mv: 0,
        mover: 0,
        parent: None,
        visits: 0,
        wins: 0.0,
        draws: 0,
    });

    let mut rng = rand::thread_rng();
    for _ in 0..iters {
        let mut idx = 0usize;

        // 1. Selection
        while nodes[idx].untried.is_empty() && !nodes[idx].children.is_empty() {
            let parent_log = (nodes[idx].visits.max(1) as f64).ln();
            let mut best_child = nodes[idx].children[0];
            let mut best_uct = f64::NEG_INFINITY;
            for &ch in &nodes[idx].children {
                let cnode = &nodes[ch];
                let v = cnode.visits.max(1) as f64;
                let uct = (cnode.wins / v) + c_uct * (parent_log / v).sqrt();
                if uct > best_uct {
                    best_uct = uct;
                    best_child = ch;
                }
            }
            idx = best_child;
        }

        // 2. Expansion
        if !nodes[idx].untried.is_empty() && !nodes[idx].state.is_over() {
            let pick = rng.gen_range(0..nodes[idx].untried.len());
            let mv = nodes[idx].untried.swap_remove(pick);
            let mover = nodes[idx].state.player();
            if let Some(child_state) = nodes[idx].state.child(mv) {
                let child_untried = child_state.legal();
                let child_idx = nodes.len();
                nodes.push(Node {
                    state: child_state,
                    untried: child_untried,
                    children: Vec::new(),
                    mv,
                    mover,
                    parent: Some(idx),
                    visits: 0,
                    wins: 0.0,
                    draws: 0,
                });
                nodes[idx].children.push(child_idx);
                idx = child_idx;
            }
        }

        // 3. Random playout
        let mut sim = nodes[idx].state;
        while !sim.is_over() {
            let leg = sim.legal();
            if leg.is_empty() {
                break;
            }
            let mv = leg[rng.gen_range(0..leg.len())];
            if sim.apply(mv).is_err() {
                break;
            }
        }
        let res = sim.result();

        // 4. Backpropagation
        let mut cur = Some(idx);
        while let Some(nid) = cur {
            let node = &mut nodes[nid];
            node.visits += 1;
            if node.mover != 0 {
                if res == node.mover {
                    node.wins += 1.0;
                } else if res == crate::normal::DRAW {
                    node.wins += 0.5;
                    node.draws += 1;
                }
            }
            cur = node.parent;
        }
    }

    let mut stats: Vec<CRootStat> = nodes[0]
        .children
        .iter()
        .map(|&ch| {
            let c = &nodes[ch];
            CRootStat {
                move_code: c.mv as i32,
                visits: c.visits as f64,
                wins: c.wins,
                mover: c.mover as i32,
                draws: c.draws as i32,
            }
        })
        .collect();

    if stats.is_empty() {
        return (None, stats);
    }
    stats.sort_by(|a, b| {
        b.visits
            .total_cmp(&a.visits)
            .then_with(|| b.wins.total_cmp(&a.wins))
    });
    let best_mv = Move::Normal(stats[0].move_code as u8);
    (Some(best_mv), stats)
}

fn apply_hooks(
    resp: &mut Map<String, Value>,
    stats: &[CRootStat],
    best: Option<Move>,
    budget: u32,
) {
    if stats.is_empty() {
        return;
    }
    let sum: f64 = stats.iter().map(|s| s.visits).sum();
    let root_visits = if sum != 0.0 { sum } else { 1.0 };
    let mut sorted: Vec<&CRootStat> = stats.iter().collect();
    sorted.sort_by(|a, b| {
        b.visits
            .partial_cmp(&a.visits)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let top: Vec<Value> = sorted
        .into_iter()
        .take(3)
        .map(|s| {
            let wr = if s.visits != 0.0 {
                s.wins / s.visits
            } else {
                0.0
            };
            let mv_text = if matches!(best, Some(Move::Normal(_))) {
                Move::Normal(s.move_code as u8).text()
            } else {
                from_code(s.move_code).text()
            };
            json!([mv_text, s.visits / root_visits, wr])
        })
        .collect();
    resp.insert(String::from("top"), json!(top));
    if let Some(mv) = best {
        let code_opt = match mv {
            Move::Normal(i) => Some(i as i32),
            _ => code_of(mv),
        };
        if let Some(code) = code_opt {
            let picked = stats.iter().find(|s| s.move_code == code);
            let wr = picked
                .map(|p| {
                    if p.visits != 0.0 {
                        p.wins / p.visits
                    } else {
                        0.0
                    }
                })
                .unwrap_or(0.0);
            let share = picked
                .map(|p| {
                    if root_visits > 0.0 {
                        p.visits / root_visits
                    } else {
                        1.0
                    }
                })
                .unwrap_or(1.0);
            resp.insert(
                String::from("progress"),
                json!({
                    "it": budget,
                    "iterations": budget,
                    "best_text": mv.text(),
                    "share": share,
                    "wr": wr,
                }),
            );
        }
    }
}

fn handle_move(v: &Value) -> Result<Value, String> {
    let game = Game::from_json(v.get("game").ok_or("missing 'game'")?)?;
    let ai_type = v
        .get("ai_type")
        .and_then(Value::as_str)
        .ok_or("missing 'ai_type'")?;
    let budget = v
        .get("budget")
        .and_then(Value::as_u64)
        .map(|n| n.clamp(1, MAX_C_ITERS as u64) as u32)
        .unwrap_or(800);
    let depth = v
        .get("depth")
        .and_then(Value::as_i64)
        .map(clamp_c_i32)
        .unwrap_or(3);
    let opts = parse_opts(v.get("opts"));
    let rave_k = v
        .get("rave_k")
        .and_then(Value::as_i64)
        .map(|n| n.clamp(0, MAX_C_ITERS) as i32)
        .unwrap_or(150);
    let reuse = field_bool(v, "tree_reuse", true);
    let opening_book = field_bool(v, "opening_book", true);
    let c_mcts = field_bool(v, "c_mcts", true);
    let c_minimax = field_bool(v, "c_minimax", true);
    let multithreaded = field_bool(v, "multithreaded", false);
    let workers = v.get("workers").and_then(Value::as_i64).unwrap_or(8);
    let (pro, pro_time_ms) = parse_pro_time(v.get("pro"));
    let book = match v.get("book") {
        None | Some(Value::Null) => Book::default_book(),
        Some(b) => Book::from_json(b)?,
    };

    let empty = |mv: Option<Move>, note: Option<&str>| -> Value {
        json!({
            "ok": true,
            "move": mv.map(|m| m.to_json()).unwrap_or(Value::Null),
            "note": note,
            "top": Value::Null,
            "progress": Value::Null,
        })
    };

    if game.is_over() {
        return Ok(empty(None, None));
    }
    if opening_book && engine_uses_book(ai_type) {
        if let Some(mv) = books::opening_book_move(&game, &book) {
            return Ok(empty(Some(mv), Some("opening book")));
        }
    }

    let (mv, stats, hooks): (Option<Move>, Vec<CRootStat>, bool) = match ai_type {
        "Random" => {
            let moves = game.legal_moves();
            let mv = if moves.is_empty() {
                None
            } else {
                Some(moves[rand::thread_rng().gen_range(0..moves.len())])
            };
            (mv, Vec::new(), false)
        }
        "Basic" => (books::get_basic_move(&game), Vec::new(), false),
        "Minimax" => {
            if !c_minimax {
                return Err(String::from(
                    "Minimax requires the native engine (python dev.py build)",
                ));
            }
            let mv = match game {
                Game::Normal(n) => capi::minimax_normal(&n.cells, n.current)
                    .map(|(best, _)| Move::Normal(best as u8)),
                Game::Ultimate(ref g) => capi::minimax_ultimate(g, depth, &opts).map(from_code),
            };
            (mv, Vec::new(), false)
        }
        "Minimax Pro" => {
            if !c_minimax {
                return Err(String::from(
                    "Minimax Pro requires the native engine (python dev.py build)",
                ));
            }
            let mv = match game {
                Game::Normal(n) => capi::minimax_normal(&n.cells, n.current)
                    .map(|(best, _)| Move::Normal(best as u8)),
                Game::Ultimate(g) => {
                    capi::minimax_pro(&g, depth, pro_time_ms, &pro).map(|(code, _)| from_code(code))
                }
            };
            (mv, Vec::new(), false)
        }
        "MCTS" => match game {
            Game::Normal(n) => {
                let (mv, stats) = mcts_normal(&n, budget, std::f64::consts::SQRT_2);
                (mv, stats, true)
            }
            Game::Ultimate(g) => {
                if !c_mcts {
                    return Err(String::from(
                        "the MCTS family requires the native engine (python dev.py build)",
                    ));
                }
                let (mv, stats) = mcts_move(&g, budget, &opts, reuse, multithreaded, workers);
                (mv, stats, true)
            }
        },
        "MCTS+RAVE" | "MCTS+GRAVE" => {
            if !c_mcts {
                return Err(String::from(
                    "the MCTS family requires the native engine (python dev.py build)",
                ));
            }
            let Some(g) = game.ultimate() else {
                return Err(String::from(
                    "the MCTS family applies to Ultimate boards only",
                ));
            };
            let (mv, stats) = rave_grave_move(
                g,
                budget,
                ai_type == "MCTS+GRAVE",
                rave_k,
                &opts,
                reuse,
                multithreaded,
                workers,
            );
            (mv, stats, true)
        }
        "MCTS+MCPS" => {
            if !c_mcts {
                return Err(String::from(
                    "the MCTS family requires the native engine (python dev.py build)",
                ));
            }
            let Some(g) = game.ultimate() else {
                return Err(String::from(
                    "the MCTS family applies to Ultimate boards only",
                ));
            };
            let (mv, stats) = mcps_move(g, budget, &opts, reuse, multithreaded, workers);
            (mv, stats, true)
        }
        "MCTS+Hybrid" => {
            if !c_mcts {
                return Err(String::from(
                    "the MCTS family requires the native engine (python dev.py build)",
                ));
            }
            let Some(g) = game.ultimate() else {
                return Err(String::from(
                    "the MCTS family applies to Ultimate boards only",
                ));
            };
            let (mv, stats) = hybrid_move(g, budget, rave_k, &opts, reuse, multithreaded, workers);
            (mv, stats, true)
        }
        "UBFM" | "Descent" => {
            if !c_mcts {
                return Err(String::from(
                    "UBFM/Descent requires the native engine (python dev.py build)",
                ));
            }
            let Some(g) = game.ultimate() else {
                return Err(String::from("UBFM/Descent applies to Ultimate boards only"));
            };
            let (mv, stats) = ubfm_descent_move(g, budget, ai_type == "Descent", &opts, reuse);
            (mv, stats, true)
        }
        "Flat MCTS" => {
            if !c_mcts {
                return Err(String::from(
                    "Flat MCTS requires the native engine (python dev.py build)",
                ));
            }
            let Some(g) = game.ultimate() else {
                return Err(String::from("Flat MCTS applies to Ultimate boards only"));
            };
            let n_moves = g.legal().len().max(1) as u32;
            let per_move = clamp_c_i32((budget / n_moves) as i64);
            let seed = rand::thread_rng().gen::<u64>();
            let mv = capi::flat_mcts(g, per_move, seed, &opts).map(from_code);
            (mv, Vec::new(), false)
        }
        "Solver" => match game {
            Game::Normal(n) => (
                tablebase::solver_move(&n).map(|m| Move::Normal(m as u8)),
                Vec::new(),
                false,
            ),
            Game::Ultimate(g) => {
                if !c_mcts {
                    return Err(String::from(
                        "Solver requires the native engine (python dev.py build)",
                    ));
                }
                let (mv, stats) = mcts_move(&g, budget, &opts, reuse, multithreaded, workers);
                (mv, stats, true)
            }
        },
        "AlphaZero" => {
            return Err(String::from(
                "AlphaZero is served by the inference runtime (rustinfer)",
            ));
        }
        other => return Err(format!("Unknown AI type: {other}")),
    };

    let mut resp = json!({
        "ok": true,
        "move": mv.map(|m| m.to_json()).unwrap_or(Value::Null),
        "note": Value::Null,
        "top": Value::Null,
        "progress": Value::Null,
    });
    if hooks {
        apply_hooks(resp.as_object_mut().expect("object"), &stats, mv, budget);
    }
    Ok(resp)
}

fn handle_search(v: &Value) -> Result<Value, String> {
    let game = Game::from_json(v.get("game").ok_or("missing 'game'")?)?;
    let algo = v
        .get("algo")
        .and_then(Value::as_str)
        .ok_or("missing 'algo'")?;
    let opts = parse_opts(v.get("opts"));
    let seed = v
        .get("seed")
        .and_then(Value::as_u64)
        .unwrap_or_else(|| rand::thread_rng().gen::<u64>());
    match algo {
        "mcts" | "rave" | "grave" | "mcps" | "hybrid" | "ubfm" | "descent" => {
            let Some(g) = game.ultimate() else {
                return Err(String::from("Ultimate boards only"));
            };
            let iterations =
                clamp_c_i32(v.get("iterations").and_then(Value::as_i64).unwrap_or(800));
            let k = v
                .get("k")
                .and_then(Value::as_i64)
                .unwrap_or(150)
                .clamp(0, MAX_C_ITERS) as i32;
            let res = match algo {
                "mcts" => capi::mcts_search(g, iterations, seed, &opts, None),
                "mcps" => capi::mcps_search(g, iterations, seed, &opts, None),
                "hybrid" => capi::hybrid_search(g, iterations, seed, k, &opts, None),
                "ubfm" => capi::ubfm_search(g, iterations, seed, &opts, None),
                "descent" => capi::descent_search(g, iterations, seed, &opts, None),
                _ => capi::rave_grave_search(g, iterations, seed, k, algo == "grave", &opts, None),
            };
            let Some((mv, stats, _tree)) = res else {
                return Err(String::from("native search failed"));
            };
            let stats_json: Vec<Value> = stats
                .iter()
                .map(|s| json!([s.move_code, s.visits, s.wins, s.mover, s.draws]))
                .collect();
            Ok(json!({ "ok": true, "move": mv, "stats": stats_json }))
        }
        "minimax_ultimate" => {
            let g = game.ultimate().ok_or("Ultimate boards only")?;
            let depth = clamp_c_i32(v.get("depth").and_then(Value::as_i64).unwrap_or(3));
            let mv = capi::minimax_ultimate(g, depth, &opts).map(|c| json!([c / 9, c % 9]));
            Ok(json!({ "ok": true, "move": mv.unwrap_or(Value::Null) }))
        }
        "minimax_pro" => {
            let g = game.ultimate().ok_or("Ultimate boards only")?;
            let depth = clamp_c_i32(v.get("depth").and_then(Value::as_i64).unwrap_or(3));
            let (pro, time_ms) = parse_pro_time(v.get("pro"));
            let res = capi::minimax_pro(g, depth, time_ms, &pro);
            let (mv, score) = match res {
                Some((code, score)) => (json!([code / 9, code % 9]), score),
                None => (Value::Null, 0.0),
            };
            Ok(json!({ "ok": true, "move": mv, "score": score }))
        }
        "minimax_normal" => {
            let n = game.normal().ok_or("Normal boards only")?;
            let res = capi::minimax_normal(&n.cells, n.current);
            let (mv, score) = match res {
                Some((best, score)) => (json!(best), score),
                None => (Value::Null, 0.0),
            };
            Ok(json!({ "ok": true, "move": mv, "score": score }))
        }
        "flat_mcts" => {
            let g = game.ultimate().ok_or("Ultimate boards only")?;
            let per_move = v
                .get("per_move")
                .and_then(Value::as_i64)
                .unwrap_or(0)
                .clamp(0, MAX_C_ITERS) as i32;
            let mv = capi::flat_mcts(g, per_move, seed, &opts).map(|c| json!([c / 9, c % 9]));
            Ok(json!({ "ok": true, "move": mv.unwrap_or(Value::Null) }))
        }
        "rollout" => {
            let g = game.ultimate().ok_or("Ultimate boards only")?;
            let mark = |res: i32| match res {
                1 => Some("X"),
                2 => Some("O"),
                3 => Some("D"),
                _ => None,
            };
            if field_bool(v, "trace", false) {
                let (res, seq) = capi::rollout_trace(g, &opts, seed);
                let moves: Vec<Value> = seq.into_iter().map(|k| json!([k / 9, k % 9])).collect();
                Ok(json!({ "ok": true, "result": mark(res), "trace": moves }))
            } else {
                let res = capi::rollout(g, &opts, seed);
                Ok(json!({ "ok": true, "result": mark(res), "trace": Value::Null }))
            }
        }
        other => Err(format!("unknown search algo '{other}'")),
    }
}

fn encode_analysis(a: &Analysis) -> Value {
    let items: Vec<Value> = a
        .items
        .iter()
        .map(|it| json!({ "move": it.mv.to_json(), "pct": it.pct, "reason": it.reason }))
        .collect();
    let (x, d, o) = a.rates;
    json!({ "ok": true, "items": items, "rates": [x, d, o] })
}

fn handle_analyze(v: &Value) -> Result<Value, String> {
    let game = Game::from_json(v.get("game").ok_or("missing 'game'")?)?;
    let opts = parse_opts(v.get("opts"));
    let budget = v
        .get("budget")
        .and_then(Value::as_u64)
        .map(|n| n.clamp(1, MAX_C_ITERS as u64) as u32)
        .unwrap_or(2000);
    let reuse = field_bool(v, "tree_reuse", true);
    let multithreaded = field_bool(v, "multithreaded", false);
    let workers = v.get("workers").and_then(Value::as_i64).unwrap_or(8);
    if game.is_over() {
        let a = Analysis {
            items: Vec::new(),
            rates: analysis::terminal_rates(game.result_code()),
        };
        return Ok(encode_analysis(&a));
    }
    let a = match game {
        Game::Normal(_) => {
            analysis::analyze_normal(&game).ok_or_else(|| String::from("normal analysis failed"))?
        }
        Game::Ultimate(_) => {
            analysis::analyze_ultimate(&game, budget, &opts, reuse, multithreaded, workers)?
        }
    };
    Ok(encode_analysis(&a))
}

fn handle_tables(v: &Value) -> Result<Value, String> {
    let tb = tablebase::global();
    if let Some(path) = v.get("write").and_then(Value::as_str) {
        tb.write_file(path)?;
    }
    Ok(json!({
        "ok": true,
        "stats": {
            "bytes": tablebase::STATES,
            "reachable": tb.reachable(),
            "terminal": tb.terminal(),
            "empty_board": tb.value(0),
        }
    }))
}

fn handle_tablebase_value(v: &Value) -> Result<Value, String> {
    let board = v
        .get("board")
        .and_then(Value::as_str)
        .ok_or("missing 'board'")?;
    let raw_cur = v.get("current").and_then(Value::as_u64).unwrap_or(0);
    if raw_cur > 1 {
        return Err(format!(
            "invalid 'current' player: {raw_cur} (expected 0 or 1)"
        ));
    }
    let current = raw_cur as u8;
    let n = Normal::from_board_str(board, current)?;
    let val = tablebase::global().value_of(&n.cells);
    Ok(json!({ "ok": true, "value": val, "reachable": val.is_some() }))
}

fn game_or_err(v: &Value) -> Result<Game, String> {
    Game::from_json(v.get("game").ok_or("missing 'game'")?)
}

fn handle_opening_book(v: &Value) -> Result<Value, String> {
    let game = game_or_err(v)?;
    let book = match v.get("book") {
        None | Some(Value::Null) => Book::default_book(),
        Some(b) => Book::from_json(b)?,
    };
    let mv = books::opening_book_move(&game, &book);
    Ok(json!({ "ok": true, "move": mv.map(|m| m.to_json()).unwrap_or(Value::Null) }))
}

fn handle_request_inner(req: &str) -> Result<Value, String> {
    let v: Value = serde_json::from_str(req).map_err(|e| format!("bad json: {e}"))?;
    let op = v
        .get("op")
        .and_then(Value::as_str)
        .ok_or_else(|| String::from("missing 'op'"))?;
    match op {
        "ping" => Ok(json!({ "ok": true })),
        "reset" => {
            clear_cache();
            Ok(json!({ "ok": true }))
        }
        "move" => handle_move(&v),
        "search" => handle_search(&v),
        "analyze" => handle_analyze(&v),
        "basic" => {
            let game = game_or_err(&v)?;
            Ok(
                json!({ "ok": true, "move": books::get_basic_move(&game).map(|m| m.to_json()).unwrap_or(Value::Null) }),
            )
        }
        "opening_book" => handle_opening_book(&v),
        "tables" => handle_tables(&v),
        "tablebase_value" => handle_tablebase_value(&v),
        "config_load" => {
            let (cfg, path) = crate::config::AppConfig::load();
            Ok(json!({
                "ok": true,
                "path": path.display().to_string(),
                "config": cfg,
            }))
        }
        "i18n_tr" => {
            let lang_s = v.get("lang").and_then(Value::as_str).unwrap_or("zh-Hant");
            let key = v.get("key").and_then(Value::as_str).unwrap_or("");
            let lang = crate::i18n::Lang::from_str_lossy(lang_s);
            Ok(json!({ "ok": true, "text": crate::i18n::tr(lang, key) }))
        }
        "eventlog_append" => {
            let enabled = field_bool(&v, "enabled", true);
            let Some(path) = crate::eventlog_sink::resolve_log_path(enabled) else {
                return Ok(json!({ "ok": true, "written": false }));
            };
            let rec = v
                .get("record")
                .and_then(Value::as_object)
                .cloned()
                .ok_or_else(|| String::from("missing 'record' object"))?;
            crate::eventlog_sink::append_record(&path, rec)?;
            Ok(json!({ "ok": true, "written": true }))
        }
        other => Err(format!("unknown op '{other}'")),
    }
}

/// Handle one JSON request; never panics — errors come back as
/// `{"ok": false, "error": ...}`.
pub fn handle_request(req: &str) -> String {
    let result = std::panic::catch_unwind(|| handle_request_inner(req)).unwrap_or_else(|_| {
        Err(String::from(
            "native engine panicked while handling the request",
        ))
    });
    match result {
        Ok(v) => v.to_string(),
        Err(e) => json!({ "ok": false, "error": e }).to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ultimate_payload(
        px: [u16; 9],
        po: [u16; 9],
        mx: u16,
        mo: u16,
        current: u8,
        active: i32,
    ) -> Value {
        json!({ "kind": "ultimate", "px": px, "po": po, "mx": mx, "mo": mo, "current": current, "active": active })
    }

    fn forced_win() -> Value {
        // X has two marks in macro 2 (cells 4 and 6? code): the same position
        // tests/test_ai.py::test_ultimate_game_winning_moves seeds (px[2]=3,
        // mx=0b11, active=2, X to move) -> winning move (2,2).
        let mut px = [0u16; 9];
        px[2] = 3;
        ultimate_payload(px, [0; 9], 0b0000_0011, 0, 0, 2)
    }

    fn request(v: Value) -> Value {
        let s = handle_request(&v.to_string());
        serde_json::from_str(&s).expect("engine replies with JSON")
    }

    #[test]
    fn move_dispatch_finds_forced_win_across_engines() {
        let game = forced_win();
        for ai_type in [
            "Minimax",
            "Minimax Pro",
            "MCTS+RAVE",
            "MCTS+GRAVE",
            "MCTS+MCPS",
            "MCTS+Hybrid",
            "UBFM",
            "Descent",
            "Solver",
        ] {
            let mut req = json!({ "op": "move", "game": game, "ai_type": ai_type, "budget": 1200, "depth": 4 });
            req["opening_book"] = json!(false);
            let resp = request(req);
            assert_eq!(resp["ok"], true, "{ai_type}: {resp}");
            assert_eq!(resp["move"], json!([2, 2]), "{ai_type}: {resp}");
        }
    }

    #[test]
    fn mcts_move_fills_trace_hooks_and_book_notes() {
        // out-of-book position: X (0,0), O (0,4)
        let mut px = [0u16; 9];
        px[0] = 1;
        let mut po = [0u16; 9];
        po[0] = 1 << 4;
        let game = ultimate_payload(px, po, 0, 0, 0, 4);
        let resp = request(json!({
            "op": "move", "game": game, "ai_type": "MCTS", "budget": 200, "tree_reuse": true
        }));
        assert_eq!(resp["ok"], true, "{resp}");
        assert!(resp["move"].is_array());
        let top = resp["top"].as_array().expect("top list");
        assert!(!top.is_empty() && top.len() <= 3);
        assert!(resp["progress"].is_object());

        // empty board hits the opening book
        let fresh = ultimate_payload([0; 9], [0; 9], 0, 0, 0, -1);
        let resp =
            request(json!({ "op": "move", "game": fresh, "ai_type": "MCTS", "budget": 200 }));
        assert_eq!(resp["note"], "opening book");
        assert!(resp["top"].is_null());
    }

    #[test]
    fn normal_dispatch_and_analysis() {
        // X X . / O O . / . . . : only winning move is 2 (top row)
        let normal = json!({ "kind": "normal", "board": "XX.OO....", "current": 0 });
        let resp =
            request(json!({ "op": "move", "game": normal, "ai_type": "Solver", "budget": 100 }));
        assert_eq!(resp["ok"], true, "{resp}");
        assert_eq!(resp["move"], json!(2), "{resp}");

        let resp = request(json!({ "op": "analyze", "game": normal, "budget": 100 }));
        assert_eq!(resp["ok"], true, "{resp}");
        assert!(resp["items"].as_array().is_some());
        assert_eq!(resp["items"][0]["reason"], "Win");

        // terminal draw → rates (0, 1, 0), no items
        let done = json!({ "kind": "normal", "board": "XXOOOXXOX", "current": 0 });
        let resp = request(json!({ "op": "analyze", "game": done, "budget": 100 }));
        assert_eq!(resp["rates"], json!([0.0, 1.0, 0.0]));
        assert_eq!(resp["items"], json!([]));
    }

    #[test]
    fn tablebase_matches_the_committed_state_counts() {
        let resp = request(json!({ "op": "tables" }));
        assert_eq!(resp["ok"], true);
        assert_eq!(resp["stats"]["reachable"], 5478);
        assert_eq!(resp["stats"]["empty_board"], 0);
        let resp = request(json!({ "op": "tablebase_value", "board": ".........","current": 0 }));
        assert_eq!(resp["value"], 0);
        assert_eq!(resp["reachable"], true);
    }

    #[test]
    fn unknown_engine_and_bad_requests_are_errors_not_panics() {
        let game = ultimate_payload([0; 9], [0; 9], 0, 0, 0, -1);
        let resp = request(json!({ "op": "move", "game": game, "ai_type": "Nope" }));
        assert_eq!(resp["ok"], false);
        let raw: Value = serde_json::from_str(&handle_request("{not json")).unwrap();
        assert_eq!(raw["ok"], false);
        let raw: Value = serde_json::from_str(&handle_request("{\"op\":\"ping\"}")).unwrap();
        assert_eq!(raw["ok"], true);
    }

    #[test]
    fn normal_rejects_ultimate_only_mcts_variants_with_clear_error() {
        let game = json!({ "kind": "normal", "board": ".........", "current": 0 });
        let resp = request(
            json!({ "op": "move", "game": game, "ai_type": "MCTS+GRAVE", "opening_book": false }),
        );
        assert_eq!(resp["ok"], false);
        assert!(resp["error"]
            .as_str()
            .unwrap()
            .contains("Ultimate boards only"));
    }

    #[test]
    fn mcts_normal_takes_winning_move_and_blocks() {
        // X has 0, 1 -> must take 2 to win
        let mut g = Normal::fresh();
        for mv in [0, 3, 1, 4] {
            g.apply(mv).unwrap();
        }
        let (mv, stats) = mcts_normal(&g, 400, std::f64::consts::SQRT_2);
        assert_eq!(mv, Some(Move::Normal(2)));
        assert!(!stats.is_empty());

        // O threatens 3, 4 -> X must block at 5
        let mut g2 = Normal::fresh();
        for mv in [0, 3, 8, 4] {
            g2.apply(mv).unwrap();
        }
        let (mv2, _) = mcts_normal(&g2, 400, std::f64::consts::SQRT_2);
        assert_eq!(mv2, Some(Move::Normal(5)));
    }
}
