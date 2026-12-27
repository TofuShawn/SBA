// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! Search engine: the two modes behind `SearchLimits::batch_size`, dispatched by
//! [`search_position`]. `batch_size` 0/1 runs the serial loop (`tree::search_once`);
//! any value above 1 runs the leaf-parallel WAVE loop (`search_wave`) that python's default
//! BATCH_SIZE=256 uses, with virtual-loss best_child selection and one batched
//! evaluate per round. Layer-3 diagnosis: serial is bit-faithful to python
//! `batch_size=1` (KL 0.0000), and the two modes do not converge with budget.

use rand::RngCore;
use sba_game::SbaGame;

use crate::tree::{
    expand_with_priors, search_once, softmax81, terminal_value, Evaluator, Tree, NO_NODE,
};

/// python's BATCH_SIZE: the default GPU coalescing batch width (and legacy
/// wave width when explicitly requested).
pub const DEFAULT_BATCH_SIZE: usize = 256;

/// Recommended per-tree leaf-parallel wave width for a given simulation budget,
/// avoiding visit over-dispersion at low/medium budgets while cross-game
/// self-play (`worker.rs`) independently coalesces multiple trees up to the
/// GPU's full batch width (256).
pub fn adaptive_wave_size(sims: u32) -> usize {
    let w = match sims {
        0..=100 => 16,
        101..=300 => 32,
        301..=1000 => 64,
        _ => 128,
    };
    w.min(sims.max(1) as usize)
}

/// Virtual loss added per in-flight selection in wave mode: `1.0` keeps
/// `-(wins + v_wins) / (visits + v_visits)` strictly within `[-1.0, +1.0]`
/// so in-flight leaves can never score below a proven terminal loss (`-1.0`).
pub const VIRTUAL_LOSS: f32 = 1.0;

/// Legacy virtual loss (`2.0`) kept only for frozen `SBA_PUCT_LEGACY_FPU=1`
/// golden parity vectors (`tests/test_wave_golden.py`).
const LEGACY_VIRTUAL_LOSS: f32 = 2.0;

/// Default KataGo/Leela-style First Play Urgency (FPU) reduction on `[-1, 1]`
/// value heads. Unvisited children start at
/// `(parent_q - fpu_reduction * visited_prior.sqrt()).max(-1.0)` plus the PUCT
/// prior bonus, so search follows policy priors from visit #1 instead of
/// sweeping every low-prior move in legal-index order.
pub const DEFAULT_FPU_REDUCTION: f32 = 0.25;

/// Sentinel for [`SearchLimits::fpu_reduction`] that restores legacy
/// `f32::INFINITY` unvisited selection (used by `tests/test_wave_golden.py`
/// via `SBA_PUCT_LEGACY_FPU=1`).
pub const FPU_LEGACY_INFINITY: f32 = -1.0;

/// Resolve the active FPU reduction from `SBA_PUCT_LEGACY_FPU` (`1`/`true`
/// selects [`FPU_LEGACY_INFINITY`]; unset or `0` uses [`DEFAULT_FPU_REDUCTION`]).
pub fn default_fpu_reduction() -> f32 {
    match std::env::var("SBA_PUCT_LEGACY_FPU") {
        Ok(v) if v == "1" || v.eq_ignore_ascii_case("true") => FPU_LEGACY_INFINITY,
        _ => DEFAULT_FPU_REDUCTION,
    }
}

/// Per-game search knobs. `batch_size` mirrors python's `mcts_search(batch_size=...)`:
/// 0/1 = serial (settled stats per selection), >1 = leaf-parallel wave mode with
/// [`DEFAULT_BATCH_SIZE`] (256) as python's default.
pub struct SearchLimits {
    pub sims: u32,
    pub c_puct: f32,
    pub dirichlet_eps: f32,
    pub batch_size: usize,
    pub fpu_reduction: f32,
}

/// Virtual loss along a leaf->root chain (`v_visits += 1.0`, `v_wins += vl`).
fn add_virtual_loss(tree: &mut Tree, mut cur: u32, vl: f32) {
    while cur != NO_NODE {
        let node = &mut tree.nodes[cur as usize];
        node.v_visits += 1.0;
        node.v_wins += vl;
        cur = node.parent;
    }
}

/// Wave-mode backprop: strip virtual stats and accumulate sign-flipped real
/// stats in one leaf->root walk.
fn backprop_wave(tree: &mut Tree, mut cur: u32, value: f32, vl: f32) {
    let mut value = if value.is_finite() {
        value.clamp(-1.0, 1.0)
    } else {
        0.0
    };
    while cur != NO_NODE {
        let node = &mut tree.nodes[cur as usize];
        node.v_visits -= 1.0;
        node.v_wins -= vl;
        node.visits += 1.0;
        node.wins += value;
        value = -value;
        cur = node.parent;
    }
}

fn rollback_virtual_loss(tree: &mut Tree, leaf: u32, vl: f32) {
    tree.nodes[leaf as usize].queued_wave = 0;
    let mut cur = leaf;
    while cur != NO_NODE {
        let node = &mut tree.nodes[cur as usize];
        node.v_visits -= 1.0;
        node.v_wins -= vl;
        cur = node.parent;
    }
}

/// Leaf-parallel wave search — mcts_search's batched loop. Per round: select up to
/// `batch_size` leaves under virtual loss, stop at an already-queued leaf (including
/// terminals when non-terminal leaves are pending in the wave), backprop terminals
/// immediately, then one batched evaluate followed by real backprop + full expansion
/// in selection order. Real stats settle only between waves.
fn search_wave(
    tree: &mut Tree,
    eval: &mut dyn Evaluator,
    limits: &SearchLimits,
    rng: &mut dyn RngCore,
) -> Result<(), String> {
    let legacy_wave = limits.fpu_reduction < 0.0;
    let vl = if legacy_wave {
        LEGACY_VIRTUAL_LOSS
    } else {
        VIRTUAL_LOSS
    };
    let mut iterations: u32 = 0;
    let mut batch: Vec<u32> = Vec::with_capacity(limits.batch_size);
    while iterations < limits.sims {
        let wave_id = tree.next_wave_stamp();
        batch.clear();
        while iterations < limits.sims && batch.len() < limits.batch_size {
            let leaf = tree.descend(limits.c_puct, limits.fpu_reduction);
            let leaf_node = &tree.nodes[leaf as usize];
            let terminal = leaf_node.state.is_over();
            // Stop collecting once a leaf would queue twice in the same wave.
            // For terminals, break whenever pending NN evaluations exist so
            // known losing terminals cannot drain the budget before in-flight
            // evaluations settle.
            if leaf_node.queued_wave == wave_id
                && (!terminal || (!legacy_wave && !batch.is_empty()))
            {
                break;
            }
            iterations += 1;
            if terminal {
                let tv = terminal_value(leaf_node.state.result());
                tree.nodes[leaf as usize].queued_wave = wave_id;
                tree.backprop(leaf, tv);
            } else {
                tree.nodes[leaf as usize].queued_wave = wave_id;
                add_virtual_loss(tree, leaf, vl);
                batch.push(leaf);
            }
        }
        // ---- ONE batched evaluate, then real backprop + expansion each ----
        if !batch.is_empty() {
            let planes: Vec<[f32; 324]> = batch
                .iter()
                .map(|&id| tree.nodes[id as usize].state.planes())
                .collect();
            let replies = match eval.evaluate_batch(planes) {
                Ok(r) if r.len() == batch.len() => r,
                Ok(r) => {
                    let got = r.len();
                    let want = batch.len();
                    for leaf in batch.drain(..) {
                        rollback_virtual_loss(tree, leaf, vl);
                    }
                    return Err(format!(
                        "evaluator returned {got} rows for {want} leaves (strict zip, python :409)"
                    ));
                }
                Err(e) => {
                    for leaf in batch.drain(..) {
                        rollback_virtual_loss(tree, leaf, vl);
                    }
                    return Err(e);
                }
            };
            let mut iter = batch.drain(..).zip(replies);
            while let Some((leaf, (logits, value))) = iter.next() {
                let probs = softmax81(&logits);
                backprop_wave(tree, leaf, value, vl);
                if let Err(e) = expand_with_priors(tree, leaf, &probs, limits, rng) {
                    for (rem_leaf, _) in iter {
                        rollback_virtual_loss(tree, rem_leaf, vl);
                    }
                    return Err(e);
                }
            }
        }
    }
    Ok(())
}

/// Per-child search summary (move_code, visits, accumulated child wins, policy prior).
#[derive(Clone, Copy, Debug)]
pub struct ChildStat {
    pub move_code: i32,
    pub visits: f32,
    pub wins: f32,
    pub prior: f32,
}

/// Reusable MCTS tree snapshot carried across turns in `sba_debug serve`.
pub struct SearchCache {
    tree: Tree,
    c_puct: f32,
    fpu_reduction: f32,
}

fn estimated_tree_cap(sims: u32) -> usize {
    (sims as usize).saturating_mul(10).clamp(64, 131_072)
}

impl SearchCache {
    fn prepare(&self, start: SbaGame, limits: &SearchLimits) -> Tree {
        if limits.dirichlet_eps == 0.0
            && (self.c_puct - limits.c_puct).abs() < 1e-6
            && (self.fpu_reduction - limits.fpu_reduction).abs() < 1e-6
        {
            if let Some(subroot) = self.tree.find_descendant(start, 2) {
                return self.tree.compact(subroot);
            }
        }
        Tree::with_capacity(start, estimated_tree_cap(limits.sims))
    }

    pub fn root_visits(&self) -> f32 {
        self.tree.root_node().visits
    }
}

/// Run `limits.sims` simulations on `tree` and summarise root child stats + Q.
fn run_tree_search(
    tree: &mut Tree,
    eval: &mut dyn Evaluator,
    limits: &SearchLimits,
    rng: &mut dyn RngCore,
) -> Result<(Vec<ChildStat>, f32), String> {
    if limits.batch_size <= 1 {
        for _ in 0..limits.sims {
            search_once(tree, eval, limits, rng)?;
        }
    } else {
        search_wave(tree, eval, limits, rng)?;
    }
    let stats: Vec<ChildStat> = tree
        .root_children()
        .iter()
        .map(|c| ChildStat {
            move_code: c.move_code,
            visits: c.visits,
            wins: c.wins,
            prior: c.prior,
        })
        .collect();
    // z = _root_value: visit-weighted mean of root side-to-move Q (-child.wins / child.visits)
    let (tot_v, tot) = stats.iter().fold((0.0f32, 0.0f32), |(v, n), c| {
        if c.visits > 0.0 {
            (v + c.visits * (-c.wins / c.visits), n + c.visits)
        } else {
            (v, n)
        }
    });
    Ok((stats, if tot > 0.0 { tot_v / tot } else { 0.0 }))
}

/// Full root summary: child stats in legal order plus root visit-weighted Q.
pub fn search_position_full(
    start: SbaGame,
    eval: &mut dyn Evaluator,
    limits: &SearchLimits,
    rng: &mut dyn RngCore,
) -> Result<(Vec<ChildStat>, f32), String> {
    let mut tree = Tree::with_capacity(start, estimated_tree_cap(limits.sims));
    run_tree_search(&mut tree, eval, limits, rng)
}

/// Subtree-reusing variant of [`search_position_full`], matching 0–2 plies down
/// `prev` when deterministic (`dirichlet_eps == 0.0` and matching `c_puct`).
pub fn search_position_cached(
    start: SbaGame,
    prev: Option<&SearchCache>,
    eval: &mut dyn Evaluator,
    limits: &SearchLimits,
    rng: &mut dyn RngCore,
) -> Result<(Vec<ChildStat>, f32, SearchCache), String> {
    let mut tree = match prev {
        Some(cache) => cache.prepare(start, limits),
        None => Tree::with_capacity(start, estimated_tree_cap(limits.sims)),
    };
    let (stats, value) = run_tree_search(&mut tree, eval, limits, rng)?;
    let next_cache = SearchCache {
        tree,
        c_puct: limits.c_puct,
        fpu_reduction: limits.fpu_reduction,
    };
    Ok((stats, value, next_cache))
}

/// Single-position root search: the search part of play_game without move sampling.
/// Runs `limits.sims` simulations (serial for batch_size 0/1, wave otherwise), then
/// returns the root counts in legal order and z = visit-weighted child Q (0.0 if none).
pub fn search_position(
    start: SbaGame,
    eval: &mut dyn Evaluator,
    limits: &SearchLimits,
    rng: &mut dyn RngCore,
) -> Result<(Vec<(i32, f32)>, f32), String> {
    let (stats, z) = search_position_full(start, eval, limits, rng)?;
    let counts = stats.into_iter().map(|c| (c.move_code, c.visits)).collect();
    Ok((counts, z))
}

/// Deterministic move pick matching `alphazero.select_move(..., temp=0.0)`:
/// keep children with visits >= max(floor, budget / divisor); if none clear
/// the bar, fall back to visited children only (`visits > 0`), and only if
/// every child is unvisited pick the highest policy prior. Ties keep the
/// first move in `stats`.
pub fn best_move_from_children(
    stats: &[ChildStat],
    budget: u32,
    min_visit_floor: u32,
    min_visit_divisor: u32,
) -> Option<i32> {
    if stats.is_empty() {
        return None;
    }
    let div = min_visit_divisor.max(1);
    let threshold = (min_visit_floor.max(budget / div)) as f32;
    let has_pool = stats.iter().any(|c| c.visits >= threshold);
    let has_visited = has_pool || stats.iter().any(|c| c.visits > 0.0);
    if !has_visited {
        let mut best_m = None;
        let mut best_p = f32::NEG_INFINITY;
        for c in stats {
            if best_m.is_none() || c.prior > best_p {
                best_p = c.prior;
                best_m = Some(c.move_code);
            }
        }
        return best_m;
    }
    let mut best_m = None;
    let mut best_q = f32::NEG_INFINITY;
    for c in stats {
        if has_pool {
            if c.visits < threshold {
                continue;
            }
        } else if c.visits <= 0.0 {
            continue;
        }
        let q = -c.wins / c.visits;
        if best_m.is_none() || q > best_q {
            best_q = q;
            best_m = Some(c.move_code);
        }
    }
    best_m
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runner::fixtures::{pol, Probed, Scripted};
    use rand::Rng;
    use rand::SeedableRng;
    use std::cell::RefCell;

    /// Wave semantics with the scripted evaluator: budget <= batch_size collects
    /// distinct leaves — wave 1 expands the root, wave 2 gives each child visits = 1.
    #[test]
    fn wave_budget_within_batch_visits_each_leaf_once() {
        let mut probe = Probed {
            // replies pop LIFO: root 0.25, then leaves 1.0 / -1.0 / 0.5
            inner: Scripted {
                replies: RefCell::new(vec![
                    (pol(&[]), 0.5),
                    (pol(&[]), -1.0),
                    (pol(&[]), 1.0),
                    (pol(&[]), 0.25),
                ]),
            },
            waves: RefCell::new(Vec::new()),
            singles: RefCell::new(0),
        };
        let limits = SearchLimits {
            sims: 4,
            c_puct: 1.5,
            dirichlet_eps: 0.0,
            batch_size: 256,
            fpu_reduction: DEFAULT_FPU_REDUCTION,
        };
        let mut rng = rand::rngs::StdRng::seed_from_u64(1);
        let (counts, z) = search_position(SbaGame::fresh(), &mut probe, &limits, &mut rng).unwrap();
        // two waves: [root] then [child0, child1, child2]
        assert_eq!(*probe.waves.borrow(), vec![1, 3]);
        assert_eq!(*probe.singles.borrow(), 0); // the serial path never ran
        assert_eq!(counts.len(), 81);
        for (k, v) in &counts {
            let want = if *k < 3 { 1.0 } else { 0.0 };
            assert_eq!(*v, want, "child {k} visits");
        }
        // z = visit-weighted mean of root-frame Q: -(1.0 + -1.0 + 0.5) / 3
        assert!((z + 0.5 / 3.0).abs() < 1e-6, "z {z}");
    }

    /// Wave shape on the fresh 81-legal board (budget 200, batch 256) mirrors python:
    /// [1, 81, 118] — root expansion, one leaf per root child, then the remainder.
    #[test]
    fn wave_shape_fresh_board_200() {
        let mut probe = Probed::uniform(256); // every sim is one eval row here
        let limits = SearchLimits {
            sims: 200,
            c_puct: 1.5,
            dirichlet_eps: 0.0,
            batch_size: 256,
            fpu_reduction: DEFAULT_FPU_REDUCTION,
        };
        let mut rng = rand::rngs::StdRng::seed_from_u64(2);
        let (counts, _z) =
            search_position(SbaGame::fresh(), &mut probe, &limits, &mut rng).unwrap();
        assert_eq!(*probe.waves.borrow(), vec![1, 81, 118]);
        assert_eq!(*probe.singles.borrow(), 0);
        // structural python-mirror properties: all 81 children visited, small max share
        assert_eq!(counts.len(), 81);
        let total: f32 = counts.iter().map(|(_, v)| v).sum();
        assert_eq!(total, 199.0); // 200 sims minus the root-expansion wave's own visit
        let max = counts.iter().map(|(_, v)| *v).fold(0.0f32, f32::max);
        assert!(max / total < 0.1, "max share {}", max / total);
        assert!(counts.iter().all(|(_, v)| *v >= 1.0));
    }

    /// Virtual stats are stripped before the real stats accumulate, so they end at
    /// exactly zero and nothing leaks into the next wave's selection.
    #[test]
    fn virtual_stats_stripped_real_stats_exact() {
        let mut probe = Probed {
            // replies pop LIFO: root 0.25, then four wave-2 leaves
            // 1.0 / -1.0 / 0.5 / 0.25 for children 0..3
            inner: Scripted {
                replies: RefCell::new(vec![
                    (pol(&[]), 0.25),
                    (pol(&[]), 0.5),
                    (pol(&[]), -1.0),
                    (pol(&[]), 1.0),
                    (pol(&[]), 0.25),
                ]),
            },
            waves: RefCell::new(Vec::new()),
            singles: RefCell::new(0),
        };
        let limits = SearchLimits {
            sims: 5,
            c_puct: 1.5,
            dirichlet_eps: 0.0,
            batch_size: 256,
            fpu_reduction: DEFAULT_FPU_REDUCTION,
        };
        let mut rng = rand::rngs::StdRng::seed_from_u64(4);
        let mut tree = Tree::new(SbaGame::fresh());
        search_wave(&mut tree, &mut probe, &limits, &mut rng).unwrap();
        assert_eq!(*probe.waves.borrow(), vec![1, 4]);
        for n in &tree.nodes {
            assert_eq!(n.v_visits, 0.0, "v_visits residue at {:?}", n.move_code);
            assert_eq!(n.v_wins, 0.0, "v_wins residue at {:?}", n.move_code);
        }
        assert_eq!(tree.root_node().visits, 5.0);
        // root perspective: +0.25, then -1.0 +1.0 -0.5 -0.25 per leaf backprop
        assert_eq!(tree.root_node().wins, ((0.25 - 1.0 + 1.0) - 0.5) - 0.25);
        for (j, c) in tree.root_children().iter().enumerate() {
            let want = match j {
                0 => (1.0, 1.0),
                1 => (1.0, -1.0),
                2 => (1.0, 0.5),
                3 => (1.0, 0.25),
                _ => (0.0, 0.0),
            };
            assert_eq!((c.visits, c.wins), want, "child {j}");
        }
    }

    /// Terminal leaves backprop terminal_value IMMEDIATELY inside the
    /// selection phase (python :377-381) — no network row is consumed: a
    /// terminal root burns the whole budget on immediate backprops with
    /// zero waves and no children.
    #[test]
    fn wave_terminal_leaves_skip_the_network() {
        // a real terminal state via seeded random playout
        let mut g = SbaGame::fresh();
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        while !g.is_over() {
            let legal = g.legal();
            let k = legal[rng.gen_range(0..legal.len())];
            g.apply(k / 9, k % 9);
        }
        let tv = terminal_value(g.result());
        let mut probe = Probed::uniform(4);
        let limits = SearchLimits {
            sims: 50,
            c_puct: 1.5,
            dirichlet_eps: 0.0,
            batch_size: 256,
            fpu_reduction: DEFAULT_FPU_REDUCTION,
        };
        let mut tree = Tree::new(g);
        search_wave(&mut tree, &mut probe, &limits, &mut rng).unwrap();
        assert!(probe.waves.borrow().is_empty()); // zero batched evaluates
        assert_eq!(*probe.singles.borrow(), 0);
        assert_eq!(tree.root_node().visits, 50.0); // every sim was an immediate terminal backprop
        assert_eq!(tree.root_node().wins, 50.0 * tv);
        assert!(tree.root_children().is_empty());
        // the same through the search_position entry: no counts, z = 0.0
        let mut probe2 = Probed::uniform(4);
        let mut rng2 = rand::rngs::StdRng::seed_from_u64(7);
        let (counts, z) = search_position(g, &mut probe2, &limits, &mut rng2).unwrap();
        assert!(counts.is_empty());
        assert_eq!(z, 0.0);
        assert!(probe2.waves.borrow().is_empty());
    }

    #[test]
    fn cache_reuses_two_ply_subtree_and_discards_rewind() {
        let mut probe = Probed::uniform(300);
        let limits = SearchLimits {
            sims: 100,
            c_puct: 1.5,
            dirichlet_eps: 0.0,
            batch_size: 256,
            fpu_reduction: DEFAULT_FPU_REDUCTION,
        };
        let mut rng = rand::rngs::StdRng::seed_from_u64(9);
        let g0 = SbaGame::fresh();
        let (stats1, _, cache1) =
            search_position_cached(g0, None, &mut probe, &limits, &mut rng).unwrap();
        assert_eq!(cache1.root_visits(), 100.0);
        let mv1 = best_move_from_children(&stats1, 100, 5, 100).unwrap();

        // Advance 2 plies (AI played mv1 -> opponent replied first legal move in macro mv1%9)
        let mut g2 = g0;
        assert_eq!(g2.apply(mv1 / 9, mv1 % 9), sba_game::OK);
        let opp = g2.legal()[0];
        assert_eq!(g2.apply(opp / 9, opp % 9), sba_game::OK);

        let (_stats2, _, cache2) =
            search_position_cached(g2, Some(&cache1), &mut probe, &limits, &mut rng).unwrap();
        // Reused subtree already had >=1 visit at depth 2, plus 100 fresh sims
        assert!(cache2.root_visits() > 100.0, "got {}", cache2.root_visits());

        // Rewinding back to g0 misses the cache and resets visits to 100.0
        let (_stats3, _, cache3) =
            search_position_cached(g0, Some(&cache2), &mut probe, &limits, &mut rng).unwrap();
        assert_eq!(cache3.root_visits(), 100.0);
    }

    #[test]
    fn best_move_applies_visit_floor_then_picks_highest_q() {
        let stats = vec![
            ChildStat {
                move_code: 10,
                visits: 4.0,
                wins: -4.0, // Q = +1.0 but below threshold 8
                prior: 0.1,
            },
            ChildStat {
                move_code: 20,
                visits: 10.0,
                wins: -2.0, // Q = +0.2
                prior: 0.2,
            },
            ChildStat {
                move_code: 30,
                visits: 12.0,
                wins: -6.0, // Q = +0.5 -> winner in pool
                prior: 0.3,
            },
        ];
        assert_eq!(best_move_from_children(&stats, 800, 5, 100), Some(30));
    }

    #[test]
    fn best_move_never_picks_unvisited_over_negative_visited() {
        let stats = vec![
            ChildStat {
                move_code: 1,
                visits: 0.0,
                wins: 0.0,
                prior: 0.9,
            },
            ChildStat {
                move_code: 2,
                visits: 2.0,
                wins: 1.6, // Q = -0.8
                prior: 0.05,
            },
            ChildStat {
                move_code: 3,
                visits: 1.0,
                wins: 0.3, // Q = -0.3 -> best visited move
                prior: 0.05,
            },
        ];
        assert_eq!(best_move_from_children(&stats, 800, 5, 100), Some(3));
    }

    #[test]
    fn best_move_all_unvisited_picks_highest_prior() {
        let stats = vec![
            ChildStat {
                move_code: 11,
                visits: 0.0,
                wins: 0.0,
                prior: 0.15,
            },
            ChildStat {
                move_code: 22,
                visits: 0.0,
                wins: 0.0,
                prior: 0.65,
            },
            ChildStat {
                move_code: 33,
                visits: 0.0,
                wins: 0.0,
                prior: 0.20,
            },
        ];
        assert_eq!(best_move_from_children(&stats, 10, 5, 100), Some(22));
    }

    #[test]
    fn adaptive_wave_size_scales_with_budget() {
        assert_eq!(adaptive_wave_size(1), 1);
        assert_eq!(adaptive_wave_size(8), 8);
        assert_eq!(adaptive_wave_size(80), 16);
        assert_eq!(adaptive_wave_size(200), 32);
        assert_eq!(adaptive_wave_size(800), 64);
        assert_eq!(adaptive_wave_size(1600), 128);
    }
}
