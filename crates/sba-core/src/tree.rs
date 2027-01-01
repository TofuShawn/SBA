// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! The PUCT tree and the leaf-evaluation contract. Mirrors `src/alphazero.py`:
//! the same PUCT formula (Q stored from the node's side to move, parent takes the
//! negation), full expansion on first visit, per-ply backprop sign flips, root-only
//! Dirichlet noise (alpha = 10/len(moves)) and the counts + 1e-8 distribution.
//! `search_once` is one serial simulation; the network sits behind [`Evaluator`].

use rand::RngCore;
use rand_distr::{Dirichlet, Distribution};
use sba_game::{SbaGame, DRAW};

use crate::wave::SearchLimits;

/// One network consultation: policy logits (81 entries — the caller
/// applies softmax81) and the value from the side-to-move's perspective.
pub trait Evaluator {
    fn evaluate(&mut self, planes: [f32; 324]) -> Result<([f32; 81], f32), String>;

    /// Batched consultation, one row per leaf, RAW logits + value, reply order = input
    /// order. Default is the serial adapter; worker.rs overrides it to batch in one send.
    fn evaluate_batch(&mut self, planes: Vec<[f32; 324]>) -> Result<Vec<([f32; 81], f32)>, String> {
        planes.into_iter().map(|p| self.evaluate(p)).collect()
    }
}

/// Terminal position value from the player who would move next's
/// perspective (alphazero.terminal_value): at a game-over state that
/// player is always the loser, so a win is -1.0 and a draw is 0.0.
pub fn terminal_value(result: i32) -> f32 {
    if result == DRAW {
        0.0
    } else {
        -1.0
    }
}

/// Softmax over the 81 logits with max subtraction (numerically stable,
/// matching torch's F.softmax path in the reference). Sanitizes non-finite
/// logits to uniform priors so NaN/+Inf cannot poison PUCT selection.
pub(crate) fn softmax81(logits: &[f32]) -> [f32; 81] {
    let mut out = [0.0f32; 81];
    if logits.len() < 81 || logits[..81].iter().any(|l| !l.is_finite()) {
        out.fill(1.0 / 81.0);
        return out;
    }
    let m = logits[..81]
        .iter()
        .cloned()
        .fold(f32::NEG_INFINITY, f32::max);
    let mut s = 0.0f32;
    for (dst, &l) in out.iter_mut().zip(&logits[..81]) {
        let e = (l - m).exp();
        *dst = e;
        s += e;
    }
    if s > 0.0 && s.is_finite() {
        for v in &mut out {
            *v /= s;
        }
    } else {
        out.fill(1.0 / 81.0);
    }
    out
}

/// Raw policy priors masked to the legal moves of `game` and renormalised
/// (alphazero.policy_vector + ai.az_policy_priors). Returns `Ok(None)` when
/// the game is over or no positive mass lands on legal moves.
pub fn policy_priors(
    game: &SbaGame,
    eval: &mut dyn Evaluator,
) -> Result<Option<Vec<(i32, f32)>>, String> {
    if game.is_over() {
        return Ok(None);
    }
    let (logits, _) = eval.evaluate(game.planes())?;
    let probs = softmax81(&logits);
    let legal = game.legal();
    if legal.is_empty() {
        return Ok(None);
    }
    let total: f32 = legal.iter().map(|&k| probs[k as usize]).sum();
    if total <= 0.0 || !total.is_finite() {
        return Ok(None);
    }
    let priors = legal
        .into_iter()
        .filter_map(|k| {
            let p = probs[k as usize] / total;
            (p > 0.0).then_some((k, p))
        })
        .collect::<Vec<_>>();
    if priors.is_empty() {
        Ok(None)
    } else {
        Ok(Some(priors))
    }
}

/// Move-selection distribution: n = counts + 1e-8; temp <= 0.01 -> one-hot argmax
/// (ties to the first move, np.argmax); else max-normalized n^(1/temp) in f64
/// so high visit counts with low temp never overflow f32 to +Inf/NaN.
pub fn distribution(counts: &[(i32, f32)], temp: f32) -> Vec<f32> {
    let mut p = vec![0.0f32; 81];
    if counts.is_empty() {
        return p;
    }
    if temp <= 0.01 {
        let (mut bi, mut bv) = (0usize, f32::NEG_INFINITY);
        for (i, &(_, v)) in counts.iter().enumerate() {
            let nv = v + 1e-8;
            if nv > bv {
                bv = nv;
                bi = i;
            }
        }
        p[counts[bi].0 as usize] = 1.0;
    } else {
        let max_v = counts
            .iter()
            .map(|&(_, v)| (v as f64) + 1e-8)
            .fold(0.0f64, f64::max)
            .max(1e-12);
        let inv_t = 1.0 / temp as f64;
        let mut s = 0.0f64;
        let mut weights = Vec::with_capacity(counts.len());
        for &(_, v) in counts {
            let w = (((v as f64) + 1e-8) / max_v).powf(inv_t);
            s += w;
            weights.push(w);
        }
        let inv_s = if s > 0.0 && s.is_finite() {
            1.0 / s
        } else {
            0.0
        };
        for (&(k, _), w) in counts.iter().zip(weights) {
            p[k as usize] = (w * inv_s) as f32;
        }
    }
    p
}

pub(crate) const NO_NODE: u32 = u32::MAX;

pub(crate) struct Node {
    pub(crate) state: SbaGame,
    pub(crate) move_code: i32,
    pub(crate) prior: f32,
    pub(crate) visits: f32,
    pub(crate) wins: f32,
    /// Virtual stats for wave search: +1 / +VIRTUAL_LOSS per in-flight selection,
    /// stripped by backprop; always zero in serial mode.
    pub(crate) v_visits: f32,
    pub(crate) v_wins: f32,
    pub(crate) parent: u32,
    pub(crate) first_child: u32,
    pub(crate) child_count: u16,
    /// Wave stamp used by `search_wave` for O(1) duplicate-leaf checks.
    pub(crate) queued_wave: u32,
}

impl Node {
    pub(crate) fn leaf(state: SbaGame, move_code: i32, prior: f32, parent: u32) -> Node {
        Node {
            state,
            move_code,
            prior,
            visits: 0.0,
            wins: 0.0,
            v_visits: 0.0,
            v_wins: 0.0,
            parent,
            first_child: 0,
            child_count: 0,
            queued_wave: 0,
        }
    }
}

/// Contiguous node arena for PUCT search. Every expanded node stores its
/// legal children consecutively at `nodes[first_child..first_child + child_count]`,
/// avoiding per-node heap allocations and path cloning.
pub struct Tree {
    pub(crate) nodes: Vec<Node>,
    pub(crate) root: u32,
    pub(crate) next_wave_id: u32,
}

impl Tree {
    pub fn new(start: SbaGame) -> Self {
        Self::with_capacity(start, 1)
    }

    pub(crate) fn with_capacity(start: SbaGame, cap: usize) -> Self {
        let mut nodes = Vec::with_capacity(cap.max(1));
        nodes.push(Node::leaf(start, -1, 0.0, NO_NODE));
        Self {
            nodes,
            root: 0,
            next_wave_id: 0,
        }
    }

    pub(crate) fn root_node(&self) -> &Node {
        &self.nodes[self.root as usize]
    }

    pub(crate) fn children(&self, id: u32) -> &[Node] {
        let n = &self.nodes[id as usize];
        if n.child_count == 0 {
            &[]
        } else {
            let s = n.first_child as usize;
            &self.nodes[s..s + n.child_count as usize]
        }
    }

    pub(crate) fn root_children(&self) -> &[Node] {
        self.children(self.root)
    }

    /// Allocate a monotonically increasing non-zero wave stamp; wraps cleanly by
    /// clearing stale stamps if ever exhausted.
    pub(crate) fn next_wave_stamp(&mut self) -> u32 {
        if self.next_wave_id == u32::MAX {
            for n in &mut self.nodes {
                n.queued_wave = 0;
            }
            self.next_wave_id = 0;
        }
        self.next_wave_id += 1;
        self.next_wave_id
    }

    /// PUCT over real+virtual stats.
    ///
    /// When `fpu_reduction >= 0.0`, unvisited children use KataGo/Leela-style
    /// FPU reduction (`(parent_q - fpu_reduction * visited_prior.sqrt()).max(-1.0)`)
    /// plus `c_puct * prior * sqrt_parent`, so PUCT follows policy priors from
    /// visit #1 and avoids sweeping low-prior moves.
    ///
    /// When `fpu_reduction < 0.0` (`FPU_LEGACY_INFINITY`), unvisited children
    /// return `f32::INFINITY` with first-child tie-breaking, matching the frozen
    /// `wave_golden` reference.
    fn best_child_id(&self, id: u32, c_puct: f32, fpu_reduction: f32) -> u32 {
        let parent = &self.nodes[id as usize];
        let sqrt_parent = (parent.visits + parent.v_visits).sqrt();
        let start = parent.first_child as usize;
        let count = parent.child_count as usize;
        let children = &self.nodes[start..start + count];

        let fpu_q = if fpu_reduction >= 0.0 {
            // Use real parent Q (excluding virtual loss) so in-flight wave
            // selections never inflate the parent baseline.
            let parent_q = if parent.visits > 0.0 {
                parent.wins / parent.visits
            } else {
                0.0
            };
            let visited_prior: f32 = children
                .iter()
                .filter(|c| c.visits + c.v_visits > 0.0)
                .map(|c| c.prior)
                .sum();
            (parent_q - fpu_reduction * visited_prior.sqrt()).max(-1.0)
        } else {
            f32::INFINITY
        };

        let (mut best_offset, mut best_val) = (0usize, f32::NEG_INFINITY);
        for (i, c) in children.iter().enumerate() {
            let visits = c.visits + c.v_visits;
            let uct = if visits == 0.0 {
                if fpu_reduction >= 0.0 {
                    fpu_q + c_puct * c.prior * sqrt_parent
                } else {
                    f32::INFINITY
                }
            } else {
                -(c.wins + c.v_wins) / visits + c_puct * c.prior * sqrt_parent / (1.0 + visits)
            };
            if uct > best_val {
                best_val = uct;
                best_offset = i;
            }
        }
        (start + best_offset) as u32
    }

    /// Descend greedily under PUCT until reaching an unexpanded or terminal leaf.
    pub(crate) fn descend(&self, c_puct: f32, fpu_reduction: f32) -> u32 {
        let mut cur = self.root;
        while self.nodes[cur as usize].child_count > 0 {
            cur = self.best_child_id(cur, c_puct, fpu_reduction);
        }
        cur
    }

    /// Accumulate visits and sign-flipped wins from `leaf` up to `root`.
    pub(crate) fn backprop(&mut self, leaf: u32, value: f32) {
        let mut value = if value.is_finite() {
            value.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let mut cur = leaf;
        while cur != NO_NODE {
            let node = &mut self.nodes[cur as usize];
            node.visits += 1.0;
            node.wins += value;
            value = -value;
            cur = node.parent;
        }
    }

    /// Locate a subtree matching `target` within `max_plies` steps from `root`.
    pub(crate) fn find_descendant(&self, target: SbaGame, max_plies: usize) -> Option<u32> {
        let mut cur = self.root;
        for _ in 0..=max_plies {
            let st = self.nodes[cur as usize].state;
            if st == target {
                return Some(cur);
            }
            let mv = st.step_toward(&target)?;
            let fc = self.nodes[cur as usize].first_child as usize;
            let cnt = self.nodes[cur as usize].child_count as usize;
            let offset = (0..cnt).find(|&i| self.nodes[fc + i].move_code == mv)?;
            cur = (fc + offset) as u32;
        }
        None
    }

    /// Copy the live subtree rooted at `subroot` into a compact arena, dropping
    /// unreachable sibling branches while keeping children slices contiguous.
    pub(crate) fn compact(&self, subroot: u32) -> Tree {
        let mut root_node = Node::leaf(
            self.nodes[subroot as usize].state,
            -1,
            self.nodes[subroot as usize].prior,
            NO_NODE,
        );
        root_node.visits = self.nodes[subroot as usize].visits;
        root_node.wins = self.nodes[subroot as usize].wins;
        let mut new_nodes = vec![root_node];
        let mut queue = std::collections::VecDeque::from([(subroot, 0u32)]);
        while let Some((old_id, new_id)) = queue.pop_front() {
            let old_n = &self.nodes[old_id as usize];
            let cnt = old_n.child_count;
            if cnt == 0 {
                continue;
            }
            let old_fc = old_n.first_child as usize;
            let new_fc = new_nodes.len() as u32;
            new_nodes.reserve(cnt as usize);
            for (offset, src) in self.nodes[old_fc..old_fc + cnt as usize].iter().enumerate() {
                let child_new_id = new_nodes.len() as u32;
                let mut dst = Node::leaf(src.state, src.move_code, src.prior, new_id);
                dst.visits = src.visits;
                dst.wins = src.wins;
                new_nodes.push(dst);
                if src.child_count > 0 {
                    queue.push_back(((old_fc + offset) as u32, child_new_id));
                }
            }
            new_nodes[new_id as usize].first_child = new_fc;
            new_nodes[new_id as usize].child_count = cnt;
        }
        Tree {
            nodes: new_nodes,
            root: 0,
            next_wave_id: 0,
        }
    }
}

/// Full expansion on first visit; legal priors are renormalized over `moves`
/// (uniform fallback when the legal mass is non-positive or non-finite), then
/// root-only Dirichlet mixing (1-eps)*p + eps*eta with alpha = 10/n is applied.
pub(crate) fn expand_with_priors(
    tree: &mut Tree,
    leaf: u32,
    probs: &[f32],
    limits: &SearchLimits,
    rng: &mut dyn RngCore,
) -> Result<(), String> {
    let at_root = leaf == tree.root;
    let parent_state = tree.nodes[leaf as usize].state;
    let mut move_buf = [0i32; 81];
    let n = parent_state.legal_into(&mut move_buf);
    let moves = &move_buf[..n];
    let legal_sum: f32 = moves.iter().map(|&k| probs[k as usize]).sum();
    let use_norm = legal_sum > 0.0 && legal_sum.is_finite();
    let inv_sum = if use_norm { 1.0 / legal_sum } else { 0.0 };
    let uniform = if n > 0 { 1.0 / n as f32 } else { 0.0 };
    let use_dirichlet = at_root && limits.dirichlet_eps > 0.0 && n > 0;
    let eta: Vec<f64> = if use_dirichlet {
        if n == 1 {
            vec![1.0]
        } else {
            let alpha = 10.0 / n as f64;
            let alphas = [alpha; 81];
            Dirichlet::new(&alphas[..n])
                .map_err(|e| e.to_string())?
                .sample(rng)
        }
    } else {
        Vec::new()
    };
    let first_child =
        u32::try_from(tree.nodes.len()).map_err(|_| String::from("search tree arena overflow"))?;
    let count = u16::try_from(n).map_err(|_| String::from("legal moves exceed u16"))?;
    tree.nodes.reserve(n);
    for (j, &k) in moves.iter().enumerate() {
        let p = if use_norm {
            probs[k as usize] * inv_sum
        } else {
            uniform
        };
        let prior = if use_dirichlet {
            (1.0 - limits.dirichlet_eps) * p + limits.dirichlet_eps * eta[j] as f32
        } else {
            p
        };
        let (m, i) = (k / 9, k % 9);
        let mut child_state = parent_state;
        child_state.apply(m, i);
        tree.nodes.push(Node::leaf(child_state, k, prior, leaf));
    }
    tree.nodes[leaf as usize].first_child = first_child;
    tree.nodes[leaf as usize].child_count = count;
    Ok(())
}

/// One PUCT simulation: select down the best_child chain -> evaluate the
/// leaf -> expand in full -> backprop. Terminal leaves skip the network
/// and backprop terminal_value, like mcts_search.
pub(crate) fn search_once(
    tree: &mut Tree,
    eval: &mut dyn Evaluator,
    limits: &SearchLimits,
    rng: &mut dyn RngCore,
) -> Result<(), String> {
    let leaf = tree.descend(limits.c_puct, limits.fpu_reduction);
    let leaf_state = tree.nodes[leaf as usize].state;

    if leaf_state.is_over() {
        tree.backprop(leaf, terminal_value(leaf_state.result()));
        return Ok(());
    }

    // evaluate the leaf: policy logits -> softmax priors
    let planes = leaf_state.planes();
    let (logits, value) = eval.evaluate(planes)?;
    let probs = softmax81(&logits);

    expand_with_priors(tree, leaf, &probs, limits, rng)?;
    tree.backprop(leaf, value);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runner::fixtures::{pol, Probed, Scripted};
    use crate::wave::{search_position, DEFAULT_FPU_REDUCTION, FPU_LEGACY_INFINITY};
    use rand::SeedableRng;
    use sba_game::{O_WINS, X_WINS};
    use std::cell::RefCell;

    #[test]
    fn terminal_draw_is_zero_loss_is_minus_one() {
        // build a real terminal state: fill a full draw? simpler: trust
        // constants via a won micro->macro line
        let mut g = SbaGame::fresh();
        for (m, i) in [(0, 0), (1, 1), (2, 2)] {
            g.apply(m, i);
        }
        // not necessarily terminal — the assertion targets the mapping fn:
        assert_eq!(terminal_value(DRAW), 0.0);
        assert_eq!(terminal_value(X_WINS), -1.0);
        assert_eq!(terminal_value(O_WINS), -1.0);
    }

    #[test]
    fn low_temp_is_one_hot() {
        // the distribution helper: counts + 1e-8, temp<=0.01 -> argmax one-hot
        let d = distribution(&[(40, 5.0), (13, 3.0)], 0.0);
        let best = d
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        assert_eq!(best, 40);
        assert!((d.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        let d2 = distribution(&[(40, 5.0), (13, 3.0)], 1.0);
        assert!(d2[40] > d2[13]); // temp 1 keeps ordering, no explosion
        let d_hi = distribution(&[(40, 800.0), (13, 100.0)], 0.05);
        assert!(d_hi.iter().all(|v| v.is_finite()));
        assert!((d_hi.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        assert!(distribution(&[], 1.0).iter().all(|&v| v == 0.0));
    }

    #[test]
    fn non_root_priors_are_raw_probs() {
        // eps > 0: the ROOT expansion mixes (1-eps)*p + eps*eta, but a
        // non-root expansion must carry the RAW softmax prob (mcts_search's
        // non-root branch) — shrinking every non-root prior by (1-eps)
        // would break the exact mirror.
        let mut e = Scripted {
            replies: RefCell::new((0..8).map(|_| (pol(&[]), 0.5)).collect()),
        };
        let limits = SearchLimits {
            sims: 3,
            c_puct: 1.5,
            dirichlet_eps: 0.25,
            batch_size: 1, // search_once is the serial leaf evaluation
            // legacy INFINITY unvisited PUCT: the test pins the k=0, k=1
            // expansion order that the prior renormalization assertions read
            fpu_reduction: FPU_LEGACY_INFINITY,
        };
        let mut rng = rand::rngs::StdRng::seed_from_u64(5);
        let probs = softmax81(&pol(&[])); // uniform logits -> 1/81 each
        let mut tree = Tree::new(SbaGame::fresh());
        for _ in 0..3 {
            search_once(&mut tree, &mut e, &limits, &mut rng).unwrap();
        }
        // sim 1 expanded the root (with noise); sims 2-3 descend into the
        // first all-INFINITY child and expand it NON-root (k=0, then k=1).
        let first_id = tree.root_node().first_child;
        let first_children = tree.children(first_id);
        assert_eq!(first_children.len(), 8); // k=0 routes play to macro 0
        let legal_sum: f32 = first_children
            .iter()
            .map(|c| probs[c.move_code as usize])
            .sum();
        for c in first_children {
            // renormalized legal prob, NOT (1-eps)*p
            assert!((c.prior - probs[c.move_code as usize] / legal_sum).abs() < 1e-6);
        }
        let non_root_sum: f32 = first_children.iter().map(|c| c.prior).sum();
        assert!((non_root_sum - 1.0).abs() < 1e-5);
        // root side: the mix still normalizes to 1 and actually mixed noise
        let sum: f32 = tree.root_children().iter().map(|c| c.prior).sum();
        assert!((sum - 1.0).abs() < 1e-4);
        assert!(tree
            .root_children()
            .iter()
            .any(|c| c.prior != probs[c.move_code as usize]));
    }

    #[test]
    fn expand_with_priors_renormalizes_legal_before_dirichlet() {
        let mut g = SbaGame::fresh();
        g.apply(0, 0); // routed to macro 0: 8 legal moves (k=1..=8)
        let mut logits = vec![0.0f32; 81];
        logits[40] = 20.0; // illegal move dominates unmasked softmax
        let probs = softmax81(&logits);
        let raw_legal_sum: f32 = g.legal().iter().map(|&k| probs[k as usize]).sum();
        assert!(raw_legal_sum < 0.01);

        let limits = SearchLimits {
            sims: 1,
            c_puct: 1.5,
            dirichlet_eps: 0.25,
            batch_size: 1,
            fpu_reduction: DEFAULT_FPU_REDUCTION,
        };
        let mut rng = rand::rngs::StdRng::seed_from_u64(11);
        let mut tree = Tree::new(g);
        let root = tree.root;
        expand_with_priors(&mut tree, root, &probs, &limits, &mut rng).unwrap();
        let sum: f32 = tree.root_children().iter().map(|c| c.prior).sum();
        assert!((sum - 1.0).abs() < 1e-5, "sum {sum}");
        // Non-root with dirichlet off also sums to 1.0 even when legal mass is tiny
        let mut tree_no_noise = Tree::new(g);
        let root_no_noise = tree_no_noise.root;
        let no_noise = SearchLimits {
            sims: 1,
            c_puct: 1.5,
            dirichlet_eps: 0.0,
            batch_size: 1,
            fpu_reduction: DEFAULT_FPU_REDUCTION,
        };
        expand_with_priors(
            &mut tree_no_noise,
            root_no_noise,
            &probs,
            &no_noise,
            &mut rng,
        )
        .unwrap();
        let sum2: f32 = tree_no_noise.root_children().iter().map(|c| c.prior).sum();
        assert!((sum2 - 1.0).abs() < 1e-5, "sum2 {sum2}");
    }

    /// batch_size 1 keeps the serial mode: no wave loop, one settled evaluate per sim.
    #[test]
    fn batch_size_one_keeps_serial_mode() {
        let mut probe = Probed::uniform(8);
        let limits = SearchLimits {
            sims: 3,
            c_puct: 1.5,
            dirichlet_eps: 0.0,
            batch_size: 1,
            fpu_reduction: DEFAULT_FPU_REDUCTION,
        };
        let mut rng = rand::rngs::StdRng::seed_from_u64(3);
        let (counts, _z) =
            search_position(SbaGame::fresh(), &mut probe, &limits, &mut rng).unwrap();
        assert!(probe.waves.borrow().is_empty());
        assert_eq!(*probe.singles.borrow(), 3);
        for (k, v) in &counts {
            let want = if *k < 2 { 1.0 } else { 0.0 };
            assert_eq!(*v, want, "child {k} visits");
        }
    }

    #[test]
    fn policy_priors_masks_to_legal_and_renormalises() {
        let mut g = SbaGame::fresh();
        g.apply(0, 0); // routed to macro 0 (cells 0..9 except 0 -> 1..=8)
        let mut e = Scripted {
            replies: RefCell::new(vec![(pol(&[1, 40]), 0.0)]),
        };
        let priors = policy_priors(&g, &mut e).unwrap().unwrap();
        // k=40 is illegal here (macro 4); only macro 0 moves remain and sum to 1.0
        assert_eq!(priors.len(), 8);
        let sum: f32 = priors.iter().map(|&(_, p)| p).sum();
        assert!((sum - 1.0).abs() < 1e-5, "sum {sum}");
        let p1 = priors.iter().find(|&&(k, _)| k == 1).unwrap().1;
        let p2 = priors.iter().find(|&&(k, _)| k == 2).unwrap().1;
        assert!(p1 > p2);
    }

    #[test]
    fn fpu_reduction_prefers_high_prior_and_deepens_before_low_prior() {
        let mut skewed = [0.0f32; 81];
        skewed[40] = 6.0; // ~98% softmax prior on move 40
        let mut eval = Scripted {
            replies: RefCell::new(vec![
                (pol(&[]), -0.5), // depth-2 response favors root (+0.5)
                (pol(&[]), -0.5),
                (skewed, 0.2), // root expansion
            ]),
        };
        let limits = SearchLimits {
            sims: 3,
            c_puct: 1.5,
            dirichlet_eps: 0.0,
            batch_size: 1,
            fpu_reduction: DEFAULT_FPU_REDUCTION,
        };
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        let (counts, _) = search_position(SbaGame::fresh(), &mut eval, &limits, &mut rng).unwrap();
        let v40 = counts
            .iter()
            .find(|(m, _)| *m == 40)
            .map(|(_, v)| *v)
            .unwrap_or(0.0);
        let v0 = counts
            .iter()
            .find(|(m, _)| *m == 0)
            .map(|(_, v)| *v)
            .unwrap_or(0.0);
        assert_eq!(
            v40, 2.0,
            "FPU reduction should pick and deepen the high-prior move first"
        );
        assert_eq!(
            v0, 0.0,
            "low-prior move 0 should not steal visits before high-prior deepens"
        );
    }

    #[test]
    fn legacy_fpu_infinity_sweeps_in_legal_order() {
        let mut skewed = [0.0f32; 81];
        skewed[40] = 6.0;
        let mut eval = Scripted {
            replies: RefCell::new(vec![(pol(&[]), 0.0), (pol(&[]), 0.0), (skewed, 0.2)]),
        };
        let limits = SearchLimits {
            sims: 3,
            c_puct: 1.5,
            dirichlet_eps: 0.0,
            batch_size: 1,
            fpu_reduction: FPU_LEGACY_INFINITY,
        };
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        let (counts, _) = search_position(SbaGame::fresh(), &mut eval, &limits, &mut rng).unwrap();
        let v0 = counts
            .iter()
            .find(|(m, _)| *m == 0)
            .map(|(_, v)| *v)
            .unwrap_or(0.0);
        let v1 = counts
            .iter()
            .find(|(m, _)| *m == 1)
            .map(|(_, v)| *v)
            .unwrap_or(0.0);
        assert_eq!(v0, 1.0);
        assert_eq!(v1, 1.0);
    }
}
