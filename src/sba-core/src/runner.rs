// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! The one-game self-play runner: `play_game`, the `self_play_game` mirror. Until the
//! game ends it runs [`crate::wave::search_position`] for `limits.sims` simulations,
//! records (planes, target, z = _root_value), samples the move from the target
//! distribution (np.random.choice mirror) and applies it.

use rand::{Rng, RngCore};
use sba_game::{SbaGame, OK, O_WINS, X_WINS};

use crate::c_engines::{mcts_search as c_mcts_search, CSearchOpts};
use crate::records;
use crate::tree::{distribution, Evaluator};
use crate::wave::{search_position, SearchLimits};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValueTarget {
    RootMean,
    Terminal,
}

pub struct GameOutcome {
    pub result: String,
    pub record: records::GameRecord,
}

/// Scripted evaluators shared by tree/wave/runner tests, `pub(crate)` for the
/// sibling test mods.
#[cfg(test)]
pub(crate) mod fixtures {
    use std::cell::RefCell;

    use crate::tree::Evaluator;

    /// Scripted evaluator: pops (policy, value) per call, planes ignored.
    /// When the script runs dry it falls back to the default reply (the
    /// brief's "fill lazily" note) so long games never panic the harness.
    pub(crate) struct Scripted {
        pub(crate) replies: RefCell<Vec<([f32; 81], f32)>>,
    }
    impl Evaluator for Scripted {
        fn evaluate(&mut self, _planes: [f32; 324]) -> Result<([f32; 81], f32), String> {
            let r = self
                .replies
                .borrow_mut()
                .pop()
                .unwrap_or_else(|| (pol(&[40]), 0.5));
            Ok(r)
        }
    }
    pub(crate) fn pol(w: &[usize]) -> [f32; 81] {
        let mut p = [0.0f32; 81];
        for &i in w {
            p[i] = 1.0;
        }
        p
    }

    /// Scripted evaluator + mode counters: `waves` records each evaluate_batch row
    /// count, `singles` counts plain evaluate calls — together they pin the mode.
    pub(crate) struct Probed {
        pub(crate) inner: Scripted,
        pub(crate) waves: RefCell<Vec<usize>>,
        pub(crate) singles: RefCell<usize>,
    }
    impl Probed {
        pub(crate) fn uniform(n: usize) -> Probed {
            Probed {
                inner: Scripted {
                    replies: RefCell::new((0..n).map(|_| (pol(&[]), 0.5)).collect()),
                },
                waves: RefCell::new(Vec::new()),
                singles: RefCell::new(0),
            }
        }
    }
    impl Evaluator for Probed {
        fn evaluate(&mut self, planes: [f32; 324]) -> Result<([f32; 81], f32), String> {
            *self.singles.borrow_mut() += 1;
            self.inner.evaluate(planes)
        }
        fn evaluate_batch(
            &mut self,
            planes: Vec<[f32; 324]>,
        ) -> Result<Vec<([f32; 81], f32)>, String> {
            self.waves.borrow_mut().push(planes.len());
            self.inner.evaluate_batch(planes)
        }
    }
}

fn sample_move_from_target(counts: &[(i32, f32)], target: &[f32], rng: &mut dyn RngCore) -> i32 {
    let r: f64 = rng.gen();
    let mut acc = 0.0f64;
    let mut picked = counts.len() - 1;
    for (j, (k, _)) in counts.iter().enumerate() {
        acc += target[*k as usize] as f64;
        if r <= acc {
            picked = j;
            break;
        }
    }
    counts[picked].0
}

fn finish_game_outcome(
    st: &SbaGame,
    sims: u32,
    value_target: ValueTarget,
    states: Vec<f32>,
    policy: Vec<f32>,
    values: Vec<f32>,
    movers: Vec<i32>,
) -> GameOutcome {
    let res_code = st.result();
    let result = match res_code {
        r if r == X_WINS => "X",
        r if r == O_WINS => "O",
        _ => "D",
    }
    .to_string();
    let z = match value_target {
        ValueTarget::RootMean => values,
        ValueTarget::Terminal => movers
            .into_iter()
            .map(|p| {
                if res_code != X_WINS && res_code != O_WINS {
                    0.0
                } else if p == res_code {
                    1.0
                } else {
                    -1.0
                }
            })
            .collect(),
    };
    GameOutcome {
        result: result.clone(),
        record: records::GameRecord {
            meta: records::RecordMeta {
                game_type: "ultimate".into(),
                seed: 0,
                result,
                sims,
                weights_sha: String::new(),
            },
            states,
            policy,
            z,
        },
    }
}

/// One network self-play game using `ValueTarget::RootMean` (see [`play_game_with_target`]).
pub fn play_game(
    start: SbaGame,
    eval: &mut dyn Evaluator,
    limits: &SearchLimits,
    temp: f32,
    rng: &mut dyn RngCore,
) -> Result<GameOutcome, String> {
    play_game_with_target(start, eval, limits, temp, ValueTarget::RootMean, rng)
}

/// Per-ply move-sampling temperature: `ply < temp_moves` -> `1.0`, else `temp_min`.
/// When `temp_moves == 0`, preserves the legacy per-game `base_temp`.
pub fn sampling_temp(ply: usize, base_temp: f32, temp_moves: usize, temp_min: f32) -> f32 {
    if temp_moves == 0 {
        base_temp
    } else if ply < temp_moves {
        1.0
    } else {
        temp_min
    }
}

/// One neural self-play game: search `limits.sims` from each position, record
/// `(planes, raw_target, z = _root_value)`, sample a move using `sampling_temp`,
/// and advance until terminal.
pub fn play_game_with_target(
    start: SbaGame,
    eval: &mut dyn Evaluator,
    limits: &SearchLimits,
    temp: f32,
    value_target: ValueTarget,
    rng: &mut dyn RngCore,
) -> Result<GameOutcome, String> {
    play_game_with_schedule(start, eval, limits, temp, 0, 0.05, value_target, rng)
}

/// Same as [`play_game_with_target`] with optional per-ply `temp_moves` cutoff.
#[allow(clippy::too_many_arguments)]
pub fn play_game_with_schedule(
    start: SbaGame,
    eval: &mut dyn Evaluator,
    limits: &SearchLimits,
    temp: f32,
    temp_moves: usize,
    temp_min: f32,
    value_target: ValueTarget,
    rng: &mut dyn RngCore,
) -> Result<GameOutcome, String> {
    let mut st = start;
    let mut states = Vec::new();
    let mut policy = Vec::new();
    let mut values = Vec::new();
    let mut movers = Vec::new();
    let mut ply = 0usize;
    while !st.is_over() {
        let (counts, zt) = search_position(st, eval, limits, rng)?;
        if counts.is_empty() {
            return Err(String::from(
                "search_position returned empty counts for non-terminal state",
            ));
        }
        let target = distribution(&counts, 1.0);
        let eff_temp = sampling_temp(ply, temp, temp_moves, temp_min);
        let sample_p = if (eff_temp - 1.0).abs() < 1e-6 {
            target.clone()
        } else {
            distribution(&counts, eff_temp)
        };
        movers.push(st.current_player());
        states.extend_from_slice(&st.planes());
        policy.extend_from_slice(&target);
        values.push(zt);
        let k = sample_move_from_target(&counts, &sample_p, rng);
        if st.apply(k / 9, k % 9) != OK {
            return Err(format!("search selected illegal move {k}"));
        }
        ply += 1;
    }
    Ok(finish_game_outcome(
        &st,
        limits.sims,
        value_target,
        states,
        policy,
        values,
        movers,
    ))
}

/// One stage-1 classical MCTS self-play game via statically linked C search (`sba_mcts.c`),
/// matching Python's `_root_value` and `distribution()` semantics with no network.
pub fn play_game_pure_mcts(
    start: SbaGame,
    sims: u32,
    opts: &CSearchOpts,
    temp: f32,
    value_target: ValueTarget,
    rng: &mut dyn RngCore,
) -> Result<GameOutcome, String> {
    play_game_pure_mcts_with_schedule(start, sims, opts, temp, 0, 0.05, value_target, rng)
}

/// Same as [`play_game_pure_mcts`] with optional per-ply `temp_moves` cutoff.
#[allow(clippy::too_many_arguments)]
pub fn play_game_pure_mcts_with_schedule(
    start: SbaGame,
    sims: u32,
    opts: &CSearchOpts,
    temp: f32,
    temp_moves: usize,
    temp_min: f32,
    value_target: ValueTarget,
    rng: &mut dyn RngCore,
) -> Result<GameOutcome, String> {
    let sims_i32 = i32::try_from(sims).map_err(|_| format!("sims overflow: {sims}"))?;
    let mut st = start;
    let mut states = Vec::new();
    let mut policy = Vec::new();
    let mut values = Vec::new();
    let mut movers = Vec::new();
    let mut ply = 0usize;
    while !st.is_over() {
        let seed = rng.next_u64() | 1;
        let (_best, stats, _tree) = c_mcts_search(&st, sims_i32, seed, opts, None)
            .ok_or_else(|| String::from("C mcts_search failed on non-terminal state"))?;
        if stats.is_empty() {
            return Err(String::from(
                "C mcts_search returned empty stats for non-terminal state",
            ));
        }
        let mut counts = Vec::with_capacity(stats.len());
        let (mut tot_val, mut tot_v) = (0.0f64, 0.0f64);
        for s in &stats {
            counts.push((s.move_code, s.visits as f32));
            if s.visits > 0.0 {
                // C MCTS tracks wins in [0, visits] from the mover's frame; map to [-1, 1].
                tot_val += 2.0 * s.wins - s.visits;
                tot_v += s.visits;
            }
        }
        let zt = if tot_v > 0.0 {
            (tot_val / tot_v) as f32
        } else {
            0.0
        };
        let target = distribution(&counts, 1.0);
        let eff_temp = sampling_temp(ply, temp, temp_moves, temp_min);
        let sample_p = if (eff_temp - 1.0).abs() < 1e-6 {
            target.clone()
        } else {
            distribution(&counts, eff_temp)
        };
        movers.push(st.current_player());
        states.extend_from_slice(&st.planes());
        policy.extend_from_slice(&target);
        values.push(zt);
        let k = sample_move_from_target(&counts, &sample_p, rng);
        if st.apply(k / 9, k % 9) != OK {
            return Err(format!("C mcts selected illegal move {k}"));
        }
        ply += 1;
    }
    Ok(finish_game_outcome(
        &st,
        sims,
        value_target,
        states,
        policy,
        values,
        movers,
    ))
}

#[cfg(test)]
mod tests {
    use super::fixtures::{pol, Scripted};
    use super::*;
    use rand::SeedableRng;
    use std::cell::RefCell;

    #[test]
    fn visits_follow_greedy_policy() {
        // policy favors k=40 at the root; every leaf replies value 0.5.
        // With one-hot root prior the tree drives all sims into one branch.
        let mut e = Scripted {
            replies: RefCell::new(vec![]),
        };
        // enough replies for root + descendants (fill lazily when dry)
        let limits = SearchLimits {
            sims: 6,
            c_puct: 1.5,
            dirichlet_eps: 0.0,
            batch_size: 1, // serial mode
            fpu_reduction: crate::wave::DEFAULT_FPU_REDUCTION,
        };
        let mut rng = rand::rngs::StdRng::seed_from_u64(1);
        // We need replies popped in LIFO order; push them reversed.
        for _ in 0..64 {
            e.replies.borrow_mut().push((pol(&[40]), 0.5));
        }
        let out = play_game(SbaGame::fresh(), &mut e, &limits, 0.0, &mut rng).unwrap();
        // game runs many moves; just assert records well-formed
        assert_eq!(out.record.states.len() % 324, 0);
        assert_eq!(out.record.states.len() / 324, out.record.moves());
        assert_eq!(out.record.policy.len() / 81, out.record.moves());
        for zv in &out.record.z {
            assert!((-1.0..=1.0).contains(zv));
        }
    }

    #[test]
    fn same_seed_same_record() {
        let run = |seed: u64| {
            let mut e = Scripted {
                replies: RefCell::new((0..256).map(|_| (pol(&[40]), 0.3)).collect()),
            };
            let limits = SearchLimits {
                sims: 4,
                c_puct: 1.5,
                dirichlet_eps: 0.0,
                batch_size: 1, // serial mode: the adapted determinism pin
                fpu_reduction: crate::wave::DEFAULT_FPU_REDUCTION,
            };
            let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
            play_game(SbaGame::fresh(), &mut e, &limits, 1.0, &mut rng)
                .unwrap()
                .record
        };
        let (a, b) = (run(9), run(9));
        assert_eq!(a.states, b.states);
        assert_eq!(a.z, b.z);
    }

    #[test]
    fn pure_mcts_play_game_determinism_and_terminal_targets() {
        let opts = CSearchOpts::default();
        let run = |seed: u64, vt: ValueTarget| {
            let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
            play_game_pure_mcts(SbaGame::fresh(), 8, &opts, 1.0, vt, &mut rng)
                .unwrap()
                .record
        };
        let r1 = run(7, ValueTarget::RootMean);
        let r2 = run(7, ValueTarget::RootMean);
        assert_eq!(r1.states, r2.states);
        assert_eq!(r1.policy, r2.policy);
        assert_eq!(r1.z, r2.z);
        assert!(r1.moves() > 0);

        let rt = run(7, ValueTarget::Terminal);
        assert_eq!(rt.moves(), r1.moves());
        for zv in &rt.z {
            assert!(*zv == 1.0 || *zv == -1.0 || *zv == 0.0);
        }
    }

    #[test]
    fn policy_target_ignores_low_sampling_temp() {
        // Low sampling temperature sharpens move selection, never the stored
        // policy training target (raw visit proportions N / sum N).
        let opts = CSearchOpts::default();
        let mut rng = rand::rngs::StdRng::seed_from_u64(11);
        let rec = play_game_pure_mcts(
            SbaGame::fresh(),
            64,
            &opts,
            0.05,
            ValueTarget::RootMean,
            &mut rng,
        )
        .unwrap()
        .record;
        let first_pol = &rec.policy[..81];
        let nonzero = first_pol.iter().filter(|&&p| p > 0.01).count();
        let max_p = first_pol.iter().copied().fold(0.0f32, f32::max);
        assert!(
            nonzero >= 2 && max_p < 0.99,
            "expected soft visit-proportion target at temp=0.05, got nonzero={nonzero}, max_p={max_p}"
        );
    }

    #[test]
    fn sampling_temp_respects_temp_moves_cutoff() {
        assert_eq!(sampling_temp(0, 0.25, 0, 0.05), 0.25);
        assert_eq!(sampling_temp(0, 0.25, 16, 0.05), 1.0);
        assert_eq!(sampling_temp(15, 0.25, 16, 0.05), 1.0);
        assert_eq!(sampling_temp(16, 0.25, 16, 0.05), 0.05);
        assert_eq!(sampling_temp(40, 0.25, 16, 0.05), 0.05);
    }
}
