// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! Rust bindings to the linked C search kernels (`src/engines/*.c`).
//!
//! Moved out of `sba-core/src/c_engines.rs` (D97): `sba-engine` owns the
//! bindings and `sba-core` re-exports them, so there is exactly one copy of
//! the ABI mirror and one C build step in the workspace.

use sba_game::SbaGame;
use std::ffi::c_void;
use std::ptr;
use std::sync::Once;

/// Mirror of `SbaSearchOpts` in `src/engines/sba_ultt.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CSearchOpts {
    pub uct_c: f64,
    pub dynamic_uct: i32,
    pub rollout_heuristic: i32,
    pub micro_tablebase: i32,
    pub symmetry: i32,
    pub use_pattern: i32,
}

impl Default for CSearchOpts {
    fn default() -> Self {
        Self {
            uct_c: 1.4,
            dynamic_uct: 1,
            rollout_heuristic: 1,
            micro_tablebase: 1,
            symmetry: 1,
            use_pattern: 0,
        }
    }
}

/// Mirror of `SbaProOpts` in `src/engines/sba_ultt.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CProOpts {
    pub use_lmr: i32,
    pub use_killers: i32,
    pub use_aspiration: i32,
    pub use_eval_ordering: i32,
    pub micro_tablebase: i32,
    pub tt_max: i32,
}

impl Default for CProOpts {
    fn default() -> Self {
        Self {
            use_lmr: 1,
            use_killers: 1,
            use_aspiration: 1,
            use_eval_ordering: 1,
            micro_tablebase: 1,
            tt_max: 300_000,
        }
    }
}

/// Per-child root statistics returned by C MCTS / RAVE / GRAVE searches.
#[derive(Clone, Copy, Debug)]
pub struct CRootStat {
    pub move_code: i32,
    pub visits: f64,
    pub wins: f64,
    pub mover: i32,
    pub draws: i32,
}

/// RAII wrapper around an opaque C search arena (`SbaTreeHandle`).
pub struct CTree {
    handle: *mut c_void,
}

// Safety: C search arenas are self-contained allocations. Ownership is
// exclusive while a tree is handed to a search (the reuse cache pops it under
// its mutex), and a `&CTree` only ever reaches the C side as the read-only
// `prev_tree` argument.
unsafe impl Send for CTree {}
unsafe impl Sync for CTree {}

impl CTree {
    pub fn as_ptr(&self) -> *mut c_void {
        self.handle
    }
}

impl Drop for CTree {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                sba_tree_free(self.handle);
            }
            self.handle = ptr::null_mut();
        }
    }
}

extern "system" {
    fn sba_minimax_tb_init() -> i32;
    fn sba_tree_free(tree: *mut c_void) -> i32;
    fn sba_rollout(
        cells: *const i32,
        macro_b: *const i32,
        player: i32,
        active: i32,
        seed: u64,
    ) -> i32;
    fn sba_rollout_pattern(
        cells: *const i32,
        macro_b: *const i32,
        player: i32,
        active: i32,
        seed: u64,
    ) -> i32;
    fn sba_rollout_random(
        cells: *const i32,
        macro_b: *const i32,
        player: i32,
        active: i32,
        seed: u64,
    ) -> i32;
    fn sba_rollout_trace(
        cells: *const i32,
        macro_b: *const i32,
        player: i32,
        active: i32,
        seed: u64,
        out_moves: *mut i32,
        out_len: *mut i32,
        opts: *const CSearchOpts,
    ) -> i32;
    fn sba_mcts_search(
        cells: *const i32,
        macro_b: *const i32,
        player: i32,
        active: i32,
        iterations: i32,
        seed: u64,
        opts: *const CSearchOpts,
        out_best: *mut i32,
        out_count: *mut i32,
        out_moves: *mut i32,
        out_visits: *mut f64,
        out_wins: *mut f64,
        out_mover: *mut i32,
        out_draws: *mut i32,
        out_tree: *mut *mut c_void,
        prev_tree: *const c_void,
    ) -> i32;
    fn sba_rave_search(
        cells: *const i32,
        macro_b: *const i32,
        player: i32,
        active: i32,
        iterations: i32,
        seed: u64,
        k: i32,
        opts: *const CSearchOpts,
        out_best: *mut i32,
        out_count: *mut i32,
        out_moves: *mut i32,
        out_visits: *mut f64,
        out_wins: *mut f64,
        out_mover: *mut i32,
        out_draws: *mut i32,
        out_tree: *mut *mut c_void,
        prev_tree: *const c_void,
    ) -> i32;
    fn sba_grave_search(
        cells: *const i32,
        macro_b: *const i32,
        player: i32,
        active: i32,
        iterations: i32,
        seed: u64,
        k: i32,
        opts: *const CSearchOpts,
        out_best: *mut i32,
        out_count: *mut i32,
        out_moves: *mut i32,
        out_visits: *mut f64,
        out_wins: *mut f64,
        out_mover: *mut i32,
        out_draws: *mut i32,
        out_tree: *mut *mut c_void,
        prev_tree: *const c_void,
    ) -> i32;
    fn sba_mcps_search(
        cells: *const i32,
        macro_b: *const i32,
        player: i32,
        active: i32,
        iterations: i32,
        seed: u64,
        opts: *const CSearchOpts,
        out_best: *mut i32,
        out_count: *mut i32,
        out_moves: *mut i32,
        out_visits: *mut f64,
        out_wins: *mut f64,
        out_mover: *mut i32,
        out_draws: *mut i32,
        out_tree: *mut *mut c_void,
        prev_tree: *const c_void,
    ) -> i32;
    fn sba_ubfm_search(
        cells: *const i32,
        macro_b: *const i32,
        player: i32,
        active: i32,
        iterations: i32,
        seed: u64,
        opts: *const CSearchOpts,
        out_best: *mut i32,
        out_count: *mut i32,
        out_moves: *mut i32,
        out_visits: *mut f64,
        out_wins: *mut f64,
        out_mover: *mut i32,
        out_draws: *mut i32,
        out_tree: *mut *mut c_void,
        prev_tree: *const c_void,
    ) -> i32;
    fn sba_descent_search(
        cells: *const i32,
        macro_b: *const i32,
        player: i32,
        active: i32,
        iterations: i32,
        seed: u64,
        opts: *const CSearchOpts,
        out_best: *mut i32,
        out_count: *mut i32,
        out_moves: *mut i32,
        out_visits: *mut f64,
        out_wins: *mut f64,
        out_mover: *mut i32,
        out_draws: *mut i32,
        out_tree: *mut *mut c_void,
        prev_tree: *const c_void,
    ) -> i32;
    fn sba_hybrid_search(
        cells: *const i32,
        macro_b: *const i32,
        player: i32,
        active: i32,
        iterations: i32,
        seed: u64,
        k: i32,
        opts: *const CSearchOpts,
        out_best: *mut i32,
        out_count: *mut i32,
        out_moves: *mut i32,
        out_visits: *mut f64,
        out_wins: *mut f64,
        out_mover: *mut i32,
        out_draws: *mut i32,
        out_tree: *mut *mut c_void,
        prev_tree: *const c_void,
    ) -> i32;
    fn sba_minimax_pro(
        cells: *const i32,
        macro_b: *const i32,
        player: i32,
        active: i32,
        depth: i32,
        time_limit_ms: i32,
        opts: *const CProOpts,
        out_best: *mut i32,
        out_score: *mut f64,
    ) -> i32;
    fn sba_minimax_ultimate(
        cells: *const i32,
        macro_b: *const i32,
        player: i32,
        active: i32,
        depth: i32,
        opts: *const CSearchOpts,
        out_best: *mut i32,
    ) -> i32;
    fn sba_minimax_normal(
        board9: *const i32,
        player: i32,
        out_best: *mut i32,
        out_score: *mut f64,
    ) -> i32;
    fn sba_flat_mcts(
        cells: *const i32,
        macro_b: *const i32,
        player: i32,
        active: i32,
        per_move: i32,
        seed: u64,
        opts: *const CSearchOpts,
        out_best: *mut i32,
    ) -> i32;
}

static TB_INIT: Once = Once::new();

fn ensure_tb_init() {
    TB_INIT.call_once(|| {
        unsafe { sba_minimax_tb_init() };
    });
}

/// Run one native C rollout to terminal (`1` = X, `2` = O, `3` = draw).
pub fn rollout(game: &SbaGame, opts: &CSearchOpts, seed: u64) -> i32 {
    let (cells, mac, player, active) = game.to_c_parts();
    unsafe {
        if opts.rollout_heuristic == 0 {
            sba_rollout_random(cells.as_ptr(), mac.as_ptr(), player, active, seed)
        } else if opts.use_pattern != 0 {
            sba_rollout_pattern(cells.as_ptr(), mac.as_ptr(), player, active, seed)
        } else {
            sba_rollout(cells.as_ptr(), mac.as_ptr(), player, active, seed)
        }
    }
}

/// Rollout with the played move codes (`m * 9 + i`), capped at 256 moves.
pub fn rollout_trace(game: &SbaGame, opts: &CSearchOpts, seed: u64) -> (i32, Vec<i32>) {
    let (cells, mac, player, active) = game.to_c_parts();
    let mut out_moves = [0i32; 256];
    let mut out_len = 0i32;
    let res = unsafe {
        sba_rollout_trace(
            cells.as_ptr(),
            mac.as_ptr(),
            player,
            active,
            seed,
            out_moves.as_mut_ptr(),
            &mut out_len,
            opts,
        )
    };
    let n = (out_len.max(0) as usize).min(out_moves.len());
    (res, out_moves[..n].to_vec())
}

struct RawTreeBuffers {
    best: i32,
    count: i32,
    moves: [i32; 81],
    visits: [f64; 81],
    wins: [f64; 81],
    mover: [i32; 81],
    draws: [i32; 81],
    out_tree: *mut c_void,
}

impl RawTreeBuffers {
    fn new() -> Self {
        Self {
            best: -1,
            count: 0,
            moves: [0i32; 81],
            visits: [0.0f64; 81],
            wins: [0.0f64; 81],
            mover: [0i32; 81],
            draws: [0i32; 81],
            out_tree: ptr::null_mut(),
        }
    }

    fn finish(self, rc: i32) -> Option<(Option<i32>, Vec<CRootStat>, Option<CTree>)> {
        if rc < 0 {
            if !self.out_tree.is_null() {
                unsafe { sba_tree_free(self.out_tree) };
            }
            return None;
        }
        let n = (self.count.max(0) as usize).min(81);
        let stats = (0..n)
            .map(|i| CRootStat {
                move_code: self.moves[i],
                visits: self.visits[i],
                wins: self.wins[i],
                mover: self.mover[i],
                draws: self.draws[i],
            })
            .collect();
        let mv = (self.best >= 0).then_some(self.best);
        let tree = (!self.out_tree.is_null()).then_some(CTree {
            handle: self.out_tree,
        });
        Some((mv, stats, tree))
    }
}

/// Run C UCT MCTS directly on `game`, optionally reusing `prev`.
pub fn mcts_search(
    game: &SbaGame,
    iterations: i32,
    seed: u64,
    opts: &CSearchOpts,
    prev: Option<&CTree>,
) -> Option<(Option<i32>, Vec<CRootStat>, Option<CTree>)> {
    let (cells, mac, player, active) = game.to_c_parts();
    let mut b = RawTreeBuffers::new();
    let prev_ptr = prev.map_or(ptr::null(), |t| t.handle as *const c_void);
    let rc = unsafe {
        sba_mcts_search(
            cells.as_ptr(),
            mac.as_ptr(),
            player,
            active,
            iterations,
            seed,
            opts,
            &mut b.best,
            &mut b.count,
            b.moves.as_mut_ptr(),
            b.visits.as_mut_ptr(),
            b.wins.as_mut_ptr(),
            b.mover.as_mut_ptr(),
            b.draws.as_mut_ptr(),
            &mut b.out_tree,
            prev_ptr,
        )
    };
    b.finish(rc)
}

/// Run C RAVE (`grave == false`) or GRAVE (`grave == true`) directly on `game`.
pub fn rave_grave_search(
    game: &SbaGame,
    iterations: i32,
    seed: u64,
    k: i32,
    grave: bool,
    opts: &CSearchOpts,
    prev: Option<&CTree>,
) -> Option<(Option<i32>, Vec<CRootStat>, Option<CTree>)> {
    let (cells, mac, player, active) = game.to_c_parts();
    let mut b = RawTreeBuffers::new();
    let prev_ptr = prev.map_or(ptr::null(), |t| t.handle as *const c_void);
    let rc = unsafe {
        let fn_ptr = if grave {
            sba_grave_search
        } else {
            sba_rave_search
        };
        fn_ptr(
            cells.as_ptr(),
            mac.as_ptr(),
            player,
            active,
            iterations,
            seed,
            k,
            opts,
            &mut b.best,
            &mut b.count,
            b.moves.as_mut_ptr(),
            b.visits.as_mut_ptr(),
            b.wins.as_mut_ptr(),
            b.mover.as_mut_ptr(),
            b.draws.as_mut_ptr(),
            &mut b.out_tree,
            prev_ptr,
        )
    };
    b.finish(rc)
}

/// Run C Monte Carlo Permutation Search (MCPS) directly on `game`.
pub fn mcps_search(
    game: &SbaGame,
    iterations: i32,
    seed: u64,
    opts: &CSearchOpts,
    prev: Option<&CTree>,
) -> Option<(Option<i32>, Vec<CRootStat>, Option<CTree>)> {
    let (cells, mac, player, active) = game.to_c_parts();
    let mut b = RawTreeBuffers::new();
    let prev_ptr = prev.map_or(ptr::null(), |t| t.handle as *const c_void);
    let rc = unsafe {
        sba_mcps_search(
            cells.as_ptr(),
            mac.as_ptr(),
            player,
            active,
            iterations,
            seed,
            opts,
            &mut b.best,
            &mut b.count,
            b.moves.as_mut_ptr(),
            b.visits.as_mut_ptr(),
            b.wins.as_mut_ptr(),
            b.mover.as_mut_ptr(),
            b.draws.as_mut_ptr(),
            &mut b.out_tree,
            prev_ptr,
        )
    };
    b.finish(rc)
}

/// Run C Unbounded Best-First Minimax (UBFM) directly on `game`.
pub fn ubfm_search(
    game: &SbaGame,
    iterations: i32,
    seed: u64,
    opts: &CSearchOpts,
    prev: Option<&CTree>,
) -> Option<(Option<i32>, Vec<CRootStat>, Option<CTree>)> {
    ensure_tb_init();
    let (cells, mac, player, active) = game.to_c_parts();
    let mut b = RawTreeBuffers::new();
    let prev_ptr = prev.map_or(ptr::null(), |t| t.handle as *const c_void);
    let rc = unsafe {
        sba_ubfm_search(
            cells.as_ptr(),
            mac.as_ptr(),
            player,
            active,
            iterations,
            seed,
            opts,
            &mut b.best,
            &mut b.count,
            b.moves.as_mut_ptr(),
            b.visits.as_mut_ptr(),
            b.wins.as_mut_ptr(),
            b.mover.as_mut_ptr(),
            b.draws.as_mut_ptr(),
            &mut b.out_tree,
            prev_ptr,
        )
    };
    b.finish(rc)
}

/// Run C Descent Minimax directly on `game`.
pub fn descent_search(
    game: &SbaGame,
    iterations: i32,
    seed: u64,
    opts: &CSearchOpts,
    prev: Option<&CTree>,
) -> Option<(Option<i32>, Vec<CRootStat>, Option<CTree>)> {
    ensure_tb_init();
    let (cells, mac, player, active) = game.to_c_parts();
    let mut b = RawTreeBuffers::new();
    let prev_ptr = prev.map_or(ptr::null(), |t| t.handle as *const c_void);
    let rc = unsafe {
        sba_descent_search(
            cells.as_ptr(),
            mac.as_ptr(),
            player,
            active,
            iterations,
            seed,
            opts,
            &mut b.best,
            &mut b.count,
            b.moves.as_mut_ptr(),
            b.visits.as_mut_ptr(),
            b.wins.as_mut_ptr(),
            b.mover.as_mut_ptr(),
            b.draws.as_mut_ptr(),
            &mut b.out_tree,
            prev_ptr,
        )
    };
    b.finish(rc)
}

/// Run C MCTS+Hybrid (Implicit Minimax + GRAVE + Solver) directly on `game`.
pub fn hybrid_search(
    game: &SbaGame,
    iterations: i32,
    seed: u64,
    k: i32,
    opts: &CSearchOpts,
    prev: Option<&CTree>,
) -> Option<(Option<i32>, Vec<CRootStat>, Option<CTree>)> {
    ensure_tb_init();
    let (cells, mac, player, active) = game.to_c_parts();
    let mut b = RawTreeBuffers::new();
    let prev_ptr = prev.map_or(ptr::null(), |t| t.handle as *const c_void);
    let rc = unsafe {
        sba_hybrid_search(
            cells.as_ptr(),
            mac.as_ptr(),
            player,
            active,
            iterations,
            seed,
            k,
            opts,
            &mut b.best,
            &mut b.count,
            b.moves.as_mut_ptr(),
            b.visits.as_mut_ptr(),
            b.wins.as_mut_ptr(),
            b.mover.as_mut_ptr(),
            b.draws.as_mut_ptr(),
            &mut b.out_tree,
            prev_ptr,
        )
    };
    b.finish(rc)
}

/// Run C Minimax Pro directly on `game`. Returns `(best_move, score)`.
pub fn minimax_pro(
    game: &SbaGame,
    depth: i32,
    time_limit_ms: i32,
    opts: &CProOpts,
) -> Option<(i32, f64)> {
    ensure_tb_init();
    let (cells, mac, player, active) = game.to_c_parts();
    let mut best = -1i32;
    let mut score = 0.0f64;
    let rc = unsafe {
        sba_minimax_pro(
            cells.as_ptr(),
            mac.as_ptr(),
            player,
            active,
            depth,
            time_limit_ms,
            opts,
            &mut best,
            &mut score,
        )
    };
    (rc >= 0 && best >= 0).then_some((best, score))
}

/// Run C alpha-beta Minimax directly on `game`.
pub fn minimax_ultimate(game: &SbaGame, depth: i32, opts: &CSearchOpts) -> Option<i32> {
    ensure_tb_init();
    let (cells, mac, player, active) = game.to_c_parts();
    let mut best = -1i32;
    let rc = unsafe {
        sba_minimax_ultimate(
            cells.as_ptr(),
            mac.as_ptr(),
            player,
            active,
            depth,
            opts,
            &mut best,
        )
    };
    (rc >= 0 && best >= 0).then_some(best)
}

/// Full 3x3 solve (`sba_minimax_normal`). Returns `(best_cell, score)`.
pub fn minimax_normal(board9: &[u8; 9], current: u8) -> Option<(i32, f64)> {
    ensure_tb_init();
    let mut b = [0i32; 9];
    for (slot, &c) in b.iter_mut().zip(board9.iter()) {
        *slot = c as i32; // 0 empty / 1 X / 2 O matches the C encoding
    }
    let player = if current == 0 { 1 } else { 2 };
    let mut best = -1i32;
    let mut score = 0.0f64;
    let rc = unsafe { sba_minimax_normal(b.as_ptr(), player, &mut best, &mut score) };
    (rc >= 0 && best >= 0).then_some((best, score))
}

/// Run C Flat MCTS directly on `game`.
pub fn flat_mcts(game: &SbaGame, per_move: i32, seed: u64, opts: &CSearchOpts) -> Option<i32> {
    if per_move <= 0 {
        return None;
    }
    let (cells, mac, player, active) = game.to_c_parts();
    let mut best = -1i32;
    let rc = unsafe {
        sba_flat_mcts(
            cells.as_ptr(),
            mac.as_ptr(),
            player,
            active,
            per_move,
            seed,
            opts,
            &mut best,
        )
    };
    (rc >= 0 && best >= 0).then_some(best)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_c_mcts_rave_pro_and_reuse_run_on_sba_game() {
        let mut g = SbaGame::fresh();
        assert_eq!(g.apply(4, 4), sba_game::OK);
        let opts = CSearchOpts::default();

        let (mv1, stats1, tree1) = mcts_search(&g, 64, 42, &opts, None).expect("mcts1");
        let mv1 = mv1.expect("legal move");
        assert!(g.legal().contains(&mv1));
        assert!(!stats1.is_empty());

        // Advance 1 ply (to child) and test CTree reuse without crashing
        let mut g2 = g;
        assert_eq!(g2.apply(mv1 / 9, mv1 % 9), sba_game::OK);
        let (mv2, _, _tree2) = mcts_search(&g2, 64, 43, &opts, tree1.as_ref()).expect("mcts2");
        assert!(g2.legal().contains(&mv2.expect("mv2")));

        let (grv, _, _) =
            rave_grave_search(&g, 64, 44, 150, true, &opts, None).expect("grave search");
        assert!(g.legal().contains(&grv.expect("grave move")));

        let (mcps_mv, _, mcps_tree) = mcps_search(&g, 64, 45, &opts, None).expect("mcps search");
        let mcps_mv = mcps_mv.expect("mcps move");
        assert!(g.legal().contains(&mcps_mv));
        let mut g3 = g;
        assert_eq!(g3.apply(mcps_mv / 9, mcps_mv % 9), sba_game::OK);
        let (mcps_mv2, _, _) =
            mcps_search(&g3, 64, 46, &opts, mcps_tree.as_ref()).expect("mcps reuse");
        assert!(g3.legal().contains(&mcps_mv2.expect("mcps reuse move")));

        let (ubfm_mv, _, ubfm_tree) = ubfm_search(&g, 64, 47, &opts, None).expect("ubfm search");
        let ubfm_mv = ubfm_mv.expect("ubfm move");
        assert!(g.legal().contains(&ubfm_mv));
        let mut g4 = g;
        assert_eq!(g4.apply(ubfm_mv / 9, ubfm_mv % 9), sba_game::OK);
        let (ubfm_mv2, _, _) =
            ubfm_search(&g4, 64, 48, &opts, ubfm_tree.as_ref()).expect("ubfm reuse");
        assert!(g4.legal().contains(&ubfm_mv2.expect("ubfm reuse move")));

        let (desc_mv, _, _) = descent_search(&g, 64, 49, &opts, None).expect("descent search");
        assert!(g.legal().contains(&desc_mv.expect("descent move")));

        let (hyb_mv, _, _) = hybrid_search(&g, 64, 50, 150, &opts, None).expect("hybrid search");
        assert!(g.legal().contains(&hyb_mv.expect("hybrid move")));

        let (pmv, _score) = minimax_pro(&g, 2, 1000, &CProOpts::default()).expect("pro");
        assert!(g.legal().contains(&pmv));

        let res = rollout(&g, &opts, 7);
        assert!([1, 2, 3].contains(&res));
    }

    #[test]
    fn normal_solve_and_rollout_trace_smoke() {
        let mut board = [0u8; 9];
        board[0] = 1; // X at 0: X to move wins on 1 or 2? (X/X already) — just check legal best
        board[1] = 1;
        let (best, score) = minimax_normal(&board, 0).expect("normal solve");
        assert!((0..9).contains(&best));
        assert!(score > 0.0);

        let g = SbaGame::fresh();
        let (res, seq) = rollout_trace(&g, &CSearchOpts::default(), 11);
        assert!([1, 2, 3].contains(&res));
        assert!(!seq.is_empty());
    }
}
