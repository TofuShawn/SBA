// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! Compatibility shim: search.rs was split (pure move, zero behavior change) into
//! `tree` (Node + PUCT + backprop + expansion + Evaluator), `wave` (search engine,
//! SearchLimits, virtual loss) and `runner` (play_game). These re-exports keep every
//! former `search::` path valid.

pub use crate::runner::{
    play_game, play_game_pure_mcts, play_game_pure_mcts_with_schedule, play_game_with_schedule,
    play_game_with_target, sampling_temp, GameOutcome, ValueTarget,
};
pub use crate::tree::{distribution, policy_priors, terminal_value, Evaluator};
pub use crate::wave::{
    adaptive_wave_size, best_move_from_children, default_fpu_reduction, search_position,
    search_position_cached, search_position_full, ChildStat, SearchCache, SearchLimits,
    DEFAULT_BATCH_SIZE, DEFAULT_FPU_REDUCTION, FPU_LEGACY_INFINITY, VIRTUAL_LOSS,
};
