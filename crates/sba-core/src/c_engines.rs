// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! Re-exports the C search-engine bindings owned by `sba-engine` (D95).
//!
//! The bindings and the C build step used to be duplicated here; now
//! `sba-engine` compiles `src/engines/*.c` once and `sba-core` (pure-MCTS
//! self-play, inference parity harness) consumes the same crate the
//! Python-facing native engine loads.

pub use sba_engine::capi::*;
