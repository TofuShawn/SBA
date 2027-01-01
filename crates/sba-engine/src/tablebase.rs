// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! Normal (3x3) perfect-play tablebase.
//!
//! Port of the retired `analysis/tablebase.py` (D97): the same base-3 board
//! key, the same DFS over every reachable position, and the same persisted
//! byte layout (`data/tt_normal.bin`, one byte per key: 0x00 side-to-move win,
//! 0x01 draw, 0x02 loss, 0xFF unreachable).

use crate::normal::{board_key, line_winner, Normal, EMPTY, O, X};
use std::sync::OnceLock;

pub const STATES: usize = 19_683; // 3^9
pub const UNREACHABLE: i8 = -2;

/// Byte codes of the persisted table (`_TB_VALUE_BYTE`).
const VALUE_BYTE: [(i8, u8); 3] = [(1, 0x00), (0, 0x01), (-1, 0x02)];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tablebase {
    values: Vec<i8>, // +1 win for side to move, 0 draw, -1 loss, -2 unreachable
}

fn board_from_key(key: usize) -> [u8; 9] {
    let mut board = [EMPTY; 9];
    let mut k = key;
    for i in (0..9).rev() {
        board[i] = (k % 3) as u8;
        k /= 3;
    }
    board
}

fn dfs(board: &mut [u8; 9], current: u8, memo: &mut [i8]) -> i8 {
    let key = board_key(board);
    const UNKNOWN: i8 = 2;
    if memo[key] != UNKNOWN {
        return memo[key];
    }
    let w = line_winner(board);
    let val = if w != 0 {
        if w == current {
            1
        } else {
            -1
        }
    } else if !board.contains(&EMPTY) {
        0
    } else {
        let mut best = -1i8;
        for i in 0..9 {
            if board[i] == EMPTY {
                board[i] = current;
                let val = -dfs(board, if current == X { O } else { X }, memo);
                board[i] = EMPTY;
                if val > best {
                    best = val;
                }
            }
        }
        best
    };
    memo[key] = val;
    val
}

impl Tablebase {
    /// Fresh minimax solve of every position reachable from the empty board.
    pub fn solve() -> Tablebase {
        let mut memo = vec![2i8; STATES];
        let mut board = [EMPTY; 9];
        dfs(&mut board, X, &mut memo);
        for v in memo.iter_mut() {
            if *v == 2 {
                *v = UNREACHABLE;
            }
        }
        Tablebase { values: memo }
    }

    /// Decode the persisted bytes; `None` on any structural mismatch.
    pub fn from_bytes(raw: &[u8]) -> Option<Tablebase> {
        if raw.len() != STATES {
            return None;
        }
        let mut values = vec![UNREACHABLE; STATES];
        for (key, &byte) in raw.iter().enumerate() {
            if byte == 0xFF {
                continue;
            }
            let &(val, _) = VALUE_BYTE.iter().find(|&&(_, b)| b == byte)?;
            values[key] = val;
        }
        // corruption probe: the empty board is a theoretical draw
        if values[0] != 0 {
            return None;
        }
        Some(Tablebase { values })
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut raw = vec![0xFFu8; STATES];
        for (key, &val) in self.values.iter().enumerate() {
            if let Some(&(_, byte)) = VALUE_BYTE.iter().find(|&&(v, _)| v == val) {
                raw[key] = byte;
            }
        }
        raw
    }

    /// Value for the side to move at `key`, or `None` when unreachable.
    pub fn value(&self, key: usize) -> Option<i8> {
        let v = self.values[key];
        if v == UNREACHABLE {
            None
        } else {
            Some(v)
        }
    }

    pub fn value_of(&self, cells: &[u8; 9]) -> Option<i8> {
        self.value(board_key(cells))
    }

    pub fn reachable(&self) -> usize {
        self.values.iter().filter(|&&v| v != UNREACHABLE).count()
    }

    pub fn terminal(&self) -> usize {
        (0..STATES)
            .filter(|&key| {
                if self.values[key] == UNREACHABLE {
                    return false;
                }
                let board = board_from_key(key);
                line_winner(&board) != 0 || !board.contains(&EMPTY)
            })
            .count()
    }

    /// Persist in the committed byte layout; idempotent.
    pub fn write_file(&self, path: &str) -> Result<(), String> {
        std::fs::write(path, self.to_bytes()).map_err(|e| format!("cannot write {path}: {e}"))
    }
}

static GLOBAL: OnceLock<Tablebase> = OnceLock::new();

pub fn global() -> &'static Tablebase {
    GLOBAL.get_or_init(Tablebase::solve)
}

/// Random choice among the side-to-move's optimal moves (the Normal Solver).
pub fn solver_move(game: &Normal) -> Option<usize> {
    use rand::Rng;
    let tb = global();
    let current = game.player();
    let mut best_moves = Vec::new();
    let mut best_val = i8::MIN;
    for m in game.legal() {
        let mut board = game.cells;
        board[m] = current;
        let Some(val) = tb.value_of(&board).map(|v| -v) else {
            continue;
        };
        if val > best_val {
            best_val = val;
            best_moves = vec![m];
        } else if val == best_val {
            best_moves.push(m);
        }
    }
    if best_moves.is_empty() {
        return None;
    }
    let idx = rand::thread_rng().gen_range(0..best_moves.len());
    Some(best_moves[idx])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solve_reaches_the_known_state_counts() {
        let tb = Tablebase::solve();
        assert_eq!(tb.reachable(), 5478); // literature figure for legal 3x3 states
        assert_eq!(tb.value(0), Some(0)); // empty board: theoretical draw
                                          // X X . / . O O / . . . with X to move: X wins by completing the top row
        let mut board = [EMPTY; 9];
        board[0] = X;
        board[1] = X;
        board[4] = O;
        board[5] = O;
        assert_eq!(tb.value_of(&board), Some(1));
        // terminal positions are not "reachable to move" states
        assert!(tb.terminal() > 0);
    }

    #[test]
    fn byte_roundtrip_and_corruption_rejection() {
        let tb = Tablebase::solve();
        let raw = tb.to_bytes();
        assert_eq!(raw.len(), STATES);
        assert_eq!(raw[0], 0x01); // empty board: draw
        assert_eq!(Tablebase::from_bytes(&raw), Some(tb.clone()));
        let mut bad = raw.clone();
        bad[40] = 0x7F;
        assert!(Tablebase::from_bytes(&bad).is_none());
        assert!(Tablebase::from_bytes(&raw[..100]).is_none());
    }

    #[test]
    fn solver_takes_the_forced_win() {
        let mut g = Normal::fresh();
        for mv in [0, 3, 1, 4] {
            g.apply(mv).unwrap();
        }
        // X: . X X? no — board after 0,3,1,4: X at 0,1 ; O at 3,4 ; X to move wins at 2
        let mv = solver_move(&g).expect("a move");
        let mut child = g;
        child.apply(mv).unwrap();
        assert_eq!(mv, 2);
    }
}
