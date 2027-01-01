// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! Plain 3x3 (Normal mode) rules — the engine-side twin of `core.game.NormalGame`.
//!
//! The Python class stays the UI/session board object (its `board` list is
//! mutated directly by the front ends and tests); this copy exists so the
//! native engine can run Basic / Minimax / Solver / analysis on Normal boards
//! without sending every child state across the FFI. Cell encoding is
//! 0 = empty, 1 = X, 2 = O; `current` is 0 for X to move, 1 for O.

pub const EMPTY: u8 = 0;
pub const X: u8 = 1;
pub const O: u8 = 2;
pub const DRAW: u8 = 3;

pub const LINES: [[usize; 3]; 8] = [
    [0, 1, 2],
    [3, 4, 5],
    [6, 7, 8],
    [0, 3, 6],
    [1, 4, 7],
    [2, 5, 8],
    [0, 4, 8],
    [2, 4, 6],
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Normal {
    pub cells: [u8; 9],
    pub current: u8, // 0 = X to move, 1 = O to move
}

impl Normal {
    pub fn fresh() -> Self {
        Self {
            cells: [EMPTY; 9],
            current: 0,
        }
    }

    pub fn from_parts(cells: [u8; 9], current: u8) -> Result<Self, String> {
        if current > 1 {
            return Err(format!("invalid current player: {current}"));
        }
        if cells.iter().any(|&c| c > O) {
            return Err(String::from("invalid cell value (want 0/1/2)"));
        }
        Ok(Self { cells, current })
    }

    /// Parse the wire board string: nine characters, `.`/space empty, `X`, `O`.
    pub fn from_board_str(s: &str, current: u8) -> Result<Self, String> {
        let b = s.as_bytes();
        if b.len() != 9 {
            return Err(format!("normal board must have length 9, got {}", b.len()));
        }
        let mut cells = [EMPTY; 9];
        for (i, &ch) in b.iter().enumerate() {
            cells[i] = match ch {
                b'.' | b' ' | b'0' => EMPTY,
                b'X' | b'x' | b'1' => X,
                b'O' | b'o' | b'2' => O,
                other => return Err(format!("invalid board char '{}' at {i}", other as char)),
            };
        }
        Self::from_parts(cells, current)
    }

    pub fn board_str(&self) -> String {
        self.cells
            .iter()
            .map(|&c| match c {
                X => 'X',
                O => 'O',
                _ => '.',
            })
            .collect()
    }

    /// Side to move as a mark: 1 = X, 2 = O.
    pub fn player(&self) -> u8 {
        if self.current == 0 {
            X
        } else {
            O
        }
    }

    pub fn player_char(&self) -> &'static str {
        if self.current == 0 {
            "X"
        } else {
            "O"
        }
    }

    pub fn winner(&self) -> u8 {
        line_winner(&self.cells)
    }

    pub fn is_full(&self) -> bool {
        !self.cells.contains(&EMPTY)
    }

    /// 0 ongoing, or 1/2/3 for X win / O win / draw.
    pub fn result(&self) -> u8 {
        let w = self.winner();
        if w != 0 {
            w
        } else if self.is_full() {
            DRAW
        } else {
            0
        }
    }

    pub fn result_char(&self) -> Option<&'static str> {
        match self.result() {
            0 => None,
            X => Some("X"),
            O => Some("O"),
            _ => Some("D"),
        }
    }

    pub fn is_over(&self) -> bool {
        self.result() != 0
    }

    /// Empty cells in board order; a won board has no legal moves.
    pub fn legal(&self) -> Vec<usize> {
        if self.winner() != 0 {
            return Vec::new();
        }
        (0..9).filter(|&i| self.cells[i] == EMPTY).collect()
    }

    /// Apply a legal move, flipping `current` while the game stays undecided.
    pub fn apply(&mut self, m: usize) -> Result<(), String> {
        if self.result() != 0 {
            return Err(String::from("game is over"));
        }
        if m >= 9 {
            return Err(String::from("cell out of range"));
        }
        if self.cells[m] != EMPTY {
            return Err(String::from("cell is occupied"));
        }
        self.cells[m] = self.player();
        if self.result() == 0 {
            self.current = 1 - self.current;
        }
        Ok(())
    }

    pub fn child(&self, m: usize) -> Option<Normal> {
        let mut g = *self;
        g.apply(m).ok()?;
        Some(g)
    }

    /// Base-3 board key (empty 0, X 1, O 2), identical to `tablebase._board_key`.
    pub fn board_key(&self) -> usize {
        board_key(&self.cells)
    }
}

pub fn board_key(cells: &[u8; 9]) -> usize {
    let mut key = 0usize;
    for &c in cells {
        key = key * 3 + (c as usize);
    }
    key
}

pub fn line_winner(cells: &[u8; 9]) -> u8 {
    for [a, b, c] in LINES {
        let v = cells[a];
        if v != EMPTY && v == cells[b] && v == cells[c] {
            return v;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normal_rules_match_the_python_contract() {
        let mut g = Normal::fresh();
        for mv in [0, 3, 1, 4, 2] {
            g.apply(mv).expect("legal");
        }
        assert_eq!(g.result_char(), Some("X"));
        assert!(g.legal().is_empty());
        assert_eq!(Normal::fresh().result(), 0);

        let mut draw = Normal::fresh();
        for mv in [0, 1, 2, 4, 3, 5, 8, 6, 7] {
            draw.apply(mv).expect("legal");
        }
        assert_eq!(draw.result(), DRAW);
        assert!(draw.is_full());
    }

    #[test]
    fn board_string_roundtrip_and_validation() {
        let mut g = Normal::fresh();
        g.apply(4).unwrap();
        assert_eq!(g.board_str(), "....X....");
        let parsed = Normal::from_board_str("....X....", 1).unwrap();
        assert_eq!(parsed, g);
        assert!(Normal::from_board_str("XO", 0).is_err());
        assert!(Normal::from_board_str("....X....", 2).is_err());
    }

    #[test]
    fn occupied_and_terminal_moves_are_rejected() {
        let mut g = Normal::fresh();
        g.apply(0).unwrap();
        assert!(g.apply(0).is_err());
        // O 4, X 1, O 5, X 2 -> top row win for X
        for mv in [4, 1, 5, 2] {
            g.apply(mv).unwrap();
        }
        assert!(g.is_over());
        assert!(g.apply(8).is_err());
    }
}
