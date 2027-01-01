// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! The engine's game abstraction over both board sizes plus the JSON wire
//! shape shared with `engines/native.py`.

use crate::normal::{Normal, EMPTY, O, X};
use sba_game::{SbaGame, OK};
use serde_json::{json, Value};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Move {
    Ultimate(u8, u8), // (macro, cell)
    Normal(u8),       // 0..8
}

impl Move {
    pub fn to_json(&self) -> Value {
        match self {
            Move::Ultimate(m, i) => json!([m, i]),
            Move::Normal(c) => json!(c),
        }
    }

    /// UI-facing move label, identical to the retired `cengine.move_text`:
    /// Normal int → "(r+1,c+1)"; Ultimate tuple → "B{m+1} ({r+1},{c+1})".
    pub fn text(&self) -> String {
        match self {
            Move::Normal(c) => {
                let (r, col) = (c / 3, c % 3);
                format!("({},{})", r + 1, col + 1)
            }
            Move::Ultimate(m, i) => {
                let (r, col) = (i / 3, i % 3);
                format!("B{} ({},{})", m + 1, r + 1, col + 1)
            }
        }
    }
}

#[derive(Clone, Copy)]
pub enum Game {
    Ultimate(SbaGame),
    Normal(Normal),
}

fn parse_u16_arr(val: Option<&Value>, name: &str) -> Result<[u16; 9], String> {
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

fn field_u64(v: &Value, name: &str) -> Result<u64, String> {
    v.get(name)
        .and_then(|x| x.as_u64())
        .ok_or_else(|| format!("missing or non-integer field '{name}'"))
}

pub fn ultimate_from_json(v: &Value) -> Result<SbaGame, String> {
    let px = parse_u16_arr(v.get("px"), "px")?;
    let po = parse_u16_arr(v.get("po"), "po")?;
    let mx = u16::try_from(field_u64(v, "mx")?).map_err(|_| String::from("invalid 'mx'"))?;
    let mo = u16::try_from(field_u64(v, "mo")?).map_err(|_| String::from("invalid 'mo'"))?;
    let current =
        u8::try_from(field_u64(v, "current")?).map_err(|_| String::from("invalid 'current'"))?;
    let active = v
        .get("active")
        .and_then(|x| x.as_i64())
        .and_then(|n| i32::try_from(n).ok())
        .ok_or_else(|| String::from("invalid 'active'"))?;
    SbaGame::from_parts(px, po, mx, mo, current, active)
}

impl Game {
    /// Parse the wire game object. `kind` defaults to "ultimate" when `px`
    /// is present, "normal" when `board` is present.
    pub fn from_json(v: &Value) -> Result<Game, String> {
        if !v.is_object() {
            return Err(String::from("'game' must be an object"));
        }
        let kind = match v.get("kind").and_then(|x| x.as_str()) {
            Some(k) => k.to_string(),
            None if v.get("px").is_some() => String::from("ultimate"),
            None if v.get("board").is_some() => String::from("normal"),
            None => return Err(String::from("missing 'kind'")),
        };
        match kind.as_str() {
            "ultimate" => Ok(Game::Ultimate(ultimate_from_json(v)?)),
            "normal" => {
                let board = v
                    .get("board")
                    .and_then(|x| x.as_str())
                    .ok_or_else(|| String::from("normal game needs a string 'board'"))?;
                let raw_cur = field_u64(v, "current")?;
                if raw_cur > 1 {
                    return Err(format!(
                        "invalid 'current' player: {raw_cur} (expected 0 or 1)"
                    ));
                }
                let current = raw_cur as u8;
                Ok(Game::Normal(Normal::from_board_str(board, current)?))
            }
            other => Err(format!("unknown game kind '{other}'")),
        }
    }

    pub fn kind(&self) -> &'static str {
        match self {
            Game::Ultimate(_) => "ultimate",
            Game::Normal(_) => "normal",
        }
    }

    pub fn is_over(&self) -> bool {
        self.result_code() != 0
    }

    /// 0 ongoing, 1/2/3 = X win / O win / draw.
    pub fn result_code(&self) -> u8 {
        match self {
            Game::Ultimate(g) => g.result() as u8,
            Game::Normal(n) => n.result(),
        }
    }

    pub fn result_char(&self) -> Option<&'static str> {
        match self.result_code() {
            X => Some("X"),
            O => Some("O"),
            3 => Some("D"),
            _ => None,
        }
    }

    pub fn current_char(&self) -> &'static str {
        match self {
            Game::Ultimate(g) => {
                if g.current() == 0 {
                    "X"
                } else {
                    "O"
                }
            }
            Game::Normal(n) => n.player_char(),
        }
    }

    /// Side to move as a cell mark: 1 = X, 2 = O.
    pub fn player_mark(&self) -> u8 {
        match self {
            Game::Ultimate(g) => {
                if g.current() == 0 {
                    X
                } else {
                    O
                }
            }
            Game::Normal(n) => n.player(),
        }
    }

    pub fn ultimate(&self) -> Option<&SbaGame> {
        match self {
            Game::Ultimate(g) => Some(g),
            Game::Normal(_) => None,
        }
    }

    pub fn normal(&self) -> Option<&Normal> {
        match self {
            Game::Ultimate(_) => None,
            Game::Normal(n) => Some(n),
        }
    }

    pub fn legal_moves(&self) -> Vec<Move> {
        match self {
            Game::Ultimate(g) => g
                .legal()
                .into_iter()
                .map(|k| Move::Ultimate((k / 9) as u8, (k % 9) as u8))
                .collect(),
            Game::Normal(n) => n
                .legal()
                .into_iter()
                .map(|m| Move::Normal(m as u8))
                .collect(),
        }
    }

    pub fn child(&self, mv: Move) -> Option<Game> {
        match (self, mv) {
            (Game::Ultimate(g), Move::Ultimate(m, i)) => {
                let mut child = *g;
                (child.apply(m as i32, i as i32) == OK).then_some(Game::Ultimate(child))
            }
            (Game::Normal(n), Move::Normal(c)) => n.child(c as usize).map(Game::Normal),
            _ => None,
        }
    }

    /// One micro row as 0/1/2 cells (Ultimate: macro `m`; Normal: the board).
    pub fn micro_cells(&self, m: usize) -> [u8; 9] {
        match self {
            Game::Ultimate(g) => {
                let (cells, _, _, _) = g.to_c_parts();
                let mut row = [EMPTY; 9];
                for i in 0..9 {
                    row[i] = cells[m * 9 + i] as u8;
                }
                row
            }
            Game::Normal(n) => n.cells,
        }
    }

    /// All 81 cells for an Ultimate board (0/1/2).
    pub fn ultimate_cells(&self) -> Option<[u8; 81]> {
        let g = self.ultimate()?;
        let (cells, _, _, _) = g.to_c_parts();
        let mut out = [EMPTY; 81];
        for (i, &c) in cells.iter().enumerate() {
            out[i] = c as u8;
        }
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn move_text_matches_the_legacy_format() {
        assert_eq!(Move::Normal(4).text(), "(2,2)");
        assert_eq!(Move::Ultimate(4, 4).text(), "B5 (2,2)");
    }

    #[test]
    fn game_json_roundtrip_both_kinds() {
        let v = json!({
            "kind": "ultimate",
            "px": [1, 0, 0, 0, 0, 0, 0, 0, 0],
            "po": [0, 0, 0, 0, 0, 0, 0, 0, 0],
            "mx": 0, "mo": 0, "current": 1, "active": 0
        });
        let g = Game::from_json(&v).unwrap();
        assert_eq!(g.kind(), "ultimate");
        assert_eq!(g.current_char(), "O");
        assert!(g
            .legal_moves()
            .iter()
            .all(|mv| matches!(mv, Move::Ultimate(0, _))));

        let n = Game::from_json(&json!({"kind": "normal", "board": "...X.....", "current": 1}))
            .unwrap();
        assert_eq!(n.kind(), "normal");
        assert_eq!(n.legal_moves().len(), 8);
    }
}
