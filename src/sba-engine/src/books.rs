// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! Static-knowledge engines: the Basic heuristic and the Normal/Ultimate
//! opening books. Port of the retired `analysis/books.py` (D97).

use crate::game::{Game, Move};
use crate::normal::{EMPTY, X};
use rand::Rng;
use serde_json::Value;

/// Curated Ultimate openers: X's first move -> O's response (a cell in the
/// routed macro). The built-in default; a config override replaces it whole.
type BookEntry = ((u8, u8), Vec<(u8, u8)>);

type BookEntryRef<'a> = ((u8, u8), &'a [(u8, u8)]);

const ULTIMATE_BOOK_DEFAULT: &[BookEntryRef<'_>] = &[
    ((4, 4), &[(4, 0), (4, 2), (4, 6), (4, 8)]),
    ((4, 0), &[(0, 4)]),
    ((4, 2), &[(2, 4)]),
    ((4, 6), &[(6, 4)]),
    ((4, 8), &[(8, 4)]),
    ((0, 0), &[(0, 4)]),
    ((2, 2), &[(2, 4)]),
    ((6, 6), &[(6, 4)]),
    ((8, 8), &[(8, 4)]),
    ((0, 4), &[(4, 0), (4, 8)]),
    ((2, 4), &[(4, 0), (4, 6)]),
    ((6, 4), &[(4, 2), (4, 8)]),
    ((8, 4), &[(4, 2), (4, 6)]),
];

#[derive(Clone, Debug, Default)]
pub struct Book {
    entries: Vec<BookEntry>,
}

impl Book {
    pub fn default_book() -> Book {
        Book {
            entries: ULTIMATE_BOOK_DEFAULT
                .iter()
                .map(|&(k, v)| (k, v.to_vec()))
                .collect(),
        }
    }

    /// Parse the config-supplied override: `[[m, i, [[rm, ri], ...]], ...]`.
    pub fn from_json(v: &Value) -> Result<Book, String> {
        let arr = v
            .as_array()
            .ok_or_else(|| String::from("'book' must be an array"))?;
        let mut entries = Vec::with_capacity(arr.len());
        for entry in arr {
            let e = entry
                .as_array()
                .filter(|e| e.len() == 3)
                .ok_or_else(|| String::from("book entry must be [m, i, responses]"))?;
            let m = e[0]
                .as_u64()
                .and_then(|n| u8::try_from(n).ok())
                .unwrap_or(9);
            let i = e[1]
                .as_u64()
                .and_then(|n| u8::try_from(n).ok())
                .unwrap_or(9);
            if m >= 9 || i >= 9 {
                return Err(String::from("book key out of range"));
            }
            let mut responses = Vec::new();
            for r in e[2]
                .as_array()
                .ok_or_else(|| String::from("book responses must be an array"))?
            {
                let pair = r
                    .as_array()
                    .filter(|p| p.len() == 2)
                    .ok_or_else(|| String::from("book response must be [m, i]"))?;
                let rm = pair[0]
                    .as_u64()
                    .and_then(|n| u8::try_from(n).ok())
                    .unwrap_or(9);
                let ri = pair[1]
                    .as_u64()
                    .and_then(|n| u8::try_from(n).ok())
                    .unwrap_or(9);
                if rm >= 9 || ri >= 9 {
                    return Err(String::from("book response out of range"));
                }
                responses.push((rm, ri));
            }
            entries.push(((m, i), responses));
        }
        Ok(Book { entries })
    }

    pub fn responses(&self, x_move: (u8, u8)) -> &[(u8, u8)] {
        self.entries
            .iter()
            .find(|(k, _)| *k == x_move)
            .map(|(_, v)| v.as_slice())
            .unwrap_or(&[])
    }
}

fn random_pick<T: Copy>(items: &[T]) -> Option<T> {
    if items.is_empty() {
        None
    } else {
        Some(items[rand::thread_rng().gen_range(0..items.len())])
    }
}

/// The Basic heuristic: take an immediate win, else avoid handing the
/// opponent one, else a positional preference (Normal: center/corners;
/// Ultimate: center macro & center cell weighting).
pub fn get_basic_move(game: &Game) -> Option<Move> {
    let player = game.current_char();
    let opp = if player == "X" { "O" } else { "X" };
    let moves = game.legal_moves();
    if moves.is_empty() {
        return None;
    }
    let result_of =
        |mv: Move| -> Option<&'static str> { game.child(mv).and_then(|g| g.result_char()) };

    for &m in &moves {
        if result_of(m) == Some(player) {
            return Some(m);
        }
    }

    let mut losing = Vec::new();
    for &m in &moves {
        let Some(child) = game.child(m) else { continue };
        let hands_win = child
            .legal_moves()
            .into_iter()
            .any(|m2| child.child(m2).and_then(|g| g.result_char()) == Some(opp));
        if hands_win {
            losing.push(m);
        }
    }
    let safe: Vec<Move> = moves
        .iter()
        .copied()
        .filter(|m| !losing.contains(m))
        .collect();
    if !safe.is_empty() && safe.len() < moves.len() {
        return random_pick(&safe);
    }

    match game {
        Game::Normal(_) => {
            for pref in [4usize, 0, 2, 6, 8, 1, 3, 5, 7] {
                let mv = Move::Normal(pref as u8);
                if moves.contains(&mv) {
                    return Some(mv);
                }
            }
        }
        Game::Ultimate(_) => {
            let mut best: Option<Move> = None;
            let mut best_score = i32::MIN;
            for &m in &moves {
                let Move::Ultimate(macro_i, micro) = m else {
                    continue;
                };
                let mut score = 0;
                if macro_i == 4 {
                    score += 6;
                }
                if micro == 4 {
                    score += 4;
                }
                if [0, 2, 6, 8].contains(&macro_i) {
                    score += 2;
                }
                if [0, 2, 6, 8].contains(&micro) {
                    score += 1;
                }
                if score > best_score {
                    best = Some(m);
                    best_score = score;
                }
            }
            if best.is_some() {
                return best;
            }
        }
    }
    random_pick(&moves)
}

/// Curated early-game moves (Normal: first two plies; Ultimate: first two).
pub fn opening_book_move(game: &Game, book: &Book) -> Option<Move> {
    match game {
        Game::Normal(n) => {
            let filled = n.cells.iter().filter(|&&c| c != EMPTY).count();
            if filled == 0 && n.player_char() == "X" {
                return random_pick(&[
                    Move::Normal(0),
                    Move::Normal(2),
                    Move::Normal(4),
                    Move::Normal(6),
                    Move::Normal(8),
                ]);
            }
            if filled == 1 && n.player_char() == "O" {
                let xm = n.cells.iter().position(|&c| c == X)?;
                if xm != 4 {
                    return Some(Move::Normal(4));
                }
                return random_pick(&[
                    Move::Normal(0),
                    Move::Normal(2),
                    Move::Normal(6),
                    Move::Normal(8),
                ]);
            }
            None
        }
        Game::Ultimate(_) => {
            let cells = game.ultimate_cells()?;
            let mut filled = 0;
            let mut x_move: Option<(u8, u8)> = None;
            for m in 0..9usize {
                for i in 0..9usize {
                    let c = cells[m * 9 + i];
                    if c != EMPTY {
                        filled += 1;
                        if c == X {
                            x_move = Some((m as u8, i as u8));
                        }
                        if filled >= 2 {
                            return None;
                        }
                    }
                }
            }
            if filled == 0 && game.current_char() == "X" {
                return random_pick(&[
                    Move::Ultimate(4, 4),
                    Move::Ultimate(0, 0),
                    Move::Ultimate(2, 2),
                    Move::Ultimate(6, 6),
                    Move::Ultimate(8, 8),
                    Move::Ultimate(4, 0),
                ]);
            }
            if filled == 1 && game.current_char() == "O" {
                let x = x_move?;
                let legal = game.legal_moves();
                let picks: Vec<Move> = book
                    .responses(x)
                    .iter()
                    .map(|&(rm, ri)| Move::Ultimate(rm, ri))
                    .filter(|mv| legal.contains(mv))
                    .collect();
                if !picks.is_empty() {
                    return random_pick(&picks);
                }
            }
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::normal::Normal;

    #[test]
    fn basic_takes_win_and_blocks_loss_on_normal() {
        let mut win = Normal::fresh();
        win.cells[0] = X;
        win.cells[1] = X;
        win.cells[3] = 2;
        let g = Game::Normal(win);
        assert_eq!(get_basic_move(&g), Some(Move::Normal(2)));

        let mut block = Normal::fresh();
        block.cells[3] = 2;
        block.cells[4] = 2;
        let g = Game::Normal(block);
        assert_eq!(get_basic_move(&g), Some(Move::Normal(5)));
    }

    #[test]
    fn book_default_entries_are_legal_and_routed() {
        // Data-integrity of the built-in book: every response must be legal
        // after X's opener and must route into the macro the opener sent us
        // to. (The facade-level behavior is pinned in tests/test_ai.py.)
        for &(x_move, responses) in ULTIMATE_BOOK_DEFAULT {
            let mut g = Game::Ultimate(sba_game::SbaGame::fresh());
            if let Game::Ultimate(ref mut s) = g {
                assert_eq!(s.apply(x_move.0 as i32, x_move.1 as i32), sba_game::OK);
            }
            let legal = g.legal_moves();
            for &r in responses {
                assert!(
                    legal.contains(&Move::Ultimate(r.0, r.1)),
                    "response {r:?} after {x_move:?} is not legal"
                );
                assert_eq!(
                    r.0, x_move.1,
                    "response {r:?} after {x_move:?} is misrouted"
                );
            }
        }
    }

    #[test]
    fn book_default_and_override_responses() {
        let mut g = Game::Ultimate(sba_game::SbaGame::fresh());
        let book = Book::default_book();
        let first = opening_book_move(&g, &book).expect("opening");
        assert!(g.legal_moves().contains(&first));
        let Move::Ultimate(m, i) = first else {
            panic!("ultimate move expected");
        };
        if let Game::Ultimate(ref mut s) = g {
            assert_eq!(s.apply(m as i32, i as i32), sba_game::OK);
        }
        let resp = opening_book_move(&g, &book).expect("book response");
        assert!(g.legal_moves().contains(&resp));

        // override replaced whole: X (0,0) -> O (0,2)
        let mut g2 = Game::Ultimate(sba_game::SbaGame::fresh());
        if let Game::Ultimate(ref mut s) = g2 {
            s.apply(0, 0);
        }
        let override_book = Book::from_json(&serde_json::json!([[0, 0, [[0, 2]]]])).unwrap();
        assert_eq!(
            opening_book_move(&g2, &override_book),
            Some(Move::Ultimate(0, 2))
        );
    }
}
