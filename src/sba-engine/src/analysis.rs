// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! Position analysis: top-move list, win-rate triplet and the move-reason
//! classifier. Port of the retired `analysis/analysis.py` (D97).

use crate::capi::{CRootStat, CSearchOpts};
use crate::game::{Game, Move};
use crate::normal::{LINES, O, X};
use crate::tablebase;

pub struct Item {
    pub mv: Move,
    pub pct: f64,
    pub reason: &'static str,
}

pub struct Analysis {
    pub items: Vec<Item>,
    pub rates: (f64, f64, f64),
}

fn blocks_immediate_win(cells: &[u8; 9], idx: usize, opp: u8) -> bool {
    if cells[idx] != 0 {
        return false;
    }
    for line in LINES {
        if !line.contains(&idx) {
            continue;
        }
        let others: Vec<u8> = line
            .iter()
            .filter(|&&x| x != idx)
            .map(|&x| cells[x])
            .collect();
        if others == [opp, opp] {
            return true;
        }
    }
    false
}

fn count_threats(cells: &[u8; 9], player: u8) -> usize {
    LINES
        .iter()
        .filter(|line| {
            let vals = [cells[line[0]], cells[line[1]], cells[line[2]]];
            vals.iter().filter(|&&v| v == player).count() == 2 && vals.contains(&0)
        })
        .count()
}

/// Classify a move's tactical/positional nature (reason code only).
pub fn reason_for_move(game: &Game, mv: Move) -> &'static str {
    let player = game.player_mark();
    let player_char = if player == X { "X" } else { "O" };
    let opp = if player == X { O } else { X };
    if let Some(child) = game.child(mv) {
        if child.result_char() == Some(player_char) {
            return "Win";
        }
    }
    match mv {
        Move::Ultimate(m, i) => {
            let micro = game.micro_cells(m as usize);
            if blocks_immediate_win(&micro, i as usize, opp) {
                return "Block";
            }
            if i == 4 && micro[4] == 0 {
                return "Center";
            }
            "Search"
        }
        Move::Normal(c) => {
            let Some(n) = game.normal() else {
                return "Search";
            };
            let cells = n.cells;
            if blocks_immediate_win(&cells, c as usize, opp) {
                return "Block";
            }
            let child_cells = game
                .child(mv)
                .and_then(|g| g.normal().map(|n| n.cells))
                .unwrap_or(cells);
            if count_threats(&child_cells, player) >= 2 {
                return "Fork";
            }
            if c == 4 {
                return "Center";
            }
            if [0, 2, 6, 8].contains(&c) {
                return "Corner";
            }
            "Positional"
        }
    }
}

/// (X win, draw, O win) from root-child stats — the same math as the retired
/// `_rates_from_stats` over `(move, visits, wins, mover, draws)` tuples.
pub fn rates_from_stats(stats: &[CRootStat]) -> (f64, f64, f64) {
    let (mut tot_x, mut tot_o, mut tot_d, mut tot) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for s in stats {
        if s.visits <= 0.0 {
            continue;
        }
        let v = s.wins / s.visits;
        let d = (s.draws as f64) / s.visits;
        tot += s.visits;
        let win_m = (v - 0.5 * d).max(0.0);
        let lose_m = (1.0 - v - 0.5 * d).max(0.0);
        if s.mover == 1 {
            tot_x += s.visits * win_m;
            tot_o += s.visits * lose_m;
        } else {
            tot_o += s.visits * win_m;
            tot_x += s.visits * lose_m;
        }
        tot_d += s.visits * d;
    }
    if tot == 0.0 {
        return (0.5, 0.0, 0.5);
    }
    let (x, o, d) = (tot_x / tot, tot_o / tot, tot_d / tot);
    let s = x + o + d;
    if s > 0.0 {
        (x / s, d / s, o / s)
    } else {
        (0.5, 0.0, 0.5)
    }
}

/// Rates for a decided position: (X win, draw, O win).
pub fn terminal_rates(result_code: u8) -> (f64, f64, f64) {
    match result_code {
        c if c == X => (1.0, 0.0, 0.0),
        c if c == O => (0.0, 0.0, 1.0),
        _ => (0.0, 1.0, 0.0),
    }
}

fn normal_rates(is_x: bool, best: i8) -> (f64, f64, f64) {
    if best > 0 {
        if is_x {
            (1.0, 0.0, 0.0)
        } else {
            (0.0, 0.0, 1.0)
        }
    } else if best == 0 {
        (0.0, 1.0, 0.0)
    } else if is_x {
        (0.0, 0.0, 1.0)
    } else {
        (1.0, 0.0, 0.0)
    }
}

/// Exact Normal analysis: every legal move's tablebase outcome + reasons.
pub fn analyze_normal(game: &Game) -> Option<Analysis> {
    let n = game.normal()?;
    let tb = tablebase::global();
    let is_x = n.current == 0;
    let player = n.player();
    let mut items = Vec::new();
    let mut best = -1i8;
    for m in n.legal() {
        let mut cells = n.cells;
        cells[m] = player;
        let Some(child_val) = tb.value_of(&cells) else {
            continue;
        };
        let val = -child_val;
        if val > best {
            best = val;
        }
        let pct = if val > 0 {
            1.0
        } else if val == 0 {
            0.5
        } else {
            0.0
        };
        let mv = Move::Normal(m as u8);
        items.push(Item {
            mv,
            pct,
            reason: reason_for_move(game, mv),
        });
    }
    items.sort_by(|a, b| {
        b.pct
            .partial_cmp(&a.pct)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    Some(Analysis {
        items,
        rates: normal_rates(is_x, best),
    })
}

/// Ultimate analysis: one native MCTS root search feeds both the top moves
/// and the three-way rates. The tree borrow is the same pop/park contract as
/// the AI search so a concurrent worker never shares an arena.
pub fn analyze_ultimate(
    game: &Game,
    budget: u32,
    opts: &CSearchOpts,
    reuse: bool,
    multithreaded: bool,
    workers: i64,
) -> Result<Analysis, String> {
    let Some(g) = game.ultimate() else {
        return Err(String::from("ultimate analysis needs an ultimate board"));
    };
    let stats = crate::engine::analysis_mcts(g, budget, opts, reuse, multithreaded, workers)
        .ok_or_else(|| {
            String::from("Ultimate analysis requires the native engine (python dev.py build)")
        })?;
    if stats.is_empty() {
        return Err(String::from(
            "Ultimate analysis requires the native engine (python dev.py build)",
        ));
    }
    let mut sorted: Vec<&CRootStat> = stats.iter().collect();
    sorted.sort_by(|a, b| {
        b.visits
            .partial_cmp(&a.visits)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                b.wins
                    .partial_cmp(&a.wins)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });
    let mut items = Vec::new();
    for s in sorted.into_iter().take(5) {
        if s.visits <= 0.0 {
            continue;
        }
        let mv = Move::Ultimate((s.move_code / 9) as u8, (s.move_code % 9) as u8);
        items.push(Item {
            mv,
            pct: s.wins / s.visits,
            reason: reason_for_move(game, mv),
        });
    }
    Ok(Analysis {
        items,
        rates: rates_from_stats(&stats),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::normal::Normal;

    #[test]
    fn rates_math_matches_the_reference() {
        let stats = vec![
            CRootStat {
                move_code: 40,
                visits: 4.0,
                wins: 4.0,
                mover: 1,
                draws: 0,
            },
            CRootStat {
                move_code: 39,
                visits: 2.0,
                wins: 1.0,
                mover: 2,
                draws: 1,
            },
        ];
        let (x, d, o) = rates_from_stats(&stats);
        assert!((x + d + o - 1.0).abs() < 1e-9);
        assert!(x > 0.0 && o > 0.0);
        assert_eq!(rates_from_stats(&[]), (0.5, 0.0, 0.5));
    }

    #[test]
    fn reason_classifier_on_normal() {
        // X X . / . O O / . . . : X to move wins at 2
        let mut g = Normal::fresh();
        g.cells = [1, 1, 0, 0, 2, 2, 0, 0, 0];
        let game = Game::Normal(g);
        assert_eq!(reason_for_move(&game, Move::Normal(2)), "Win");

        // O to move must block X's top-row threat at 2
        let mut block = Normal::fresh();
        block.cells = [1, 1, 0, 0, 2, 2, 0, 0, 0];
        block.current = 1;
        let game = Game::Normal(block);
        assert_eq!(reason_for_move(&game, Move::Normal(2)), "Block");
    }
}
