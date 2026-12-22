// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! Renders both 3x3 Normal and 9x9 Ultimate boards with active-macro framing,
//! sealed X/O/# micro-board plates (toggleable via `R`), signal-yellow cursor,
//! 1-9 assistant recommendation badges, and exact mouse hit-testing.

use crate::state::{AppState, BoardKind, GameSnapshot, MovePos};
use crate::theme::Palette;
use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Paragraph};
use ratatui::Frame;

/// Maps terminal `(col, row)` clicks back to board `(r, c)`.
#[derive(Clone, Copy, Debug)]
pub struct BoardHitbox {
    pub kind: BoardKind,
    pub origin_x: u16,
    pub origin_y: u16,
}

impl BoardHitbox {
    pub fn hit(&self, x: u16, y: u16) -> Option<(usize, usize)> {
        if x < self.origin_x || y < self.origin_y {
            return None;
        }
        let dx = (x - self.origin_x) as usize;
        let dy = (y - self.origin_y) as usize;
        match self.kind {
            BoardKind::Normal => {
                // Each cell is 5 cols wide + 1 sep, 2 rows tall (1 content + 1 sep)
                // Layout:
                // row 0: cell0 | cell1 | cell2  (y=0)
                // row 1: -----+-----+-----      (y=1)
                if !dy.is_multiple_of(2) {
                    return None;
                }
                let r = dy / 2;
                let c = dx / 6;
                if r < 3 && c < 3 && dx % 6 < 5 {
                    Some((r, c))
                } else {
                    None
                }
            }
            BoardKind::Ultimate => {
                // 3 macro rows; each macro row has 3 cell lines + 1 heavy divider = 4 lines
                // Each macro col has 3 cells (each 3 chars = 9 chars) + 3-char divider " ┃ " = 12 chars
                let mr = dy / 4;
                let ir = dy % 4;
                if mr >= 3 || ir >= 3 {
                    return None;
                }
                let mc = dx / 12;
                let rem = dx % 12;
                if mc >= 3 || rem >= 9 {
                    return None;
                }
                let ic = rem / 3;
                Some((mr * 3 + ir, mc * 3 + ic))
            }
        }
    }
}

pub fn draw_board(frame: &mut Frame, area: Rect, app: &AppState, pal: Palette) -> BoardHitbox {
    let title = match app.current_snapshot() {
        GameSnapshot::Normal(_) => " NORMAL 3×3 棋盤 ",
        GameSnapshot::Ultimate(u) => {
            let active = u.active();
            if u.is_over() {
                " ULTIMATE 9×9 棋盤 · 終局 "
            } else if active < 0 {
                " ULTIMATE 9×9 棋盤 · 自由盤（任意未封存小盤） "
            } else {
                " ULTIMATE 9×9 棋盤 · 指定活躍小盤（黃框） "
            }
        }
    };

    let block = Block::default()
        .title(title)
        .borders(Borders::ALL)
        .border_style(Style::default().fg(pal.border))
        .style(Style::default().bg(pal.panel));
    let inner = block.inner(area);
    frame.render_widget(block, area);

    let (board_w, board_h) = match app.board_kind {
        BoardKind::Normal => (17u16, 5u16),
        BoardKind::Ultimate => (33u16, 11u16),
    };
    let origin_x = inner.x + inner.width.saturating_sub(board_w) / 2;
    let origin_y = inner.y + inner.height.saturating_sub(board_h) / 2;
    let draw_area = Rect::new(
        origin_x,
        origin_y,
        board_w.min(inner.width),
        board_h.min(inner.height),
    );

    let lines = match app.current_snapshot() {
        GameSnapshot::Normal(n) => render_normal(n, app, pal),
        GameSnapshot::Ultimate(u) => render_ultimate(u, app, pal),
    };

    frame.render_widget(Paragraph::new(lines), draw_area);
    BoardHitbox {
        kind: app.board_kind,
        origin_x,
        origin_y,
    }
}

fn render_normal(
    n: &sba_engine::normal::Normal,
    app: &AppState,
    pal: Palette,
) -> Vec<Line<'static>> {
    let b = n.board_str();
    let bytes = b.as_bytes();
    let mut out = Vec::with_capacity(5);
    for r in 0..3 {
        let mut spans = Vec::new();
        for c in 0..3 {
            let idx = r * 3 + c;
            let mv = MovePos::Normal(idx);
            let ch = bytes.get(idx).copied().unwrap_or(b'.') as char;
            let is_cur = app.cursor_rc == (r, c);
            let is_last = app.current_entry().last_move == Some(mv);
            let is_hl = app.highlight_move == Some(mv);
            let legal = app.current_snapshot().is_legal(mv);

            let (glyph, mut style) = match ch {
                'X' => (
                    "X",
                    Style::default()
                        .fg(pal.x_color)
                        .add_modifier(Modifier::BOLD),
                ),
                'O' => (
                    "O",
                    Style::default()
                        .fg(pal.o_color)
                        .add_modifier(Modifier::BOLD),
                ),
                _ => ("·", Style::default().fg(pal.muted)),
            };
            if is_cur {
                style = if legal {
                    Style::default()
                        .fg(pal.accent_ink)
                        .bg(pal.accent)
                        .add_modifier(Modifier::BOLD)
                } else {
                    Style::default()
                        .fg(pal.ink)
                        .bg(pal.border)
                        .add_modifier(Modifier::BOLD)
                };
            } else if is_hl {
                style = Style::default()
                    .fg(pal.accent)
                    .add_modifier(Modifier::BOLD | Modifier::UNDERLINED);
            } else if is_last {
                style = style.add_modifier(Modifier::UNDERLINED);
            }
            let cell_txt = if is_cur {
                format!("[ {glyph} ]")
            } else if is_hl {
                format!("‹ {glyph} ›")
            } else {
                format!("  {glyph}  ")
            };
            spans.push(Span::styled(cell_txt, style));
            if c < 2 {
                spans.push(Span::styled("│", Style::default().fg(pal.border)));
            }
        }
        out.push(Line::from(spans));
        if r < 2 {
            out.push(Line::from(Span::styled(
                "─────┼─────┼─────",
                Style::default().fg(pal.border),
            )));
        }
    }
    out
}

fn render_ultimate(u: &sba_game::SbaGame, app: &AppState, pal: Palette) -> Vec<Line<'static>> {
    let (cells, macros, _, active) = u.to_c_parts();
    let mut out = Vec::with_capacity(11);

    for mr in 0..3 {
        for ir in 0..3 {
            let mut spans = Vec::new();
            for mc in 0..3 {
                let m = mr * 3 + mc;
                let macro_state = macros[m]; // 0=open, 1=X, 2=O, 3=D
                let sealed_masked = macro_state != 0 && !app.revealed_macros[m];
                let is_active_macro =
                    !u.is_over() && macro_state == 0 && (active < 0 || active as usize == m);

                for ic in 0..3 {
                    let i = ir * 3 + ic;
                    let r = mr * 3 + ir;
                    let c = mc * 3 + ic;
                    let mv = MovePos::Ultimate(m, i);
                    let is_cur = app.cursor_rc == (r, c);
                    let is_last = app.current_entry().last_move == Some(mv);
                    let is_hl = app.highlight_move == Some(mv);
                    let legal = app.current_snapshot().is_legal(mv);

                    let rank_hint = app
                        .analysis
                        .items
                        .iter()
                        .position(|it| it.mv == mv)
                        .map(|p| p + 1);

                    let (glyph, mut style) = if sealed_masked {
                        // Show centered big mark on row 1 col 1 of the sealed chunk
                        let g = if ir == 1 && ic == 1 {
                            match macro_state {
                                1 => "X",
                                2 => "O",
                                _ => "#",
                            }
                        } else {
                            "░"
                        };
                        let col = match macro_state {
                            1 => pal.x_color,
                            2 => pal.o_color,
                            _ => pal.draw_color,
                        };
                        (
                            g.to_string(),
                            Style::default().fg(col).add_modifier(Modifier::BOLD),
                        )
                    } else {
                        match cells[m * 9 + i] {
                            1 => (
                                String::from("X"),
                                Style::default()
                                    .fg(pal.x_color)
                                    .add_modifier(Modifier::BOLD),
                            ),
                            2 => (
                                String::from("O"),
                                Style::default()
                                    .fg(pal.o_color)
                                    .add_modifier(Modifier::BOLD),
                            ),
                            _ => {
                                if let Some(rk) = rank_hint {
                                    (
                                        rk.to_string(),
                                        Style::default().fg(pal.ok).add_modifier(Modifier::DIM),
                                    )
                                } else if is_active_macro {
                                    (String::from("·"), Style::default().fg(pal.ink))
                                } else {
                                    (String::from("·"), Style::default().fg(pal.muted))
                                }
                            }
                        }
                    };

                    if is_cur {
                        style = if legal {
                            Style::default()
                                .fg(pal.accent_ink)
                                .bg(pal.accent)
                                .add_modifier(Modifier::BOLD)
                        } else {
                            Style::default()
                                .fg(pal.ink)
                                .bg(pal.border)
                                .add_modifier(Modifier::BOLD)
                        };
                    } else if is_hl {
                        style = Style::default()
                            .fg(pal.accent_ink)
                            .bg(pal.ok)
                            .add_modifier(Modifier::BOLD);
                    } else if is_last {
                        style = style.add_modifier(Modifier::UNDERLINED);
                    }

                    let txt = if is_cur {
                        format!("[{glyph}]")
                    } else if is_hl {
                        format!("‹{glyph}›")
                    } else {
                        format!(" {glyph} ")
                    };
                    spans.push(Span::styled(txt, style));
                }
                if mc < 2 {
                    let div_col = if is_active_macro {
                        pal.border_active
                    } else {
                        pal.border
                    };
                    spans.push(Span::styled(" ┃ ", Style::default().fg(div_col)));
                }
            }
            out.push(Line::from(spans));
        }
        if mr < 2 {
            out.push(Line::from(Span::styled(
                "━━━━━━━━━╋━━━━━━━━━━━╋━━━━━━━━━",
                Style::default().fg(pal.border),
            )));
        }
    }
    out
}
