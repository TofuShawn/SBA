// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! Board renderer directly ported from `src/ui/tui.py`'s `Board` widget:
//! - Normal 3x3: single 13x7 box
//! - Ultimate 9x9: 3x3 grid of independent 13x7 boxes (3-space column gaps,
//!   1-line row gaps -> 45x23 total), with whole-chunk background fills for
//!   won/drawn micro-boards, bright outer-border framing for active micro-boards,
//!   green highlight for winning lines, reverse/accent cursor, flash last move,
//!   and exact mouse hit-testing.
//! - Uses Unicode box-drawing (`┌─┐│└┘`) in Windows Terminal / Unix and
//!   automatically switches to identical-geometry ASCII (`+-|`) in legacy
//!   Windows `conhost.exe`.

use crate::i18n::tr;
use crate::state::{AppState, BoardKind, GameSnapshot, MovePos};
use crate::theme::{use_unicode_box, Palette};
use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use ratatui::Frame;

const WIN_LINES: [[usize; 3]; 8] = [
    [0, 1, 2],
    [3, 4, 5],
    [6, 7, 8],
    [0, 3, 6],
    [1, 4, 7],
    [2, 5, 8],
    [0, 4, 8],
    [2, 4, 6],
];

const BOX_UNICODE: [&str; 7] = [
    "┌───┬───┬───┐",
    "│   │   │   │",
    "├───┼───┼───┤",
    "│   │   │   │",
    "├───┼───┼───┤",
    "│   │   │   │",
    "└───┴───┴───┘",
];

const BOX_ASCII: [&str; 7] = [
    "+---+---+---+",
    "|   |   |   |",
    "+---+---+---+",
    "|   |   |   |",
    "+---+---+---+",
    "|   |   |   |",
    "+---+---+---+",
];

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
                // 13x7 box: cells at rel_l in {1, 3, 5}, rel_c in {1..4, 5..8, 9..12}
                if dy >= 7 || dx >= 13 || dy % 2 != 1 || dx.is_multiple_of(4) {
                    return None;
                }
                let r = dy / 2;
                let c = dx / 4;
                if r < 3 && c < 3 {
                    Some((r, c))
                } else {
                    None
                }
            }
            BoardKind::Ultimate => {
                // 45x23 grid: macro stride_y = 8 (7 + 1 blank), stride_x = 16 (13 + 3 spaces)
                let mr = dy / 8;
                let ry = dy % 8;
                if mr >= 3 || ry >= 7 || ry % 2 != 1 {
                    return None;
                }
                let mc = dx / 16;
                let rx = dx % 16;
                if mc >= 3 || rx >= 13 || rx.is_multiple_of(4) {
                    return None;
                }
                let ir = ry / 2;
                let ic = rx / 4;
                Some((mr * 3 + ir, mc * 3 + ic))
            }
        }
    }

    /// Map terminal `(col, row)` click to an Ultimate micro-board index `0..9`
    /// (including borders, so clicking anywhere on a sealed sub-board reveals it).
    pub fn hit_macro(&self, x: u16, y: u16) -> Option<usize> {
        if self.kind != BoardKind::Ultimate || x < self.origin_x || y < self.origin_y {
            return None;
        }
        let dx = (x - self.origin_x) as usize;
        let dy = (y - self.origin_y) as usize;
        let mr = dy / 8;
        let ry = dy % 8;
        let mc = dx / 16;
        let rx = dx % 16;
        if mr < 3 && mc < 3 && ry < 7 && rx < 13 {
            Some(mr * 3 + mc)
        } else {
            None
        }
    }
}

pub fn draw_board(frame: &mut Frame, area: Rect, app: &AppState, pal: Palette) -> BoardHitbox {
    let title = match app.current_snapshot() {
        GameSnapshot::Normal(_) => tr(app.lang, "game.board_normal"),
        GameSnapshot::Ultimate(u) => {
            let active = u.active();
            if u.is_over() {
                tr(app.lang, "game.board_ult_over")
            } else if active < 0 {
                tr(app.lang, "game.board_ult_free")
            } else {
                tr(app.lang, "game.board_ult_active")
            }
        }
    };

    let block = pal.panel_block(title, false);
    let inner = block.inner(area);
    frame.render_widget(block, area);

    let (board_w, board_h) = match app.board_kind {
        BoardKind::Normal => (13u16, 7u16),
        BoardKind::Ultimate => (45u16, 23u16),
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

struct Canvas {
    w: usize,
    h: usize,
    cells: Vec<(char, Style)>,
}

impl Canvas {
    fn new(w: usize, h: usize, base: Style) -> Self {
        Self {
            w,
            h,
            cells: vec![(' ', base); w * h],
        }
    }

    fn set_char(&mut self, x: usize, y: usize, ch: char) {
        if x < self.w && y < self.h {
            self.cells[y * self.w + x].0 = ch;
        }
    }

    fn patch_style(&mut self, x: usize, y: usize, patch: Style) {
        if x < self.w && y < self.h {
            let cur = self.cells[y * self.w + x].1;
            self.cells[y * self.w + x].1 = cur.patch(patch);
        }
    }

    fn draw_box(&mut self, x0: usize, y0: usize, box_lines: &[&str; 7], style: Style) {
        for (dy, row) in box_lines.iter().enumerate() {
            for (dx, ch) in row.chars().enumerate() {
                self.set_char(x0 + dx, y0 + dy, ch);
                self.patch_style(x0 + dx, y0 + dy, style);
            }
        }
    }

    fn to_lines(&self) -> Vec<Line<'static>> {
        let mut out = Vec::with_capacity(self.h);
        for y in 0..self.h {
            let mut spans: Vec<Span<'static>> = Vec::new();
            let mut run = String::new();
            let mut run_style = self.cells[y * self.w].1;
            for x in 0..self.w {
                let (ch, st) = self.cells[y * self.w + x];
                if st == run_style {
                    run.push(ch);
                } else {
                    if !run.is_empty() {
                        spans.push(Span::styled(std::mem::take(&mut run), run_style));
                    }
                    run.push(ch);
                    run_style = st;
                }
            }
            if !run.is_empty() {
                spans.push(Span::styled(run, run_style));
            }
            out.push(Line::from(spans));
        }
        out
    }
}

fn find_win_line(vals: &[i32; 9]) -> Option<[usize; 3]> {
    for line in WIN_LINES {
        let v = vals[line[0]];
        if (v == 1 || v == 2) && vals[line[1]] == v && vals[line[2]] == v {
            return Some(line);
        }
    }
    None
}

fn render_normal(
    n: &sba_engine::normal::Normal,
    app: &AppState,
    pal: Palette,
) -> Vec<Line<'static>> {
    let box_tpl = if use_unicode_box() {
        &BOX_UNICODE
    } else {
        &BOX_ASCII
    };
    let base = Style::default().fg(pal.border).bg(pal.panel);
    let mut canvas = Canvas::new(13, 7, base);
    canvas.draw_box(0, 0, box_tpl, base);

    let b = n.board_str();
    let bytes = b.as_bytes();
    let mut vals = [0i32; 9];
    for (i, v) in vals.iter_mut().enumerate() {
        *v = match bytes.get(i).copied().unwrap_or(b'.') {
            b'X' => 1,
            b'O' => 2,
            _ => 0,
        };
    }
    let win_line = find_win_line(&vals);

    for r in 0..3 {
        for c in 0..3 {
            let i = r * 3 + c;
            let mv = MovePos::Normal(i);
            let y = 1 + 2 * r;
            let x = 1 + 4 * c;
            let mark = vals[i];
            let in_win = win_line.is_some_and(|wl| wl.contains(&i));
            style_cell(&mut canvas, x, y, mv, (r, c), mark, in_win, app, pal);
        }
    }
    canvas.to_lines()
}

fn render_ultimate(u: &sba_game::SbaGame, app: &AppState, pal: Palette) -> Vec<Line<'static>> {
    let box_tpl = if use_unicode_box() {
        &BOX_UNICODE
    } else {
        &BOX_ASCII
    };
    let (cells, macros, _, active) = u.to_c_parts();
    let base = Style::default().fg(pal.border).bg(pal.panel);
    let mut canvas = Canvas::new(45, 23, base);

    let whole_win = find_win_line(&macros);

    for m in 0..9 {
        let br = m / 3;
        let bc = m % 3;
        let x0 = bc * 16;
        let y0 = br * 8;
        canvas.draw_box(x0, y0, box_tpl, base);

        let ms = macros[m];
        let in_whole = whole_win.is_some_and(|wl| wl.contains(&m));
        let is_active = !u.is_over() && ms == 0 && (active < 0 || active as usize == m);

        // Layer 1: chunk background fills & active outer frame (matches `src/ui/tui.py`)
        if in_whole {
            let st = Style::default()
                .bg(pal.win_line_bg)
                .fg(pal.ok)
                .add_modifier(Modifier::BOLD);
            for dy in 0..7 {
                for dx in 0..13 {
                    canvas.patch_style(x0 + dx, y0 + dy, st);
                }
            }
        } else if ms != 0 && !app.revealed_macros[m] {
            let fill = match ms {
                1 => pal.win_fill_x,
                2 => pal.win_fill_o,
                _ => pal.win_fill_draw,
            };
            let st = Style::default().bg(fill);
            for dy in 0..7 {
                for dx in 0..13 {
                    canvas.patch_style(x0 + dx, y0 + dy, st);
                }
            }
        } else if is_active {
            let frame_st = Style::default()
                .fg(pal.border_active)
                .add_modifier(Modifier::BOLD);
            for dx in 0..13 {
                canvas.patch_style(x0 + dx, y0, frame_st);
                canvas.patch_style(x0 + dx, y0 + 6, frame_st);
            }
            for dy in 1..6 {
                canvas.patch_style(x0, y0 + dy, frame_st);
                canvas.patch_style(x0 + 12, y0 + dy, frame_st);
            }
        }

        // Layer 1b: subtle B1-B9 micro-board badge & seal indicator on top border
        let tag = match ms {
            1 => format!("B{}:X", m + 1),
            2 => format!("B{}:O", m + 1),
            3 => format!("B{}:D", m + 1),
            _ => format!("B{}", m + 1),
        };
        let tag_style = match ms {
            1 => Style::default()
                .fg(pal.x_color)
                .add_modifier(Modifier::BOLD),
            2 => Style::default()
                .fg(pal.o_color)
                .add_modifier(Modifier::BOLD),
            3 => Style::default().fg(pal.muted),
            _ if is_active => Style::default().fg(pal.accent).add_modifier(Modifier::BOLD),
            _ => Style::default().fg(pal.muted),
        };
        for (k, ch) in tag.chars().enumerate() {
            canvas.set_char(x0 + 1 + k, y0, ch);
            canvas.patch_style(x0 + 1 + k, y0, tag_style);
        }

        // Layer 2..5: cells inside this 3x3 micro-board
        for ir in 0..3 {
            for ic in 0..3 {
                let i = ir * 3 + ic;
                let mv = MovePos::Ultimate(m, i);
                let r = br * 3 + ir;
                let c = bc * 3 + ic;
                let x = x0 + 1 + 4 * ic;
                let y = y0 + 1 + 2 * ir;
                let mark = cells[m * 9 + i];
                style_cell(&mut canvas, x, y, mv, (r, c), mark, false, app, pal);
            }
        }
    }

    canvas.to_lines()
}

#[allow(clippy::too_many_arguments)]
fn style_cell(
    canvas: &mut Canvas,
    x: usize,
    y: usize,
    mv: MovePos,
    rc: (usize, usize),
    mark: i32,
    in_win_cell: bool,
    app: &AppState,
    pal: Palette,
) {
    let is_cur = app.cursor_rc == rc;
    let is_last = app.current_entry().last_move == Some(mv);
    let is_hl = app.highlight_move == Some(mv);
    let legal = app.current_snapshot().is_legal(mv);

    // Piece glyph (never clutter empty cells with 1..5 suggestions by default)
    match mark {
        1 => {
            canvas.set_char(x + 1, y, 'X');
            canvas.patch_style(
                x + 1,
                y,
                Style::default()
                    .fg(pal.x_color)
                    .add_modifier(Modifier::BOLD),
            );
        }
        2 => {
            canvas.set_char(x + 1, y, 'O');
            canvas.patch_style(
                x + 1,
                y,
                Style::default()
                    .fg(pal.o_color)
                    .add_modifier(Modifier::BOLD),
            );
        }
        _ => {}
    }

    // Assistant selected move (1-9) -> teal background (`on #134E4A`)
    if is_hl {
        let st = Style::default().bg(pal.assist_bg);
        for dx in 0..3 {
            canvas.patch_style(x + dx, y, st);
        }
    }

    // Last move flash
    if is_last {
        canvas.patch_style(
            x + 1,
            y,
            Style::default().fg(pal.flash).add_modifier(Modifier::BOLD),
        );
    }

    // Winning cell highlight (Normal 3x3)
    if in_win_cell {
        let st = Style::default()
            .bg(pal.win_line_bg)
            .fg(pal.ok)
            .add_modifier(Modifier::BOLD);
        for dx in 0..3 {
            canvas.patch_style(x + dx, y, st);
        }
    }

    // Keyboard / mouse cursor (only on human turns, matching Textual UI)
    if is_cur && app.is_human_turn() {
        let cur_st = if legal {
            Style::default()
                .fg(pal.accent_ink)
                .bg(pal.accent)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().add_modifier(Modifier::REVERSED)
        };
        for dx in 0..3 {
            canvas.patch_style(x + dx, y, cur_st);
        }
    }
}
