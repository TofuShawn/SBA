// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! Topbar with clickable buttons, board control bar (`[悔棋] [暫停] [前進] 0/0`),
//! colored status / victory banner, and the 4 stacked right-side cards:
//! Game Info, Best Moves (collapsed by default, click to toggle), History, and
//! CvC Controls (only visible in CvC mode).

use crate::i18n::tr;
use crate::state::{AppState, BoardKind, GameSnapshot, MovePos, PlayMode};
use crate::theme::{use_unicode_box, Palette};
use ratatui::layout::{Alignment, Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Borders, Clear, Paragraph};
use ratatui::Frame;

pub struct TopbarHitboxes {
    pub btn_new: Rect,
    pub btn_again: Option<Rect>,
    pub btn_theme: Rect,
    pub btn_help: Rect,
    pub btn_menu: Rect,
}

pub struct CtrlbarHitboxes {
    pub btn_revert: Rect,
    pub btn_pause: Option<Rect>,
    pub btn_forward: Rect,
}

pub struct SidebarHitboxes {
    pub assistant_toggle: Rect,
    pub assist_rows: Vec<(Rect, MovePos)>,
    pub history_area: Rect,
    pub history_rows: Vec<(Rect, usize)>,
    pub cvc_speed_minus: Option<Rect>,
    pub cvc_speed_plus: Option<Rect>,
}

fn display_width(s: &str) -> u16 {
    s.chars()
        .map(|c| if (c as u32) >= 0x1100 { 2 } else { 1 })
        .sum()
}

pub fn draw_header(frame: &mut Frame, area: Rect, app: &AppState, pal: Palette) -> TopbarHitboxes {
    let block = pal.plain_block(false);
    let inner = block.inner(area);
    frame.render_widget(block, area);

    let show_again = app.current_snapshot().is_over();
    let lbl_new = format!(" [{}] ", tr(app.lang, "game.btn_new"));
    let lbl_again = format!(" [{}] ", tr(app.lang, "game.btn_again"));
    let lbl_theme = format!(" [{}] ", tr(app.lang, "game.btn_theme"));
    let lbl_help = String::from(" [?] ");
    let lbl_menu = format!(" [{}] ", tr(app.lang, "game.btn_menu"));

    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Min(14),
            Constraint::Length(display_width(&lbl_new)),
            Constraint::Length(if show_again {
                display_width(&lbl_again)
            } else {
                0
            }),
            Constraint::Length(display_width(&lbl_theme)),
            Constraint::Length(display_width(&lbl_help)),
            Constraint::Length(display_width(&lbl_menu)),
        ])
        .split(inner);

    let title = match app.board_kind {
        BoardKind::Ultimate => tr(app.lang, "app.title_ultimate"),
        BoardKind::Normal => tr(app.lang, "app.title_normal"),
    };
    frame.render_widget(
        Paragraph::new(Span::styled(
            title,
            Style::default().fg(pal.ink).add_modifier(Modifier::BOLD),
        )),
        cols[0],
    );

    let btn_style = Style::default()
        .fg(pal.ink)
        .bg(pal.panel)
        .add_modifier(Modifier::BOLD);
    let btn_accent = Style::default()
        .fg(pal.accent_ink)
        .bg(pal.accent)
        .add_modifier(Modifier::BOLD);

    frame.render_widget(Paragraph::new(Span::styled(lbl_new, btn_style)), cols[1]);
    let btn_again = if show_again {
        frame.render_widget(Paragraph::new(Span::styled(lbl_again, btn_accent)), cols[2]);
        Some(cols[2])
    } else {
        None
    };
    frame.render_widget(Paragraph::new(Span::styled(lbl_theme, btn_style)), cols[3]);
    frame.render_widget(Paragraph::new(Span::styled(lbl_help, btn_style)), cols[4]);
    frame.render_widget(Paragraph::new(Span::styled(lbl_menu, btn_style)), cols[5]);

    TopbarHitboxes {
        btn_new: cols[1],
        btn_again,
        btn_theme: cols[3],
        btn_help: cols[4],
        btn_menu: cols[5],
    }
}

pub fn draw_ctrlbar(
    frame: &mut Frame,
    area: Rect,
    app: &AppState,
    pal: Palette,
) -> CtrlbarHitboxes {
    let show_pause =
        app.play_mode == PlayMode::CvC || (app.play_mode == PlayMode::PvC && app.history_paused);
    let paused = app.cvc_paused || app.history_paused;
    let lbl_revert = format!("[{}]", tr(app.lang, "game.btn_revert"));
    let lbl_pause = if paused {
        format!("[{}]", tr(app.lang, "game.btn_resume"))
    } else {
        format!("[{}]", tr(app.lang, "game.btn_pause"))
    };
    let lbl_forward = format!("[{}]", tr(app.lang, "game.btn_forward"));

    let pause_w = if show_pause {
        display_width(&lbl_pause) + 2
    } else {
        0
    };
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Length(display_width(&lbl_revert) + 2),
            Constraint::Length(pause_w),
            Constraint::Length(display_width(&lbl_forward) + 2),
            Constraint::Min(10),
        ])
        .split(area);

    let btn_st = Style::default().fg(pal.ink).add_modifier(Modifier::BOLD);
    frame.render_widget(Paragraph::new(Span::styled(lbl_revert, btn_st)), cols[0]);

    let btn_pause = if show_pause {
        let st = if paused {
            Style::default().fg(pal.accent).add_modifier(Modifier::BOLD)
        } else {
            btn_st
        };
        frame.render_widget(Paragraph::new(Span::styled(lbl_pause, st)), cols[1]);
        Some(cols[1])
    } else {
        None
    };

    frame.render_widget(Paragraph::new(Span::styled(lbl_forward, btn_st)), cols[2]);

    let step_txt = format!(
        " {} / {}",
        app.step_idx,
        app.history.len().saturating_sub(1)
    );
    frame.render_widget(
        Paragraph::new(Span::styled(step_txt, Style::default().fg(pal.muted))),
        cols[3],
    );

    CtrlbarHitboxes {
        btn_revert: cols[0],
        btn_pause,
        btn_forward: cols[2],
    }
}

pub fn draw_status_line(frame: &mut Frame, area: Rect, app: &AppState, pal: Palette) {
    let snap = app.current_snapshot();
    let res = snap.result_code();
    if res != 0 && area.height >= 3 {
        let (badge, headline, col) = match res {
            1 => (" ★ X ★ ", tr(app.lang, "game.win_x"), pal.x_color),
            2 => (" ★ O ★ ", tr(app.lang, "game.win_o"), pal.o_color),
            _ => ("  ===  ", tr(app.lang, "game.draw"), pal.accent),
        };
        let mut meta = format!(
            "  {} {}/{}",
            tr(app.lang, "game.step"),
            app.step_idx,
            app.history.len().saturating_sub(1)
        );
        if let crate::state::GameSnapshot::Ultimate(u) = snap {
            let (_, macros, _, _) = u.to_c_parts();
            let mx = macros.iter().filter(|&&m| m == 1).count();
            let mo = macros.iter().filter(|&&m| m == 2).count();
            let md = macros.iter().filter(|&&m| m == 3).count();
            meta.push_str(&format!("  |  X:{mx} O:{mo} D:{md}"));
        }
        let block = Block::default()
            .borders(Borders::ALL)
            .border_type(if use_unicode_box() {
                BorderType::Double
            } else {
                BorderType::Plain
            })
            .border_style(Style::default().fg(col).add_modifier(Modifier::BOLD))
            .style(Style::default().bg(pal.panel));
        let inner = block.inner(area);
        frame.render_widget(block, area);
        let line = Line::from(vec![
            Span::styled(
                badge,
                Style::default()
                    .fg(pal.accent_ink)
                    .bg(col)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!("  {headline}  "),
                Style::default().fg(col).add_modifier(Modifier::BOLD),
            ),
            Span::styled(meta, Style::default().fg(pal.muted)),
        ]);
        frame.render_widget(
            Paragraph::new(line)
                .alignment(Alignment::Center)
                .style(Style::default().bg(pal.panel)),
            inner,
        );
        return;
    }

    let mut spans: Vec<Span<'static>> = Vec::new();
    match res {
        1 => {
            spans.push(Span::styled(
                " X ",
                Style::default()
                    .fg(pal.accent_ink)
                    .bg(pal.x_color)
                    .add_modifier(Modifier::BOLD),
            ));
            spans.push(Span::styled(
                format!(" {}", tr(app.lang, "game.win_x")),
                Style::default()
                    .fg(pal.x_color)
                    .add_modifier(Modifier::BOLD),
            ));
        }
        2 => {
            spans.push(Span::styled(
                " O ",
                Style::default()
                    .fg(pal.accent_ink)
                    .bg(pal.o_color)
                    .add_modifier(Modifier::BOLD),
            ));
            spans.push(Span::styled(
                format!(" {}", tr(app.lang, "game.win_o")),
                Style::default()
                    .fg(pal.o_color)
                    .add_modifier(Modifier::BOLD),
            ));
        }
        3 => {
            spans.push(Span::styled(
                format!(" - {}", tr(app.lang, "game.draw")),
                Style::default().fg(pal.ink).add_modifier(Modifier::BOLD),
            ));
        }
        _ => {
            let side = snap.current_side();
            let side_col = if side == 0 { pal.x_color } else { pal.o_color };
            spans.push(Span::styled(
                format!(" {} ", snap.current_char()),
                Style::default()
                    .fg(pal.accent_ink)
                    .bg(side_col)
                    .add_modifier(Modifier::BOLD),
            ));
            if app.is_human_turn() {
                spans.push(Span::styled(
                    format!(
                        " {} {} | {}",
                        tr(app.lang, "game.player"),
                        snap.current_char(),
                        tr(app.lang, "game.your_turn")
                    ),
                    Style::default().fg(pal.ink).add_modifier(Modifier::BOLD),
                ));
                if !app.last_move_note.is_empty() {
                    spans.push(Span::styled(
                        format!(" | {}", app.last_move_note),
                        Style::default().fg(pal.muted),
                    ));
                }
            } else {
                let kind = app.engine_name_for_side(side);
                let think = if app.ai_thinking {
                    tr(app.lang, "game.thinking")
                } else {
                    tr(app.lang, "game.ai_turn")
                };
                spans.push(Span::styled(
                    format!(" {} ({kind}) | {think}", tr(app.lang, "game.computer")),
                    Style::default().fg(pal.ink).add_modifier(Modifier::BOLD),
                ));
            }
            spans.push(Span::styled(
                format!(
                    " | {} {}/{}",
                    tr(app.lang, "game.step"),
                    app.step_idx,
                    app.history.len().saturating_sub(1)
                ),
                Style::default().fg(pal.muted),
            ));
            if let crate::state::GameSnapshot::Ultimate(u) = snap {
                let active = u.active();
                if active >= 0 {
                    spans.push(Span::styled(
                        format!(" | B{}", active + 1),
                        Style::default().fg(pal.accent).add_modifier(Modifier::BOLD),
                    ));
                }
            }
            if app.play_mode == PlayMode::CvC && app.cvc_paused {
                spans.push(Span::styled(
                    format!(" | {}", tr(app.lang, "game.paused")),
                    Style::default().fg(pal.accent).add_modifier(Modifier::BOLD),
                ));
            }
        }
    }
    frame.render_widget(Paragraph::new(Line::from(spans)), area);
}

fn bar_str(frac: f64, width: usize) -> (String, String) {
    let n = (frac.clamp(0.0, 1.0) * width as f64).round() as usize;
    if use_unicode_box() {
        ("█".repeat(n), "░".repeat(width - n))
    } else {
        ("#".repeat(n), ".".repeat(width - n))
    }
}

fn winrate_sparkline(app: &AppState, max_pts: usize) -> Option<String> {
    if !use_unicode_box() {
        return None;
    }
    const BLOCKS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
    let vals: Vec<f64> = app.history.iter().filter_map(|e| e.x_win_pct).collect();
    if vals.len() < 2 {
        return None;
    }
    let slice = if vals.len() > max_pts {
        &vals[vals.len() - max_pts..]
    } else {
        &vals
    };
    let s: String = slice
        .iter()
        .map(|&pct| {
            let idx = ((pct.clamp(0.0, 100.0) / 100.0) * 7.0).round() as usize;
            BLOCKS[idx.min(7)]
        })
        .collect();
    Some(s)
}

pub fn draw_sidebar(
    frame: &mut Frame,
    area: Rect,
    app: &AppState,
    pal: Palette,
) -> SidebarHitboxes {
    let is_cvc = app.play_mode == PlayMode::CvC;
    let is_ult = matches!(app.current_snapshot(), GameSnapshot::Ultimate(_));
    let info_h = if is_ult { 7 } else { 6 };
    let assist_h = if app.assistant_enabled { 11 } else { 3 };
    let cvc_h = if is_cvc { 3 } else { 0 };

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(info_h),   // 0: Game Info card
            Constraint::Length(assist_h), // 1: Best Moves card (collapsed when off)
            Constraint::Min(5),           // 2: History card
            Constraint::Length(cvc_h),    // 3: CvC Controls (only in CvC)
        ])
        .split(area);

    // ---- Card 1: Game Info ----------------------------------------------
    let info_block = pal.panel_block(tr(app.lang, "game.info_title"), false);
    let info_inner = info_block.inner(chunks[0]);
    frame.render_widget(info_block, chunks[0]);

    let mode_tag = match app.play_mode {
        PlayMode::PvP => "PvP",
        PlayMode::PvC => "PvC",
        PlayMode::CvC => "CvC",
    };
    let meta = if app.play_mode == PlayMode::PvP {
        format!("{} | {mode_tag}", app.board_kind.label())
    } else {
        format!(
            "{} | {mode_tag} | MCTS {} | {} {}",
            app.board_kind.label(),
            app.cfg.session.mcts_budget,
            tr(app.lang, "game.depth"),
            app.cfg.session.minimax_depth
        )
    };
    let sw_lbl = if app.assistant_enabled {
        "[ ON  ]"
    } else {
        "[ OFF ]"
    };
    let sw_st = if app.assistant_enabled {
        Style::default().fg(pal.ok).add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(pal.muted)
    };
    let mut info_lines = vec![
        Line::from(Span::styled(meta, Style::default().fg(pal.muted))),
        Line::from(vec![
            Span::styled(
                "X ",
                Style::default()
                    .fg(pal.x_color)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(app.side_label_for(0), Style::default().fg(pal.ink)),
        ]),
        Line::from(vec![
            Span::styled(
                "O ",
                Style::default()
                    .fg(pal.o_color)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(app.side_label_for(1), Style::default().fg(pal.ink)),
        ]),
    ];
    if let GameSnapshot::Ultimate(u) = app.current_snapshot() {
        let (_, macros, _, _) = u.to_c_parts();
        let (mut mx, mut mo, mut md) = (0u8, 0u8, 0u8);
        for m in macros {
            match m {
                1 => mx += 1,
                2 => mo += 1,
                3 => md += 1,
                _ => {}
            }
        }
        info_lines.push(Line::from(vec![
            Span::styled(
                format!("{}  ", tr(app.lang, "game.macro_score")),
                Style::default().fg(pal.muted),
            ),
            Span::styled(
                format!("X:{mx}"),
                Style::default()
                    .fg(pal.x_color)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::raw("  "),
            Span::styled(
                format!("O:{mo}"),
                Style::default()
                    .fg(pal.o_color)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(format!("  D:{md}"), Style::default().fg(pal.muted)),
        ]));
    }
    info_lines.push(Line::from(vec![
        Span::styled(
            format!("{}  ", tr(app.lang, "menu.assistant")),
            Style::default().fg(pal.muted),
        ),
        Span::styled(sw_lbl, sw_st),
        Span::styled(
            format!("  {}", tr(app.lang, "game.click_tab")),
            Style::default().fg(pal.muted),
        ),
    ]));
    frame.render_widget(Paragraph::new(info_lines), info_inner);
    let assistant_toggle = Rect::new(
        info_inner.x,
        info_inner.y + info_inner.height.saturating_sub(1),
        info_inner.width,
        1,
    );

    // ---- Card 2: Best Moves (collapsed by default) ----------------------
    let mut assist_rows: Vec<(Rect, MovePos)> = Vec::new();
    let assist_title = if app.assistant_enabled {
        tr(app.lang, "game.best_title")
    } else {
        tr(app.lang, "game.best_hidden")
    };
    let assist_block = pal.panel_block(assist_title, false);
    let assist_inner = assist_block.inner(chunks[1]);
    frame.render_widget(assist_block, chunks[1]);

    if !app.assistant_enabled {
        frame.render_widget(
            Paragraph::new(Span::styled(
                tr(app.lang, "game.best_hidden_hint"),
                Style::default().fg(pal.muted),
            )),
            assist_inner,
        );
    } else if app.analysis.loading && app.analysis.items.is_empty() {
        frame.render_widget(
            Paragraph::new(Span::styled(
                tr(app.lang, "game.analyzing"),
                Style::default().fg(pal.muted),
            )),
            assist_inner,
        );
    } else {
        let (xr, dr, or) = app.analysis.rates;
        let tot = xr + dr + or;
        let (xf, df, of) = if tot > 0.0 {
            (xr / tot, dr / tot, or / tot)
        } else {
            (0.5, 0.0, 0.5)
        };
        let (xb, xe) = bar_str(xf, 6);
        let (ob, oe) = bar_str(of, 6);
        let mut rate_spans = vec![
            Span::styled(
                "X ",
                Style::default()
                    .fg(pal.x_color)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(xb, Style::default().fg(pal.x_color)),
            Span::styled(xe, Style::default().fg(pal.border)),
            Span::styled(
                format!(" {:>3.0}% ", xf * 100.0),
                Style::default().fg(pal.ink),
            ),
            Span::styled(
                "O ",
                Style::default()
                    .fg(pal.o_color)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(ob, Style::default().fg(pal.o_color)),
            Span::styled(oe, Style::default().fg(pal.border)),
            Span::styled(
                format!(" {:>3.0}%", of * 100.0),
                Style::default().fg(pal.ink),
            ),
        ];
        if df >= 0.005 {
            rate_spans.push(Span::styled(
                format!("  D {:>3.0}%", df * 100.0),
                Style::default().fg(pal.muted),
            ));
        }
        let mut lines = Vec::new();
        lines.push(Line::from(rate_spans));
        let spark_offset: u16 = if let Some(sp) = winrate_sparkline(app, 28) {
            lines.push(Line::from(vec![
                Span::styled(
                    format!("{} ", tr(app.lang, "game.trend")),
                    Style::default().fg(pal.muted),
                ),
                Span::styled(sp, Style::default().fg(pal.x_color)),
            ]));
            2
        } else {
            lines.push(Line::raw(""));
            2
        };

        if app.analysis.items.is_empty() {
            lines.push(Line::from(Span::styled(
                tr(app.lang, "game.no_moves"),
                Style::default().fg(pal.muted),
            )));
        } else {
            for (idx, it) in app.analysis.items.iter().take(5).enumerate() {
                let is_hl = app.highlight_move == Some(it.mv);
                let mark = if is_hl { ">" } else { " " };
                let num_st = if is_hl {
                    Style::default()
                        .fg(pal.accent_ink)
                        .bg(pal.accent)
                        .add_modifier(Modifier::BOLD)
                } else {
                    Style::default().fg(pal.accent).add_modifier(Modifier::BOLD)
                };
                let row_y = assist_inner.y + spark_offset + idx as u16;
                if row_y < assist_inner.y + assist_inner.height {
                    assist_rows.push((
                        Rect::new(assist_inner.x, row_y, assist_inner.width, 1),
                        it.mv,
                    ));
                }
                let reason_text = if let Some(v) = it.visits {
                    match app.lang {
                        crate::i18n::Lang::En => format!("AZ ({v} sims)"),
                        crate::i18n::Lang::ZhHans => format!("AZ（{v} 次模拟）"),
                        crate::i18n::Lang::ZhHant => format!("AZ（{v} 次模擬）"),
                    }
                } else {
                    it.reason.clone()
                };
                lines.push(Line::from(vec![
                    Span::styled(format!("{mark}{}", idx + 1), num_st),
                    Span::styled(
                        format!("  {:<10}", it.mv.label()),
                        Style::default().fg(pal.ink),
                    ),
                    Span::styled(format!("{:>3.0}%  ", it.pct), Style::default().fg(pal.ok)),
                    Span::styled(reason_text, Style::default().fg(pal.muted)),
                ]));
            }
        }
        frame.render_widget(Paragraph::new(lines), assist_inner);
    }

    // ---- Card 3: History ------------------------------------------------
    let hist_title = format!(
        " {} ({}/{} | {}) ",
        tr(app.lang, "game.history_title").trim(),
        app.step_idx,
        app.history.len().saturating_sub(1),
        app.rewind_mode.as_str()
    );
    let hist_block = pal.panel_block(hist_title, false);
    let hist_inner = hist_block.inner(chunks[2]);
    frame.render_widget(hist_block, chunks[2]);

    let avail = hist_inner.height as usize;
    let total = app.history.len();
    let start = if total > avail {
        let half = avail / 2;
        app.step_idx.saturating_sub(half).min(total - avail)
    } else {
        0
    };
    let mut hist_lines = Vec::new();
    let mut history_rows: Vec<(Rect, usize)> = Vec::new();
    for (row_idx, i) in (start..total.min(start + avail)).enumerate() {
        let row_y = hist_inner.y + row_idx as u16;
        if row_y < hist_inner.y + hist_inner.height {
            history_rows.push((Rect::new(hist_inner.x, row_y, hist_inner.width, 1), i));
        }
        let e = &app.history[i];
        let is_cur = i == app.step_idx;
        let mark = if is_cur { ">" } else { " " };
        if i == 0 {
            let st = if is_cur {
                Style::default()
                    .fg(pal.accent_ink)
                    .bg(pal.accent)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(pal.muted)
            };
            hist_lines.push(Line::from(Span::styled(
                format!(" 0{mark} - {}", tr(app.lang, "game.opening")),
                st,
            )));
        } else {
            let side_ch = if i % 2 == 1 { "X" } else { "O" };
            let side_col = if i % 2 == 1 { pal.x_color } else { pal.o_color };
            let mv_str = e.last_move.map(|m| m.label()).unwrap_or_default();
            if is_cur {
                hist_lines.push(Line::from(Span::styled(
                    format!("{i:>2}{mark} {side_ch} {mv_str}"),
                    Style::default()
                        .fg(pal.accent_ink)
                        .bg(pal.accent)
                        .add_modifier(Modifier::BOLD),
                )));
            } else {
                hist_lines.push(Line::from(vec![
                    Span::styled(
                        format!("{i:>2}  {side_ch} "),
                        Style::default().fg(pal.muted),
                    ),
                    Span::styled(
                        mv_str,
                        Style::default().fg(side_col).add_modifier(Modifier::BOLD),
                    ),
                ]));
            }
        }
    }
    frame.render_widget(Paragraph::new(hist_lines), hist_inner);

    // ---- Card 4: CvC Controls (only in CvC mode) ------------------------
    let (mut cvc_speed_minus, mut cvc_speed_plus) = (None, None);
    if is_cvc && chunks[3].height >= 3 {
        let cvc_block = pal.panel_block(tr(app.lang, "game.cvc_title"), false);
        let cvc_inner = cvc_block.inner(chunks[3]);
        frame.render_widget(cvc_block, chunks[3]);

        let speed_row = Rect::new(cvc_inner.x, cvc_inner.y, cvc_inner.width, 1);
        let speed_cols = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([
                Constraint::Length(8),
                Constraint::Length(4),
                Constraint::Min(10),
                Constraint::Length(4),
                Constraint::Length(6),
            ])
            .split(speed_row);

        frame.render_widget(
            Paragraph::new(Span::styled(
                format!("{} ", tr(app.lang, "game.speed")),
                Style::default().fg(pal.muted),
            )),
            speed_cols[0],
        );
        frame.render_widget(
            Paragraph::new(Span::styled(
                "[-]",
                Style::default().fg(pal.accent).add_modifier(Modifier::BOLD),
            )),
            speed_cols[1],
        );
        let ms = app.cvc_delay_ms.clamp(100, 1000);
        let (sf, se) = bar_str((ms as f64 - 100.0) / 900.0, 10);
        frame.render_widget(
            Paragraph::new(Line::from(vec![
                Span::styled(sf, Style::default().fg(pal.accent)),
                Span::styled(se, Style::default().fg(pal.border)),
            ])),
            speed_cols[2],
        );
        frame.render_widget(
            Paragraph::new(Span::styled(
                "[+]",
                Style::default().fg(pal.accent).add_modifier(Modifier::BOLD),
            )),
            speed_cols[3],
        );
        frame.render_widget(
            Paragraph::new(Span::styled(
                format!(" {:.1}s", ms as f64 / 1000.0),
                Style::default().fg(pal.ink),
            )),
            speed_cols[4],
        );
        cvc_speed_minus = Some(speed_cols[1]);
        cvc_speed_plus = Some(speed_cols[3]);
    }

    SidebarHitboxes {
        assistant_toggle,
        assist_rows,
        history_area: chunks[2],
        history_rows,
        cvc_speed_minus,
        cvc_speed_plus,
    }
}

pub fn draw_help_modal(frame: &mut Frame, area: Rect, pal: Palette) {
    let w = area.width.min(62);
    let h = area.height.min(17);
    let x = area.x + area.width.saturating_sub(w) / 2;
    let y = area.y + area.height.saturating_sub(h) / 2;
    let rect = Rect::new(x, y, w, h);
    frame.render_widget(Clear, rect);

    let rows = vec![
        ("WASD / 方向鍵", "移動棋盤游標"),
        ("Space / Enter / 滑鼠", "於游標或點擊位置落子"),
        ("1 – 5 / 點擊推薦步", "高亮並移動至 AI 助手推薦步"),
        ("Tab / Shift+A", "開啟或關閉 AI 助手分析"),
        ("[ / ] / Home / End", "步進回看棋譜（或直接點擊右側棋譜）"),
        ("B", "悔棋（退回上一回合）"),
        ("P", "CvC 暫停／繼續（PvC 恢復自動行棋）"),
        ("R", "切換顯示／隱藏已封存小棋盤內容"),
        ("T", "切換主題（DARK / IKB / LIGHT）"),
        ("N", "開新局"),
        ("Esc", "返回主選單（或關閉此視窗）"),
        ("? / Q", "顯示此快捷鍵說明 / 離開程式"),
    ];
    let mut lines: Vec<Line<'static>> = rows
        .into_iter()
        .map(|(k, v)| {
            Line::from(vec![
                Span::styled(
                    format!("  {k:<22}"),
                    Style::default().fg(pal.accent).add_modifier(Modifier::BOLD),
                ),
                Span::styled(v, Style::default().fg(pal.ink)),
            ])
        })
        .collect();
    lines.push(Line::raw(""));
    lines.push(
        Line::from(Span::styled(
            "按 ? 或 Esc 關閉",
            Style::default().fg(pal.muted),
        ))
        .alignment(Alignment::Center),
    );
    let modal = Paragraph::new(lines).block(pal.panel_block(" // 快捷鍵說明 ", true));
    frame.render_widget(modal, rect);
}

pub fn draw_footer(frame: &mut Frame, area: Rect, app: &AppState, pal: Palette) {
    let st_style = if app.status_is_error {
        Style::default().fg(pal.danger).add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(pal.ink)
    };
    let lines = vec![
        Line::from(Span::styled(app.status_line.clone(), st_style)),
        Line::from(Span::styled(
            tr(app.lang, "game.footer"),
            Style::default().fg(pal.muted),
        )),
    ];
    frame.render_widget(
        Paragraph::new(lines).style(Style::default().bg(pal.bg)),
        area,
    );
}
