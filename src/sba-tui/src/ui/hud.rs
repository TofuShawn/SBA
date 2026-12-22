// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! Header bar, right-side telemetry HUD (win-rate sparkline, AI Assistant top
//! moves, move history), and bottom shortcut legend.

use crate::state::AppState;
use crate::theme::Palette;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Paragraph, Sparkline};
use ratatui::Frame;

pub fn draw_header(frame: &mut Frame, area: Rect, app: &AppState, pal: Palette) {
    let snap = app.current_snapshot();
    let turn_span = if snap.is_over() {
        let txt = match snap.result_code() {
            1 => " 終局：X 勝 ",
            2 => " 終局：O 勝 ",
            _ => " 終局：和局 ",
        };
        Span::styled(
            txt,
            Style::default()
                .fg(pal.accent_ink)
                .bg(pal.accent)
                .add_modifier(Modifier::BOLD),
        )
    } else {
        let side = snap.current_side();
        let col = if side == 0 { pal.x_color } else { pal.o_color };
        let think = if app.ai_thinking {
            "（思考中...）"
        } else {
            ""
        };
        Span::styled(
            format!(
                " 輪到 {} · {} {think}",
                snap.current_char(),
                app.engine_name_for_side(side)
            ),
            Style::default().fg(col).add_modifier(Modifier::BOLD),
        )
    };

    let mut spans = vec![
        Span::styled(
            "SBA ",
            Style::default().fg(pal.accent).add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!("{} · {} ", app.board_kind.label(), app.play_mode.label()),
            Style::default().fg(pal.muted),
        ),
        Span::raw("│ "),
        turn_span,
    ];
    if !app.last_move_note.is_empty() {
        spans.push(Span::raw("  │  "));
        spans.push(Span::styled(
            app.last_move_note.clone(),
            Style::default().fg(pal.muted),
        ));
    }

    let hdr = Paragraph::new(Line::from(spans)).block(
        Block::default()
            .borders(Borders::ALL)
            .border_style(Style::default().fg(pal.border))
            .style(Style::default().bg(pal.panel)),
    );
    frame.render_widget(hdr, area);
}

pub fn draw_sidebar(frame: &mut Frame, area: Rect, app: &AppState, pal: Palette) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(6),
            Constraint::Length(10),
            Constraint::Min(6),
        ])
        .split(area);

    // 1. Win-rate gauge & sparkline
    let (xr, dr, or) = app.analysis.rates;
    let rate_title = format!(" 勝率曲線 · X {xr:.0}% / D {dr:.0}% / O {or:.0}% ");
    let spark_data: Vec<u64> = app
        .history
        .iter()
        .take(app.step_idx + 1)
        .filter_map(|e| e.x_win_pct.map(|p| p.clamp(0.0, 100.0).round() as u64))
        .collect();
    let spark = Sparkline::default()
        .block(
            Block::default()
                .title(rate_title)
                .borders(Borders::ALL)
                .border_style(Style::default().fg(pal.border))
                .style(Style::default().bg(pal.panel)),
        )
        .data(spark_data)
        .max(100)
        .style(Style::default().fg(pal.accent));
    frame.render_widget(spark, chunks[0]);

    // 2. AI Assistant Top Moves (1..5)
    let mut assist_lines = Vec::new();
    if !app.assistant_enabled {
        assist_lines.push(Line::from(Span::styled(
            "助手已關閉（按 A 開啟）",
            Style::default().fg(pal.muted),
        )));
    } else if app.analysis.loading && app.analysis.items.is_empty() {
        assist_lines.push(Line::from(Span::styled(
            "分析中...",
            Style::default().fg(pal.muted),
        )));
    } else if app.analysis.items.is_empty() {
        assist_lines.push(Line::from(Span::styled(
            "無推薦著法",
            Style::default().fg(pal.muted),
        )));
    } else {
        for (idx, it) in app.analysis.items.iter().take(7).enumerate() {
            let bar_n = ((it.pct / 100.0) * 8.0).round().clamp(0.0, 8.0) as usize;
            let bar: String = "█".repeat(bar_n) + &"░".repeat(8 - bar_n);
            let is_hl = app.highlight_move == Some(it.mv);
            let num_style = if is_hl {
                Style::default()
                    .fg(pal.accent_ink)
                    .bg(pal.accent)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(pal.accent).add_modifier(Modifier::BOLD)
            };
            assist_lines.push(Line::from(vec![
                Span::styled(format!("{} ", idx + 1), num_style),
                Span::styled(
                    format!("{:<9}", it.mv.label()),
                    Style::default().fg(pal.ink),
                ),
                Span::styled(
                    format!("{bar} {:>4.0}% ", it.pct),
                    Style::default().fg(pal.ok),
                ),
                Span::styled(it.reason.clone(), Style::default().fg(pal.muted)),
            ]));
        }
    }
    let assist = Paragraph::new(assist_lines).block(
        Block::default()
            .title(" AI 助手推薦（按 1-9 高亮） ")
            .borders(Borders::ALL)
            .border_style(Style::default().fg(pal.border))
            .style(Style::default().bg(pal.panel)),
    );
    frame.render_widget(assist, chunks[1]);

    // 3. Move history list (last visible rows)
    let avail = chunks[2].height.saturating_sub(2) as usize;
    let total = app.history.len();
    let start = if total > avail {
        let half = avail / 2;
        app.step_idx.saturating_sub(half).min(total - avail)
    } else {
        0
    };
    let mut hist_lines = Vec::new();
    for i in start..total.min(start + avail) {
        let e = &app.history[i];
        let mv_str = e
            .last_move
            .map(|m| m.label())
            .unwrap_or_else(|| String::from("開局"));
        let is_cur = i == app.step_idx;
        let style = if is_cur {
            Style::default()
                .fg(pal.accent_ink)
                .bg(pal.accent)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(pal.muted)
        };
        hist_lines.push(Line::from(Span::styled(
            format!("{:>2}. {:<10} {}", i, mv_str, e.mover_tag),
            style,
        )));
    }
    let hist = Paragraph::new(hist_lines).block(
        Block::default()
            .title(format!(
                " 棋譜（{}/{} · {}） ",
                app.step_idx,
                total.saturating_sub(1),
                app.rewind_mode.as_str()
            ))
            .borders(Borders::ALL)
            .border_style(Style::default().fg(pal.border))
            .style(Style::default().bg(pal.panel)),
    );
    frame.render_widget(hist, chunks[2]);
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
            "WASD/方向鍵 移動 │ Space 落子 │ 1-9 提示 │ [/] 棋譜 │ B 悔棋 │ R 翻開遮罩 │ P 暫停 │ N 新局 │ Esc 選單 │ Q 離開",
            Style::default().fg(pal.muted),
        )),
    ];
    frame.render_widget(
        Paragraph::new(lines).style(Style::default().bg(pal.bg)),
        area,
    );
}
