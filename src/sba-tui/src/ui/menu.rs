// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! Endfield-styled Menu & live Settings screen.

use crate::state::{AppState, PlayMode};
use crate::theme::Palette;
use ratatui::layout::{Alignment, Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Paragraph, Wrap};
use ratatui::Frame;

pub const MENU_ITEMS: usize = 12;

pub fn draw_menu(frame: &mut Frame, area: Rect, app: &AppState, pal: Palette) {
    let outer = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(6),
            Constraint::Min(14),
            Constraint::Length(3),
        ])
        .margin(1)
        .split(area);

    // Top Endfield hero masthead
    let az_badge = match (&app.az_info, &app.az_error) {
        (Some(info), _) => Span::styled(
            format!("  NATIVE VULKAN NN · {}  ", info.short_label()),
            Style::default()
                .fg(pal.accent_ink)
                .bg(pal.accent)
                .add_modifier(Modifier::BOLD),
        ),
        (None, Some(err)) => Span::styled(
            format!("  AZ 離線（{err}）  "),
            Style::default().fg(pal.muted),
        ),
        (None, None) => Span::styled("  正在探測 sba_debug...  ", Style::default().fg(pal.muted)),
    };

    let hero = Paragraph::new(vec![
        Line::from(vec![
            Span::styled(
                "SBA · ULTIMATE TIC-TAC-TOE",
                Style::default().fg(pal.accent).add_modifier(Modifier::BOLD),
            ),
            Span::raw("   "),
            az_badge,
        ]),
        Line::from(Span::styled(
            "原生 Rust 終端介面（sba_engine 進程內直連 · sba_debug Vulkan 推論）",
            Style::default().fg(pal.muted),
        )),
    ])
    .block(
        Block::default()
            .borders(Borders::ALL)
            .border_style(Style::default().fg(pal.border_active))
            .style(Style::default().bg(pal.panel)),
    );
    frame.render_widget(hero, outer[0]);

    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(62), Constraint::Percentage(38)])
        .split(outer[1]);

    // Left: interactive menu rows
    let workers_str = if app.cfg.engine.multithreaded {
        if app.cfg.engine.workers <= 0 {
            String::from("開啟（自動偵測核心）")
        } else {
            format!("開啟（{} 核心）", app.cfg.engine.workers)
        }
    } else {
        String::from("關閉（單執行緒）")
    };

    let rows: Vec<(&str, String)> = vec![
        ("棋盤模式", app.board_kind.label().to_string()),
        ("對戰模式", app.play_mode.label().to_string()),
        (
            "玩家執子（PvC）",
            if app.play_mode == PlayMode::PvC {
                if app.human_is_x {
                    String::from("X（先手）")
                } else {
                    String::from("O（後手）")
                }
            } else {
                String::from("—")
            },
        ),
        ("X 方引擎", app.engine_name_for_side(0).to_string()),
        ("O 方引擎", app.engine_name_for_side(1).to_string()),
        (
            "MCTS / AZ 模擬數",
            format!("{}", app.cfg.session.mcts_budget),
        ),
        (
            "Minimax 深度",
            format!("d = {}", app.cfg.session.minimax_depth),
        ),
        ("C 樹根並行（config.toml）", workers_str),
        (
            "AI 助手即時分析",
            if app.assistant_enabled {
                format!("開啟（{} sims）", app.cfg.engine.assistant_sims)
            } else {
                String::from("關閉")
            },
        ),
        ("回退續行模式", app.rewind_mode.as_str().to_string()),
        ("介面主題", app.theme.as_str().to_string()),
        ("▶  開始對局", String::from("Enter")),
    ];

    let mut lines = Vec::with_capacity(rows.len() + 2);
    for (idx, (label, val)) in rows.iter().enumerate() {
        let selected = idx == app.menu_cursor;
        let is_start = idx == MENU_ITEMS - 1;
        let prefix = if selected { "▸ " } else { "  " };
        let line_style = if selected {
            Style::default()
                .fg(pal.accent_ink)
                .bg(pal.accent)
                .add_modifier(Modifier::BOLD)
        } else if is_start {
            Style::default().fg(pal.ok).add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(pal.ink)
        };
        let val_style = if selected {
            line_style
        } else {
            Style::default().fg(pal.muted)
        };
        lines.push(Line::from(vec![
            Span::styled(format!("{prefix}{label:<20}"), line_style),
            Span::styled(format!("  {val}"), val_style),
        ]));
    }

    let menu_widget = Paragraph::new(lines).block(
        Block::default()
            .title(" 選單與設定 · ↑/↓ 選擇 · ←/→ 調整 ")
            .borders(Borders::ALL)
            .border_style(Style::default().fg(pal.border))
            .style(Style::default().bg(pal.panel)),
    );
    frame.render_widget(menu_widget, cols[0]);

    // Right: key guide & config path
    let help_lines = vec![
        Line::from(Span::styled(
            "對局快捷鍵（對齊桌面版 D90–D93）",
            Style::default().fg(pal.accent).add_modifier(Modifier::BOLD),
        )),
        Line::raw(""),
        Line::from("  WASD / 方向鍵   移動訊號黃游標"),
        Line::from("  Space / Enter   在游標格落子"),
        Line::from("  滑鼠左鍵        直接點擊落子"),
        Line::from("  1 - 9           高亮並移至第 n 最佳步"),
        Line::from("  [ / ]           逐步前後瀏覽棋譜"),
        Line::from("  Home / End      跳至開局 / 最新步"),
        Line::from("  b               悔棋（回退一回合）"),
        Line::from("  p               暫停 / 繼續 CvC"),
        Line::from("  r               翻開 / 遮罩全部封存小盤"),
        Line::from("  t               切換 DARK / IKB / LIGHT"),
        Line::from("  Esc             返回主選單"),
        Line::raw(""),
        Line::from(Span::styled(
            format!("設定檔：{}", app.cfg_path.display()),
            Style::default().fg(pal.muted),
        )),
    ];
    let help_widget = Paragraph::new(help_lines).wrap(Wrap { trim: false }).block(
        Block::default()
            .title(" 操作說明 ")
            .borders(Borders::ALL)
            .border_style(Style::default().fg(pal.border))
            .style(Style::default().bg(pal.panel)),
    );
    frame.render_widget(help_widget, cols[1]);

    // Bottom status bar
    let status_style = if app.status_is_error {
        Style::default().fg(pal.danger)
    } else {
        Style::default().fg(pal.muted)
    };
    let footer = Paragraph::new(Line::from(vec![
        Span::styled(&app.status_line, status_style),
        Span::raw("   │   "),
        Span::styled(
            "S",
            Style::default().fg(pal.accent).add_modifier(Modifier::BOLD),
        ),
        Span::raw(" 儲存 config.toml   "),
        Span::styled(
            "Q",
            Style::default().fg(pal.accent).add_modifier(Modifier::BOLD),
        ),
        Span::raw(" 離開"),
    ]))
    .alignment(Alignment::Left)
    .block(
        Block::default()
            .borders(Borders::ALL)
            .border_style(Style::default().fg(pal.border))
            .style(Style::default().bg(pal.panel)),
    );
    frame.render_widget(footer, outer[2]);
}
