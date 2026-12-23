// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! Centered Menu & live Settings screen mirroring `src/ui/tui.py`'s
//! `MenuScreen`: title + subtitle, honest AlphaZero runtime line, radio
//! indicators, visual sliders, switches, dynamic visibility by `PlayMode`,
//! and prominent `[ 開始遊戲 ]` button.

use crate::state::{AppState, BoardKind, PlayMode};
use crate::theme::Palette;
use ratatui::layout::{Alignment, Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use ratatui::Frame;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MenuField {
    BoardKind,
    PlayMode,
    HumanSide,
    OpponentEngine,
    XEngine,
    OEngine,
    MctsBudget,
    MinimaxDepth,
    Workers,
    Assistant,
    CvcSpeed,
    CvcAuto,
    RewindMode,
    Theme,
    StartGame,
}

pub fn visible_fields(app: &AppState) -> Vec<MenuField> {
    let mut fields = vec![MenuField::BoardKind, MenuField::PlayMode];
    match app.play_mode {
        PlayMode::PvP => {}
        PlayMode::PvC => {
            fields.push(MenuField::HumanSide);
            fields.push(MenuField::OpponentEngine);
            fields.push(MenuField::MctsBudget);
            fields.push(MenuField::MinimaxDepth);
        }
        PlayMode::CvC => {
            fields.push(MenuField::XEngine);
            fields.push(MenuField::OEngine);
            fields.push(MenuField::MctsBudget);
            fields.push(MenuField::MinimaxDepth);
            fields.push(MenuField::CvcSpeed);
            fields.push(MenuField::CvcAuto);
        }
    }
    fields.push(MenuField::Workers);
    fields.push(MenuField::Assistant);
    fields.push(MenuField::RewindMode);
    fields.push(MenuField::Theme);
    fields.push(MenuField::StartGame);
    fields
}

/// Pad a label containing CJK wide characters to `target_cols` terminal cells.
fn pad_label(ptr: &str, label: &str, target_cols: usize) -> String {
    let w: usize = label
        .chars()
        .map(|c| if (c as u32) >= 0x1100 { 2 } else { 1 })
        .sum();
    let pad = target_cols.saturating_sub(w);
    format!("{ptr}{label}{}", " ".repeat(pad))
}

fn radio_line(options: &[(&str, bool)], pal: Palette) -> Vec<Span<'static>> {
    let mut out = Vec::new();
    for (idx, &(lbl, active)) in options.iter().enumerate() {
        if idx > 0 {
            out.push(Span::raw("   "));
        }
        if active {
            out.push(Span::styled(
                format!("(o) {lbl}"),
                Style::default().fg(pal.accent).add_modifier(Modifier::BOLD),
            ));
        } else {
            out.push(Span::styled(
                format!("( ) {lbl}"),
                Style::default().fg(pal.muted),
            ));
        }
    }
    out
}

fn slider_bar(frac: f64, width: usize) -> String {
    let pos = (frac.clamp(0.0, 1.0) * (width.saturating_sub(1)) as f64).round() as usize;
    let mut s = String::with_capacity(width);
    for i in 0..width {
        if i == pos {
            s.push('O');
        } else if i < pos {
            s.push('=');
        } else {
            s.push('-');
        }
    }
    s
}

pub fn draw_menu(frame: &mut Frame, area: Rect, app: &AppState, pal: Palette) {
    // Center a max-76-column column just like `tui.py` (`#menu-form { max-width: 72 }`)
    let target_w = area.width.min(76);
    let pad_x = area.width.saturating_sub(target_w) / 2;
    let centered = Rect::new(area.x + pad_x, area.y, target_w, area.height);

    let outer = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(4), // title + subtitle + NN runtime line
            Constraint::Min(14),   // settings form card
            Constraint::Length(2), // status + shortcut footer
        ])
        .split(centered);

    // Header
    let nn_line = match (&app.az_info, &app.az_error) {
        (Some(info), _) => Line::from(vec![
            Span::styled("AlphaZero 神經網路: ", Style::default().fg(pal.muted)),
            Span::styled(
                info.short_label(),
                Style::default().fg(pal.ok).add_modifier(Modifier::BOLD),
            ),
        ]),
        (None, Some(err)) => Line::from(Span::styled(
            format!("AlphaZero 離線 ({err})"),
            Style::default().fg(pal.muted),
        )),
        (None, None) => Line::from(Span::styled(
            "正在探測 sba_debug Vulkan 推論...",
            Style::default().fg(pal.muted),
        )),
    };
    let hero = Paragraph::new(vec![
        Line::from(Span::styled(
            "Ultimate Tic Tac Toe - Basically Awful (SBA)",
            Style::default().fg(pal.accent).add_modifier(Modifier::BOLD),
        )),
        Line::from(Span::styled(
            "終極井字棋 | 原生 Rust 終端介面",
            Style::default().fg(pal.muted),
        )),
        nn_line,
    ])
    .alignment(Alignment::Center);
    frame.render_widget(hero, outer[0]);

    // Centered settings card
    let fields = visible_fields(app);
    let cursor = app.menu_cursor.min(fields.len().saturating_sub(1));
    let mut lines: Vec<Line<'static>> = Vec::with_capacity(fields.len() + 2);

    for (idx, &field) in fields.iter().enumerate() {
        let selected = idx == cursor;
        let ptr = if selected { "> " } else { "  " };
        let label_st = if selected {
            Style::default()
                .fg(pal.accent_ink)
                .bg(pal.accent)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(pal.ink)
        };
        let mut row: Vec<Span<'static>> = Vec::new();

        match field {
            MenuField::StartGame => {
                lines.push(Line::raw(""));
                let btn_st = if selected {
                    Style::default()
                        .fg(pal.accent_ink)
                        .bg(pal.accent)
                        .add_modifier(Modifier::BOLD)
                } else {
                    Style::default().fg(pal.ok).add_modifier(Modifier::BOLD)
                };
                row.push(Span::styled("  [ 開始遊戲  Enter ]", btn_st));
            }
            MenuField::BoardKind => {
                row.push(Span::styled(pad_label(ptr, "遊戲類型", 14), label_st));
                row.push(Span::raw("  "));
                row.extend(radio_line(
                    &[
                        ("Normal 3x3", app.board_kind == BoardKind::Normal),
                        ("Ultimate 9x9", app.board_kind == BoardKind::Ultimate),
                    ],
                    pal,
                ));
            }
            MenuField::PlayMode => {
                row.push(Span::styled(pad_label(ptr, "模式", 14), label_st));
                row.push(Span::raw("  "));
                row.extend(radio_line(
                    &[
                        ("PvP", app.play_mode == PlayMode::PvP),
                        ("PvC", app.play_mode == PlayMode::PvC),
                        ("CvC", app.play_mode == PlayMode::CvC),
                    ],
                    pal,
                ));
            }
            MenuField::HumanSide => {
                row.push(Span::styled(pad_label(ptr, "先手", 14), label_st));
                row.push(Span::raw("  "));
                row.extend(radio_line(
                    &[
                        ("你先手 - X", app.human_is_x),
                        ("電腦先手 - O", !app.human_is_x),
                    ],
                    pal,
                ));
            }
            MenuField::OpponentEngine => {
                let (lbl, side) = if app.human_is_x {
                    ("電腦 (O) 引擎", 1u8)
                } else {
                    ("電腦 (X) 引擎", 0u8)
                };
                row.push(Span::styled(format!("{ptr}{lbl:<14}"), label_st));
                row.push(Span::styled(
                    format!("  < {} >", app.engine_name_for_side(side)),
                    Style::default().fg(pal.ink),
                ));
            }
            MenuField::XEngine => {
                row.push(Span::styled(pad_label(ptr, "玩家 X 引擎", 14), label_st));
                row.push(Span::styled(
                    format!("  < {} >", app.engine_name_for_side(0)),
                    Style::default()
                        .fg(pal.x_color)
                        .add_modifier(Modifier::BOLD),
                ));
            }
            MenuField::OEngine => {
                row.push(Span::styled(pad_label(ptr, "玩家 O 引擎", 14), label_st));
                row.push(Span::styled(
                    format!("  < {} >", app.engine_name_for_side(1)),
                    Style::default()
                        .fg(pal.o_color)
                        .add_modifier(Modifier::BOLD),
                ));
            }
            MenuField::MctsBudget => {
                let frac = (app.cfg.session.mcts_budget as f64 - 100.0) / 6300.0;
                row.push(Span::styled(pad_label(ptr, "MCTS 強度", 14), label_st));
                row.push(Span::styled(
                    format!(
                        "  [{}] {:>4}",
                        slider_bar(frac, 18),
                        app.cfg.session.mcts_budget
                    ),
                    Style::default().fg(pal.ink),
                ));
            }
            MenuField::MinimaxDepth => {
                let frac = (app.cfg.session.minimax_depth as f64 - 1.0) / 7.0;
                row.push(Span::styled(pad_label(ptr, "Minimax 深度", 14), label_st));
                row.push(Span::styled(
                    format!(
                        "  [{}] d={}",
                        slider_bar(frac, 18),
                        app.cfg.session.minimax_depth
                    ),
                    Style::default().fg(pal.ink),
                ));
            }
            MenuField::CvcSpeed => {
                let ms = app.cvc_delay_ms.clamp(100, 1000);
                let frac = (ms as f64 - 100.0) / 900.0;
                row.push(Span::styled(pad_label(ptr, "電腦對戰速度", 14), label_st));
                row.push(Span::styled(
                    format!("  [{}] {:.1}s", slider_bar(frac, 18), ms as f64 / 1000.0),
                    Style::default().fg(pal.ink),
                ));
            }
            MenuField::CvcAuto => {
                row.push(Span::styled(pad_label(ptr, "自動進行", 14), label_st));
                let st = if app.cvc_auto {
                    Style::default().fg(pal.ok).add_modifier(Modifier::BOLD)
                } else {
                    Style::default().fg(pal.muted)
                };
                row.push(Span::styled(
                    if app.cvc_auto {
                        "  [ ON ]"
                    } else {
                        "  [ OFF ]"
                    },
                    st,
                ));
            }
            MenuField::Workers => {
                let txt = if app.cfg.engine.multithreaded {
                    if app.cfg.engine.workers <= 0 {
                        String::from("  開啟 (自動)")
                    } else {
                        format!("  開啟 ({} 核)", app.cfg.engine.workers)
                    }
                } else {
                    String::from("  關閉 (單執行緒)")
                };
                row.push(Span::styled(pad_label(ptr, "C 樹根並行", 14), label_st));
                row.push(Span::styled(txt, Style::default().fg(pal.ink)));
            }
            MenuField::Assistant => {
                row.push(Span::styled(pad_label(ptr, "AI 助手", 14), label_st));
                let st = if app.assistant_enabled {
                    Style::default().fg(pal.ok).add_modifier(Modifier::BOLD)
                } else {
                    Style::default().fg(pal.muted)
                };
                let val = if app.assistant_enabled {
                    format!("  [ ON ] ({} sims)", app.cfg.engine.assistant_sims)
                } else {
                    String::from("  [ OFF ] (對局時可點擊開啟)")
                };
                row.push(Span::styled(val, st));
            }
            MenuField::RewindMode => {
                row.push(Span::styled(pad_label(ptr, "回退續行", 14), label_st));
                row.push(Span::styled(
                    format!("  {}", app.rewind_mode.as_str()),
                    Style::default().fg(pal.ink),
                ));
            }
            MenuField::Theme => {
                row.push(Span::styled(pad_label(ptr, "介面主題", 14), label_st));
                row.push(Span::styled(
                    format!("  {}", app.theme.as_str()),
                    Style::default().fg(pal.ink),
                ));
            }
        }
        lines.push(Line::from(row));
    }

    let form = Paragraph::new(lines).block(pal.panel_block(" 遊戲設定 ", false));
    frame.render_widget(form, outer[1]);

    let status_st = if app.status_is_error {
        Style::default().fg(pal.danger)
    } else {
        Style::default().fg(pal.muted)
    };
    let footer = Paragraph::new(vec![
        Line::from(Span::styled(&app.status_line, status_st)),
        Line::from(Span::styled(
            "W/S 選擇 | A/D 調整 | Enter 開始 | Shift+S 儲存 config.toml | Q 離開",
            Style::default().fg(pal.muted),
        )),
    ])
    .alignment(Alignment::Center);
    frame.render_widget(footer, outer[2]);
}
