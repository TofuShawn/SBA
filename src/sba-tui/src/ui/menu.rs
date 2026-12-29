// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! Centered Menu & live Settings screen mirroring `src/ui/tui.py`'s
//! `MenuScreen`: title + subtitle, honest AlphaZero runtime line, radio
//! indicators, visual sliders, switches, dynamic visibility by `PlayMode`,
//! and prominent `[ 開始遊戲 ]` button.

use crate::i18n::tr;
use crate::state::{AppState, BoardKind, MenuTab, PlayMode};
use crate::theme::{use_unicode_box, Palette};
use ratatui::layout::{Alignment, Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use ratatui::Frame;

pub const BUDGET_PRESETS: &[u32] = &[200, 400, 800, 1600, 3200, 6400, 10000, 20000, 30000];
pub const BUDGET_MIN: u32 = 200;
pub const BUDGET_MAX: u32 = 30000;
pub const DEPTH_MIN: i32 = 2;
pub const DEPTH_MAX: i32 = 12;

/// Map any MCTS budget (including custom typed values) onto `[0.0, 1.0]` using
/// the same piecewise preset scale as slider clicks so bar position and clicks agree.
pub fn budget_to_frac(budget: u32) -> f64 {
    let n = BUDGET_PRESETS.len();
    if budget <= BUDGET_PRESETS[0] {
        return 0.0;
    }
    if budget >= BUDGET_PRESETS[n - 1] {
        return 1.0;
    }
    for i in 0..n - 1 {
        let lo = BUDGET_PRESETS[i];
        let hi = BUDGET_PRESETS[i + 1];
        if budget <= hi {
            let t = (budget - lo) as f64 / (hi - lo) as f64;
            return (i as f64 + t) / (n - 1) as f64;
        }
    }
    1.0
}

pub fn frac_to_budget(frac: f64) -> u32 {
    let n = BUDGET_PRESETS.len();
    let idx = (frac.clamp(0.0, 1.0) * (n - 1) as f64).round() as usize;
    BUDGET_PRESETS[idx.min(n - 1)]
}

#[derive(Clone, Debug)]
pub enum MenuHitAction {
    SetTab(MenuTab),
    SetBoardKind(BoardKind),
    SetPlayMode(PlayMode),
    SetHumanSide(bool),
    AdjustField(MenuField, isize),
    SetSliderFrac(MenuField, f64),
    StartGame,
    SaveConfig,
}

#[derive(Clone, Debug, Default)]
pub struct MenuHitboxes {
    pub rows: Vec<(Rect, MenuField)>,
    pub actions: Vec<(Rect, MenuField, MenuHitAction)>,
}

fn display_width(s: &str) -> u16 {
    s.chars()
        .map(|c| if (c as u32) >= 0x1100 { 2 } else { 1 })
        .sum()
}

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
    AssistantSims,
    TreeReuse,
    OpeningBook,
    MicroTablebase,
    RolloutHeuristic,
    ProTimeMs,
    ExperimentalEngines,
    CvcSpeed,
    CvcAuto,
    RewindMode,
    Theme,
    Language,
    StartGame,
    SaveSettings,
}

fn engine_uses_minimax(name: &str) -> bool {
    matches!(name, "Minimax" | "Minimax Pro")
}

fn engine_uses_budget(name: &str) -> bool {
    !matches!(
        name,
        "Random" | "Basic" | "Minimax" | "Minimax Pro" | "Solver"
    )
}

pub fn visible_fields(app: &AppState) -> Vec<MenuField> {
    match app.menu_tab {
        MenuTab::Play => {
            let mut fields = vec![MenuField::BoardKind, MenuField::PlayMode];
            let is_ult = app.board_kind == BoardKind::Ultimate;
            match app.play_mode {
                PlayMode::PvP => {}
                PlayMode::PvC => {
                    let opponent = app.engine_name_for_side(app.opponent_side());
                    fields.push(MenuField::HumanSide);
                    fields.push(MenuField::OpponentEngine);
                    if engine_uses_budget(opponent) {
                        fields.push(MenuField::MctsBudget);
                    }
                    if is_ult && engine_uses_minimax(opponent) {
                        fields.push(MenuField::MinimaxDepth);
                    }
                }
                PlayMode::CvC => {
                    let x_eng = app.engine_name_for_side(0);
                    let o_eng = app.engine_name_for_side(1);
                    fields.push(MenuField::XEngine);
                    fields.push(MenuField::OEngine);
                    if engine_uses_budget(x_eng) || engine_uses_budget(o_eng) {
                        fields.push(MenuField::MctsBudget);
                    }
                    if is_ult && (engine_uses_minimax(x_eng) || engine_uses_minimax(o_eng)) {
                        fields.push(MenuField::MinimaxDepth);
                    }
                    fields.push(MenuField::CvcSpeed);
                    fields.push(MenuField::CvcAuto);
                }
            }
            fields.push(MenuField::StartGame);
            fields
        }
        MenuTab::Settings => vec![
            MenuField::Workers,
            MenuField::Assistant,
            MenuField::AssistantSims,
            MenuField::TreeReuse,
            MenuField::OpeningBook,
            MenuField::MicroTablebase,
            MenuField::RolloutHeuristic,
            MenuField::ProTimeMs,
            MenuField::ExperimentalEngines,
            MenuField::RewindMode,
            MenuField::Theme,
            MenuField::Language,
            MenuField::SaveSettings,
        ],
    }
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
    let unicode = use_unicode_box();
    let (on_glyph, off_glyph) = if unicode {
        ("●", "○")
    } else {
        ("(o)", "( )")
    };
    let mut out = Vec::new();
    for (idx, &(lbl, active)) in options.iter().enumerate() {
        if idx > 0 {
            out.push(Span::raw("   "));
        }
        if active {
            out.push(Span::styled(
                format!("{on_glyph} {lbl}"),
                Style::default().fg(pal.accent).add_modifier(Modifier::BOLD),
            ));
        } else {
            out.push(Span::styled(
                format!("{off_glyph} {lbl}"),
                Style::default().fg(pal.muted),
            ));
        }
    }
    out
}

fn slider_bar(frac: f64, width: usize) -> String {
    let unicode = use_unicode_box();
    let (fill, knob, empty) = if unicode {
        ('━', '●', '─')
    } else {
        ('=', 'O', '-')
    };
    let pos = (frac.clamp(0.0, 1.0) * (width.saturating_sub(1)) as f64).round() as usize;
    let mut s = String::with_capacity(width * 3);
    for i in 0..width {
        if i == pos {
            s.push(knob);
        } else if i < pos {
            s.push(fill);
        } else {
            s.push(empty);
        }
    }
    s
}

pub fn draw_menu(frame: &mut Frame, area: Rect, app: &AppState, pal: Palette) -> MenuHitboxes {
    // Center a max-78-column industrial card
    let target_w = area.width.min(78);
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
            Span::styled("// AlphaZero: ", Style::default().fg(pal.muted)),
            Span::styled(
                info.short_label(),
                Style::default().fg(pal.ok).add_modifier(Modifier::BOLD),
            ),
        ]),
        (None, Some(err)) => Line::from(Span::styled(
            format!("{} ({err})", tr(app.lang, "menu.az_offline")),
            Style::default().fg(pal.muted),
        )),
        (None, None) => Line::from(Span::styled(
            tr(app.lang, "menu.az_probing"),
            Style::default().fg(pal.muted),
        )),
    };
    let hero = Paragraph::new(vec![
        Line::from(Span::styled(
            "// SBA · ULTIMATE TIC-TAC-TOE",
            Style::default().fg(pal.accent).add_modifier(Modifier::BOLD),
        )),
        Line::from(Span::styled(
            tr(app.lang, "app.subtitle_tui"),
            Style::default().fg(pal.muted),
        )),
        nn_line,
    ])
    .alignment(Alignment::Center);
    frame.render_widget(hero, outer[0]);

    // Centered settings card with [ Play ] / [ Settings ] tab bar
    let fields = visible_fields(app);
    let cursor = app.menu_cursor.min(fields.len().saturating_sub(1));
    let mut lines: Vec<Line<'static>> = Vec::with_capacity(fields.len() + 4);
    let form_block = pal.panel_block(tr(app.lang, "menu.settings_title"), false);
    let form_inner = form_block.inner(outer[1]);
    let mut hitboxes = MenuHitboxes::default();

    let (play_lbl, set_lbl) = match app.lang {
        crate::i18n::Lang::En => (" [ Play ] ", " [ Settings ] "),
        crate::i18n::Lang::ZhHans => (" [ 开始对局 ] ", " [ 系统设置 ] "),
        crate::i18n::Lang::ZhHant => (" [ 開始對局 ] ", " [ 系統設定 ] "),
    };
    let active_tab_st = Style::default()
        .fg(pal.accent_ink)
        .bg(pal.accent)
        .add_modifier(Modifier::BOLD);
    let idle_tab_st = Style::default().fg(pal.muted);
    let tab_y = form_inner.y;
    let pw = display_width(play_lbl);
    let sw = display_width(set_lbl);
    lines.push(Line::from(vec![
        Span::styled(
            play_lbl,
            if app.menu_tab == MenuTab::Play {
                active_tab_st
            } else {
                idle_tab_st
            },
        ),
        Span::raw(" "),
        Span::styled(
            set_lbl,
            if app.menu_tab == MenuTab::Settings {
                active_tab_st
            } else {
                idle_tab_st
            },
        ),
        Span::styled("   (Tab)", Style::default().fg(pal.muted)),
    ]));
    lines.push(Line::raw(""));
    if tab_y < form_inner.y + form_inner.height {
        hitboxes.actions.push((
            Rect::new(form_inner.x, tab_y, pw, 1),
            MenuField::BoardKind,
            MenuHitAction::SetTab(MenuTab::Play),
        ));
        hitboxes.actions.push((
            Rect::new(form_inner.x + pw + 1, tab_y, sw, 1),
            MenuField::Workers,
            MenuHitAction::SetTab(MenuTab::Settings),
        ));
    }

    for (idx, &field) in fields.iter().enumerate() {
        let selected = idx == cursor;
        let ptr = if selected {
            if use_unicode_box() {
                "▸ "
            } else {
                "> "
            }
        } else {
            "  "
        };
        let label_st = if selected {
            Style::default()
                .fg(pal.accent_ink)
                .bg(pal.accent)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(pal.ink)
        };
        let mut row: Vec<Span<'static>> = Vec::new();

        let row_y = form_inner.y + lines.len() as u16;
        let row_visible = row_y < form_inner.y + form_inner.height;
        // Value column starts after 2-col pointer + 14-col label + 2-col gap = 18 cols
        let val_x = form_inner.x + 18;

        match field {
            MenuField::SaveSettings => {
                lines.push(Line::raw(""));
                let btn_y = form_inner.y + lines.len() as u16;
                let btn_st = if selected {
                    Style::default()
                        .fg(pal.accent_ink)
                        .bg(pal.accent)
                        .add_modifier(Modifier::BOLD)
                } else {
                    Style::default().fg(pal.ok).add_modifier(Modifier::BOLD)
                };
                let save_lbl = format!("  [ {}  Enter / Shift+S ]", tr(app.lang, "menu.save"));
                let back_lbl = match app.lang {
                    crate::i18n::Lang::En => "   [ Back  Tab ]",
                    crate::i18n::Lang::ZhHans => "   [ 返回对局  Tab ]",
                    crate::i18n::Lang::ZhHant => "   [ 返回對局  Tab ]",
                };
                let svw = display_width(&save_lbl);
                let bkw = display_width(back_lbl);
                row.push(Span::styled(save_lbl, btn_st));
                row.push(Span::styled(back_lbl, Style::default().fg(pal.muted)));
                if btn_y < form_inner.y + form_inner.height {
                    hitboxes.actions.push((
                        Rect::new(form_inner.x, btn_y, svw, 1),
                        field,
                        MenuHitAction::SaveConfig,
                    ));
                    hitboxes.actions.push((
                        Rect::new(form_inner.x + svw, btn_y, bkw, 1),
                        field,
                        MenuHitAction::SetTab(MenuTab::Play),
                    ));
                }
            }
            MenuField::StartGame => {
                lines.push(Line::raw(""));
                let btn_y = form_inner.y + lines.len() as u16;
                let btn_st = if selected {
                    Style::default()
                        .fg(pal.accent_ink)
                        .bg(pal.accent)
                        .add_modifier(Modifier::BOLD)
                } else {
                    Style::default().fg(pal.ok).add_modifier(Modifier::BOLD)
                };
                let start_lbl = format!("  [ ▸ {}  Enter ]", tr(app.lang, "menu.start"));
                let save_lbl = format!("   [ {} Shift+S ]", tr(app.lang, "menu.save"));
                let sw = display_width(&start_lbl);
                let svw = display_width(&save_lbl);
                row.push(Span::styled(start_lbl, btn_st));
                row.push(Span::styled(save_lbl, Style::default().fg(pal.muted)));
                if btn_y < form_inner.y + form_inner.height {
                    hitboxes.actions.push((
                        Rect::new(form_inner.x, btn_y, sw, 1),
                        field,
                        MenuHitAction::StartGame,
                    ));
                    hitboxes.actions.push((
                        Rect::new(form_inner.x + sw, btn_y, svw, 1),
                        field,
                        MenuHitAction::SaveConfig,
                    ));
                }
            }
            MenuField::BoardKind => {
                row.push(Span::styled(
                    pad_label(ptr, tr(app.lang, "menu.board_kind"), 14),
                    label_st,
                ));
                row.push(Span::raw("  "));
                let b_norm = tr(app.lang, "menu.board_normal");
                let b_ult = tr(app.lang, "menu.board_ultimate");
                let opts = [
                    (b_norm, app.board_kind == BoardKind::Normal),
                    (b_ult, app.board_kind == BoardKind::Ultimate),
                ];
                row.extend(radio_line(&opts, pal));
                if row_visible {
                    let w0 = display_width(b_norm) + 4;
                    let w1 = display_width(b_ult) + 4;
                    hitboxes.actions.push((
                        Rect::new(val_x, row_y, w0, 1),
                        field,
                        MenuHitAction::SetBoardKind(BoardKind::Normal),
                    ));
                    hitboxes.actions.push((
                        Rect::new(val_x + w0 + 1, row_y, w1, 1),
                        field,
                        MenuHitAction::SetBoardKind(BoardKind::Ultimate),
                    ));
                }
            }
            MenuField::PlayMode => {
                row.push(Span::styled(
                    pad_label(ptr, tr(app.lang, "menu.play_mode"), 14),
                    label_st,
                ));
                row.push(Span::raw("  "));
                let opts = [
                    (
                        tr(app.lang, "menu.mode_pvp"),
                        app.play_mode == PlayMode::PvP,
                    ),
                    (
                        tr(app.lang, "menu.mode_pvc"),
                        app.play_mode == PlayMode::PvC,
                    ),
                    (
                        tr(app.lang, "menu.mode_cvc"),
                        app.play_mode == PlayMode::CvC,
                    ),
                ];
                row.extend(radio_line(&opts, pal));
                if row_visible {
                    let modes = [PlayMode::PvP, PlayMode::PvC, PlayMode::CvC];
                    let mut x = val_x;
                    for (i, &m) in modes.iter().enumerate() {
                        let w = display_width(opts[i].0) + 3;
                        hitboxes.actions.push((
                            Rect::new(x, row_y, w, 1),
                            field,
                            MenuHitAction::SetPlayMode(m),
                        ));
                        x += w + 2;
                    }
                }
            }
            MenuField::HumanSide => {
                row.push(Span::styled(
                    pad_label(ptr, tr(app.lang, "menu.human_side"), 14),
                    label_st,
                ));
                row.push(Span::raw("  "));
                let h_x = tr(app.lang, "menu.human_x");
                let c_x = tr(app.lang, "menu.computer_x");
                let opts = [(h_x, app.human_is_x), (c_x, !app.human_is_x)];
                row.extend(radio_line(&opts, pal));
                if row_visible {
                    let w0 = display_width(h_x) + 4;
                    let w1 = display_width(c_x) + 4;
                    hitboxes.actions.push((
                        Rect::new(val_x, row_y, w0, 1),
                        field,
                        MenuHitAction::SetHumanSide(true),
                    ));
                    hitboxes.actions.push((
                        Rect::new(val_x + w0 + 1, row_y, w1, 1),
                        field,
                        MenuHitAction::SetHumanSide(false),
                    ));
                }
            }
            MenuField::OpponentEngine => {
                let eng = app.engine_name_for_side(app.opponent_side());
                row.push(Span::styled(
                    pad_label(ptr, tr(app.lang, "menu.opponent"), 14),
                    label_st,
                ));
                row.push(Span::styled(
                    format!("  < {eng} >"),
                    Style::default().fg(pal.ink),
                ));
                if row_visible {
                    let ew = display_width(eng);
                    hitboxes.actions.push((
                        Rect::new(val_x, row_y, 3, 1),
                        field,
                        MenuHitAction::AdjustField(field, -1),
                    ));
                    hitboxes.actions.push((
                        Rect::new(val_x + 3 + ew, row_y, 4, 1),
                        field,
                        MenuHitAction::AdjustField(field, 1),
                    ));
                }
            }
            MenuField::XEngine => {
                let eng = app.engine_name_for_side(0);
                row.push(Span::styled(
                    pad_label(ptr, tr(app.lang, "menu.engine_x"), 14),
                    label_st,
                ));
                row.push(Span::styled(
                    format!("  < {eng} >"),
                    Style::default()
                        .fg(pal.x_color)
                        .add_modifier(Modifier::BOLD),
                ));
                if row_visible {
                    let ew = display_width(eng);
                    hitboxes.actions.push((
                        Rect::new(val_x, row_y, 3, 1),
                        field,
                        MenuHitAction::AdjustField(field, -1),
                    ));
                    hitboxes.actions.push((
                        Rect::new(val_x + 3 + ew, row_y, 4, 1),
                        field,
                        MenuHitAction::AdjustField(field, 1),
                    ));
                }
            }
            MenuField::OEngine => {
                let eng = app.engine_name_for_side(1);
                row.push(Span::styled(
                    pad_label(ptr, tr(app.lang, "menu.engine_o"), 14),
                    label_st,
                ));
                row.push(Span::styled(
                    format!("  < {eng} >"),
                    Style::default()
                        .fg(pal.o_color)
                        .add_modifier(Modifier::BOLD),
                ));
                if row_visible {
                    let ew = display_width(eng);
                    hitboxes.actions.push((
                        Rect::new(val_x, row_y, 3, 1),
                        field,
                        MenuHitAction::AdjustField(field, -1),
                    ));
                    hitboxes.actions.push((
                        Rect::new(val_x + 3 + ew, row_y, 4, 1),
                        field,
                        MenuHitAction::AdjustField(field, 1),
                    ));
                }
            }
            MenuField::MctsBudget => {
                let frac = budget_to_frac(app.cfg.session.mcts_budget);
                row.push(Span::styled(
                    pad_label(ptr, tr(app.lang, "menu.mcts_budget"), 14),
                    label_st,
                ));
                row.push(Span::styled(
                    format!("  [{}] ", slider_bar(frac, 18)),
                    Style::default().fg(pal.ink),
                ));
                if selected {
                    if let Some(buf) = app.num_input_for(field) {
                        row.push(Span::styled(
                            format!("[{buf}_]"),
                            Style::default()
                                .fg(pal.accent_ink)
                                .bg(pal.accent)
                                .add_modifier(Modifier::BOLD),
                        ));
                    } else {
                        row.push(Span::styled(
                            format!("{:>5}", app.cfg.session.mcts_budget),
                            Style::default().fg(pal.ink),
                        ));
                    }
                } else {
                    row.push(Span::styled(
                        format!("{:>5}", app.cfg.session.mcts_budget),
                        Style::default().fg(pal.ink),
                    ));
                }
                if row_visible {
                    for col in 0..18u16 {
                        hitboxes.actions.push((
                            Rect::new(val_x + 1 + col, row_y, 1, 1),
                            field,
                            MenuHitAction::SetSliderFrac(field, col as f64 / 17.0),
                        ));
                    }
                }
            }
            MenuField::MinimaxDepth => {
                let frac = (app.cfg.session.minimax_depth - DEPTH_MIN) as f64
                    / (DEPTH_MAX - DEPTH_MIN) as f64;
                row.push(Span::styled(
                    pad_label(ptr, tr(app.lang, "menu.minimax_depth"), 14),
                    label_st,
                ));
                row.push(Span::styled(
                    format!("  [{}] ", slider_bar(frac, 18)),
                    Style::default().fg(pal.ink),
                ));
                if selected {
                    if let Some(buf) = app.num_input_for(field) {
                        row.push(Span::styled(
                            format!("d=[{buf}_]"),
                            Style::default()
                                .fg(pal.accent_ink)
                                .bg(pal.accent)
                                .add_modifier(Modifier::BOLD),
                        ));
                    } else {
                        row.push(Span::styled(
                            format!("d={}", app.cfg.session.minimax_depth),
                            Style::default().fg(pal.ink),
                        ));
                    }
                } else {
                    row.push(Span::styled(
                        format!("d={}", app.cfg.session.minimax_depth),
                        Style::default().fg(pal.ink),
                    ));
                }
                if row_visible {
                    for col in 0..18u16 {
                        hitboxes.actions.push((
                            Rect::new(val_x + 1 + col, row_y, 1, 1),
                            field,
                            MenuHitAction::SetSliderFrac(field, col as f64 / 17.0),
                        ));
                    }
                }
            }
            MenuField::CvcSpeed => {
                let ms = app.cvc_delay_ms.clamp(100, 1000);
                let frac = (ms as f64 - 100.0) / 900.0;
                row.push(Span::styled(
                    pad_label(ptr, tr(app.lang, "menu.cvc_speed"), 14),
                    label_st,
                ));
                row.push(Span::styled(
                    format!("  [{}] {:.1}s", slider_bar(frac, 18), ms as f64 / 1000.0),
                    Style::default().fg(pal.ink),
                ));
                if row_visible {
                    for col in 0..18u16 {
                        hitboxes.actions.push((
                            Rect::new(val_x + 1 + col, row_y, 1, 1),
                            field,
                            MenuHitAction::SetSliderFrac(field, col as f64 / 17.0),
                        ));
                    }
                }
            }
            MenuField::CvcAuto => {
                row.push(Span::styled(
                    pad_label(ptr, tr(app.lang, "menu.cvc_auto"), 14),
                    label_st,
                ));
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
                        format!("  {}", tr(app.lang, "menu.workers_auto"))
                    } else {
                        format!("  ON ({}T)", app.cfg.engine.workers)
                    }
                } else {
                    format!("  {}", tr(app.lang, "menu.workers_off"))
                };
                row.push(Span::styled(
                    pad_label(ptr, tr(app.lang, "menu.workers"), 14),
                    label_st,
                ));
                row.push(Span::styled(txt, Style::default().fg(pal.ink)));
            }
            MenuField::Assistant => {
                row.push(Span::styled(
                    pad_label(ptr, tr(app.lang, "menu.assistant"), 14),
                    label_st,
                ));
                let st = if app.assistant_enabled {
                    Style::default().fg(pal.ok).add_modifier(Modifier::BOLD)
                } else {
                    Style::default().fg(pal.muted)
                };
                let val = if app.assistant_enabled {
                    let eng = if app
                        .cfg
                        .engine
                        .assistant_engine
                        .eq_ignore_ascii_case("AlphaZero")
                    {
                        "AlphaZero"
                    } else {
                        "MCTS"
                    };
                    format!("  [ {eng} ] ({} sims)", app.cfg.engine.assistant_sims)
                } else {
                    format!("  {}", tr(app.lang, "menu.assistant_off_hint"))
                };
                row.push(Span::styled(val, st));
            }
            MenuField::AssistantSims => {
                let lbl = match app.lang {
                    crate::i18n::Lang::En => "Assist Sims",
                    crate::i18n::Lang::ZhHans => "助手模拟数",
                    crate::i18n::Lang::ZhHant => "助手模擬數",
                };
                let frac =
                    (app.cfg.engine.assistant_sims.clamp(200, 10000) as f64 - 200.0) / 9800.0;
                row.push(Span::styled(pad_label(ptr, lbl, 14), label_st));
                row.push(Span::styled(
                    format!("  [{}] ", slider_bar(frac, 18)),
                    Style::default().fg(pal.ink),
                ));
                if selected {
                    if let Some(buf) = app.num_input_for(field) {
                        row.push(Span::styled(
                            format!("[{buf}_]"),
                            Style::default()
                                .fg(pal.accent_ink)
                                .bg(pal.accent)
                                .add_modifier(Modifier::BOLD),
                        ));
                    } else {
                        row.push(Span::styled(
                            format!("{:>5}", app.cfg.engine.assistant_sims),
                            Style::default().fg(pal.ink),
                        ));
                    }
                } else {
                    row.push(Span::styled(
                        format!("{:>5}", app.cfg.engine.assistant_sims),
                        Style::default().fg(pal.ink),
                    ));
                }
                if row_visible {
                    for col in 0..18u16 {
                        hitboxes.actions.push((
                            Rect::new(val_x + 1 + col, row_y, 1, 1),
                            field,
                            MenuHitAction::SetSliderFrac(field, col as f64 / 17.0),
                        ));
                    }
                }
            }
            MenuField::TreeReuse
            | MenuField::OpeningBook
            | MenuField::MicroTablebase
            | MenuField::RolloutHeuristic
            | MenuField::ExperimentalEngines => {
                let (lbl, on) = match field {
                    MenuField::TreeReuse => (
                        match app.lang {
                            crate::i18n::Lang::En => "Tree Reuse",
                            crate::i18n::Lang::ZhHans => "搜索树复用",
                            crate::i18n::Lang::ZhHant => "搜尋樹複用",
                        },
                        app.cfg.engine.tree_reuse,
                    ),
                    MenuField::OpeningBook => (
                        match app.lang {
                            crate::i18n::Lang::En => "Opening Book",
                            crate::i18n::Lang::ZhHans => "开局库",
                            crate::i18n::Lang::ZhHant => "開局庫",
                        },
                        app.cfg.engine.opening_book,
                    ),
                    MenuField::MicroTablebase => (
                        match app.lang {
                            crate::i18n::Lang::En => "3x3 Tablebase",
                            crate::i18n::Lang::ZhHans => "3x3 残局库",
                            crate::i18n::Lang::ZhHant => "3x3 殘局庫",
                        },
                        app.cfg.engine.micro_tablebase,
                    ),
                    MenuField::RolloutHeuristic => (
                        match app.lang {
                            crate::i18n::Lang::En => "Rollout Heur",
                            crate::i18n::Lang::ZhHans => "模拟启发式",
                            crate::i18n::Lang::ZhHant => "模擬啟發式",
                        },
                        app.cfg.engine.rollout_heuristic,
                    ),
                    _ => (
                        match app.lang {
                            crate::i18n::Lang::En => "Experimental",
                            crate::i18n::Lang::ZhHans => "实验性引擎",
                            crate::i18n::Lang::ZhHant => "實驗性引擎",
                        },
                        app.cfg.engine.experimental_engines,
                    ),
                };
                row.push(Span::styled(pad_label(ptr, lbl, 14), label_st));
                let st = if on {
                    Style::default().fg(pal.ok).add_modifier(Modifier::BOLD)
                } else {
                    Style::default().fg(pal.muted)
                };
                row.push(Span::styled(if on { "  [ ON ]" } else { "  [ OFF ]" }, st));
            }
            MenuField::ProTimeMs => {
                let lbl = match app.lang {
                    crate::i18n::Lang::En => "Pro Time (ms)",
                    crate::i18n::Lang::ZhHans => "Pro 限时(ms)",
                    crate::i18n::Lang::ZhHant => "Pro 限時(ms)",
                };
                row.push(Span::styled(pad_label(ptr, lbl, 14), label_st));
                if selected {
                    if let Some(buf) = app.num_input_for(field) {
                        row.push(Span::styled(
                            format!("  [{buf}_] ms"),
                            Style::default()
                                .fg(pal.accent_ink)
                                .bg(pal.accent)
                                .add_modifier(Modifier::BOLD),
                        ));
                    } else {
                        row.push(Span::styled(
                            format!("  < {} ms >", app.cfg.engine.pro_time_ms),
                            Style::default().fg(pal.ink),
                        ));
                    }
                } else {
                    row.push(Span::styled(
                        format!("  {} ms", app.cfg.engine.pro_time_ms),
                        Style::default().fg(pal.ink),
                    ));
                }
            }
            MenuField::RewindMode => {
                row.push(Span::styled(
                    pad_label(ptr, tr(app.lang, "menu.rewind_mode"), 14),
                    label_st,
                ));
                row.push(Span::styled(
                    format!("  {}", app.rewind_mode.as_str()),
                    Style::default().fg(pal.ink),
                ));
            }
            MenuField::Theme => {
                row.push(Span::styled(
                    pad_label(ptr, tr(app.lang, "menu.theme"), 14),
                    label_st,
                ));
                row.push(Span::styled(
                    format!("  {}", app.theme.as_str()),
                    Style::default().fg(pal.ink),
                ));
            }
            MenuField::Language => {
                row.push(Span::styled(
                    pad_label(ptr, tr(app.lang, "menu.language"), 14),
                    label_st,
                ));
                row.push(Span::styled(
                    format!("  < {} >", app.lang.display_name()),
                    Style::default().fg(pal.accent).add_modifier(Modifier::BOLD),
                ));
            }
        }
        let row_y = form_inner.y + lines.len() as u16;
        if row_y < form_inner.y + form_inner.height {
            hitboxes
                .rows
                .push((Rect::new(form_inner.x, row_y, form_inner.width, 1), field));
        }
        lines.push(Line::from(row));
    }

    let form = Paragraph::new(lines).block(form_block);
    frame.render_widget(form, outer[1]);

    let status_st = if app.status_is_error {
        Style::default().fg(pal.danger)
    } else {
        Style::default().fg(pal.muted)
    };
    let footer = Paragraph::new(vec![
        Line::from(Span::styled(&app.status_line, status_st)),
        Line::from(Span::styled(
            tr(app.lang, "menu.footer"),
            Style::default().fg(pal.muted),
        )),
    ])
    .alignment(Alignment::Center);
    frame.render_widget(footer, outer[2]);
    hitboxes
}

/// Centered modal showing in-process Rust/C engine + Vulkan AlphaZero details (matching Textual `n`).
pub fn draw_native_info_modal(frame: &mut Frame, area: Rect, app: &AppState, pal: Palette) {
    let w = area.width.min(64);
    let h = area.height.min(14);
    let x = area.x + area.width.saturating_sub(w) / 2;
    let y = area.y + area.height.saturating_sub(h) / 2;
    let rect = Rect::new(x, y, w, h);

    frame.render_widget(ratatui::widgets::Clear, rect);
    let block = pal.panel_block(tr(app.lang, "native.title"), true);
    let inner = block.inner(rect);
    frame.render_widget(block, rect);

    let (az_status, az_col) = match (&app.az_info, &app.az_error) {
        (Some(info), _) => (info.short_label(), pal.ok),
        (None, Some(err)) => (format!("不可用: {err}"), pal.danger),
        (None, None) => (String::from("檢查中..."), pal.muted),
    };
    let workers = if app.cfg.engine.multithreaded {
        if app.cfg.engine.workers <= 0 {
            String::from("多執行緒 (自動偵測核心數)")
        } else {
            format!("多執行緒 ({} 核)", app.cfg.engine.workers)
        }
    } else {
        String::from("單執行緒")
    };

    let lines = vec![
        Line::from(vec![
            Span::styled(
                format!("  {:<24}: ", tr(app.lang, "native.state_layer")),
                Style::default().fg(pal.muted),
            ),
            Span::styled(
                tr(app.lang, "native.state_val"),
                Style::default().fg(pal.ok).add_modifier(Modifier::BOLD),
            ),
        ]),
        Line::from(vec![
            Span::styled(
                format!("  {:<24}: ", tr(app.lang, "native.search_engine")),
                Style::default().fg(pal.muted),
            ),
            Span::styled(
                tr(app.lang, "native.search_val"),
                Style::default().fg(pal.ok).add_modifier(Modifier::BOLD),
            ),
        ]),
        Line::from(vec![
            Span::styled(
                format!("  {:<24}: ", tr(app.lang, "native.az_infer")),
                Style::default().fg(pal.muted),
            ),
            Span::styled(
                az_status,
                Style::default().fg(az_col).add_modifier(Modifier::BOLD),
            ),
        ]),
        Line::from(vec![
            Span::styled(
                format!("  {:<24}: ", tr(app.lang, "native.workers")),
                Style::default().fg(pal.muted),
            ),
            Span::styled(workers, Style::default().fg(pal.ink)),
        ]),
        Line::from(vec![
            Span::styled(
                format!("  {:<24}: ", tr(app.lang, "native.config_path")),
                Style::default().fg(pal.muted),
            ),
            Span::styled(
                app.cfg_path.display().to_string(),
                Style::default().fg(pal.ink),
            ),
        ]),
        Line::from(vec![
            Span::styled(
                format!("  {:<24}: ", tr(app.lang, "native.log_path")),
                Style::default().fg(pal.muted),
            ),
            Span::styled(tr(app.lang, "native.log_val"), Style::default().fg(pal.ink)),
        ]),
        Line::from(""),
        Line::from(Span::styled(
            format!("  {}", tr(app.lang, "native.close_hint")),
            Style::default().fg(pal.muted),
        )),
    ];
    frame.render_widget(Paragraph::new(lines), inner);
}
