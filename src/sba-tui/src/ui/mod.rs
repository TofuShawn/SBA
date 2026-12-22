// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

pub mod board;
pub mod hud;
pub mod menu;

use crate::state::{AppState, MovePos, PlayMode, Screen};
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::Style;
use ratatui::widgets::Block;
use ratatui::Frame;

pub use board::BoardHitbox;

/// Clickable regions on the active Game screen (matches `src/ui/tui.py`).
#[derive(Clone, Debug)]
pub struct GameHitboxes {
    pub board: BoardHitbox,
    pub btn_new: Rect,
    pub btn_again: Option<Rect>,
    pub btn_menu: Rect,
    pub btn_revert: Rect,
    pub btn_pause: Option<Rect>,
    pub btn_forward: Rect,
    pub assistant_toggle: Rect,
    pub assist_rows: Vec<(Rect, MovePos)>,
    pub cvc_speed_minus: Option<Rect>,
    pub cvc_speed_plus: Option<Rect>,
    pub cvc_auto_toggle: Option<Rect>,
}

/// Render the active screen and return clickable hitboxes (when on the Game screen).
pub fn draw(frame: &mut Frame, app: &AppState) -> Option<GameHitboxes> {
    let pal = app.theme.palette();
    let area = frame.area();
    frame.render_widget(Block::default().style(Style::default().bg(pal.bg)), area);

    match app.screen {
        Screen::Menu => {
            menu::draw_menu(frame, area, app, pal);
            None
        }
        Screen::Game => {
            let root = Layout::default()
                .direction(Direction::Vertical)
                .constraints([
                    Constraint::Length(3), // topbar with buttons
                    Constraint::Min(20),   // split: board column + 46-col sidebar
                    Constraint::Length(2), // status + help legend
                ])
                .split(area);

            let top = hud::draw_header(frame, root[0], app, pal);

            let body = Layout::default()
                .direction(Direction::Horizontal)
                .constraints([Constraint::Min(49), Constraint::Length(46)])
                .split(root[1]);

            let board_col = Layout::default()
                .direction(Direction::Vertical)
                .constraints([
                    Constraint::Length(1), // ctrlbar: [悔棋] [暫停] [前進] 0 / 0
                    Constraint::Length(1), // colored turn / status line
                    Constraint::Min(15),   // 45x23 board
                ])
                .split(body[0]);

            let ctrl = hud::draw_ctrlbar(frame, board_col[0], app, pal);
            hud::draw_status_line(frame, board_col[1], app, pal);
            let board = board::draw_board(frame, board_col[2], app, pal);

            let side = hud::draw_sidebar(frame, body[1], app, pal);
            hud::draw_footer(frame, root[2], app, pal);

            Some(GameHitboxes {
                board,
                btn_new: top.btn_new,
                btn_again: top.btn_again,
                btn_menu: top.btn_menu,
                btn_revert: ctrl.btn_revert,
                btn_pause: if app.play_mode == PlayMode::CvC {
                    ctrl.btn_pause
                } else {
                    None
                },
                btn_forward: ctrl.btn_forward,
                assistant_toggle: side.assistant_toggle,
                assist_rows: side.assist_rows,
                cvc_speed_minus: side.cvc_speed_minus,
                cvc_speed_plus: side.cvc_speed_plus,
                cvc_auto_toggle: side.cvc_auto_toggle,
            })
        }
    }
}
