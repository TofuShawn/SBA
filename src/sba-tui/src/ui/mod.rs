// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

pub mod board;
pub mod hud;
pub mod menu;

use crate::state::{AppState, MovePos, Screen};
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::Style;
use ratatui::widgets::Block;
use ratatui::Frame;

pub use board::BoardHitbox;
pub use menu::{MenuHitAction, MenuHitboxes};

#[derive(Clone, Debug)]
pub enum UiHitboxes {
    Menu(MenuHitboxes),
    Game(GameHitboxes),
}

/// Clickable regions on the active Game screen.
#[derive(Clone, Debug)]
pub struct GameHitboxes {
    pub board: BoardHitbox,
    pub btn_new: Rect,
    pub btn_again: Option<Rect>,
    pub btn_theme: Rect,
    pub btn_help: Rect,
    pub btn_menu: Rect,
    pub btn_revert: Rect,
    pub btn_pause: Option<Rect>,
    pub btn_forward: Rect,
    pub assistant_toggle: Rect,
    pub assist_rows: Vec<(Rect, MovePos)>,
    pub history_area: Rect,
    pub history_rows: Vec<(Rect, usize)>,
    pub cvc_speed_minus: Option<Rect>,
    pub cvc_speed_plus: Option<Rect>,
}

/// Render the active screen and return clickable hitboxes.
pub fn draw(frame: &mut Frame, app: &AppState) -> UiHitboxes {
    let pal = app.theme.palette();
    let area = frame.area();
    frame.render_widget(Block::default().style(Style::default().bg(pal.bg)), area);

    match app.screen {
        Screen::Menu => {
            let mh = menu::draw_menu(frame, area, app, pal);
            if app.show_native_info {
                menu::draw_native_info_modal(frame, area, app, pal);
            }
            UiHitboxes::Menu(mh)
        }
        Screen::Game => {
            let root = Layout::default()
                .direction(Direction::Vertical)
                .constraints([
                    Constraint::Length(3), // topbar with buttons
                    Constraint::Min(20),   // split: board column + sidebar
                    Constraint::Length(2), // status + help legend
                ])
                .split(area);

            let top = hud::draw_header(frame, root[0], app, pal);

            let (board_area, side_area) = if root[1].width >= 95 {
                let body = Layout::default()
                    .direction(Direction::Horizontal)
                    .constraints([Constraint::Min(49), Constraint::Length(46)])
                    .split(root[1]);
                (body[0], body[1])
            } else {
                // Narrow terminal: stack sidebar under board cleanly
                let body = Layout::default()
                    .direction(Direction::Vertical)
                    .constraints([Constraint::Min(25), Constraint::Min(12)])
                    .split(root[1]);
                (body[0], body[1])
            };

            let is_over = app.current_snapshot().result_code() != 0;
            let status_h = if is_over && board_area.height >= 28 {
                3
            } else {
                1
            };
            let board_col = Layout::default()
                .direction(Direction::Vertical)
                .constraints([
                    Constraint::Length(1),        // ctrlbar: [悔棋] [暫停] [前進] 0 / 0
                    Constraint::Length(status_h), // turn line, or 3-row Game Over banner
                    Constraint::Min(15),          // 45x23 board
                ])
                .split(board_area);

            let ctrl = hud::draw_ctrlbar(frame, board_col[0], app, pal);
            hud::draw_status_line(frame, board_col[1], app, pal);
            let board = board::draw_board(frame, board_col[2], app, pal);

            let side = hud::draw_sidebar(frame, side_area, app, pal);
            hud::draw_footer(frame, root[2], app, pal);

            if app.show_help {
                hud::draw_help_modal(frame, area, pal);
            }

            UiHitboxes::Game(GameHitboxes {
                board,
                btn_new: top.btn_new,
                btn_again: top.btn_again,
                btn_theme: top.btn_theme,
                btn_help: top.btn_help,
                btn_menu: top.btn_menu,
                btn_revert: ctrl.btn_revert,
                btn_pause: ctrl.btn_pause,
                btn_forward: ctrl.btn_forward,
                assistant_toggle: side.assistant_toggle,
                assist_rows: side.assist_rows,
                history_area: side.history_area,
                history_rows: side.history_rows,
                cvc_speed_minus: side.cvc_speed_minus,
                cvc_speed_plus: side.cvc_speed_plus,
            })
        }
    }
}
