// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

pub mod board;
pub mod hud;
pub mod menu;

use crate::state::{AppState, Screen};
use ratatui::layout::{Constraint, Direction, Layout};
use ratatui::style::Style;
use ratatui::widgets::Block;
use ratatui::Frame;

pub use board::BoardHitbox;

/// Render the active screen and return the board hitbox (when on the Game screen)
/// so mouse clicks can be mapped back to exact `(row, col)` cells.
pub fn draw(frame: &mut Frame, app: &AppState) -> Option<BoardHitbox> {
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
                    Constraint::Length(3),
                    Constraint::Min(15),
                    Constraint::Length(2),
                ])
                .split(area);

            hud::draw_header(frame, root[0], app, pal);

            let body = Layout::default()
                .direction(Direction::Horizontal)
                .constraints([Constraint::Min(38), Constraint::Length(44)])
                .split(root[1]);

            let hitbox = board::draw_board(frame, body[0], app, pal);
            hud::draw_sidebar(frame, body[1], app, pal);
            hud::draw_footer(frame, root[2], app, pal);
            Some(hitbox)
        }
    }
}
