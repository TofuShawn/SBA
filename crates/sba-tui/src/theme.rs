// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! Endfield / IKB / Light terminal palettes matching SBA's desktop themes,
//! plus won-chunk tint colors ported from `src/ui/tui.py` and automatic
//! Unicode vs ASCII border selection for Windows Terminal vs legacy `conhost.exe`.

use ratatui::style::{Color, Modifier, Style};
use ratatui::symbols::border;
use ratatui::text::Span;
use ratatui::widgets::{Block, Borders};
use std::sync::OnceLock;

pub const ASCII_BORDER: border::Set = border::Set {
    top_left: "+",
    top_right: "+",
    bottom_left: "+",
    bottom_right: "+",
    vertical_left: "|",
    vertical_right: "|",
    horizontal_top: "-",
    horizontal_bottom: "-",
};

/// Use Unicode box-drawing (`┌─┐│└┘`) by default on all modern terminals
/// (including Windows Terminal launched directly or via Explorer, where
/// `WT_SESSION` is not always inherited). Set `SBA_ASCII=1` (or `TERM=dumb`)
/// to force pure ASCII (`+-|`) on legacy `conhost.exe`.
pub fn use_unicode_box() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| {
        if let Ok(v) = std::env::var("SBA_ASCII") {
            let t = v.trim();
            if t == "1" || t.eq_ignore_ascii_case("true") {
                return false;
            }
        }
        if let Ok(term) = std::env::var("TERM") {
            if term.eq_ignore_ascii_case("dumb") {
                return false;
            }
        }
        true
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThemeKind {
    Dark,
    Ikb,
    Light,
}

impl ThemeKind {
    pub fn from_str_lossy(s: &str) -> Self {
        match s.trim().to_ascii_uppercase().as_str() {
            "IKB" => Self::Ikb,
            "LIGHT" => Self::Light,
            _ => Self::Dark,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Dark => "DARK",
            Self::Ikb => "IKB",
            Self::Light => "LIGHT",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::Dark => Self::Ikb,
            Self::Ikb => Self::Light,
            Self::Light => Self::Dark,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Palette {
    pub bg: Color,
    pub panel: Color,
    pub border: Color,
    pub border_active: Color,
    pub ink: Color,
    pub muted: Color,
    pub accent: Color,
    pub accent_ink: Color,
    pub x_color: Color,
    pub o_color: Color,
    pub win_fill_x: Color,
    pub win_fill_o: Color,
    pub win_fill_draw: Color,
    pub win_line_bg: Color,
    pub assist_bg: Color,
    pub flash: Color,
    pub danger: Color,
    pub ok: Color,
}

impl Palette {
    pub fn border_set() -> border::Set {
        if use_unicode_box() {
            border::PLAIN
        } else {
            ASCII_BORDER
        }
    }

    pub fn panel_block<'a>(self, title: impl Into<String>, active: bool) -> Block<'a> {
        let border_col = if active {
            self.border_active
        } else {
            self.border
        };
        let title_col = if active { self.accent } else { self.ink };
        Block::default()
            .title(Span::styled(
                title.into(),
                Style::default().fg(title_col).add_modifier(Modifier::BOLD),
            ))
            .borders(Borders::ALL)
            .border_set(Self::border_set())
            .border_style(Style::default().fg(border_col))
            .style(Style::default().bg(self.panel))
    }

    pub fn plain_block<'a>(self, active: bool) -> Block<'a> {
        let border_col = if active {
            self.border_active
        } else {
            self.border
        };
        Block::default()
            .borders(Borders::ALL)
            .border_set(Self::border_set())
            .border_style(Style::default().fg(border_col))
            .style(Style::default().bg(self.panel))
    }
}

impl ThemeKind {
    pub fn palette(self) -> Palette {
        match self {
            Self::Dark => Palette {
                bg: Color::Rgb(0, 0, 0),
                panel: Color::Rgb(12, 13, 16),
                border: Color::Rgb(92, 96, 108),
                border_active: Color::Rgb(255, 250, 0),
                ink: Color::Rgb(245, 247, 250),
                muted: Color::Rgb(156, 163, 175),
                accent: Color::Rgb(255, 250, 0),
                accent_ink: Color::Rgb(9, 9, 11),
                x_color: Color::Rgb(255, 250, 0),
                o_color: Color::Rgb(45, 212, 191),
                win_fill_x: Color::Rgb(62, 58, 12),
                win_fill_o: Color::Rgb(16, 68, 66),
                win_fill_draw: Color::Rgb(38, 40, 46),
                win_line_bg: Color::Rgb(30, 74, 48),
                assist_bg: Color::Rgb(19, 78, 74),
                flash: Color::Rgb(255, 213, 79),
                danger: Color::Rgb(255, 86, 86),
                ok: Color::Rgb(127, 216, 163),
            },
            Self::Ikb => Palette {
                bg: Color::Rgb(0, 20, 74),
                panel: Color::Rgb(0, 32, 112),
                border: Color::Rgb(86, 128, 224),
                border_active: Color::Rgb(255, 250, 0),
                ink: Color::Rgb(245, 248, 255),
                muted: Color::Rgb(176, 196, 238),
                accent: Color::Rgb(255, 250, 0),
                accent_ink: Color::Rgb(0, 20, 74),
                x_color: Color::Rgb(255, 250, 0),
                o_color: Color::Rgb(94, 234, 212),
                win_fill_x: Color::Rgb(66, 68, 28),
                win_fill_o: Color::Rgb(12, 82, 92),
                win_fill_draw: Color::Rgb(28, 52, 120),
                win_line_bg: Color::Rgb(24, 92, 68),
                assist_bg: Color::Rgb(19, 78, 74),
                flash: Color::Rgb(255, 213, 79),
                danger: Color::Rgb(255, 99, 99),
                ok: Color::Rgb(127, 216, 163),
            },
            Self::Light => Palette {
                bg: Color::Rgb(250, 249, 246),
                panel: Color::Rgb(255, 255, 255),
                border: Color::Rgb(150, 145, 134),
                border_active: Color::Rgb(15, 23, 42),
                ink: Color::Rgb(22, 24, 29),
                muted: Color::Rgb(90, 98, 112),
                accent: Color::Rgb(15, 23, 42),
                accent_ink: Color::Rgb(255, 255, 255),
                x_color: Color::Rgb(180, 83, 9),
                o_color: Color::Rgb(15, 118, 110),
                win_fill_x: Color::Rgb(254, 243, 199),
                win_fill_o: Color::Rgb(204, 251, 241),
                win_fill_draw: Color::Rgb(229, 231, 235),
                win_line_bg: Color::Rgb(187, 247, 208),
                assist_bg: Color::Rgb(204, 251, 241),
                flash: Color::Rgb(217, 119, 6),
                danger: Color::Rgb(153, 27, 27),
                ok: Color::Rgb(21, 128, 61),
            },
        }
    }
}
