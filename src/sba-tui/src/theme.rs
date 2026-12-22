// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! Endfield / IKB / Light terminal palettes matching SBA's desktop themes.

use ratatui::style::Color;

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
    pub draw_color: Color,
    pub danger: Color,
    pub ok: Color,
}

impl ThemeKind {
    pub fn palette(self) -> Palette {
        match self {
            Self::Dark => Palette {
                bg: Color::Rgb(0, 0, 0),
                panel: Color::Rgb(9, 9, 11),
                border: Color::Rgb(53, 55, 60),
                border_active: Color::Rgb(255, 250, 0),
                ink: Color::Rgb(255, 255, 255),
                muted: Color::Rgb(155, 160, 168),
                accent: Color::Rgb(255, 250, 0),
                accent_ink: Color::Rgb(9, 9, 11),
                x_color: Color::Rgb(255, 250, 0),
                o_color: Color::Rgb(45, 212, 191),
                draw_color: Color::Rgb(140, 145, 154),
                danger: Color::Rgb(255, 77, 77),
                ok: Color::Rgb(45, 212, 191),
            },
            Self::Ikb => Palette {
                bg: Color::Rgb(0, 20, 74),
                panel: Color::Rgb(0, 32, 112),
                border: Color::Rgb(54, 92, 186),
                border_active: Color::Rgb(255, 250, 0),
                ink: Color::Rgb(245, 248, 255),
                muted: Color::Rgb(166, 186, 232),
                accent: Color::Rgb(255, 250, 0),
                accent_ink: Color::Rgb(0, 20, 74),
                x_color: Color::Rgb(255, 250, 0),
                o_color: Color::Rgb(94, 234, 212),
                draw_color: Color::Rgb(150, 170, 210),
                danger: Color::Rgb(255, 99, 99),
                ok: Color::Rgb(94, 234, 212),
            },
            Self::Light => Palette {
                bg: Color::Rgb(250, 249, 246),
                panel: Color::Rgb(255, 255, 255),
                border: Color::Rgb(181, 176, 164),
                border_active: Color::Rgb(15, 23, 42),
                ink: Color::Rgb(22, 24, 29),
                muted: Color::Rgb(90, 98, 112),
                accent: Color::Rgb(15, 23, 42),
                accent_ink: Color::Rgb(255, 255, 255),
                x_color: Color::Rgb(180, 83, 9),
                o_color: Color::Rgb(15, 118, 110),
                draw_color: Color::Rgb(115, 120, 130),
                danger: Color::Rgb(153, 27, 27),
                ok: Color::Rgb(15, 118, 110),
            },
        }
    }
}
