// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! Core TUI application state: board variants (3x3 Normal & 9x9 Ultimate),
//! history + Replay/Research rewind semantics (D88), keyboard cursor, sealed
//! micro-board reveals (D92), win-rate curve, and menu selections.

use crate::az::AzRuntimeInfo;
use crate::config::AppConfig;
use crate::eventlog;
use crate::theme::ThemeKind;
use crate::ui::menu::{MenuField, DEPTH_MAX, DEPTH_MIN};
use sba_engine::normal::Normal;
use sba_game::SbaGame;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Screen {
    Menu,
    Game,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MenuTab {
    Play,
    Settings,
}

impl MenuTab {
    pub fn toggle(self) -> Self {
        match self {
            Self::Play => Self::Settings,
            Self::Settings => Self::Play,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoardKind {
    Ultimate,
    Normal,
}

impl BoardKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Ultimate => "Ultimate 9x9",
            Self::Normal => "Normal 3x3",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlayMode {
    PvC,
    PvP,
    CvC,
}

impl PlayMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::PvC => "Player vs AI (PvC)",
            Self::PvP => "Player vs Player (PvP)",
            Self::CvC => "AI vs AI (CvC)",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::PvP => Self::PvC,
            Self::PvC => Self::CvC,
            Self::CvC => Self::PvP,
        }
    }

    pub fn prev(self) -> Self {
        match self {
            Self::PvP => Self::CvC,
            Self::PvC => Self::PvP,
            Self::CvC => Self::PvC,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RewindMode {
    Replay,
    Research,
}

impl RewindMode {
    pub fn from_str_lossy(s: &str) -> Self {
        if s.eq_ignore_ascii_case("research") {
            Self::Research
        } else {
            Self::Replay
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Replay => "replay",
            Self::Research => "research",
        }
    }

    pub fn toggle(self) -> Self {
        match self {
            Self::Replay => Self::Research,
            Self::Research => Self::Replay,
        }
    }
}

pub const ENGINES_ULTIMATE: &[&str] = &[
    "AlphaZero",
    "MCTS+GRAVE",
    "MCTS",
    "Minimax Pro",
    "Minimax",
    "Basic",
    "Random",
];

pub const ENGINES_ULTIMATE_EXPERIMENTAL: &[&str] = &[
    "AlphaZero",
    "MCTS+GRAVE",
    "MCTS+Hybrid",
    "MCTS+MCPS",
    "UBFM",
    "Descent",
    "MCTS+RAVE",
    "MCTS",
    "Flat MCTS",
    "Minimax Pro",
    "Minimax",
    "Basic",
    "Random",
];

pub const ENGINES_NORMAL: &[&str] = &["Solver", "Minimax", "MCTS", "Basic", "Random"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MovePos {
    Normal(usize),
    Ultimate(usize, usize),
}

impl MovePos {
    pub fn label(self) -> String {
        match self {
            Self::Normal(i) => format!("({},{})", i / 3, i % 3),
            Self::Ultimate(m, i) => format!("B{} ({},{})", m + 1, i / 3, i % 3),
        }
    }

    pub fn to_global_rc(self) -> (usize, usize) {
        match self {
            Self::Normal(i) => (i / 3, i % 3),
            Self::Ultimate(m, i) => ((m / 3) * 3 + (i / 3), (m % 3) * 3 + (i % 3)),
        }
    }

    pub fn from_global_rc(kind: BoardKind, r: usize, c: usize) -> Self {
        match kind {
            BoardKind::Normal => Self::Normal(r.min(2) * 3 + c.min(2)),
            BoardKind::Ultimate => {
                let r = r.min(8);
                let c = c.min(8);
                let m = (r / 3) * 3 + (c / 3);
                let i = (r % 3) * 3 + (c % 3);
                Self::Ultimate(m, i)
            }
        }
    }
}

#[derive(Clone)]
pub enum GameSnapshot {
    Normal(Normal),
    Ultimate(SbaGame),
}

impl GameSnapshot {
    pub fn fresh(kind: BoardKind) -> Self {
        match kind {
            BoardKind::Normal => Self::Normal(Normal::fresh()),
            BoardKind::Ultimate => Self::Ultimate(SbaGame::fresh()),
        }
    }

    pub fn is_over(&self) -> bool {
        match self {
            Self::Normal(n) => n.is_over(),
            Self::Ultimate(u) => u.is_over(),
        }
    }

    /// 0 = X to move, 1 = O to move.
    pub fn current_side(&self) -> u8 {
        match self {
            Self::Normal(n) => {
                if n.player() == 1 {
                    0
                } else {
                    1
                }
            }
            Self::Ultimate(u) => u.current(),
        }
    }

    pub fn current_char(&self) -> &'static str {
        if self.current_side() == 0 {
            "X"
        } else {
            "O"
        }
    }

    /// 0 = ongoing, 1 = X wins, 2 = O wins, 3 = draw.
    pub fn result_code(&self) -> i32 {
        match self {
            Self::Normal(n) => n.result() as i32,
            Self::Ultimate(u) => u.result(),
        }
    }

    pub fn is_legal(&self, mv: MovePos) -> bool {
        match (self, mv) {
            (Self::Normal(n), MovePos::Normal(i)) => !n.is_over() && n.legal().contains(&i),
            (Self::Ultimate(u), MovePos::Ultimate(m, i)) => {
                let code = (m * 9 + i) as i32;
                !u.is_over() && u.legal().contains(&code)
            }
            _ => false,
        }
    }

    pub fn refusal_reason(&self, mv: MovePos) -> &'static str {
        if self.is_over() {
            return "對局已結束";
        }
        match (self, mv) {
            (Self::Normal(n), MovePos::Normal(i)) => {
                let b = n.board_str();
                if b.as_bytes().get(i).copied().unwrap_or(b'.') != b'.' {
                    "該格已有棋子"
                } else {
                    "非法落子"
                }
            }
            (Self::Ultimate(u), MovePos::Ultimate(m, i)) => {
                let (cells, macros, _, active) = u.to_c_parts();
                if active >= 0 && active as usize != m {
                    "須落於指定活躍小盤"
                } else if macros[m] != 0 {
                    "該小盤已封存"
                } else if cells[m * 9 + i] != 0 {
                    "該格已有棋子"
                } else {
                    "非法落子"
                }
            }
            _ => "非法落子",
        }
    }

    pub fn apply(&self, mv: MovePos) -> Result<Self, &'static str> {
        match (self, mv) {
            (Self::Normal(n), MovePos::Normal(i)) => {
                let mut next = *n;
                next.apply(i).map_err(|_| "非法落子")?;
                Ok(Self::Normal(next))
            }
            (Self::Ultimate(u), MovePos::Ultimate(m, i)) => {
                let mut next = *u;
                if next.apply(m as i32, i as i32) != sba_game::OK {
                    return Err(self.refusal_reason(mv));
                }
                Ok(Self::Ultimate(next))
            }
            _ => Err("棋盤模式不符"),
        }
    }

    pub fn to_engine_json(&self) -> Value {
        match self {
            Self::Normal(n) => json!({
                "kind": "normal",
                "board": n.board_str(),
                "current": n.current,
            }),
            Self::Ultimate(u) => {
                let (px, po, mx, mo, current, active) = crate::az::ultimate_bit_parts(u);
                json!({
                    "kind": "ultimate",
                    "px": px,
                    "po": po,
                    "mx": mx,
                    "mo": mo,
                    "current": current,
                    "active": active,
                })
            }
        }
    }
}

#[derive(Clone)]
pub struct HistoryEntry {
    pub state: GameSnapshot,
    pub last_move: Option<MovePos>,
    pub mover_tag: String,
    pub x_win_pct: Option<f64>,
}

#[derive(Clone, Debug)]
pub struct AssistItem {
    pub mv: MovePos,
    pub pct: f64,
    pub reason: String,
    pub visits: Option<u32>,
}

#[derive(Clone, Debug, Default)]
pub struct AnalysisState {
    pub items: Vec<AssistItem>,
    pub rates: (f64, f64, f64), // (X%, Draw%, O%)
    pub loading: bool,
}

pub struct AppState {
    pub screen: Screen,
    pub cfg: AppConfig,
    pub cfg_path: PathBuf,
    pub theme: ThemeKind,
    pub lang: crate::i18n::Lang,
    pub rewind_mode: RewindMode,

    // Menu configuration
    pub menu_tab: MenuTab,
    pub menu_cursor: usize,
    pub num_input: Option<(MenuField, String)>,
    pub board_kind: BoardKind,
    pub play_mode: PlayMode,
    pub human_is_x: bool,
    pub x_engine_idx: usize,
    pub o_engine_idx: usize,
    pub cvc_delay_ms: u64,

    // Native AlphaZero runtime status (probed on startup)
    pub az_info: Option<AzRuntimeInfo>,
    pub az_error: Option<String>,

    // Active game session
    pub history: Vec<HistoryEntry>,
    pub step_idx: usize,
    pub cursor_rc: (usize, usize),
    pub revealed_macros: [bool; 9],
    pub highlight_move: Option<MovePos>,
    pub assistant_enabled: bool,
    pub analysis: AnalysisState,
    pub ai_thinking: bool,
    pub failed_turn: Option<(u64, usize)>,
    pub cvc_paused: bool,
    pub cvc_auto: bool,
    pub history_paused: bool,
    pub next_ai_due: Option<Instant>,
    pub gen: u64,
    pub game_id: u64,
    pub game_started: Option<Instant>,
    pub show_help: bool,
    pub show_native_info: bool,
    pub status_line: String,
    pub status_is_error: bool,
    pub last_move_note: String,
}

impl AppState {
    pub fn new() -> Self {
        let (cfg, cfg_path) = AppConfig::load();
        Self::with_config(cfg, cfg_path)
    }

    pub(crate) fn with_config(mut cfg: AppConfig, cfg_path: PathBuf) -> Self {
        cfg.session.minimax_depth = cfg.session.minimax_depth.clamp(DEPTH_MIN, DEPTH_MAX);
        let theme = ThemeKind::from_str_lossy(&cfg.session.theme);
        let lang = std::env::var("SBA_LANG")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(|s| crate::i18n::Lang::from_str_lossy(&s))
            .unwrap_or_else(|| crate::i18n::Lang::from_str_lossy(&cfg.session.language));
        let rewind_mode = RewindMode::from_str_lossy(&cfg.session.rewind_continue);
        let fresh = GameSnapshot::fresh(BoardKind::Ultimate);
        Self {
            screen: Screen::Menu,
            cfg,
            cfg_path,
            theme,
            lang,
            rewind_mode,
            menu_tab: MenuTab::Play,
            menu_cursor: 0,
            num_input: None,
            board_kind: BoardKind::Ultimate,
            play_mode: PlayMode::PvC,
            human_is_x: true,
            x_engine_idx: 0,
            o_engine_idx: 1, // MCTS+GRAVE default opponent if AZ unavailable
            cvc_delay_ms: 350,
            az_info: None,
            az_error: None,
            history: vec![HistoryEntry {
                state: fresh,
                last_move: None,
                mover_tag: String::from("開局"),
                x_win_pct: Some(50.0),
            }],
            step_idx: 0,
            cursor_rc: (4, 4),
            revealed_macros: [false; 9],
            highlight_move: None,
            assistant_enabled: false,
            analysis: AnalysisState::default(),
            ai_thinking: false,
            failed_turn: None,
            cvc_paused: false,
            cvc_auto: true,
            history_paused: false,
            next_ai_due: None,
            gen: 1,
            game_id: 0,
            game_started: None,
            show_help: false,
            show_native_info: false,
            status_line: String::from(crate::i18n::tr(lang, "menu.status_init")),
            status_is_error: false,
            last_move_note: String::new(),
        }
    }

    pub fn engine_list(&self) -> &'static [&'static str] {
        match self.board_kind {
            BoardKind::Ultimate if self.cfg.engine.experimental_engines => {
                ENGINES_ULTIMATE_EXPERIMENTAL
            }
            BoardKind::Ultimate => ENGINES_ULTIMATE,
            BoardKind::Normal => ENGINES_NORMAL,
        }
    }

    pub fn engine_name_for_side(&self, side: u8) -> &'static str {
        let list = self.engine_list();
        let idx = if side == 0 {
            self.x_engine_idx
        } else {
            self.o_engine_idx
        };
        list[idx % list.len()]
    }

    pub fn opponent_side(&self) -> u8 {
        u8::from(self.human_is_x)
    }

    pub fn toggle_experimental_engines(&mut self) {
        let x_engine = self.engine_name_for_side(0);
        let o_engine = self.engine_name_for_side(1);
        self.cfg.engine.experimental_engines = !self.cfg.engine.experimental_engines;
        let list = self.engine_list();
        let find = |name| list.iter().position(|&engine| engine == name);
        let fallback = find("MCTS+GRAVE").unwrap_or(0);
        self.x_engine_idx = find(x_engine).unwrap_or(fallback);
        self.o_engine_idx = find(o_engine).unwrap_or(fallback);
    }

    pub fn num_input_for(&self, field: MenuField) -> Option<&str> {
        self.num_input
            .as_ref()
            .filter(|(owner, _)| *owner == field)
            .map(|(_, buf)| buf.as_str())
    }

    pub fn is_side_human(&self, side: u8) -> bool {
        match self.play_mode {
            PlayMode::PvP => true,
            PlayMode::CvC => false,
            PlayMode::PvC => (side == 0 && self.human_is_x) || (side == 1 && !self.human_is_x),
        }
    }

    pub fn side_label_for(&self, side: u8) -> String {
        if self.is_side_human(side) {
            String::from(crate::i18n::tr(self.lang, "game.side_human"))
        } else {
            self.engine_name_for_side(side).to_string()
        }
    }

    pub fn is_human_turn(&self) -> bool {
        if self.current_snapshot().is_over() {
            return false;
        }
        match self.play_mode {
            PlayMode::PvP => true,
            PlayMode::CvC => false,
            PlayMode::PvC => {
                let side = self.current_snapshot().current_side();
                (side == 0 && self.human_is_x) || (side == 1 && !self.human_is_x)
            }
        }
    }

    pub fn current_entry(&self) -> &HistoryEntry {
        &self.history[self.step_idx]
    }

    pub fn current_snapshot(&self) -> &GameSnapshot {
        &self.history[self.step_idx].state
    }

    pub fn is_rewound(&self) -> bool {
        self.step_idx + 1 < self.history.len()
    }

    pub fn start_new_game(&mut self) {
        self.game_id = self.game_id.wrapping_add(1);
        self.game_started = Some(Instant::now());
        let fresh = GameSnapshot::fresh(self.board_kind);
        self.history = vec![HistoryEntry {
            state: fresh,
            last_move: None,
            mover_tag: String::from("開局"),
            x_win_pct: Some(50.0),
        }];
        self.step_idx = 0;
        self.cursor_rc = match self.board_kind {
            BoardKind::Ultimate => (4, 4),
            BoardKind::Normal => (1, 1),
        };
        self.revealed_macros = [false; 9];
        self.highlight_move = None;
        self.analysis = AnalysisState::default();
        self.ai_thinking = false;
        self.cvc_paused = self.play_mode == PlayMode::CvC && !self.cvc_auto;
        self.history_paused = false;
        self.failed_turn = None;
        self.next_ai_due = None;
        self.gen = self.gen.wrapping_add(1);
        self.last_move_note.clear();
        self.status_is_error = false;
        self.status_line = format!(
            "{} | {} | {}",
            crate::i18n::tr(self.lang, "game.new_started"),
            self.board_kind.label(),
            self.play_mode.label()
        );
        self.screen = Screen::Game;

        let x_player = if self.is_side_human(0) {
            "Human"
        } else {
            self.engine_name_for_side(0)
        };
        let o_player = if self.is_side_human(1) {
            "Human"
        } else {
            self.engine_name_for_side(1)
        };
        let uses_az = x_player == "AlphaZero" || o_player == "AlphaZero";
        let az_label = if uses_az {
            self.az_info.as_ref().map(AzRuntimeInfo::short_label)
        } else {
            None
        };
        eventlog::log_game_start(
            self.cfg.session.event_log,
            self.game_id,
            self.board_kind,
            self.play_mode,
            x_player,
            o_player,
            self.cfg.session.mcts_budget,
            self.cfg.session.minimax_depth,
            az_label.as_deref(),
        );
    }

    /// Apply a move at `step_idx`, honouring D88 Replay/Research semantics:
    /// if rewound in `Replay` mode and the move equals the recorded next move,
    /// advance without truncating history; otherwise truncate and branch.
    pub fn play_move(&mut self, mv: MovePos, mover_tag: String) -> Result<(), &'static str> {
        let before = self.current_snapshot().clone();
        let side = before.current_char();
        let enabled = self.cfg.session.event_log;

        if self.is_rewound()
            && self.rewind_mode == RewindMode::Replay
            && self.history[self.step_idx + 1].last_move == Some(mv)
        {
            self.step_idx += 1;
            self.highlight_move = None;
            self.cursor_rc = mv.to_global_rc();
            self.gen = self.gen.wrapping_add(1);
            self.ai_thinking = false;
            self.history_paused = false;
            self.status_is_error = false;
            let after = self.current_snapshot().clone();
            let active_macro = match &after {
                GameSnapshot::Ultimate(u) => Some(u.to_c_parts().3),
                GameSnapshot::Normal(_) => None,
            };
            eventlog::log_move(
                enabled,
                self.game_id,
                self.step_idx,
                side,
                self.board_kind,
                mv,
                true,
                active_macro,
            );
            eventlog::log_macro_events(
                enabled,
                self.game_id,
                self.step_idx,
                &before,
                &after,
                mv,
                true,
            );
            if after.is_over() {
                self.status_line = match after.result_code() {
                    1 => String::from(crate::i18n::tr(self.lang, "game.over_x")),
                    2 => String::from(crate::i18n::tr(self.lang, "game.over_o")),
                    _ => String::from(crate::i18n::tr(self.lang, "game.over_draw")),
                };
            } else {
                self.status_line = format!(
                    "{} {}: {}",
                    crate::i18n::tr(self.lang, "game.replayed"),
                    self.step_idx,
                    mv.label()
                );
            }
            return Ok(());
        }
        let next = before.apply(mv)?;
        if self.is_rewound() {
            self.history.truncate(self.step_idx + 1);
            self.revealed_macros = [false; 9];
        }
        self.history.push(HistoryEntry {
            state: next,
            last_move: Some(mv),
            mover_tag,
            x_win_pct: None,
        });
        self.step_idx = self.history.len() - 1;
        self.highlight_move = None;
        self.cursor_rc = mv.to_global_rc();
        self.gen = self.gen.wrapping_add(1);
        self.ai_thinking = false;
        self.history_paused = false;
        self.status_is_error = false;
        let after = self.current_snapshot().clone();
        let active_macro = match &after {
            GameSnapshot::Ultimate(u) => Some(u.to_c_parts().3),
            GameSnapshot::Normal(_) => None,
        };
        eventlog::log_move(
            enabled,
            self.game_id,
            self.step_idx,
            side,
            self.board_kind,
            mv,
            false,
            active_macro,
        );
        eventlog::log_macro_events(
            enabled,
            self.game_id,
            self.step_idx,
            &before,
            &after,
            mv,
            false,
        );
        if after.is_over() {
            let duration_ms = self.game_started.map(|t| t.elapsed().as_secs_f64() * 1e3);
            eventlog::log_game_end(
                enabled,
                self.game_id,
                self.board_kind,
                self.play_mode,
                after.result_code(),
                self.step_idx,
                duration_ms,
                &after,
            );
            self.status_line = match after.result_code() {
                1 => String::from(crate::i18n::tr(self.lang, "game.over_x")),
                2 => String::from(crate::i18n::tr(self.lang, "game.over_o")),
                _ => String::from(crate::i18n::tr(self.lang, "game.over_draw")),
            };
        } else {
            self.status_line = format!(
                "{} {} {} -> {} {}",
                crate::i18n::tr(self.lang, "game.move_applied"),
                self.step_idx,
                mv.label(),
                crate::i18n::tr(self.lang, "game.turn_of"),
                after.current_char()
            );
        }
        Ok(())
    }

    pub fn step_history(&mut self, target: usize) {
        let clamped = target.min(self.history.len().saturating_sub(1));
        if clamped == self.step_idx {
            return;
        }
        self.step_idx = clamped;
        self.highlight_move = None;
        self.ai_thinking = false;
        self.history_paused = self.play_mode == PlayMode::PvC && self.is_rewound();
        self.gen = self.gen.wrapping_add(1);
        // D90: place cursor on the next recorded move when rewound
        if let Some(next_mv) = self
            .history
            .get(self.step_idx + 1)
            .and_then(|e| e.last_move)
        {
            self.cursor_rc = next_mv.to_global_rc();
        } else if let Some(cur_mv) = self.history[self.step_idx].last_move {
            self.cursor_rc = cur_mv.to_global_rc();
        }
        self.status_is_error = false;
        self.status_line = format!(
            "{}: {} / {} ({})",
            crate::i18n::tr(self.lang, "game.history_view"),
            self.step_idx,
            self.history.len() - 1,
            self.rewind_mode.as_str()
        );
    }

    pub fn undo_turn(&mut self) {
        if self.step_idx == 0 {
            return;
        }
        let side_is_human = self.is_side_human(self.current_snapshot().current_side());
        let back = if self.play_mode == PlayMode::PvC && self.step_idx >= 2 && side_is_human {
            2
        } else {
            1
        };
        let target = self.step_idx.saturating_sub(back);
        self.step_history(target);
    }

    pub fn toggle_reveal_all(&mut self) {
        let any_hidden = self.revealed_macros.iter().any(|&r| !r);
        self.revealed_macros = [any_hidden; 9];
    }

    pub fn move_cursor(&mut self, dr: isize, dc: isize) {
        let max_rc = match self.board_kind {
            BoardKind::Ultimate => 8isize,
            BoardKind::Normal => 2isize,
        };
        let nr = (self.cursor_rc.0 as isize + dr).clamp(0, max_rc) as usize;
        let nc = (self.cursor_rc.1 as isize + dc).clamp(0, max_rc) as usize;
        self.cursor_rc = (nr, nc);
    }
}
