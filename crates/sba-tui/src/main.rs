// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! SBA Native Rust TUI (Phase 1).
//!
//! Links `sba-game` and `sba-engine` directly in-process for all classic C
//! search engines and real-time AI assistant analysis, and talks to the
//! existing `sba_debug serve` subprocess over stdio for native Vulkan
//! AlphaZero inference.

mod az;
mod eventlog;
mod state;
mod theme;
mod ui;

pub use sba_engine::{config, i18n};
mod worker;

use crate::state::{
    AppState, BoardKind, GameSnapshot, MenuTab, MovePos, PlayMode, RewindMode, Screen,
};
use crate::ui::menu::{
    frac_to_budget, visible_fields, MenuField, BUDGET_MAX, BUDGET_MIN, BUDGET_PRESETS, DEPTH_MAX,
    DEPTH_MIN,
};
use crate::ui::{GameHitboxes, MenuHitAction, MenuHitboxes, UiHitboxes};
use crate::worker::{WorkerReq, WorkerResp};
use crossterm::event::{
    self, DisableMouseCapture, EnableMouseCapture, Event, KeyCode, KeyEvent, KeyEventKind,
    KeyModifiers, MouseButton, MouseEvent, MouseEventKind,
};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use ratatui::backend::CrosstermBackend;
use ratatui::Terminal;
use std::io::{self, Stdout};
use std::sync::mpsc::Sender;
use std::time::{Duration, Instant};

const WORKER_PRESETS: &[i64] = &[-1, 0, 2, 4, 8, 16]; // -1 = multithreaded off

struct TermGuard;

impl TermGuard {
    fn enter() -> io::Result<Self> {
        enable_raw_mode()?;
        execute!(io::stdout(), EnterAlternateScreen, EnableMouseCapture)?;
        Ok(Self)
    }
}

impl Drop for TermGuard {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
        let _ = execute!(io::stdout(), LeaveAlternateScreen, DisableMouseCapture);
    }
}

fn install_panic_hook() {
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let _ = disable_raw_mode();
        let _ = execute!(io::stdout(), LeaveAlternateScreen, DisableMouseCapture);
        prev(info);
    }));
}

fn main() -> io::Result<()> {
    install_panic_hook();
    let guard = TermGuard::enter()?;
    let backend = CrosstermBackend::new(io::stdout());
    let mut terminal = Terminal::new(backend)?;
    terminal.clear()?;

    let res = run_app(&mut terminal);
    let _ = terminal.show_cursor();
    // Restore terminal raw mode & alternate screen BEFORE blocking on worker shutdown.
    drop(guard);
    match res {
        Ok(worker_handle) => {
            let _ = worker_handle.join();
            Ok(())
        }
        Err(e) => Err(e),
    }
}

fn run_app(
    terminal: &mut Terminal<CrosstermBackend<Stdout>>,
) -> io::Result<std::thread::JoinHandle<()>> {
    let mut app = AppState::new();
    let (tx_req, rx_resp, worker_handle) = worker::spawn_worker();
    let _ = tx_req.send(WorkerReq::ProbeAz);

    let mut last_hitboxes: Option<UiHitboxes> = None;
    let mut prev_screen = app.screen;

    loop {
        if app.screen != prev_screen {
            terminal.clear()?;
            prev_screen = app.screen;
        }
        // 1. Drain completed background worker responses
        while let Ok(resp) = rx_resp.try_recv() {
            handle_worker_resp(&mut app, &tx_req, resp);
        }

        // 2. Auto-advance AI turn (or Replay recorded next move)
        maybe_drive_ai(&mut app, &tx_req);

        // 3. Render current frame
        terminal.draw(|frame| {
            last_hitboxes = Some(ui::draw(frame, &app));
        })?;

        // 4. Poll terminal input (30 ms cadence keeps UI responsive while AI thinks)
        if event::poll(Duration::from_millis(30))? {
            match event::read()? {
                Event::Key(key) if key.kind == KeyEventKind::Press => {
                    if handle_key(&mut app, &tx_req, key) {
                        break;
                    }
                }
                Event::Mouse(me) => match last_hitboxes.clone() {
                    Some(UiHitboxes::Menu(mh)) if app.screen == Screen::Menu => {
                        handle_menu_mouse(&mut app, &tx_req, me, mh);
                    }
                    Some(UiHitboxes::Game(gh)) if app.screen == Screen::Game => {
                        handle_mouse(&mut app, &tx_req, me, Some(gh));
                    }
                    _ => {}
                },
                _ => {}
            }
        }
    }

    let _ = tx_req.send(WorkerReq::Shutdown);
    Ok(worker_handle)
}

fn trigger_analysis(app: &mut AppState, tx_req: &Sender<WorkerReq>) {
    if !app.assistant_enabled {
        app.analysis.items.clear();
        app.analysis.loading = false;
        return;
    }
    app.analysis.loading = true;
    let _ = tx_req.send(WorkerReq::Analyze {
        gen: app.gen,
        step_idx: app.step_idx,
        snapshot: app.current_snapshot().clone(),
        cfg: app.cfg.clone(),
    });
}

fn start_game(app: &mut AppState, tx_req: &Sender<WorkerReq>) {
    commit_num_input(app);
    let _ = tx_req.send(WorkerReq::ResetCaches);
    app.start_new_game();
    if app.play_mode == PlayMode::CvC {
        app.next_ai_due = Some(Instant::now() + Duration::from_millis(200));
    }
    trigger_analysis(app, tx_req);
}

fn handle_worker_resp(app: &mut AppState, tx_req: &Sender<WorkerReq>, resp: WorkerResp) {
    match resp {
        WorkerResp::AzStatus { info, error } => {
            if let Some(ref err) = error {
                eventlog::log_error(app.cfg.session.event_log, "alphazero", err);
            }
            app.az_info = info;
            app.az_error = error;
        }
        WorkerResp::EngineMove {
            gen,
            mv,
            elapsed_ms,
            note,
        } => {
            if gen != app.gen || app.screen != Screen::Game {
                return;
            }
            app.ai_thinking = false;
            match mv {
                Ok(m) => {
                    let side = app.current_snapshot().current_side();
                    let mover = format!(
                        "{} ({})",
                        app.current_snapshot().current_char(),
                        app.engine_name_for_side(side)
                    );
                    app.last_move_note = format!("{note} | {elapsed_ms:.0} ms");
                    if let Err(err) = app.play_move(m, mover) {
                        eventlog::log_error(app.cfg.session.event_log, "move", err);
                        app.status_is_error = true;
                        app.status_line = format!("落子失敗：{err}");
                        app.failed_turn = Some((app.gen, app.step_idx));
                        if app.play_mode == PlayMode::CvC {
                            app.cvc_paused = true;
                        }
                    } else {
                        if app.play_mode == PlayMode::CvC && !app.current_snapshot().is_over() {
                            app.next_ai_due =
                                Some(Instant::now() + Duration::from_millis(app.cvc_delay_ms));
                        }
                        trigger_analysis(app, tx_req);
                    }
                }
                Err(err) => {
                    eventlog::log_error(app.cfg.session.event_log, "ai_worker", &err);
                    app.status_is_error = true;
                    app.status_line = format!("引擎錯誤：{err}");
                    app.failed_turn = Some((app.gen, app.step_idx));
                    if app.play_mode == PlayMode::CvC {
                        app.cvc_paused = true;
                    }
                }
            }
        }
        WorkerResp::Analyze {
            gen,
            step_idx,
            items,
            rates,
        } => {
            if gen != app.gen {
                return;
            }
            app.analysis.items = items;
            app.analysis.rates = rates;
            app.analysis.loading = false;
            if let Some(entry) = app.history.get_mut(step_idx) {
                entry.x_win_pct = Some(rates.0);
            }
        }
    }
}

fn maybe_drive_ai(app: &mut AppState, tx_req: &Sender<WorkerReq>) {
    if app.screen != Screen::Game || app.ai_thinking || app.current_snapshot().is_over() {
        return;
    }
    if app.failed_turn == Some((app.gen, app.step_idx)) {
        return;
    }
    if app.is_human_turn() {
        return;
    }
    if app.play_mode == PlayMode::CvC && app.cvc_paused {
        return;
    }
    if app.play_mode == PlayMode::PvC && app.history_paused {
        return;
    }
    if let Some(due) = app.next_ai_due {
        if Instant::now() < due {
            return;
        }
    }

    // D88 Replay mode: when rewound in Replay mode, step through the recorded
    // game rather than launching a fresh search.
    if app.is_rewound() && app.rewind_mode == RewindMode::Replay {
        if let Some(next_mv) = app.history.get(app.step_idx + 1).and_then(|e| e.last_move) {
            let tag = app.history[app.step_idx + 1].mover_tag.clone();
            if app.play_move(next_mv, tag).is_ok() {
                app.next_ai_due = Some(Instant::now() + Duration::from_millis(app.cvc_delay_ms));
                trigger_analysis(app, tx_req);
            }
        }
        return;
    }

    app.next_ai_due = None;
    app.ai_thinking = true;
    let side = app.current_snapshot().current_side();
    let ai_type = app.engine_name_for_side(side).to_string();
    let _ = tx_req.send(WorkerReq::EngineMove {
        gen: app.gen,
        snapshot: app.current_snapshot().clone(),
        ai_type,
        cfg: app.cfg.clone(),
    });
}

fn handle_key(app: &mut AppState, tx_req: &Sender<WorkerReq>, key: KeyEvent) -> bool {
    if key.modifiers.contains(KeyModifiers::CONTROL)
        && matches!(key.code, KeyCode::Char('c') | KeyCode::Char('C'))
    {
        return true;
    }
    match app.screen {
        Screen::Menu => handle_menu_key(app, tx_req, key),
        Screen::Game => handle_game_key(app, tx_req, key),
    }
}

fn commit_num_input(app: &mut AppState) {
    let Some((field, buf)) = app.num_input.take() else {
        return;
    };
    if buf.is_empty() {
        return;
    }
    match field {
        MenuField::MctsBudget => {
            if let Ok(v) = buf.parse::<u32>() {
                app.cfg.session.mcts_budget = v.clamp(BUDGET_MIN, BUDGET_MAX);
            }
        }
        MenuField::MinimaxDepth => {
            if let Ok(v) = buf.parse::<i32>() {
                app.cfg.session.minimax_depth = v.clamp(DEPTH_MIN, DEPTH_MAX);
            }
        }
        MenuField::AssistantSims => {
            if let Ok(v) = buf.parse::<u32>() {
                app.cfg.engine.assistant_sims = v.clamp(200, 10000);
            }
        }
        MenuField::ProTimeMs => {
            if let Ok(v) = buf.parse::<i64>() {
                app.cfg.engine.pro_time_ms = v.clamp(500, 60000);
            }
        }
        _ => {}
    }
}

fn save_tui_config(app: &mut AppState) {
    commit_num_input(app);
    match app.cfg.save_to(&app.cfg_path) {
        Ok(()) => {
            app.status_is_error = false;
            app.status_line = format!(
                "{} {}",
                crate::i18n::tr(app.lang, "menu.saved_ok"),
                app.cfg_path.display()
            );
        }
        Err(e) => {
            app.status_is_error = true;
            app.status_line = format!("{} {e}", crate::i18n::tr(app.lang, "menu.saved_err"));
        }
    }
}

fn handle_menu_key(app: &mut AppState, tx_req: &Sender<WorkerReq>, key: KeyEvent) -> bool {
    let fields = visible_fields(app);
    let count = fields.len();
    app.menu_cursor = app.menu_cursor.min(count.saturating_sub(1));
    let active_field = fields[app.menu_cursor];
    if app
        .num_input
        .as_ref()
        .is_some_and(|(field, _)| *field != active_field)
    {
        commit_num_input(app);
    }
    let numeric_field = matches!(
        active_field,
        MenuField::MctsBudget
            | MenuField::MinimaxDepth
            | MenuField::AssistantSims
            | MenuField::ProTimeMs
    );

    if numeric_field {
        match key.code {
            KeyCode::Char(c) if c.is_ascii_digit() => {
                let max_len = match active_field {
                    MenuField::MinimaxDepth => 2,
                    _ => 5,
                };
                let (_, buf) = app
                    .num_input
                    .get_or_insert_with(|| (active_field, String::new()));
                if buf.len() < max_len {
                    buf.push(c);
                }
                return false;
            }
            KeyCode::Backspace if app.num_input.is_some() => {
                if let Some((_, buf)) = &mut app.num_input {
                    buf.pop();
                    if buf.is_empty() {
                        app.num_input = None;
                    }
                }
                return false;
            }
            KeyCode::Esc if app.num_input.is_some() => {
                app.num_input = None;
                return false;
            }
            KeyCode::Enter if app.num_input.is_some() => {
                commit_num_input(app);
                return false;
            }
            _ => {}
        }
    }

    match key.code {
        KeyCode::Char('q') | KeyCode::Char('Q') | KeyCode::F(10) => return true,
        KeyCode::Tab => {
            commit_num_input(app);
            app.menu_tab = app.menu_tab.toggle();
            app.menu_cursor = 0;
        }
        KeyCode::Up | KeyCode::Char('w') | KeyCode::Char('k') => {
            commit_num_input(app);
            app.menu_cursor = (app.menu_cursor + count - 1) % count;
        }
        KeyCode::Down | KeyCode::Char('s') | KeyCode::Char('j') => {
            commit_num_input(app);
            app.menu_cursor = (app.menu_cursor + 1) % count;
        }
        KeyCode::Left | KeyCode::Char('a') | KeyCode::Char('h') => {
            adjust_menu_field(app, active_field, -1);
        }
        KeyCode::Right | KeyCode::Char('d') | KeyCode::Char('l') | KeyCode::Char(' ') => {
            if active_field == MenuField::StartGame {
                start_game(app, tx_req);
            } else if active_field == MenuField::SaveSettings {
                save_tui_config(app);
            } else {
                adjust_menu_field(app, active_field, 1);
            }
        }
        KeyCode::Enter => {
            if app.show_native_info {
                app.show_native_info = false;
            } else if active_field == MenuField::SaveSettings {
                save_tui_config(app);
            } else if app.menu_tab == MenuTab::Settings {
                app.menu_tab = MenuTab::Play;
                app.menu_cursor = 0;
            } else {
                start_game(app, tx_req);
            }
        }
        KeyCode::Char('n' | 'N') => {
            commit_num_input(app);
            app.show_native_info = !app.show_native_info;
        }
        KeyCode::Esc if app.show_native_info => {
            app.show_native_info = false;
        }
        KeyCode::Char('S') => {
            save_tui_config(app);
        }
        _ => {}
    }
    false
}

fn adjust_menu_field(app: &mut AppState, field: MenuField, delta: isize) {
    commit_num_input(app);
    let eng_len = app.engine_list().len();
    match field {
        MenuField::BoardKind => {
            // Visual order: left = Normal 3x3, right = Ultimate 9x9
            let next = if delta < 0 {
                BoardKind::Normal
            } else {
                BoardKind::Ultimate
            };
            if app.board_kind != next {
                app.board_kind = next;
                let new_len = app.engine_list().len();
                app.x_engine_idx %= new_len;
                app.o_engine_idx %= new_len;
            }
        }
        MenuField::PlayMode => {
            // Visual order: PvP -> PvC -> CvC (Left moves left, Right moves right)
            app.play_mode = if delta >= 0 {
                app.play_mode.next()
            } else {
                app.play_mode.prev()
            };
            let new_count = visible_fields(app).len();
            app.menu_cursor = app.menu_cursor.min(new_count.saturating_sub(1));
        }
        MenuField::HumanSide => {
            // Visual order: left = Human X (true), right = Computer X / Human O (false)
            app.human_is_x = delta < 0;
        }
        MenuField::OpponentEngine => {
            let slot = if app.opponent_side() == 1 {
                &mut app.o_engine_idx
            } else {
                &mut app.x_engine_idx
            };
            *slot = ((*slot as isize + delta).rem_euclid(eng_len as isize)) as usize;
        }
        MenuField::XEngine => {
            app.x_engine_idx =
                ((app.x_engine_idx as isize + delta).rem_euclid(eng_len as isize)) as usize;
        }
        MenuField::OEngine => {
            app.o_engine_idx =
                ((app.o_engine_idx as isize + delta).rem_euclid(eng_len as isize)) as usize;
        }
        MenuField::MctsBudget => {
            let cur = BUDGET_PRESETS
                .iter()
                .position(|&b| b >= app.cfg.session.mcts_budget)
                .unwrap_or(3);
            let next =
                (cur as isize + delta).clamp(0, (BUDGET_PRESETS.len() - 1) as isize) as usize;
            app.cfg.session.mcts_budget = BUDGET_PRESETS[next];
        }
        MenuField::MinimaxDepth => {
            let next = (app.cfg.session.minimax_depth as isize + delta)
                .clamp(DEPTH_MIN as isize, DEPTH_MAX as isize) as i32;
            app.cfg.session.minimax_depth = next;
        }
        MenuField::Workers => {
            let cur_val = if !app.cfg.engine.multithreaded {
                -1
            } else {
                app.cfg.engine.workers
            };
            let idx = WORKER_PRESETS
                .iter()
                .position(|&w| w == cur_val)
                .unwrap_or(0);
            let next = (idx as isize + delta).rem_euclid(WORKER_PRESETS.len() as isize) as usize;
            let val = WORKER_PRESETS[next];
            if val < 0 {
                app.cfg.engine.multithreaded = false;
            } else {
                app.cfg.engine.multithreaded = true;
                app.cfg.engine.workers = val;
            }
        }
        MenuField::CvcSpeed => {
            let next = (app.cvc_delay_ms as isize + delta * 100).clamp(100, 1000) as u64;
            app.cvc_delay_ms = next;
        }
        MenuField::CvcAuto => {
            app.cvc_auto = !app.cvc_auto;
        }
        MenuField::Assistant => {
            // Cycle: OFF -> MCTS -> AlphaZero -> OFF
            let is_az = app
                .cfg
                .engine
                .assistant_engine
                .eq_ignore_ascii_case("AlphaZero");
            if delta >= 0 {
                if !app.assistant_enabled {
                    app.assistant_enabled = true;
                    app.cfg.engine.assistant_engine = String::from("MCTS");
                } else if !is_az {
                    app.cfg.engine.assistant_engine = String::from("AlphaZero");
                } else {
                    app.assistant_enabled = false;
                }
            } else if !app.assistant_enabled {
                app.assistant_enabled = true;
                app.cfg.engine.assistant_engine = String::from("AlphaZero");
            } else if is_az {
                app.cfg.engine.assistant_engine = String::from("MCTS");
            } else {
                app.assistant_enabled = false;
            }
        }
        MenuField::AssistantSims => {
            let cur = app.cfg.engine.assistant_sims as isize;
            app.cfg.engine.assistant_sims = (cur + delta * 200).clamp(200, 10000) as u32;
        }
        MenuField::TreeReuse => {
            app.cfg.engine.tree_reuse = !app.cfg.engine.tree_reuse;
        }
        MenuField::OpeningBook => {
            app.cfg.engine.opening_book = !app.cfg.engine.opening_book;
        }
        MenuField::MicroTablebase => {
            app.cfg.engine.micro_tablebase = !app.cfg.engine.micro_tablebase;
        }
        MenuField::RolloutHeuristic => {
            app.cfg.engine.rollout_heuristic = !app.cfg.engine.rollout_heuristic;
        }
        MenuField::ProTimeMs => {
            let cur = app.cfg.engine.pro_time_ms as isize;
            app.cfg.engine.pro_time_ms = (cur + delta * 1000).clamp(500, 60000) as i64;
        }
        MenuField::ExperimentalEngines => {
            app.toggle_experimental_engines();
        }
        MenuField::RewindMode => {
            app.rewind_mode = app.rewind_mode.toggle();
            app.cfg.session.rewind_continue = app.rewind_mode.as_str().to_string();
        }
        MenuField::Theme => {
            app.theme = if delta >= 0 {
                app.theme.next()
            } else {
                app.theme.next().next()
            };
            app.cfg.session.theme = app.theme.as_str().to_string();
        }
        MenuField::Language => {
            app.lang = if delta >= 0 {
                app.lang.next()
            } else {
                app.lang.prev()
            };
            app.cfg.session.language = String::from(app.lang.as_code());
            app.status_line = String::from(crate::i18n::tr(app.lang, "menu.status_init"));
        }
        MenuField::StartGame | MenuField::SaveSettings => {}
    }
}

fn handle_game_key(app: &mut AppState, tx_req: &Sender<WorkerReq>, key: KeyEvent) -> bool {
    if app.show_help {
        if matches!(
            key.code,
            KeyCode::Esc
                | KeyCode::F(1)
                | KeyCode::Char('?')
                | KeyCode::Char('h')
                | KeyCode::Char('H')
                | KeyCode::Char('q')
                | KeyCode::Char('Q')
        ) {
            app.show_help = false;
        }
        return false;
    }
    match key.code {
        KeyCode::Char('?') | KeyCode::F(1) | KeyCode::Char('h') | KeyCode::Char('H') => {
            app.show_help = !app.show_help;
        }
        KeyCode::Char('q') | KeyCode::Char('Q') | KeyCode::F(10) => return true,
        KeyCode::Esc => {
            app.screen = Screen::Menu;
            app.ai_thinking = false;
            app.gen = app.gen.wrapping_add(1);
            app.status_is_error = false;
            app.status_line = String::from(crate::i18n::tr(app.lang, "menu.status_back"));
        }
        KeyCode::Up | KeyCode::Char('w') | KeyCode::Char('W') => app.move_cursor(-1, 0),
        KeyCode::Down | KeyCode::Char('s') | KeyCode::Char('S') => app.move_cursor(1, 0),
        KeyCode::Left | KeyCode::Char('a') => app.move_cursor(0, -1),
        KeyCode::Right | KeyCode::Char('d') | KeyCode::Char('D') => app.move_cursor(0, 1),
        KeyCode::Char(' ') | KeyCode::Enter => {
            try_human_move(app, tx_req, app.cursor_rc);
        }
        KeyCode::Char(c @ '1'..='5') => {
            let idx = (c as u8 - b'1') as usize;
            if let Some(item) = app.analysis.items.get(idx).cloned() {
                app.highlight_move = Some(item.mv);
                app.cursor_rc = item.mv.to_global_rc();
                app.status_is_error = false;
                app.status_line = format!(
                    "推薦 #{}: {} ({:.0}%) | {}",
                    idx + 1,
                    item.mv.label(),
                    item.pct,
                    item.reason
                );
            }
        }
        KeyCode::Char('[') => {
            app.step_history(app.step_idx.saturating_sub(1));
            trigger_analysis(app, tx_req);
        }
        KeyCode::Char(']') => {
            app.step_history(app.step_idx + 1);
            trigger_analysis(app, tx_req);
        }
        KeyCode::Home => {
            app.step_history(0);
            trigger_analysis(app, tx_req);
        }
        KeyCode::End => {
            app.step_history(app.history.len().saturating_sub(1));
            trigger_analysis(app, tx_req);
        }
        KeyCode::Char('b') | KeyCode::Char('B') => {
            app.undo_turn();
            trigger_analysis(app, tx_req);
        }
        KeyCode::Char('p') | KeyCode::Char('P') => {
            if app.play_mode == PlayMode::CvC {
                app.cvc_paused = !app.cvc_paused;
                app.status_is_error = false;
                app.status_line = if app.cvc_paused {
                    format!("CvC: {} (P)", i18n::tr(app.lang, "game.paused"))
                } else {
                    format!("CvC: {}", i18n::tr(app.lang, "game.btn_resume"))
                };
            } else if app.play_mode == PlayMode::PvC && app.history_paused {
                app.history_paused = false;
                app.status_is_error = false;
                app.status_line = i18n::tr(app.lang, "game.btn_resume").to_string();
            }
        }
        KeyCode::Char('r') | KeyCode::Char('R') => {
            app.toggle_reveal_all();
        }
        KeyCode::Char('A') | KeyCode::Tab => {
            toggle_assistant(app, tx_req);
        }
        KeyCode::Char('t') | KeyCode::Char('T') => {
            app.theme = app.theme.next();
            app.cfg.session.theme = app.theme.as_str().to_string();
        }
        KeyCode::Char('n') | KeyCode::Char('N') => {
            start_game(app, tx_req);
        }
        KeyCode::Char('-') | KeyCode::Char('_') if app.play_mode == PlayMode::CvC => {
            app.cvc_delay_ms = (app.cvc_delay_ms as isize - 100).clamp(100, 1000) as u64;
            app.status_is_error = false;
            app.status_line = format!("CvC: {:.1}s", app.cvc_delay_ms as f64 / 1000.0);
        }
        KeyCode::Char('+') | KeyCode::Char('=') if app.play_mode == PlayMode::CvC => {
            app.cvc_delay_ms = (app.cvc_delay_ms as isize + 100).clamp(100, 1000) as u64;
            app.status_is_error = false;
            app.status_line = format!("CvC: {:.1}s", app.cvc_delay_ms as f64 / 1000.0);
        }
        _ => {}
    }
    false
}

fn toggle_assistant(app: &mut AppState, tx_req: &Sender<WorkerReq>) {
    app.assistant_enabled = !app.assistant_enabled;
    if !app.assistant_enabled {
        app.highlight_move = None;
    }
    trigger_analysis(app, tx_req);
}

fn rect_hit(r: ratatui::layout::Rect, x: u16, y: u16) -> bool {
    x >= r.x && x < r.x + r.width && y >= r.y && y < r.y + r.height
}

fn handle_menu_mouse(
    app: &mut AppState,
    tx_req: &Sender<WorkerReq>,
    me: MouseEvent,
    mh: MenuHitboxes,
) {
    let fields = visible_fields(app);
    let count = fields.len();
    match me.kind {
        MouseEventKind::ScrollUp => {
            commit_num_input(app);
            app.menu_cursor = (app.menu_cursor + count - 1) % count;
            return;
        }
        MouseEventKind::ScrollDown => {
            commit_num_input(app);
            app.menu_cursor = (app.menu_cursor + 1) % count;
            return;
        }
        MouseEventKind::Down(MouseButton::Left) | MouseEventKind::Down(MouseButton::Right) => {
            if app.show_native_info {
                app.show_native_info = false;
                return;
            }
        }
        _ => return,
    }
    let delta = if matches!(me.kind, MouseEventKind::Down(MouseButton::Right)) {
        -1isize
    } else {
        1isize
    };
    let (x, y) = (me.column, me.row);

    // 1. Check exact sub-control hitboxes (radio options, sliders, < / > arrows, Start / Save)
    for (rect, field, action) in mh.actions {
        if rect_hit(rect, x, y) {
            commit_num_input(app);
            if let Some(idx) = fields.iter().position(|&f| f == field) {
                app.menu_cursor = idx;
            }
            match action {
                MenuHitAction::SetTab(tab) => {
                    app.menu_tab = tab;
                    app.menu_cursor = 0;
                }
                MenuHitAction::SetBoardKind(k) => {
                    if app.board_kind != k {
                        app.board_kind = k;
                        let new_len = app.engine_list().len();
                        app.x_engine_idx %= new_len;
                        app.o_engine_idx %= new_len;
                    }
                }
                MenuHitAction::SetPlayMode(m) => {
                    app.play_mode = m;
                    let new_count = visible_fields(app).len();
                    app.menu_cursor = app.menu_cursor.min(new_count.saturating_sub(1));
                }
                MenuHitAction::SetHumanSide(is_x) => {
                    app.human_is_x = is_x;
                }
                MenuHitAction::AdjustField(f, d) => {
                    adjust_menu_field(app, f, d);
                }
                MenuHitAction::SetSliderFrac(f, frac) => match f {
                    MenuField::MctsBudget => {
                        app.cfg.session.mcts_budget = frac_to_budget(frac);
                    }
                    MenuField::MinimaxDepth => {
                        app.cfg.session.minimax_depth = (DEPTH_MIN as f64
                            + frac.clamp(0.0, 1.0) * (DEPTH_MAX - DEPTH_MIN) as f64)
                            .round() as i32;
                    }
                    MenuField::AssistantSims => {
                        let v = (200.0 + frac.clamp(0.0, 1.0) * 9800.0) / 200.0;
                        app.cfg.engine.assistant_sims =
                            ((v.round() as u32) * 200).clamp(200, 10000);
                    }
                    MenuField::CvcSpeed => {
                        let steps = (frac.clamp(0.0, 1.0) * 9.0).round() as u64;
                        app.cvc_delay_ms = 100 + steps * 100;
                    }
                    _ => {}
                },
                MenuHitAction::StartGame => start_game(app, tx_req),
                MenuHitAction::SaveConfig => save_tui_config(app),
            }
            return;
        }
    }

    // 2. Fallback: clicking anywhere else on a row selects & cycles it
    for (rect, field) in mh.rows {
        if rect_hit(rect, x, y) {
            commit_num_input(app);
            if let Some(idx) = fields.iter().position(|&f| f == field) {
                app.menu_cursor = idx;
            }
            if field == MenuField::StartGame {
                start_game(app, tx_req);
            } else if field == MenuField::SaveSettings {
                save_tui_config(app);
            } else if matches!(field, MenuField::BoardKind | MenuField::HumanSide) {
                let d = match field {
                    MenuField::BoardKind => {
                        if app.board_kind == BoardKind::Normal {
                            1
                        } else {
                            -1
                        }
                    }
                    MenuField::HumanSide => {
                        if app.human_is_x {
                            1
                        } else {
                            -1
                        }
                    }
                    _ => delta,
                };
                adjust_menu_field(app, field, d);
            } else {
                adjust_menu_field(app, field, delta);
            }
            return;
        }
    }
}

fn handle_mouse(
    app: &mut AppState,
    tx_req: &Sender<WorkerReq>,
    me: MouseEvent,
    hitboxes: Option<GameHitboxes>,
) {
    if app.show_help {
        if matches!(me.kind, MouseEventKind::Down(_)) {
            app.show_help = false;
        }
        return;
    }
    let Some(hb) = hitboxes else { return };
    let (x, y) = (me.column, me.row);

    // Mouse wheel over History sidebar steps backward/forward through history
    if matches!(
        me.kind,
        MouseEventKind::ScrollUp | MouseEventKind::ScrollDown
    ) && rect_hit(hb.history_area, x, y)
    {
        if matches!(me.kind, MouseEventKind::ScrollUp) {
            app.step_history(app.step_idx.saturating_sub(1));
        } else {
            app.step_history(app.step_idx + 1);
        }
        trigger_analysis(app, tx_req);
        return;
    }

    if let MouseEventKind::Down(MouseButton::Left) = me.kind {
        if rect_hit(hb.btn_new, x, y) || hb.btn_again.is_some_and(|r| rect_hit(r, x, y)) {
            start_game(app, tx_req);
            return;
        }
        if rect_hit(hb.btn_theme, x, y) {
            app.theme = app.theme.next();
            app.cfg.session.theme = app.theme.as_str().to_string();
            return;
        }
        if rect_hit(hb.btn_help, x, y) {
            app.show_help = !app.show_help;
            return;
        }
        if rect_hit(hb.btn_menu, x, y) {
            app.screen = Screen::Menu;
            app.ai_thinking = false;
            app.gen = app.gen.wrapping_add(1);
            app.status_is_error = false;
            app.status_line = String::from(crate::i18n::tr(app.lang, "menu.status_back"));
            return;
        }
        if rect_hit(hb.btn_revert, x, y) {
            app.undo_turn();
            trigger_analysis(app, tx_req);
            return;
        }
        if hb.btn_pause.is_some_and(|r| rect_hit(r, x, y)) {
            if app.play_mode == PlayMode::CvC {
                app.cvc_paused = !app.cvc_paused;
                app.status_is_error = false;
                app.status_line = if app.cvc_paused {
                    format!("CvC: {} (P)", i18n::tr(app.lang, "game.paused"))
                } else {
                    format!("CvC: {}", i18n::tr(app.lang, "game.btn_resume"))
                };
            } else if app.play_mode == PlayMode::PvC && app.history_paused {
                app.history_paused = false;
                app.status_is_error = false;
                app.status_line = i18n::tr(app.lang, "game.btn_resume").to_string();
            }
            return;
        }
        if rect_hit(hb.btn_forward, x, y) {
            app.step_history(app.step_idx + 1);
            trigger_analysis(app, tx_req);
            return;
        }
        if rect_hit(hb.assistant_toggle, x, y) {
            toggle_assistant(app, tx_req);
            return;
        }
        for (rect, mv) in hb.assist_rows {
            if rect_hit(rect, x, y) {
                app.highlight_move = Some(mv);
                app.cursor_rc = mv.to_global_rc();
                return;
            }
        }
        for (rect, step) in hb.history_rows {
            if rect_hit(rect, x, y) {
                app.step_history(step);
                trigger_analysis(app, tx_req);
                return;
            }
        }
        if hb.cvc_speed_minus.is_some_and(|r| rect_hit(r, x, y)) {
            app.cvc_delay_ms = app.cvc_delay_ms.saturating_sub(100).max(100);
            return;
        }
        if hb.cvc_speed_plus.is_some_and(|r| rect_hit(r, x, y)) {
            app.cvc_delay_ms = (app.cvc_delay_ms + 100).min(1000);
            return;
        }
        // Clicking a sealed (won/drawn) Ultimate micro-board toggles reveal (matches Textual/Qt)
        if let Some(m) = hb.board.hit_macro(x, y) {
            if let GameSnapshot::Ultimate(u) = app.current_snapshot() {
                let (_, macros, _, _) = u.to_c_parts();
                if macros[m] != 0 {
                    app.revealed_macros[m] = !app.revealed_macros[m];
                    return;
                }
            }
        }
        if let Some((r, c)) = hb.board.hit(x, y) {
            app.cursor_rc = (r, c);
            if app.is_human_turn() {
                try_human_move(app, tx_req, (r, c));
            }
        }
    }
}

fn try_human_move(app: &mut AppState, tx_req: &Sender<WorkerReq>, rc: (usize, usize)) {
    if app.current_snapshot().is_over() {
        app.status_is_error = true;
        app.status_line = String::from("對局已結束，按 N 開新局");
        return;
    }
    if !app.is_human_turn() {
        app.status_is_error = false;
        app.status_line = if app.play_mode == PlayMode::CvC {
            String::from("CvC 模式由 AI 對弈（按 P 暫停 / 繼續）")
        } else {
            String::from("AI 正在思考中，請稍候...")
        };
        return;
    }
    let mv = MovePos::from_global_rc(app.board_kind, rc.0, rc.1);
    let mover = format!("{} (玩家)", app.current_snapshot().current_char());
    match app.play_move(mv, mover) {
        Ok(()) => {
            app.last_move_note.clear();
            trigger_analysis(app, tx_req);
        }
        Err(reason) => {
            app.status_is_error = true;
            app.status_line = format!("無法落子（{}）：{reason}", mv.label());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::AppConfig;
    use ratatui::layout::Rect;
    use std::sync::mpsc;

    fn menu_app() -> AppState {
        let mut cfg = AppConfig::default();
        cfg.session.event_log = false;
        AppState::with_config(cfg, Default::default())
    }

    fn focus(app: &mut AppState, field: MenuField) {
        app.menu_cursor = visible_fields(app)
            .iter()
            .position(|&candidate| candidate == field)
            .unwrap();
    }

    fn press(app: &mut AppState, tx: &Sender<WorkerReq>, code: KeyCode) {
        assert!(!handle_menu_key(
            app,
            tx,
            KeyEvent::new(code, KeyModifiers::NONE)
        ));
    }

    #[test]
    fn scrolling_from_budget_commits_it_before_enter_on_depth() {
        let mut app = menu_app();
        let (tx, _rx) = mpsc::channel();
        app.play_mode = PlayMode::CvC;
        app.x_engine_idx = 4; // Minimax
        focus(&mut app, MenuField::MctsBudget);

        for digit in "1600".chars() {
            press(&mut app, &tx, KeyCode::Char(digit));
        }
        handle_menu_mouse(
            &mut app,
            &tx,
            MouseEvent {
                kind: MouseEventKind::ScrollDown,
                column: 0,
                row: 0,
                modifiers: KeyModifiers::NONE,
            },
            MenuHitboxes::default(),
        );

        assert_eq!(
            visible_fields(&app)[app.menu_cursor],
            MenuField::MinimaxDepth
        );
        assert_eq!(app.cfg.session.mcts_budget, 1600);
        assert!(app.num_input.is_none());
        press(&mut app, &tx, KeyCode::Enter);
        assert_eq!(app.cfg.session.minimax_depth, 4);
    }

    #[test]
    fn clicking_a_tab_commits_the_original_numeric_field() {
        let mut app = menu_app();
        let (tx, _rx) = mpsc::channel();
        app.menu_tab = MenuTab::Settings;
        focus(&mut app, MenuField::ProTimeMs);
        for digit in "12000".chars() {
            press(&mut app, &tx, KeyCode::Char(digit));
        }

        handle_menu_mouse(
            &mut app,
            &tx,
            MouseEvent {
                kind: MouseEventKind::Down(MouseButton::Left),
                column: 0,
                row: 0,
                modifiers: KeyModifiers::NONE,
            },
            MenuHitboxes {
                actions: vec![(
                    Rect::new(0, 0, 1, 1),
                    MenuField::BoardKind,
                    MenuHitAction::SetTab(MenuTab::Play),
                )],
                ..MenuHitboxes::default()
            },
        );

        assert_eq!(app.menu_tab, MenuTab::Play);
        assert_eq!(app.cfg.engine.pro_time_ms, 12000);
        assert!(app.num_input.is_none());
    }

    #[test]
    fn experimental_toggle_preserves_names_and_replaces_unavailable_engines() {
        let mut app = menu_app();
        app.x_engine_idx = 4; // Minimax
        app.o_engine_idx = 2; // MCTS
        adjust_menu_field(&mut app, MenuField::ExperimentalEngines, 1);
        assert_eq!(app.engine_name_for_side(0), "Minimax");
        assert_eq!(app.engine_name_for_side(1), "MCTS");

        app.o_engine_idx = 4; // UBFM in the experimental list
        adjust_menu_field(&mut app, MenuField::ExperimentalEngines, -1);
        assert_eq!(app.engine_name_for_side(0), "Minimax");
        assert_eq!(app.engine_name_for_side(1), "MCTS+GRAVE");
    }

    #[test]
    fn pvc_controls_follow_the_computer_side() {
        let mut app = menu_app();
        app.x_engine_idx = 4; // Minimax
        app.o_engine_idx = 2; // MCTS

        let fields = visible_fields(&app);
        assert!(fields.contains(&MenuField::MctsBudget));
        assert!(!fields.contains(&MenuField::MinimaxDepth));

        adjust_menu_field(&mut app, MenuField::HumanSide, 1);
        let fields = visible_fields(&app);
        assert!(!fields.contains(&MenuField::MctsBudget));
        assert!(fields.contains(&MenuField::MinimaxDepth));
    }

    #[test]
    fn tui_bounds_loaded_and_adjusted_depth() {
        for (loaded, bound, delta) in [(1, DEPTH_MIN, -1), (99, DEPTH_MAX, 1)] {
            let mut cfg = AppConfig::default();
            cfg.session.minimax_depth = loaded;
            let mut app = AppState::with_config(cfg, Default::default());
            assert_eq!(app.cfg.session.minimax_depth, bound);
            adjust_menu_field(&mut app, MenuField::MinimaxDepth, delta);
            assert_eq!(app.cfg.session.minimax_depth, bound);
        }
    }

    #[test]
    fn normal_mode_mcts_shows_budget_but_hides_minimax_depth() {
        let mut app = menu_app();
        app.board_kind = BoardKind::Normal;
        let engines = app.engine_list();
        app.o_engine_idx = engines.iter().position(|&e| e == "MCTS").unwrap();
        let fields = visible_fields(&app);
        assert!(fields.contains(&MenuField::MctsBudget));
        assert!(!fields.contains(&MenuField::MinimaxDepth));

        app.o_engine_idx = engines.iter().position(|&e| e == "Solver").unwrap();
        let fields = visible_fields(&app);
        assert!(!fields.contains(&MenuField::MctsBudget));
        assert!(!fields.contains(&MenuField::MinimaxDepth));
    }
}
