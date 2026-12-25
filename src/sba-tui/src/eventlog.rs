// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! Structured JSONL event logger for the native Rust TUI (`sba-tui`).
//!
//! Writes the exact same JSONL schema as Python's `src/eventlog.py` to
//! `logs/sba.jsonl` (10 MiB size rotation, up to 5 backups). Controlled by
//! `[session].event_log` in `config.toml` and overridden by `$SBA_EVENT_LOG`.

use crate::state::{BoardKind, GameSnapshot, MovePos, PlayMode};
use serde_json::{json, Map, Value};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

pub const MACRO_POS: [&str; 9] = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B9"];

const MAX_BYTES: u64 = 10 * 1024 * 1024;
const BACKUP_COUNT: usize = 5;

static LOG_LOCK: Mutex<()> = Mutex::new(());

fn is_disabled_token(s: &str) -> bool {
    matches!(
        s.trim().to_ascii_lowercase().as_str(),
        "" | "0" | "false" | "off" | "no" | "none"
    )
}

fn is_safe_path(candidate: &Path) -> bool {
    if candidate
        .components()
        .any(|c| matches!(c, Component::ParentDir))
    {
        return false;
    }
    let abs = if candidate.is_absolute() {
        candidate.to_path_buf()
    } else {
        std::env::current_dir().unwrap_or_default().join(candidate)
    };
    let mut tail = Vec::new();
    let mut cur = abs.as_path();
    let resolved = loop {
        if cur.symlink_metadata().is_ok() {
            break cur.canonicalize().ok().map(|mut base| {
                for comp in tail.into_iter().rev() {
                    base.push(comp);
                }
                base
            });
        }
        match (cur.file_name(), cur.parent()) {
            (Some(name), Some(parent)) => {
                tail.push(name);
                cur = parent;
            }
            _ => break None,
        }
    };
    let roots = [
        std::env::current_dir()
            .ok()
            .and_then(|p| p.canonicalize().ok()),
        std::env::temp_dir().canonicalize().ok(),
    ];
    resolved.is_some_and(|c| roots.into_iter().flatten().any(|r| c.starts_with(&r)))
}

pub fn resolve_log_path(enabled: bool) -> Option<PathBuf> {
    if let Ok(env) = std::env::var("SBA_EVENT_LOG") {
        let trimmed = env.trim();
        if is_disabled_token(trimmed) {
            return None;
        }
        let p = PathBuf::from(trimmed);
        return if is_safe_path(&p) { Some(p) } else { None };
    }
    if !enabled {
        return None;
    }
    Some(PathBuf::from("logs").join("sba.jsonl"))
}

/// Howard Hinnant's civil-from-days algorithm (UTC ISO-8601 `YYYY-MM-DDTHH:MM:SS.mmmZ`,
/// zero external crate dependencies).
fn utc_now_iso() -> String {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let total_secs = dur.as_secs();
    let millis = dur.subsec_millis();
    let days = (total_secs / 86_400) as i64;
    let rem = total_secs % 86_400;
    let hour = rem / 3_600;
    let min = (rem % 3_600) / 60;
    let sec = rem % 60;

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);

    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{min:02}:{sec:02}.{millis:03}Z")
}

fn rotate_if_needed(path: &Path) {
    let Ok(meta) = fs::metadata(path) else {
        return;
    };
    if meta.len() < MAX_BYTES {
        return;
    }
    let base = path.as_os_str().to_string_lossy();
    for idx in (1..BACKUP_COUNT).rev() {
        let src = PathBuf::from(format!("{base}.{idx}"));
        let dst = PathBuf::from(format!("{base}.{}", idx + 1));
        if src.exists() {
            let _ = fs::rename(&src, &dst);
        }
    }
    let dst1 = PathBuf::from(format!("{base}.1"));
    let _ = fs::rename(path, &dst1);
}

fn emit_to(path: &Path, event: &str, source: &str, fields: Map<String, Value>) -> bool {
    let mut obj = Map::new();
    obj.insert(String::from("ts"), Value::String(utc_now_iso()));
    obj.insert(String::from("event"), Value::String(event.to_string()));
    obj.insert(String::from("source"), Value::String(source.to_string()));
    obj.insert(String::from("pid"), json!(std::process::id()));
    for (k, v) in fields {
        if !v.is_null() {
            obj.insert(k, v);
        }
    }
    let Ok(mut line) = serde_json::to_string(&Value::Object(obj)) else {
        return false;
    };
    line.push('\n');

    let Ok(_guard) = LOG_LOCK.lock() else {
        return false;
    };
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() && fs::create_dir_all(parent).is_err() {
            return false;
        }
    }
    rotate_if_needed(path);
    let Ok(mut file) = OpenOptions::new().create(true).append(true).open(path) else {
        return false;
    };
    file.write_all(line.as_bytes()).is_ok()
}

fn emit(enabled: bool, event: &str, source: &str, fields: Map<String, Value>) -> bool {
    let Some(path) = resolve_log_path(enabled) else {
        return false;
    };
    emit_to(&path, event, source, fields)
}

fn board_kind_str(kind: BoardKind) -> &'static str {
    match kind {
        BoardKind::Normal => "normal",
        BoardKind::Ultimate => "ultimate",
    }
}

fn play_mode_str(mode: PlayMode) -> &'static str {
    match mode {
        PlayMode::PvP => "pvp",
        PlayMode::PvC => "pvc",
        PlayMode::CvC => "cvc",
    }
}

fn move_json(mv: MovePos) -> Value {
    match mv {
        MovePos::Normal(i) => json!(i),
        MovePos::Ultimate(m, i) => json!([m, i]),
    }
}

fn round3(ms: f64) -> f64 {
    (ms * 1000.0).round() / 1000.0
}

pub fn macro_counts_from_parts(macros: &[i32; 9]) -> Value {
    let mut x = 0u32;
    let mut o = 0u32;
    let mut d = 0u32;
    for &cell in macros {
        match cell {
            1 => x += 1,
            2 => o += 1,
            3 => d += 1,
            _ => {}
        }
    }
    json!({ "X": x, "O": o, "D": d })
}

#[allow(clippy::too_many_arguments)]
pub fn log_game_start(
    enabled: bool,
    game_id: u64,
    kind: BoardKind,
    mode: PlayMode,
    x_player: &str,
    o_player: &str,
    mcts_budget: u32,
    minimax_depth: i32,
    az_backend: Option<&str>,
) {
    let mut f = Map::new();
    f.insert(String::from("game_id"), json!(game_id));
    f.insert(String::from("game_type"), json!(board_kind_str(kind)));
    f.insert(String::from("mode"), json!(play_mode_str(mode)));
    f.insert(String::from("x_player"), json!(x_player));
    f.insert(String::from("o_player"), json!(o_player));
    f.insert(String::from("mcts_budget"), json!(mcts_budget));
    f.insert(String::from("minimax_depth"), json!(minimax_depth));
    if let Some(b) = az_backend {
        f.insert(String::from("az_backend"), json!(b));
    }
    emit(enabled, "game_start", "sba-tui", f);
}

#[allow(clippy::too_many_arguments)]
pub fn log_move(
    enabled: bool,
    game_id: u64,
    ply: usize,
    side: &str,
    kind: BoardKind,
    mv: MovePos,
    replay: bool,
    active_macro: Option<i32>,
) {
    let mut f = Map::new();
    f.insert(String::from("game_id"), json!(game_id));
    f.insert(String::from("ply"), json!(ply));
    f.insert(String::from("side"), json!(side));
    f.insert(String::from("game_type"), json!(board_kind_str(kind)));
    f.insert(String::from("move"), move_json(mv));
    f.insert(String::from("move_text"), json!(mv.label()));
    f.insert(String::from("replay"), json!(replay));
    if let Some(a) = active_macro.filter(|&v| v >= 0) {
        f.insert(String::from("active_macro"), json!(a));
    }
    emit(enabled, "move", "sba-tui", f);
}

/// Detect newly won or drawn sub-boards on an Ultimate move and emit
/// `macro_win` / `macro_draw`.
pub fn log_macro_events(
    enabled: bool,
    game_id: u64,
    ply: usize,
    before: &GameSnapshot,
    after: &GameSnapshot,
    trigger_move: MovePos,
    replay: bool,
) {
    let (GameSnapshot::Ultimate(u_before), GameSnapshot::Ultimate(u_after)) = (before, after)
    else {
        return;
    };
    let (_, prev_macros, _, _) = u_before.to_c_parts();
    let (_, next_macros, _, _) = u_after.to_c_parts();
    let counts = macro_counts_from_parts(&next_macros);
    for idx in 0..9 {
        let prev = prev_macros[idx];
        let curr = next_macros[idx];
        if prev == curr || !(1..=3).contains(&curr) {
            continue;
        }
        let (event_name, winner) = match curr {
            1 => ("macro_win", "X"),
            2 => ("macro_win", "O"),
            _ => ("macro_draw", "D"),
        };
        let mut f = Map::new();
        f.insert(String::from("game_id"), json!(game_id));
        f.insert(String::from("ply"), json!(ply));
        f.insert(String::from("macro"), json!(idx));
        f.insert(String::from("macro_pos"), json!(MACRO_POS[idx]));
        f.insert(String::from("winner"), json!(winner));
        f.insert(String::from("trigger_move"), move_json(trigger_move));
        f.insert(
            String::from("trigger_move_text"),
            json!(trigger_move.label()),
        );
        f.insert(String::from("macro_counts"), counts.clone());
        f.insert(String::from("replay"), json!(replay));
        emit(enabled, event_name, "sba-tui", f);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn log_ai_search(
    enabled: bool,
    engine: &str,
    kind: BoardKind,
    side: &str,
    budget: u32,
    depth: i32,
    elapsed_ms: f64,
    mv: Option<MovePos>,
    note: Option<&str>,
    backend: Option<&str>,
    error: Option<&str>,
) {
    let mut f = Map::new();
    f.insert(String::from("engine"), json!(engine));
    f.insert(String::from("game_type"), json!(board_kind_str(kind)));
    f.insert(String::from("side"), json!(side));
    f.insert(String::from("budget"), json!(budget));
    f.insert(String::from("depth"), json!(depth));
    f.insert(String::from("elapsed_ms"), json!(round3(elapsed_ms)));
    if let Some(m) = mv {
        f.insert(String::from("move"), move_json(m));
        f.insert(String::from("move_text"), json!(m.label()));
    }
    if let Some(n) = note.filter(|s| !s.is_empty()) {
        f.insert(String::from("note"), json!(n));
    }
    if let Some(b) = backend {
        f.insert(String::from("backend"), json!(b));
    }
    if let Some(e) = error {
        f.insert(String::from("error"), json!(e));
    }
    emit(enabled, "ai_search", "sba-tui", f);
}

#[allow(clippy::too_many_arguments)]
pub fn log_infer(
    enabled: bool,
    op: &str,
    backend: &str,
    device: Option<&str>,
    coopmat: bool,
    sims: Option<u32>,
    tree_reuse: Option<bool>,
    elapsed_ms: f64,
    ok: bool,
    error: Option<&str>,
) {
    let mut f = Map::new();
    f.insert(String::from("op"), json!(op));
    f.insert(String::from("backend"), json!(backend));
    f.insert(String::from("elapsed_ms"), json!(round3(elapsed_ms)));
    f.insert(String::from("ok"), json!(ok));
    if let Some(d) = device {
        f.insert(String::from("device"), json!(d));
    }
    f.insert(String::from("coopmat"), json!(coopmat));
    if let Some(s) = sims {
        f.insert(String::from("sims"), json!(s));
    }
    if let Some(tr) = tree_reuse {
        f.insert(String::from("tree_reuse"), json!(tr));
    }
    if let Some(e) = error {
        f.insert(String::from("error"), json!(e));
    }
    emit(enabled, "infer", "sba-tui", f);
}

#[allow(clippy::too_many_arguments)]
pub fn log_game_end(
    enabled: bool,
    game_id: u64,
    kind: BoardKind,
    mode: PlayMode,
    result_code: i32,
    plies: usize,
    duration_ms: Option<f64>,
    snapshot: &GameSnapshot,
) {
    let (result, winner) = match result_code {
        1 => ("X", Some("X")),
        2 => ("O", Some("O")),
        _ => ("D", None),
    };
    let mut f = Map::new();
    f.insert(String::from("game_id"), json!(game_id));
    f.insert(String::from("game_type"), json!(board_kind_str(kind)));
    f.insert(String::from("mode"), json!(play_mode_str(mode)));
    f.insert(String::from("result"), json!(result));
    if let Some(w) = winner {
        f.insert(String::from("winner"), json!(w));
    }
    f.insert(String::from("plies"), json!(plies));
    if let Some(ms) = duration_ms {
        f.insert(String::from("duration_ms"), json!(round3(ms)));
    }
    if let GameSnapshot::Ultimate(u) = snapshot {
        let (_, macros, _, _) = u.to_c_parts();
        f.insert(
            String::from("macro_counts"),
            macro_counts_from_parts(&macros),
        );
    }
    emit(enabled, "game_end", "sba-tui", f);
}

pub fn log_error(enabled: bool, category: &str, message: &str) {
    let mut f = Map::new();
    f.insert(String::from("level"), json!("error"));
    f.insert(String::from("category"), json!(category));
    f.insert(String::from("message"), json!(message));
    emit(enabled, "error", "sba-tui", f);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utc_iso_format_is_valid() {
        let ts = utc_now_iso();
        assert_eq!(ts.len(), 24);
        assert!(ts.ends_with('Z'));
        assert_eq!(&ts[4..5], "-");
        assert_eq!(&ts[7..8], "-");
        assert_eq!(&ts[10..11], "T");
        assert_eq!(&ts[13..14], ":");
        assert_eq!(&ts[16..17], ":");
        assert_eq!(&ts[19..20], ".");
    }

    #[test]
    fn macro_win_event_emitted_when_subboard_claimed() {
        let tmp = std::env::temp_dir().join(format!(
            "sba_tui_eventlog_test_{}.jsonl",
            std::process::id()
        ));
        let _ = fs::remove_file(&tmp);

        // Build an Ultimate board where X has (0,0) and (0,1), and plays (0,2) to win macro 0.
        let mut px = [0u16; 9];
        let po = [0u16; 9];
        px[0] = (1 << 0) | (1 << 1);
        let before = GameSnapshot::Ultimate(
            sba_game::SbaGame::from_parts(px, po, 0, 0, 0, 0).expect("valid state"),
        );
        let mv = MovePos::Ultimate(0, 2);
        let after = before.apply(mv).expect("winning move");

        let (GameSnapshot::Ultimate(u_b), GameSnapshot::Ultimate(u_a)) = (&before, &after) else {
            unreachable!();
        };
        let (_, prev_m, _, _) = u_b.to_c_parts();
        let (_, next_m, _, _) = u_a.to_c_parts();
        assert_eq!(prev_m[0], 0);
        assert_eq!(next_m[0], 1);

        let mut f = Map::new();
        f.insert(String::from("macro"), json!(0));
        f.insert(String::from("macro_pos"), json!(MACRO_POS[0]));
        f.insert(String::from("winner"), json!("X"));
        f.insert(
            String::from("macro_counts"),
            macro_counts_from_parts(&next_m),
        );
        assert!(emit_to(&tmp, "macro_win", "sba-tui", f));

        let raw = fs::read_to_string(&tmp).expect("read log");
        let v: Value = serde_json::from_str(raw.trim()).expect("valid jsonl");
        assert_eq!(v["event"], "macro_win");
        assert_eq!(v["source"], "sba-tui");
        assert_eq!(v["macro"], 0);
        assert_eq!(v["macro_pos"], "B1");
        assert_eq!(v["winner"], "X");
        assert_eq!(v["macro_counts"]["X"], 1);
        let _ = fs::remove_file(&tmp);
    }
}
