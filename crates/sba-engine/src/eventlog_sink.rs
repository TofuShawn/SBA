// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! Shared JSONL event log sink (`logs/sba.jsonl`, 10 MiB rotation, 5 backups).
//!
//! Used directly in-process by `sba-tui` and exposed via `sba_engine_request`
//! (`"op": "eventlog_append"`) so both QtUI and Rust TUI share one canonical
//! log writer, rotation policy, and path guard.

use serde_json::{Map, Value};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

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

/// Howard Hinnant's civil-from-days algorithm (UTC ISO-8601 `YYYY-MM-DDTHH:MM:SS.mmmZ`).
pub fn utc_now_iso() -> String {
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
    for i in (1..BACKUP_COUNT).rev() {
        let src = PathBuf::from(format!("{}.{i}", path.display()));
        let dst = PathBuf::from(format!("{}.{}", path.display(), i + 1));
        if src.exists() {
            let _ = fs::rename(&src, &dst);
        }
    }
    let first = PathBuf::from(format!("{}.1", path.display()));
    let _ = fs::rename(path, &first);
}

/// Append one JSON object record to `path` (stamping `ts` if absent).
pub fn append_record(path: &Path, mut rec: Map<String, Value>) -> Result<(), String> {
    if !rec.contains_key("ts") {
        rec.insert(String::from("ts"), Value::String(utc_now_iso()));
    }
    let line = serde_json::to_string(&Value::Object(rec)).map_err(|e| e.to_string())?;
    let _guard = LOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    rotate_if_needed(path);
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| e.to_string())?;
    writeln!(f, "{line}").map_err(|e| e.to_string())
}
