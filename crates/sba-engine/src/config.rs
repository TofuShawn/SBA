// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! Reads and updates `config.toml` (honouring `$SBA_CONFIG`) so the Rust TUI
//! shares settings seamlessly with the Qt desktop frontend and C engines.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct EngineConfig {
    pub rollout_heuristic: bool,
    pub c_rollout_pattern: bool,
    pub experimental_engines: bool,
    pub tree_reuse: bool,
    pub dynamic_uct: bool,
    pub opening_book: bool,
    pub micro_tablebase: bool,
    pub use_lmr: bool,
    pub use_killers: bool,
    pub use_aspiration: bool,
    pub use_eval_ordering: bool,
    pub pro_time_ms: i64,
    pub symmetry: bool,
    pub multithreaded: bool,
    pub uct_c: f64,
    pub rave_k: i64,
    pub tt_max: i64,
    pub workers: i64,
    pub assistant_sims: u32,
    pub assistant_engine: String,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            rollout_heuristic: true,
            c_rollout_pattern: false,
            experimental_engines: false,
            tree_reuse: true,
            dynamic_uct: true,
            opening_book: true,
            micro_tablebase: true,
            use_lmr: true,
            use_killers: true,
            use_aspiration: true,
            use_eval_ordering: true,
            pro_time_ms: 8000,
            symmetry: true,
            multithreaded: false,
            uct_c: 1.4,
            rave_k: 150,
            tt_max: 300_000,
            workers: 8,
            assistant_sims: 2000,
            assistant_engine: String::from("MCTS"),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct SessionConfig {
    pub mcts_budget: u32,
    pub minimax_depth: i32,
    pub theme: String,
    pub language: String,
    pub rewind_continue: String,
    pub event_log: bool,
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self {
            mcts_budget: 800,
            minimax_depth: 4,
            theme: String::from("DARK"),
            language: String::from("zh-Hant"),
            rewind_continue: String::from("replay"),
            event_log: true,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub engine: EngineConfig,
    pub session: SessionConfig,
}

impl AppConfig {
    pub fn resolve_path() -> PathBuf {
        if let Ok(custom) = std::env::var("SBA_CONFIG") {
            let trimmed = custom.trim();
            if !trimmed.is_empty() {
                let candidate = PathBuf::from(trimmed);
                let has_parent = candidate
                    .components()
                    .any(|c| matches!(c, std::path::Component::ParentDir));
                let allowed = if has_parent {
                    false
                } else {
                    let abs = if candidate.is_absolute() {
                        candidate.clone()
                    } else {
                        std::env::current_dir().unwrap_or_default().join(&candidate)
                    };
                    let check = if abs.symlink_metadata().is_ok() {
                        abs.canonicalize().ok()
                    } else {
                        let mut tail = Vec::new();
                        let mut cur = abs.as_path();
                        loop {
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
                        }
                    };
                    let roots = [
                        std::env::current_dir()
                            .ok()
                            .and_then(|p| p.canonicalize().ok()),
                        std::env::temp_dir().canonicalize().ok(),
                    ];
                    check.is_some_and(|c| roots.into_iter().flatten().any(|r| c.starts_with(&r)))
                };
                if !allowed {
                    eprintln!("[sba-tui] ignoring unsafe SBA_CONFIG outside cwd/temp: {trimmed}");
                } else {
                    return candidate;
                }
            }
        }
        PathBuf::from("config.toml")
    }

    pub fn load() -> (Self, PathBuf) {
        let path = Self::resolve_path();
        let cfg = match std::fs::read_to_string(&path) {
            Ok(raw) => match toml::from_str::<AppConfig>(&raw) {
                Ok(parsed) => parsed,
                Err(e) => {
                    eprintln!(
                        "[sba-tui] failed to parse {}: {e}; using defaults",
                        path.display()
                    );
                    AppConfig::default()
                }
            },
            Err(_) => AppConfig::default(),
        };
        (cfg, path)
    }

    /// Update the editable keys in `config.toml` while preserving any extra
    /// tables such as `[engine.opening_book_ultimate]`.
    pub fn save_to(&self, path: &Path) -> Result<(), String> {
        let mut root: toml::Value = if path.exists() {
            let raw = std::fs::read_to_string(path)
                .map_err(|e| format!("read {}: {e}", path.display()))?;
            toml::from_str::<toml::Value>(&raw)
                .map_err(|e| format!("refusing to overwrite broken {}: {e}", path.display()))?
        } else {
            toml::Value::Table(toml::map::Map::new())
        };

        let Some(top) = root.as_table_mut() else {
            return Err(String::from("config.toml root is not a TOML table"));
        };

        let eng = top
            .entry("engine")
            .or_insert_with(|| toml::Value::Table(toml::map::Map::new()));
        if let Some(t) = eng.as_table_mut() {
            t.insert(
                String::from("multithreaded"),
                toml::Value::Boolean(self.engine.multithreaded),
            );
            t.insert(
                String::from("workers"),
                toml::Value::Integer(self.engine.workers),
            );
            t.insert(
                String::from("tree_reuse"),
                toml::Value::Boolean(self.engine.tree_reuse),
            );
            t.insert(
                String::from("opening_book"),
                toml::Value::Boolean(self.engine.opening_book),
            );
            t.insert(
                String::from("micro_tablebase"),
                toml::Value::Boolean(self.engine.micro_tablebase),
            );
            t.insert(
                String::from("rollout_heuristic"),
                toml::Value::Boolean(self.engine.rollout_heuristic),
            );
            t.insert(
                String::from("pro_time_ms"),
                toml::Value::Integer(self.engine.pro_time_ms),
            );
            t.insert(
                String::from("assistant_sims"),
                toml::Value::Integer(self.engine.assistant_sims as i64),
            );
            t.insert(
                String::from("assistant_engine"),
                toml::Value::String(self.engine.assistant_engine.clone()),
            );
            t.insert(
                String::from("experimental_engines"),
                toml::Value::Boolean(self.engine.experimental_engines),
            );
        }

        let sess = top
            .entry("session")
            .or_insert_with(|| toml::Value::Table(toml::map::Map::new()));
        if let Some(t) = sess.as_table_mut() {
            t.insert(
                String::from("mcts_budget"),
                toml::Value::Integer(self.session.mcts_budget as i64),
            );
            t.insert(
                String::from("minimax_depth"),
                toml::Value::Integer(self.session.minimax_depth as i64),
            );
            t.insert(
                String::from("theme"),
                toml::Value::String(self.session.theme.clone()),
            );
            t.insert(
                String::from("language"),
                toml::Value::String(self.session.language.clone()),
            );
            t.insert(
                String::from("rewind_continue"),
                toml::Value::String(self.session.rewind_continue.clone()),
            );
        }

        let out = toml::to_string_pretty(&root).map_err(|e| format!("toml encode: {e}"))?;
        let tmp = path.with_extension(format!("toml.tmp.{}", std::process::id()));
        std::fs::write(&tmp, out).map_err(|e| format!("write {}: {e}", tmp.display()))?;
        if let Err(e) = std::fs::rename(&tmp, path) {
            // On Windows, rename fails when destination already exists; retry after remove.
            #[cfg(windows)]
            {
                let _ = std::fs::remove_file(path);
                if std::fs::rename(&tmp, path).is_ok() {
                    return Ok(());
                }
            }
            let _ = std::fs::remove_file(&tmp);
            return Err(format!("replace {}: {e}", path.display()));
        }
        Ok(())
    }

    /// Build the `opts` JSON object expected by `sba_engine::engine::handle_request`.
    pub fn c_opts_json(&self) -> Value {
        json!({
            "uct_c": self.engine.uct_c,
            "dynamic_uct": self.engine.dynamic_uct,
            "rollout_heuristic": self.engine.rollout_heuristic,
            "use_pattern": self.engine.c_rollout_pattern,
            "symmetry": self.engine.symmetry,
            "micro_tablebase": self.engine.micro_tablebase,
        })
    }

    /// Build the `pro` JSON object expected by `sba_engine::engine::handle_request`.
    pub fn pro_opts_json(&self) -> Value {
        json!({
            "use_lmr": self.engine.use_lmr,
            "use_killers": self.engine.use_killers,
            "use_aspiration": self.engine.use_aspiration,
            "use_eval_ordering": self.engine.use_eval_ordering,
            "tt_max": self.engine.tt_max,
            "micro_tablebase": self.engine.micro_tablebase,
            "time_limit_ms": self.engine.pro_time_ms,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn save_to_updates_existing_toml_with_comments_and_extra_tables() {
        let dir = std::env::temp_dir().join(format!("sba_cfg_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("config.toml");
        std::fs::write(
            &path,
            "# leading comment\n[engine]\nworkers = 4\n[engine.opening_book_ultimate]\n\"4,4\" = [[4, 0]]\n[session]\ntheme = \"DARK\"\n",
        )
        .unwrap();

        let mut cfg = AppConfig::default();
        cfg.engine.workers = 12;
        cfg.engine.micro_tablebase = false;
        cfg.engine.rollout_heuristic = false;
        cfg.engine.pro_time_ms = 16000;
        cfg.session.theme = String::from("IKB");
        cfg.save_to(&path).expect("save_to should parse document");

        let reloaded: AppConfig = toml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(reloaded.engine.workers, 12);
        assert!(!reloaded.engine.micro_tablebase);
        assert!(!reloaded.engine.rollout_heuristic);
        assert_eq!(reloaded.engine.pro_time_ms, 16000);
        assert_eq!(reloaded.session.theme, "IKB");

        let raw = std::fs::read_to_string(&path).unwrap();
        assert!(raw.contains("opening_book_ultimate"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
