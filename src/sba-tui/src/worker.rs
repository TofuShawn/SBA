// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! Background worker thread for non-blocking engine moves (in-process
//! `sba_engine` + persistent `sba_debug serve` for AlphaZero) and AI assistant
//! position analysis.

use crate::az::{AzRuntimeInfo, AzServer};
use crate::config::AppConfig;
use crate::eventlog;
use crate::state::{AssistItem, BoardKind, GameSnapshot, MovePos};
use serde_json::{json, Value};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;
use std::time::Instant;

pub enum WorkerReq {
    ProbeAz,
    EngineMove {
        gen: u64,
        snapshot: GameSnapshot,
        ai_type: String,
        cfg: AppConfig,
    },
    Analyze {
        gen: u64,
        step_idx: usize,
        snapshot: GameSnapshot,
        cfg: AppConfig,
    },
    ResetCaches,
    Shutdown,
}

pub enum WorkerResp {
    AzStatus {
        info: Option<AzRuntimeInfo>,
        error: Option<String>,
    },
    EngineMove {
        gen: u64,
        mv: Result<MovePos, String>,
        elapsed_ms: f64,
        note: String,
    },
    Analyze {
        gen: u64,
        step_idx: usize,
        items: Vec<AssistItem>,
        rates: (f64, f64, f64),
    },
}

pub fn spawn_worker() -> (
    Sender<WorkerReq>,
    Receiver<WorkerResp>,
    thread::JoinHandle<()>,
) {
    let (tx_req, rx_req) = mpsc::channel::<WorkerReq>();
    let (tx_resp, rx_resp) = mpsc::channel::<WorkerResp>();

    let handle = thread::spawn(move || {
        let mut az: Option<AzServer> = None;
        let mut pending: Vec<WorkerReq> = Vec::new();
        loop {
            let first = if pending.is_empty() {
                match rx_req.recv() {
                    Ok(r) => r,
                    Err(_) => break,
                }
            } else {
                pending.remove(0)
            };

            // Drain any additional queued requests so Shutdown wins immediately,
            // EngineMove/ResetCaches/ProbeAz run ahead of Analyze, and stale
            // Analyze jobs coalesce to only the latest one.
            let mut batch = vec![first];
            while let Ok(more) = rx_req.try_recv() {
                batch.push(more);
            }
            if batch.iter().any(|r| matches!(r, WorkerReq::Shutdown)) {
                break;
            }
            let mut latest_analyze: Option<WorkerReq> = None;
            let mut urgent: Vec<WorkerReq> = Vec::new();
            for item in batch {
                match item {
                    WorkerReq::Analyze { .. } => latest_analyze = Some(item),
                    other => urgent.push(other),
                }
            }
            if let Some(a) = latest_analyze {
                urgent.push(a);
            }
            let mut iter = urgent.into_iter();
            let Some(req) = iter.next() else {
                continue;
            };
            pending.extend(iter);

            match req {
                WorkerReq::Shutdown => break,
                WorkerReq::ProbeAz => match AzServer::spawn_default() {
                    Ok(srv) => {
                        let info = srv.info.clone();
                        az = Some(srv);
                        let _ = tx_resp.send(WorkerResp::AzStatus {
                            info: Some(info),
                            error: None,
                        });
                    }
                    Err(e) => {
                        let _ = tx_resp.send(WorkerResp::AzStatus {
                            info: None,
                            error: Some(e),
                        });
                    }
                },
                WorkerReq::ResetCaches => {
                    sba_engine::engine::clear_cache();
                    if let Some(srv) = az.as_mut() {
                        if srv.reset().is_err() {
                            az = None;
                        }
                    }
                }
                WorkerReq::EngineMove {
                    gen,
                    snapshot,
                    ai_type,
                    cfg,
                } => {
                    let t0 = Instant::now();
                    let (mv, note) = run_engine_move(&snapshot, &ai_type, &cfg, &mut az);
                    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
                    let kind = match snapshot {
                        GameSnapshot::Normal(_) => BoardKind::Normal,
                        GameSnapshot::Ultimate(_) => BoardKind::Ultimate,
                    };
                    let backend = if ai_type == "AlphaZero" {
                        az.as_ref().map(|s| s.info.backend.as_str())
                    } else {
                        None
                    };
                    eventlog::log_ai_search(
                        cfg.session.event_log,
                        &ai_type,
                        kind,
                        snapshot.current_char(),
                        cfg.session.mcts_budget,
                        cfg.session.minimax_depth,
                        elapsed_ms,
                        mv.as_ref().ok().copied(),
                        Some(note.as_str()),
                        backend,
                        mv.as_ref().err().map(String::as_str),
                    );
                    let _ = tx_resp.send(WorkerResp::EngineMove {
                        gen,
                        mv,
                        elapsed_ms,
                        note,
                    });
                }
                WorkerReq::Analyze {
                    gen,
                    step_idx,
                    snapshot,
                    cfg,
                } => {
                    if let Some((items, rates)) = run_analysis(&snapshot, &cfg, &mut az) {
                        let _ = tx_resp.send(WorkerResp::Analyze {
                            gen,
                            step_idx,
                            items,
                            rates,
                        });
                    }
                }
            }
        }
    });

    (tx_req, rx_resp, handle)
}

fn run_engine_move(
    snapshot: &GameSnapshot,
    ai_type: &str,
    cfg: &AppConfig,
    az: &mut Option<AzServer>,
) -> (Result<MovePos, String>, String) {
    if ai_type == "AlphaZero" {
        let GameSnapshot::Ultimate(u) = snapshot else {
            return (
                Err(String::from("AlphaZero 僅支援 Ultimate 9x9")),
                String::from("AlphaZero"),
            );
        };
        if az.is_none() {
            match AzServer::spawn_default() {
                Ok(srv) => *az = Some(srv),
                Err(e) => return (Err(e), String::from("AlphaZero")),
            }
        }
        let srv = az.as_mut().expect("just initialized");
        let backend = srv.info.backend.clone();
        let device = srv.info.device.clone();
        let coopmat = srv.info.coopmat;
        let label = format!("AlphaZero | {backend}");
        let t_inf = Instant::now();
        let res = srv.search(u, cfg.session.mcts_budget, cfg.engine.tree_reuse);
        let inf_ms = t_inf.elapsed().as_secs_f64() * 1e3;
        return match res {
            Ok((Some(code), _val)) if (0..81).contains(&code) => {
                eventlog::log_infer(
                    cfg.session.event_log,
                    "search",
                    &backend,
                    Some(&device),
                    coopmat,
                    Some(cfg.session.mcts_budget),
                    Some(cfg.engine.tree_reuse),
                    inf_ms,
                    true,
                    None,
                );
                let m = (code / 9) as usize;
                let i = (code % 9) as usize;
                (
                    Ok(MovePos::Ultimate(m, i)),
                    format!("{label} | {} sims", cfg.session.mcts_budget),
                )
            }
            Ok((Some(code), _val)) => {
                let msg = format!("AlphaZero 回傳越界走法代碼: {code}");
                eventlog::log_infer(
                    cfg.session.event_log,
                    "search",
                    &backend,
                    Some(&device),
                    coopmat,
                    Some(cfg.session.mcts_budget),
                    Some(cfg.engine.tree_reuse),
                    inf_ms,
                    false,
                    Some(&msg),
                );
                (Err(msg), label)
            }
            Ok((None, _)) => {
                eventlog::log_infer(
                    cfg.session.event_log,
                    "search",
                    &backend,
                    Some(&device),
                    coopmat,
                    Some(cfg.session.mcts_budget),
                    Some(cfg.engine.tree_reuse),
                    inf_ms,
                    false,
                    Some("無合法落子"),
                );
                (Err(String::from("無合法落子")), label)
            }
            Err(e) => {
                eventlog::log_infer(
                    cfg.session.event_log,
                    "search",
                    &backend,
                    Some(&device),
                    coopmat,
                    Some(cfg.session.mcts_budget),
                    Some(cfg.engine.tree_reuse),
                    inf_ms,
                    false,
                    Some(&e),
                );
                *az = None;
                (Err(e), label)
            }
        };
    }

    if ai_type == "Random" {
        let mv = match snapshot {
            GameSnapshot::Normal(n) => {
                let legal = n.legal();
                pick_pseudo_random(&legal).map(MovePos::Normal)
            }
            GameSnapshot::Ultimate(u) => {
                let legal = u.legal();
                pick_pseudo_random(&legal)
                    .map(|c| MovePos::Ultimate((c / 9) as usize, (c % 9) as usize))
            }
        };
        return match mv {
            Some(m) => (Ok(m), String::from("Random")),
            None => (Err(String::from("無合法落子")), String::from("Random")),
        };
    }

    let req = json!({
        "op": "move",
        "game": snapshot.to_engine_json(),
        "ai_type": ai_type,
        "budget": cfg.session.mcts_budget,
        "depth": cfg.session.minimax_depth,
        "opts": cfg.c_opts_json(),
        "pro": cfg.pro_opts_json(),
        "rave_k": cfg.engine.rave_k,
        "tree_reuse": cfg.engine.tree_reuse,
        "opening_book": cfg.engine.opening_book,
        "multithreaded": cfg.engine.multithreaded,
        "workers": cfg.engine.workers,
    });
    let raw = sba_engine::engine::handle_request(&req.to_string());
    let Ok(v) = serde_json::from_str::<Value>(&raw) else {
        return (
            Err(String::from("sba_engine 回傳非 JSON")),
            ai_type.to_string(),
        );
    };
    if !v.get("ok").and_then(Value::as_bool).unwrap_or(false) {
        let err = v
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or("引擎執行失敗")
            .to_string();
        return (Err(err), ai_type.to_string());
    }
    let note = v
        .get("note")
        .and_then(Value::as_str)
        .map(|s| format!("{ai_type} | {s}"))
        .unwrap_or_else(|| ai_type.to_string());
    match parse_move_json(snapshot, v.get("move")) {
        Some(mv) => (Ok(mv), note),
        None => (Err(String::from("引擎未回傳有效落子")), note),
    }
}

fn run_analysis(
    snapshot: &GameSnapshot,
    cfg: &AppConfig,
    az: &mut Option<AzServer>,
) -> Option<(Vec<AssistItem>, (f64, f64, f64))> {
    if cfg
        .engine
        .assistant_engine
        .eq_ignore_ascii_case("AlphaZero")
    {
        if let GameSnapshot::Ultimate(u) = snapshot {
            if !u.is_over() {
                if az.is_none() {
                    if let Ok(srv) = AzServer::spawn_default() {
                        *az = Some(srv);
                    }
                }
                if let Some(srv) = az.as_mut() {
                    if let Ok(res) = srv.analyze(u, cfg.engine.assistant_sims, 9) {
                        return Some(res);
                    }
                }
            }
        }
    }
    let req = json!({
        "op": "analyze",
        "game": snapshot.to_engine_json(),
        "budget": cfg.engine.assistant_sims,
        "opts": cfg.c_opts_json(),
        "tree_reuse": cfg.engine.tree_reuse,
        "multithreaded": cfg.engine.multithreaded,
        "workers": cfg.engine.workers,
    });
    let raw = sba_engine::engine::handle_request(&req.to_string());
    let v: Value = serde_json::from_str(&raw).ok()?;
    if !v.get("ok").and_then(Value::as_bool).unwrap_or(false) {
        return None;
    }
    let rates_arr = v.get("rates")?.as_array()?;
    if rates_arr.len() != 3 {
        return None;
    }
    // sba-engine reports rates as 0..1 shares (same contract as the Python
    // analysis path, which Qt scales with *100); the TUI displays percentages.
    let rates = (
        rates_arr[0].as_f64().unwrap_or(0.0) * 100.0,
        rates_arr[1].as_f64().unwrap_or(0.0) * 100.0,
        rates_arr[2].as_f64().unwrap_or(0.0) * 100.0,
    );
    let mut items = Vec::new();
    if let Some(arr) = v.get("items").and_then(Value::as_array) {
        for it in arr.iter().take(9) {
            if let Some(mv) = parse_move_json(snapshot, it.get("move")) {
                items.push(AssistItem {
                    mv,
                    pct: it.get("pct").and_then(Value::as_f64).unwrap_or(0.0) * 100.0,
                    reason: it
                        .get("reason")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                    visits: it.get("visits").and_then(Value::as_u64).map(|n| n as u32),
                });
            }
        }
    }
    Some((items, rates))
}

fn parse_move_json(snapshot: &GameSnapshot, v: Option<&Value>) -> Option<MovePos> {
    let val = v?;
    match snapshot {
        GameSnapshot::Normal(_) => val.as_u64().map(|i| MovePos::Normal(i as usize)),
        GameSnapshot::Ultimate(_) => {
            let arr = val.as_array()?;
            if arr.len() != 2 {
                return None;
            }
            Some(MovePos::Ultimate(
                arr[0].as_u64()? as usize,
                arr[1].as_u64()? as usize,
            ))
        }
    }
}

fn pick_pseudo_random<T: Copy>(items: &[T]) -> Option<T> {
    if items.is_empty() {
        return None;
    }
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos() as usize)
        .unwrap_or(0);
    Some(items[nanos % items.len()])
}
