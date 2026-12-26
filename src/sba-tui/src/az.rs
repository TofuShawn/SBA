// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! Persistent subprocess client for `sba_debug serve` (native Vulkan / burn
//! AlphaZero inference). Reuses the exact JSON wire contract from D85/D86.

use sba_game::SbaGame;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::Duration;

const BANNER_TIMEOUT: Duration = Duration::from_secs(30);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(60);
const STDERR_TAIL_BYTES: usize = 4096;

/// Ensures a spawned child is killed and reaped if `AzServer::spawn` returns
/// early on any error path.
struct ChildGuard(Option<Child>);

impl ChildGuard {
    fn as_mut(&mut self) -> &mut Child {
        self.0.as_mut().expect("ChildGuard already disarmed")
    }

    fn disarm(mut self) -> Child {
        self.0.take().expect("ChildGuard already disarmed")
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(mut child) = self.0.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

#[derive(Clone, Debug)]
pub struct AzRuntimeInfo {
    pub backend: String,
    pub device: String,
    pub coopmat: bool,
    pub channels: usize,
    pub blocks: usize,
}

impl AzRuntimeInfo {
    pub fn short_label(&self) -> String {
        let mode = if self.coopmat { "fp16 CoopMat" } else { "fp32" };
        if self.backend.eq_ignore_ascii_case("vulkan") {
            format!(
                "Vulkan | {} | {}chx{}b | {mode}",
                self.device, self.channels, self.blocks
            )
        } else {
            format!(
                "{} | {} | {}chx{}b",
                self.backend, self.device, self.channels, self.blocks
            )
        }
    }
}

pub type AnalysisOutput = (Vec<crate::state::AssistItem>, (f64, f64, f64));

pub struct AzServer {
    child: Child,
    stdin: ChildStdin,
    rx_lines: mpsc::Receiver<Result<Option<String>, String>>,
    stderr_tail: Arc<Mutex<String>>,
    pub info: AzRuntimeInfo,
}

impl AzServer {
    /// Probe standard repo / release paths for `sba_debug` and the default
    /// Ultimate `.safetensors` checkpoint, then start a persistent `serve`
    /// worker and parse its ready banner.
    pub fn spawn_default() -> Result<Self, String> {
        let exe = find_sba_debug()
            .ok_or_else(|| String::from("sba_debug binary not found (build sba-core first)"))?;
        let weights = find_weights()
            .ok_or_else(|| String::from("models/az_ultimate.safetensors not found"))?;
        Self::spawn(&exe, &weights)
    }

    fn format_with_stderr(stderr_tail: &Arc<Mutex<String>>, msg: String) -> String {
        let tail = stderr_tail
            .lock()
            .map(|s| s.trim().to_string())
            .unwrap_or_default();
        if tail.is_empty() {
            msg
        } else {
            format!("{msg} (stderr: {tail})")
        }
    }

    pub fn spawn(exe: &Path, weights: &Path) -> Result<Self, String> {
        let child = Command::new(exe)
            .arg("serve")
            .arg("--weights")
            .arg(weights)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("spawn {}: {e}", exe.display()))?;
        let mut guard = ChildGuard(Some(child));

        let stdin = guard
            .as_mut()
            .stdin
            .take()
            .ok_or_else(|| String::from("failed to open sba_debug stdin"))?;
        let stdout = guard
            .as_mut()
            .stdout
            .take()
            .ok_or_else(|| String::from("failed to open sba_debug stdout"))?;
        let stderr = guard.as_mut().stderr.take();

        let stderr_tail = Arc::new(Mutex::new(String::new()));
        if let Some(mut err_pipe) = stderr {
            let tail_ref = Arc::clone(&stderr_tail);
            thread::spawn(move || {
                let mut buf = [0u8; 512];
                while let Ok(n) = err_pipe.read(&mut buf) {
                    if n == 0 {
                        break;
                    }
                    let chunk = String::from_utf8_lossy(&buf[..n]);
                    if let Ok(mut s) = tail_ref.lock() {
                        s.push_str(&chunk);
                        if s.len() > STDERR_TAIL_BYTES {
                            let drop_to = s.len() - STDERR_TAIL_BYTES;
                            let split = s
                                .char_indices()
                                .find(|(i, _)| *i >= drop_to)
                                .map(|(i, _)| i)
                                .unwrap_or(s.len());
                            s.drain(..split);
                        }
                    }
                }
            });
        }

        let (tx_lines, rx_lines) = mpsc::channel::<Result<Option<String>, String>>();
        thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            loop {
                let mut line = String::new();
                match reader.read_line(&mut line) {
                    Ok(0) => {
                        let _ = tx_lines.send(Ok(None));
                        break;
                    }
                    Ok(_) => {
                        if tx_lines.send(Ok(Some(line))).is_err() {
                            break;
                        }
                    }
                    Err(e) => {
                        let _ = tx_lines.send(Err(e.to_string()));
                        break;
                    }
                }
            }
        });

        let line = match rx_lines.recv_timeout(BANNER_TIMEOUT) {
            Ok(Ok(Some(l))) => l,
            Ok(Ok(None)) => {
                return Err(Self::format_with_stderr(
                    &stderr_tail,
                    String::from("sba_debug exited before ready banner"),
                ));
            }
            Ok(Err(e)) => {
                return Err(Self::format_with_stderr(
                    &stderr_tail,
                    format!("read ready banner: {e}"),
                ));
            }
            Err(_) => {
                return Err(Self::format_with_stderr(
                    &stderr_tail,
                    String::from("timed out waiting for sba_debug ready banner"),
                ));
            }
        };

        let banner: Value = serde_json::from_str(line.trim()).map_err(|e| {
            Self::format_with_stderr(&stderr_tail, format!("bad ready banner: {e}"))
        })?;
        if banner.get("type").and_then(Value::as_str) != Some("ready") {
            return Err(Self::format_with_stderr(
                &stderr_tail,
                format!("unexpected sba_debug banner: {banner}"),
            ));
        }

        let info = AzRuntimeInfo {
            backend: banner
                .get("backend")
                .and_then(Value::as_str)
                .unwrap_or("native")
                .to_string(),
            device: banner
                .get("device")
                .and_then(Value::as_str)
                .unwrap_or("GPU")
                .to_string(),
            coopmat: banner
                .get("coopmat")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            channels: banner
                .get("channels")
                .and_then(Value::as_u64)
                .unwrap_or(128) as usize,
            blocks: banner.get("blocks").and_then(Value::as_u64).unwrap_or(5) as usize,
        };

        Ok(Self {
            child: guard.disarm(),
            stdin,
            rx_lines,
            stderr_tail,
            info,
        })
    }

    fn request(&mut self, payload: &Value) -> Result<Value, String> {
        let line = payload.to_string();
        writeln!(self.stdin, "{line}").map_err(|e| {
            Self::format_with_stderr(&self.stderr_tail, format!("write sba_debug: {e}"))
        })?;
        self.stdin.flush().map_err(|e| {
            Self::format_with_stderr(&self.stderr_tail, format!("flush sba_debug: {e}"))
        })?;
        let resp = match self.rx_lines.recv_timeout(REQUEST_TIMEOUT) {
            Ok(Ok(Some(l))) => l,
            Ok(Ok(None)) => {
                return Err(Self::format_with_stderr(
                    &self.stderr_tail,
                    String::from("sba_debug pipe closed"),
                ));
            }
            Ok(Err(e)) => {
                return Err(Self::format_with_stderr(
                    &self.stderr_tail,
                    format!("read sba_debug: {e}"),
                ));
            }
            Err(_) => {
                return Err(Self::format_with_stderr(
                    &self.stderr_tail,
                    String::from("sba_debug request timed out"),
                ));
            }
        };
        let v: Value = serde_json::from_str(resp.trim()).map_err(|e| {
            Self::format_with_stderr(&self.stderr_tail, format!("bad sba_debug json: {e}"))
        })?;
        if !v.get("ok").and_then(Value::as_bool).unwrap_or(false) {
            let msg = v
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("sba_debug returned ok=false");
            return Err(msg.to_string());
        }
        Ok(v)
    }

    pub fn reset(&mut self) -> Result<(), String> {
        let _ = self.request(&json!({ "op": "reset" }))?;
        Ok(())
    }

    /// Run an AlphaZero search on `game`, returning `(move_code, root_value)`.
    pub fn search(
        &mut self,
        game: &SbaGame,
        sims: u32,
        tree_reuse: bool,
    ) -> Result<(Option<i32>, f64), String> {
        let (px, po, mx, mo, current, active) = ultimate_bit_parts(game);
        let req = json!({
            "op": "search",
            "px": px,
            "po": po,
            "mx": mx,
            "mo": mo,
            "current": current,
            "active": active,
            "sims": sims,
            "c_puct": 1.5,
            "tree_reuse": tree_reuse,
        });
        let resp = self.request(&req)?;
        let mv = resp.get("move").and_then(Value::as_i64).map(|x| x as i32);
        let val = resp.get("value").and_then(Value::as_f64).unwrap_or(0.0);
        Ok((mv, val))
    }

    /// Run an AlphaZero root analysis on `game`, returning `(items, rates)` in 0..100 percentages.
    pub fn analyze(
        &mut self,
        game: &SbaGame,
        sims: u32,
        top_k: usize,
    ) -> Result<AnalysisOutput, String> {
        let (px, po, mx, mo, current, active) = ultimate_bit_parts(game);
        let req = json!({
            "op": "analyze",
            "px": px,
            "po": po,
            "mx": mx,
            "mo": mo,
            "current": current,
            "active": active,
            "sims": sims,
            "c_puct": 1.5,
            "top_k": top_k,
        });
        let resp = self.request(&req)?;
        let rates_arr = resp
            .get("rates")
            .and_then(Value::as_array)
            .ok_or_else(|| String::from("sba_debug analyze missing rates"))?;
        if rates_arr.len() != 3 {
            return Err(String::from("sba_debug analyze bad rates length"));
        }
        let rates = (
            rates_arr[0].as_f64().unwrap_or(0.0) * 100.0,
            rates_arr[1].as_f64().unwrap_or(0.0) * 100.0,
            rates_arr[2].as_f64().unwrap_or(0.0) * 100.0,
        );
        let mut items = Vec::new();
        if let Some(arr) = resp.get("items").and_then(Value::as_array) {
            for it in arr.iter().take(top_k) {
                if let Some(mv_arr) = it.get("move").and_then(Value::as_array) {
                    if mv_arr.len() == 2 {
                        if let (Some(m), Some(i)) = (mv_arr[0].as_u64(), mv_arr[1].as_u64()) {
                            items.push(crate::state::AssistItem {
                                mv: crate::state::MovePos::Ultimate(m as usize, i as usize),
                                pct: it.get("pct").and_then(Value::as_f64).unwrap_or(0.0) * 100.0,
                                reason: it
                                    .get("reason")
                                    .and_then(Value::as_str)
                                    .unwrap_or("")
                                    .to_string(),
                                visits: it.get("visits").and_then(Value::as_u64).map(|v| v as u32),
                            });
                        }
                    }
                }
            }
        }
        Ok((items, rates))
    }
}

impl Drop for AzServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Convert `SbaGame` into the exact bitmask fields expected by both
/// `sba_engine` and `sba_debug serve` without needing unsafe FFI.
pub fn ultimate_bit_parts(game: &SbaGame) -> ([u16; 9], [u16; 9], u16, u16, u8, i32) {
    let (cells, macros, _c_player, active) = game.to_c_parts();
    let mut px = [0u16; 9];
    let mut po = [0u16; 9];
    for m in 0..9 {
        for i in 0..9 {
            match cells[m * 9 + i] {
                1 => px[m] |= 1u16 << i,
                2 => po[m] |= 1u16 << i,
                _ => {}
            }
        }
    }
    let mut mx = 0u16;
    let mut mo = 0u16;
    for (m, &state) in macros.iter().enumerate() {
        match state {
            1 => mx |= 1u16 << m,
            2 => mo |= 1u16 << m,
            _ => {}
        }
    }
    (px, po, mx, mo, game.current(), active)
}

pub fn find_sba_debug() -> Option<PathBuf> {
    let exe_name = if cfg!(windows) {
        "sba_debug.exe"
    } else {
        "sba_debug"
    };
    let mut candidates = vec![
        PathBuf::from("bin").join(exe_name),
        PathBuf::from("target/release").join(exe_name),
        PathBuf::from("target/dev-opt").join(exe_name),
        PathBuf::from("target/debug").join(exe_name),
    ];
    if let Ok(cur) = std::env::current_exe() {
        if let Some(dir) = cur.parent() {
            candidates.insert(0, dir.join(exe_name));
        }
    }
    candidates.into_iter().find(|p| p.is_file())
}

pub fn find_weights() -> Option<PathBuf> {
    let mut candidates = vec![
        PathBuf::from("models/az_ultimate.safetensors"),
        PathBuf::from("az_ultimate.safetensors"),
    ];
    if let Ok(cur) = std::env::current_exe() {
        if let Some(dir) = cur.parent() {
            candidates.insert(0, dir.join("models/az_ultimate.safetensors"));
            candidates.insert(1, dir.join("az_ultimate.safetensors"));
            if let Some(parent) = dir.parent() {
                candidates.insert(2, parent.join("models/az_ultimate.safetensors"));
            }
        }
    }
    candidates.into_iter().find(|p| p.is_file())
}
