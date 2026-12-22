// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! Persistent subprocess client for `sba_debug serve` (native Vulkan / burn
//! AlphaZero inference). Reuses the exact JSON wire contract from D85/D86.

use sba_game::SbaGame;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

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

pub struct AzServer {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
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

    pub fn spawn(exe: &Path, weights: &Path) -> Result<Self, String> {
        let mut child = Command::new(exe)
            .arg("serve")
            .arg("--weights")
            .arg(weights)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("spawn {}: {e}", exe.display()))?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| String::from("failed to open sba_debug stdin"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| String::from("failed to open sba_debug stdout"))?;
        let mut reader = BufReader::new(stdout);

        let mut line = String::new();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("read ready banner: {e}"))?;
        if n == 0 {
            let _ = child.kill();
            return Err(String::from("sba_debug exited before ready banner"));
        }
        let banner: Value =
            serde_json::from_str(line.trim()).map_err(|e| format!("bad ready banner: {e}"))?;
        if banner.get("type").and_then(Value::as_str) != Some("ready") {
            let _ = child.kill();
            return Err(format!("unexpected sba_debug banner: {banner}"));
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
            child,
            stdin,
            stdout: reader,
            info,
        })
    }

    fn request(&mut self, payload: &Value) -> Result<Value, String> {
        let line = payload.to_string();
        writeln!(self.stdin, "{line}").map_err(|e| format!("write sba_debug: {e}"))?;
        self.stdin
            .flush()
            .map_err(|e| format!("flush sba_debug: {e}"))?;
        let mut resp = String::new();
        let n = self
            .stdout
            .read_line(&mut resp)
            .map_err(|e| format!("read sba_debug: {e}"))?;
        if n == 0 {
            return Err(String::from("sba_debug pipe closed"));
        }
        let v: Value =
            serde_json::from_str(resp.trim()).map_err(|e| format!("bad sba_debug json: {e}"))?;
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
    let candidates = [
        PathBuf::from("models/az_ultimate.safetensors"),
        PathBuf::from("az_ultimate.safetensors"),
    ];
    candidates.into_iter().find(|p| p.is_file())
}
