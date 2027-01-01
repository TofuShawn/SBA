// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! Compile and link the C search engines (`src/engines/*.c`) directly into
//! the `sba-engine` cdylib with zero extra Cargo dependencies.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::SystemTime;

const C_SOURCES: [&str; 8] = [
    "sba_ultt.c",
    "sba_rollout.c",
    "sba_mcts.c",
    "sba_rave.c",
    "sba_mcps.c",
    "sba_ubfm.c",
    "sba_hybrid.c",
    "sba_minimax.c",
];

const C_HEADERS: [&str; 3] = ["sba_ultt.h", "sba_tree_common.h", "sba_bb_common.h"];

/// True when `prog` can actually be spawned (e.g. `cl.exe` on a plain MSVC
/// target whose PATH has no Visual Studio developer environment).
fn tool_runs(prog: &str) -> bool {
    Command::new(prog)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok()
}

fn mtime(p: &Path) -> Option<SystemTime> {
    fs::metadata(p).ok()?.modified().ok()
}

fn needs_rebuild(src: &Path, obj: &Path, newest_header: Option<SystemTime>) -> bool {
    let Some(obj_t) = mtime(obj) else {
        return true;
    };
    if let Some(src_t) = mtime(src) {
        if src_t > obj_t {
            return true;
        }
    }
    if let Some(hdr_t) = newest_header {
        if hdr_t > obj_t {
            return true;
        }
    }
    false
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let engines_dir = manifest_dir
        .parent()
        .expect("crates/")
        .parent()
        .expect("repo root")
        .join("src")
        .join("engines");
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let target = env::var("TARGET").unwrap_or_default();
    let opt_level = env::var("OPT_LEVEL").unwrap_or_else(|_| String::from("3"));
    // Intentionally keep at least -O1 for debug builds so MCTS rollouts stay playable.
    let c_opt = match opt_level.as_str() {
        "0" => "-O1",
        "1" => "-O2",
        _ => "-O3",
    };

    for name in C_SOURCES.iter().chain(C_HEADERS.iter()) {
        println!(
            "cargo:rerun-if-changed={}",
            engines_dir.join(name).display()
        );
    }

    let newest_header = C_HEADERS
        .iter()
        .filter_map(|h| mtime(&engines_dir.join(h)))
        .max();

    let is_windows = target.contains("windows");
    // An MSVC target only takes the cl/lib path when cl.exe is really on
    // PATH; GitHub's windows-latest runner sets up MinGW instead, so fall
    // back to the gcc/ar branch like the pre-MSVC build script did.
    let msvc_cc = env::var("CC").unwrap_or_else(|_| String::from("cl.exe"));
    let is_msvc = target.contains("msvc")
        && Path::new(&msvc_cc)
            .file_stem()
            .and_then(|s| s.to_str())
            .is_some_and(|s| s.eq_ignore_ascii_case("cl"))
        && tool_runs(&msvc_cc);
    let (cc, ar) = if is_msvc {
        (
            msvc_cc,
            env::var("AR").unwrap_or_else(|_| String::from("lib.exe")),
        )
    } else if target.contains("windows-gnu") {
        (
            env::var("CC_x86_64_pc_windows_gnu")
                .unwrap_or_else(|_| String::from("x86_64-w64-mingw32-gcc")),
            env::var("AR_x86_64_pc_windows_gnu")
                .unwrap_or_else(|_| String::from("x86_64-w64-mingw32-ar")),
        )
    } else {
        (
            env::var("CC").unwrap_or_else(|_| String::from("gcc")),
            env::var("AR").unwrap_or_else(|_| String::from("ar")),
        )
    };

    let obj_ext = if is_msvc { ".obj" } else { ".o" };
    let msvc_opt = if opt_level == "0" { "/Od" } else { "/O2" };
    let mingw_on_msvc = !is_msvc && is_windows && target.contains("msvc");
    let mut objs = Vec::with_capacity(C_SOURCES.len());
    let mut dirty = Vec::new();
    for src in C_SOURCES {
        let src_path = engines_dir.join(src);
        let obj_path = out_dir.join(src.replace(".c", obj_ext));
        if needs_rebuild(&src_path, &obj_path, newest_header) {
            dirty.push((src, src_path, obj_path.clone()));
        }
        objs.push(obj_path);
    }

    let rebuilt = !dirty.is_empty();
    if rebuilt {
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(dirty.len());
            for (src, src_path, obj_path) in dirty {
                let cc_ref = &cc;
                let engines_ref = &engines_dir;
                handles.push(s.spawn(move || {
                    let mut cmd = Command::new(cc_ref);
                    if is_msvc {
                        cmd.arg("/nologo")
                            .arg(msvc_opt)
                            .arg("/std:c11")
                            .arg("/W3")
                            .arg(format!("/I{}", engines_ref.display()))
                            .arg("/c")
                            .arg(format!("/Fo{}", obj_path.display()))
                            .arg(&src_path);
                    } else {
                        cmd.arg(c_opt)
                            .arg("-fPIC")
                            .arg("-std=c11")
                            .arg("-Wall")
                            .arg("-Wextra")
                            .arg("-I")
                            .arg(engines_ref);
                        if !is_windows {
                            cmd.arg("-D__stdcall=");
                        } else if mingw_on_msvc {
                            // MinGW gcc objects linked by MSVC link.exe lack libgcc's ___chkstk_ms;
                            // disable stack probes and warn if any frame nears the 4 KiB page boundary.
                            cmd.arg("-mno-stack-arg-probe").arg("-Wstack-usage=3072");
                        }
                        cmd.arg("-c").arg("-o").arg(&obj_path).arg(&src_path);
                    }
                    let status = cmd
                        .status()
                        .unwrap_or_else(|e| panic!("failed to spawn C compiler `{cc_ref}`: {e}"));
                    assert!(status.success(), "C compilation failed for {src}");
                }));
            }
            for h in handles {
                h.join().expect("C compiler worker thread panicked");
            }
        });
    }

    let archive = out_dir.join(if is_msvc {
        "sba_c_engine.lib"
    } else {
        "libsba_c_engine.a"
    });
    if rebuilt || !archive.exists() {
        if archive.exists() {
            let _ = fs::remove_file(&archive);
        }
        let mut ar_cmd = Command::new(&ar);
        if is_msvc {
            ar_cmd
                .arg("/NOLOGO")
                .arg(format!("/OUT:{}", archive.display()));
            for obj in &objs {
                ar_cmd.arg(obj);
            }
        } else {
            ar_cmd.arg("rcs").arg(&archive);
            for obj in &objs {
                ar_cmd.arg(obj);
            }
        }
        let status = ar_cmd
            .status()
            .unwrap_or_else(|e| panic!("failed to spawn archiver `{ar}`: {e}"));
        assert!(status.success(), "archiving {} failed", archive.display());
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=sba_c_engine");
}
