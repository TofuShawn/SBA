// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! Compile and link the C search engines (`src/engines/*.c`) directly into
//! the `sba-engine` cdylib with zero extra Cargo dependencies.

use std::env;
use std::path::PathBuf;
use std::process::Command;

const C_SOURCES: [&str; 5] = [
    "sba_ultt.c",
    "sba_rollout.c",
    "sba_mcts.c",
    "sba_rave.c",
    "sba_minimax.c",
];

const C_HEADERS: [&str; 2] = ["sba_ultt.h", "sba_tree_common.h"];

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let engines_dir = manifest_dir.parent().expect("src/").join("engines");
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let target = env::var("TARGET").unwrap_or_default();

    for name in C_SOURCES.iter().chain(C_HEADERS.iter()) {
        println!(
            "cargo:rerun-if-changed={}",
            engines_dir.join(name).display()
        );
    }

    let is_windows = target.contains("windows");
    let (cc, ar) = if target.contains("windows-gnu") {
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

    let mut objs = Vec::with_capacity(C_SOURCES.len());
    for src in C_SOURCES {
        let obj = out_dir.join(src.replace(".c", ".o"));
        let mut cmd = Command::new(&cc);
        cmd.arg("-O2")
            .arg("-fPIC")
            .arg("-std=c11")
            .arg("-Wall")
            .arg("-Wextra")
            .arg("-I")
            .arg(&engines_dir);
        if !is_windows {
            cmd.arg("-D__stdcall=");
        }
        let status = cmd
            .arg("-c")
            .arg("-o")
            .arg(&obj)
            .arg(engines_dir.join(src))
            .status()
            .unwrap_or_else(|e| panic!("failed to spawn C compiler `{cc}`: {e}"));
        assert!(status.success(), "C compilation failed for {src}");
        objs.push(obj);
    }

    let archive = out_dir.join("libsba_c_engine.a");
    if archive.exists() {
        let _ = std::fs::remove_file(&archive);
    }
    let mut ar_cmd = Command::new(&ar);
    ar_cmd.arg("rcs").arg(&archive);
    for obj in &objs {
        ar_cmd.arg(obj);
    }
    let status = ar_cmd
        .status()
        .unwrap_or_else(|e| panic!("failed to spawn archiver `{ar}`: {e}"));
    assert!(status.success(), "archiving libsba_c_engine.a failed");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=sba_c_engine");
}
