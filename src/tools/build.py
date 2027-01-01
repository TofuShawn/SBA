# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""Build the SBA native engines into bin/: sba_game.dll/.so (the Ultimate
state layer) and sba_engine.dll/.so (the native engine: Rust dispatch linking
the C search kernels).

Since D97 both artifacts are Rust cdylibs built by cargo. The C kernels
(`src/engines/*.c`) are compiled by `crates/sba-engine/build.rs`; this script no
longer invokes a C compiler itself.

Cargo route:
1. a local cargo on PATH builds the host target
2. otherwise WSL's cargo cross-builds x86_64-pc-windows-gnu (user's winbox)

Usage:
  python src/tools/build.py          # release (ThinLTO)
  python src/tools/build.py --fast   # dev-opt (no LTO, parallel codegen)
"""

import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))  # src/tools/
ROOT = os.path.dirname(os.path.dirname(HERE))  # the repo root (workspace)
TARGET_DIR = os.path.join(ROOT, "target")  # workspace-shared cargo output
BIN = os.path.join(ROOT, "bin")  # every compiled artifact lands here
MANIFEST = os.path.join(ROOT, "Cargo.toml")

# (cargo package, artifact stem) — both are cdylibs in the root workspace.
# The sba-engine package name carries a hyphen (cargo convention); the
# produced cdylib keeps the underscore so the loader paths stay put.
CRATES = (
    ("sba_game", "sba_game"),
    ("sba-engine", "sba_engine"),
)
BINS = (("sba-tui", "sba_tui"),)


def wsl_path(win_path):
    """Translate a Windows path into the WSL /mnt/<drive> form."""
    drive, rest = os.path.splitdrive(os.path.abspath(win_path))
    if not drive:
        # os.path.splitdrive("/home/x") == ("", "/home/x") on POSIX
        raise RuntimeError("wsl_path() needs a Windows drive path, got %r" % win_path)
    return "/mnt/" + drive[0].lower() + rest.replace("\\", "/")


def build_rust(fast=False):
    """cargo build both cdylibs and copy them into bin/. Returns 0 on
    success; a missing cargo reports 1 (the native engine is mandatory)."""
    local_cargo = shutil.which("cargo")
    target_windows = sys.platform == "win32"
    profile_args = ["--profile", "dev-opt"] if fast else ["--release"]
    profile_dir = "dev-opt" if fast else "release"
    produced_dir = os.path.join(TARGET_DIR, profile_dir)
    if local_cargo:
        cmd = [local_cargo, "build", *profile_args, "--manifest-path", MANIFEST]
        for pkg, _ in (*CRATES, *BINS):
            cmd += ["-p", pkg]
        print("building rust:", " ".join(cmd))
        r = subprocess.run(cmd, capture_output=True, text=True)
    else:
        # WSL route: only worth it for a Windows dll, which needs the
        # x86_64-pc-windows-gnu std installed in the WSL rustup
        try:
            have = subprocess.run(
                ["wsl", "bash", "-lc", "command -v cargo"],
                capture_output=True,
                text=True,
                timeout=30,
            )
        except (OSError, subprocess.TimeoutExpired):
            have = None
        if not (have and have.returncode == 0 and have.stdout.strip()):
            print(
                "cargo not found — the native engine (sba_engine/sba_game) is "
                "not built; install Rust or build inside WSL",
                file=sys.stderr,
            )
            return 1
        check = subprocess.run(
            [
                "wsl",
                "bash",
                "-lc",
                "rustup target list --installed | grep -q x86_64-pc-windows-gnu",
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if check.returncode != 0:
            print(
                "WSL cargo lacks the x86_64-pc-windows-gnu std — native engine "
                "skipped (`rustup target add x86_64-pc-windows-gnu` in WSL)",
                file=sys.stderr,
            )
            return 1
        # wsl.exe JOINS its arguments before exec, which destroys `bash -lc
        # script arg` positional passing — invoke cargo by its absolute
        # login-PATH location instead: pure argv, no shell string, nothing
        # to splice (Mimosa: command injection)
        cargo_path = have.stdout.strip()
        cmd = [
            "wsl",
            cargo_path,
            "build",
            *profile_args,
            "--target",
            "x86_64-pc-windows-gnu",
            "--manifest-path",
            wsl_path(MANIFEST),
        ]
        for pkg, _ in (*CRATES, *BINS):
            cmd += ["-p", pkg]
        print("building rust:", cmd[1])
        r = subprocess.run(cmd, capture_output=True, text=True)
        produced_dir = os.path.join(TARGET_DIR, "x86_64-pc-windows-gnu", profile_dir)
        target_windows = True

    if r.returncode != 0:
        print(r.stderr[-2000:], file=sys.stderr)
        return 1

    os.makedirs(BIN, exist_ok=True)
    for _, stem in CRATES:
        if target_windows:
            produced = os.path.join(produced_dir, stem + ".dll")
            dest = os.path.join(BIN, stem + ".dll")
        else:
            produced = os.path.join(produced_dir, "lib" + stem + ".so")
            dest = os.path.join(BIN, stem + ".so")
        if not os.path.isfile(produced):
            print(f"cargo reported success but {produced} is missing", file=sys.stderr)
            return 1
        shutil.copyfile(produced, dest)
        print(f"built: {dest} ({os.path.getsize(dest)} bytes)")
    for _, stem in BINS:
        suffix = ".exe" if target_windows else ""
        produced = os.path.join(produced_dir, stem + suffix)
        dest = os.path.join(BIN, stem + suffix)
        if not os.path.isfile(produced):
            print(f"cargo reported success but {produced} is missing", file=sys.stderr)
            return 1
        shutil.copyfile(produced, dest)
        if not target_windows:
            os.chmod(dest, 0o755)
        print(f"built: {dest} ({os.path.getsize(dest)} bytes)")
    return 0


if __name__ == "__main__":
    fast_flag = "--fast" in sys.argv[1:] or os.environ.get("SBA_FAST_BUILD") == "1"
    sys.exit(build_rust(fast=fast_flag))
