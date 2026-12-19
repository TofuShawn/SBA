# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""Build the SBA native engines: bin/sba_engine.dll (or .so, after the build
host) and — when a Rust toolchain exists — bin/sba_game.dll, the state-layer
cdylib.

Both land in bin/ at the repo root, never in the source tree: everything in
there is a build artifact, so .gitignore can exclude the directory in one line
instead of enumerating (directory x extension) globs and losing one.
Intermediate .o files are deleted once linked; there is no incremental build.

C modules: sba_ultt.c (shared rules) + sba_rollout.c (plain/pattern) +
sba_mcts.c (full tree search) + sba_minimax.c (normal solve / ultimate
alpha-beta / flat MCTS). One shared object exports everything. All five live
in src/engines/ beside the engine modules they serve.

Compiler search order:
1. a Windows gcc/clang on PATH (native build)
2. WSL's mingw-w64 cross compiler (x86_64-w64-mingw32-gcc), if WSL exists —
   installs via `pacman -S mingw-w64-gcc` on an Arch WSL

Rust (sba-game crate, a workspace member): cargo on PATH builds the host
target; otherwise WSL's cargo builds the x86_64-pc-windows-gnu target when
its std is installed (`rustup target add x86_64-pc-windows-gnu`). No cargo
-> skipped with a note. Since D65 there is no pure-Python Ultimate game
left to fall back to, so a build without this library can only run the
Normal mode. Both routes land the cdylib in the workspace-shared target/
at the repo root; this script copies it into bin/.

Usage:  python src/tools/build.py
"""

import contextlib
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))  # src/tools/
ROOT = os.path.dirname(os.path.dirname(HERE))  # the repo root (workspace)
SRC = os.path.join(ROOT, "src")
ENGINES = os.path.join(SRC, "engines")  # C sources only; artifacts go to BIN
AZ = os.path.join(SRC, "az")  # Rust state-layer SOURCE; the cdylib goes to BIN
# Everything compiles into bin/ at the repo root: a single directory that is
# wholly ignored, so a new artifact kind cannot leak into git unnoticed.
BIN = os.path.join(ROOT, "bin")
OUT = os.path.join(BIN, "sba_engine" + (".dll" if os.name == "nt" else ".so"))
SOURCES = ["sba_ultt.c", "sba_rollout.c", "sba_mcts.c", "sba_rave.c", "sba_minimax.c"]

RUST_DIR = os.path.join(SRC, "sba-game")
RUST_MANIFEST = os.path.join(RUST_DIR, "Cargo.toml")
TARGET_DIR = os.path.join(ROOT, "target")  # workspace-shared cargo output
# cargo names the cdylib sba_game.dll (Windows) / libsba_game.so (Linux);
# both are copied into bin/ under the loader-facing name (no lib prefix).
RUST_PRODUCED = "sba_game.dll" if os.name == "nt" else "libsba_game.so"
RUST_LIB = "sba_game.dll" if os.name == "nt" else "sba_game.so"


def build_rust():
    """cargo build the sba_game cdylib. Best-effort in the sense that it
    reports 0 when cargo is absent, but the result is not optional any more:
    without this library there is no Ultimate game (D65)."""
    if not os.path.isfile(RUST_MANIFEST):
        return 0
    cargo = shutil.which("cargo")
    if cargo:
        cmd = [cargo, "build", "--release", "--manifest-path", RUST_MANIFEST]
        produced = os.path.join(TARGET_DIR, "release", RUST_PRODUCED)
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
                "cargo not found — sba_game (Rust state layer) skipped; "
                "Ultimate mode will not run without it",
                file=sys.stderr,
            )
            return 0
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
                "WSL cargo lacks the x86_64-pc-windows-gnu std — sba_game "
                "skipped (`rustup target add x86_64-pc-windows-gnu` in WSL "
                "enables it); Ultimate mode will not run without it",
                file=sys.stderr,
            )
            return 0
        # wsl.exe JOINS its arguments before exec, which destroys `bash -lc
        # script arg` positional passing — invoke cargo by its absolute
        # login-PATH location instead: pure argv, no shell string, nothing
        # to splice (Mimosa: command injection)
        cargo_path = have.stdout.strip()
        cmd = [
            "wsl",
            cargo_path,
            "build",
            "--release",
            "--target",
            "x86_64-pc-windows-gnu",
            "--manifest-path",
            wsl_path(RUST_MANIFEST),
        ]
        produced = os.path.join(TARGET_DIR, "x86_64-pc-windows-gnu", "release", RUST_PRODUCED)
    print("building rust:", " ".join(cmd) if cmd[0] != "wsl" else cmd[1])
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr[-2000:], file=sys.stderr)
        return 1
    out = os.path.join(BIN, RUST_LIB)
    os.makedirs(BIN, exist_ok=True)
    shutil.copyfile(produced, out)
    print(f"built: {out} ({os.path.getsize(out)} bytes)")
    return 0


def find_compiler():
    for exe in ("gcc", "clang", "cc"):
        path = shutil.which(exe)
        if path:
            return [path]
    try:
        r = subprocess.run(
            ["wsl", "x86_64-w64-mingw32-gcc", "--version"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if r.returncode == 0:
            return ["wsl", "x86_64-w64-mingw32-gcc"]
    except (OSError, subprocess.TimeoutExpired):
        pass
    return None


def wsl_path(win_path):
    """Translate a Windows path into the WSL /mnt/<drive> form."""
    drive, rest = os.path.splitdrive(os.path.abspath(win_path))
    if not drive:
        # os.path.splitdrive("/home/x") == ("", "/home/x") on POSIX
        raise RuntimeError("wsl_path() needs a Windows drive path, got %r" % win_path)
    return "/mnt/" + drive[0].lower() + rest.replace("\\", "/")


def main():
    for src in SOURCES:
        if not os.path.isfile(os.path.join(ENGINES, src)):
            print(f"missing source: {src}", file=sys.stderr)
            return 1
    rc = build_rust()
    if rc:
        return rc
    cc = find_compiler()
    if cc is None:
        print(
            "no C compiler found — install gcc on Windows, or run "
            "`pacman -S mingw-w64-gcc` inside WSL (Arch)",
            file=sys.stderr,
        )
        return 1
    os.makedirs(BIN, exist_ok=True)
    objs = []
    # Linux-hosted gcc (incl. CI) doesn't know __stdcall; Windows targets get
    # a static link so the DLL carries its own libgcc/pthread runtime.
    target_windows = (cc[0] == "wsl") or sys.platform == "win32"
    extra = []
    link_extra = []
    if not target_windows:
        extra.append("-D__stdcall=")
        link_extra.append("-lm")
    elif cc[0] != "wsl":
        extra.append("-static")
    for src in SOURCES:
        obj = src.replace(".c", ".o")
        src_path = os.path.join(ENGINES, src)
        obj_path = os.path.join(BIN, obj)
        if cc[0] == "wsl":
            src_path, obj_path = wsl_path(src_path), wsl_path(obj_path)
        cmd = cc + ["-O2", "-fPIC", "-Wall", "-Wextra", "-c", "-o", obj_path, src_path] + extra
        print("compiling:", " ".join(cmd))
        r = subprocess.run(cmd, capture_output=True, text=True)
        # Compiler warnings used to be swallowed on a successful build
        # (capture_output + only printing stderr on failure). Surface them;
        # the CI lint job additionally enforces -Werror via -fsyntax-only.
        if r.stderr.strip():
            print(r.stderr.rstrip(), file=sys.stderr)
        if r.returncode != 0:
            return 1
        objs.append(obj)
    out = OUT
    if cc[0] == "wsl":
        out = wsl_path(OUT)
    obj_paths = [
        (wsl_path(os.path.join(BIN, o)) if cc[0] == "wsl" else os.path.join(BIN, o)) for o in objs
    ]
    cmd = cc + ["-O2", "-shared", "-o", out] + extra + obj_paths + link_extra
    print("linking:", " ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True)
    # The .o files have no second reader: this build is always full, never
    # incremental, so leaving them behind just pollutes the tree.
    for o in objs:
        with contextlib.suppress(OSError):
            os.remove(os.path.join(BIN, o))
    if r.returncode != 0:
        print(r.stderr[-2000:], file=sys.stderr)
        return 1
    print(f"built: {OUT} ({os.path.getsize(OUT)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
