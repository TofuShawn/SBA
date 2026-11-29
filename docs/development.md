# Development guide / 開發指南

Everything a human needs to work on this repo in one screen. The canonical
entry point is the root task runner — **`python dev.py`** lists every task;
each one wraps the exact invocation shape that works on this toolchain
(Windows Python + WSL mingw gcc + WSL cargo), so nobody re-derives
command-line quoting from scratch.

## Prerequisites / 環境需求

- **Python 3.12** with a `.venv` at the repo root (`pip install -r
  requirements.txt -r requirements-dev.txt`; torch optional, see README).
  This is the version CI and the release build use, and the floor
  `numpy>=2.5.5` imposes — keep the venv to it; a newer interpreter is
  untested.
- **WSL** with `mingw-w64-gcc` (the C cross-compiler → `bin/sba_engine.dll` on
  Windows, plain `gcc` → `bin/sba_engine.so` elsewhere — the artifact is named
  after the build host)
  and **rustup** with the `x86_64-pc-windows-gnu` target (→ `bin/sba_game.dll`
  + the sba-core exes) — or any local gcc/cargo; `src/tools/build.py` probes
  PATH first and falls back to WSL. Every compiled artifact lands in `bin/`,
  which is gitignored as a whole.
- ruff lives **only in `.venv`** — always via `python -m ruff` or dev.py

## Branch model / 分支模型

- **`main`** — the release line. CI runs on push; `v*` tags trigger the
  release workflow (written notes from `docs/releases/<tag>.md`).
- **`dev`** — the integration branch. CI also runs on push, so work lands
  here CI-green before any merge to main. Feature branches PR into `dev`.
- **Merges are squash-only** (repo setting — merge commits and rebase
  merges are disabled): one commit per PR on `main`, so a release tag maps
  to exactly the shipped content, and the dev-side fix-up chain (format /
  CI follow-ups) never leaks into the release line. Keep PR titles
  conventional-commit shaped — the squash commit inherits the title.
- **`archive/*`** — frozen history, never merged: `python-reference` is the
  Python implementation the Rust core replaced, `refactored` is the UI
  rewrite line from late 2026. Kept for archaeology, not for work.

## Tasks / 常用命令

| Task | What it does |
|---|---|
| `python dev.py build` | compile all natives into `bin/`: sba_engine.dll/.so (C), sba_game.dll/.so (Rust state layer), the sba-core bench binary |
| `python dev.py test` | the pytest suite (args forwarded; count via `pytest tests --collect-only -q`) |
| `python dev.py lint` | ruff check (F+E9+E7+B+SIM+PERF, see pyproject.toml) |
| `python dev.py mypy` | mypy on the two ctypes FFI boundary modules (`engines/cengine.py` + `az/rustbridge.py`, `--check-untyped-defs`; scope config in pyproject `[tool.mypy]`) |
| `python dev.py complexity` | C901 on `src/ui` + AST function-length report (>50 lines, `def` line to block end) on `src/` — warn-only, always exit 0 (graduates into a gate after the GamePage split) |
| `python dev.py format` | ruff format --check (CI gate; `format-write` applies) |
| `python dev.py fmt` | `cargo fmt --all -- --check` (CI gate; `fmt-write` applies across the workspace) |
| `python dev.py clippy` | cargo clippy -D warnings on sba-game |
| `python dev.py clippy-core` | cargo clippy -D warnings on sba-core (CI Linux gate, default wgpu) |
| `python dev.py cgate` | C warnings gate: `-Wall -Wextra -Werror` over all five C files |
| `python dev.py bench-selfplay` | self-play A/B: mp.Pool path vs rust exe (pos/s, speedup; D56) |
| `python dev.py test-rust` | cargo test: sba-game (default) + sba-core (cpu backend, no GPU) |
| `python dev.py coverage` | the pytest suite with coverage; the floor (65%) lives in pyproject `[tool.coverage.report]` |

A "ready to commit" state = `lint` + `format` + `fmt` + `mypy` + `clippy`
+ `clippy-core` + `cgate` + `test-rust` + `test` all green. CI runs the
same gates (plus the CLI entry smoke and, on Linux, the coverage floor) on
both ubuntu and windows.

## Commit convention / 提交規範

Conventional Commits in the house style; `.gitmessage` is the commit
template — set it once per clone with
`git config commit.template .gitmessage` (repo-local config, already set
here):

- **Type**: `feat` / `fix` / `refactor` / `docs` / `test` / `chore` / `perf` / `ci`
- **Scope**: the area touched — `sba-core`, `sba-game`, `az-train`,
  `selfplay-bridge`, `engines`, `qt`, `tui`, `config`, `deps`, `structure`;
  omitted for repo-wide docs/chore
- **Subject**: imperative, lowercase start, no trailing period; an em-dash
  clause for the why/how when it fits —
  `fix(config): TOML-safe save — section-bounded rewriter, verify-before-write`
- **Body**: the why plus the evidence — gates run (with counts), numbers
  measured, the decision (Dxx) it implements; never a diff narration
- One logical change per commit, intermediate states green

## Layout / 佈局

One rule since D60: **src/ = everything by function** (D36's flat src/
amended — the former native/ dissolved into it). Since D61 the root
Python modules group into one-level function packages; `config.py` stays
the root leaf anchor.

- `src/core/` — the game state layer: `game.py` (rules + bitboards)
- `src/engines/` — the AI search stack: `ai.py` (the facade),
  `cbridge.py`, `cengine.py` (the ctypes boundary), plus
  the five C engines (`sba_*.c` + `sba_ultt.h`) that build.py compiles into
  `bin/sba_engine.dll` (or `.so` on a POSIX host) — the native engine
  IS the search backend (the pure-Python mcts/minimax stack retired with the
  removal project)
- `src/az/` — the AlphaZero stack: `alphazero.py` (training +
  self-play), `rustselfplay.py`, `rustbridge.py`; the `sba_game.dll`
  state-layer cdylib it loads is copied into `bin/` by build.py
- `src/analysis/` — read-only inspection: `analysis.py`, `tablebase.py`,
  `books.py`
- `src/ui/` — the front ends: `qtui.py` (PySide6), `tui.py` (Textual),
  `tui_tools.py` (bench/train TUIs), `cli_output.py` (shared rich
  console)
- `src/session/` — `SBA.py`, the entry point behind the root `sba.py`
  shim: session state, CLI routing, self-tests
- `src/sba-game/`, `src/sba-core/` — the two Rust crates; the root
  `Cargo.toml` is a minimal workspace (members + profiles), one
  `Cargo.lock`, cargo output in the root `target/`
- `src/tools/` — the dev harnesses: `build.py` (C DLL + cdylib copy),
  `bench_selfplay.py`, `parity_search.py`
- `tests/` — the pytest suite; DLL-gated files skip themselves cleanly
  (count via `pytest tests --collect-only -q`)
- `docs/decisions.md` — every design decision, append-only (D1…)
- `docs/releases/<tag>.md` — the release notes each tag publishes
- `logs/` — gitignored scratch (bench artifacts, spike scripts)

The human contract is unchanged: `python dev.py` (from the repo root)
still runs every task.
