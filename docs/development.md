# Development Guide

For issue reporting, pull request workflow, and licensing rules, see
[CONTRIBUTING.md](../CONTRIBUTING.md).

Use `python dev.py` at the repository root as the main entry point for local
builds, tests, and checks. It handles the Windows Python + WSL cross-compilation
flags so you do not have to maintain separate command lines.

## Prerequisites

- **Python 3.12+** in a `.venv` at the repo root (`pip install -r
  requirements.txt -r requirements-train.txt -r requirements-dev.txt`; CI runs
  on Python 3.12; `requirements.txt` is the slim player runtime,
  `requirements-train.txt` adds `numpy`/`safetensors` for training and the test
  suite, and `torch` stays optional — see [README.md](../README.md)).
- **C and Rust toolchains**: `src/tools/build.py` checks `PATH` for `gcc` /
  `clang` and `cargo` first, then falls back to WSL (`mingw-w64-gcc` + `cargo`
  with the `x86_64-pc-windows-gnu` target). Compiled libraries land in `bin/`
  (gitignored).
- **Ruff** runs from `.venv` (`python -m ruff` or `python dev.py lint`).

## Branch Model

- **`main`**: release branch. CI runs on push and pull requests; `v*` tags
  trigger the release workflow using `docs/releases/<tag>.md`.
- **`dev`**: integration branch. CI runs on push, and feature/dependency PRs
  target `dev` before promoting to `main`.
- **Squash merges on `main`**: keep PR titles in Conventional Commits style so
  release tags map cleanly to single commits.
- **`archive/*`**: read-only historical branches (`python-reference` before the
  Rust state rewrite; `refactored` from the 2026 UI refactor).

## Common Tasks (`python dev.py`)

| Task | Description |
|---|---|
| `build` | Compile `bin/sba_engine.dll`/`.so` (C), `bin/sba_game.dll`/`.so` (Rust state), and `sba-core` binaries |
| `check` | Run all 12 pre-commit gates in order (`lint` → `self-test`, fail-fast) |
| `clean` | Remove `bin/` build artifacts |
| `test` | Run `pytest tests -q` (forwards extra arguments) |
| `self-test` | Run headless CLI smoke check (`sba.py --self-test`) |
| `test-rust` | Run `cargo test` for `sba_game` and `sba-core` (`--features cpu`) |
| `lint` | Run `ruff check .` (rules configured in `pyproject.toml`) |
| `format` | Check Python formatting (`ruff format --check .`; `format-write` fixes) |
| `fmt` | Check Rust formatting (`cargo fmt --all -- --check`; `fmt-write` fixes) |
| `mypy` | Type-check FFI boundary modules (`src/engines/native.py`, `src/az/rustbridge.py`) |
| `clippy` | Run `cargo clippy -D warnings` on `sba_game` |
| `clippy-core` | Run `cargo clippy -D warnings` on `sba-core` (default native Vulkan feature) |
| `clippy-tui` | Run `cargo clippy -D warnings` on `sba-tui` (the native Rust terminal UI crate) |
| `cgate` | Check all eight C files with `-std=c11 -Wall -Wextra -Werror` |
| `report` | Check every `docs/*_Technical_Report.html` (scores, citations, figure numbering, verbatim code blocks) — the same gates CI and Release run |
| `complexity` | Print warn-only `C901` (`src/ui/`) and >50-line function report (`src/`) |
| `coverage` | Run `pytest --cov` (minimum 65% configured in `pyproject.toml`) |

Before committing, run `python dev.py check` (which executes `lint`, `format`,
`fmt`, `mypy`, `cgate`, `report`, `clippy`, `clippy-core`, `clippy-tui`,
`test-rust`, `test`, and `self-test` in order and stops on the first failure).
`clippy-core` compiles
the default native Vulkan feature (`vulkan`) without needing a GPU, and `test-rust` already
switches `sba-core` to `--no-default-features --features cpu`. On headless or
GPU-less machines, if you build `sba-core` binaries (`sba_debug`,
`sba_selfplay`, `bench_burn`) for exe-dependent `pytest` tests, pass
`--no-default-features --features cpu` (default builds enable native Vulkan
and need a Vulkan driver at runtime). The native Vulkan compute inference
backend (D76–D79, embedded `.spv`, no build-time Vulkan SDK / `glslc` needed)
is enabled by default:

```bash
cargo build --release -p sba-core --bin bench_burn --bin sba_debug --bin sba_selfplay
```

With the default features, `sba_debug`, `bench_burn`, and `sba_selfplay`
(via `worker::BatchNet`, D77) all run on the native Vulkan engine. Pass
`--no-default-features --features cpu` for a CPU-only build (free of `ash` /
Vulkan, used by headless CI), or `--no-default-features --features wgpu` for
burn/wgpu-only. On devices exposing `VK_KHR_cooperative_matrix` (subgroup 32 or 64,
16×16×16 fp16→fp32) the channels=128 3×3 convs run on cooperative matrices;
other devices keep the fp32 kernels, and `SBA_VK_FP32_CONV=1` forces the fp32
path at runtime for parity checks.

CI enforces the same gates across Linux and Windows.

## Commit Convention

Follow Conventional Commits as templated in `.gitmessage` (enable locally with
`git config commit.template .gitmessage`):

- **Type**: `feat`, `fix`, `refactor`, `docs`, `test`, `chore`, `perf`, `ci`
- **Scope**: component area (`sba-core`, `sba-game`, `az-train`,
  `selfplay-bridge`, `engines`, `qt`, `tui`, `config`, `deps`, `readme`, …),
  or omitted for repo-wide changes
- **Subject**: imperative mood, lowercase start, no trailing period
  (`fix(config): TOML-safe save — section-bounded rewriter, verify-before-write`)
- **Body**: explain *why* plus verification evidence (gates run, counts,
  measured numbers, or `Dxx` decision IDs) rather than summarizing the diff
- Keep one logical change per commit with every intermediate commit green

## Repository Layout

- `src/core/`: Normal 3×3 game rules and constants (`game.py`)
- `src/engines/`: Engine dispatch facade (`ai.py`), the JSON boundary to the
  native engine (`native.py`), and C search backends (`sba_*.c`, `sba_ultt.h`)
  compiled into `bin/sba_engine.dll`/`.so` and statically linked into `sba-core`
- `src/az/`: AlphaZero training/self-play (`alphazero.py`), Rust self-play runner
  (`rustselfplay.py`), persistent Rust inference client (`rustinfer.py`), and
  ctypes state wrapper (`rustbridge.py`) for `bin/sba_game.dll`/`.so`
- `src/ui/`: PySide6 desktop app (`qtui.py`, `qt_game.py`, `qt_lab.py`) and
  console output helper (`cli_output.py`)
- `crates/sba-tui/`: Standalone native Rust terminal app (`ratatui` + `crossterm`)
- `src/session/`: Session state and entry routing (`SBA.py`, wrapped by root
  `sba.py`)
- `crates/sba-game/`, `crates/sba-core/`, `crates/sba-engine/`: Workspace Cargo crates
  sharing root `Cargo.toml`, `Cargo.lock`, and `target/`. `sba-engine` is the
  native engine cdylib (D97): it links the C search kernels and owns the move
  dispatch, tree-reuse cache, Basic heuristic, opening books, the 3×3
  tablebase and position analysis (the retired `analysis/` package).
- `src/tools/`: Build script (`build.py`) and benchmark/parity/golden harnesses
- `tests/`: Pytest suite (native-library tests skip cleanly when binaries are
  not built)
- `docs/`: Decision log (`decisions.md`), release notes (`releases/`), and
  technical reports (`*_Technical_Report.html`)
- `logs/`: Gitignored scratch outputs and benchmark logs
