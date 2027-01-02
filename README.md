# SBA — Basically Awful (Qt Desktop + Native Rust TUI)

[![CI](https://github.com/TofuShawn/SBA/actions/workflows/ci.yml/badge.svg)](https://github.com/TofuShawn/SBA/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/tag/TofuShawn/SBA?label=release)](https://github.com/TofuShawn/SBA/releases)

English | [繁體中文](README.zh-Hant.md)

**SBA** (*"SBA, Basically Awful"*) is a **Tic Tac Toe** and **Ultimate Tic Tac Toe**
suite featuring a PySide6 **desktop app** (Endfield Dark & IKB Light themes) and a
zero-Python **native Rust terminal app** (`sba_tui`), powered by C11 search kernels,
a Rust bitboard state engine, and a **torch-free native Vulkan AlphaZero backend**
(`VK_KHR_cooperative_matrix`, supporting both AMD `wave64` and NVIDIA `wave32`).

> The name is a joke. The game is actually (mostly) fine.

---

## Screenshots

### Desktop App — Endfield Dark (with AlphaZero Policy Heat Map & Win-Rate Chart)

![SBA Desktop App — Endfield Dark](docs/images/qt-endfield-en.png)

### IKB Light Skin & Native Rust TUI (`sba_tui`)

| Desktop — IKB Light | Native Rust TUI — Endfield Dark |
| :---: | :---: |
| ![SBA Desktop App — IKB Light](docs/images/qt-ikb-en.png) | ![SBA Native Rust TUI](docs/images/tui-endfield-en.png) |

---

## Highlights

- **Two front ends, shared native core**:
  - **PySide6 Desktop App** (default): custom-painted board, Endfield Dark & IKB Light live skins, interactive win-rate chart, AI assistant + AlphaZero policy heat map, move history with Replay/Re-move, Engine Lab GPU timestamp profiler, and full keyboard navigation.
  - **Native Rust TUI (`crates/sba-tui`)**: zero-Python `ratatui` + `crossterm` binary linking `sba-game` and `sba-engine` in-process, with full mouse & keyboard controls, `B1`–`B9` badges, sealed sub-board reveal, win-rate sparkline, live Endfield/IKB toggle, `N` native-layer modal, `?` keybinding overlay, and shared `config.toml` / `logs/sba.jsonl` telemetry.
- **8 selectable AI engines** (+ experimental engines toggleable in Settings):
  `Random`, `Basic`, `Minimax`, `Minimax Pro` (TT + ID), `MCTS`, `MCTS+GRAVE`, `Solver` (exact 3×3 tablebase `data/tt_normal.bin`), and `AlphaZero` (Ultimate 9×9).
- **Torch-free cross-vendor Vulkan AlphaZero**:
  `sba-core` compiles with `default = ["vulkan"]` (zero `burn` / `wgpu` / `torch` / CUDA / ROCm runtime deps). Plays Ultimate AlphaZero and computes UI policy priors directly from `models/az_ultimate.safetensors` via `sba_debug serve`.
- **Three modes**: Player vs Player, Player vs Computer (pick first player), and Computer vs Computer (speed & auto/step controls).

---

## Performance at a Glance

| Workload | Result | Comparison |
| --- | --- | --- |
| **Vulkan FP16 CoopMat** (`RX 7900 XTX`, `wave64`) | **1.63 ms** avg / **1.51 ms** min (37.7 / 40.7 TFLOP/s) | **21.7×** infer · **22.8×** self-play vs `burn/wgpu` (`4.67 s` vs `106.31 s`) |
| **Vulkan FP16 CoopMat** (`NVIDIA L4`, `wave32`) | **0.182 ms** (`N=1`) · **1.72 ms** min (`N=256`) | **13.3×** vs PyTorch CUDA FP16 at `N=1` (`156.1 pos/s` @ 64g×16t) |
| **Native C11 `SbaBB` MCTS** (800 / 3200 sims) | **0.634 ms** (1T) · **0.758 ms** (3200 sims, 8T) | **~835×** faster than legacy Python (`530 ms`) |
| **AlphaZero `v2c`** (Ultimate 9×9) | **94.5%** vs Plain MCTS@800 (`n=100`) · **92.5%** @ 800v800 · **81.2%** @ 1600v1600 | **78.8%** vs `MCTS+GRAVE` @ 1600v1600 (`27W/9D/4L`) |
| **Pure-Vulkan `sba-core` build** | **~19 s** cold Windows release cross-compile | Zero `burn` / `wgpu` crates by default |

Full tables and methodology: [`docs/benchmarks.md`](docs/benchmarks.md), [`docs/Vulkan_Technical_Report.html`](docs/Vulkan_Technical_Report.html), and [`docs/AlphaZero_UTTT_Technical_Report.html`](docs/AlphaZero_UTTT_Technical_Report.html).

---

## Quick Start

### Requirements

- **Python 3.12** (runtime deps: `pyside6-essentials`, `rich`).
- **Prebuilt releases**: GitHub Releases bundle `bin/sba_engine`, `bin/sba_game`, `bin/sba_debug` (Vulkan AlphaZero), and `bin/sba_tui`. To use AlphaZero, manually download `az_ultimate.safetensors` from the separate release asset and place it at `models/az_ultimate.safetensors`. No `torch` or compiler is needed.
- **From source**:

```bash
pip install -r requirements.txt
python src/tools/build.py                         # builds sba_engine, sba_game, sba_tui
cargo build --release -p sba-core --bin sba_debug --bin sba_train # pure-Vulkan AlphaZero inference & trainer
# On GPU-less hosts (inference only): add `--no-default-features --features simd`
```

### Run

```bash
# Zero-Python native Rust TUI (no Python / .venv required)
start-tui.bat                  # Windows (launches bin/sba_tui.exe directly)
./start-tui.sh                 # Linux / macOS (launches bin/sba_tui directly)
cargo run --release -p sba-tui # Direct zero-Python TUI launch from source
```

> **Windows Terminal note (`sba_tui`)**: Run the TUI inside **Windows Terminal** (`wt`). The legacy Windows console host (`conhost.exe`) has known rendering, mouse-capture, and key-input bugs.

```bash
# Desktop app & CLI tools (Python 3.12)
python sba.py                  # PySide6 desktop app (default)
python sba.py --tui            # Native Rust TUI (bin/sba_tui[.exe])
python sba.py --bench          # Live-progress Rich CLI engine benchmark
python sba.py --bench --ai-a AlphaZero --ai-b MCTS --games 30 --iters 200
python sba.py --train-az --selfplay-games 400 --sims 200 --out models/az_ultimate.safetensors
python sba.py --self-test      # Headless pytest suite
```

All CLI flags, training options, and `config.toml` keys are documented in [`docs/cli.md`](docs/cli.md).

---

## Documentation

| Document | Contents |
| --- | --- |
| [`docs/architecture.md`](docs/architecture.md) | Layered architecture map, 5-step reading route, crate boundaries, UTTT rules |
| [`docs/benchmarks.md`](docs/benchmarks.md) | Vulkan CoopMat (7900 XTX & L4), C11 MCTS, Rust state layer, and engine win-rate tables |
| [`docs/cli.md`](docs/cli.md) | Full CLI flags, `--bench` / `--train-az`, Rust TUI controls, `config.toml` |
| [`docs/Vulkan_Technical_Report.html`](docs/Vulkan_Technical_Report.html) | Native Vulkan compute backend & Cooperative Matrix deep dive |
| [`docs/AlphaZero_UTTT_Technical_Report.html`](docs/AlphaZero_UTTT_Technical_Report.html) | AlphaZero UTTT training recipe, ablations & equal-budget evaluation |
| [`docs/tutorial-zh-Hant.md`](docs/tutorial-zh-Hant.md) / [`docs/tutorial-zh.md`](docs/tutorial-zh.md) | From-zero codebase walkthrough (Traditional / Simplified Chinese) |
| [`docs/decisions.md`](docs/decisions.md) | Engineering decision log (`D1`–`D106`) |
| [`docs/development.md`](docs/development.md) & [`CONTRIBUTING.md`](CONTRIBUTING.md) | `dev.py` task runner, branch model, CI gates, and PR guidelines |

---

## Credits & Acknowledgments

- [Qt for Python (PySide6)](https://github.com/qtproject/pyside-pyside-setup) — Desktop UI framework
- [Ratatui](https://github.com/ratatui/ratatui) + [Crossterm](https://github.com/crossterm-rs/crossterm) — Zero-Python native Rust terminal UI
- [ash](https://github.com/ash-rs/ash) — Rust Vulkan bindings powering the native AlphaZero compute backend
- [Khronos Vulkan & `VK_KHR_cooperative_matrix`](https://registry.khronos.org/vulkan/specs/latest/man/html/VK_KHR_cooperative_matrix.html) + [glslang](https://github.com/KhronosGroup/glslang) — Vulkan 1.3 compute specification, cross-vendor FP16 cooperative matrix extension (`wave64` / `wave32`), and GLSL-to-SPIR-V shader compilation
- [Rich](https://github.com/Textualize/rich) — CLI progress bars, tables, and gauges
- [PyTorch](https://github.com/pytorch/pytorch) & [NumPy](https://github.com/numpy/numpy) — Optional AlphaZero training & evaluation
- [safetensors](https://github.com/huggingface/safetensors) — Cross-language weights & self-play record format
- [burn](https://github.com/tracel-ai/burn) — Optional `cpu` / `wgpu` / `train` backend for `sba-core`
- Supporting Rust crates: [clap](https://github.com/clap-rs/clap), [rand / rand_distr](https://github.com/rust-random/rand), [serde / serde_json](https://github.com/serde-rs/json), [toml](https://github.com/toml-rs/toml), [sha2](https://github.com/RustCrypto/hashes), [bytemuck](https://github.com/Lokathor/bytemuck)
- Dev, QA & report build tooling: [pytest](https://github.com/pytest-dev/pytest), [Ruff](https://github.com/astral-sh/ruff), [mypy](https://github.com/python/mypy), [pip-audit](https://github.com/pypa/pip-audit), [highlight.js](https://github.com/highlightjs/highlight.js), [MathJax 3](https://github.com/mathjax/MathJax), [fonttools](https://github.com/fonttools/fonttools), [pypdf](https://github.com/py-pdf/pypdf)

### Algorithm sources

The engines reimplement these published methods:

- [AlphaZero](https://www.science.org/doi/10.1126/science.aar6404) — Silver et al., *Science* 2018 & [ResNet](https://arxiv.org/abs/1512.03385) — He et al., CVPR 2016: residual dual-head network (`AZNet`) with neural-guided PUCT MCTS trained by self-play
- [Batch Normalization](https://arxiv.org/abs/1502.03167) — Ioffe & Szegedy, ICML 2015 & [AdamW](https://arxiv.org/abs/1711.05101) — Loshchilov & Hutter, ICLR 2019: 13 BatchNorm2d layers (statically folded into conv weights at inference) and decoupled weight-decay optimization during training
- [Parallel MCTS & Virtual Loss](https://doi.org/10.1007/978-3-540-87608-3_6) — Chaslot, Winands & van den Herik, CG 2008 & [FPU Reduction](https://arxiv.org/abs/1902.10565) — Wang & Gelly, IEEE CIG 2007 / Wu 2019 (KataGo): wave-batched PUCT search with virtual loss and first-play urgency reduction
- [Winograd Minimal Filtering](https://arxiv.org/abs/1509.09308) — Lavin & Gray, CVPR 2016 (building on Winograd 1980): `F(2×2, 3×3)` fast convolution (2.25× fewer multiplications) powering both the native Vulkan CoopMat and CPU SIMD inference backends
- [GotoBLAS](https://doi.org/10.1145/1356052.1356053) — Goto & van de Geijn, ACM TOMS 2008 & [BLIS](https://doi.org/10.1145/2764454) — Van Zee & van de Geijn, ACM TOMS 2015: cache-blocked `pack_a` / pre-packed `B` panel GEMM with register-blocked `MR×NR` micro-kernels in the native CPU SIMD backend
- [MCTS](https://link.springer.com/chapter/10.1007/978-3-540-75538-8_7) — Coulom 2006: Monte-Carlo tree search with efficient selectivity and backup operators
- [UCT](https://link.springer.com/chapter/10.1007/11871842_29) — Kocsis & Szepesvári 2006: UCB1-based tree policy
- [RAVE](https://doi.org/10.1145/1273496.1273531) — Gelly & Silver 2007, ICML: all-moves-as-first (AMAF) statistics inside UCT
- [GRAVE](https://www.ijcai.org/proceedings/2015/0112.pdf) — Cazenave 2015, IJCAI: AMAF statistics shared through reference nodes
- [MCPS](https://arxiv.org/abs/2510.06381) — Cazenave 2025: Monte Carlo Permutation Search combining MC, GRAVE AMAF, and cyclic permutation priors
- [Implicit Minimax Backups](https://arxiv.org/abs/1406.0486) — Lanctot et al., IEEE CIG 2014 ([DOI](https://doi.org/10.1109/CIG.2014.6932903)) & [MCTS-Solver](https://link.springer.com/chapter/10.1007/978-3-540-87608-3_3) — Winands, Björnsson & Saito 2008: heuristic minimax backups and exact proof propagation (`MCTS+Hybrid`)
- [Descent & UBFM](https://arxiv.org/abs/2008.01188) — Cohen-Solal 2020 / Cohen-Solal & Cazenave 2023: Unbounded Best-First Minimax and Descent search
- [Minimax](https://doi.org/10.1080/14786445008521796) — Claude E. Shannon 1950 & [Alpha-Beta Pruning](https://doi.org/10.1016/0004-3702%2875%2990019-3) — Knuth & Moore 1975: negamax alpha-beta backbone, extended in `Minimax Pro` with Zobrist hashing (Zobrist 1970), iterative deepening, killer moves, aspiration windows, and Late Move Reductions (LMR)

---

## License

Copyright (C) 2026 TofuShawn. The split below is also recorded in [NOTICE](NOTICE); the unmodified license texts live in [LICENSE](LICENSE) (GPL-3.0), [LICENSE.docs](LICENSE.docs) (CC BY 4.0), and [LICENSE.models](LICENSE.models) (Apache-2.0).

- **Code** — `src/`, `crates/` (`sba-core`, `sba-game`, `sba-engine`, `sba-tui`), `tests/`, `locales/`, the C engines, plus root build/launcher/release scripts (`dev.py`, `sba.py`, `start-tui.bat`, `start-tui.sh`, `Cargo.toml`, `pyproject.toml`, `config.toml`, `.github/workflows/`) — **GNU GPL v3 or later (`GPL-3.0-or-later`)** ([LICENSE](LICENSE)).
- **Documents & artwork** — `docs/AlphaZero_UTTT_Technical_Report*.html`, `docs/Vulkan_Technical_Report.html` (and released HTML/PDF renditions), `docs/latex/` (LaTeX papers, figures, and PDFs), `docs/tutorial-zh*.md`, `docs/images/*.png`, `static/backgrounds/*.svg`, and `static/icons/` — **CC BY 4.0** ([LICENSE.docs](LICENSE.docs)). Attribution: CHUNHIN FU (TofuShawn), *SBA — Basically Awful*. Embedded report assets keep their own licenses: Noto Sans TC (SIL OFL 1.1), highlight.js theme (BSD-3-Clause), MathJax 3 (Apache-2.0).
- **Engineering records** — `docs/decisions.md`, `docs/development.md`, `docs/architecture.md`, `docs/benchmarks.md`, `docs/cli.md`, `CONTRIBUTING.md`, `docs/releases/*.md` — **GPL-3.0-or-later**.
- **Trained model weights** — `.pt` and `.safetensors` checkpoints published on GitHub Releases — **Apache License 2.0** ([LICENSE.models](LICENSE.models)).

### Third-party licenses

Bundled UI and report fonts are distributed under the **SIL Open Font License 1.1** (full texts in `static/fonts/` and `docs/assets/fonts/`):

- [Inter](https://github.com/rsms/inter) — © 2020 The Inter Project Authors (`static/fonts/Inter-*.ttf`, [OFL-Inter.txt](static/fonts/OFL-Inter.txt))
- [JetBrains Mono](https://github.com/JetBrains/JetBrainsMono) — © 2020 The JetBrains Mono Project Authors (`static/fonts/JetBrainsMono-*.ttf`, [OFL-JetBrainsMono.txt](static/fonts/OFL-JetBrainsMono.txt))
- [Noto Sans TC](https://github.com/notofonts/noto-cjk) — © 2014–2021 Adobe, Reserved Font Name 'Source' (`docs/assets/fonts/NotoSansTC-VF.ttf`, [docs/assets/fonts/OFL.txt](docs/assets/fonts/OFL.txt))
