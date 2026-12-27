# Design Decisions / 決策紀錄

Why the project is shaped the way it is, so future maintainers don't have to re-litigate it. IDs (`D1`, `D2`, …) are permanent; retired entries (such as `D10`) are dropped and their numbers are never reused.

> **Format (Hybrid ADR)**: The quick index below gives a one-line overview with anchor links; full **Decision / Why / Cost** records follow in structured sections so longer entries stay readable and easy to edit in diffs.

## Quick Index

| ID | Date | Topic | Summary |
| --- | --- | --- | --- |
| [D1](#d1) | 2026-07 | UI, Themes & Clock | Desktop (PySide6) is the default entry, the web UI opt-in |
| [D2](#d2) | 2026-07 | Architecture | Split into rules |
| [D3](#d3) | 2026-07 | Engines & Search | Solver leaves the AI menus, kept for the analysis panel |
| [D4](#d4) | 2026-07 | Engines & Search | AlphaZero trains and evaluates Ultimate only |
| [D5](#d5) | 2026-08 | Build, CI & Docs | PyQt-SiliconUI vendored and the project relicensed to GPLv3 |
| [D6](#d6) | 2026-08 | UI, Themes & Clock | Won chunks fill with the player's colour and hover reveals the cells |
| [D7](#d7) | 2026-08 | UI, Themes & Clock | Fonts prefer Noto Sans TC |
| [D8](#d8) | 2026-08 | Engines & Search | MCTS+GRAVE added, MCTS+RAVE hidden from menus |
| [D9](#d9) | 2026-08 | Build, CI & Docs | Desktop deps merged into one `requirements.txt` |
| [D11](#d11) | 2026-08 | Build, CI & Docs | Every engine switch and parameter lives in `config.toml`, `$SBA_CONFIG` overrides |
| [D12](#d12) | 2026-08 | Engines & Search | Adopted the MCTS optimisation set (books |
| [D13](#d13) | 2026-08 | AlphaZero & Vulkan | AlphaZero MCTS uses leaf-parallel batched inference |
| [D14](#d14) | 2026-08 | Engines & Search | Flat MCTS added, hidden, research only |
| [D15](#d15) | 2026-08 | UI, Themes & Clock | The win-rate chart reuses the assistant's search |
| [D16](#d16) | 2026-08 | UI, Themes & Clock | Async AI results are dropped when the position changed |
| [D17](#d17) | 2026-08 | AlphaZero & Vulkan | AlphaZero MCTS uses a fixed 256-wide padded batch and forces `model.eval()` |
| [D18](#d18) | 2026-08 | AlphaZero & Vulkan | Training uses multiprocess self-play |
| [D19](#d19) | 2026-08 | Engines & Search | Minimax Pro orders root moves with `eval_ultimate` |
| [D20](#d20) | 2026-08 | Engines & Search | MCTS stays the default Ultimate engine |
| [D21](#d21) | 2026-08 | Engines & Search | MCTS, RAVE and GRAVE are statistically tied, superseding D8/D12 |
| [D22](#d22) | 2026-08 | AlphaZero & Vulkan | AlphaZero recipe overhaul: two-stage self-play |
| [D23](#d23) | 2026-08 | UI, Themes & Clock | Endfield theme: QSS in `static/endfield.qss`, SiliconUI bypassed, board X white |
| [D24](#d24) | 2026-08-22 | UI, Themes & Clock | AI thinking is visible in every UI through `get_ai_move` progress and trace hooks |
| [D25](#d25) | 2026-11-05 | Engines & Search | A native C rollout kernel replaces the per-move Python rollout loop |
| [D26](#d26) | 2026-11-05 | Engines & Search | A pattern rollout kernel was added but is off by default |
| [D27](#d27) | 2026-11-06 | Engines & Search | All AI backends move to C behind one `sba_engine.dll` |
| [D28](#d28) | 2026-11-06 | UI, Themes & Clock | `sba.toml` renamed `config.toml` |
| [D29](#d29) | 2026-11-06 | Engines & Search | Per-call C node arenas plus a lock-guarded load fix the move-3 hang, and CI is added |
| [D30](#d30) | 2026-11-06 | Engines & Search | C MCTS gains root parallelism and tree reuse |
| [D31](#d31) | 2026-11-06 | UI, Themes & Clock | Board stamp press, progressive win-line and smooth win-bar animations |
| [D32](#d32) | 2026-11-06 | AlphaZero & Vulkan | AlphaZero self-play taps the native rollout kernel and the full C tree for stage 1 |
| [D33](#d33) | 2026-11-06 | UI, Themes & Clock | Go-style clock with byo-yomi periods and time-loss handling |
| [D34](#d34) | 2026-11-06 | UI, Themes & Clock | UI overhaul on the endfield-ui tokens with a bundled Saira variable font |
| [D35](#d35) | 2026-11-07 | Architecture | The NiceGUI web UI and the vendored SiliconUI are removed |
| [D36](#d36) | 2026-11-08 | Architecture | Python modules move into `src/`, tracked resources resolve through a ROOT constant |
| [D37](#d37) | 2026-11-14 | Engines & Search | Engine switches go C-side through one `SbaSearchOpts` snapshot |
| [D38](#d38) | 2026-11-14 | Engines & Search | The Normal Solver is table-backed by `data/tt_normal.bin`, rebuilt idempotently |
| [D39](#d39) | 2026-11-14 | Engines & Search | The Solver returns to the menus with pure table lookup in Normal (supersedes D3) |
| [D40](#d40) | 2026-11-14 | AlphaZero & Vulkan | Assistant board heat comes from the raw policy head |
| [D41](#d41) | 2026-11-14 | AlphaZero & Vulkan | Training logs one CSV row per game, flushed every row |
| [D42](#d42) | 2026-11-14 | UI, Themes & Clock | CLI tools speak rich through a shared `console()` that degrades to plain prints |
| [D43](#d43) | 2026-11-14 | Architecture | One root entry `sba.py` forwards argv to `SBA.main` |
| [D44](#d44) | 2026-11-14 | UI, Themes & Clock | Textual dashboards for `--bench-tui` and `--train-tui` |
| [D45](#d45) | 2026-11-14 | UI, Themes & Clock | The dashboards become two pages, keyboard-first with a permanent footer |
| [D46](#d46) | 2026-11-15 | AlphaZero & Vulkan | Numbered AlphaZero checkpoints sit beside the canonical model file |
| [D47](#d47) | 2026-11-15 | Architecture | The 2,144-line `ai.py` splits into eight modules with `ai.py` as a facade |
| [D48](#d48) | 2026-11-15 | Architecture | The game logistics layer moves into a Rust cdylib with per-macro u16 bitboards |
| [D49](#d49) | 2026-11-15 | Build, CI & Docs | CI gains a lenient ruff gate, Dependabot and advisory clippy |
| [D50](#d50) | 2026-11-15 | Engines & Search | Tier-1 Rust bulk exports (`serialize` |
| [D51](#d51) | 2026-11-15 | Engines & Search | RAVE, GRAVE and Minimax Pro gain C backends, so all eight menu engines have native paths |
| [D52](#d52) | 2026-11-15 | Engines & Search | Cargo lands locally, and batched handle release fixes a measured 26% regression |
| [D53](#d53) | 2026-11-15 | Architecture | `$SBA_CONFIG` moves into `config.py` at import |
| [D54](#d54) | 2026-11-19 | Build, CI & Docs | An external audit of `2dab023` (1 blocker |
| [D55](#d55) | 2026-11-19 | Architecture | Rust-first core consolidation in strangled stages, with both UIs explicitly out of scope |
| [D56](#d56) | 2026-11-22 | AlphaZero & Vulkan | Phase A acceptance was measured and all three bars missed |
| [D57](#d57) | 2026-11-22 | AlphaZero & Vulkan | The Python wave search is ported 1:1 and re-measured: parity 100% |
| [D58](#d58) | 2026-11-22 | AlphaZero & Vulkan | `ROLLOUT_WEIGHT` flips to 0 so training matches the exe's pure-network recipe |
| [D59](#d59) | 2026-11-22 | AlphaZero & Vulkan | The K-process lever closes the throughput attempt |
| [D60](#d60) | 2026-11-22 | Architecture | `native/` dissolves into `src/` under one root workspace |
| [D61](#d61) | 2026-11-22 | Architecture | `src/` modules group into function packages (`core/` `engines/` `az/` `analysis/` `ui/` `… |
| [D62](#d62) | 2026-11-22 | Build, CI & Docs | pip-audit triage turns the CI step into a blocking gate |
| [D63](#d63) | 2026-11-22 | Engines & Search | Review round 2: tree reuse gets an exclusive-ownership rule and the minimax tablebase ini… |
| [D64](#d64) | 2026-11-27 | AlphaZero & Vulkan | Close the backend spike with attribution corrected (`cubecl-linalg` `vertical_block_check… |
| [D65](#d65) | 2026-11-28 | Architecture | Retire pure-Python search engines (`mcts.py` |
| [D66](#d66) | 2026-11-29 | Architecture | A missing native library is diagnosed once in `session.SBA.native_report()` and shown per… |
| [D67](#d67) | 2026-11-29 | Architecture | Every compiled artifact moves to `bin/` at the repo root |
| [D68](#d68) | 2026-12-02 | AlphaZero & Vulkan | Diagnose AlphaZero separately in `alphazero_report()` |
| [D69](#d69) | 2026-12-05 | UI, Themes & Clock | Ship the IKB skin (white ground |
| [D70](#d70) | 2026-11-29 | Build, CI & Docs | Split repository licensing in `NOTICE` |
| [D71](#d71) | 2026-12-13 | UI, Themes & Clock | Replace 778 KB raster JPEG backdrops with blurred SVG vectors (`static/backgrounds/*.svg`… |
| [D72](#d72) | 2026-12-13 | AlphaZero & Vulkan | Route Ultimate AlphaZero play and policy priors (`alphazero_move` |
| [D73](#d73) | 2026-12-13 | Build, CI & Docs | Add `CONTRIBUTING.md`, unify all 10 pre-commit gates into fail-fast `python dev.py check`… |
| [D74](#d74) | 2026-12-19 | AlphaZero & Vulkan | Converge architecture in three steps |
| [D75](#d75) | 2026-12-19 | AlphaZero & Vulkan | Complete the AlphaZero recipe overhaul (`f38d62e` |
| [D76](#d76) | 2026-12-20 | AlphaZero & Vulkan | Land opt-in native Vulkan compute inference (`--features vulkan` |
| [D77](#d77) | 2026-12-20 | AlphaZero & Vulkan | Route `sba_selfplay` through the native Vulkan engine under `--features vulkan` via a bac… |
| [D78](#d78) | 2026-12-20 | AlphaZero & Vulkan | Enable native `vulkan` by default (`default = ["wgpu" |
| [D79](#d79) | 2026-12-20 | AlphaZero & Vulkan | Run the channels=128 3x3 backbone convs on `VK_KHR_cooperative_matrix` (fp16 x fp16 -> fp… |
| [D80](#d80) | 2026-12-20 | UI, Themes & Clock | Replace `PySide6.QtCharts` in `FrostedChartView` with a compact self-drawn `QPainter` wid… |
| [D81](#d81) | 2026-12-20 | Build, CI & Docs | Split `numpy`/`safetensors` into `requirements-train.txt` and import numpy lazily inside… |
| [D82](#d82) | 2026-12-20 | Build, CI & Docs | Generated `start.bat`/`start.sh` now check `requirements.txt` first |
| [D83](#d83) | 2026-12-20 | AlphaZero & Vulkan | Add RAII cleanup for partial Vulkan init (`BuildGuard`/`InitGuard`/staging guards |
| [D84](#d84) | 2026-12-20 | UI, Themes & Clock | Add three slope-colouring modes for the win-rate chart (`none` |
| [D85](#d85) | 2026-12-20 | UI, Themes & Clock | Surface the native inference engine in both frontends |
| [D86](#d86) | 2026-12-20 | UI, Themes & Clock | Add the **Engine Lab** page (`ui/qt_lab.py` |
| [D87](#d87) | 2026-12-20 | UI, Themes & Clock | Add three analytic win-rate chart affordances |
| [D88](#d88) | 2026-12-20 | UI, Themes & Clock | Add `[session] rewind_continue` (`replay` default |
| [D89](#d89) | 2026-12-20 | UI, Themes & Clock | Keep the win-rate chart in whole-curve fit mode for the rest of the session once a game e… |
| [D90](#d90) | 2026-12-20 | UI, Themes & Clock | Give the Qt game page the TUI shortcut set via `QShortcut` (`WidgetWithChildrenShortcut`)… |
| [D91](#d91) | 2026-12-20 | UI, Themes & Clock | Mask full drawn Ultimate micro-chunks (`macro[m] == "D"`) like won chunks |
| [D92](#d92) | 2026-12-20 | UI, Themes & Clock | Allow any number of sealed chunk masks (X/O wins and draws) to stay revealed at once |
| [D93](#d93) | 2026-12-20 | UI, Themes & Clock | Polish the Qt keyboard/review loop |
| [D94](#d94) | 2026-12-20 | UI, Themes & Clock | Retire the Python search/self-play stack |
| [D95](#d95) | 2026-12-20 | UI, Themes & Clock | Reorganise Settings by what each option actually changes |
| [D96](#d96) | 2026-12-20 | UI, Themes & Clock | Remove the `c_mcts` and `c_minimax` switches from Settings |
| [D97](#d97) | 2026-12-21 | Engines & Search | Move the classic engine into a Rust cdylib (`src/sba-engine` |
| [D98](#d98) | 2026-12-21 | Engines & Search | Replace the classic-engine node board (`cells[81]` + `macro[9]`) with the packed 42-byte… |
| [D99](#d99) | 2026-12-21 | AlphaZero & Vulkan | Split Vulkan `direct_io` into independent `direct_in` (ReBAR direct host writes) and `dir… |
| [D100](#d100) | 2026-12-21 | Engines & Search | Add root parallelization to MCTS+RAVE/GRAVE and AI Assistant analysis in `sba-engine` |
| [D101](#d101) | 2026-12-21 | Engines & Search | Upgrade Minimax Pro/Ultimate with live-line evaluation |
| [D102](#d102) | 2026-12-21 | Engines & Search | Add First Play Urgency (FPU) reduction to PUCT unvisited child selection in `sba-core` |
| [D103](#d103) | 2026-12-22 | UI, Themes & Clock | Add the native Rust terminal UI crate (`src/sba-tui` |
| [D104](#d104) | 2026-12-23 | Engines & Search | Add four research engines as standalone C kernels on the shared arena/JSON contract — MCT… |
| [D105](#d105) | 2026-12-25 | UI, Themes & Clock | Retire the Python Textual TUI (`src/ui/tui.py` |
| [D106](#d106) | 2026-12-25 | AlphaZero & Vulkan | Make `burn` and `wgpu` optional in `sba-core` with `default = ["vulkan"]` |
| [D107](#d107) | 2026-12-26 | AlphaZero & Vulkan | Add zero-dependency CPU SIMD backend with L2-fused Winograd `F(2×2, 3×3)` and switch Linux CI to `--features simd` |
| [D108](#d108) | 2026-12-26 | UI, Themes & Clock | Frameless Qt desktop shell, context-aware numeric controls, TUI Settings tab & Qt test teardown hardening |
| [D109](#d109) | 2026-12-27 | Engines & Search | Adaptive AlphaZero wave size, `VL=1.0`, terminal-revisit flush, visited-only fallback & C MCTS D4 inverse-permutation fix |
| [D110](#d110) | 2026-12-27 | AlphaZero & Vulkan | Vulkan `VulkanMemoryModel` compliance, native subgroup built-ins, per-GPU autotuning & 16×16×16 CoopMat Dual Head |
| [D111](#d111) | 2026-12-27 | AlphaZero & Vulkan | Add Vulkan Winograd `F(2×2, 3×3)` + 16-plane Cooperative Matrix backend (`1.12 ms` batch-256 on RX 7900 XTX) |
| [D112](#d112) | 2026-12-27 | AlphaZero & Vulkan | Train post-fix Stage-2 `az_ultimate_v3` (+10k games @ 1600 sims): **+123 Elo** over `v2c`, **98.5%** vs Heuristic MCTS@800, **89.0%** vs GRAVE@1600 |
| [D113](#d113) | 2026-12-28 | Build, CI & Docs | Relicense authored docs, technical reports, tutorials & UI SVGs from `CC BY-NC 4.0` to `CC BY 4.0` (superseding D70's NC clause) |

---

## Decision Records

<a id="d1"></a>
### D1 · 2026-07 · Desktop (PySide6) is the default entry, the web UI opt-in

- **Topic**: UI, Themes & Clock
- **Decision**: Desktop (PySide6) is the default entry, the web UI opt-in / 桌面版為預設入口、Web 版選用
- **Why**: A web server must never start silently in the background / Web 服務不該默默在背景啟動
- **Cost / Trade-offs**: Two entry points and two session layers (web later removed, D35) / 兩套入口與兩套 session（Web 後於 D35 移除）

<a id="d2"></a>
### D2 · 2026-07 · Split into rules

- **Topic**: Architecture
- **Decision**: Split into rules / engines / session / UI modules / 拆分為規則、引擎、會話、UI 模組
- **Why**: Pure logic separated from both UIs keeps engines reusable and testable / 邏輯與 UI 分離使引擎可重用可測試
- **Cost / Trade-offs**: None / 無

<a id="d3"></a>
### D3 · 2026-07 · Solver leaves the AI menus, kept for the analysis panel

- **Topic**: Engines & Search
- **Decision**: Solver leaves the AI menus, kept for the analysis panel / Solver 移出選單、保留給分析面板
- **Why**: It is a tablebase oracle, not a meaningful opponent / 它是殘局表神諭、不是有意義的對手
- **Cost / Trade-offs**: One engine fewer in the menu (superseded by D39) / 選單少一項（後被 D39 取代）

<a id="d4"></a>
### D4 · 2026-07 · AlphaZero trains and evaluates Ultimate only

- **Topic**: Engines & Search
- **Decision**: AlphaZero trains and evaluates Ultimate only / AlphaZero 僅用於終極模式
- **Why**: Normal tic-tac-toe is solved, so training on it is meaningless / 普通井字棋已被破解、訓練無意義
- **Cost / Trade-offs**: Normal has no neural option / 普通模式無神經網路選項

<a id="d5"></a>
### D5 · 2026-08 · PyQt-SiliconUI vendored and the project relicensed to GPLv3

- **Topic**: Build, CI & Docs
- **Decision**: PyQt-SiliconUI vendored and the project relicensed to GPLv3 / 隨附 SiliconUI 並改授權 GPLv3
- **Why**: The desktop bundled GPLv3 code, so the combined work must be GPLv3 / 桌面版內含 GPLv3 程式碼、合併作品須為 GPLv3
- **Cost / Trade-offs**: Whole project is GPLv3, kept even after the vendor left (D35) / 全專案 GPLv3，vendor 移除後仍保留

<a id="d6"></a>
### D6 · 2026-08 · Won chunks fill with the player's colour and hover reveals the cells

- **Topic**: UI, Themes & Clock
- **Decision**: Won chunks fill with the player's colour and hover reveals the cells / 勝者區塊填色、hover 顯示小格
- **Why**: Bigger win label that stays inspectable / 勝者標示更清楚且仍可檢視
- **Cost / Trade-offs**: Extra hover state and fade animation / 多一個 hover 狀態與淡入動畫

<a id="d7"></a>
### D7 · 2026-08 · Fonts prefer Noto Sans TC

- **Topic**: UI, Themes & Clock
- **Decision**: Fonts prefer Noto Sans TC / 字型優先 Noto Sans TC
- **Why**: 微软雅黑 is not installed everywhere and broke text rendering / 雅黑非每台 Windows 都有、會造成破圖
- **Cost / Trade-offs**: None / 無

<a id="d8"></a>
### D8 · 2026-08 · MCTS+GRAVE added, MCTS+RAVE hidden from menus

- **Topic**: Engines & Search
- **Decision**: MCTS+GRAVE added, MCTS+RAVE hidden from menus / 新增 GRAVE、RAVE 移出選單
- **Why**: GRAVE is RAVE's lower-memory successor and a 30-game bench put it ahead / GRAVE 是 RAVE 的低記憶後繼者、30 局實測較優
- **Cost / Trade-offs**: RAVE stays for tests and `--bench` (ranking overturned by D21) / RAVE 留給測試（排名後被 D21 推翻）

<a id="d9"></a>
### D9 · 2026-08 · Desktop deps merged into one `requirements.txt`

- **Topic**: Build, CI & Docs
- **Decision**: Desktop deps merged into one `requirements.txt` / 桌面依賴併入單一 requirements
- **Why**: One install command for everything / 安裝只剩一條指令
- **Cost / Trade-offs**: None / 無

<a id="d11"></a>
### D11 · 2026-08 · Every engine switch and parameter lives in `config.toml`, `$SBA_CONFIG` overrides

- **Topic**: Build, CI & Docs
- **Decision**: Every engine switch and parameter lives in `config.toml`, `$SBA_CONFIG` overrides / 引擎開關與參數集中到 config.toml
- **Why**: Tune optimisations without touching code / 免改碼即可調參
- **Cost / Trade-offs**: Config must load at import / 設定須在 import 時載入

<a id="d12"></a>
### D12 · 2026-08 · Adopted the MCTS optimisation set (books

- **Topic**: Engines & Search
- **Decision**: Adopted the MCTS optimisation set (books, micro tablebase, heuristic rollout, reuse, dynamic UCT, killers/LMR, symmetry) / 採用 MCTS 優化組
- **Why**: A bench favoured the optimised MCTS over RAVE/GRAVE at 300 sims / bench 顯示優化後 MCTS 最強
- **Cost / Trade-offs**: More switches to tune; bitboard measured no gain and stays off / 開關變多、bitboard 實測無增益故預設關

<a id="d13"></a>
### D13 · 2026-08 · AlphaZero MCTS uses leaf-parallel batched inference

- **Topic**: AlphaZero & Vulkan
- **Decision**: AlphaZero MCTS uses leaf-parallel batched inference / AZ MCTS 改葉平行批次推論
- **Why**: Batching cut kernel launches with no measurable quality change / 批次降低 kernel 開銷、品質不變
- **Cost / Trade-offs**: Full expansion re-evaluates duplicates at low branching / 低分支局面重複評估

<a id="d14"></a>
### D14 · 2026-08 · Flat MCTS added, hidden, research only

- **Topic**: Engines & Search
- **Decision**: Flat MCTS added, hidden, research only / 新增 Flat MCTS、隱藏、僅供研究
- **Why**: A one-ply baseline contrasts tree search against flat sampling / 單層基準對照樹搜尋
- **Cost / Trade-offs**: Another engine to maintain / 多一個要維護的引擎

<a id="d15"></a>
### D15 · 2026-08 · The win-rate chart reuses the assistant's search

- **Topic**: UI, Themes & Clock
- **Decision**: The win-rate chart reuses the assistant's search / 勝率圖改吃助手搜尋
- **Why**: One full-budget search yields both top moves and X/draw/O rates / 一次搜尋同時產出最佳步與三方勝率
- **Cost / Trade-offs**: Ultimate history points fill asynchronously / 終極模式歷史點非同步填入

<a id="d16"></a>
### D16 · 2026-08 · Async AI results are dropped when the position changed

- **Topic**: UI, Themes & Clock
- **Decision**: Async AI results are dropped when the position changed / 局面變更即丟棄非同步 AI 結果
- **Why**: A rewind or restart mid-search corrupted the board / 回退或重開時引擎仍在思考會弄髒棋盤
- **Cost / Trade-offs**: A move computed just before a rewind is discarded / 回退前算好的步被丟棄

<a id="d17"></a>
### D17 · 2026-08 · AlphaZero MCTS uses a fixed 256-wide padded batch and forces `model.eval()`

- **Topic**: AlphaZero & Vulkan
- **Decision**: AlphaZero MCTS uses a fixed 256-wide padded batch and forces `model.eval()` / AZ MCTS 固定 256 寬 padding batch 並強制 eval
- **Why**: One tensor shape means one MIOpen kernel lookup, and train-mode BatchNorm degenerated on padded states / 單一 shape 只查一次 kernel、train mode 的 BN 對 padding 退化
- **Cost / Trade-offs**: Up to ~55% of a batch can be discarded padding / 最多約 55% 的 batch 是丟棄的 padding

<a id="d18"></a>
### D18 · 2026-08 · Training uses multiprocess self-play

- **Topic**: AlphaZero & Vulkan
- **Decision**: Training uses multiprocess self-play, Dirichlet root noise, LR/temp annealing and mid-run checkpoints / 訓練用多進程自對弈、Dirichlet、退火、中途 checkpoint
- **Why**: Standard AZ exploration plus ~3x throughput at 8 workers / 標準 AZ 探索加上 8 worker 約 3 倍吞吐
- **Cost / Trade-offs**: Workers play weights up to 2×workers games stale / worker 權重最多滯後 2×workers 局

<a id="d19"></a>
### D19 · 2026-08 · Minimax Pro orders root moves with `eval_ultimate`

- **Topic**: Engines & Search
- **Decision**: Minimax Pro orders root moves with `eval_ultimate` / Pro 根節點改用 eval_ultimate 排序
- **Why**: An A/B put Pro at 32.5% without that ordering and near parity with it / A/B 顯示無此排序僅 32.5%、有了接近持平
- **Cost / Trade-offs**: Inner nodes keep the cheap heuristic ordering / 內層維持便宜排序

<a id="d20"></a>
### D20 · 2026-08 · MCTS stays the default Ultimate engine

- **Topic**: Engines & Search
- **Decision**: MCTS stays the default Ultimate engine / 終極模式預設維持 MCTS
- **Why**: Minimax wins only below ~1200–1600 sims, while MCTS has no depth cap and scales with compute / Minimax 僅在低預算勝出、MCTS 隨算力縮放
- **Cost / Trade-offs**: MCTS needs a real budget (default 1600) / MCTS 需要足夠預算

<a id="d21"></a>
### D21 · 2026-08 · MCTS, RAVE and GRAVE are statistically tied, superseding D8/D12

- **Topic**: Engines & Search
- **Decision**: MCTS, RAVE and GRAVE are statistically tied, superseding D8/D12 / 三者統計持平、取代 D8/D12
- **Why**: A fresh round-robin at 300 sims landed inside ±9% noise / 全新循環賽結果全在 ±9% 噪聲內
- **Cost / Trade-offs**: D8/D12 stay as history and GRAVE is no longer claimed stronger / D8/D12 留作歷史、不再宣稱 GRAVE 更強

<a id="d22"></a>
### D22 · 2026-08 · AlphaZero recipe overhaul: two-stage self-play

- **Topic**: AlphaZero & Vulkan
- **Decision**: AlphaZero recipe overhaul: two-stage self-play, root-mean value, D4 augmentation, masked KL / AZ 配方改造
- **Why**: A 600-game new-recipe model beat the 6000-game baseline 20% → 50% / 600 局新配方模型由 20% 升到 50%
- **Cost / Trade-offs**: Two runs needed and validation was short-scale only / 需跑兩次、驗證規模有限

<a id="d23"></a>
### D23 · 2026-08 · Endfield theme: QSS in `static/endfield.qss`, SiliconUI bypassed, board X white

- **Topic**: UI, Themes & Clock
- **Decision**: Endfield theme: QSS in `static/endfield.qss`, SiliconUI bypassed, board X white / O signal yellow / 終末地主題、X 白 O 訊號黃
- **Why**: The design brief needed zero new dependencies and shape-distinct glyphs for colour-blind safety / 設計簡報要求零新依賴、且以形狀區分以顧色盲安全
- **Cost / Trade-offs**: SiliconUI kept but bypassed, so `reading-guide` line hints drift / SiliconUI 保留但停用、reading-guide 行號漂移

<a id="d24"></a>
### D24 · 2026-08-22 · AI thinking is visible in every UI through `get_ai_move` progress and trace hooks

- **Topic**: UI, Themes & Clock
- **Decision**: AI thinking is visible in every UI through `get_ai_move` progress and trace hooks / 三端可見 AI 思考
- **Why**: One engine-layer hook serves all front ends / 引擎層單一掛鉤三端共用
- **Cost / Trade-offs**: `mcts_search` gained an optional argument and parallel search reports coarsely / 多一個選用參數、平行搜尋回報較粗

<a id="d25"></a>
### D25 · 2026-11-05 · A native C rollout kernel replaces the per-move Python rollout loop

- **Topic**: Engines & Search
- **Decision**: A native C rollout kernel replaces the per-move Python rollout loop / 原生 C rollout 核心取代 Python 迴圈
- **Why**: Profiling put ~80% of MCTS time in that loop, and one whole-rollout call avoids ctypes chatter / 實測 rollout 佔 80%、整段進 C 避開跨界開銷
- **Cost / Trade-offs**: Measured 17.7x per rollout and 12.4x per search; the DLL is a build artifact / 實測 17.7x 與 12.4x、DLL 不入庫

<a id="d26"></a>
### D26 · 2026-11-05 · A pattern rollout kernel was added but is off by default

- **Topic**: Engines & Search
- **Decision**: A pattern rollout kernel was added but is off by default / 新增 pattern rollout、預設關閉
- **Why**: An A/B tied on strength while costing 4.4x per rollout / 20 局強度持平但成本高 4.4 倍
- **Cost / Trade-offs**: Kept as a research switch like Flat MCTS / 保留為研究開關

<a id="d27"></a>
### D27 · 2026-11-06 · All AI backends move to C behind one `sba_engine.dll`

- **Topic**: Engines & Search
- **Decision**: All AI backends move to C behind one `sba_engine.dll`, with `cengine.py` as the interop layer / 全部 AI 後端 C 化、單一 DLL
- **Why**: After D25 the remaining cost was the per-iteration Python tree work / D25 後剩餘開銷在每迭代的 Python 樹操作
- **Cost / Trade-offs**: Measured ~37x at 800 sims; Pro/RAVE/GRAVE/AZ trees stay in Python / 實測約 37 倍、部分樹仍留 Python

<a id="d28"></a>
### D28 · 2026-11-06 · `sba.toml` renamed `config.toml`

- **Topic**: UI, Themes & Clock
- **Decision**: `sba.toml` renamed `config.toml`, saves rewrite in place, and the Qt settings page auto-generates switches / 更名 config.toml、設置頁自動生成開關
- **Why**: Large budgets became affordable and switches deserved a UI instead of hand-editing / 大預算可行、開關需要介面
- **Cost / Trade-offs**: Settings write only bool and int keys / 設置只寫布爾與整數鍵

<a id="d29"></a>
### D29 · 2026-11-06 · Per-call C node arenas plus a lock-guarded load fix the move-3 hang, and CI is added

- **Topic**: Engines & Search
- **Decision**: Per-call C node arenas plus a lock-guarded load fix the move-3 hang, and CI is added / 每次呼叫獨立 arena 修卡死、新增 CI
- **Why**: The UI legitimately runs two searches at once and the shared buffer was being stomped / 介面同時跑兩個搜尋、共享緩衝被踩踏
- **Cost / Trade-offs**: ~1 MB allocated per search and a windows CI job / 每次搜尋多約 1 MB 分配、多一個 windows job

<a id="d30"></a>
### D30 · 2026-11-06 · C MCTS gains root parallelism and tree reuse

- **Topic**: Engines & Search
- **Decision**: C MCTS gains root parallelism and tree reuse / C MCTS 獲得根平行與樹重用
- **Why**: Per-call arenas made threads safe and the diff walk self-validates / 獨立 arena 讓多執行緒安全、差分下降自校驗
- **Cost / Trade-offs**: Reuse is single-thread only; measured 1.8x/3.1x/5.8x at 2/4/8 threads / 重用僅單執行緒、實測 1.8/3.1/5.8 倍

<a id="d31"></a>
### D31 · 2026-11-06 · Board stamp press, progressive win-line and smooth win-bar animations

- **Topic**: UI, Themes & Clock
- **Decision**: Board stamp press, progressive win-line and smooth win-bar animations / 蓋章、勝利線、勝率條動畫
- **Why**: The board was the last fully static surface / 棋盤是最後一個完全靜態的介面
- **Cost / Trade-offs**: All three gated by the Reduce Motion switch / 三者皆受減少動態開關約束

<a id="d32"></a>
### D32 · 2026-11-06 · AlphaZero self-play taps the native rollout kernel and the full C tree for stage 1

- **Topic**: AlphaZero & Vulkan
- **Decision**: AlphaZero self-play taps the native rollout kernel and the full C tree for stage 1 / AZ 自對弈接 C rollout 與完整 C 樹
- **Why**: AZ tree management stayed in Python, so the native kernels are reused as-is / AZ 樹仍留 Python、故重用原生核心
- **Cost / Trade-offs**: Stage-1 trees lose two Python-only switches, and README needed de-drifting / Stage-1 失去兩個 Python 開關、README 需去漂移

<a id="d33"></a>
### D33 · 2026-11-06 · Go-style clock with byo-yomi periods and time-loss handling

- **Topic**: UI, Themes & Clock
- **Decision**: Go-style clock with byo-yomi periods and time-loss handling / 圍棋式計時與讀秒
- **Why**: Byo-yomi keeps games alive after main time, and clocks live only in the UI so `game.py` stays pure rules / 讀秒延續對局、時鐘只在 UI 使 game.py 保持純規則
- **Cost / Trade-offs**: Time loss is UI state, so history stays reviewable after a loss / 超時是 UI 狀態、輸後仍可檢視歷史

<a id="d34"></a>
### D34 · 2026-11-06 · UI overhaul on the endfield-ui tokens with a bundled Saira variable font

- **Topic**: UI, Themes & Clock
- **Decision**: UI overhaul on the endfield-ui tokens with a bundled Saira variable font / 依 endfield-ui 校準、內建 Saira 字體
- **Why**: Three generations of mixed styling converged on one token set and one typographic voice / 三代混雜樣式收斂到單一 token 集與單一字體語言
- **Cost / Trade-offs**: Two Qt pitfalls recorded: no `QPainterPath.adjusted()` and `setVariableAxis` segfaults / 記錄兩個 Qt 坑

<a id="d35"></a>
### D35 · 2026-11-07 · The NiceGUI web UI and the vendored SiliconUI are removed

- **Topic**: Architecture
- **Decision**: The NiceGUI web UI and the vendored SiliconUI are removed / 移除 NiceGUI 與 SiliconUI
- **Why**: Web duplicated a whole session layer, and SiliconUI had been bypassed since D23 / Web 重複整層 session、SiliconUI 自 D23 即停用
- **Cost / Trade-offs**: `--web` workflows disappear; the licence stays GPLv3 / `--web` 工作流消失、授權不變

<a id="d36"></a>
### D36 · 2026-11-08 · Python modules move into `src/`, tracked resources resolve through a ROOT constant

- **Topic**: Architecture
- **Decision**: Python modules move into `src/`, tracked resources resolve through a ROOT constant / 模組遷入 src/、資源以 ROOT 解析
- **Why**: Keeps the root navigable as the project grows, and a flat `src/` preserves module names / 根目錄隨專案成長保持可讀、扁平 src/ 保留模組名
- **Cost / Trade-offs**: Every `__file__`-relative path needed a ROOT rewrite / 所有 `__file__` 相對路徑重寫

<a id="d37"></a>
### D37 · 2026-11-14 · Engine switches go C-side through one `SbaSearchOpts` snapshot

- **Topic**: Engines & Search
- **Decision**: Engine switches go C-side through one `SbaSearchOpts` snapshot, and the node arena moves into the DLL / 開關下沉 C 端、arena 移入 DLL
- **Why**: A switch promised by config but ignored by some engines is a measurement trap, and C-side ownership removes the last alignment assumption / 被部分引擎忽略的開關是量測陷阱、C 側所有權消除對齊假設
- **Cost / Trade-offs**: `symmetry` now applies to the C tree (81 → 21 root children), so older benchmark tables needed re-measuring / symmetry 自此作用於 C 樹、舊基準表需重測

<a id="d38"></a>
### D38 · 2026-11-14 · The Normal Solver is table-backed by `data/tt_normal.bin`, rebuilt idempotently

- **Topic**: Engines & Search
- **Decision**: The Normal Solver is table-backed by `data/tt_normal.bin`, rebuilt idempotently / Solver 改表驅動
- **Why**: The DFS already enumerates every reachable position, so the table is that memo persisted, not a new algorithm / DFS 已窮舉全部可達局面、表格化即持久化該 memo
- **Cost / Trade-offs**: Ultimate stays search-based because its state space is ~10^30 / Ultimate 維持搜索制

<a id="d39"></a>
### D39 · 2026-11-14 · The Solver returns to the menus with pure table lookup in Normal (supersedes D3)

- **Topic**: Engines & Search
- **Decision**: The Solver returns to the menus with pure table lookup in Normal (supersedes D3) / Solver 重回選單、普通模式純查表
- **Why**: The persisted table makes perfect play free, and a hidden C re-solve would contradict that story / 持久化表讓完美解零成本、暗中改跑 C 即時解與之矛盾
- **Cost / Trade-offs**: The menu label states the Ultimate MCTS fallback and the engine count goes 8 → 9 / 標籤標明 Ultimate 後備、引擎數 8→9

<a id="d40"></a>
### D40 · 2026-11-14 · Assistant board heat comes from the raw policy head

- **Topic**: AlphaZero & Vulkan
- **Decision**: Assistant board heat comes from the raw policy head / 助手棋盤熱圖取策略頭
- **Why**: Spatial prior mass is a different, instant signal from MCTS visit ranking / 空間 prior 是與訪問數不同的即時訊號
- **Cost / Trade-offs**: Display-only, and a missing model simply means no heat / 僅供顯示、缺模型僅為無熱圖

<a id="d41"></a>
### D41 · 2026-11-14 · Training logs one CSV row per game, flushed every row

- **Topic**: AlphaZero & Vulkan
- **Decision**: Training logs one CSV row per game, flushed every row / 訓練 CSV 每局一列、逐列 flush
- **Why**: The report needs one single-run curve instead of hand-copied console numbers / 報告需要單次完整曲線而非手抄 console 數字
- **Cost / Trade-offs**: The eval gauge now runs even in quiet mode / eval 量規不受 quiet 影響

<a id="d42"></a>
### D42 · 2026-11-14 · CLI tools speak rich through a shared `console()` that degrades to plain prints

- **Topic**: UI, Themes & Clock
- **Decision**: CLI tools speak rich through a shared `console()` that degrades to plain prints / CLI 改用 rich、缺 rich 時降級
- **Why**: An hours-long campaign needs a live bar with ETA, and aligned bench tables cut transcription errors / 長戰役需要進度列、對齊表格減少轉錄錯誤
- **Cost / Trade-offs**: The progress bar only activates on a TTY / 進度列僅在 TTY 啟用

<a id="d43"></a>
### D43 · 2026-11-14 · One root entry `sba.py` forwards argv to `SBA.main`

- **Topic**: Architecture
- **Decision**: One root entry `sba.py` forwards argv to `SBA.main` / 根目錄統一入口 sba.py
- **Why**: Three entry files were remember-the-wrong-name friction, and one documented surface kills doc/CLI drift / 三個入口是記錯檔名的摩擦、單一介面消滅文件與 CLI 漂移
- **Cost / Trade-offs**: The shim must stay lowercase to avoid a case-insensitive collision / shim 須維持小寫以免大小寫相撞

<a id="d44"></a>
### D44 · 2026-11-14 · Textual dashboards for `--bench-tui` and `--train-tui`

- **Topic**: UI, Themes & Clock
- **Decision**: Textual dashboards for `--bench-tui` and `--train-tui` / 兩個長時工具的 Textual 儀表板
- **Why**: Hours-long runs deserve ETA and curves over a single progress line / 長跑需要 ETA 與曲線
- **Cost / Trade-offs**: Textual 8 landmines documented (Select pairs, truthy row keys, `_running`) / 記錄 Textual 8 地雷

<a id="d45"></a>
### D45 · 2026-11-14 · The dashboards become two pages, keyboard-first with a permanent footer

- **Topic**: UI, Themes & Clock
- **Decision**: The dashboards become two pages, keyboard-first with a permanent footer / 儀表板改兩頁式、鍵盤優先
- **Why**: The real need is SSH in, watch, tweak and rerun without reading docs / 實際需求是 SSH 進來看進度、調參、重跑
- **Cost / Trade-offs**: Run parameters freeze at start, so tweaking means the next run / 參數於啟動凍結、調整指下一次

<a id="d46"></a>
### D46 · 2026-11-15 · Numbered AlphaZero checkpoints sit beside the canonical model file

- **Topic**: AlphaZero & Vulkan
- **Decision**: Numbered AlphaZero checkpoints sit beside the canonical model file / AZ 檢查點帶局數編號
- **Why**: The old single path overwrote curve points the moment training passed them / 單一路徑一過該點就丟失曲線資料
- **Cost / Trade-offs**: Disk grows with games ÷ `ckpt_every` / 磁碟隨局數與頻率成長

<a id="d47"></a>
### D47 · 2026-11-15 · The 2,144-line `ai.py` splits into eight modules with `ai.py` as a facade

- **Topic**: Architecture
- **Decision**: The 2,144-line `ai.py` splits into eight modules with `ai.py` as a facade / 單檔 ai.py 拆八模組、ai.py 轉門面
- **Why**: The Rust groundwork needs module seams, and the single file fused config, ctypes boundary and engines / Rust 需要接縫、單檔熔了三類職責
- **Cost / Trade-offs**: Re-exported names are value snapshots, so tests must patch the owning module / 再導出是值快照、測試須 patch 擁有者

<a id="d48"></a>
### D48 · 2026-11-15 · The game logistics layer moves into a Rust cdylib with per-macro u16 bitboards

- **Topic**: Architecture
- **Decision**: The game logistics layer moves into a Rust cdylib with per-macro u16 bitboards / 遊戲後勤層下沉 Rust cdylib
- **Why**: Profiling put 60–70% of stage-2 self-play inside `game.py` logistics / 剖析顯示 60–70% 時間在 game.py 後勤
- **Cost / Trade-offs**: The 81-bit layout cannot fit a `u64`, so the `u16` arrays are a semantic twin, and Rust owns the allocation / 81 位設計塞不進 u64、故 u16 陣列為語義等價物、配置歸 Rust

<a id="d49"></a>
### D49 · 2026-11-15 · CI gains a lenient ruff gate, Dependabot and advisory clippy

- **Topic**: Build, CI & Docs
- **Decision**: CI gains a lenient ruff gate, Dependabot and advisory clippy / CI 加寬鬆 ruff、Dependabot 與 advisory clippy
- **Why**: Even the pyflakes class alone caught a latent `NameError` and ~30 split residues / 只開 pyflakes 類就抓到潛在 crash 與約 30 個拆分殘留
- **Cost / Trade-offs**: E7 stays off because E741 collides with the domain constant `O` / E7 因 E741 與常數 O 衝突而關閉

<a id="d50"></a>
### D50 · 2026-11-15 · Tier-1 Rust bulk exports (`serialize`

- **Topic**: Engines & Search
- **Decision**: Tier-1 Rust bulk exports (`serialize`, `planes`, `clone_apply`) replace three per-step Python paths / Tier-1 批量導出取代三條每步路徑
- **Why**: The wrapper's remaining costs sat in exactly those three hot paths / 包裝層剩餘成本恰在這三條熱路徑
- **Cost / Trade-offs**: Three parity tests pin each fast path against the reference / 三條 parity 測試釘住快速路徑

<a id="d51"></a>
### D51 · 2026-11-15 · RAVE, GRAVE and Minimax Pro gain C backends, so all eight menu engines have native paths

- **Topic**: Engines & Search
- **Decision**: RAVE, GRAVE and Minimax Pro gain C backends, so all eight menu engines have native paths / 三個僅 Python 的引擎獲 C 後端、八個選單引擎全有原生路徑
- **Why**: The ~425-line gap meant they never benefited from native speedup, and this work had a local build-and-test loop / 該缺口讓它們從未受益、且這輪有本地建置迴圈
- **Cost / Trade-offs**: `early_stop` stays Python-only, and the WSL-built DLL must stay dependency-free / early_stop 仍為 Python、DLL 須零依賴

<a id="d52"></a>
### D52 · 2026-11-15 · Cargo lands locally, and batched handle release fixes a measured 26% regression

- **Topic**: Engines & Search
- **Decision**: Cargo lands locally, and batched handle release fixes a measured 26% regression / cargo 本機落地、批次釋放修回歸
- **Why**: The A/B chain exposed per-object ctypes frees that cProfile hid / A/B 鏈揭露 cProfile 掩蓋的逐物件 free
- **Cost / Trade-offs**: Handles free up to 512 late, which is invisible to correctness / handle 最多延遲 512 個釋放、不影響正確性

<a id="d53"></a>
### D53 · 2026-11-15 · `$SBA_CONFIG` moves into `config.py` at import

- **Topic**: Architecture
- **Decision**: `$SBA_CONFIG` moves into `config.py` at import, and `tree_reuse` gates the C path at both ends / $SBA_CONFIG 移入 config.py、tree_reuse 兩端生效
- **Why**: The shim mutated the path after the import chain, so reads and saves disagreed / shim 在 import 鏈後才改路徑、讀寫不一致
- **Cost / Trade-offs**: An invalid override now raises at import in every entry / 無效覆蓋改在各入口 import 期即報錯

<a id="d54"></a>
### D54 · 2026-11-19 · An external audit of `2dab023` (1 blocker

- **Topic**: Build, CI & Docs
- **Decision**: An external audit of `2dab023` (1 blocker, 13 major, 11 minor, 4 nit) is answered in full on `dev` / 外部審查全數回應
- **Why**: Seven of the 29 findings were copy-paste drift, so the response privileges deleting duplicates over patching copies / 29 條中 7 條是複製漂移、故以刪重為主軸
- **Cost / Trade-offs**: The verify-before-write gate is what keeps the narrow regex rewrite safe / verify-before-write 閘門讓窄正則改寫安全

<a id="d55"></a>
### D55 · 2026-11-19 · Rust-first core consolidation in strangled stages, with both UIs explicitly out of scope

- **Topic**: Architecture
- **Decision**: Rust-first core consolidation in strangled stages, with both UIs explicitly out of scope / Rust-first 絞殺分階段、兩個 UI 明確不在範圍
- **Why**: Only the self-play tree still costs per-move Python time, and a UI rewrite would be the highest-risk item for zero performance gain / 只剩自對弈樹有 Python 成本、UI 重寫是零收益的最高風險項
- **Cost / Trade-offs**: The NN runtime moved the same day from `ort`/DirectML to burn on review / NN 運行時同日依審查改為 burn

<a id="d56"></a>
### D56 · 2026-11-22 · Phase A acceptance was measured and all three bars missed

- **Topic**: AlphaZero & Vulkan
- **Decision**: Phase A acceptance was measured and all three bars missed: 0.03x throughput, 76.5% layer 3, 27.5% layer 4 / Phase A 驗收三槓全倒
- **Why**: The exe capped in-flight leaves at one per tree, so batches averaged ~7 rows while the Python path batches 256 / exe 每樹僅一個在途葉、批次僅約 7 行而 Python 湊 256
- **Cost / Trade-offs**: The AZ campaign stays deferred until the batching shape changes / campaign 延後至批次形狀改變

<a id="d57"></a>
### D57 · 2026-11-22 · The Python wave search is ported 1:1 and re-measured: parity 100%

- **Topic**: AlphaZero & Vulkan
- **Decision**: The Python wave search is ported 1:1 and re-measured: parity 100% / KL 0, batch fill 0.894, throughput 0.26x / 移植 wave 搜尋並重測：parity 達標、批次填充 0.894、吞吐 0.26x
- **Why**: A three-way probe proved the Rust tree faithful and the miss purely a search-shape difference / 三方探針證明 Rust 樹忠實、未達線純屬搜尋形狀之差
- **Cost / Trade-offs**: On burn/wgpu + RDNA3 the ≥4x bar is unreachable by engineering alone (≈13x kernel gap) / 在此硬體上 ≥4x 非工程手段可及

<a id="d58"></a>
### D58 · 2026-11-22 · `ROLLOUT_WEIGHT` flips to 0 so training matches the exe's pure-network recipe

- **Topic**: AlphaZero & Vulkan
- **Decision**: `ROLLOUT_WEIGHT` flips to 0 so training matches the exe's pure-network recipe / 訓練改純網路以對齊 exe 配方
- **Why**: Layer 4's 27.5% measured a recipe mismatch, not engine strength / 27.5% 量到的是配方錯位而非引擎強度
- **Cost / Trade-offs**: Matched-recipe layer 4 reads 66.2%, outside the band, recorded as measured rather than tuned away / 同配方重讀 66.2% 出帶、如實記錄不以調參消除

<a id="d59"></a>
### D59 · 2026-11-22 · The K-process lever closes the throughput attempt

- **Topic**: AlphaZero & Vulkan
- **Decision**: The K-process lever closes the throughput attempt: the sweep is flat and `selfplay_procs` ships at 1 / K 行程收束吞吐嘗試、掃描持平、selfplay_procs 預設 1
- **Why**: cubecl allows one queue per adapter and one saturated process already fills the GPU / cubecl 每個 adapter 僅一 queue、單行程已打滿 GPU
- **Cost / Trade-offs**: No further process or thread topology attempts are owed; a backend change is the only remaining lever / 不再欠拓撲嘗試、只剩後端變更一條路

<a id="d60"></a>
### D60 · 2026-11-22 · `native/` dissolves into `src/` under one root workspace

- **Topic**: Architecture
- **Decision**: `native/` dissolves into `src/` under one root workspace / native/ 併入 src/、單一 root workspace
- **Why**: The src/native split plumbed two roots through every build path for no functional payoff / 分離讓每條建置路徑串接兩個根卻無功能收益
- **Cost / Trade-offs**: One atomic cross-cutting move, and release zip paths changed / 一次原子橫切、壓縮包路徑變更

<a id="d61"></a>
### D61 · 2026-11-22 · `src/` modules group into function packages (`core/` `engines/` `az/` `analysis/` `ui/` `…

- **Topic**: Architecture
- **Decision**: `src/` modules group into function packages (`core/` `engines/` `az/` `analysis/` `ui/` `session/`) / src/ 依功能分套件
- **Why**: The layering lived only inside import statements, so named packages make the directory tree state it / 分層只隱含在 import 裡、具名套件讓目錄樹直接說出來
- **Cost / Trade-offs**: 23 files moved and 143 imports plus five ROOT arithmetics rewritten / 23 檔遷移、143 條 import 與五處 ROOT 算術重寫

<a id="d62"></a>
### D62 · 2026-11-22 · pip-audit triage turns the CI step into a blocking gate

- **Topic**: Build, CI & Docs
- **Decision**: pip-audit triage turns the CI step into a blocking gate / pip-audit 分診、CI 轉阻斷閘門
- **Why**: Reachability decides it: every finding came from local dev tools, none from a declared dependency / 可達性決定：全部來自本機開發工具、宣告依賴零污染
- **Cost / Trade-offs**: pillow keeps 59 commented baseline ignore flags until arcade relaxes its pin / pillow 留 59 個帶註解基線、待 arcade 放寬釘限

<a id="d63"></a>
### D63 · 2026-11-22 · Review round 2: tree reuse gets an exclusive-ownership rule and the minimax tablebase ini…

- **Topic**: Engines & Search
- **Decision**: Review round 2: tree reuse gets an exclusive-ownership rule and the minimax tablebase initialises at load / 樹重用採獨佔所有權、minimax 表改載入期初始化
- **Why**: The unlocked pop-search-write-back spans let two workers search one tree, and a lazy init on unlocked globals is C11 UB / 無鎖的取出-搜尋-回寫讓兩個 worker 共用一棵樹、無鎖惰性初始化是 C11 UB
- **Cost / Trade-offs**: One module lock plus a ≤33-entry purge per take, and five deterministic contract tests / 一個模組鎖加每次取樹最多 33 項清除、五條確定性契約測試

<a id="d64"></a>
### D64 · 2026-11-27 · Close the backend spike with attribution corrected (`cubecl-linalg` `vertical_block_check…

- **Topic**: AlphaZero & Vulkan
- **Decision**: Close the backend spike with attribution corrected (`cubecl-linalg` `vertical_block_check.rs:32` fails when `K%32≠0 ∧ N%64==0`; `cmma` never ran; `tch-on-ROCm` breaks D55 for ~1.3–2×) and keep Python as the training self-play channel / 後端探針以修正歸因結案（`cubecl-linalg` 邊界 bug；`cmma` 未執行；`tch-on-ROCm` 違背 D55），訓練自對弈維持 Python 通道
- **Why**: `burn/wgpu` caps at ~720 GFLOP/s SIMT (~1% peak) and DX12 hits FXC panics or 1.5× slower DXC models, leaving no evidenced pure-Rust speedup to beat Python's 256-batched self-play / `burn/wgpu` 上限僅 ~720 GFLOP/s（約 1% 峰值）且 DX12 遇 FXC panic 或模型慢 1.5 倍，沒有純 Rust 勝過 Python 的實測路徑
- **Cost / Trade-offs**: The ≥4× self-play bar retires as backend-bound, and the `val_fc1` split stays in-tree until upstream `cubek` fixes AMD `wgpu` matmul (`cubecl#2023`) / ≥4× 目標以後端受限結案，`val_fc1` 分拆留作避雷直至上游修復

<a id="d65"></a>
### D65 · 2026-11-28 · Retire pure-Python search engines (`mcts.py`

- **Topic**: Architecture
- **Decision**: Retire pure-Python search engines (`mcts.py`, `minimax.py`, rollout blend) and Python `UltimateGame`/`BitUltimateGame` so C and `RustUltimateGame` are the sole Ultimate backends / 退役純 Python 搜尋引擎與棋盤實作，Ultimate 改以 C 搜尋配 `RustUltimateGame` 為唯一後端
- **Why**: After D64, Python search fallback was dead weight while 40 frozen encode goldens and wave goldens pin the native contracts / D64 結案後 Python 引擎只是死重，由 40 列凍結 encode 與 wave 金樣本錨定原生契約
- **Cost / Trade-offs**: Tests go 211 → 179, MCTS drops Normal mode, goldens regenerate only from `archive/python-reference`, and AZ play required `torch` until D72 / 測試 211→179、MCTS 無 Normal、金樣本靠歷史分支重生、AZ 執行期曾需 `torch`（D72 放寬）

<a id="d66"></a>
### D66 · 2026-11-29 · A missing native library is diagnosed once in `session.SBA.native_report()` and shown per…

- **Topic**: Architecture
- **Decision**: A missing native library is diagnosed once in `session.SBA.native_report()` and shown persistently in both menus, and the C artifact is named after the build host / 缺原生庫由 `native_report()` 統一診斷、兩個選單常駐顯示，C 產物按建置主機命名
- **Why**: D65 left Ultimate with no Python implementation, so the only signal was a Start-time dialog and a dev-only command name / D65 後 Ultimate 再無 Python 實作，唯一訊號是按下 Start 的對話框與一條開發者指令
- **Cost / Trade-offs**: The banner re-checks only on menu entry / 橫幅僅在進入選單時重查

<a id="d67"></a>
### D67 · 2026-11-29 · Every compiled artifact moves to `bin/` at the repo root

- **Topic**: Architecture
- **Decision**: Every compiled artifact moves to `bin/` at the repo root, `.gitignore` shrinks to that one directory, and the `.o` files are deleted after linking / 所有編譯產物集中到根目錄 `bin/`，`.gitignore` 收成一行，`.o` 連結後即刪
- **Why**: Artifacts living in `src/engines/` and `src/az/` needed a (directory × extension) enumeration that had already lost `src/engines/*.so` once / 產物住在 `src/` 需要「目錄乘副檔名」的枚舉，而它漏掉過 `src/engines/*.so`
- **Cost / Trade-offs**: `bin/` is rebuilt from scratch after `dev.py clean`, and `.gitattributes` still needs the binary markers / `dev.py clean` 後 `bin/` 需重建，`.gitattributes` 仍須保留二進位標記

<a id="d68"></a>
### D68 · 2026-12-02 · Diagnose AlphaZero separately in `alphazero_report()`

- **Topic**: AlphaZero & Vulkan
- **Decision**: Diagnose AlphaZero separately in `alphazero_report()`, annotate menu entries via `ai_options_annotated()`, and reject unready selections before board creation (amended by D72) / 分開以 `alphazero_report()` 診斷 AlphaZero、選單標註就緒狀態並於開局前攔截（D72 修訂）
- **Why**: Because `torch` is omitted from `requirements.txt` and `models/` is gitignored, menus previously failed inside background worker threads on move 1 / 預設不含 `torch` 且 `models/` 被忽略，舊選單會拖到背景執行緒第一手才失敗
- **Cost / Trade-offs**: Adds a second pre-Start probe (`find_spec` avoids importing `torch` during menu build), later relaxed for Ultimate play/priors by D72 / 多一道開局前探測（`find_spec` 免載入 `torch`），D72 起 Ultimate 遊玩與先驗改走 Rust

<a id="d69"></a>
### D69 · 2026-12-05 · Ship the IKB skin (white ground

- **Topic**: UI, Themes & Clock
- **Decision**: Ship the IKB skin (white ground, Klein blue `#002FA7`, X `#7EA6E0`, O gold `#D4A400` strokes over bright yellow) via a live Settings Theme combo with `apply_theme()` / 新增即時切換的 IKB 皮膚（白底、克萊因藍 `#002FA7`、X 水洗藍、O 金黃描邊配亮黃填色）
- **Why**: Widget-level stylesheets and baked chart pens/icons previously outranked or bypassed the app stylesheet during skin switches / Qt 級聯中 widget 樣式表與預烤圖表畫筆/圖示會蓋過應用程式層樣式
- **Cost / Trade-offs**: Switching walks every widget for `apply_theme()`, LIGHT stays sheet-less, and board tints use `#AARRGGBB` because `QColor()` rejected `rgba()` / 切換需走訪重套 `apply_theme()`，棋盤 tint 改用 `#AARRGGBB`

<a id="d70"></a>
### D70 · 2026-11-29 · Split repository licensing in `NOTICE`

- **Topic**: Build, CI & Docs
- **Decision**: Split repository licensing in `NOTICE`: `GPL-3.0-or-later` for code & engineering records, `CC BY-NC 4.0` (`LICENSE.docs`) for authored reports/tutorials/UI SVGs, and `Apache-2.0` (`LICENSE.models`) for published weights / 以 `NOTICE` 確立三分授權：程式碼與工程記錄 `GPL-3.0-or-later`、原創文件與 UI 圖檔 `CC BY-NC 4.0`、訓練權重 `Apache-2.0`
- **Why**: Code requires copyleft, authored prose/art need non-commercial attribution, and numeric `state_dict` outputs are unsuitable for GPL's corresponding-source terms / 程式碼須 copyleft、原創圖文須非商業署名，而數值權重不適用 GPL 的對應原始碼條款
- **Cost / Trade-offs**: Maintainers must classify new directories under `NOTICE`, and embedded third-party assets (Noto Sans TC OFL 1.1, highlight.js BSD-3, MathJax Apache-2.0) require explicit attribution / 新增目錄須於 `NOTICE` 歸類，內嵌第三方元件須逐項標明授權

<a id="d71"></a>
### D71 · 2026-12-13 · Replace 778 KB raster JPEG backdrops with blurred SVG vectors (`static/backgrounds/*.svg`…

- **Topic**: UI, Themes & Clock
- **Decision**: Replace 778 KB raster JPEG backdrops with blurred SVG vectors (`static/backgrounds/*.svg`, 5.0 dark / 2.5 IKB) and wrap the win-rate chart in `FrostedChartView` (14.0 blur) / 以模糊 SVG 向量取代 778 KB JPEG 背景並為勝率圖加上毛玻璃容器 `FrostedChartView`
- **Why**: Raster backgrounds looked muddy and IKB's procedural grid added visual clutter, whereas cached `QSvgRenderer` + blur keeps typography legible at any DPI / 點陣背景模糊且 IKB 程序網格雜亂，快取 `QSvgRenderer` 配高斯模糊可在各 DPI 下保持文字可讀
- **Cost / Trade-offs**: Pays a one-time render and blur pass per widget resize, and places the four original SVGs under `CC BY-NC 4.0` / 每次視窗改大小需重繪與模糊一次，四張原創 SVG 改採 `CC BY-NC 4.0`

<a id="d72"></a>
### D72 · 2026-12-13 · Route Ultimate AlphaZero play and policy priors (`alphazero_move`

- **Topic**: AlphaZero & Vulkan
- **Decision**: Route Ultimate AlphaZero play and policy priors (`alphazero_move`, `az_policy_priors`) to persistent `sba_debug serve` (`rustinfer.py`) using sidecar `.safetensors`, amending D65 & D68 / Ultimate AlphaZero 對弈與先驗改經 `rustinfer.py` 常駐呼叫 `sba_debug serve` 與 `.safetensors`，免安裝 `torch`
- **Why**: Eliminates the ~1.46 s `import torch` startup and ~2+ GB runtime dependency for playing trained Ultimate weights (~237 ms spawn + 28 ms first shader compile) / 省去約 1.46 秒 `import torch` 與龐大執行期依賴（冷啟動約 237 ms 加首次著色器 28 ms）
- **Cost / Trade-offs**: Warm RX 7900 XTX Rust inference remains slower than PyTorch ROCm (15.97 vs 1.56 ms priors; 123.97 vs 29.94 ms at 100 sims; 372.51 vs 89.56 ms at 800 sims), and training plus Normal 3×3 AZ still need `torch` / 熱態推論仍慢於 PyTorch ROCm，且訓練與普通模式仍需 `torch`

<a id="d73"></a>
### D73 · 2026-12-13 · Add `CONTRIBUTING.md`, unify all 10 pre-commit gates into fail-fast `python dev.py check`…

- **Topic**: Build, CI & Docs
- **Decision**: Add `CONTRIBUTING.md`, unify all 10 pre-commit gates into fail-fast `python dev.py check`, and pair `wgpu` `clippy-core` with `--features cpu` `sba-core` test/CI builds / 新增 `CONTRIBUTING.md`、整合 10 項門禁為 `dev.py check`，並區分 `wgpu` 靜態檢查與 `cpu` 測試建置
- **Why**: Contributors lacked a single PR/license guide and one command to mirror CI, and headless/CPU environments have no Vulkan/DX12 adapter for executing `wgpu` binaries / 貢獻者缺少統一的 PR 與授權說明，且無頭或純 CPU 環境缺乏執行 `wgpu` 測試的 GPU 裝置
- **Cost / Trade-offs**: Executing `sba-core` exe-backed `pytest` cases without a GPU requires an explicit `--no-default-features --features cpu` build (otherwise `pytest` skips them) / 無 GPU 環境若要跑 exe 相關 `pytest` 須手動以 `cpu` feature 建置，否則自動略過

<a id="d74"></a>
### D74 · 2026-12-19 · Converge architecture in three steps

- **Topic**: AlphaZero & Vulkan
- **Decision**: Converge architecture in three steps: single `.safetensors` weights (no dual `.pt` writes), cross-language recipe contract (`tests/test_recipe_contract.py`), reject `burn 0.21.0` (PR #29), and retire the Python Stage-1 C-wrapper path (Route B) / 三刀收斂架構：單一 `.safetensors` 權重、跨語言配方契約測試、實測否決 `burn 0.21.0`（PR #29），並移除 Python 版 Stage 1 C 包裝路徑（路線 B）
- **Why**: Dual `.pt`/`.safetensors` writes caused mtime races; scattered defaults allowed `temp` off-by-one and `outcome`/`terminal` drift; on RX 7900 XTX (`AZNet(9,128,5)`), `burn 0.21.0` regressed vs `burn 0.16.1` (batch-256 `43.38` vs `34.01 ms`, PyTorch ROCm `3.80 ms`; 800 sims `145.16` vs `115.99 ms`; self-play 4g×80s×4t `11.37` vs `8.27 s`) / 雙格式寫入產生 mtime 競態、分散預設導致 `temp` 差 1 與命名漂移；RX 7900 XTX 實測 `burn 0.21.0` 較 `0.16.1` 退步（batch-256 慢 27.6%、800 sims 慢 25.1%、自對弈慢 37.5%）且仍遠慢於 PyTorch ROCm `3.80 ms`
- **Cost / Trade-offs**: Stay on `burn 0.16.1` and PyTorch ROCm for Stage-2 training throughput; Stage-1 Ultimate self-play now requires native `sba_selfplay --mode pure-mcts` (`--selfplay-engine python` rejected); Rust stays the torch-free play/priors runtime / 維持 `burn 0.16.1` 與 Stage 2 PyTorch ROCm 通道；Stage 1 僅走原生 `sba_selfplay`（不再保留 Python fallback）；Rust 專注免 `torch` 推論對弈

<a id="d75"></a>
### D75 · 2026-12-19 · Complete the AlphaZero recipe overhaul (`f38d62e`

- **Topic**: AlphaZero & Vulkan
- **Decision**: Complete the AlphaZero recipe overhaul (`f38d62e`, `e81677d`, `204fa60`, `912b8d0`) and validate on Colab Pro L4: pure-net (`w=0`) `s1v4` (15k games, `sims=1600`) beats C MCTS at all three equal-budget tiers / 完成 AlphaZero 配方全面修復並於 Colab Pro L4 驗證：純網路 `s1v4`（累計 15,000 局、`sims=1600`）在三個對等預算全面擊敗 C 端 MCTS
- **Why**: Audit found unfixed macro-major D4 bug (`_aug_perms(9)` scrambled 7/8 of Ultimate targets), unmasked priors/KL (drift vs D22), `Adam` instead of `AdamW`, sharpened policy targets, missing `--temp-moves`, and a `worker.rs` stats Release/Acquire race; pure-MCTS `sims=80` targets were near-uniform while `sims=800`/`1600` produced sharp targets / 稽核揭露未修的 macro-major D4 置換錯位（毀損 7/8 終極模式樣本）、未遮罩 prior/KL（與 D22 敘述漂移）、誤用 `Adam` 非 `AdamW`、策略目標銳化、缺 `--temp-moves` 及 `worker.rs` 統計競態；`sims=80` 目標近均勻，升至 `800`/`1600` 顯著銳化
- **Cost / Trade-offs**: Pure-net `s1v4` reaches `RAW 100.0%` (40-0), `200v200 93.8%` (36W/3D/1L), `800v800 70.0%` (18W/6D/6L, vs 23.3% baseline), `1600v1600 63.3%` (15W/8D/7L); `terminal ±1` Stage 2 (`s2v3`) saturated `tanh` (`|v|>0.9` = 10.7%) and regressed to `16.3%`–`36.3%`; `wave_golden` regenerated and Stage-1 compute cost rises (`~0.44 s/g` at `sims=1600` on 12 vCPU) / 純網路 `s1v4` 達 `RAW 100.0%`、`200v200 93.8%`、`800v800 70.0%`（舊基線 23.3%）、`1600v1600 63.3%`；`terminal ±1` Stage 2 使 `tanh` 飽和崩跌；`wave_golden` 已重生且 `sims=1600` 自對弈成本較高

<a id="d76"></a>
### D76 · 2026-12-20 · Land opt-in native Vulkan compute inference (`--features vulkan`

- **Topic**: AlphaZero & Vulkan
- **Decision**: Land opt-in native Vulkan compute inference (`--features vulkan`, `ash 0.38` + embedded SPIR-V, static `Conv+BN` fold in `weights.rs`), keeping `wgpu` default and `--features cpu` Vulkan-free / 落地 opt-in 原生 Vulkan Compute 推論（`--features vulkan`、`ash 0.38` + 內嵌 SPIR-V、`weights.rs` 靜態 `Conv+BN` 折疊），維持 `wgpu` 預設與 `cpu` 零依賴
- **Why**: Pure-Rust `burn/wgpu` capped at `~34–35 ms` batch-256 and `126.7 ms` @800 sims on RX 7900 XTX; Step 1 plain LDS-fused GLSL shaders (`head_conv1x1_c128`, `conv3x3_c128` 32×32/64×64, single `CommandBuffer` + readback) already beat ROCm on low/mid batches (`priors 0.83 ms`, `sims=100 3.43 ms`, `sims=800 16.72 ms`, `batch-256 4.72 ms`, parity `<1.3e-6`) without needing CoopMat / `burn/wgpu` 卡在 `34–35 ms`（batch-256）與 `126.7 ms`（800 sims）；Step 1 一般 LDS 融合 GLSL shader 免開 CoopMat 即在小/中批次反超 ROCm（`priors 0.83 ms`、`sims=800 16.72 ms`、`batch-256 4.72 ms`、誤差 `<1.3e-6`）
- **Cost / Trade-offs**: Opt-in only (`sba_selfplay`/`worker::spawn` still use `burn`); editing `.comp` requires `glslc` via `shaders/compile.sh`, while normal builds embed `.spv` with zero SDK dependency; `batch-256` remains `1.26×` slower than local ROCm `3.75 ms` (Step 2 CoopMat deferred) / 目前僅覆蓋 `sba_debug serve/search` 與 `bench_burn`（`sba_selfplay` 仍走 `burn`）；改 `.comp` 才需 `glslc`，一般建置零 SDK 依賴；`batch-256` 仍慢於本機 ROCm `1.26×`（Step 2 暫緩）

<a id="d77"></a>
### D77 · 2026-12-20 · Route `sba_selfplay` through the native Vulkan engine under `--features vulkan` via a bac…

- **Topic**: AlphaZero & Vulkan
- **Decision**: Route `sba_selfplay` through the native Vulkan engine under `--features vulkan` via a backend-agnostic `worker::BatchNet` (`BurnNet` for wgpu/cpu, `VulkanNet` for vulkan), keeping default builds on burn / 以與後端無關的 `worker::BatchNet`（wgpu/cpu 走 `BurnNet`、vulkan 走 `VulkanNet`）把 `--features vulkan` 下的 `sba_selfplay` 切到原生 Vulkan 引擎，預設建置維持 burn
- **Why**: RX 7900 XTX 16 games × 800 sims × 8 threads: 106.25 s → 14.61 s (7.27×, interleaved 3 rounds); 8-game probe 7.5 → 46.2 pos/s with identical move counts/results at seed 100; Vulkan takes exact rows (no bucket padding) and seed-matched records stay bitwise deterministic / RX 7900 XTX 16 局×800 sims×8 執行緒：106.25 s → 14.61 s（7.27×，交錯 3 輪）；8 局探針 7.5 → 46.2 pos/s，seed 100 下步數與結果完全相同；Vulkan 吃精確列數（不補 bucket padding），同 seed 記錄逐位元一致
- **Cost / Trade-offs**: Vulkan init failure exits 4 while weights errors stay exit 3; `VulkanNet` adds an `unsafe impl Send` (unique ownership + persistent mapping, documented) for the worker hand-off; CI still tests only wgpu/cpu / Vulkan 初始化失敗 exit 4、權重錯誤仍 exit 3；`VulkanNet` 為移交 worker 新增 `unsafe impl Send`（已註明獨占所有權與持久映射）；CI 仍只測 wgpu/cpu

<a id="d78"></a>
### D78 · 2026-12-20 · Enable native `vulkan` by default (`default = ["wgpu"

- **Topic**: AlphaZero & Vulkan
- **Decision**: Enable native `vulkan` by default (`default = ["wgpu", "vulkan"]`), bundle `bin/sba_debug[.exe]` in release packages, and add `bin/` as fallback in `rustselfplay._probe_paths()` / 預設啟用原生 `vulkan`（`default = ["wgpu", "vulkan"]`）、於發行包內附 `bin/sba_debug[.exe]`，並在 `rustselfplay._probe_paths()` 補上 `bin/` 後備探測路徑
- **Why**: Unpacking `v1.0.0` with standalone `models/az_ultimate.safetensors` showed `"Engine unavailable — torch"` because `release.yml` omitted `sba_debug` and `_probe_paths()` checked only `target/` / 解壓 `v1.0.0` 並放入 `models/az_ultimate.safetensors` 後仍跳出 `"Engine unavailable — torch"`，因 `release.yml` 未打包 `sba_debug` 且 `_probe_paths()` 只掃 `target/`
- **Cost / Trade-offs**: Headless CI keeps `--no-default-features --features cpu` (zero `ash`/Vulkan); `sba_debug` dynamically loads the OS Vulkan loader at runtime (`vulkan-1.dll` / `libvulkan.so.1`) — no Vulkan SDK required at build time; release zips require a Vulkan-capable driver for `sba_debug` / 無頭 CI 仍走 `--no-default-features --features cpu`（零 `ash`/Vulkan）；`sba_debug` 執行期動態載入系統 Vulkan loader，建置免 SDK；發行包執行 `sba_debug` 需具備 Vulkan 驅動

<a id="d79"></a>
### D79 · 2026-12-20 · Run the channels=128 3x3 backbone convs on `VK_KHR_cooperative_matrix` (fp16 x fp16 -> fp…

- **Topic**: AlphaZero & Vulkan
- **Decision**: Run the channels=128 3x3 backbone convs on `VK_KHR_cooperative_matrix` (fp16 x fp16 -> fp32, 16x16x16 subgroup shape, workgroup of two RDNA waves) when the device exposes the extension, silently keeping the fp32 kernels otherwise; `SBA_VK_FP32_CONV=1` forces the fp32 path / 當裝置提供 `VK_KHR_cooperative_matrix` 時以 fp16×fp16→fp32 的 16×16×16 cooperative matrix 執行 channels=128 的 3×3 主幹卷積（WG 為兩個 RDNA wave），否則靜默退回 fp32 核心；`SBA_VK_FP32_CONV=1` 可強制走 fp32 路徑
- **Why**: fp32 LDS-bound conv was the end of the road (8x8 register tiling regressed, FMA-only diagnostic 0.226 ms vs 0.380 ms real); WMMA fp16 throughput is 2x+ fp32 per CU. RX 7900 XTX: batch-256 4.72 -> 2.05 ms (2.3x; per conv 0.380 -> 0.172 ms, ~35.6 TFLOP/s fp16), batch-64 1.46 -> 0.97 ms; `sba_selfplay` 16 games x 800 sims x 8 threads 14.45 -> 8.52 s (1.70x, 12.5x vs wgpu 106.31 s; 3-round interleaved medians); 8-game seed-100 probe 49.8 -> 75.8 pos/s with identical move counts/results / fp32 卷積已到 LDS 瓶頸（8×8 寄存器分塊反而變慢，純 FMA 診斷 0.226 ms 對實際 0.380 ms），而 WMMA fp16 每 CU 吞吐為 fp32 兩倍以上。RX 7900 XTX：batch-256 4.72 → 2.05 ms（2.3×；每層 conv 0.380 → 0.172 ms，約 35.6 TFLOP/s fp16），batch-64 1.46 → 0.97 ms；`sba_selfplay` 16 局×800 sims×8 執行緒 14.45 → 8.52 s（1.70×，對 wgpu 106.31 s 為 12.5×；交錯 3 輪中位數）；8 局 seed-100 探針 49.8 → 75.8 pos/s，步數與結果完全相同
- **Cost / Trade-offs**: Precision drops from ~1e-6 to ~5e-4 policy / ~1.7e-4 value vs torch (softmax ~3e-5, still fine for search priors; seed-100 selfplay picks identical moves); needs `VK_KHR_cooperative_matrix` + `VK_KHR_shader_float16_int8` + subgroup 64 (other GPUs fall back, not yet tested); only the 10 backbone 3x3 convs are converted (conv_in, 1x1 heads and FCs stay fp32, ~8% at batch-256); CI still tests wgpu/cpu only / 精度由 ~1e-6 降至對 torch 的 policy ~5e-4 / value ~1.7e-4（softmax ~3e-5，對搜索先驗足夠；seed 100 自對弈選步完全相同）；需 cooperative_matrix + float16_int8 擴充與 subgroup 64（其他 GPU 退回 fp32，尚未實測）；僅轉換 10 層主幹 3×3 卷積（conv_in、1×1 頭與 FC 仍 fp32，batch-256 約佔 8%）；CI 仍只測 wgpu/cpu

<a id="d80"></a>
### D80 · 2026-12-20 · Replace `PySide6.QtCharts` in `FrostedChartView` with a compact self-drawn `QPainter` wid…

- **Topic**: UI, Themes & Clock
- **Decision**: Replace `PySide6.QtCharts` in `FrostedChartView` with a compact self-drawn `QPainter` widget (`ui/qt_chart.py`) and switch the runtime requirement from `pyside6` to `pyside6-essentials` / 以精簡自繪 `QPainter` 元件（`ui/qt_chart.py`）取代 `FrostedChartView` 的 `PySide6.QtCharts`，並把執行期依賴由 `pyside6` 改為 `pyside6-essentials`
- **Why**: QtCharts lives only in `pyside6-addons`, which pulls QtWebEngine/Pdf and bloated the player venv (PySide6 646.6 → 207.8 MiB); the app only imports QtCore/QtGui/QtWidgets/QtSvg / QtCharts 僅存於 `pyside6-addons`，會拉入 QtWebEngine/Pdf 使播放端 venv 膨脹（PySide6 646.6 → 207.8 MiB），而應用僅匯入 QtCore/QtGui/QtWidgets/QtSvg
- **Cost / Trade-offs**: Fresh Python 3.12 venv measured 739.5 MiB apparent / 758 MB on disk → 246.4 MiB / 259 MB (with D81); the chart keeps the `hist_*` API/pens plus custom hover tooltip and click-to-step / 實測全新 Python 3.12 venv 由 739.5 MiB（磁碟 758 MB）降至 246.4 MiB（259 MB，含 D81）；圖表沿用 `hist_*` API／畫筆並自繪 hover tooltip 與點擊跳步

<a id="d81"></a>
### D81 · 2026-12-20 · Split `numpy`/`safetensors` into `requirements-train.txt` and import numpy lazily inside…

- **Topic**: Build, CI & Docs
- **Decision**: Split `numpy`/`safetensors` into `requirements-train.txt` and import numpy lazily inside `rustselfplay.load_records()` so the runtime install has no numeric/training stack / 將 `numpy`／`safetensors` 拆至 `requirements-train.txt`，並把 `rustselfplay.load_records()` 的 numpy 改為惰性匯入，使執行期安裝不含數值／訓練堆疊
- **Why**: Desktop, TUI, C engine and Rust Vulkan AlphaZero never need numpy/safetensors/torch; only training/evaluation and self-play record replay do (torch was already lazy) / 桌面版、TUI、C 引擎與 Rust Vulkan AlphaZero 皆不需要 numpy／safetensors／torch，僅訓練／評估與自對弈記錄重播需要（torch 原已惰性匯入）
- **Cost / Trade-offs**: CI installs `requirements-train.txt` for tests and the pip-audit gate; training or record users must install it explicitly / CI 測試與 pip-audit 仍安裝 `requirements-train.txt`；訓練或讀取記錄者須自行安裝

<a id="d82"></a>
### D82 · 2026-12-20 · Generated `start.bat`/`start.sh` now check `requirements.txt` first

- **Topic**: Build, CI & Docs
- **Decision**: Generated `start.bat`/`start.sh` now check `requirements.txt` first, write the `.venv/.sba_deps_ok` stamp only after `pip install` exits 0, reinstall when the stamp is missing or older than `requirements.txt`, and `pause` on Windows errors / 產生的 `start.bat`／`start.sh` 先檢查 `requirements.txt`、僅在 `pip install` 成功後寫入 `.venv/.sba_deps_ok` 章戳、缺章或 requirements 較新時重裝，Windows 錯誤時 `pause`
- **Why**: v1.0.1 treated an existing `python.exe` as “deps ready”, so a failed or interrupted first `pip install` permanently skipped installation and every later launch exited with `ModuleNotFoundError` / v1.0.1 只以 `python.exe` 存在判斷就緒，首次 `pip install` 失敗或中斷後會永久跳過安裝，之後每次啟動都因 `ModuleNotFoundError` 閃退
- **Cost / Trade-offs**: One extra Python mtime check per launch; the stamp lives inside the local `.venv` / 每次啟動多一次 Python mtime 比對；章戳存於本機 `.venv` 內

<a id="d83"></a>
### D83 · 2026-12-20 · Add RAII cleanup for partial Vulkan init (`BuildGuard`/`InitGuard`/staging guards

- **Topic**: AlphaZero & Vulkan
- **Decision**: Add RAII cleanup for partial Vulkan init (`BuildGuard`/`InitGuard`/staging guards, null-initialised `RuntimeState`), split `sba_debug` exit codes (`3` weights / `4` Vulkan), probe `sba_debug serve` in `alphazero_report()` with a cached stderr reason, and fall back to torch only on runtime error when torch is installed / 為不完整 Vulkan 初始化加入 RAII 清理（`BuildGuard`／`InitGuard`／staging guards、以 null 預設的 `RuntimeState`）、區分 `sba_debug` 結束碼（`3` 權重／`4` Vulkan）、於 `alphazero_report()` 快取探測 `sba_debug serve` 的 stderr 原因，並僅在執行期錯誤且已安裝 torch 時回退
- **Why**: Early `?` returns leaked instance/device/pipelines/buffers; a driverless machine showed a generic `weights load failed` or misleading `torch` message instead of the real Vulkan stderr / 早期 `?` 返回會洩漏 instance／device／pipeline／buffer；無驅動機器只顯示籠統的 `weights load failed` 或誤導性的 `torch` 訊息，看不到真正的 Vulkan stderr
- **Cost / Trade-offs**: Menu/Start runs one cached `sba_debug serve` probe (~0.2 s cold when a model is present); runtime failures still fall back to torch when available / 選單／開始前會做一次快取的 `sba_debug serve` 探測（有模型時冷啟動約 0.2 秒）；執行期失敗在已安裝 torch 時仍回退

<a id="d84"></a>
### D84 · 2026-12-20 · Add three slope-colouring modes for the win-rate chart (`none`

- **Topic**: UI, Themes & Clock
- **Decision**: Add three slope-colouring modes for the win-rate chart (`none` / `theme` / `green_red`) via a live Settings → Interface combo persisted as `[session] chart_direction`, with new `chart_up`/`chart_down` palette tokens in DARK/IKB/LIGHT / 為勝率圖新增三種斜率配色（`none`／`theme`／`green_red`），由設定頁介面卡即時切換並保存為 `[session] chart_direction`，三主題新增 `chart_up`／`chart_down` token
- **Why**: A single X-tone line hides direction; keeping all three lets users pick plain, board-semantic X/O tones, or the familiar green-up/red-down convention without breaking theme parity / 單一 X 色看不出方向；保留三模式讓使用者選單色、棋盤語義 X/O 色或熟悉的綠升紅跌，同時維持三主題 token 對齊
- **Cost / Trade-offs**: Settings changes repaint open GamePages live through `apply_chart_direction()`, unknown modes are rejected, and the new tokens must stay in all three palettes (`test_palette_tokens_complete`) / 設定變更透過 `apply_chart_direction()` 即時重繪已開啟的遊戲頁，未知模式被拒絕，新 token 必須存在三套 palette（`test_palette_tokens_complete`）

<a id="d85"></a>
### D85 · 2026-12-20 · Surface the native inference engine in both frontends

- **Topic**: UI, Themes & Clock
- **Decision**: Surface the native inference engine in both frontends: `sba_debug serve` ready banner now reports `backend`/`device`/`coopmat` (probe-cached in `rustinfer.runtime_info`); menu eyebrow adds `NATIVE VULKAN NN` only when the probe reports Vulkan, the model line appends `Vulkan · <device> · fp16 CoopMat`; Settings gains an INFERENCE card with a live `Measure NN speed` button (median priors round trip + fresh 800-sim search); the game page's post-move line reads `AlphaZero · <backend> · 800 sims · 0.02 s`; the TUI menu shows the same engine note / 在兩個前端表面化原生推理引擎：`sba_debug serve` 的 ready banner 增加 `backend`/`device`/`coopmat`（由探針快取於 `rustinfer.runtime_info`）；選單眉標僅在探針回報 Vulkan 時加上 `NATIVE VULKAN NN`，模型狀態行附上 `Vulkan · <裝置> · fp16 CoopMat`；設定頁新增 INFERENCE 卡與即時「量測 NN 速度」按鈕（priors 往返 + 全新 800 sims 搜索的中位數）；對局頁落子後狀態行顯示 `AlphaZero · <後端> · 800 sims · 0.02 s`；TUI 選單顯示同樣的引擎註記
- **Why**: D79 讓自對弈快 12.5× 後 UI 仍只寫 `AlphaZero — Neural MCTS`，使用者分不清跑的是 Vulkan、burn/wgpu 還是 torch 退回，也看不到延遲；endfield-ui 的「只用真實數字」規則要求顯示值必須來自探針或實測，因此 banner 由 Rust 端回報實情而非依建置旗標猜測。RX 7900 XTX 量測顯示 priors ~0.5 ms、全新 800 sims ~10.7 ms（含 IPC） / D79 made self-play 12.5× faster while the UI still only said `AlphaZero — Neural MCTS`: users could not tell Vulkan from burn/wgpu or the torch fallback, nor see the latency; the real-numbers-only rule means every shown value comes from the probe or a timed call, so the Rust banner reports what actually ran instead of a build-flag guess
- **Cost / Trade-offs**: Banner fields are optional — older binaries still parse (`runtime_info` returns None fields); measurements are per-process only (never persisted, so another GPU's number is never shown as live); probe spawn already happened in `alphazero_report`, so the menu pays no extra process; `non-vulkan` builds report `burn/wgpu` or `burn/cpu` / banner 欄位為選填，舊 binary 仍可解析（缺少的欄位回 None）；量測值只存在於本行程（不落盤，避免把別張顯卡的數字當成即時值）；探針 spawn 原本就在 `alphazero_report` 裡，選單不會多開行程；非 vulkan 建置回報 `burn/wgpu` 或 `burn/cpu`

<a id="d86"></a>
### D86 · 2026-12-20 · Add the **Engine Lab** page (`ui/qt_lab.py`

- **Topic**: UI, Themes & Clock
- **Decision**: Add the **Engine Lab** page (`ui/qt_lab.py`, opened from the menu's `Engine Lab` button) plus a `bench` op on `sba_debug serve`: the op runs real forwards on a fresh board's planes at the requested batch sizes and returns median end-to-end ms plus, for `profile_batch`, the per-dispatch GPU timestamp breakdown (`vkCmdWriteTimestamp`); the page draws the NATIVE STACK facts (device, conv path, BN fold / single command buffer / dispatch count, params + FLOPs from analytic formulas) and the MEASURED_ stats (forward b256 ms, achieved TFLOP/s, fresh 800-sim search ms, priors ms, per-batch strip, sims/s) with a two-column per-op bar breakdown and a `Run profile` button (auto-runs on first entry) / 新增 **Engine Lab** 頁面（`ui/qt_lab.py`，由選單的 `Engine Lab` 按鈕開啟）與 `sba_debug serve` 的 `bench` 指令：該指令以全新棋盤的 planes 在指定批次大小跑真實 forward，回傳端到端中位數毫秒，並對 `profile_batch` 回傳逐 dispatch 的 GPU 時間戳拆解（`vkCmdWriteTimestamp`）；頁面顯示 NATIVE STACK 事實（裝置、卷積路徑、BN 折疊／單一 command buffer／dispatch 數、解析公式算出的參數與 FLOPs）與實測數據（batch-256 前向 ms、實測 TFLOP/s、全新 800 sims 搜索 ms、priors ms、各批次列、sims/s），加上雙欄逐層長條圖與「重新量測」按鈕（首次進入自動量測）
- **Why**: after D85 the engine was named but still not visible as engineering: the per-op cost split, achieved fp16 throughput and dispatch count are the actual achievement. Measured RX 7900 XTX: batch-256 2.05–2.3 ms → 27–30 TFLOP/s end-to-end, 16 dispatches (10 backbone conv ≈ 91%), 800 sims ≈ 8–11 ms (~90–97k sims/s), priors ≈ 0.4–0.5 ms / D85 之後引擎只是有了名字，仍看不出工程含量：逐層成本拆解、實測 fp16 吞吐與 dispatch 數才是真本事。RX 7900 XTX 實測：batch-256 2.05–2.3 ms → 端到端 27–30 TFLOP/s，16 dispatches（10 層主幹 conv 約 91%），800 sims 約 8–11 ms（約 90–97k sims/s），priors 約 0.4–0.5 ms
- **Cost / Trade-offs**: FLOPs/params are analytic formulas pinned by tests (1,576,810 params, 240,145,040 FLOPs @ 128ch/5blk), not read from the weights; `bench` accepts only bounded batches (1..4096) and clamps iters to 1..50, repeats one fresh-board plane (random noise could overflow fp16); per-op timestamps are Vulkan-only — burn builds show an explanatory line instead; the page is Qt-only (TUI keeps the D85 engine note) / FLOPs/params 為測試釘住的解析公式（128ch/5blk：1,576,810 參數、240,145,040 FLOPs），非由權重讀取；`bench` 批次限制 1..4096、iters 夾在 1..50，輸入重複單一全新棋盤 plane（隨機雜訊可能使 fp16 溢位）；逐層時間戳僅 Vulkan 後端提供，burn 建置改顯示說明文字；頁面僅 Qt（TUI 維持 D85 的引擎註記）

<a id="d87"></a>
### D87 · 2026-12-20 · Add three analytic win-rate chart affordances

- **Topic**: UI, Themes & Clock
- **Decision**: Add three analytic win-rate chart affordances: a move-side band of ✕/○ glyphs under the x axis (odd steps X, even steps O, current step in the accent), turning-point value chips (`100%` / `0%`), and a max single-step swing badge (`chart_up`/`chart_down` halo on the leg + destination ring + card with the history row text and signed delta) / 為勝率圖新增三項分析輔助：X 軸下的 ✕／○ 走子方帶（奇步 X、偶步 O，目前步用強調色）、轉折點數值標籤（`100%`／`0%`），以及全場最大單步擺動標記（線段以 `chart_up`／`chart_down` 光暈、終點加圓環，卡片顯示歷史列文字與帶正負增量）
- **Why**: Reading who moved, the turn value and the biggest blunder/winning move required scanning the history text or hovering each point / 回看時要看歷史文字才知道誰走、轉折值與關鍵擺動也得逐點滑過
- **Cost / Trade-offs**: The side band reserves one text row (plot shrinks slightly), chips/cards avoid each other's rects, and max-swing only pairs consecutive steps / 走子方帶佔用一行字高使繪圖區略縮；標籤與卡片互相避讓；最大擺動僅計算相鄰步

<a id="d88"></a>
### D88 · 2026-12-20 · Add `[session] rewind_continue` (`replay` default

- **Topic**: UI, Themes & Clock
- **Decision**: Add `[session] rewind_continue` (`replay` default, `research`), a history-card Replay/Re-move toggle and a Settings → Interface combo; rewound AI turns replay the recorded move instead of searching, and clicking the recorded move continues the line without truncation (both Qt and TUI), while `research` keeps the old search-and-branch path / 新增 `[session] rewind_continue`（預設 `replay`、`research`）、歷史卡的「回放／重下」切換鈕與設定頁介面卡下拉選單；回退後的 AI 回合回放已記錄棋步，玩家點擊相同已記錄步亦續行不截斷（桌面與 TUI 一致），`research` 維持原本重搜並分支
- **Why**: Resuming after a rewind used to overwrite the recorded continuation with a fresh search, so reviewing a position destroyed the rest of the game record / 回退後續行會讓引擎重下並截斷已記錄後續，回看等同毀掉棋譜
- **Cost / Trade-offs**: Replay mode follows the normal timer delays (300 ms / CvC speed) and a different move always branches; the mode is a persisted config value / 回放模式依既有計時延遲（300 ms／CvC 速度）推進，走出不同步一律分支；模式為保存於 config.toml 的設定值

<a id="d89"></a>
### D89 · 2026-12-20 · Keep the win-rate chart in whole-curve fit mode for the rest of the session once a game e…

- **Topic**: UI, Themes & Clock
- **Decision**: Keep the win-rate chart in whole-curve fit mode for the rest of the session once a game ends (rewinding, branching and fresh moves refit the current curve), returning to the sliding window only on `new_game`, and make the 30-step sliding window follow `step_idx` while rewound / 對局結束後整段會話維持全圖收束檢視（回退、分支與新落子都改為重新貼合當前曲線），僅在 `new_game` 時回到滑動視窗；未壓縮的 30 步滑動視窗在回退時跟隨 `step_idx`
- **Why**: Rewinding after game over used `game.is_over()` as the fit gate, so the first back press expanded the axis back to 30 steps (or pinned the window to the end of the full history), leaving the reviewed step off the frame; the user wanted the whole-curve view kept / 結束後回退原以 `game.is_over()` 決定是否壓縮，第一次回退就把座標軸擴回 30 步（或把視窗釘在整段歷史尾端），被回看的步可能落在畫面外；使用者希望維持全圖檢視
- **Cost / Trade-offs**: The fit flag lives in page state until `new_game`; the sliding window is clamped to `[0, n_steps]` via `max(step_idx, 30) - 30` / 壓縮旗標保留於頁面狀態直到 `new_game`；滑動視窗以 `max(step_idx, 30) - 30` 鉗制於 `[0, n_steps]`

<a id="d90"></a>
### D90 · 2026-12-20 · Give the Qt game page the TUI shortcut set via `QShortcut` (`WidgetWithChildrenShortcut`)…

- **Topic**: UI, Themes & Clock
- **Decision**: Give the Qt game page the TUI shortcut set via `QShortcut` (`WidgetWithChildrenShortcut`) — `b` revert, `p` CvC pause/resume, `[`/`]` one-ply history, `1`-`9` flash the nth best move, the arrow keys / `WASD` move a painted signal-yellow board cursor, `Space` plays the cursor cell — with a rich-text legend under the chart and the cursor resetting to the next recorded move after a rewind / 以 `QShortcut`（`WidgetWithChildrenShortcut`）為 Qt 對局頁加入 TUI 快捷鍵組：`b` 回退、`p` 暫停／繼續 CvC、`[`／`]` 逐步前後翻歷史、`1`-`9` 標示第 n 個最佳步、方向鍵／`WASD` 移動畫在棋盤上的訊號黃游標、`Space` 在游標格落子；圖表下方常駐圖文圖例，回退後游標落在下一步已記錄棋步
- **Why**: Desktop play and review were mouse-only while the TUI allowed `b`, `[ ]`, `1-9` and keyboard placement; parity also makes revert→Space replay the recorded line, and arrows alone or vim `hjkl` were either taken by history or too obscure, so `WASD` + arrows drive the cursor and the legend makes the keys discoverable / 桌面版下棋與回看只能靠滑鼠，而 TUI 可用 `b`、`[ ]`、`1-9` 與鍵盤落子；同款快捷鍵也讓「回退→Space」直接回放已記錄棋步；方向鍵原本被歷史佔用、vim 的 `hjkl` 又太陰間，因此游標用「方向鍵＋`WASD`」，並用常駐圖例讓按鍵一眼可見
- **Cost / Trade-offs**: History lives only on `[`/`]`; page-scoped shortcuts take precedence over a focused button's Space/arrow keys; the cursor may stand on any grid cell (occupied included) and only playing a non-legal cell is refused / 歷史僅用 `[`／`]`；頁面範圍快捷鍵優先於聚焦按鈕的 Space／方向鍵；游標可停在任意格（含已佔用格），僅在落子時拒絕非法格

<a id="d91"></a>
### D91 · 2026-12-20 · Mask full drawn Ultimate micro-chunks (`macro[m] == "D"`) like won chunks

- **Topic**: UI, Themes & Clock
- **Decision**: Mask full drawn Ultimate micro-chunks (`macro[m] == "D"`) like won chunks: opaque grey plate (`win_fill_d`), clickable reveal, `macro_won_d` region tint, and a geometric hash / 3x3 grid badge (`#`: two vertical + two horizontal strokes) instead of a letter D, with the new tokens in DARK/IKB/LIGHT / 為終極井字棋和局小盤（`macro[m] == "D"`）加上與勝利盤相同的不透明灰色底板（`win_fill_d`）、點擊翻開、`macro_won_d` 區塊底色，以及幾何井字符號（`#`：雙直線＋雙橫線）徽記取代字母 D，三主題同步新增色票
- **Why**: A filled chunk without a winner had no state label and read like an unfinished board; the user asked for a grey mask and preferred a tic-tac-toe hash glyph over "D" / 下滿但無勝負的小盤沒有狀態標示、看起來像未下完；使用者要求灰色遮罩，並偏好井字符號而非字母 D
- **Cost / Trade-offs**: Draw masks share the win-mask fade/reveal path, so clicking shows the drawn cells; drawn chunks are the `"D"` entries in the duck-typed macro list / 和局遮罩共用勝利遮罩的淡入／翻開流程，點擊可看原始格；和局小盤即 duck-typed macro 清單中的 `"D"` 項

<a id="d92"></a>
### D92 · 2026-12-20 · Allow any number of sealed chunk masks (X/O wins and draws) to stay revealed at once

- **Topic**: UI, Themes & Clock
- **Decision**: Allow any number of sealed chunk masks (X/O wins and draws) to stay revealed at once: each click toggles its chunk independently, an always-visible `Reveal all` / `Mask all` button beside the WIN RATE label and the `R` key toggle every sealed chunk together, and opened masks persist across history stepping/replay — they clear only on a fresh branching move or `new_game` / 允許任意多個已封存小盤遮罩（X／O 勝利與和局）同時翻開：點擊各自獨立切換，WIN RATE 標籤旁的「翻開全部／遮罩全部」按鈕與 `R` 鍵一次開關全部，歷史跳轉與回放期間保持翻開，僅在真正分支落子或 `new_game` 時全部收起
- **Why**: A single reveal slot closed the previous chunk and history jumps reset it, so reviewing an ended game meant reopening chunks one at a time; the user asked for multi-open plus a quick close/open-all control / 舊版只有一個翻開位置，切一步就收起，回看終局要反覆點開小盤；使用者要求可多開，並加快速全開／全關
- **Cost / Trade-offs**: Per-chunk fade blends animate independently; `reveal_changed` keeps the button label in sync; stale revealed indices outside the current sealed set are ignored until that chunk is sealed again / 各小盤獨立淡入淡出；`reveal_changed` 同步按鈕文字；目前未封存小盤的殘留翻開索引會保留到再次封存後才生效

<a id="d93"></a>
### D93 · 2026-12-20 · Polish the Qt keyboard/review loop

- **Topic**: UI, Themes & Clock
- **Decision**: Polish the Qt keyboard/review loop: legal cursor cells draw a solid signal frame while refused cells (occupied / wrong or closed chunk) draw a dashed muted frame with a 1.6s accent status flash naming the refusal reason; `1`-`9` moves the cursor onto that best move and leaves a persistent corner-bracket highlight until the next position change (TUI `reason_move` parity); the key legend collapses to a button under the chart with `?` (or click) expanding the full panel; `Home`/`End` jump to first/latest step and `Esc` returns to the menu / 打磨 Qt 鍵盤與復盤流程：合法格游標為實線訊號框，不可落格（已佔用／錯誤或已封存小盤）為虛線灰框，`Space` 被拒時狀態列以主題強調色閃示原因 1.6 秒；`1`-`9` 把游標移到該最佳步並留下四角括號持久高亮直到局面變動（對齊 TUI `reason_move`）；圖表下圖例收合為按鈕，`?` 或點擊展開完整面板；`Home`／`End` 跳開局／最新步，`Esc` 回選單
- **Why**: A single yellow cursor style gave no feedback on why `Space` refused an occupied cell, the 900ms best-move flash faded before the player could press `Space`, the always-on legend wrapped to two lines at 1024px, and first/latest/menu had no keys / 游標單一黃框無法說明為何 `Space` 被拒，900ms 最佳步閃示在按 `Space` 前就消失，常駐圖例在 1024 寬換成兩行，且開局／最新／回選單沒有快捷鍵
- **Cost / Trade-offs**: Two cursor paint branches; persistent highlight lives on `BoardWidget` and clears in `set_game`; expanded legend may wrap to more lines; extra page-scoped `?`/`Shift+/`/`Esc`/`Home`/`End` shortcuts / 游標分兩種繪製分支；持久高亮存於 `BoardWidget` 並在 `set_game` 清除；展開的圖例可能多行；新增頁面範圍的 `?`／`Shift+/`／`Esc`／`Home`／`End` 快捷鍵

<a id="d94"></a>
### D94 · 2026-12-20 · Retire the Python search/self-play stack

- **Topic**: UI, Themes & Clock
- **Decision**: Retire the Python search/self-play stack: delete `alphazero.py`'s Python MCTS (`SearchNode`/`mcts_search`/`select_move`/`alphazero_move`/`policy_vector`), the `mp.Pool` self-play loop (`self_play_game`/`_train_multiprocess`) and the torch runtime fallback in `engines/ai.py` (`_az_module`/`load_az_model`), make `rustselfplay.resolve_engine` native-only, route the training eval gauge through the native runtime, and archive the four closed-out tools (`parity_search.py`, `bench_selfplay.py`, `freeze_encode_golden.py`, `freeze_wave_golden.py`) / 退役 Python 搜尋與自對弈堆疊：刪除 `alphazero.py` 的 Python MCTS（`SearchNode`／`mcts_search`／`select_move`／`alphazero_move`／`policy_vector`）、`mp.Pool` 自對弈迴圈（`self_play_game`／`_train_multiprocess`）與 `engines/ai.py` 的 torch 執行期回退（`_az_module`／`load_az_model`），`rustselfplay.resolve_engine` 改為僅原生，訓練 eval gauge 改走原生執行期，並歸檔四個已結案工具腳本（`parity_search.py`、`bench_selfplay.py`、`freeze_encode_golden.py`、`freeze_wave_golden.py`）
- **Why**: After D74/D79/D83 the Python inference fallback and Python self-play channel were dead weight beside the native runtime, and four acceptance/golden scripts referenced retired code paths; deleting them makes torch training-only and the runtime purely native / D74／D79／D83 之後，Python 推論後備與 Python 自對弈通道相對原生執行期已成死重，四個驗收／金樣本腳本也指向已退役路徑；刪除後 torch 僅供訓練、執行期純原生
- **Cost / Trade-offs**: Training (Stage 2 Ultimate) now requires `sba_selfplay` for self-play and `sba_debug` for the eval gauge; Normal 3×3 training is no longer offered; `alphazero.encode`/`AZNet`/`legal_mask_from_states` stay for training, and the frozen encode/wave goldens remain the parity anchors / 訓練（Stage 2 Ultimate）自對弈需 `sba_selfplay`、eval gauge 需 `sba_debug`；不再提供 Normal 3×3 訓練；`alphazero.encode`／`AZNet`／`legal_mask_from_states` 留作訓練，凍結的 encode／wave 金樣本續作對齊錨

<a id="d95"></a>
### D95 · 2026-12-20 · Reorganise Settings by what each option actually changes

- **Topic**: UI, Themes & Clock
- **Decision**: Reorganise Settings by what each option actually changes: `ENGINE FAMILIES` holds only the `c_mcts`/`c_minimax` master switches, `MCTS SEARCH` gains `c_rollout_pattern`, `symmetry` and `workers`, `MINIMAX PRO` gains `micro_tablebase` and `pro_time_ms`, `OPENING BOOK` stands alone, and a new `AI ASSISTANT` card holds `assistant_sims`; the `INTERFACE & PLAY` card moves the AlphaZero model line into `INFERENCE` (without repeating the engine), and the footer says switches are read live from the next move or analysis / 依選項實際影響的程式重新分區：`ENGINE FAMILIES` 只放 `c_mcts`／`c_minimax` 主開關；`c_rollout_pattern`、`symmetry`、`workers` 歸入 `MCTS SEARCH`；`micro_tablebase`、`pro_time_ms` 歸入 `MINIMAX PRO`；`OPENING BOOK` 獨立；新增 `AI ASSISTANT` 卡放 `assistant_sims`；`INTERFACE & PLAY` 把 AlphaZero 模型列移到 `INFERENCE`（不再重複引擎），頁尾改為開關即時讀取、下一步落子或分析生效
- **Why**: The old `C ENGINE BACKENDS` / `SEARCH AIDS` / `MINIMAX PRUNING` decks mixed engine-family master switches with rollout, tablebase, threading and assistant-analysis knobs, the model line sat under `INTERFACE`, and the old "next game" footer misstated when switches apply / 舊分區把引擎家族主開關與 rollout、殘局表、執行緒、助手分析混在一起，模型列放在 `INTERFACE` 下，舊「下一局生效」頁尾也不符合實際
- **Cost / Trade-offs**: No behaviour change — same `config.toml` keys, only grouping/labels/current notes; compact switch labels keep the scroll panel within its viewport without horizontal scrolling / 不改行為——`config.toml` 鍵值不變，只調整分區／標籤與說明；標籤精簡後捲動面板不再需要橫向捲動

<a id="d96"></a>
### D96 · 2026-12-20 · Remove the `c_mcts` and `c_minimax` switches from Settings

- **Topic**: UI, Themes & Clock
- **Decision**: Remove the `c_mcts` and `c_minimax` switches from Settings, `config._CFG_DEFAULTS`, `config.toml` and engine dispatch: the native C engine is the only backend, so the two family toggles only turned a missing-engine `RuntimeError` on at will / 從設定頁、`config._CFG_DEFAULTS`、`config.toml` 與引擎分派移除 `c_mcts`／`c_minimax` 開關：原生 C 引擎是唯一後端，這兩個家族開關只會把「缺引擎錯誤」變成可手動開啟
- **Why**: Keeping the switches implied a second backend or an offline mode that no longer exists; disabling a family surfaced as a runtime error with no useful purpose / 保留開關暗示還有不存在的第二後端或離線模式；關閉家族只會製造沒有意義的執行期錯誤
- **Cost / Trade-offs**: Old config files may still contain the keys — they are ignored; a missing engine DLL still raises the same `RuntimeError` / 舊設定檔仍可能有這兩個鍵——會被忽略；缺少引擎 DLL 仍會拋出一樣的 `RuntimeError`

<a id="d97"></a>
### D97 · 2026-12-21 · Move the classic engine into a Rust cdylib (`src/sba-engine`

- **Topic**: Engines & Search
- **Decision**: Move the classic engine into a Rust cdylib (`src/sba-engine`, `bin/sba_engine.dll`/`.so`): it links the C search kernels (`src/engines/*.c` via build.rs) and owns the move dispatch, tree-reuse cache, Basic heuristic, opening books, the 3x3 tablebase and position analysis; `engines/native.py` replaces the ctypes bridge `cengine.py` with one JSON-in/JSON-out entry point (`sba_engine_request`), and the Python `analysis/` package (`books.py`/`tablebase.py`/`analysis.py`) is deleted / 把傳統引擎搬進 Rust 動態庫（`src/sba-engine`、`bin/sba_engine.dll`/`.so`）：靜態連結 C 搜尋內核（build.rs 編譯 `src/engines/*.c`），並持有落子分派、樹重用快取、Basic 啟發式、開局書、3×3 殘局表與局面分析；`engines/native.py` 以單一 JSON 進出入口（`sba_engine_request`）取代 ctypes 橋 `cengine.py`，Python 的 `analysis/` 套件（`books.py`／`tablebase.py`／`analysis.py`）刪除
- **Why**: The hand-written ctypes mirror duplicated every struct and arity of `sba_ultt.h` and drifted silently (a dropped `c_int32` broke Flat MCTS at runtime with a green suite); one JSON entry point makes the wire contract checkable (a Rust `ready_banner`-style pin plus the `test_abi_contract.py` header↔capi.rs layout guard) and puts search/tree-reuse/tables in one place / 手寫 ctypes 鏡像把 `sba_ultt.h` 的每個結構體與參數數都抄了一遍且會無聲漂移（少一個 `c_int32` 就讓 Flat MCTS 執行期崩潰而測試仍綠）；單一 JSON 入口讓線路契約可釘住（Rust 側 `ready_banner` 式釘子 + `test_abi_contract.py` 的 header↔capi.rs 佈局守衛），搜尋／樹重用／殘局表也只有一個家
- **Cost / Trade-offs**: The wire is text (JSON), so each request pays a serialize/parse pass — negligible next to any search, but it is not free; `data/tt_normal.bin` is now written by the Rust solve and only read back for verification; Basic and the Normal Solver also require `sba_engine` (only Random stays pure Python) / 以文字（JSON）為線路，每次請求多一趟序列化／解析——相對搜尋可忽略但並非零成本；`data/tt_normal.bin` 改由 Rust 求解寫出、僅供核對讀回；Basic 與 Normal Solver 也需 `sba_engine`（只剩 Random 為純 Python）

<a id="d98"></a>
### D98 · 2026-12-21 · Replace the classic-engine node board (`cells[81]` + `macro[9]`) with the packed 42-byte…

- **Topic**: Engines & Search
- **Decision**: Replace the classic-engine node board (`cells[81]` + `macro[9]`) with the packed 42-byte `SbaBB` bitboard (`sba_bb_common.h`) consumed directly by the rollout/MCTS/RAVE/Minimax kernels and the tree-reuse walk, add a native `sba_train.rs` training loop (batched D4 augmentation + atomic `safetensors` writes), persist the Vulkan pipeline cache, and switch release links to ThinLTO with a `dev-opt` iteration profile (`795fe14`) / 將傳統引擎節點盤面（`cells[81]` + `macro[9]`）換成 rollout/MCTS/RAVE/Minimax 內核與樹重用直接共用的 42 位元組 `SbaBB` 位棋盤（`sba_bb_common.h`），新增原生 `sba_train.rs` 訓練迴圈（批量 D4 增強 + 原子寫 `safetensors`）、持久化 Vulkan 管線快取，發行連結改 ThinLTO 並加 `dev-opt` 迭代 profile（`795fe14`）
- **Why**: Every playout paid a board-to-local conversion and each node carried 360 B of cell payload; measured fresh-board single-thread medians on the dev box: MCTS 800 sims 0.63 ms, 3200 sims 2.45 ms, RAVE/GRAVE 800 sims ≈ 0.9 ms / 每次展開都要盤面轉換、每個節點帶 360 位元組格點負載；本機全新盤單執行緒中位實測：MCTS 800 sims 0.63 ms、3200 sims 2.45 ms、RAVE/GRAVE 800 sims 約 0.9 ms
- **Cost / Trade-offs**: The two tree-reuse hunks were hand-ported to the bitboard walk semantics and every search family now shares one packed board header (layout changes touch all kernels); wall-clock deltas vs `v1.1.0` binaries not re-measured head-to-head / 兩處樹重用 hunk 需手工移植到位板走法語意、全部搜尋家族共用同一位棋盤標頭（改配置牽動所有內核）；未與 `v1.1.0` 二進位做同題對拍量測

<a id="d99"></a>
### D99 · 2026-12-21 · Split Vulkan `direct_io` into independent `direct_in` (ReBAR direct host writes) and `dir…

- **Topic**: AlphaZero & Vulkan
- **Decision**: Split Vulkan `direct_io` into independent `direct_in` (ReBAR direct host writes) and `direct_out` (requires `HOST_CACHED`, otherwise cached staging DMA readback) (`dba7924`) / 將 Vulkan 的 `direct_io` 拆成獨立的 `direct_in`（ReBAR 直接主機寫入）與 `direct_out`（嚴格要求 `HOST_CACHED`，否則走快取 staging DMA 回讀）（`dba7924`）
- **Why**: Uncached BAR reads stall CPU readback on ReBAR GPUs while host writes to `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` remain fast / ReBAR 裝置上未快取的 BAR 讀取會拖慢 CPU 回讀，但主機直寫 `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` 依然高速
- **Cost / Trade-offs**: Adds a 4-way memory-barrier matrix (`direct_in` × `direct_out`) in `vulkan.rs` / `vulkan.rs` 需維護 `direct_in` × `direct_out` 四種組合的記憶體屏障配對

<a id="d100"></a>
### D100 · 2026-12-21 · Add root parallelization to MCTS+RAVE/GRAVE and AI Assistant analysis in `sba-engine`

- **Topic**: Engines & Search
- **Decision**: Add root parallelization to MCTS+RAVE/GRAVE and AI Assistant analysis in `sba-engine`, with `workers = 0` auto-detecting available CPU cores (`73c260f`) / 在 `sba-engine` 中為 MCTS+RAVE／GRAVE 與 AI 助手局面分析加入根並行，並支援 `workers = 0` 自動偵測 CPU 核心數（`73c260f`）
- **Why**: RAVE/GRAVE and assistant analysis were still single-threaded after D97, leaving multi-core headroom unused / D97 後 RAVE／GRAVE 與助手分析仍為單執行緒，未利用多核心算力
- **Cost / Trade-offs**: Merged root stats require a minimum-visit filter (`pick_merged_move`) to prevent low-visit outlier win rates from overriding heavily explored moves / 合併根統計須透過 `pick_merged_move` 的最低訪問量過濾，避免低訪問極端勝率蓋過主線

<a id="d101"></a>
### D101 · 2026-12-21 · Upgrade Minimax Pro/Ultimate with live-line evaluation

- **Topic**: Engines & Search
- **Decision**: Upgrade Minimax Pro/Ultimate with live-line evaluation, PVS + history heuristic, and a compact 40-byte transposition-table entry (`ProEntry`, 195-bit full-state collision-free key) (`2b8102e`) / 升級 Minimax Pro／Ultimate：加入活線評估、PVS + 歷史啟發與緊湊的 40 位元組置換表條目（`ProEntry`，195-bit 無碰撞全盤面鍵）（`2b8102e`）
- **Why**: Tighter move ordering and a smaller cache-friendly TT entry increase effective search depth within the same `pro_time_ms` budget / 更佳的著法排序與快取友善的置換表結構可在相同 `pro_time_ms` 預算內加深有效搜尋深度
- **Cost / Trade-offs**: `ProEntry.score` is stored as `float` instead of `double` (part of the 40-byte entry); PVS null-window probes scale epsilon dynamically as `fmax(1e-3, |alpha| * 1e-5)` (`c0d63b0`) / `ProEntry.score` 以 `float` 取代 `double`（40 位元組條目的一部分）；PVS 零窗口探測改採動態 `fmax(1e-3, |alpha| * 1e-5)`（`c0d63b0`）

<a id="d102"></a>
### D102 · 2026-12-21 · Add First Play Urgency (FPU) reduction to PUCT unvisited child selection in `sba-core`

- **Topic**: Engines & Search
- **Decision**: Add First Play Urgency (FPU) reduction to PUCT unvisited child selection in `sba-core`, keeping the legacy `f32::INFINITY` scan behind `SBA_PUCT_LEGACY_FPU=1` (`20b40db`) / 在 `sba-core` 的 PUCT 未訪問子節點選擇加入 FPU 衰減，並以 `SBA_PUCT_LEGACY_FPU=1` 保留舊版 `f32::INFINITY` 掃描（`20b40db`）
- **Why**: Evaluating unvisited children below the parent's real Q-value focuses playouts on high-prior moves instead of wasting budget on low-prior branches / 將未訪問節點初始值設於父節點真實 Q 值之下，可集中預算於高先驗著法而非低先驗分支
- **Cost / Trade-offs**: `SearchCache::prepare` must match `fpu_reduction` to prevent cross-mode tree reuse; frozen wave goldens explicitly pin `SBA_PUCT_LEGACY_FPU=1` / `SearchCache::prepare` 須比對 `fpu_reduction` 避免跨模式誤用快取樹；凍結的 wave 金樣本明確固定 `SBA_PUCT_LEGACY_FPU=1`

<a id="d103"></a>
### D103 · 2026-12-22 · Add the native Rust terminal UI crate (`src/sba-tui`

- **Topic**: UI, Themes & Clock
- **Decision**: Add the native Rust terminal UI crate (`src/sba-tui`, `ratatui` + `crossterm`) calling `sba-engine` in-process and `sba_debug serve` for AlphaZero, with Textual-parity menu/HUD/4-card sidebar/clickable board and automatic Unicode/ASCII border fallback (`88cbdd8`, `0a6cb2b`, `3b4c7b1`) / 新增原生 Rust 終端機介面 crate（`src/sba-tui`，`ratatui` + `crossterm`），進程內直呼 `sba-engine` 並透過 `sba_debug serve` 呼叫 AlphaZero，具備與 Textual 對齊的選單／HUD／四卡側欄／可點擊棋盤與自動 Unicode／ASCII 框線切換（`88cbdd8`、`0a6cb2b`、`3b4c7b1`）
- **Why**: Removes Python/Textual startup overhead for terminal play and delivers a single native binary sharing `config.toml` and `sba-engine` directly / 消除終端對弈的 Python／Textual 啟動開銷，提供單一原生執行檔並直接共用 `config.toml` 與 `sba-engine`
- **Cost / Trade-offs**: Adds a third UI surface alongside `qtui.py` and `tui.py` and a new `clippy-tui` gate in `dev.py` / 在 `qtui.py` 與 `tui.py` 之外新增第三個前端，並於 `dev.py` 加入 `clippy-tui` 閘門

<a id="d104"></a>
### D104 · 2026-12-23 · Add four research engines as standalone C kernels on the shared arena/JSON contract — MCT…

- **Topic**: Engines & Search
- **Decision**: Add four research engines as standalone C kernels on the shared arena/JSON contract — MCTS+Hybrid (`sba_hybrid.c`: GRAVE + implicit minimax + MCTS-Solver), MCTS+MCPS (`sba_mcps.c`: Q/AMAF/permutation three-way weighting), UBFM and Descent (`sba_ubfm.c`: best-first negamax over `sba_eval_ultt_bb`) — gated behind `[engine].experimental_engines` (default false) / 以獨立 C 內核在共用 arena／JSON 契約上新增四個研究型引擎——MCTS+Hybrid（`sba_hybrid.c`：GRAVE＋隱式 Minimax＋MCTS-Solver）、MCTS+MCPS（`sba_mcps.c`：Q／AMAF／置換三路加權）、UBFM 與 Descent（`sba_ubfm.c`：以 `sba_eval_ultt_bb` 做最佳優先 negamax）——藏於 `[engine].experimental_engines`（預設 false）之後
- **Why**: Standard menus stay at the eight proven engines while the literature baselines become runnable side by side for A/B evidence / 標準選單維持八個成熟引擎，同時讓文獻基線引擎並排可跑以供 A/B 證據
- **Cost / Trade-offs**: Three extra C kernels (8 C sources total) to compile and gate, plus tree-reuse copies of the arena walk per engine / 多三個 C 內核（共 8 個 C 來源）要編譯與設閘，且每具引擎各有一份 arena 樹重用走法

<a id="d105"></a>
### D105 · 2026-12-25 · Retire the Python Textual TUI (`src/ui/tui.py`

- **Topic**: UI, Themes & Clock
- **Decision**: Retire the Python Textual TUI (`src/ui/tui.py`, `src/ui/tui_tools.py`, `textual` dependency, `--bench-tui`/`--train-tui`) and route `python sba.py --tui` to the upgraded native Rust `sba_tui` binary; upgrade `--bench` CLI with a live Rich progress bar / 退役 Python Textual TUI（移除 `tui.py`、`tui_tools.py`、`textual` 依賴與 `--bench-tui`/`--train-tui`），將 `python sba.py --tui` 導向升級版原生 Rust `sba_tui`，並為 `--bench` CLI 加入 Rich 即時進度條
- **Why**: Maintaining two separate TUI implementations caused constant feature drift and kept `textual` in `requirements.txt`; `sba_tui` now covers full mouse/keyboard controls, live Endfield/IKB themes, B1–B9 badges, sparklines, `?` help, `N` native-layer modal, and shared `logs/sba.jsonl` with zero Python overhead / 同時維護兩套 TUI 造成持續漂移並讓 `requirements.txt` 綁定 `textual`；原生 `sba_tui` 已具備完整鍵鼠、雙主題、小盤標號、勝率走勢、快捷鍵/原生層彈窗與共用 JSONL 日誌且零 Python 啟動開銷
- **Cost / Trade-offs**: Source checkouts need `sba_tui` built (`python src/tools/build.py` or `cargo build --release -p sba-tui`) before running `--tui`; release zips bundle `bin/sba_tui[.exe]` automatically / 從原始碼執行 `--tui` 需先建置 `sba_tui`；發行包已自動內附 `bin/sba_tui[.exe]`

<a id="d106"></a>
### D106 · 2026-12-25 · Make `burn` and `wgpu` optional in `sba-core` with `default = ["vulkan"]`

- **Topic**: AlphaZero & Vulkan
- **Decision**: Make `burn` and `wgpu` optional in `sba-core` with `default = ["vulkan"]`, keeping `--features cpu`, `--features wgpu`, and `--features train` opt-in; add `wave32` CoopMat shader variant for NVIDIA/Intel/Apple GPUs alongside AMD `wave64` / 將 `sba-core` 的 `burn` 與 `wgpu` 改為選用 feature，預設僅啟用純原生 Vulkan（`default = ["vulkan"]`），並新增支援 NVIDIA/Intel/Apple 的 `wave32` CoopMat 著色器變體
- **Why**: Default builds no longer pull ~150 `burn`/`cubecl`/`wgpu`/`naga` crates, cutting cold Windows release cross-compile of `sba-core` to ~19 s while achieving 1.66 ms batch-256 on RX 7900 XTX (`wave64`, 22.7× vs wgpu) and 0.182 ms `N=1` / 1.72 ms min `N=256` on NVIDIA L4 (`wave32`, 13.3× vs PyTorch CUDA FP16 at `N=1`) / 預設建置不再拉入約 150 個 `burn`/`wgpu` crate，Windows 冷交叉編譯縮至約 19 秒；RX 7900 XTX 達 1.66 ms（對 wgpu 22.7×），NVIDIA L4 `wave32` 達 `N=1` 0.182 ms（對 PyTorch CUDA FP16 13.3×）
- **Cost / Trade-offs**: GPU-less CI and hosts must pass `--no-default-features --features cpu` (unchanged); `sba_train` requires `--features "wgpu,train"` or `--features "cpu,train"` / 無 GPU 環境與 CI 維持傳入 `--no-default-features --features cpu`；`sba_train` 需顯式開啟對應 burn 後端 feature

<a id="d107"></a>
### D107 · 2026-12-26 · Add zero-dependency CPU SIMD backend with L2-fused Winograd `F(2×2, 3×3)` and switch Linux CI to `--features simd`

- **Topic**: AlphaZero & Vulkan
- **Decision**: Add `src/sba-core/src/cpu_simd.rs` (`--features simd`) with runtime ISA dispatch (`AVX-512F` / `AVX2+FMA` / `NEON` / scalar), a per-worker `WorkerGate` thread pool, and L2-resident per-thread fused Winograd `F(2×2, 3×3)` (`WINO_TILE_BATCH = 48`, Stage-1 direct `[16, tile_groups, c_in, MR]` packing, L1d-locked `p`-outer/`tg`-inner GEMM, MR-aligned thread splitting); switch Linux CI `sba-core` tests/builds from `burn/cpu` to `--features simd` (`e68ac64`, `5b5be2c`, `d936cce`, `c51ac05`) / 新增零依賴原生 CPU SIMD 推論後端 `cpu_simd.rs`（`--features simd`），支援執行期 ISA 分派與 L2 融合 Winograd `F(2×2, 3×3)`，並將 Linux CI 的 `sba-core` 測試與建置由 `burn/cpu` 切換為 `--features simd`
- **Why**: GPU-less hosts and CI previously had to compile ~150 `burn`/`ndarray` crates for CPU inference; the native SIMD Winograd kernel reaches `21.10 ms min / 21.79 ms avg` at batch-256 (~2.82 TFLOPS FP32) and `0.43 ms min` at batch-1 on Ryzen 9 9950X with `1.94e-7` policy / `1.04e-6` value parity vs direct `im2col`, while cutting CI compile time dramatically / 無 GPU 主機與 CI 過去須編譯約 150 個 `burn`/`ndarray` crate；原生 SIMD Winograd 於 Ryzen 9 9950X 達 batch-256 `21.10 ms min`（約 2.82 TFLOPS FP32）、batch-1 `0.43 ms min`，與直接卷積誤差僅 `1.94e-7`／`1.04e-6`，同時大幅縮短 CI 編譯時間
- **Cost / Trade-offs**: Backend selection (`vulkan` vs `simd`) remains compile-time (`#[cfg]`) rather than runtime auto-fallback; `unsafe` SIMD intrinsics are guarded by runtime feature checks and all-ISA parity unit tests / `vulkan` 與 `simd` 仍為編譯期切換（非執行期自動降級）；`unsafe` SIMD 指令由執行期 ISA 偵測與全 ISA 對齊測試把關

<a id="d108"></a>
### D108 · 2026-12-26 · Frameless Qt desktop shell, context-aware numeric controls, TUI Settings tab & Qt test teardown hardening

- **Topic**: UI, Themes & Clock
- **Decision**: Convert Qt `MainWindow` to a frameless shell with a custom theme-aware `TitleBar` (8-edge resize, cached hover cursor, 1-click `availableGeometry()` maximize/restore) and redrawn 512×512 icon; add range-clamped `QSpinBox` / TUI `0–9` direct numeric entry, unified MCTS `200–30000` & Minimax depth `2–12` ranges, context-aware slider visibility by active engine/board, a TUI `[ Play ] / [ Settings ]` tab backed by `config.toml`, CvC `-/+` speed & `F1/H/F10` fallback keys, and autouse Qt widget leak cleanup + `ui` pytest marker (`47bec10`–`2ed5abc`) / 將 Qt 改為無邊框自繪 `TitleBar`（八向縮放、快取游標、單擊最大化還原）與重繪圖示；雙前端新增手動數字輸入、統一滑桿上下限並依引擎／棋盤動態顯隱、TUI 新增對接 `config.toml` 的 Settings 分頁與備用快捷鍵，並強化 Qt 測試自動清理與 `ui` marker
- **Why**: Native Windows titlebars clashed with Endfield/IKB themes, sliders couldn't enter exact sims, TUI lacked config editing, `conhost.exe` intercepted `?`/`Q`, and leaked Qt widgets inflated `pytest` from 73s to 116s / 原生標題列與主題割裂、滑桿難精確調檔、TUI 缺設定頁、`conhost.exe` 攔截 `?`/`Q`，且未關 Qt 視窗拖慢完整測試 37%
- **Cost / Trade-offs**: Custom frameless resize/maximize logic must be maintained on Windows (`WindowFullScreen` workaround); `README*.md` documents `conhost.exe` limitations in favor of Windows Terminal / 須維護 Windows 無邊框縮放與最大化邏輯，並在 README 提醒避免使用舊版 `conhost.exe`

<a id="d109"></a>
### D109 · 2026-12-27 · Adaptive AlphaZero wave size, `VL=1.0`, terminal-revisit flush, visited-only fallback & C MCTS D4 inverse-permutation fix

- **Topic**: Engines & Search
- **Decision**: (1) Decouple per-tree AlphaZero wave width (`adaptive_wave_size(sims)`: `16/32/64/128`) from cross-game GPU batch coalescing (`256` in `worker.rs`, `--wave-size` override in `sba_selfplay`); (2) lower `VIRTUAL_LOSS` from `2.0` to `1.0` and flush pending NN leaves before revisiting a terminal in the same wave; (3) restrict `best_move_from_children` fallback to visited children (`visits > 0`), falling back to highest `prior` only if all children are unvisited; (4) fix `p[aactive] == bactive` in `sba_bb_pos_equivalent` / `sba_pos_equivalent` (`3d5d8fd`) / （1）將單樹自適應 wave（`16/32/64/128`）與多局 GPU 併批（`256`）解耦；（2）將 `VIRTUAL_LOSS` 由 `2.0` 降至 `1.0`，並在同批重訪終局前先 flush 待推論 batch；（3）`best_move_from_children` 降級改為僅選已訪問子節點，全零訪問才回退最高 `prior`；（4）修正 C MCTS 的 D4 `active` 置換方向
- **Why**: Fixed `batch_size = 256` over-dispersed visits (80-sim empty-board self-play visited 79 moves once each); `VL = 2.0` pushed in-flight Q to `-2.0 < -1.0` so known losing terminals drained budget and poisoned policy targets (tactical losing-move share `26.41%` / `17/100` → `5.24%` / `1/100`); unvisited `Q = 0.0` fallback picked zero-visit moves when all visited Q were negative; inverted `p[bactive]` missed 90°/270° D4 equivalences, keeping 21 instead of 15 empty-board classes / 固定 256 導致訪問過度分散；`VL = 2.0` 令在途估值跌破已知敗局 `-1.0` 而反覆刷敗著並污染訓練標籤；零訪問 `Q = 0` 回退會在全負分時挑中未搜棋步；`p[bactive]` 方向相反導致空盤保留 21 而非 15 個 D4 等價類
- **Cost / Trade-offs**: Frozen `tests/test_wave_golden.py` keeps legacy `VL = 2.0` + unvisited `f32::INFINITY` semantics behind `SBA_PUCT_LEGACY_FPU=1` so the historical Python parity anchor stays green / 凍結的 `test_wave_golden.py` 透過 `SBA_PUCT_LEGACY_FPU=1` 保留舊版語意以維持歷史對齊錨

<a id="d110"></a>
### D110 · 2026-12-27 · Vulkan `VulkanMemoryModel` compliance, native subgroup built-ins, per-GPU autotuning & 16×16×16 CoopMat Dual Head

- **Topic**: AlphaZero & Vulkan
- **Decision**: (1) Query and enable `VK_KHR_vulkan_memory_model` + `VkPhysicalDeviceVulkanMemoryModelFeatures` in `detect_coopmat`/`vkCreateDevice` with FP32 fallback; (2) replace `tid >> 6` / `tid & 63` in `conv3x3_c128_coop.comp` with native `gl_SubgroupID` / `gl_SubgroupInvocationID` (+ `VK_EXT_subgroup_size_control` `REQUIRE_FULL_SUBGROUPS` when supported); (3) replace hardcoded `COOP_MIN_BATCH = 8` with first-launch autotuning over `[1, 8, 12, 16, 32, 64]` across `{SplitK, FastSmall, FastLarge, CoopMat}` cached per GPU/driver (`SBA_VK_NO_AUTOTUNE=1` skips); (4) rewrite `head_dual_c128_f16.comp` using 16×16×16 CoopMat (`wave64` + `wave32` SPIR-V) (`3d5d8fd`) / （1）補齊 `VK_KHR_vulkan_memory_model` 與 `VkPhysicalDeviceVulkanMemoryModelFeatures` 偵測／啟用／降級；（2）CoopMat 著色器改用原生 `gl_SubgroupID`／`gl_SubgroupInvocationID` 與完整 subgroup 控制；（3）以依顯卡／驅動快取的首次啟動 Autotuning 取代寫死的 `COOP_MIN_BATCH = 8`；（4）以 16×16×16 CoopMat 重寫雙頭 1×1 卷積（含 `wave64`/`wave32`）
- **Why**: CoopMat SPIR-V declared `OpCapability VulkanMemoryModel` without enabling the device feature, `LocalInvocationIndex` → subgroup mapping is not guaranteed by spec, Split-K beat CoopMat by ~19% at batch 9 on RX 7900 XTX, and Dual Head took 12.7% (`0.182 ms`) of batch-256 GPU time; after optimization Dual Head dropped **18.2×** (`0.182 ms → 0.010 ms`, 0.8%) and batch-256 end-to-end latency fell from `1.541 ms` to **`1.38 ms min / 1.44 ms median`** (2.84× vs FP32, `policy_prob_max = 1.015e-04`, `value_max = 6.182e-04`) / CoopMat SPIR-V 宣告了 `VulkanMemoryModel` 卻未啟用裝置功能、規格不保證 `tid` 與 subgroup 對應、RX 7900 XTX 在 batch 9 的 Split-K 較快、雙頭占 GPU 時間 12.7%；優化後雙頭由 `0.182 ms` 降至 `0.010 ms`（快 18.2×），batch-256 降至 `1.38 ms min / 1.44 ms median`（對 FP32 2.84×）
- **Cost / Trade-offs**: First launch on a new GPU/driver pays ~40 ms once to benchmark and cache the 6-bucket dispatch table; `head_dual_c128_f16_w32.spv` adds 8 KiB to the embedded binary / 新顯卡／驅動首次啟動多花約 40 ms 量測並快取 6 檔分派表；`head_dual_c128_f16_w32.spv` 增加 8 KiB 內嵌體積

<a id="d111"></a>
### D111 · 2026-12-27 · Add Vulkan Winograd `F(2×2, 3×3)` + 16-plane Cooperative Matrix backend

- **Topic**: AlphaZero & Vulkan
- **Decision**: Add three FP16 Vulkan compute shaders (`wino_in_c128_f16`, `wino_gemm_c128_coop` for `wave64`/`wave32`, `wino_out_c128_f16` with fused bias/residual/ReLU) implementing Winograd `F(2×2, 3×3)` over 25 tiles/board (`K_STEPS = 4` vs 36 for direct 3×3) as `TowerPath::WinogradCoop`, integrated into the per-GPU/driver autotuner (`sba_vk_autotune_v2`, with `SBA_VK_WINOGRAD=1` / `SBA_VK_NO_WINOGRAD=1` overrides) / 新增三支 FP16 Vulkan 計算著色器（`wino_in_c128_f16`、`wino_gemm_c128_coop` 雙 wave 變體、`wino_out_c128_f16` 融合 bias/residual/ReLU），將 Winograd `F(2×2, 3×3)` 16 平面批次 CoopMat GEMM 納入逐顯卡 Autotuner（`sba_vk_autotune_v2`）
- **Why**: Direct 3×3 CoopMat walked 36 serial K-blocks per residual conv (`0.127 ms`/layer); Winograd cuts the K-chain 9× to 4 blocks of 32 with linear coalesced loads, lowering per-conv GPU time to `0.100 ms` (-21.5%) and RX 7900 XTX batch-256 latency from `1.37 ms` to **`1.12 ms` min** (3.35× vs FP32, 31.6× vs `burn/wgpu`) with `256/256` top-1 move parity (`policy_max = 1.757e-04`, `value_max = 8.609e-04`) / 直接 3×3 CoopMat 每層須串行走 36 段 K（`0.127 ms`/層）；Winograd 將 K 鏈縮短 9 倍至 4 段並改為連續合併載入，單層降至 `0.100 ms`（-21.5%），RX 7900 XTX batch-256 降至 `1.12 ms min`（對 FP32 3.35×、對 wgpu 31.6×），且與 FP32 達 `256/256` top-1 完全一致
- **Cost / Trade-offs**: Allocates two extra FP16 scratch buffers (`wino_v`, `wino_m`: `[16][capacity*25][128]` f16) and stores pre-transformed `U` weights in `weights_f16_buf`; autotune automatically falls back to `CoopMat` or `SplitK` if another GPU prefers direct conv at a given batch bucket / 額外配置兩塊 FP16 暫存緩衝（`wino_v`／`wino_m`）與預變換權重 `U`；若他牌 GPU 在特定批次偏好直接卷積，Autotuner 會自動回退 `CoopMat` 或 `SplitK`

<a id="d112"></a>
### D112 · 2026-12-27 · Train post-fix Stage-2 `az_ultimate_v3` (+10k games @ 1600 sims) and promote to default model

- **Topic**: AlphaZero & Vulkan
- **Decision**: Train `az_ultimate_v3.safetensors` (SHA-256 `1cba3342…`) for 10,000 Stage-2 self-play games (`sims = 1600`, `terminal` value target, `kl` policy loss, `replay_cap = 100k`, `lr = 1e-4`, `temp_moves = 16`, `workers = 16`, `round_games = 64`) resuming from `v2c` on Colab NVIDIA L4 (`110.4 min`) using the D109–D111 search/Vulkan fixes, and promote `v3` to the default `models/az_ultimate.safetensors` / 以 D109–D111 修復後的新引擎於 Colab NVIDIA L4 接續 `v2c` 續訓 10,000 局（`110.4 分鐘`）產出 `az_ultimate_v3.safetensors`（SHA-256 `1cba3342…`），並升級為預設模型 `models/az_ultimate.safetensors`
- **Why**: Eliminating `VL = 2.0` losing-terminal policy poisoning and `wave = 256` target over-dispersion produced sharper, cleaner self-play targets (`loss_v` fell from `0.63–0.64` in `v2c` to `0.389` at game 10,000; in-training 800v800 eval jumped from `75.0%` to `98.8%` `39W/1D/0L`). In paired-opening benchmarks (`open = 2, seed = 2026`), `v3` beat `v2c` head-to-head on the identical engine at **67.00% ± 6.52%** (`104W/60D/36L`, `n = 200`, **+123.0 Elo**, $>5\sigma$), went undefeated vs Heuristic C MCTS@800 (**98.50%**, `97W/3D/0L`, `n = 100`), scored **96.50%** vs Heuristic MCTS@1600 (`n = 100`), and reached **89.00%** vs MCTS+GRAVE@1600 (`85W/8D/7L`, `n = 100`, +135 Elo over `v2c`) / 消除 `VL = 2.0` 終局標籤污染與 `wave = 256` 過度分散後，自對弈目標顯著更銳利乾淨（`loss_v` 由 `0.63–0.64` 降至 `0.389`，訓練中 800v800 評估由 `75.0%` 升至 `98.8%` `39W/1D/0L`）。配對開局對戰中，`v3` 在同引擎下以 **67.00% ± 6.52%**（`104W/60D/36L`、`n = 200`、**+123.0 Elo**）擊敗 `v2c`，對 Heuristic MCTS@800 百戰不敗（**98.50%**），對 MCTS+GRAVE@1600 升至 **89.00%**（較 `v2c` 提升 10.2 個百分點）
- **Cost / Trade-offs**: `models/az_ultimate_v2c.safetensors` is retained locally for regression comparisons; GitHub Release upload is deferred until arXiv DOI is finalized / 本機保留 `az_ultimate_v2c.safetensors` 作為回歸對照；GitHub Release 上傳待 arXiv DOI 確認後一併處理

<a id="d113"></a>
### D113 · 2026-12-28 · Relicense authored docs, technical reports, tutorials & UI SVGs from `CC BY-NC 4.0` to `CC BY 4.0`

- **Topic**: Build, CI & Docs
- **Decision**: Replace `LICENSE.docs` with the unmodified **Creative Commons Attribution 4.0 International (`CC BY 4.0`, SPDX `CC-BY-4.0`)** legalcode and update `NOTICE`, `README*.md`, `CONTRIBUTING.md`, PR template, HTML/LaTeX technical reports, CSS stylesheets, tutorials, and `static/backgrounds/*.svg` accordingly (superseding the `CC BY-NC 4.0` clause of D70; code stays `GPL-3.0-or-later`, model weights stay `Apache-2.0`) / 將 `LICENSE.docs` 替換為原始 **CC BY 4.0（SPDX `CC-BY-4.0`）** 條款全文，並同步更新 `NOTICE`、`README*.md`、`CONTRIBUTING.md`、PR 範本、HTML／LaTeX 技術報告、樣式表、教學與背景 SVG（取代 D70 的非商業條款；程式碼維持 `GPL-3.0-or-later`，模型權重維持 `Apache-2.0`）
- **Why**: `CC BY 4.0` is directly compatible with arXiv preprint licensing and standard academic reuse/citation without the ambiguity of NonCommercial restrictions / `CC BY 4.0` 與 arXiv 預印本授權完全相容，且免除非商業條款對學術轉載與引用造成的邊界爭議
- **Cost / Trade-offs**: Historical release notes (`docs/releases/v0.*.md`, `v1.0.0.md`) and D70 remain untouched as historical records; third-party embedded assets keep their own licenses / 歷史發佈紀錄與 D70 保留原貌不回溯修改；內嵌第三方資源維持原授權
