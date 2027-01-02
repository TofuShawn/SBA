# SBA — Basically Awful（Qt 桌面版 + 原生 Rust TUI）

[![CI](https://github.com/TofuShawn/SBA/actions/workflows/ci.yml/badge.svg)](https://github.com/TofuShawn/SBA/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/tag/TofuShawn/SBA?label=release)](https://github.com/TofuShawn/SBA/releases)

[English](README.md) | 繁體中文

**SBA**（*"SBA, Basically Awful"*）是一款**井字棋**與**終極井字棋**對弈與研究套件，
提供 PySide6 **桌面版**（Endfield 暗色與 IKB 亮色雙皮膚）與零 Python **原生 Rust 終端機版**
（`sba_tui`）。底層由 C11 搜尋核心、Rust 位元板狀態層，以及**免 `torch` 的原生 Vulkan
AlphaZero 推論引擎**（`VK_KHR_cooperative_matrix`，跨 AMD `wave64` 與 NVIDIA `wave32`）驅動。

> The name is a joke. The game is actually (mostly) fine.  
> 名字是開玩笑的，遊戲其實（大致上）還不錯。

---

## 介面預覽

### 桌面版 — Endfield 暗色主題（含 AlphaZero 策略熱圖與勝率走勢圖）

![SBA 桌面版 — Endfield 暗色主題](docs/images/qt-endfield-zh.png)

### IKB 亮色皮膚與原生 Rust TUI（`sba_tui`）

| 桌面版 — IKB 亮色皮膚 | 原生 Rust TUI — Endfield 暗色 |
| :---: | :---: |
| ![SBA 桌面版 — IKB 亮色皮膚](docs/images/qt-ikb-zh.png) | ![SBA 原生 Rust TUI](docs/images/tui-endfield-zh.png) |

---

## 核心亮點

- **雙前端、共用原生引擎與遙測**：
  - **PySide6 桌面版（預設）**：自繪終末地風格棋盤、Endfield 暗色／IKB 亮色即時切換、互動勝率圖、AI 助手與 AlphaZero 策略熱圖、棋譜回放／重下、Engine Lab GPU 時間戳剖析與完整鍵盤操控。
  - **原生 Rust TUI（`crates/sba-tui`）**：零 Python `ratatui` + `crossterm` 執行檔，進程內直接連結 `sba-game` 與 `sba-engine`；完整鍵盤＋滑鼠操作、`B1`–`B9` 小盤標號、點擊／`R` 翻開已封存小盤、勝率走勢 Sparkline、即時切換 Endfield／IKB、`N` 原生引擎層詳情彈窗、`?` 快捷鍵浮窗，並與桌面版共用 `config.toml` 與 `logs/sba.jsonl` 事件日誌。
- **8 種可選 AI 引擎**（設定頁另可開啟實驗性引擎）：
  `Random`、`Basic`、`Minimax`、`Minimax Pro`（置換表＋疊代加深）、`MCTS`、`MCTS+GRAVE`、`Solver`（3×3 完美解表 `data/tt_normal.bin`）與 `AlphaZero`（終極 9×9）。
- **免 `torch` 跨廠商原生 Vulkan AlphaZero**：
  `sba-core` 預設純 Vulkan 建置（`default = ["vulkan"]`，零 `burn`／`wgpu`／`torch`／CUDA／ROCm 執行期依賴），透過 `sba_debug serve` 直接讀取 `models/az_ultimate.safetensors` 進行對弈與策略熱圖推論。
- **三種對戰模式**：玩家對戰（PvP）、人機對戰（PvC，可選先手）、電腦對戰（CvC，支援調速與自動／單步）。

---

## 效能一覽

| 項目 | 實測成績 | 對比 |
| --- | --- | --- |
| **原生 Vulkan FP16 CoopMat**（`RX 7900 XTX`, `wave64`） | **1.63 ms** 均值 / **1.51 ms** 最佳（37.7 / 40.7 TFLOP/s） | 推論 **21.7×** · 自對弈 **22.8×** 快於 `burn/wgpu`（`4.67 s` vs `106.31 s`） |
| **原生 Vulkan FP16 CoopMat**（`NVIDIA L4`, `wave32`） | **0.182 ms**（`N=1`）· **1.72 ms** min（`N=256`） | `N=1` **13.3×** 快於 PyTorch CUDA FP16（64 局×16t 達 `156.1 pos/s`） |
| **原生 C11 `SbaBB` MCTS**（800 / 3200 sims） | **0.634 ms**（1T）· **0.758 ms**（3200 sims, 8T） | 比舊版 Python（`530 ms`）快 **~835×** |
| **AlphaZero `v2c`**（終極 9×9） | **94.5%** vs Plain MCTS@800（100 局）· **92.5%** @ 800v800 · **81.2%** @ 1600v1600 | 同預算對最強古典 `MCTS+GRAVE` 達 **78.8%**（`27W/9D/4L`） |
| **純 Vulkan `sba-core` 預設編譯** | **~19 秒** 冷交叉編譯（Windows release） | 預設零 `burn`／`wgpu` 依賴 |

完整實測表與方法論見 [`docs/benchmarks.md`](docs/benchmarks.md)、[`docs/Vulkan_Technical_Report.html`](docs/Vulkan_Technical_Report.html) 與 [`docs/AlphaZero_UTTT_Technical_Report.html`](docs/AlphaZero_UTTT_Technical_Report.html)。

---

## 快速開始

### 環境需求

- **Python 3.12**（執行期僅需 `pyside6-essentials` 與 `rich`）。
- **預建置發行版**：GitHub Releases 內附 `bin/sba_engine`、`bin/sba_game`、`bin/sba_debug`（Vulkan AlphaZero）與 `bin/sba_tui`。若要使用 AlphaZero，請從發行頁面手動下載獨立附件 `az_ultimate.safetensors`，並放到 `models/az_ultimate.safetensors`。無須安裝 `torch` 或編譯器。
- **從原始碼建置**：

```bash
pip install -r requirements.txt
python src/tools/build.py                         # 編譯 sba_engine、sba_game、sba_tui
cargo build --release -p sba-core --bin sba_debug --bin sba_train # 純 Vulkan AlphaZero 推論與訓練執行檔
# 無 GPU 主機（僅推論）請改加 `--no-default-features --features simd`
```

### 啟動與指令

```bash
# 零 Python 原生 Rust TUI（完全不需 Python / .venv）
start-tui.bat                  # Windows（直接啟動 bin/sba_tui.exe）
./start-tui.sh                 # Linux / macOS（直接啟動 bin/sba_tui）
cargo run --release -p sba-tui # 直接從原始碼啟動（零 Python）
```

> **Windows 終端機提醒（`sba_tui`）**：請在 **Windows Terminal**（`wt`）中執行 TUI；舊版主控台 `conhost.exe` 已知存在畫面渲染、滑鼠事件與按鍵輸入異常。

```bash
# 桌面版與 CLI 工具（Python 3.12）
python sba.py                  # PySide6 桌面版（預設）
python sba.py --tui            # 原生 Rust TUI（bin/sba_tui[.exe]）
python sba.py --bench          # 附 Rich 即時進度條的 CLI 引擎對戰測試
python sba.py --bench --ai-a AlphaZero --ai-b MCTS --games 30 --iters 200
python sba.py --train-az --selfplay-games 400 --sims 200 --out models/az_ultimate.safetensors
python sba.py --self-test      # 無頭 pytest 測試套件
```

完整 CLI 參數、訓練選項與 `config.toml` 說明請見 [`docs/cli.md`](docs/cli.md)。

---

## 文件導覽

| 文件 | 內容 |
| --- | --- |
| [`docs/architecture.md`](docs/architecture.md) | 分層架構地圖、1→5 閱讀路線、Crate 邊界與終極井字棋規則 |
| [`docs/benchmarks.md`](docs/benchmarks.md) | Vulkan CoopMat（7900 XTX & L4）、C11 MCTS、Rust 狀態層與全引擎勝率基準 |
| [`docs/cli.md`](docs/cli.md) | 完整 CLI 旗標、`--bench` / `--train-az`、Rust TUI 操作與 `config.toml` |
| [`docs/Vulkan_Technical_Report.html`](docs/Vulkan_Technical_Report.html) | 原生 Vulkan 計算後端與 Cooperative Matrix 深度技術報告 |
| [`docs/AlphaZero_UTTT_Technical_Report.html`](docs/AlphaZero_UTTT_Technical_Report.html) | AlphaZero 終極井字棋訓練配方、消融實驗與同預算評估 |
| [`docs/tutorial-zh-Hant.md`](docs/tutorial-zh-Hant.md) / [`docs/tutorial-zh.md`](docs/tutorial-zh.md) | 從零上手原始碼導讀（繁體／簡體中文） |
| [`docs/decisions.md`](docs/decisions.md) | 工程決策日誌（`D1`–`D106`） |
| [`docs/development.md`](docs/development.md) & [`CONTRIBUTING.md`](CONTRIBUTING.md) | `dev.py` 任務入口、分支模型、CI 閘門與貢獻規範 |

---

## 致謝與演算法出處

- [Qt for Python (PySide6)](https://github.com/qtproject/pyside-pyside-setup) — 桌面版 UI 框架
- [Ratatui](https://github.com/ratatui/ratatui) + [Crossterm](https://github.com/crossterm-rs/crossterm) — 零 Python 原生 Rust 終端機 UI
- [ash](https://github.com/ash-rs/ash) — 驅動原生 Vulkan AlphaZero 計算後端的 Rust 綁定
- [Khronos Vulkan 與 `VK_KHR_cooperative_matrix`](https://registry.khronos.org/vulkan/specs/latest/man/html/VK_KHR_cooperative_matrix.html) + [glslang](https://github.com/KhronosGroup/glslang) — Vulkan 1.3 計算規範、跨廠商 FP16 Cooperative Matrix 擴充（`wave64` / `wave32`）與 GLSL→SPIR-V 著色器編譯器
- [Rich](https://github.com/Textualize/rich) — CLI 即時進度條、表格與量測儀表
- [PyTorch](https://github.com/pytorch/pytorch) & [NumPy](https://github.com/numpy/numpy) — 選用 AlphaZero 訓練與評估
- [safetensors](https://github.com/huggingface/safetensors) — 跨語言權重與自對弈記錄格式
- [burn](https://github.com/tracel-ai/burn) — `sba-core` 選用的 `cpu` / `wgpu` / `train` 後端
- 基礎 Rust crates：[clap](https://github.com/clap-rs/clap)、[rand / rand_distr](https://github.com/rust-random/rand)、[serde / serde_json](https://github.com/serde-rs/json)、[toml](https://github.com/toml-rs/toml)、[sha2](https://github.com/RustCrypto/hashes)、[bytemuck](https://github.com/Lokathor/bytemuck)
- 開發、測試與報告建置工具：[pytest](https://github.com/pytest-dev/pytest)、[Ruff](https://github.com/astral-sh/ruff)、[mypy](https://github.com/python/mypy)、[pip-audit](https://github.com/pypa/pip-audit)、[highlight.js](https://github.com/highlightjs/highlight.js)、[MathJax 3](https://github.com/mathjax/MathJax)、[fonttools](https://github.com/fonttools/fonttools)、[pypdf](https://github.com/py-pdf/pypdf)

### 演算法論文來源

- [AlphaZero](https://www.science.org/doi/10.1126/science.aar6404) — Silver et al., *Science* 2018 & [ResNet](https://arxiv.org/abs/1512.03385) — He et al., CVPR 2016：殘差雙頭網路（`AZNet`）引導 PUCT MCTS 與自對弈訓練
- [Batch Normalization](https://arxiv.org/abs/1502.03167) — Ioffe & Szegedy, ICML 2015 & [AdamW](https://arxiv.org/abs/1711.05101) — Loshchilov & Hutter, ICLR 2019：13 層 BatchNorm2d（推論期靜態折疊入卷積權重）與訓練期解耦權重衰減優化器
- [Parallel MCTS 與 Virtual Loss](https://doi.org/10.1007/978-3-540-87608-3_6) — Chaslot, Winands & van den Herik, CG 2008 & [FPU Reduction](https://arxiv.org/abs/1902.10565) — Wang & Gelly, IEEE CIG 2007 / Wu 2019（KataGo）：波次並行 PUCT 搜尋的虛擬損失與首訪急迫度折減
- [Winograd 最小濾波卷積](https://arxiv.org/abs/1509.09308) — Lavin & Gray, CVPR 2016（基於 Winograd 1980）：`F(2×2, 3×3)` 快速卷積演算法（減少 2.25× 乘法量），同時用於原生 Vulkan CoopMat 與 CPU SIMD 推論後端
- [GotoBLAS](https://doi.org/10.1145/1356052.1356053) — Goto & van de Geijn, ACM TOMS 2008 & [BLIS](https://doi.org/10.1145/2764454) — Van Zee & van de Geijn, ACM TOMS 2015：快取分塊 `pack_a`／預打包 `B` panel 與暫存器分塊 `MR×NR` 微核心 GEMM 架構（原生 CPU SIMD 後端）
- [MCTS](https://link.springer.com/chapter/10.1007/978-3-540-75538-8_7) — Coulom 2006：蒙地卡羅樹搜尋
- [UCT](https://link.springer.com/chapter/10.1007/11871842_29) — Kocsis & Szepesvári 2006：基於 UCB1 的樹選擇策略
- [RAVE](https://doi.org/10.1145/1273496.1273531) — Gelly & Silver 2007, ICML：AMAF 統計量加速 UCT
- [GRAVE](https://www.ijcai.org/proceedings/2015/0112.pdf) — Cazenave 2015, IJCAI：參考節點共享 AMAF 統計
- [MCPS](https://arxiv.org/abs/2510.06381) — Cazenave 2025：Monte Carlo Permutation Search（結合 MC、GRAVE AMAF 與滑動置換先驗）
- [Implicit Minimax Backups](https://arxiv.org/abs/1406.0486) — Lanctot et al., IEEE CIG 2014（[DOI](https://doi.org/10.1109/CIG.2014.6932903)）& [MCTS-Solver](https://link.springer.com/chapter/10.1007/978-3-540-87608-3_3) — Winands, Björnsson & Saito 2008：隱式極小化極大回傳與精確勝負證明（`MCTS+Hybrid`）
- [Descent & UBFM](https://arxiv.org/abs/2008.01188) — Cohen-Solal 2020 / Cohen-Solal & Cazenave 2023：無界最佳優先極小化極大與 Descent 搜尋
- [Minimax](https://doi.org/10.1080/14786445008521796) — Claude E. Shannon 1950 & [Alpha-Beta 剪枝](https://doi.org/10.1016/0004-3702%2875%2990019-3) — Knuth & Moore 1975：Negamax Alpha-Beta 骨幹；`Minimax Pro` 並整合 Zobrist 雜湊置換表（Zobrist 1970）、疊代加深、殺手棋啟發、期望視窗與 Late Move Reductions（LMR）

---

## 授權條款

Copyright (C) 2026 TofuShawn。以下分段授權同步記載於 [NOTICE](NOTICE)，原始條款全文見 [LICENSE](LICENSE)（GPL-3.0）、[LICENSE.docs](LICENSE.docs)（CC BY 4.0）與 [LICENSE.models](LICENSE.models)（Apache-2.0）：

- **程式碼**：`src/`、`crates/`（`sba-core`、`sba-game`、`sba-engine`、`sba-tui`）、`tests/`、`locales/`、C 引擎，以及根目錄建置／啟動／發布腳本（`dev.py`、`sba.py`、`start-tui.bat`、`start-tui.sh`、`Cargo.toml`、`pyproject.toml`、`config.toml`、`.github/workflows/`）— **GNU GPL v3 或更新版本（`GPL-3.0-or-later`）**（[LICENSE](LICENSE)）。
- **技術報告、論文、教學與美術**：`docs/AlphaZero_UTTT_Technical_Report*.html`、`docs/Vulkan_Technical_Report.html`（含發布版 HTML/PDF）、`docs/latex/`（LaTeX 論文、圖表與 PDF）、`docs/tutorial-zh*.md`、`docs/images/*.png`、`static/backgrounds/*.svg` 與 `static/icons/` — **CC BY 4.0**（[LICENSE.docs](LICENSE.docs)）。署名：CHUNHIN FU (TofuShawn), *SBA — Basically Awful*。報告內嵌元件維持原授權：Noto Sans TC（SIL OFL 1.1）、highlight.js 主題（BSD-3-Clause）、MathJax 3（Apache-2.0）。
- **工程紀錄**：`docs/decisions.md`、`docs/development.md`、`docs/architecture.md`、`docs/benchmarks.md`、`docs/cli.md`、`CONTRIBUTING.md`、`docs/releases/*.md` — **GPL-3.0-or-later**。
- **訓練權重**：發布於 GitHub Releases 的 `.pt` 與 `.safetensors` 權重檔 — **Apache License 2.0**（[LICENSE.models](LICENSE.models)）。

### 第三方字型授權

內附介面與報告字型採用 **SIL Open Font License 1.1**（授權全文置於 `static/fonts/` 與 `docs/assets/fonts/`）：

- [Inter](https://github.com/rsms/inter) — © 2020 The Inter Project Authors（`static/fonts/Inter-*.ttf`，[OFL-Inter.txt](static/fonts/OFL-Inter.txt)）
- [JetBrains Mono](https://github.com/JetBrains/JetBrainsMono) — © 2020 The JetBrains Mono Project Authors（`static/fonts/JetBrainsMono-*.ttf`，[OFL-JetBrainsMono.txt](static/fonts/OFL-JetBrainsMono.txt)）
- [Noto Sans TC](https://github.com/notofonts/noto-cjk) — © 2014–2021 Adobe，保留字型名稱「Source」（`docs/assets/fonts/NotoSansTC-VF.ttf`，[docs/assets/fonts/OFL.txt](docs/assets/fonts/OFL.txt)）
