#!/usr/bin/env python3
# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""一鍵建置 SBA 全套靜態 HTML 報告（繁中、簡中 OpenCC t2s、英文版）。

輸出目錄結構（預設 docs/static/）：
  - AlphaZero_UTTT_Technical_Report.html         （繁體中文靜態版）
  - AlphaZero_UTTT_Technical_Report.zh-Hans.html （簡體中文 OpenCC t2s 靜態版）
  - AlphaZero_UTTT_Technical_Report.en.html      （英文靜態版）
  - Vulkan_Technical_Report.html                 （繁體中文靜態版）
  - Vulkan_Technical_Report.zh-Hans.html         （簡體中文 OpenCC t2s 靜態版）

可選參數：
  --config t2s    OpenCC 設定（預設 t2s）
  --share         額外為 AlphaZero 報告產出 docs/share/ 對外分享版與 PDF 流程
  --pdf           搭配 --share 呼叫 headless Chrome 產出 A4 PDF
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

BUILD_DIR = Path(__file__).resolve().parent
DOCS_DIR = BUILD_DIR.parent
STATIC_DIR = DOCS_DIR / "static"
SHARE_DIR = DOCS_DIR / "share"


def run(cmd: list[str], cwd: Path = BUILD_DIR) -> None:
    print(f"$ {' '.join(cmd)}")
    subprocess.run(cmd, cwd=cwd, check=True)


def build_static_html(src: Path, dst: Path) -> None:
    run(["node", "build-static.mjs", str(src), str(dst)])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="建置繁中 / 簡中 (OpenCC) / 英文靜態 HTML 報告")
    ap.add_argument("--config", default="t2s", help="OpenCC 轉換設定（預設 t2s）")
    ap.add_argument("--share", action="store_true", help="同時產出對外分享版（docs/share/）")
    ap.add_argument("--pdf", action="store_true", help="搭配 --share 產出 A4 PDF")
    args = ap.parse_args(argv)

    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    py = sys.executable

    az_zh_hant = DOCS_DIR / "AlphaZero_UTTT_Technical_Report.html"
    az_en = DOCS_DIR / "AlphaZero_UTTT_Technical_Report.en.html"
    vk_zh_hant = DOCS_DIR / "Vulkan_Technical_Report.html"

    # 1. AlphaZero 繁中靜態版 → 簡中 OpenCC 靜態版
    az_static_hant = STATIC_DIR / "AlphaZero_UTTT_Technical_Report.html"
    az_static_hans = STATIC_DIR / "AlphaZero_UTTT_Technical_Report.zh-Hans.html"
    build_static_html(az_zh_hant, az_static_hant)
    run([py, "convert-zh-hans.py", str(az_static_hant), str(az_static_hans), "--config", args.config])

    # 2. AlphaZero 英文靜態版
    az_static_en = STATIC_DIR / "AlphaZero_UTTT_Technical_Report.en.html"
    if az_en.is_file():
        build_static_html(az_en, az_static_en)
    else:
        print(f"[WARN] 找不到英文來源 {az_en}，略過英文版建置", file=sys.stderr)

    # 3. Vulkan 繁中靜態版 → 簡中 OpenCC 靜態版
    vk_static_hant = STATIC_DIR / "Vulkan_Technical_Report.html"
    vk_static_hans = STATIC_DIR / "Vulkan_Technical_Report.zh-Hans.html"
    if vk_zh_hant.is_file():
        build_static_html(vk_zh_hant, vk_static_hant)
        run([py, "convert-zh-hans.py", str(vk_static_hant), str(vk_static_hans), "--config", args.config])

    if not args.share:
        return 0

    SHARE_DIR.mkdir(parents=True, exist_ok=True)

    # 4. 繁中分享版 + 內嵌字型 + PDF
    az_share_hant = SHARE_DIR / "AlphaZero_UTTT_Technical_Report.html"
    az_embed_hant = SHARE_DIR / "report_embedded.html"
    run([py, "make-share.py", str(az_static_hant), str(az_share_hant), "--drop", "s12", "--drop", "s15"])
    run([py, "embed-cjk-fonts.py", str(az_share_hant), str(az_embed_hant)])

    # 5. 簡中分享版（直接從已精簡的繁中分享版轉簡，再視 SC 字型是否存在決定是否內嵌）
    az_share_hans = SHARE_DIR / "report_zh_Hans.html"
    run([py, "convert-zh-hans.py", str(az_share_hant), str(az_share_hans), "--config", args.config])
    sc_vf = DOCS_DIR / "assets" / "fonts" / "NotoSansSC-VF.ttf"
    if sc_vf.is_file():
        az_embed_hans = SHARE_DIR / "report_zh_Hans_embedded.html"
        run([
            py, "embed-cjk-fonts.py", str(az_share_hans), str(az_embed_hans),
            "--serif", str(sc_vf), "--sans", str(sc_vf),
        ])
    else:
        print(
            "[NOTE] 未找到 docs/assets/fonts/NotoSansSC-VF.ttf；"
            "簡中版保留系統 SC 字型回退（不以 TC VF 覆寫以免缺字）。"
        )

    # 6. 英文分享版（無需內嵌 CJK 字型）
    az_share_en = SHARE_DIR / "report_en.html"
    if az_static_en.is_file():
        shutil.copyfile(az_static_en, az_share_en)

    if args.pdf:
        run([py, "make-pdf.py", str(az_embed_hant)])
        if az_share_en.is_file():
            run([py, "make-pdf.py", str(az_share_en)])

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
