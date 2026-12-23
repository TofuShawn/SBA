#!/usr/bin/env python3
# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""技術報告程式碼區塊的逐字核對（v1.5）。

報告摘要承諾「所有程式碼區塊皆逐字引用專案原始碼並標註檔名與行號」。
這支工具把承諾變成可機器檢查的條件：每個區塊的標註寫明檔名與行號區間，
區塊內文就必須「正好」是那些檔案的那些行（多個區間依序串接、不加分隔；
比較時忽略行尾空白，區塊兩端的空白行可省略）。

規則：
  - 標註格式：<span class="tag">路徑</span> 第 a–b 行 — 說明
    （多個區間寫成「第 a–b、c–d 行」，破折號為 U+2013）。
  - 承載標註的外框可為 <label class="codecap" for="cb-…"> 或
    <div class="codecap">（Vulkan 報告用後者）；區塊內若含語法高亮
    標籤（<span class="code-kw"> 等）比對前會先剝除。
  - 路徑自倉庫根目錄起算，必須是現有檔案。
  - 內文需以 HTML 跳脫 & < >。

用法：
  python docs/static-build/check-report-blocks.py [報告路徑]
離開碼 0 = 全部通過，1 = 有問題。發佈流程於建置報告前執行。
"""

from __future__ import annotations

import html
import io
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "docs" / "AlphaZero_UTTT_Technical_Report.html"

BLOCK_RE = re.compile(
    r'<(?P<wrap>label|div) class="codecap"(?: for="(?P<id>[^"]+)")?>\s*'
    r'<span><span class="tag">(?P<tag>[^<]+)</span>'
    r"\s*第\s*(?P<ranges>[\d、–\-, ]+?)\s*行(?P<rest>[^<]*)</span>.*?</(?P=wrap)>\s*"
    r"<pre><code[^>]*>(?P<code>.*?)</code></pre>",
    re.S,
)


def check_block(match: re.Match) -> list[str]:
    """Problems found in one code block; empty when it quotes its caption."""
    bid = match.group("id") or f"L{match.string[: match.start()].count(chr(10)) + 1}"
    tag = match.group("tag").strip()
    path = ROOT / tag
    ranges = [
        tuple(int(x) for x in r) for r in re.findall(r"(\d+)[–-](\d+)", match.group("ranges"))
    ]
    if not path.is_file():
        return [f"{bid}: 標註的檔案不存在：{tag}"]
    if not ranges:
        return [f"{bid}: 標註沒有可解析的行號區間"]
    source = io.open(path, encoding="utf-8").read().split("\n")
    expected: list[str] = []
    for a, b in ranges:
        if a < 1 or a > b or b > len(source):
            return [f"{bid}: 行號區間 {a}–{b} 超出 {tag}（共 {len(source)} 行）"]
        expected += [line.rstrip() for line in source[a - 1 : b]]
    got = [
        line.rstrip()
        for line in html.unescape(re.sub(r"<[^>]+>", "", match.group("code")))
        .strip("\n")
        .split("\n")
    ]
    while got and not got[-1]:
        got.pop()
    while expected and not expected[-1]:
        expected.pop()
    if got == expected:
        return []
    k = next(
        (i for i, (g, e) in enumerate(zip(got, expected)) if g != e),
        min(len(got), len(expected)),
    )
    file_line = None
    rem = k
    for lo, hi in ranges:
        span = hi - lo + 1
        if rem < span:
            file_line = lo + rem
            break
        rem -= span
    where = f"（對應檔案第 {file_line} 行）" if file_line is not None else ""
    return [
        f"{bid}: 內文與 {tag} 第 {match.group('ranges').strip()} 行不符"
        f"——區塊第 {k + 1} 行起{where}；區塊 {len(got)} 行、標註區間共 {len(expected)} 行"
    ]


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    path = Path(args[0]) if args else DEFAULT
    if not path.exists():
        print(f"找不到檔案：{path}")
        return 1
    text = io.open(path, encoding="utf-8").read()
    problems = [p for m in BLOCK_RE.finditer(text) for p in check_block(m)]
    for line in problems:
        print("[FAIL]", line)
    print(
        f"\n{path.name}: {len(problems)} 個問題"
        if problems
        else f"\n{path.name}: 程式碼區塊逐字核對全部通過"
    )
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
