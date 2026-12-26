#!/usr/bin/env python3
# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""使用 OpenCC 將繁體中文 HTML 技術報告自動轉換為簡體中文（預設 t2s）。

設計原則：
  - 使用標準庫 HTMLParser（convert_charrefs=False）逐段保留原始 HTML 排版、
    實體編碼、註解、SVG 路徑與 MathJax LaTeX 語法，不做 DOM 重序列化。
  - 嚴格跳過 <pre>、<code>、<script>、<style> 內的程式碼與樣式內容，
    確保逐字程式碼引用（check-report-blocks.py）與腳本不被誤改。
  - 同步更新 <html lang="zh-Hant"> → lang="zh-Hans" 與 Noto Sans TC → SC
    字型宣告，並轉換 title / aria-label / alt 等可讀屬性。

用法：
  python docs/static-build/convert-zh-hans.py <in.html> <out.html> [--config t2s]
  python docs/static-build/convert-zh-hans.py --all [--out-dir docs/static] [--config t2s]
"""
from __future__ import annotations

import argparse
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

try:
    from opencc import OpenCC
except ImportError:  # pragma: no cover
    print(
        "需要 OpenCC 套件（pip install opencc-python-reimplemented 或 pip install opencc）",
        file=sys.stderr,
    )
    raise SystemExit(2) from None

SKIP_TAGS = frozenset({"script", "style", "pre", "code"})
TRANSLATABLE_ATTRS = frozenset({"title", "aria-label", "alt"})

DEFAULT_REPORTS = (
    "AlphaZero_UTTT_Technical_Report.html",
    "Vulkan_Technical_Report.html",
)


def _rewrite_css_fonts(css: str) -> str:
    return (
        css.replace("Noto Sans TC", "Noto Sans SC")
        .replace("Noto Serif TC", "Noto Serif SC")
        .replace("Microsoft JhengHei", "Microsoft YaHei")
        .replace("PingFang TC", "PingFang SC")
    )


def _rewrite_attr_value(tag: str, name: str, value: str, cc: OpenCC) -> str:
    lname = name.lower()
    if tag == "html" and lname == "lang" and value.lower().startswith("zh-hant"):
        return "zh-Hans"
    if tag == "link" and lname == "href" and "Noto+Sans+TC" in value:
        return value.replace("Noto+Sans+TC", "Noto+Sans+SC").replace(
            "Noto+Serif+TC", "Noto+Serif+SC"
        )
    if lname == "style":
        return _rewrite_css_fonts(value)
    if lname in TRANSLATABLE_ATTRS:
        return cc.convert(value)
    return value


def _format_attrs(tag: str, attrs: list[tuple[str, str | None]], cc: OpenCC) -> str:
    parts: list[str] = []
    for name, value in attrs:
        if value is None:
            parts.append(f" {name}")
        else:
            new_val = _rewrite_attr_value(tag, name, value, cc)
            escaped = new_val.replace('"', "&quot;")
            parts.append(f' {name}="{escaped}"')
    return "".join(parts)


class _OpenCCHTMLConverter(HTMLParser):
    def __init__(self, cc: OpenCC) -> None:
        super().__init__(convert_charrefs=False)
        self.cc = cc
        self.out: list[str] = []
        self._skip_stack: list[str] = []
        self._in_style = False

    def handle_decl(self, decl: str) -> None:
        self.out.append(f"<!{decl}>")

    def handle_pi(self, data: str) -> None:
        self.out.append(f"<?{data}>")

    def handle_comment(self, data: str) -> None:
        self.out.append(f"<!--{data}-->")

    def handle_entityref(self, name: str) -> None:
        self.out.append(f"&{name};")

    def handle_charref(self, name: str) -> None:
        self.out.append(f"&#{name};")

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        ltag = tag.lower()
        raw = self.get_starttag_text()
        needs_rewrite = (
            (ltag == "html" and any(k.lower() == "lang" for k, _ in attrs))
            or (ltag == "link" and any(k.lower() == "href" and v and "Noto+" in v for k, v in attrs))
            or any(k.lower() in TRANSLATABLE_ATTRS or k.lower() == "style" for k, _ in attrs)
        )
        if needs_rewrite or raw is None:
            self.out.append(f"<{tag}{_format_attrs(ltag, attrs, self.cc)}>")
        else:
            self.out.append(raw)
        if ltag in SKIP_TAGS:
            self._skip_stack.append(ltag)
            if ltag == "style":
                self._in_style = True

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        ltag = tag.lower()
        raw = self.get_starttag_text()
        needs_rewrite = (
            (ltag == "link" and any(k.lower() == "href" and v and "Noto+" in v for k, v in attrs))
            or any(k.lower() in TRANSLATABLE_ATTRS or k.lower() == "style" for k, _ in attrs)
        )
        if needs_rewrite or raw is None:
            self.out.append(f"<{tag}{_format_attrs(ltag, attrs, self.cc)}/>")
        else:
            self.out.append(raw)

    def handle_endtag(self, tag: str) -> None:
        ltag = tag.lower()
        self.out.append(f"</{tag}>")
        if self._skip_stack and self._skip_stack[-1] == ltag:
            self._skip_stack.pop()
            if ltag == "style":
                self._in_style = "style" in self._skip_stack

    def handle_data(self, data: str) -> None:
        if self._skip_stack:
            if self._in_style:
                self.out.append(_rewrite_css_fonts(data))
            else:
                self.out.append(data)
            return
        # 僅在包含非 ASCII 字元時呼叫 OpenCC，保留純空白與純英文路徑效能
        if any(ord(ch) > 127 for ch in data):
            self.out.append(self.cc.convert(data))
        else:
            self.out.append(data)


def convert_html(html_text: str, config: str = "t2s") -> str:
    cc = OpenCC(config)
    parser = _OpenCCHTMLConverter(cc)
    parser.feed(html_text)
    parser.close()
    result = "".join(parser.out)
    # 確保 SVG <style> 或 inline font-family 裡的 TC 字型也同步成 SC
    result = re.sub(
        r"font-family\s*:\s*([^;\"']*Noto Sans TC[^;\"']*)",
        lambda m: "font-family:" + _rewrite_css_fonts(m.group(1)),
        result,
    )
    return result


def convert_file(src: Path, dst: Path, config: str = "t2s") -> None:
    text = src.read_text(encoding="utf-8")
    converted = convert_html(text, config=config)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(converted, encoding="utf-8")
    print(
        f"[OK] OpenCC ({config}): {src.name} -> {dst} "
        f"({len(converted.encode('utf-8')) / 1024:.0f} KB)"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="使用 OpenCC 將繁體中文 HTML 報告轉成簡體中文（保留程式碼與公式）"
    )
    ap.add_argument("input", nargs="?", type=Path, help="輸入 HTML 路徑")
    ap.add_argument("output", nargs="?", type=Path, help="輸出 HTML 路徑")
    ap.add_argument(
        "--config",
        default="t2s",
        help="OpenCC 轉換設定（預設 t2s：繁體到簡體純字形轉換；亦可用 tw2sp 等）",
    )
    ap.add_argument(
        "--all",
        action="store_true",
        help="批次轉換 AlphaZero 與 Vulkan 兩份報告",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="搭配 --all 使用的輸出目錄（預設 docs/static）",
    )
    args = ap.parse_args(argv)

    docs_dir = Path(__file__).resolve().parent.parent
    if args.all:
        out_dir = args.out_dir or (docs_dir / "static")
        for name in DEFAULT_REPORTS:
            src = docs_dir / name
            if not src.is_file():
                print(f"[SKIP] 找不到 {src}", file=sys.stderr)
                continue
            dst = out_dir / name.replace(".html", ".zh-Hans.html")
            convert_file(src, dst, config=args.config)
        return 0

    if not args.input or not args.output:
        ap.error("請提供 <input> <output>，或使用 --all")

    convert_file(args.input, args.output, config=args.config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
