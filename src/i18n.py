# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""Shared 3-language i18n loader (en / zh-Hans / zh-Hant).

Reads the JSON catalogs in ``locales/`` (shared with the native Rust TUI
``crates/sba-engine/src/i18n.rs``). Replaces the legacy forced-bilingual
``f"{en} — {zh}"`` join in ``t(en, zh)`` with clean single-language output
driven by ``[session] language`` in ``config.toml``.
"""

from __future__ import annotations

import json
import os

from config import ROOT, cfg_session, save_engine_config

LANGUAGES = ("en", "zh-Hans", "zh-Hant")
LANGUAGE_DEFAULT = "zh-Hant"
LANGUAGE_LABELS = {
    "en": "English",
    "zh-Hans": "简体中文",
    "zh-Hant": "繁體中文",
}

_LOCALES_DIR = os.path.join(ROOT, "locales")
_CATALOGS: dict[str, dict[str, str]] = {}
_ACTIVE_LANG: str | None = None

# Lightweight Traditional -> Simplified conversion table for legacy t(en, zh)
# call sites so every QtUI label renders cleanly in zh-Hans without external deps.
_T2S_PHRASES = (
    ("滑鼠", "鼠标"),
    ("選單", "菜单"),
    ("設定", "设置"),
    ("儲存", "保存"),
    ("軟體", "软件"),
    ("硬體", "硬件"),
    ("網路", "网络"),
    ("執行緒", "线程"),
    ("記憶體", "内存"),
    ("檔案", "文件"),
    ("資訊", "信息"),
    ("預設", "默认"),
    ("啟動", "启动"),
    ("進程", "进程"),
    ("推論", "推理"),
    ("離開", "退出"),
    ("終極", "终极"),
    ("棋盤", "棋盘"),
    ("對戰", "对战"),
    ("電腦", "电脑"),
    ("勝率", "胜率"),
    ("歷史", "历史"),
    ("佈景主題", "界面主题"),
    ("介面", "界面"),
)

_T2S_CHARS = str.maketrans(
    "終極棋盤對戰電腦雙單選擇開關啟閉開始結束遊戲勝敗負和紀錄錄譜步數擬深層搜尋樹節點線程並行核處資"
    "訊設存儲檔路徑圖表曲線顏變動狀態實測檢視顯隱詳情說鍵盤擊點移轉跳翻遮罩獲輪暫停繼續進退悔重"
    "復新舊語簡繁體傳統原內外連錯誤失敗無法載入寫讀取統約組優評測練驗證權壓縮減緩減少動態觸發"
    "顯示按鈕欄頁項標簽標題顏紅綠藍黃灰白黑亮暗淺時鐘讀秒超限預算強度廣義隱置換表疊代隨基礎解"
    "熱力圖略實驗性離線探測裝置驅動後端前頁尾總覽導航說明",
    "终极棋盘对战电脑双单选择开关启闭开始结束游戏胜败负和纪录录谱步数拟深层搜寻树节点线程并行核处资"
    "讯设存储档路径图表曲线颜变动状态实测检视显隐详情说键盘击点移转跳翻遮罩获轮暂停继续进退悔重"
    "复新旧语简繁体传统原内外连错误失败无法载入写读取统约组优评测练验证权压缩减缓减少动态触发"
    "显示按钮栏页项标签标题颜红绿蓝黄灰白黑亮暗浅时钟读秒超限预算强度广义隐置换表叠代随基础解"
    "热力图略实验性离线探测装置驱动后端前页尾总览导航说明",
)


def _normalize_lang(code: str | None) -> str:
    if not code:
        return LANGUAGE_DEFAULT
    c = code.strip().lower().replace("_", "-")
    if c in ("en", "en-us", "en-gb", "english"):
        return "en"
    if c in ("zh-hans", "zh-cn", "zh-sg", "sc", "hans"):
        return "zh-Hans"
    if c in ("zh-hant", "zh-tw", "zh-hk", "zh-mo", "tc", "hant", "zh"):
        return "zh-Hant"
    return LANGUAGE_DEFAULT


def _load_catalog(lang: str) -> dict[str, str]:
    if lang not in _CATALOGS:
        path = os.path.join(_LOCALES_DIR, f"{lang}.json")
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
            _CATALOGS[lang] = {str(k): str(v) for k, v in data.items()}
        except (OSError, ValueError):
            _CATALOGS[lang] = {}
    return _CATALOGS[lang]


def to_simplified(text: str) -> str:
    out = text
    for trad, simp in _T2S_PHRASES:
        if trad in out:
            out = out.replace(trad, simp)
    return out.translate(_T2S_CHARS)


def get_language() -> str:
    global _ACTIVE_LANG
    if _ACTIVE_LANG is None:
        env = os.environ.get("SBA_LANG")
        raw = env if env else cfg_session("language", LANGUAGE_DEFAULT)
        _ACTIVE_LANG = _normalize_lang(str(raw))
    return _ACTIVE_LANG


def set_language(lang: str, *, persist: bool = True) -> str:
    global _ACTIVE_LANG
    norm = _normalize_lang(lang)
    _ACTIVE_LANG = norm
    if persist:
        save_engine_config({"session": {"language": norm}})
    return norm


def tr(key: str, **kwargs) -> str:
    lang = get_language()
    val = _load_catalog(lang).get(key)
    if val is None:
        val = _load_catalog("en").get(key, key)
    return val.format(**kwargs) if kwargs else val


def t(en: str, zh: str) -> str:
    """Single-language string selector replacing the legacy 'EN — ZH' join."""
    lang = get_language()
    if lang == "en":
        return en
    if lang == "zh-Hans":
        return to_simplified(zh or en)
    return zh or en
