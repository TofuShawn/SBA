# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for the shared 3-language i18n catalogs (en / zh-Hans / zh-Hant)."""

import json
import os

import i18n
from config import ROOT


def test_locale_catalogs_have_identical_keys():
    locales_dir = os.path.join(ROOT, "locales")
    catalogs = {}
    for code in i18n.LANGUAGES:
        with open(os.path.join(locales_dir, f"{code}.json"), encoding="utf-8") as fh:
            catalogs[code] = json.load(fh)
        assert catalogs[code], f"{code}.json should not be empty"
    base_keys = set(catalogs["en"])
    assert set(catalogs["zh-Hans"]) == base_keys
    assert set(catalogs["zh-Hant"]) == base_keys


def test_tr_and_t_switch_cleanly_without_bilingual_mashup():
    prev = i18n.get_language()
    try:
        i18n.set_language("en", persist=False)
        assert i18n.tr("menu.start") == "Start Game"
        assert i18n.t("New Game", "新遊戲") == "New Game"

        i18n.set_language("zh-Hant", persist=False)
        assert i18n.tr("menu.start") == "開始遊戲"
        assert i18n.t("New Game", "新遊戲") == "新遊戲"

        i18n.set_language("zh-Hans", persist=False)
        assert i18n.tr("menu.start") == "开始游戏"
        assert i18n.t("New Game", "新遊戲") == "新游戏"
        assert "—" not in i18n.t("Settings", "設定")
    finally:
        i18n.set_language(prev, persist=False)
