// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! Shared 3-language i18n catalog (`en`, `zh-Hans`, `zh-Hant`) embedded directly
//! from the repository root `locales/*.json` (same source of truth as Python `src/i18n.py`).

use std::collections::HashMap;
use std::sync::OnceLock;

const EN_JSON: &str = include_str!("../../../locales/en.json");
const ZH_HANS_JSON: &str = include_str!("../../../locales/zh-Hans.json");
const ZH_HANT_JSON: &str = include_str!("../../../locales/zh-Hant.json");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lang {
    En,
    ZhHans,
    ZhHant,
}

impl Lang {
    pub fn from_str_lossy(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "en" | "en-us" | "en-gb" | "english" => Self::En,
            "zh-hans" | "zh-cn" | "zh-sg" | "sc" | "hans" => Self::ZhHans,
            _ => Self::ZhHant,
        }
    }

    pub fn as_code(self) -> &'static str {
        match self {
            Self::En => "en",
            Self::ZhHans => "zh-Hans",
            Self::ZhHant => "zh-Hant",
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Self::En => "English",
            Self::ZhHans => "简体中文",
            Self::ZhHant => "繁體中文",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::En => Self::ZhHans,
            Self::ZhHans => Self::ZhHant,
            Self::ZhHant => Self::En,
        }
    }

    pub fn prev(self) -> Self {
        match self {
            Self::En => Self::ZhHant,
            Self::ZhHans => Self::En,
            Self::ZhHant => Self::ZhHans,
        }
    }
}

fn parse_map(raw: &str) -> HashMap<String, String> {
    serde_json::from_str(raw).unwrap_or_default()
}

fn catalog(lang: Lang) -> &'static HashMap<String, String> {
    static EN: OnceLock<HashMap<String, String>> = OnceLock::new();
    static ZH_HANS: OnceLock<HashMap<String, String>> = OnceLock::new();
    static ZH_HANT: OnceLock<HashMap<String, String>> = OnceLock::new();
    match lang {
        Lang::En => EN.get_or_init(|| parse_map(EN_JSON)),
        Lang::ZhHans => ZH_HANS.get_or_init(|| parse_map(ZH_HANS_JSON)),
        Lang::ZhHant => ZH_HANT.get_or_init(|| parse_map(ZH_HANT_JSON)),
    }
}

/// Look up a translated string for `lang`, falling back to `en` then `key`.
pub fn tr(lang: Lang, key: &str) -> &str {
    if let Some(v) = catalog(lang).get(key) {
        return v.as_str();
    }
    if let Some(v) = catalog(Lang::En).get(key) {
        return v.as_str();
    }
    key
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_three_locale_catalogs_parse_and_share_identical_keys() {
        let en = catalog(Lang::En);
        let hans = catalog(Lang::ZhHans);
        let hant = catalog(Lang::ZhHant);
        assert!(!en.is_empty());
        let mut k_en: Vec<&String> = en.keys().collect();
        let mut k_hans: Vec<&String> = hans.keys().collect();
        let mut k_hant: Vec<&String> = hant.keys().collect();
        k_en.sort();
        k_hans.sort();
        k_hant.sort();
        assert_eq!(k_en, k_hans, "zh-Hans keys differ from en");
        assert_eq!(k_en, k_hant, "zh-Hant keys differ from en");
        assert_eq!(tr(Lang::En, "menu.start"), "Start Game");
        assert_eq!(tr(Lang::ZhHans, "menu.start"), "开始游戏");
        assert_eq!(tr(Lang::ZhHant, "menu.start"), "開始遊戲");
    }
}
