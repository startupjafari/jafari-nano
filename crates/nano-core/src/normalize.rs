//! Request normalization (ARCHITECTURE §4 step 1): NFKC, whitespace, key text, language.

use crate::budget::Budget;
use crate::profile::ProfileLimits;
use crate::request::{NormalizedRequest, Request};
use crate::task::Language;
use unicode_normalization::UnicodeNormalization;

/// Text used for cache keys and matching: NFKC, lowercase, ё→е, whitespace collapsed,
/// trimmed. Never shown to the user and never sent to a model.
pub fn key_text(text: &str) -> String {
    let nfkc: String = text.nfkc().collect();
    let mut out = String::with_capacity(nfkc.len());
    let mut pending_space = false;
    for ch in nfkc.chars() {
        if ch.is_whitespace() {
            pending_space = !out.is_empty();
            continue;
        }
        if pending_space {
            out.push(' ');
            pending_space = false;
        }
        for lc in ch.to_lowercase() {
            out.push(match lc {
                'ё' => 'е',
                other => other,
            });
        }
    }
    out
}

/// Cheap script-based language detection. Good enough to pick RU/EN prompts and
/// tokenization estimates; not a classifier.
pub fn detect_language(text: &str) -> Language {
    let (mut cyr, mut lat, mut other) = (0usize, 0usize, 0usize);
    for ch in text.chars().filter(|c| c.is_alphabetic()) {
        match ch {
            'а'..='я' | 'А'..='Я' | 'ё' | 'Ё' => cyr += 1,
            'a'..='z' | 'A'..='Z' => lat += 1,
            _ => other += 1,
        }
    }
    let letters = cyr + lat + other;
    if letters == 0 {
        return Language::Unknown;
    }
    if cyr * 2 >= letters && cyr >= lat {
        Language::Ru
    } else if lat * 2 >= letters {
        Language::En
    } else {
        Language::Other
    }
}

/// Build a [`NormalizedRequest`]: the budget comes from the request mode and the
/// effective profile limits, narrowed by client overrides.
pub fn normalize(request: Request, limits: &ProfileLimits) -> NormalizedRequest {
    let text = request.task_text().trim().to_string();
    let budget = Budget::for_mode(request.mode, limits).narrowed(&request.overrides);
    NormalizedRequest { key_text: key_text(&text), language: detect_language(&text), text, budget, request }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::HardwareProfile;

    #[test]
    fn key_text_folds_case_yo_whitespace_and_width() {
        assert_eq!(key_text("  Ёлка\t\n  ЗЕЛЁНАЯ  "), "елка зеленая");
        assert_eq!(key_text("ＡＢＣ　１２"), "abc 12");
        assert_eq!(key_text(""), "");
    }

    #[test]
    fn language_detection() {
        assert_eq!(detect_language("Сколько будет 2+2?"), Language::Ru);
        assert_eq!(detect_language("What is 2+2?"), Language::En);
        assert_eq!(detect_language("2+2"), Language::Unknown);
        assert_eq!(detect_language("你好世界"), Language::Other);
    }

    #[test]
    fn normalize_keeps_original_text() {
        let n = normalize(Request::prompt("  Привет, МИР  "), &HardwareProfile::B.limits());
        assert_eq!(n.text, "Привет, МИР");
        assert_eq!(n.key_text, "привет, мир");
        assert_eq!(n.language, Language::Ru);
    }
}
