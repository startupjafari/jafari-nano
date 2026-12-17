//! Human rendering of structured server reasons (`{code, message, params}`: license verdict
//! reasons, fusion issues, compatibility blockers/warnings, fit reasons, download errors).
//! The text comes from the CLI catalog by `code` with the `params` filled in; unknown codes
//! fall back to the English `message` the server sent (TD-052).

use crate::i18n::catalog::reasons::lookup;
use crate::i18n::{Lang, lang};
use serde_json::Value;

/// One reason object in the current language.
pub fn text(reason: &Value) -> String {
    let message = reason["message"].as_str().map(str::to_string).unwrap_or_else(|| match reason {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    });
    let Some(code) = reason["code"].as_str() else { return message };
    from_code(code, &reason["params"], &message)
}

/// `code` + `params` in the current language, `fallback` when the code is unknown (or the
/// language is English: the server's text is the reference there).
pub fn from_code(code: &str, params: &Value, fallback: &str) -> String {
    if lang() == Lang::En {
        return fallback.to_string();
    }
    let Some(m) = lookup(code) else { return fallback.to_string() };
    let values: Vec<(String, String)> = params
        .as_object()
        .map(|o| o.iter().map(|(k, v)| (k.clone(), v.as_str().map_or_else(|| v.to_string(), str::to_string))).collect())
        .unwrap_or_default();
    // A template placeholder without a value would show `{name}`: use the server text.
    let missing = crate::i18n::placeholders(m.s()).iter().any(|p| !values.iter().any(|(k, _)| k == p));
    if missing {
        return fallback.to_string();
    }
    let args: Vec<(&str, &dyn std::fmt::Display)> =
        values.iter().map(|(k, v)| (k.as_str(), v as &dyn std::fmt::Display)).collect();
    m.fmt(&args)
}

/// A license condition (`{kind, ...fields}`) in the current language; `other` and unknown
/// kinds show their text.
pub fn condition(c: &Value) -> String {
    use crate::i18n::catalog::conditions as k;
    let field = |name: &str| c[name].as_str().map_or_else(|| c[name].to_string(), str::to_string);
    let m = match c["kind"].as_str().unwrap_or("") {
        "include_license_text" => k::INCLUDE_LICENSE_TEXT,
        "keep_copyright_notices" => k::KEEP_COPYRIGHT_NOTICES,
        "notice_text" => k::NOTICE_TEXT,
        "mark_modifications" => k::MARK_MODIFICATIONS,
        "attribution" if c["or_phrase"].is_string() => k::ATTRIBUTION_OR,
        "attribution" => k::ATTRIBUTION,
        "derivative_name_prefix" => k::DERIVATIVE_NAME_PREFIX,
        "acceptable_use_policy" => k::ACCEPTABLE_USE_POLICY,
        "pass_through_use_restrictions" => k::PASS_THROUGH_USE_RESTRICTIONS,
        "user_count_threshold" => k::USER_COUNT_THRESHOLD,
        "revenue_threshold" => k::REVENUE_THRESHOLD,
        "non_commercial_only" => k::NON_COMMERCIAL_ONLY,
        "share_alike" => k::SHARE_ALIKE,
        "no_endorsement" => k::NO_ENDORSEMENT,
        "no_additional_restrictions" => k::NO_ADDITIONAL_RESTRICTIONS,
        _ => return c["text"].as_str().map_or_else(|| c.to_string(), str::to_string),
    };
    let names = crate::i18n::placeholders(m.en);
    let values: Vec<(&str, String)> = names.iter().map(|n| (*n, field(n))).collect();
    let args: Vec<(&str, &dyn std::fmt::Display)> =
        values.iter().map(|(n, v)| (*n, v as &dyn std::fmt::Display)).collect();
    m.fmt(&args)
}

/// Texts of a report list: the structured `details` list when the server sent it, else the
/// plain strings of `list`.
pub fn texts(report: &Value, list: &str, details: &str) -> Vec<String> {
    match report[details].as_array() {
        Some(d) if !d.is_empty() => d.iter().map(text).collect(),
        _ => report[list]
            .as_array()
            .map(|a| a.iter().map(|v| v.as_str().map_or_else(|| v.to_string(), str::to_string)).collect())
            .unwrap_or_default(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unknown_codes_and_plain_strings_fall_back() {
        assert_eq!(text(&serde_json::json!("plain")), "plain");
        assert_eq!(text(&serde_json::json!({ "code": "no.such.code", "message": "English" })), "English");
        let r = serde_json::json!({ "blockers": ["a"], "blocker_details": [] });
        assert_eq!(texts(&r, "blockers", "blocker_details"), vec!["a"]);
    }
}
