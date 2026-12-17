//! Localizable reasons: a stable machine `code`, the English `message` and the dynamic
//! values (`params`) the message was built from.
//!
//! Clients translate by `code` with a template per language and substitute `params`
//! (`{name}` placeholders); an unknown code falls back to the English `message`. The
//! English template of every code reproduces `message` from `params`, so a client can
//! always render the same text the server would.
//!
//! Conventions:
//! - codes are dotted, snake_case segments (`compat.insufficient_ram`) and never change
//!   meaning once published; a new wording is a new code;
//! - param names are snake_case, values are strings (numbers already formatted the way the
//!   English message shows them);
//! - a param whose value is itself a key of a closed set (an operation, a storage kind)
//!   may be translated by the client with an `@<param>.<value>` entry of its catalog.
//!
//! Errors that end up as reasons use `error.<NanoError::code()>` with the whole error text
//! in `detail`.

use crate::error::NanoError;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Dynamic values of a reason, by snake_case name.
pub type ReasonParams = BTreeMap<String, String>;

/// One localizable reason.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ReasonDetail {
    /// Stable dotted code, e.g. `compat.insufficient_ram`.
    pub code: String,
    /// English text (the fallback for clients without a template for `code`).
    pub message: String,
    /// Values substituted into the template (`{name}`); empty for fixed texts.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub params: ReasonParams,
}

impl ReasonDetail {
    /// A reason with a fixed English text.
    pub fn new(code: impl Into<String>, message: impl Into<String>) -> Self {
        ReasonDetail { code: code.into(), message: message.into(), params: ReasonParams::new() }
    }

    /// Add one param (builder style).
    pub fn with(mut self, name: &str, value: impl ToString) -> Self {
        self.params.insert(name.to_string(), value.to_string());
        self
    }

    /// An error reported as a reason: code `error.<code>`, the error text in `detail`.
    pub fn from_error(e: &NanoError) -> Self {
        let text = e.to_string();
        ReasonDetail::new(format!("error.{}", e.code()), text.clone()).with("detail", text)
    }

    /// The English messages of `reasons`, in order (for the plain string lists that
    /// existing clients read next to the structured ones).
    pub fn messages(reasons: &[ReasonDetail]) -> Vec<String> {
        reasons.iter().map(|r| r.message.clone()).collect()
    }
}

/// Substitute `{name}` placeholders of `template` with `params` (unknown names stay as
/// written). The same minimal syntax clients use; for tests that an English template
/// reproduces the server's message.
pub fn render_template(template: &str, params: &ReasonParams) -> String {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        out.push_str(&rest[..open]);
        let after = &rest[open + 1..];
        match after.find('}') {
            Some(close) if after[..close].chars().all(|c| c.is_ascii_alphanumeric() || c == '_') => {
                let name = &after[..close];
                match params.get(name) {
                    Some(v) => out.push_str(v),
                    None => {
                        out.push('{');
                        out.push_str(name);
                        out.push('}');
                    }
                }
                rest = &after[close + 1..];
            }
            _ => {
                out.push('{');
                rest = after;
            }
        }
    }
    out.push_str(rest);
    out
}

/// Placeholder names used by `template`, sorted and deduplicated.
pub fn template_params(template: &str) -> Vec<String> {
    let mut names = Vec::new();
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        let after = &rest[open + 1..];
        match after.find('}') {
            Some(close) if after[..close].chars().all(|c| c.is_ascii_alphanumeric() || c == '_') => {
                names.push(after[..close].to_string());
                rest = &after[close + 1..];
            }
            _ => rest = after,
        }
    }
    names.sort();
    names.dedup();
    names
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builder_and_json_shape() {
        let r = ReasonDetail::new("compat.x", "needs 5 MiB").with("needed_mib", 5);
        let json = serde_json::to_value(&r).unwrap();
        assert_eq!(json["code"], "compat.x");
        assert_eq!(json["params"]["needed_mib"], "5");
        // Fixed reasons have no `params` key; a missing key deserializes as empty.
        let fixed = serde_json::to_value(ReasonDetail::new("a.b", "text")).unwrap();
        assert!(fixed.get("params").is_none());
        let back: ReasonDetail = serde_json::from_value(fixed).unwrap();
        assert!(back.params.is_empty());
    }

    #[test]
    fn errors_become_error_codes() {
        let r = ReasonDetail::from_error(&NanoError::InvalidInput("threads must be > 0".into()));
        assert_eq!(r.code, "error.invalid_input");
        assert_eq!(r.message, "invalid input: threads must be > 0");
        assert_eq!(render_template("{detail}", &r.params), r.message);
    }

    #[test]
    fn templates_render_and_list_placeholders() {
        let p: ReasonParams = [("a".to_string(), "1".to_string()), ("b".to_string(), "{x}".to_string())].into();
        assert_eq!(render_template("{a} and {b}, {c}", &p), "1 and {x}, {c}");
        assert_eq!(render_template("set {a, plural} {", &p), "set {a, plural} {");
        assert_eq!(template_params("{b} {a} {a} {not a param}"), vec!["a", "b"]);
    }
}
