//! Admin helpers shared by the API (`/api/v1/logs`, `/api/v1/config`) and the CLI
//! (`jafari-nano logs`, `diagnose`): log file location and tail, redaction, the effective
//! configuration with the source of every value.

use nano_core::config::ValueSource;
use nano_core::{NanoConfig, NanoError, NanoResult};
use serde::Serialize;
use serde_json::Value;
use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// File name of the log written when `logging.to_file = true` (`<data_dir>/logs/`).
pub const LOG_FILE: &str = "jafari-nano.log";
/// A tail reads at most this much of the log file.
pub const TAIL_BYTES: u64 = 8 * 1024 * 1024;

/// What the redaction does (shown next to redacted output).
pub const REDACTION: &str = "home directory → ~, URL credentials removed, API key secrets (jnk_…) masked, values of \
                             *key*/*token*/*secret*/*password* fields omitted";

pub fn log_path(cfg: &NanoConfig) -> PathBuf {
    cfg.data_dir().join("logs").join(LOG_FILE)
}

/// The last `lines` lines of `path` (reads at most [`TAIL_BYTES`]) and the file length.
pub fn tail(path: &Path, lines: usize) -> NanoResult<(Vec<String>, u64)> {
    let mut f = std::fs::File::open(path)?;
    let len = f.metadata()?.len();
    let start = len.saturating_sub(TAIL_BYTES);
    f.seek(SeekFrom::Start(start))?;
    let mut buf = Vec::new();
    f.read_to_end(&mut buf)?;
    let text = String::from_utf8_lossy(&buf);
    let mut all: Vec<&str> = text.lines().collect();
    if start > 0 && !all.is_empty() {
        all.remove(0); // partial first line
    }
    let from = all.len().saturating_sub(lines);
    Ok((all[from..].iter().map(|s| s.to_string()).collect(), len))
}

/// `$HOME` (or `%USERPROFILE%`), replaced by `~` in redacted output.
pub fn home_dir() -> Option<String> {
    std::env::var("HOME").or_else(|_| std::env::var("USERPROFILE")).ok().filter(|h| h.len() > 1)
}

/// Field or variable names whose values are secrets.
pub fn secret_name(k: &str) -> bool {
    let k = k.to_ascii_uppercase();
    ["KEY", "TOKEN", "SECRET", "PASSWORD", "PASS", "CREDENTIAL"].iter().any(|w| k.contains(w))
}

/// Mask the secret part of `jnk_<id>_<secret>` API keys.
fn mask_api_keys(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find("jnk_") {
        out.push_str(&rest[..i]);
        let tail = &rest[i + 4..];
        let id_ok = tail.len() > 9 && tail[..8].bytes().all(|b| b.is_ascii_hexdigit()) && tail.as_bytes()[8] == b'_';
        if id_ok {
            let secret_len = tail[9..].bytes().take_while(u8::is_ascii_hexdigit).count();
            if secret_len >= 16 {
                out.push_str(&format!("jnk_{}_***", &tail[..8]));
                rest = &tail[9 + secret_len..];
                continue;
            }
        }
        out.push_str("jnk_");
        rest = tail;
    }
    out.push_str(rest);
    out
}

/// Redact one string: home → `~`, `scheme://user:pass@` → `scheme://***@`, API key secrets.
pub fn redact_str(s: &str, home: Option<&str>) -> String {
    let mut s = match home {
        Some(h) if !h.is_empty() && s.contains(h) => s.replace(h, "~"),
        _ => s.to_string(),
    };
    let mut from = 0;
    while let Some(off) = s[from..].find("://") {
        let i = from + off;
        let auth_end = s[i + 3..].find(|c: char| c == '/' || c.is_whitespace() || c == '"').map_or(s.len(), |e| i + 3 + e);
        if let Some(at) = s[i + 3..auth_end].rfind('@') {
            s = format!("{}://***@{}", &s[..i], &s[i + 4 + at..]);
            from = i + 7;
        } else {
            from = i + 3;
        }
    }
    if s.contains("jnk_") { mask_api_keys(&s) } else { s }
}

/// [`redact_str`] on every string of a JSON value.
pub fn redact(v: &mut Value, home: Option<&str>) {
    match v {
        Value::String(s) => *s = redact_str(s, home),
        Value::Array(a) => a.iter_mut().for_each(|x| redact(x, home)),
        Value::Object(o) => o.values_mut().for_each(|x| redact(x, home)),
        _ => {}
    }
}

/// Replace string values of secret-named fields (not `*_env` / `*_file` references).
fn redact_secret_fields(v: &mut Value) {
    match v {
        Value::Object(o) => {
            for (k, x) in o.iter_mut() {
                let reference = k.ends_with("_env") || k.ends_with("_file") || k.ends_with("_path");
                if secret_name(k) && !reference && x.as_str().is_some_and(|s| !s.is_empty()) {
                    *x = Value::String("<redacted>".into());
                } else {
                    redact_secret_fields(x);
                }
            }
        }
        Value::Array(a) => a.iter_mut().for_each(redact_secret_fields),
        _ => {}
    }
}

/// Where the daemon's configuration came from (passed in by `jafari-nano serve`).
#[derive(Debug, Clone, Default)]
pub struct ConfigOrigin {
    /// The config file that was read, if any.
    pub file: Option<PathBuf>,
    /// Dotted key → source of every leaf value (nano-core `LoadedConfig::sources`).
    pub sources: BTreeMap<String, ValueSource>,
    /// Keys overridden by command-line flags (`api.port` → `--port`).
    pub cli: BTreeMap<String, String>,
}

/// `GET /api/v1/config`.
#[derive(Debug, Clone, Serialize)]
pub struct ConfigView {
    pub file: Option<String>,
    /// The effective configuration (after file, environment and flags).
    pub config: Value,
    /// Dotted key → `{kind: default|file|env|cli, detail}`. Empty when the embedding
    /// program did not pass its config sources.
    pub sources: BTreeMap<String, Value>,
    pub redaction: &'static str,
}

pub fn config_view(cfg: &NanoConfig, origin: &ConfigOrigin) -> NanoResult<ConfigView> {
    let home = home_dir();
    let mut config = serde_json::to_value(cfg).map_err(|e| NanoError::Internal(format!("config: {e}")))?;
    redact_secret_fields(&mut config);
    redact(&mut config, home.as_deref());
    let mut sources = BTreeMap::new();
    for (k, src) in &origin.sources {
        let mut v = serde_json::to_value(src).map_err(|e| NanoError::Internal(format!("config source: {e}")))?;
        redact(&mut v, home.as_deref());
        sources.insert(k.clone(), v);
    }
    for (k, flag) in &origin.cli {
        sources.insert(k.clone(), serde_json::json!({ "kind": "cli", "detail": flag }));
    }
    Ok(ConfigView {
        file: origin.file.as_ref().map(|p| redact_str(&p.display().to_string(), home.as_deref())),
        config,
        sources,
        redaction: REDACTION,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redaction_masks_home_urls_and_keys() {
        let key = format!("jnk_0123abcd_{}", "f".repeat(64));
        let line = format!("open /home/u/x and http://user:pw@host:1/v1 with {key} ok");
        let r = redact_str(&line, Some("/home/u"));
        assert_eq!(r, "open ~/x and http://***@host:1/v1 with jnk_0123abcd_*** ok");
        assert_eq!(redact_str("http://host/a@b", None), "http://host/a@b", "@ in the path is not userinfo");
        assert_eq!(redact_str("jnk_short", None), "jnk_short");
    }

    #[test]
    fn config_view_redacts_secret_fields_only() {
        let mut v = serde_json::json!({"a": {"api_key": "s3cret", "api_key_env": "OPENAI_KEY", "api_keys_file": "/k", "port": 1}});
        redact_secret_fields(&mut v);
        assert_eq!(v["a"]["api_key"], "<redacted>");
        assert_eq!(v["a"]["api_key_env"], "OPENAI_KEY");
        assert_eq!(v["a"]["api_keys_file"], "/k");
        let origin = ConfigOrigin {
            cli: [("api.port".to_string(), "--port".to_string())].into(),
            ..ConfigOrigin::default()
        };
        let view = config_view(&NanoConfig::default(), &origin).unwrap();
        assert_eq!(view.sources["api.port"]["kind"], "cli");
        assert_eq!(view.config["api"]["port"], 8690);
    }
}
