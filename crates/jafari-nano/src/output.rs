//! Human and `--json` output.
//!
//! - Every command returns a [`Report`]: a JSON value plus its human rendering.
//! - `--json`: the value goes to stdout, pretty-printed. Errors go to stdout as
//!   `{"error": ErrorBody}` so a pipeline always receives one JSON document.
//! - Human mode: text to stdout, errors to stderr.
//! - Exit codes come from `NanoError::exit_code()`; a report may carry its own (e.g.
//!   `doctor` with failed checks).
//! - Write errors (closed pipe: `| head`) are ignored instead of panicking.
//! - Human text is localized (TD-052); `--json` output and the JSON error body stay English.

use crate::i18n::catalog::ui;
use crate::i18n::localize_detail;
use crate::tr;
use nano_core::{NanoError, NanoResult};
use serde::Serialize;
use std::fmt::{Display, Write as _};
use std::io::Write as _;

#[derive(Debug)]
pub struct Report {
    json: Option<serde_json::Value>,
    human: String,
    exit_code: i32,
}

impl Report {
    pub fn new<T: Serialize>(data: &T, human: String) -> NanoResult<Self> {
        let json = serde_json::to_value(data).map_err(|e| NanoError::Internal(format!("serialize output: {e}")))?;
        Ok(Report { json: Some(json), human, exit_code: 0 })
    }

    /// Nothing left to print (streaming commands print as they go).
    pub fn empty() -> Self {
        Report { json: None, human: String::new(), exit_code: 0 }
    }

    pub fn with_exit_code(mut self, code: i32) -> Self {
        self.exit_code = code;
        self
    }

    /// The machine-readable value (`diagnose` embeds other reports).
    pub fn json(&self) -> Option<&serde_json::Value> {
        self.json.as_ref()
    }

    pub fn exit_code(&self) -> i32 {
        self.exit_code
    }
}

/// Print a report; returns its exit code.
pub fn print(report: &Report, json: bool) -> i32 {
    let mut out = std::io::stdout().lock();
    if json {
        if let Some(v) = &report.json {
            let _ = writeln!(out, "{}", serde_json::to_string_pretty(v).unwrap_or_else(|_| "null".into()));
        }
    } else if !report.human.is_empty() {
        let _ = write!(out, "{}", report.human);
        if !report.human.ends_with('\n') {
            let _ = writeln!(out);
        }
    }
    let _ = out.flush();
    report.exit_code
}

/// One line of a streaming command: compact JSON (NDJSON) or the human text.
pub fn emit_line<T: Serialize>(value: &T, human: &str, json: bool) -> NanoResult<()> {
    let line = if json {
        serde_json::to_string(value).map_err(|e| NanoError::Internal(format!("serialize output: {e}")))?
    } else {
        human.to_string()
    };
    let mut out = std::io::stdout().lock();
    // A closed stdout ends the stream like Ctrl-C would.
    writeln!(out, "{line}").and_then(|_| out.flush()).map_err(|_| NanoError::Cancelled)
}

#[derive(Serialize)]
struct ErrorEnvelope {
    error: nano_core::ErrorBody,
}

pub fn print_error(e: &NanoError, json: bool) {
    if json {
        let body = ErrorEnvelope { error: e.to_body() };
        let mut out = std::io::stdout().lock();
        let _ = writeln!(out, "{}", serde_json::to_string_pretty(&body).unwrap_or_default());
        let _ = out.flush();
    } else {
        let _ = writeln!(std::io::stderr().lock(), "{}", tr!(ui::ERROR_PREFIX, message = human_error(e)));
    }
}

/// The error in the current language: the frame by error code, the detail localized when
/// this process produced it (`err!`), otherwise as it came (daemon, libraries, OS).
pub fn human_error(e: &NanoError) -> String {
    let d = |s: &str| localize_detail(s);
    match e {
        NanoError::Config { field, message } => tr!(ui::ERR_CONFIG, field = field, message = d(message)),
        NanoError::InvalidInput(s) => tr!(ui::ERR_INVALID_INPUT, detail = d(s)),
        NanoError::NotApplicable { reason } => tr!(ui::ERR_NOT_APPLICABLE, detail = d(reason)),
        NanoError::NotFound { kind, id } => tr!(ui::ERR_NOT_FOUND, kind = kind_label(kind), id = d(id)),
        NanoError::ResourceExhausted(s) => tr!(ui::ERR_RESOURCE, detail = d(s)),
        NanoError::Unsupported(s) => tr!(ui::ERR_UNSUPPORTED, detail = d(s)),
        NanoError::Backend { backend, message } => tr!(ui::ERR_BACKEND, backend = backend, detail = d(message)),
        NanoError::Timeout(0) => tr!(ui::ERR_TIMEOUT_UNKNOWN),
        NanoError::Timeout(ms) => tr!(ui::ERR_TIMEOUT, ms = ms),
        NanoError::Cancelled => tr!(ui::ERR_CANCELLED),
        NanoError::Integrity(s) => tr!(ui::ERR_INTEGRITY, detail = d(s)),
        NanoError::PermissionDenied(s) => tr!(ui::ERR_PERMISSION, detail = d(s)),
        NanoError::RateLimited { retry_after_ms } => tr!(ui::ERR_RATE_LIMITED, ms = retry_after_ms),
        NanoError::NotReady(s) => tr!(ui::ERR_NOT_READY, detail = d(s)),
        NanoError::Io(io) => tr!(ui::ERR_IO, detail = io),
        NanoError::Internal(s) => tr!(ui::ERR_INTERNAL, detail = d(s)),
    }
}

/// `NotFound` kinds in the current language (unknown kinds as they are).
pub fn kind_label(kind: &str) -> String {
    let m = match kind {
        "model" => ui::KIND_MODEL,
        "job" => ui::KIND_JOB,
        "request" => ui::KIND_REQUEST,
        "route" => ui::KIND_ROUTE,
        "document" => ui::KIND_DOCUMENT,
        "collection" => ui::KIND_COLLECTION,
        "embedder" => ui::KIND_EMBEDDER,
        "runtime" => ui::KIND_RUNTIME,
        "file" => ui::KIND_FILE,
        "resource" => ui::KIND_RESOURCE,
        "download" => ui::KIND_DOWNLOAD,
        "session" => ui::KIND_SESSION,
        "api key" | "key" => ui::KIND_KEY,
        "agent" => ui::KIND_AGENT,
        "run" => ui::KIND_RUN,
        other => return other.to_string(),
    };
    tr!(m)
}

/// clap parse failures: help/version go through clap; usage errors become
/// `invalid_input` (exit 2) and respect `--json`.
pub fn clap_error(e: &clap::Error, json: bool) -> i32 {
    use clap::error::ErrorKind;
    match e.kind() {
        ErrorKind::DisplayHelp | ErrorKind::DisplayVersion => {
            let _ = e.print();
            e.exit_code()
        }
        // `jafari-nano` without a subcommand prints help (exit 2) unless JSON was asked for.
        ErrorKind::DisplayHelpOnMissingArgumentOrSubcommand if !json => {
            let _ = e.print();
            e.exit_code()
        }
        _ => {
            let message = e.render().to_string();
            let message = message.trim().trim_start_matches("error: ").lines().next().unwrap_or("").to_string();
            let err = NanoError::InvalidInput(message);
            if json {
                print_error(&err, true);
            } else {
                let _ = e.print();
            }
            err.exit_code()
        }
    }
}

#[derive(Debug)]
enum Line {
    Text(String),
    Kv(String, String),
}

/// Small builder for aligned human output. Keys are aligned to the longest one (at least
/// 22 columns): translated labels have other lengths than the English ones.
#[derive(Debug)]
pub struct Text {
    lines: Vec<Line>,
}

const MIN_KEY_WIDTH: usize = 22;

impl Text {
    pub fn new() -> Self {
        Text { lines: Vec::new() }
    }

    pub fn section(&mut self, title: &str) -> &mut Self {
        if !self.lines.is_empty() {
            self.lines.push(Line::Text(String::new()));
        }
        self.lines.push(Line::Text(title.to_string()));
        self
    }

    pub fn kv(&mut self, key: &str, value: impl Display) -> &mut Self {
        self.lines.push(Line::Kv(format!("{key}:"), value.to_string()));
        self
    }

    pub fn line(&mut self, text: impl Display) -> &mut Self {
        self.lines.push(Line::Text(text.to_string()));
        self
    }

    pub fn finish(&mut self) -> String {
        let lines = std::mem::take(&mut self.lines);
        let w = lines
            .iter()
            .filter_map(|l| if let Line::Kv(k, _) = l { Some(k.chars().count()) } else { None })
            .max()
            .unwrap_or(0)
            .max(MIN_KEY_WIDTH);
        let mut buf = String::new();
        for l in lines {
            let _ = match l {
                Line::Text(t) => writeln!(buf, "{t}"),
                Line::Kv(k, v) => writeln!(buf, "  {k:<w$} {v}"),
            };
        }
        buf
    }
}

/// `1.95 GiB`, `512.0 MiB`, `4.0 KiB` (IEC units in the current language, as in Desktop).
pub fn bytes(n: u64) -> String {
    let units = [ui::UNIT_B, ui::UNIT_KIB, ui::UNIT_MIB, ui::UNIT_GIB, ui::UNIT_TIB].map(|u| u.s());
    const UNITS_LEN: usize = 5;
    let mut v = n as f64;
    let mut unit = 0;
    while v >= 1024.0 && unit < UNITS_LEN - 1 {
        v /= 1024.0;
        unit += 1;
    }
    if unit == 0 { format!("{n} {}", units[0]) } else { format!("{v:.2} {}", units[unit]) }
}

pub fn opt_bytes(n: Option<u64>, none: &str) -> String {
    n.map_or_else(|| none.to_string(), bytes)
}

pub fn opt<T: Display>(v: Option<T>, none: &str) -> String {
    v.map_or_else(|| none.to_string(), |v| v.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_units() {
        assert_eq!(bytes(512), "512 B");
        assert_eq!(bytes(2 * 1024 * 1024 * 1024), "2.00 GiB");
        assert_eq!(bytes(1536 * 1024), "1.50 MiB");
        assert_eq!(opt_bytes(None, "none"), "none");
    }

    #[test]
    fn text_alignment() {
        let mut t = Text::new();
        t.section("A").kv("key", 1).line("x");
        assert_eq!(t.finish(), format!("A\n  {:<22} 1\nx\n", "key:"));
    }
}
