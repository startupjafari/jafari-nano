//! Human and `--json` output.
//!
//! - Every command returns a [`Report`]: a JSON value plus its human rendering.
//! - `--json`: the value goes to stdout, pretty-printed. Errors go to stdout as
//!   `{"error": ErrorBody}` so a pipeline always receives one JSON document.
//! - Human mode: text to stdout, errors to stderr.
//! - Exit codes come from `NanoError::exit_code()`; a report may carry its own (e.g.
//!   `doctor` with failed checks).
//! - Write errors (closed pipe: `| head`) are ignored instead of panicking.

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
        let _ = writeln!(std::io::stderr().lock(), "error: {e}");
    }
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

/// Small builder for aligned human output.
#[derive(Debug)]
pub struct Text {
    buf: String,
    width: usize,
}

impl Text {
    pub fn new() -> Self {
        Text { buf: String::new(), width: 22 }
    }

    pub fn section(&mut self, title: &str) -> &mut Self {
        if !self.buf.is_empty() {
            self.buf.push('\n');
        }
        let _ = writeln!(self.buf, "{title}");
        self
    }

    pub fn kv(&mut self, key: &str, value: impl Display) -> &mut Self {
        let _ = writeln!(self.buf, "  {:<w$} {value}", format!("{key}:"), w = self.width);
        self
    }

    pub fn line(&mut self, text: impl Display) -> &mut Self {
        let _ = writeln!(self.buf, "{text}");
        self
    }

    pub fn finish(&mut self) -> String {
        std::mem::take(&mut self.buf)
    }
}

/// `1.95 GiB`, `512.0 MiB`, `4.0 KiB`.
pub fn bytes(n: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut v = n as f64;
    let mut unit = 0;
    while v >= 1024.0 && unit < UNITS.len() - 1 {
        v /= 1024.0;
        unit += 1;
    }
    if unit == 0 { format!("{n} B") } else { format!("{v:.2} {}", UNITS[unit]) }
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
