//! Types shared by every module: the input view, the answer, `NotApplicable`, the clock.

use jiff::ZonedDateTime;
use jiff::tz::TimeZone;
use nano_core::{Language, NanoError, TaskClass};
use std::fmt;

/// One of the deterministic modules.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Module {
    Arith,
    DateTime,
    Units,
    Json,
    Text,
    Extract,
}

impl Module {
    /// Order in which `auto` tries the modules. Modules that need an explicit command word
    /// or payload come first; free-form grammars (dates, units, arithmetic) come last.
    pub const ALL: [Module; 6] =
        [Module::Json, Module::Extract, Module::Text, Module::DateTime, Module::Units, Module::Arith];

    /// Handler name used in `StepKind::Algorithmic { handler }`.
    pub fn as_str(self) -> &'static str {
        match self {
            Module::Arith => "arith",
            Module::DateTime => "datetime",
            Module::Units => "units",
            Module::Json => "json",
            Module::Text => "text",
            Module::Extract => "extract",
        }
    }

    /// Executor id written into `StepOutput::executor`.
    pub fn executor_id(self) -> &'static str {
        match self {
            Module::Arith => "algo.arith",
            Module::DateTime => "algo.datetime",
            Module::Units => "algo.units",
            Module::Json => "algo.json",
            Module::Text => "algo.text",
            Module::Extract => "algo.extract",
        }
    }

    pub fn class(self) -> TaskClass {
        match self {
            Module::Arith => TaskClass::Arith,
            Module::DateTime => TaskClass::DateTime,
            Module::Units => TaskClass::UnitConvert,
            Module::Json => TaskClass::JsonOps,
            Module::Text => TaskClass::TextTransform,
            Module::Extract => TaskClass::RegexExtract,
        }
    }

    pub fn from_handler(name: &str) -> Option<Module> {
        Some(match name {
            "arith" => Module::Arith,
            "datetime" | "date_time" => Module::DateTime,
            "units" | "unit_convert" => Module::Units,
            "json" | "json_ops" => Module::Json,
            "text" | "text_transform" => Module::Text,
            "extract" | "regex_extract" => Module::Extract,
            _ => return None,
        })
    }

    /// Run this module on the input.
    pub fn solve(self, input: &Input<'_>) -> AlgoResult {
        match self {
            Module::Arith => crate::arith::solve(input),
            Module::DateTime => crate::datetime::solve(input),
            Module::Units => crate::units::solve(input),
            Module::Json => crate::json::solve(input),
            Module::Text => crate::text::solve(input),
            Module::Extract => crate::extract::solve(input),
        }
    }
}

impl fmt::Display for Module {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Language of the answer. Requests with no letters (e.g. `2+2`) get Russian, the
/// project's primary language; most such answers are language-neutral anyway.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lang {
    Ru,
    En,
}

impl Lang {
    pub fn pick<'s>(self, ru: &'s str, en: &'s str) -> &'s str {
        match self {
            Lang::Ru => ru,
            Lang::En => en,
        }
    }
}

/// Source of "now" for relative dates. Without a clock, relative dates are `NotApplicable`.
pub trait Clock: Send + Sync + fmt::Debug {
    fn now(&self) -> ZonedDateTime;
}

/// A clock frozen at one instant (tests, reproducible runs).
#[derive(Debug, Clone)]
pub struct FixedClock(pub ZonedDateTime);

impl Clock for FixedClock {
    fn now(&self) -> ZonedDateTime {
        self.0.clone()
    }
}

/// The system clock in an explicitly given time zone (never the host's zone implicitly).
#[derive(Debug, Clone)]
pub struct SystemClock {
    pub tz: TimeZone,
}

impl Clock for SystemClock {
    fn now(&self) -> ZonedDateTime {
        jiff::Timestamp::now().to_zoned_datetime(self.tz.clone())
    }
}

/// What a module sees: the original text plus derived facts.
#[derive(Debug, Clone, Copy)]
pub struct Input<'a> {
    /// The task text exactly as the user wrote it.
    pub text: &'a str,
    /// Script-based language of the request (`Unknown` when there are no letters).
    pub detected: Language,
    /// Language for the answer.
    pub lang: Lang,
    pub clock: Option<&'a dyn Clock>,
}

impl<'a> Input<'a> {
    pub fn new(text: &'a str) -> Self {
        Self::with_language(text, nano_core::normalize::detect_language(text))
    }

    pub fn with_language(text: &'a str, detected: Language) -> Self {
        let lang = if detected == Language::En { Lang::En } else { Lang::Ru };
        Input { text, detected, lang, clock: None }
    }

    pub fn with_clock(mut self, clock: Option<&'a dyn Clock>) -> Self {
        self.clock = clock;
        self
    }

    /// Language of a command that precedes a payload (`Проверь JSON: {"key": ...}`): the
    /// payload must not decide the answer language. Falls back to the input language.
    pub fn command_language(&self, cmd: &str) -> (Language, Lang) {
        match nano_core::normalize::detect_language(cmd) {
            Language::Ru => (Language::Ru, Lang::Ru),
            Language::En => (Language::En, Lang::En),
            _ => (self.detected, self.lang),
        }
    }
}

/// An exact answer.
#[derive(Debug, Clone, PartialEq)]
pub struct Answer {
    pub module: Module,
    /// Human-readable answer; the primary value comes first.
    pub text: String,
    /// Structured form when natural (JSON transforms, extraction lists).
    pub json: Option<serde_json::Value>,
    /// The answer reports that the task has no value (division by zero, invalid JSON, ...).
    pub is_error: bool,
    /// The bare primary value (`45`, `2024-03-01`, `21:00`, `Да`) when `text` decorates it;
    /// used when the request says "answer with the number only".
    pub bare: Option<String>,
}

impl Answer {
    pub fn text(module: Module, text: impl Into<String>) -> Self {
        Answer { module, text: text.into(), json: None, is_error: false, bare: None }
    }

    pub fn error(module: Module, text: impl Into<String>) -> Self {
        Answer { module, text: text.into(), json: None, is_error: true, bare: None }
    }

    pub fn with_json(mut self, v: serde_json::Value) -> Self {
        self.json = Some(v);
        self
    }

    pub fn with_bare(mut self, v: impl Into<String>) -> Self {
        self.bare = Some(v.into());
        self
    }

    /// The bare value, or the text itself.
    pub fn primary(&self) -> &str {
        self.bare.as_deref().unwrap_or(&self.text)
    }
}

/// A presentation instruction that ends a request ("Ответь только числом.").
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Instr {
    /// Only the result / value, no explanation.
    Result,
    /// A single number.
    Number,
    /// A single word.
    Word,
    /// `да`/`нет` (`yes`/`no`).
    YesNo,
    /// Only JSON.
    Json,
    /// A date `YYYY-MM-DD`.
    IsoDate,
    /// A time `HH:MM`.
    HhMm,
}

const INSTRUCTIONS: &[(&str, Instr)] = &[
    ("ответь только числом", Instr::Number),
    ("ответьте только числом", Instr::Number),
    ("ответь одним числом", Instr::Number),
    ("в ответе только число", Instr::Number),
    ("только число", Instr::Number),
    ("answer with a number only", Instr::Number),
    ("answer with just a number", Instr::Number),
    ("answer with a single number", Instr::Number),
    ("number only", Instr::Number),
    ("just the number", Instr::Number),
    ("ответь только результатом", Instr::Result),
    ("ответьте только результатом", Instr::Result),
    ("ответь только значением", Instr::Result),
    ("только результат", Instr::Result),
    ("без пояснений", Instr::Result),
    ("answer with the result only", Instr::Result),
    ("answer with the value only", Instr::Result),
    ("result only", Instr::Result),
    ("just the result", Instr::Result),
    ("no explanation", Instr::Result),
    ("ответь одним словом", Instr::Word),
    ("ответьте одним словом", Instr::Word),
    ("answer with one word", Instr::Word),
    ("answer in one word", Instr::Word),
    ("answer with a single word", Instr::Word),
    ("ответь да или нет", Instr::YesNo),
    ("ответьте да или нет", Instr::YesNo),
    ("answer yes or no", Instr::YesNo),
    ("ответь только json", Instr::Json),
    ("только json", Instr::Json),
    ("json only", Instr::Json),
    ("ответь в формате гггг-мм-дд", Instr::IsoDate),
    ("answer in the format yyyy-mm-dd", Instr::IsoDate),
    ("answer in yyyy-mm-dd format", Instr::IsoDate),
    ("ответь в формате чч:мм", Instr::HhMm),
    ("answer in the format hh:mm", Instr::HhMm),
    ("answer in hh:mm format", Instr::HhMm),
];

/// Split a trailing presentation instruction off a request: `"Сколько будет 2+2? Ответь
/// только числом."` → (`"Сколько будет 2+2?"`, `Some(Number)`). Only a whole final
/// sentence that is exactly a known instruction is removed.
pub fn split_instruction(text: &str) -> (&str, Option<Instr>) {
    let t = text.trim_end();
    let body = t.trim_end_matches(['.', '!', ' ']);
    // The instruction is the last sentence: after the last `.`, `?`, `!` or newline.
    let start = body.rfind(['.', '?', '!', '\n']).map(|i| i + 1).unwrap_or(0);
    if start == 0 {
        return (text, None);
    }
    let last = fold(&body[start..]);
    let last = last.trim();
    match INSTRUCTIONS.iter().find(|(p, _)| *p == last) {
        Some((_, i)) => (body[..start].trim_end(), Some(*i)),
        None => (text, None),
    }
}

/// Words of a command not covered by `allowed` (single words or multi-word phrases, matched
/// on whole words), `stems` (word prefixes) or `extra` (e.g. field names the command
/// mentions). Quoted fragments, numbers and JSON payloads must be removed by the caller.
pub fn uncovered(cmd: &str, allowed: &[&str], stems: &[&str], extra: &[String]) -> Vec<String> {
    let f = fold(cmd);
    let ws: Vec<&str> = f.split(|c: char| !(c.is_alphanumeric() || c == '_')).filter(|w| !w.is_empty()).collect();
    let mut covered = vec![false; ws.len()];
    for phrase in allowed {
        let p: Vec<&str> = phrase.split(' ').collect();
        if p.len() > ws.len() {
            continue;
        }
        for i in 0..=ws.len() - p.len() {
            if ws[i..i + p.len()] == p[..] {
                covered[i..i + p.len()].iter_mut().for_each(|c| *c = true);
            }
        }
    }
    ws.iter()
        .zip(covered)
        .filter(|(w, c)| {
            !c && !w.chars().all(|ch| ch.is_ascii_digit())
                && !stems.iter().any(|s| w.starts_with(s))
                && !extra.iter().any(|e| fold(e).split(|c: char| !(c.is_alphanumeric() || c == '_')).any(|x| x == **w))
        })
        .map(|(w, _)| w.to_string())
        .collect()
}

/// Remove quoted fragments (`«…»`, `"…"`, `“…”`, `'…'`, `` `…` ``) from a command. A single
/// quote opens only after a space or at the start (so `don't` stays a word).
pub fn strip_quoted(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut close: Option<char> = None;
    let mut prev: Option<char> = None;
    for ch in s.chars() {
        match close {
            Some(c) if ch == c => close = None,
            Some(_) => {}
            None => match ch {
                '«' => close = Some('»'),
                '"' => close = Some('"'),
                '“' => close = Some('”'),
                '`' => close = Some('`'),
                '\'' if prev.is_none_or(char::is_whitespace) => close = Some('\''),
                _ => out.push(ch),
            },
        }
        prev = Some(ch);
    }
    out
}

/// The module cannot answer with certainty.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NotApplicable {
    pub reason: String,
    /// True when the module recognized the input as its own kind of task (and the reason
    /// explains why it still refuses); false when the input is simply not for this module.
    pub recognized: bool,
}

impl fmt::Display for NotApplicable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.reason)
    }
}

impl From<NotApplicable> for NanoError {
    fn from(na: NotApplicable) -> Self {
        NanoError::not_applicable(na.reason)
    }
}

pub type AlgoResult = Result<Answer, NotApplicable>;

/// Not this module's input.
pub fn na(reason: impl Into<String>) -> NotApplicable {
    NotApplicable { reason: reason.into(), recognized: false }
}

/// This module's input, but no certain answer.
pub fn refuse(reason: impl Into<String>) -> NotApplicable {
    NotApplicable { reason: reason.into(), recognized: true }
}

/// Lowercase, `ё`→`е`, NFKC and whitespace collapsed, but superscript digits are first
/// rewritten to `^n` (NFKC alone would turn `5²` into `52`).
pub fn fold(text: &str) -> String {
    use unicode_normalization::UnicodeNormalization;
    let mut pre = String::with_capacity(text.len() + 8);
    let mut in_sup = false;
    for ch in text.chars() {
        match superscript_digit(ch) {
            Some(d) => {
                if !in_sup && !pre.ends_with('^') {
                    pre.push('^');
                }
                pre.push(d);
                in_sup = true;
            }
            None => {
                pre.push(ch);
                in_sup = false;
            }
        }
    }
    let mut out = String::with_capacity(pre.len());
    let mut pending_space = false;
    for ch in pre.nfkc() {
        if ch.is_whitespace() {
            pending_space = !out.is_empty();
            continue;
        }
        if pending_space {
            out.push(' ');
            pending_space = false;
        }
        for lc in ch.to_lowercase() {
            out.push(if lc == 'ё' { 'е' } else { lc });
        }
    }
    out
}

fn superscript_digit(ch: char) -> Option<char> {
    Some(match ch {
        '⁰' => '0',
        '¹' => '1',
        '²' => '2',
        '³' => '3',
        '⁴' => '4',
        '⁵' => '5',
        '⁶' => '6',
        '⁷' => '7',
        '⁸' => '8',
        '⁹' => '9',
        _ => return None,
    })
}

/// Strip trailing sentence punctuation and whitespace (`?`, `.`, `!` is kept: factorial).
pub fn trim_question(s: &str) -> &str {
    s.trim().trim_end_matches(['?', '.', ' ', '…']).trim()
}

/// Splits folded text into word-ish tokens: runs of letters/digits (with inner `-`, `'`,
/// `.`/`,` between digits, `:` between digits) and single punctuation characters.
pub fn words(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let b: Vec<(usize, char)> = s.char_indices().collect();
    let mut i = 0;
    while i < b.len() {
        let (start, c) = b[i];
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        if c.is_alphanumeric() {
            let mut j = i + 1;
            while j < b.len() {
                let ch = b[j].1;
                if ch.is_alphanumeric() {
                    j += 1;
                    continue;
                }
                let joins = matches!(ch, '-' | '\'' | '.' | ',' | ':' | '/')
                    && j + 1 < b.len()
                    && b[j + 1].1.is_alphanumeric()
                    && b[j - 1].1.is_alphanumeric()
                    && (matches!(ch, '-' | '\'') || (b[j - 1].1.is_ascii_digit() && b[j + 1].1.is_ascii_digit()));
                if joins {
                    j += 2;
                } else {
                    break;
                }
            }
            let end = if j < b.len() { b[j].0 } else { s.len() };
            out.push(&s[start..end]);
            i = j;
        } else {
            let end = if i + 1 < b.len() { b[i + 1].0 } else { s.len() };
            out.push(&s[start..end]);
            i += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fold_keeps_superscripts_as_powers() {
        assert_eq!(fold("5² + 3³"), "5^2 + 3^3");
        assert_eq!(fold("10¹²"), "10^12");
        assert_eq!(fold("  Ёлка  ЗЕЛЁНАЯ "), "елка зеленая");
    }

    #[test]
    fn words_split() {
        assert_eq!(
            words("сколько дней между 01.03.2024 и 2024-04-15?"),
            vec!["сколько", "дней", "между", "01.03.2024", "и", "2024-04-15", "?"]
        );
        assert_eq!(words("twenty-five, 1,5 и 15:30"), vec!["twenty-five", ",", "1,5", "и", "15:30"]);
    }
}
