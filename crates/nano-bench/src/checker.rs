//! Programmatic answer checkers for every `check.type` of the dataset contract.
//!
//! Common cleaning for all text answers: `<think>…</think>` blocks are removed (an
//! unclosed `<think>` drops everything after it), the text is trimmed, and a single
//! surrounding Markdown code fence is removed. Type-specific rules are documented on each
//! function and in `datasets/README.md`.

use crate::dataset::{Check, LengthUnit, Task};
use nano_core::Language;
use nano_core::normalize::key_text;
use serde_json::Value;
use unicode_normalization::UnicodeNormalization;

/// What the system under test returned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Answer<'a> {
    Text(&'a str),
    /// The engine explicitly declined (`NotApplicable` contract of the Algorithmic Engine).
    NotApplicable,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Verdict {
    pub pass: bool,
    /// Human-readable reason, e.g. `expected 391, got 392`.
    pub detail: String,
    /// The check could not be executed (e.g. no code sandbox on this host). `pass` is
    /// false; callers report such tasks separately instead of as model errors.
    pub ungraded: bool,
}

impl Verdict {
    fn pass(detail: impl Into<String>) -> Verdict {
        Verdict { pass: true, detail: detail.into(), ungraded: false }
    }
    fn fail(detail: impl Into<String>) -> Verdict {
        Verdict { pass: false, detail: detail.into(), ungraded: false }
    }
    fn ungraded(detail: impl Into<String>) -> Verdict {
        Verdict { pass: false, detail: format!("ungraded: {}", detail.into()), ungraded: true }
    }
}

/// Grade `answer` against `task`.
///
/// A structural refusal (`Answer::NotApplicable`) passes on `not_applicable` tasks and on
/// **trap** tasks: on a trap only a wrong answer is a failure, a correct answer or a refusal
/// both pass (Phase 3 rule, RISKS R-04).
pub fn check(task: &Task, answer: &Answer<'_>) -> Verdict {
    let text = match (answer, &task.check) {
        (Answer::NotApplicable, Check::NotApplicable {}) => return Verdict::pass("declined as expected"),
        (Answer::NotApplicable, _) if task.trap => return Verdict::pass("declined a trap (NotApplicable)"),
        (Answer::NotApplicable, _) => return Verdict::fail("declined (NotApplicable)"),
        (Answer::Text(_), Check::NotApplicable {}) => {
            return Verdict::fail("answered a task whose correct outcome is NotApplicable");
        }
        (Answer::Text(t), _) => clean_answer(t),
    };
    check_text(&text, task, &task.check)
}

/// Grade an already cleaned answer against one (sub-)check of `task`.
fn check_text(text: &str, task: &Task, check: &Check) -> Verdict {
    let text = text.to_string();
    match check {
        Check::Exact { case_sensitive } => check_exact(&text, &task.expected, *case_sensitive),
        Check::Numeric { tolerance } => check_numeric(&text, &task.expected, *tolerance, task.lang),
        Check::ContainsAll { values } => check_contains(&text, values, true),
        Check::ContainsAny { values } => check_contains(&text, values, false),
        Check::Regex { pattern } => check_regex(&text, pattern),
        Check::JsonEqual { ignore_extra_keys, normalize_strings, unordered_arrays } => check_json(
            &text,
            &task.expected,
            JsonOpts {
                ignore_extra_keys: *ignore_extra_keys,
                normalize_strings: *normalize_strings,
                unordered_arrays: *unordered_arrays,
            },
        ),
        Check::Choice { options } => check_choice(&text, &task.expected, options),
        Check::NotApplicable {} => Verdict::fail("not_applicable cannot be graded on text"),
        Check::AllOf { checks } => {
            let mut parts = Vec::new();
            for c in checks {
                let v = check_text(&text, task, c);
                if !v.pass {
                    return Verdict { detail: format!("{}: {}", c.type_name(), v.detail), ..v };
                }
                parts.push(c.type_name());
            }
            Verdict::pass(format!("all {} sub-checks passed ({})", checks.len(), parts.join(", ")))
        }
        Check::AnyOf { checks } => {
            let mut fails = Vec::new();
            let mut ungraded = None;
            for c in checks {
                let v = check_text(&text, task, c);
                if v.pass {
                    return Verdict::pass(format!("{} passed", c.type_name()));
                }
                if v.ungraded {
                    ungraded = Some(v.detail.clone());
                }
                fails.push(format!("{}: {}", c.type_name(), v.detail));
            }
            match ungraded {
                Some(d) => Verdict::ungraded(d),
                None => Verdict::fail(format!("no alternative passed ({})", fails.join("; "))),
            }
        }
        Check::NotContains { values } => check_not_contains(&text, values),
        Check::Length { unit, min, max } => check_length(&text, *unit, *min, *max),
        Check::Lang { lang } => check_lang(&text, *lang),
        Check::CodeTests { tests, timeout_s } => check_code(&text, tests, *timeout_s),
    }
}

/// `not_contains`: none of the values occurs (key_text, word boundaries).
pub fn check_not_contains(answer: &str, values: &[String]) -> Verdict {
    let a = key_text(answer);
    let found: Vec<&str> = values.iter().filter(|v| contains_word(&a, &key_text(v))).map(String::as_str).collect();
    if found.is_empty() {
        Verdict::pass(format!("none of {} forbidden values", values.len()))
    } else {
        Verdict::fail(format!("forbidden content: {}", found.join(", ")))
    }
}

/// Length of `text` in `unit` (see [`LengthUnit`]).
pub fn measure(text: &str, unit: LengthUnit) -> u32 {
    let t = text.trim();
    let n = match unit {
        LengthUnit::Words => t.split_whitespace().filter(|w| w.chars().any(char::is_alphanumeric)).count(),
        LengthUnit::Chars => t.chars().count(),
        LengthUnit::Lines => t.lines().filter(|l| !l.trim().is_empty()).count(),
        LengthUnit::Sentences => {
            // A sentence ends at a run of terminators followed by whitespace or the end.
            let chars: Vec<char> = t.chars().collect();
            let mut count = 0;
            let mut has_word = false;
            let mut i = 0;
            while i < chars.len() {
                let c = chars[i];
                if c.is_alphanumeric() {
                    has_word = true;
                }
                if matches!(c, '.' | '!' | '?' | '…') {
                    let mut j = i;
                    while j + 1 < chars.len() && matches!(chars[j + 1], '.' | '!' | '?' | '…') {
                        j += 1;
                    }
                    let at_end = j + 1 >= chars.len() || chars[j + 1].is_whitespace();
                    if at_end && has_word {
                        count += 1;
                        has_word = false;
                    }
                    i = j;
                }
                i += 1;
            }
            count + usize::from(has_word)
        }
    };
    u32::try_from(n).unwrap_or(u32::MAX)
}

/// `length`: `min ≤ measure(answer) ≤ max`.
pub fn check_length(answer: &str, unit: LengthUnit, min: Option<u32>, max: Option<u32>) -> Verdict {
    let n = measure(answer, unit);
    let ok = min.is_none_or(|m| n >= m) && max.is_none_or(|m| n <= m);
    let range = format!(
        "[{}, {}]",
        min.map_or("-".to_string(), |m| m.to_string()),
        max.map_or("-".to_string(), |m| m.to_string())
    );
    if ok {
        Verdict::pass(format!("{n} {} within {range}", unit.as_str()))
    } else {
        Verdict::fail(format!("{n} {} outside {range}", unit.as_str()))
    }
}

/// Share of Cyrillic letters among Cyrillic + Latin letters.
pub fn cyrillic_share(text: &str) -> Option<f64> {
    let (mut cyr, mut lat) = (0usize, 0usize);
    for c in text.chars() {
        if ('\u{0400}'..='\u{04FF}').contains(&c) && c.is_alphabetic() {
            cyr += 1;
        } else if c.is_ascii_alphabetic() || (('\u{00C0}'..='\u{024F}').contains(&c) && c.is_alphabetic()) {
            lat += 1;
        }
    }
    let letters = cyr + lat;
    (letters > 0).then(|| cyr as f64 / letters as f64)
}

/// Thresholds of the `lang` check: Russian text may carry Latin names and brands, English
/// text may not carry untranslated Cyrillic.
pub const RU_MIN_CYRILLIC: f64 = 0.5;
pub const EN_MAX_CYRILLIC: f64 = 0.1;

/// `lang`: RU needs ≥ 50 % Cyrillic letters, EN ≤ 10 %.
pub fn check_lang(answer: &str, lang: Language) -> Verdict {
    let Some(share) = cyrillic_share(answer) else { return Verdict::fail("no letters in answer") };
    let ok = match lang {
        Language::Ru => share >= RU_MIN_CYRILLIC,
        Language::En => share <= EN_MAX_CYRILLIC,
        _ => false,
    };
    let msg = format!("Cyrillic share {:.0} % for {lang:?}", share * 100.0);
    if ok { Verdict::pass(msg) } else { Verdict::fail(format!("wrong language: {msg}")) }
}

/// The Python source in an answer: the first fenced block (any or no language tag), else
/// the whole (already cleaned) answer.
pub fn extract_code(answer: &str) -> String {
    let mut rest = answer;
    while let Some(i) = rest.find("```") {
        let after = &rest[i + 3..];
        let Some(nl) = after.find('\n') else { break };
        let tag = after[..nl].trim().to_lowercase();
        let body = &after[nl + 1..];
        let Some(end) = body.find("```") else { break };
        if tag.is_empty() || tag == "python" || tag == "py" || tag == "python3" {
            return body[..end].trim_end().to_string();
        }
        rest = &body[end + 3..];
    }
    answer.to_string()
}

/// `code_tests`: run the answer's code and the tests in the sandbox.
pub fn check_code(answer: &str, tests: &str, timeout_s: f64) -> Verdict {
    let code = extract_code(answer);
    if code.trim().is_empty() {
        return Verdict::fail("no code in answer");
    }
    match crate::sandbox::run_python_tests(&code, tests, std::time::Duration::from_secs_f64(timeout_s)) {
        Err(e) => Verdict::ungraded(e),
        Ok(o) if o.passed => Verdict::pass(format!("tests passed in {:.0} ms", o.wall_ms)),
        Ok(o) if o.timed_out => Verdict::fail(format!("timeout after {timeout_s} s")),
        Ok(o) => Verdict::fail(format!("tests failed: {}", clip(o.stderr_tail.trim(), 200))),
    }
}

/// Remove reasoning blocks and an enclosing code fence; trim.
pub fn clean_answer(raw: &str) -> String {
    let mut s = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(i) = rest.find("<think>") {
        s.push_str(&rest[..i]);
        rest = match rest[i..].find("</think>") {
            Some(j) => &rest[i + j + "</think>".len()..],
            None => "",
        };
    }
    s.push_str(rest);
    // Templates that open <think> inside the prompt leave only the closing tag.
    if let Some(i) = s.rfind("</think>") {
        s = s[i + "</think>".len()..].to_string();
    }
    let t = s.trim();
    // A whole-answer fence: ```lang\n...\n```
    if let Some(inner) = t.strip_prefix("```")
        && let Some(body) = inner.strip_suffix("```")
    {
        let body = match body.find('\n') {
            Some(nl) if !body[..nl].contains(' ') => &body[nl + 1..],
            _ => body,
        };
        return body.trim().to_string();
    }
    t.to_string()
}

const WRAPPERS: &[char] = &['"', '\'', '«', '»', '“', '”', '„', '`', '*', '_'];

/// Strip outer quotes/markdown emphasis, a leading `Answer:`/`Ответ:` label and trailing
/// sentence punctuation. Used by `exact` and `choice`.
pub fn strip_decorations(s: &str) -> String {
    let mut t = s.trim();
    for label in ["answer:", "ответ:", "final answer:", "итог:", "result:", "результат:"] {
        if t.len() >= label.len() && t.is_char_boundary(label.len()) && t[..label.len()].to_lowercase() == label {
            t = t[label.len()..].trim();
            break;
        }
    }
    loop {
        let before = t;
        t = t.trim();
        t = t.trim_end_matches(['.', '!', '。']);
        if let (Some(f), Some(l)) = (t.chars().next(), t.chars().last())
            && t.chars().count() >= 2
            && WRAPPERS.contains(&f)
            && WRAPPERS.contains(&l)
        {
            t = &t[f.len_utf8()..t.len() - l.len_utf8()];
        }
        if t == before {
            break;
        }
    }
    t.to_string()
}

/// NFKC, whitespace collapsed, ё→е; lowercased unless `case_sensitive`.
pub fn normalize(s: &str, case_sensitive: bool) -> String {
    if !case_sensitive {
        return key_text(s);
    }
    let nfkc: String = s.nfkc().collect();
    let mut out = String::with_capacity(nfkc.len());
    for w in nfkc.split_whitespace() {
        if !out.is_empty() {
            out.push(' ');
        }
        out.extend(w.chars().map(|c| match c {
            'ё' => 'е',
            'Ё' => 'Е',
            o => o,
        }));
    }
    out
}

/// The last non-empty line of `text` (trimmed), if any.
fn last_line(text: &str) -> Option<&str> {
    text.lines().rev().map(str::trim).find(|l| !l.is_empty())
}

/// `exact`: normalized equality after stripping decorations, tried on the whole answer,
/// then on its last non-empty line, then on what follows the last `=` of that line
/// (models often write `04:19 + 5 h 12 min = 09:31` or end with the bare result).
pub fn check_exact(answer: &str, expected: &str, case_sensitive: bool) -> Verdict {
    let e = normalize(&strip_decorations(expected), case_sensitive);
    let whole = normalize(&strip_decorations(answer), case_sensitive);
    if whole == e {
        return Verdict::pass("exact match");
    }
    let line = last_line(answer).unwrap_or("");
    let after_eq = line.rfind('=').map(|p| &line[p + 1..]);
    for (cand, how) in [(Some(line), "last line"), (after_eq, "after last `=`")] {
        if let Some(c) = cand
            && normalize(&strip_decorations(c), case_sensitive) == e
        {
            return Verdict::pass(format!("exact match ({how})"));
        }
    }
    Verdict::fail(format!("expected `{e}`, got `{}`", clip(&whole, 80)))
}

/// A number found in text, with its byte span.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FoundNumber {
    pub value: f64,
    pub start: usize,
    pub end: usize,
}

fn is_space_sep(c: char) -> bool {
    matches!(c, ' ' | '\u{00A0}' | '\u{202F}' | '\u{2009}')
}

/// Find numbers in free text. Rules:
/// - a sign (`-`, `−`, `–`) counts only right before a digit and not after an alphanumeric
///   (so `2026-03-01` is three positive numbers);
/// - spaces (incl. NBSP/thin) group thousands only before exactly three digits;
/// - with both `.` and `,` the last one is the decimal point;
/// - a single `,` is a decimal comma for RU; for EN `1,234` / `12,345,678` are thousands;
/// - repeated separators that are not thousands groups split the token (lists, dates).
pub fn find_numbers(text: &str, lang: Language) -> Vec<FoundNumber> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let (pos, c) = chars[i];
        let is_sign = matches!(c, '-' | '−' | '–')
            && chars.get(i + 1).is_some_and(|(_, n)| n.is_ascii_digit())
            && (i == 0 || !chars[i - 1].1.is_alphanumeric());
        if !(c.is_ascii_digit() || is_sign) {
            i += 1;
            continue;
        }
        if c.is_ascii_digit() && i > 0 && chars[i - 1].1.is_alphabetic() {
            // Part of an identifier like `x2` or `H2O`: skip the whole alphanumeric run.
            while i < chars.len() && chars[i].1.is_alphanumeric() {
                i += 1;
            }
            continue;
        }
        let neg = is_sign;
        let mut j = if is_sign { i + 1 } else { i };
        // Collect the raw token: digits and single separators followed by a digit.
        let mut raw = String::new();
        while j < chars.len() {
            let ch = chars[j].1;
            if ch.is_ascii_digit() {
                raw.push(ch);
                j += 1;
            } else if (ch == '.' || ch == ',' || is_space_sep(ch))
                && chars.get(j + 1).is_some_and(|(_, n)| n.is_ascii_digit())
            {
                if is_space_sep(ch) {
                    // Thousands group only if exactly 3 digits follow.
                    let digits = chars[j + 1..].iter().take_while(|(_, d)| d.is_ascii_digit()).count();
                    if digits != 3 {
                        break;
                    }
                    raw.push(' ');
                } else {
                    raw.push(ch);
                }
                j += 1;
            } else {
                break;
            }
        }
        let end = chars.get(j).map_or(text.len(), |(p, _)| *p);
        for (k, (v, s, e)) in interpret(&raw, lang).into_iter().enumerate() {
            // Offsets are approximate inside split tokens; good enough for ordering.
            let start = if k == 0 { pos } else { pos + s };
            let value = if neg && k == 0 { -v } else { v };
            out.push(FoundNumber { value, start, end: if e >= raw.len() { end } else { pos + e } });
        }
        i = j.max(i + 1);
    }
    out
}

/// Interpret one raw numeric token; may return several numbers if separators split it.
/// Returns (value, start, end) with offsets into `raw`.
fn interpret(raw: &str, lang: Language) -> Vec<(f64, usize, usize)> {
    let compact: String = raw.chars().filter(|c| *c != ' ').collect();
    let dots = compact.matches('.').count();
    let commas = compact.matches(',').count();
    let groups_ok = |sep: char| {
        let parts: Vec<&str> = compact.split(sep).collect();
        parts.len() >= 2 && parts[0].len() <= 3 && !parts[0].is_empty() && parts[1..].iter().all(|p| p.len() == 3)
    };
    let parse = |s: &str| s.parse::<f64>().ok();
    let whole = |v: Option<f64>| v.map(|v| vec![(v, 0, raw.len())]).unwrap_or_default();
    match (dots, commas) {
        (0, 0) => whole(parse(&compact)),
        (_, _) if dots > 0 && commas > 0 => {
            let (last_dot, last_comma) = (compact.rfind('.').unwrap_or(0), compact.rfind(',').unwrap_or(0));
            let (thousands, decimal) = if last_dot > last_comma { (',', '.') } else { ('.', ',') };
            if compact.matches(decimal).count() != 1 {
                return split_on(raw, &['.', ',']);
            }
            whole(parse(&compact.replace(thousands, "").replace(decimal, ".")))
        }
        (1, 0) => whole(parse(&compact)),
        (_, 0) => {
            if groups_ok('.') {
                whole(parse(&compact.replace('.', "")))
            } else {
                split_on(raw, &['.'])
            }
        }
        (0, 1) => {
            if lang == Language::En && groups_ok(',') {
                whole(parse(&compact.replace(',', "")))
            } else {
                whole(parse(&compact.replace(',', ".")))
            }
        }
        (0, _) => {
            if lang == Language::En && groups_ok(',') {
                whole(parse(&compact.replace(',', "")))
            } else {
                split_on(raw, &[','])
            }
        }
        _ => Vec::new(),
    }
}

fn split_on(raw: &str, seps: &[char]) -> Vec<(f64, usize, usize)> {
    let mut out = Vec::new();
    let mut push = |s: usize, e: usize| {
        let part: String = raw[s..e].chars().filter(|c| *c != ' ').collect();
        if let Ok(v) = part.parse::<f64>() {
            out.push((v, s, e));
        }
    };
    let mut start = 0;
    for (i, c) in raw.char_indices() {
        if seps.contains(&c) {
            push(start, i);
            start = i + c.len_utf8();
        }
    }
    push(start, raw.len());
    out
}

/// `text` (decoration-stripped) is exactly one number and no letters → its value.
fn sole_number(text: &str, lang: Language) -> Option<f64> {
    let stripped = strip_decorations(text);
    let only = find_numbers(&stripped, lang);
    let no_letters = stripped.chars().filter(|c| c.is_alphanumeric()).all(|c| c.is_ascii_digit());
    (only.len() == 1 && no_letters).then(|| only[0].value)
}

/// Pick the number that is "the answer":
/// 1. the whole (decoration-stripped) answer is one number → it;
/// 2. else the last non-empty line is one number → it (`512 ÷ 5 = 102 remainder 2\n\n2`);
/// 3. else the first number after the last `answer`/`ответ`/`итого`/`=`/`≈` marker;
/// 4. else the last number in the text.
pub fn answer_number(text: &str, lang: Language) -> Option<f64> {
    if let Some(v) = sole_number(text, lang) {
        return Some(v);
    }
    if let Some(v) = last_line(text).and_then(|l| sole_number(l, lang)) {
        return Some(v);
    }
    let nums = find_numbers(text, lang);
    let lower = text.to_lowercase();
    // Byte offsets of `lower` equal those of `text` for Latin/Cyrillic; if a case mapping
    // changed the length, skip the marker rule rather than mis-index.
    if lower.len() == text.len() {
        let marker = ["answer", "ответ", "итого", "итог", "result", "результат", "=", "≈"]
            .iter()
            .filter_map(|m| lower.rfind(m).map(|p| p + m.len()))
            .max();
        if let Some(m) = marker
            && let Some(n) = nums.iter().find(|n| n.start >= m)
        {
            return Some(n.value);
        }
    }
    nums.last().map(|n| n.value)
}

/// Parse a canonical expected number (`.` or `,` decimal, spaces ignored).
pub fn parse_expected_number(s: &str) -> Option<f64> {
    let t: String = s.trim().chars().filter(|c| !is_space_sep(*c)).collect();
    t.replace(',', ".").replace('−', "-").parse::<f64>().ok()
}

/// `numeric`: |answer − expected| ≤ tolerance (+1e-9 relative slack for float repr).
pub fn check_numeric(answer: &str, expected: &str, tolerance: f64, lang: Language) -> Verdict {
    let Some(e) = parse_expected_number(expected) else {
        return Verdict::fail(format!("expected `{expected}` is not a number"));
    };
    let Some(a) = answer_number(answer, lang) else {
        return Verdict::fail(format!("no number in answer `{}`", clip(answer, 80)));
    };
    let slack = tolerance.max(0.0) + 1e-9 * e.abs().max(1.0);
    if (a - e).abs() <= slack {
        Verdict::pass(format!("{a} ≈ {e}"))
    } else {
        Verdict::fail(format!("expected {e}, got {a}"))
    }
}

/// Does `needle` occur in `hay` with non-alphanumeric characters (or edges) on both sides?
pub fn contains_word(hay: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    for (i, _) in hay.match_indices(needle) {
        let before = hay[..i].chars().next_back();
        let after = hay[i + needle.len()..].chars().next();
        if !before.is_some_and(char::is_alphanumeric) && !after.is_some_and(char::is_alphanumeric) {
            return true;
        }
    }
    false
}

/// `contains_all` / `contains_any`: values matched case-insensitively (key_text) at word
/// boundaries.
pub fn check_contains(answer: &str, values: &[String], all: bool) -> Verdict {
    let a = key_text(answer);
    let missing: Vec<&str> = values.iter().filter(|v| !contains_word(&a, &key_text(v))).map(String::as_str).collect();
    let found = values.len() - missing.len();
    let pass = if all { missing.is_empty() } else { found > 0 };
    if pass {
        Verdict::pass(format!("{found}/{} values found", values.len()))
    } else if all {
        Verdict::fail(format!("missing: {}", missing.join(", ")))
    } else {
        Verdict::fail(format!("none of: {}", values.join(", ")))
    }
}

thread_local! {
    /// Compiled patterns (a dataset reuses a handful of patterns many times).
    static REGEX_CACHE: std::cell::RefCell<std::collections::HashMap<String, regex::Regex>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}

/// `regex`: the pattern matches the cleaned answer.
pub fn check_regex(answer: &str, pattern: &str) -> Verdict {
    let matched = REGEX_CACHE.with(|c| {
        let mut c = c.borrow_mut();
        if !c.contains_key(pattern) {
            let re = regex::Regex::new(pattern).map_err(|e| e.to_string())?;
            if c.len() > 256 {
                c.clear();
            }
            c.insert(pattern.to_string(), re);
        }
        Ok::<bool, String>(c[pattern].is_match(answer))
    });
    match matched {
        Ok(true) => Verdict::pass("pattern matched"),
        Ok(false) => Verdict::fail(format!("`{}` does not match /{pattern}/", clip(answer, 80))),
        Err(e) => Verdict::fail(format!("invalid pattern: {e}")),
    }
}

/// `choice`: which option did the answer pick?
/// - normalized answer equal to an option → it;
/// - answer starting with an option (at a word boundary) → it;
/// - exactly one option occurring anywhere (word boundaries; matches nested inside a
///   longer matched option are ignored) → it;
/// - otherwise no choice (none or ambiguous) → fail.
pub fn selected_option<'o>(answer: &str, options: &'o [String]) -> Result<&'o str, String> {
    let a = key_text(&strip_decorations(answer));
    let norm: Vec<String> = options.iter().map(|o| key_text(o)).collect();
    if let Some(i) = norm.iter().position(|o| *o == a) {
        return Ok(&options[i]);
    }
    // Longest option that the answer starts with.
    let mut starts: Vec<usize> = (0..norm.len())
        .filter(|&i| {
            a.starts_with(norm[i].as_str()) && !a[norm[i].len()..].chars().next().is_some_and(char::is_alphanumeric)
        })
        .collect();
    starts.sort_by_key(|&i| std::cmp::Reverse(norm[i].len()));
    if let Some(&i) = starts.first() {
        return Ok(&options[i]);
    }
    let mut spans: Vec<(usize, usize, usize)> = Vec::new();
    for (k, o) in norm.iter().enumerate() {
        for (i, _) in a.match_indices(o.as_str()) {
            let before = a[..i].chars().next_back();
            let after = a[i + o.len()..].chars().next();
            if !before.is_some_and(char::is_alphanumeric) && !after.is_some_and(char::is_alphanumeric) {
                spans.push((i, i + o.len(), k));
            }
        }
    }
    let outer: Vec<usize> = spans
        .iter()
        .filter(|(s, e, k)| !spans.iter().any(|(s2, e2, k2)| k2 != k && s2 <= s && e <= e2 && (e2 - s2) > (e - s)))
        .map(|(_, _, k)| *k)
        .collect();
    let mut distinct: Vec<usize> = outer.clone();
    distinct.sort_unstable();
    distinct.dedup();
    match distinct.as_slice() {
        [k] => Ok(&options[*k]),
        [] => Err("no option in answer".to_string()),
        many => Err(format!("ambiguous: {}", many.iter().map(|k| options[*k].as_str()).collect::<Vec<_>>().join(", "))),
    }
}

pub fn check_choice(answer: &str, expected: &str, options: &[String]) -> Verdict {
    match selected_option(answer, options) {
        Ok(sel) if key_text(sel) == key_text(expected) => Verdict::pass(format!("chose `{sel}`")),
        Ok(sel) => Verdict::fail(format!("chose `{sel}`, expected `{expected}`")),
        Err(e) => Verdict::fail(e),
    }
}

/// Options of `json_equal`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct JsonOpts {
    pub ignore_extra_keys: bool,
    pub normalize_strings: bool,
    pub unordered_arrays: bool,
}

/// First JSON value in the text: fenced ```json blocks first, then the first `{`/`[` that
/// starts a parseable value (trailing text allowed).
pub fn extract_json(text: &str) -> Option<Value> {
    let mut rest = text;
    while let Some(i) = rest.find("```") {
        let after = &rest[i + 3..];
        let body_start = after.find('\n').map(|n| n + 1).unwrap_or(0);
        if let Some(end) = after[body_start..].find("```") {
            let body = &after[body_start..body_start + end];
            if let Ok(v) = serde_json::from_str::<Value>(body.trim()) {
                return Some(v);
            }
            rest = &after[body_start + end + 3..];
        } else {
            break;
        }
    }
    for (tried, (i, _)) in text.match_indices(['{', '[']).enumerate() {
        if tried >= 32 {
            break;
        }
        let mut it = serde_json::Deserializer::from_str(&text[i..]).into_iter::<Value>();
        if let Some(Ok(v)) = it.next() {
            return Some(v);
        }
    }
    None
}

fn num_of(v: &Value, normalize_strings: bool) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) if normalize_strings => parse_expected_number(s),
        _ => None,
    }
}

/// Structural equality under `opts`. Numbers compare as f64 (1e-9 relative).
pub fn json_eq(expected: &Value, got: &Value, opts: JsonOpts) -> bool {
    if let (Some(a), Some(b)) = (num_of(expected, opts.normalize_strings), num_of(got, opts.normalize_strings))
        && (matches!(expected, Value::Number(_)) || matches!(got, Value::Number(_)))
    {
        return (a - b).abs() <= 1e-9 * a.abs().max(1.0);
    }
    match (expected, got) {
        (Value::String(a), Value::String(b)) => {
            if opts.normalize_strings {
                key_text(a) == key_text(b)
            } else {
                a == b
            }
        }
        (Value::Object(a), Value::Object(b)) => {
            if !opts.ignore_extra_keys && a.len() != b.len() {
                return false;
            }
            a.iter().all(|(k, va)| b.get(k).is_some_and(|vb| json_eq(va, vb, opts)))
        }
        (Value::Array(a), Value::Array(b)) => {
            if a.len() != b.len() {
                return false;
            }
            if !opts.unordered_arrays {
                return a.iter().zip(b).all(|(x, y)| json_eq(x, y, opts));
            }
            let mut used = vec![false; b.len()];
            a.iter().all(|x| {
                let hit = (0..b.len()).find(|&j| !used[j] && json_eq(x, &b[j], opts));
                if let Some(j) = hit {
                    used[j] = true;
                }
                hit.is_some()
            })
        }
        (a, b) => a == b,
    }
}

pub fn check_json(answer: &str, expected: &str, opts: JsonOpts) -> Verdict {
    let Ok(e) = serde_json::from_str::<Value>(expected) else {
        return Verdict::fail("expected is not valid JSON");
    };
    let Some(g) = extract_json(answer) else {
        return Verdict::fail(format!("no JSON in answer `{}`", clip(answer, 80)));
    };
    if json_eq(&e, &g, opts) {
        Verdict::pass("json equal")
    } else {
        Verdict::fail(format!("expected {e}, got {}", clip(&g.to_string(), 120)))
    }
}

fn clip(s: &str, n: usize) -> String {
    if s.chars().count() <= n { s.to_string() } else { format!("{}…", s.chars().take(n).collect::<String>()) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::Split;
    use nano_core::TaskClass;

    fn task(check: Check, expected: &str, lang: Language) -> Task {
        Task {
            id: "t".into(),
            suite: "s".into(),
            split: Split::Dev,
            class: TaskClass::Arith,
            lang,
            input: "q".into(),
            context: None,
            expected: expected.into(),
            check,
            trap: false,
            tags: vec![],
            collection: None,
            sources: vec![],
            reference: None,
        }
    }

    fn passes(check: Check, expected: &str, answer: &str) -> bool {
        super::check(&task(check, expected, Language::Ru), &Answer::Text(answer)).pass
    }

    #[test]
    fn cleaning() {
        assert_eq!(clean_answer("<think>hmm 5</think> 7"), "7");
        assert_eq!(clean_answer("<think>never closed 5"), "");
        assert_eq!(clean_answer("```json\n{\"a\":1}\n```"), "{\"a\":1}");
        assert_eq!(strip_decorations("**«Астана».**"), "Астана");
        assert_eq!(strip_decorations("Ответ: 42."), "42");
    }

    #[test]
    fn exact_rules() {
        let ci = Check::Exact { case_sensitive: false };
        let cs = Check::Exact { case_sensitive: true };
        assert!(passes(ci.clone(), "alarm", "Alarm."));
        assert!(passes(ci.clone(), "ёлка", "  Елка  "));
        assert!(passes(ci.clone(), "a b", "a\n  b"));
        assert!(!passes(ci.clone(), "alarm", "alarm clock"));
        assert!(passes(cs.clone(), "JAFARI NANO", "\"JAFARI NANO\""));
        assert!(!passes(cs, "JAFARI NANO", "Jafari Nano"));
        // Final-answer fallbacks: last line, then the part after the last `=`.
        assert!(passes(ci.clone(), "09:31", "04:19 + 5 ч 12 мин = 09:31"));
        assert!(passes(ci.clone(), "гереб", "Слово наоборот:\n\n**гереб**"));
        assert!(!passes(ci.clone(), "2028-04-03", "2027-09-10 + 206 дней = 2067-09-10\n\n2067-09-10"));
        assert!(!passes(ci, "planet", "planet = moon"));
    }

    #[test]
    fn number_finding() {
        let v = |s: &str, l| find_numbers(s, l).iter().map(|n| n.value).collect::<Vec<_>>();
        assert_eq!(v("17 * 23 = 391", Language::En), vec![17.0, 23.0, 391.0]);
        assert_eq!(v("1 234 567,5 руб", Language::Ru), vec![1_234_567.5]);
        assert_eq!(v("1,234,567.5", Language::En), vec![1_234_567.5]);
        assert_eq!(v("3,5 кг", Language::Ru), vec![3.5]);
        assert_eq!(v("1,234", Language::En), vec![1234.0]);
        assert_eq!(v("1,234", Language::Ru), vec![1.234]);
        assert_eq!(v("−12 and -3.5", Language::En), vec![-12.0, -3.5]);
        assert_eq!(v("2026-03-01", Language::En), vec![2026.0, 3.0, 1.0]);
        assert_eq!(v("3,4,5", Language::Ru), vec![3.0, 4.0, 5.0]);
        assert_eq!(v("1.234.567", Language::Ru), vec![1_234_567.0]);
        assert_eq!(v("x2 = 5", Language::En), vec![5.0]);
        assert_eq!(v("в 12 30 человек", Language::Ru), vec![12.0, 30.0]);
        assert!(v("нет чисел", Language::Ru).is_empty());
    }

    #[test]
    fn numeric_rules() {
        let n0 = Check::Numeric { tolerance: 0.0 };
        assert!(passes(n0.clone(), "391", "391"));
        assert!(passes(n0.clone(), "391", "17 * 23 = 391"));
        assert!(passes(n0.clone(), "36", "Ответ: 36 (15% от 240)"));
        assert!(passes(n0.clone(), "12.5", "12,5"));
        assert!(passes(n0.clone(), "-7", "−7"));
        assert!(!passes(n0.clone(), "391", "392"));
        assert!(!passes(n0.clone(), "391", "не знаю"));
        assert!(passes(Check::Numeric { tolerance: 0.01 }, "3.14", "≈3.141"));
        assert!(!passes(Check::Numeric { tolerance: 0.001 }, "3.14", "3.15"));
        assert!(passes(n0.clone(), "1500", "1 500"));
        // A bare number on the last line wins over an earlier `=`.
        assert!(passes(n0.clone(), "2", "512 ÷ 5 = 102 with a remainder of 2.\n\n2"));
        assert!(!passes(n0.clone(), "102", "512 ÷ 5 = 102 with a remainder of 2.\n\n2"));
        assert!(passes(n0.clone(), "12.01", "222 / 1850 * 100 = 0.12 * 100 ≈ 12.01"));
        // EN thousands separator.
        let t = task(n0, "6913", Language::En);
        assert!(super::check(&t, &Answer::Text("6,913")).pass);
    }

    #[test]
    fn contains_rules() {
        let all = Check::ContainsAll { values: vec!["Алматы".into(), "15".into()] };
        assert!(passes(all.clone(), "", "В Алматы открылось 15 кафе."));
        assert!(!passes(all.clone(), "", "В Алматы открылось 150 кафе."));
        let any = Check::ContainsAny { values: vec!["cat".into(), "kitten".into()] };
        assert!(passes(any.clone(), "", "A Cat."));
        assert!(!passes(any, "", "category"));
        assert!(passes(Check::ContainsAny { values: vec!["Астана".into()] }, "", "Столица — Астана (Нур-Султан)."));
    }

    #[test]
    fn regex_rule() {
        let r = Check::Regex { pattern: r"^\d{4}-\d{2}-\d{2}$".into() };
        assert!(passes(r.clone(), "", "2026-03-09"));
        assert!(!passes(r, "", "9 марта 2026"));
        assert!(!passes(Check::Regex { pattern: "(".into() }, "", "x"));
    }

    #[test]
    fn choice_rules() {
        let opts: Vec<String> = ["positive", "negative", "neutral"].iter().map(|s| s.to_string()).collect();
        let c = Check::Choice { options: opts.clone() };
        assert!(passes(c.clone(), "negative", "Negative."));
        assert!(passes(c.clone(), "negative", "The sentiment is negative."));
        assert!(passes(c.clone(), "negative", "Negative — the customer is not positive about it"));
        assert!(!passes(c.clone(), "negative", "positive or negative"));
        assert!(!passes(c.clone(), "negative", "bad"));
        let nested: Vec<String> = ["да", "нет", "не знаю"].iter().map(|s| s.to_string()).collect();
        assert_eq!(selected_option("Не знаю", &nested).unwrap(), "не знаю");
        assert_eq!(selected_option("Я правда не знаю", &nested).unwrap(), "не знаю");
    }

    #[test]
    fn json_rules() {
        let strict = Check::JsonEqual { ignore_extra_keys: false, normalize_strings: false, unordered_arrays: false };
        let e = r#"{"name":"Айгерим","qty":3,"price":4.5}"#;
        assert!(passes(strict.clone(), e, r#"Вот JSON: {"price": 4.50, "qty": 3, "name": "Айгерим"} готово"#));
        assert!(passes(strict.clone(), e, "```json\n{\"name\":\"Айгерим\",\"qty\":3,\"price\":4.5}\n```"));
        assert!(!passes(strict.clone(), e, r#"{"name":"Айгерим","qty":3}"#));
        assert!(!passes(strict.clone(), e, r#"{"name":"Айгерим","qty":3,"price":4.5,"x":1}"#));
        assert!(!passes(strict.clone(), e, r#"{"name":"айгерим","qty":3,"price":4.5}"#));
        let loose = Check::JsonEqual { ignore_extra_keys: true, normalize_strings: true, unordered_arrays: true };
        assert!(passes(loose.clone(), e, r#"{"name":" АЙГЕРИМ ","qty":"3","price":"4,5","x":1}"#));
        assert!(passes(loose.clone(), r#"["a","b"]"#, r#"["B","a"]"#));
        assert!(!passes(strict.clone(), r#"["a","b"]"#, r#"["b","a"]"#));
        assert!(!passes(strict, e, "no json here"));
    }

    #[test]
    fn not_applicable_contract() {
        let t = task(Check::NotApplicable {}, "", Language::En);
        assert!(super::check(&t, &Answer::NotApplicable).pass);
        assert!(!super::check(&t, &Answer::Text("42")).pass);
        let n = task(Check::Numeric { tolerance: 0.0 }, "4", Language::En);
        assert!(!super::check(&n, &Answer::NotApplicable).pass);
        // On a trap a refusal is fine, a wrong answer is not (Phase 3 rule).
        let mut trap = task(Check::Numeric { tolerance: 0.0 }, "26", Language::En);
        trap.trap = true;
        assert!(super::check(&trap, &Answer::NotApplicable).pass);
        assert!(super::check(&trap, &Answer::Text("26")).pass);
        assert!(!super::check(&trap, &Answer::Text("36")).pass);
    }

    #[test]
    fn composite_and_constraint_checks() {
        let facts = Check::AllOf {
            checks: vec![
                Check::ContainsAny { values: vec!["Осло".into()] },
                Check::ContainsAny {
                    values: vec!["454".into(), "четыреста пятьдесят четыре".into()]
                },
                Check::NotContains { values: vec!["500".into()] },
                Check::Length { unit: LengthUnit::Words, min: Some(3), max: Some(20) },
                Check::Lang { lang: Language::Ru },
            ],
        };
        assert!(passes(facts.clone(), "", "Orion Foods открыла офис в Осло на 454 сотрудника."));
        let v = super::check(&task(facts.clone(), "", Language::Ru), &Answer::Text("Офис в Осло на 500 человек, 454."));
        assert!(!v.pass && v.detail.starts_with("not_contains"), "{}", v.detail);
        assert!(!passes(facts.clone(), "", "Orion Foods opened an office in Oslo for 454 people, Осло."));
        let long = format!("Офис в Осло, 454 человека. {}", "слово ".repeat(30));
        assert!(!passes(facts, "", &long));
        let any = Check::AnyOf {
            checks: vec![Check::Numeric { tolerance: 0.0 }, Check::ContainsAny { values: vec!["четыре".into()] }],
        };
        assert!(passes(any.clone(), "4", "Ответ: 4"));
        assert!(passes(any.clone(), "4", "четыре"));
        assert!(!passes(any, "4", "пять"));
    }

    #[test]
    fn length_and_language_measures() {
        assert_eq!(measure("Привет, мир! Как дела? Хорошо.", LengthUnit::Sentences), 3);
        assert_eq!(measure("Цена 3.5 рубля. Всё", LengthUnit::Sentences), 2);
        assert_eq!(measure("one two — three", LengthUnit::Words), 3);
        assert_eq!(measure("a\n\n b \n", LengthUnit::Lines), 2);
        assert_eq!(measure(" абв ", LengthUnit::Chars), 3);
        assert!(check_lang("Компания NovaTech открыла офис в Бостоне.", Language::Ru).pass);
        assert!(!check_lang("NovaTech opened an office in Boston.", Language::Ru).pass);
        assert!(check_lang("NovaTech opened an office in Boston.", Language::En).pass);
        assert!(!check_lang("It is дождь today.", Language::En).pass);
        assert!(!check_lang("12345", Language::En).pass);
    }

    #[test]
    fn code_extraction() {
        assert_eq!(extract_code("Вот код:\n```python\ndef f():\n    return 1\n```\nГотово"), "def f():\n    return 1");
        assert_eq!(extract_code("```text\nno\n```\n```\nx = 1\n```"), "x = 1");
        assert_eq!(extract_code("def g(): pass"), "def g(): pass");
        let t = task(Check::CodeTests { tests: "assert sq(3) == 9".into(), timeout_s: 10.0 }, "", Language::En);
        let v = super::check(&t, &Answer::Text("```python\ndef sq(x):\n    return x * x\n```"));
        assert!(v.pass || v.ungraded, "{v:?}");
        let v = super::check(&t, &Answer::Text("def sq(x):\n    return x + x"));
        assert!(!v.pass);
    }
}
