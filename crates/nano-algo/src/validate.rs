//! Deterministic validators (ARCHITECTURE §6.4).
//!
//! Every validator judges only what it can judge exactly and answers `Verdict::Unknown`
//! otherwise (no constraint in the request, output out of its domain, unsupported schema).
//!
//! - [`JsonSchemaValidator`] (`json_schema`): the output is JSON valid against a schema
//!   (fixed at construction, or given in the request as "по схеме {…}" / "matching this schema {…}").
//! - [`ArithClaimValidator`] (`arith_recompute`): every symbolic claim `A op B = C` in the
//!   output is re-computed exactly; for a request the arithmetic module can solve, the final
//!   number of the answer must equal the exact result.
//! - [`LanguageValidator`] (`language_match`): the answer is in the request language (or the
//!   language the request explicitly asks for).
//! - [`FormatValidator`] (`format_length`): explicit format/length constraints of the request
//!   (word/character/sentence limits, one word, yes/no, number only, JSON only, N list items).

use crate::arith;
use crate::common::{Input, fold};
use crate::json::{self, J};
use crate::num::{self, Q, Scan};
use nano_core::normalize::detect_language;
use nano_core::{Language, NormalizedRequest, StepOutput, TaskClass, Validator, Verdict};
use num_traits::{Signed, Zero};
use regex_lite::Regex;
use std::sync::{Arc, LazyLock};
use unicode_segmentation::UnicodeSegmentation;

/// All validators of this crate, in a stable order.
pub fn all() -> Vec<Arc<dyn Validator>> {
    vec![
        Arc::new(JsonSchemaValidator::from_request()),
        Arc::new(ArithClaimValidator),
        Arc::new(LanguageValidator),
        Arc::new(FormatValidator),
    ]
}

fn has(s: &str, keys: &[&str]) -> bool {
    keys.iter().any(|k| s.contains(k))
}

/// Content of the first fenced code block, or the whole text.
fn unfence(text: &str) -> &str {
    let Some(start) = text.find("```") else {
        return text.trim();
    };
    let body = &text[start + 3..];
    // Skip an info string (```json).
    let body = match body.find('\n') {
        Some(nl) if body[..nl].chars().all(|c| c.is_alphanumeric() || c == '-' || c == '_' || c == ' ') => {
            &body[nl + 1..]
        }
        _ => body,
    };
    match body.find("```") {
        Some(end) => body[..end].trim(),
        None => body.trim(),
    }
}

/// Parse the output as one JSON document (optionally fenced); only whitespace may surround it.
fn output_json(text: &str) -> Result<J, String> {
    let t = unfence(text);
    json::parse(t).map_err(|e| e.render(crate::common::Lang::En))
}

// ---------------------------------------------------------------------------------------
// JSON Schema

/// Validates JSON output against a JSON Schema (the subset supported by `json`).
#[derive(Debug, Clone, Default)]
pub struct JsonSchemaValidator {
    schema: Option<J>,
}

impl JsonSchemaValidator {
    /// Take the schema from each request ("по схеме {…}", "matching this schema {…}").
    pub fn from_request() -> Self {
        Self::default()
    }

    /// Validate every output against a fixed schema. Fails on invalid or unsupported schemas.
    pub fn with_schema(schema: &str) -> Result<Self, String> {
        let s =
            json::parse(schema).map_err(|e| format!("schema is not valid JSON: line {}, column {}", e.line, e.col))?;
        json::schema_errors(&s, &J::Null)?;
        Ok(JsonSchemaValidator { schema: Some(s) })
    }

    /// The output schema stated in the request, if the request asks for schema-shaped output.
    fn schema_from_request(text: &str) -> Option<J> {
        let f = fold(text);
        let output_phrases = [
            "по схеме",
            "по json-схеме",
            "по json схеме",
            "согласно схеме",
            "соответствующ",
            "схема ответа",
            "схеме:",
            "схема:",
            "matching the schema",
            "matching this schema",
            "matching the following schema",
            "that matches",
            "conforming to",
            "conforms to",
            "following schema",
            "following json schema",
            "according to the schema",
            "according to this schema",
            "with this schema",
            "using this schema",
            "adheres to",
            "schema:",
        ];
        let validation =
            ["провер", "валид", "validate", "is this valid", "is it valid", "check whether", "check if", "verify"];
        if !has(&f, &output_phrases) || has(&f, &validation) {
            return None;
        }
        let lower = text.to_lowercase();
        let at = ["schema", "схем"].iter().filter_map(|m| lower.rfind(m)).max()?;
        // Exotic case mappings can shift byte offsets (even at equal total length): refuse then.
        if lower.len() != text.len() {
            return None;
        }
        let brace = text.get(at..)?.find('{')? + at;
        json::parse_prefix(&text[brace..]).ok().map(|(v, _, _)| v)
    }
}

impl Validator for JsonSchemaValidator {
    fn name(&self) -> &str {
        "json_schema"
    }

    fn validate(&self, _class: TaskClass, req: &NormalizedRequest, out: &StepOutput) -> Verdict {
        let schema = match &self.schema {
            Some(s) => s.clone(),
            None => match Self::schema_from_request(&req.text) {
                Some(s) => s,
                None => return Verdict::Unknown,
            },
        };
        let inst = match output_json(&out.output.to_text()) {
            Ok(v) => v,
            Err(e) => return Verdict::Fail(format!("output is not a JSON document: {e}")),
        };
        match json::schema_errors(&schema, &inst) {
            Err(_) => Verdict::Unknown,
            Ok(errs) if errs.is_empty() => Verdict::Pass,
            Ok(errs) => {
                let n = errs.len();
                let mut msg = errs.into_iter().take(5).collect::<Vec<_>>().join("; ");
                if n > 5 {
                    msg.push_str(&format!("; … ({n} errors)"));
                }
                Verdict::Fail(format!("output does not match the schema: {msg}"))
            }
        }
    }
}

// ---------------------------------------------------------------------------------------
// Arithmetic claims

/// Re-computes arithmetic stated in the output.
#[derive(Debug, Clone, Copy, Default)]
pub struct ArithClaimValidator;

/// A checked claim: the expression text, the claimed literal and whether it holds.
#[derive(Debug, Clone, PartialEq)]
pub struct Claim {
    pub expr: String,
    pub claimed: String,
    pub actual: String,
    pub holds: bool,
}

const EXPR_CHARS: &str = "0123456789 .,+-−*×·/÷^()²³\u{a0}";

/// A numeric literal at byte `i` of `text` (which starts with a digit): value, decimals,
/// end byte. `None` when ambiguous.
fn literal_at(text: &str, i: usize, lang: Language) -> Option<(Q, u32, usize)> {
    match num::scan_number(&text[i..], lang, true) {
        Scan::Num(q, len) => {
            let lit = &text[i..i + len];
            let decimals = match lit.rfind(['.', ',']) {
                Some(p)
                    if !lit.contains(['e', 'E'])
                        && (lit.matches(['.', ',']).count() == 1)
                        && lang_decimal(lit, p, lang) =>
                {
                    (lit.len() - p - 1) as u32
                }
                _ => 0,
            };
            Some((q, decimals, i + len))
        }
        Scan::Ambiguous(_) => None,
    }
}

/// Whether the separator at `p` of an accepted literal is a decimal separator.
fn lang_decimal(lit: &str, p: usize, lang: Language) -> bool {
    lit.as_bytes()[p] == b'.' || (lang == Language::Ru && lit.len() - p - 1 != 3)
}

/// Find and re-compute claims `A op B = C` in `text`.
pub fn claims(text: &str, lang: Language) -> Vec<Claim> {
    let mut out = Vec::new();
    for (eq, _) in text.match_indices('=') {
        let before = &text[..eq];
        let after = &text[eq + 1..];
        if before.ends_with(['=', '!', '<', '>']) || after.starts_with(['=', '>']) {
            continue;
        }
        // Left side: the maximal run of expression characters before `=` on this line.
        let start = before.char_indices().rev().take_while(|(_, c)| EXPR_CHARS.contains(*c)).last().map(|(i, _)| i);
        let Some(start) = start else { continue };
        let run = &before[start..];
        let lhs = run.trim();
        if lhs.is_empty() || !lhs.bytes().any(|b| b.is_ascii_digit()) {
            continue;
        }
        let prev = before[..start].chars().next_back();
        let glued = !run.starts_with(char::is_whitespace) && prev.is_some_and(|c| c.is_alphanumeric() || c == '_');
        if glued {
            continue;
        }
        // An operator at the start continues an expression with a variable (`x + 3 = 7`).
        let first = lhs.chars().next().unwrap_or(' ');
        let prev_nonspace = before[..start].trim_end().chars().next_back();
        if "+*×·/÷^,.".contains(first)
            || (matches!(first, '-' | '−')
                && prev_nonspace.is_some_and(|c| c.is_alphanumeric() || matches!(c, ')' | ']')))
        {
            continue;
        }
        // Right side: one literal (a fraction `a/b` allowed), not an expression.
        let rhs_off = after.len() - after.trim_start().len();
        let r = &after[rhs_off..];
        let (neg, r_digits) = match r.strip_prefix(['-', '−']) {
            Some(x) => (true, x),
            None => (false, r),
        };
        if !r_digits.starts_with(|c: char| c.is_ascii_digit()) {
            continue;
        }
        let Some((mut c, mut decimals, end)) = literal_at(r_digits, 0, lang) else {
            continue;
        };
        let mut lit_end = end;
        let tail = &r_digits[end..];
        if let Some(den) = tail.strip_prefix('/').filter(|d| d.starts_with(|c: char| c.is_ascii_digit())) {
            let len = den.bytes().take_while(u8::is_ascii_digit).count();
            let d: Q = match den[..len].parse::<num_bigint::BigInt>() {
                Ok(d) if !d.is_zero() => Q::from_integer(d),
                _ => continue,
            };
            if decimals != 0 {
                continue;
            }
            c /= d;
            lit_end = end + 1 + len;
            decimals = 0;
        }
        let tail = &r_digits[lit_end..];
        let truncated = tail.starts_with("...") || tail.starts_with('…');
        let next = tail.trim_start().chars().next();
        if tail.starts_with(|ch: char| ch.is_alphanumeric() || matches!(ch, '(' | '%' | '^' | '_'))
            || next.is_some_and(|ch| "+*×·/÷^=".contains(ch))
            || next.is_some_and(|ch| {
                matches!(ch, '-' | '−')
                    && tail.trim_start()[ch.len_utf8()..].trim_start().starts_with(|d: char| d.is_ascii_digit())
            })
        {
            continue;
        }
        if neg {
            c = -c;
        }
        let Ok(actual) = arith::evaluate(lhs, lang) else { continue };
        let holds = actual == c || ((decimals > 0 || truncated) && close(&actual, &c, decimals));
        let claimed = format!("{}{}", if neg { "-" } else { "" }, &r_digits[..lit_end]);
        out.push(Claim { expr: lhs.to_string(), claimed, actual: num::format_exact(&actual), holds });
    }
    out
}

/// `|a - b| < 10^-decimals` (a rounded or truncated presentation of `a`).
fn close(a: &Q, b: &Q, decimals: u32) -> bool {
    let tol = Q::new(1.into(), num::pow10(decimals));
    (a - b).abs() < tol
}

/// Exact value of an `arith` answer text (`42`, `0.3`, `10/3 = 3.(3)`, `25%`, `33.(3)% (= 100/3 %)`).
fn answer_value(text: &str) -> Option<Q> {
    if let Some(p) = text.find("(= ") {
        let frac = text[p + 3..].trim_end_matches([')', '%', ' ']);
        return parse_fraction(frac.trim());
    }
    let first = text.split_whitespace().next()?.trim_end_matches('%');
    if first.contains('(') {
        return None;
    }
    parse_fraction(first)
}

fn parse_fraction(s: &str) -> Option<Q> {
    match s.split_once('/') {
        Some((a, b)) => {
            let a: num_bigint::BigInt = a.trim().parse().ok()?;
            let b: num_bigint::BigInt = b.trim().parse().ok()?;
            (!b.is_zero()).then(|| Q::new(a, b))
        }
        None => num::parse_plain(s),
    }
}

/// The final number of an answer, by the benchmark rule: the whole answer if it is one
/// number; else the first number after the last answer marker; else the last number.
pub fn final_number(text: &str, lang: Language) -> Option<(Q, u32)> {
    let nums = numbers_in(text, lang);
    if nums.is_empty() {
        return None;
    }
    if nums.len() == 1 && text.trim().trim_end_matches(['.', '!']).len() == nums[0].3 - nums[0].2 {
        return Some((nums[0].0.clone(), nums[0].1));
    }
    let lower = text.to_lowercase();
    if lower.len() == text.len() {
        let marker = ["answer", "ответ", "итого", "итог", "result", "результат", "="]
            .iter()
            .filter_map(|m| lower.rfind(m).map(|p| p + m.len()))
            .max();
        if let Some(m) = marker
            && let Some(n) = nums.iter().find(|n| n.2 >= m)
        {
            return Some((n.0.clone(), n.1));
        }
    }
    nums.last().map(|n| (n.0.clone(), n.1))
}

/// Numbers in text: (value, decimals, start, end). Numbers glued to letters are skipped.
fn numbers_in(text: &str, lang: Language) -> Vec<(Q, u32, usize, usize)> {
    let mut out = Vec::new();
    let mut i = 0;
    let b = text.as_bytes();
    while i < b.len() {
        if !b[i].is_ascii_digit() || !text.is_char_boundary(i) {
            i += 1;
            continue;
        }
        let prev = text[..i].chars().next_back();
        if prev.is_some_and(|c| c.is_alphabetic() || c.is_ascii_digit()) {
            while i < b.len() && b[i].is_ascii_alphanumeric() {
                i += 1;
            }
            continue;
        }
        match literal_at(text, i, lang) {
            Some((q, d, end)) => {
                let neg = matches!(prev, Some('-' | '−')) && {
                    let before = &text[..i - prev.map_or(0, char::len_utf8)];
                    !before.chars().next_back().is_some_and(|c| c.is_alphanumeric())
                };
                let start = if neg { i - prev.map_or(0, char::len_utf8) } else { i };
                out.push((if neg { -q } else { q }, d, start, end));
                i = end;
            }
            None => {
                while i < b.len() && (b[i].is_ascii_digit() || matches!(b[i], b'.' | b',')) {
                    i += 1;
                }
            }
        }
    }
    out
}

impl Validator for ArithClaimValidator {
    fn name(&self) -> &str {
        "arith_recompute"
    }

    fn validate(&self, _class: TaskClass, req: &NormalizedRequest, out: &StepOutput) -> Verdict {
        let text = out.output.to_text();
        let lang = match req.language {
            Language::Ru | Language::En => req.language,
            _ => detect_language(&text),
        };
        let cs = claims(&text, lang);
        if let Some(bad) = cs.iter().find(|c| !c.holds) {
            return Verdict::Fail(format!(
                "claim `{} = {}` is wrong: {} = {}",
                bad.expr, bad.claimed, bad.expr, bad.actual
            ));
        }
        // A request the arithmetic module solves exactly: check the final number.
        if !out.executor.starts_with("algo.")
            && let Ok(a) = arith::solve(&Input::with_language(&req.text, req.language))
            && !a.is_error
            && let (Some(exp), Some((got, decimals))) = (answer_value(&a.text), final_number(&text, lang))
        {
            let ok = exp == got || (decimals > 0 && close(&exp, &got, decimals));
            return if ok {
                Verdict::Pass
            } else {
                Verdict::Fail(format!("the exact result is {}, the answer says {}", a.text, num::format_exact(&got)))
            };
        }
        if cs.is_empty() { Verdict::Unknown } else { Verdict::Pass }
    }
}

// ---------------------------------------------------------------------------------------
// Language

/// The answer must be in the request language (or the explicitly requested one).
#[derive(Debug, Clone, Copy, Default)]
pub struct LanguageValidator;

/// Language explicitly requested for the answer, `Some(None)` when the request names a
/// language in a way we do not interpret, `None` when it names none.
fn requested_language(folded: &str) -> Option<Option<Language>> {
    const EN: [&str; 8] = [
        "ответь на английском",
        "отвечай на английском",
        "ответь по-английски",
        "отвечай по-английски",
        "answer in english",
        "reply in english",
        "respond in english",
        "write in english",
    ];
    const RU: [&str; 8] = [
        "ответь на русском",
        "отвечай на русском",
        "ответь по-русски",
        "отвечай по-русски",
        "answer in russian",
        "reply in russian",
        "respond in russian",
        "write in russian",
    ];
    match (has(folded, &EN), has(folded, &RU)) {
        (true, false) => return Some(Some(Language::En)),
        (false, true) => return Some(Some(Language::Ru)),
        (true, true) => return Some(None),
        _ => {}
    }
    let names = [
        "английск",
        "русск",
        "казахск",
        "немецк",
        "французск",
        "испанск",
        "китайск",
        "english",
        "russian",
        "kazakh",
        "german",
        "french",
        "spanish",
        "chinese",
        "переве",
        "translat",
    ];
    has(folded, &names).then_some(None)
}

/// Prose of an answer: code blocks, inline code, URLs and e-mails removed.
fn prose(text: &str) -> String {
    let mut s = String::new();
    for (i, part) in text.split("```").enumerate() {
        if i % 2 == 0 {
            s.push_str(part);
            s.push(' ');
        }
    }
    let s: String = s.split('`').enumerate().filter(|(i, _)| i % 2 == 0).map(|(_, p)| p).collect::<Vec<_>>().join(" ");
    s.split_whitespace()
        .filter(|w| !w.contains("://") && !w.contains('@') && !w.starts_with("www."))
        .collect::<Vec<_>>()
        .join(" ")
}

impl Validator for LanguageValidator {
    fn name(&self) -> &str {
        "language_match"
    }

    fn validate(&self, class: TaskClass, req: &NormalizedRequest, out: &StepOutput) -> Verdict {
        if matches!(class, TaskClass::Translate | TaskClass::Code) {
            return Verdict::Unknown;
        }
        let expected = match requested_language(&fold(&req.text)) {
            Some(Some(l)) => l,
            Some(None) => return Verdict::Unknown,
            None => req.language,
        };
        if !matches!(expected, Language::Ru | Language::En) {
            return Verdict::Unknown;
        }
        let p = prose(&out.output.to_text());
        if p.chars().filter(|c| c.is_alphabetic()).count() < 3 {
            return Verdict::Unknown;
        }
        match detect_language(&p) {
            Language::Unknown => Verdict::Unknown,
            got if got == expected => Verdict::Pass,
            got => Verdict::Fail(format!("the request is in {expected:?}, the answer is in {got:?}")),
        }
    }
}

// ---------------------------------------------------------------------------------------
// Format / length

/// Explicit format and length constraints stated in the request.
#[derive(Debug, Clone, Copy, Default)]
pub struct FormatValidator;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Constraint {
    MaxWords(usize),
    ExactWords(usize),
    MaxChars(usize),
    MaxSentences(usize),
    ExactSentences(usize),
    YesNo { only: bool },
    NumberOnly,
    JsonOnly,
    ListItems(usize),
}

struct Rule {
    re: Regex,
    make: fn(usize) -> Constraint,
}

static RULES: LazyLock<Vec<Rule>> = LazyLock::new(|| {
    let r = |p: &str, make: fn(usize) -> Constraint| Rule { re: Regex::new(p).expect("valid rule regex"), make };
    vec![
        r(
            r"(?:не более|не больше|максимум|не длиннее|не превышая|до|в пределах|уложись в|уложиться в)\s+(\d+)\s+слов",
            Constraint::MaxWords,
        ),
        r(r"ровно\s+(\d+)\s+слов", Constraint::ExactWords),
        r(
            r"(?:at most|no more than|not more than|maximum of|max\.?|maximum|up to|within)\s+(\d+)\s+words",
            Constraint::MaxWords,
        ),
        r(r"in\s+(\d+)\s+words\s+or\s+(?:less|fewer)", Constraint::MaxWords),
        r(r"(?:under|fewer than|less than)\s+(\d+)\s+words", |n| Constraint::MaxWords(n.saturating_sub(1))),
        r(r"exactly\s+(\d+)\s+words", Constraint::ExactWords),
        r(
            r"(?:не более|не больше|максимум|не длиннее|до|в пределах|уложись в|уложиться в)\s+(\d+)\s+(?:символ|знак)",
            Constraint::MaxChars,
        ),
        r(
            r"(?:at most|no more than|not more than|maximum of|max\.?|maximum|up to|within)\s+(\d+)\s+(?:characters|chars)",
            Constraint::MaxChars,
        ),
        r(r"(?:under|fewer than|less than)\s+(\d+)\s+(?:characters|chars)", |n| {
            Constraint::MaxChars(n.saturating_sub(1))
        }),
        r(r"(?:не более|не больше|максимум|до)\s+(\d+)\s+предложени", Constraint::MaxSentences),
        r(r"(?:at most|no more than|not more than|up to|maximum of)\s+(\d+)\s+sentences", Constraint::MaxSentences),
        r(r"(?:ровно|в)\s+(\d+)\s+предложени", Constraint::ExactSentences),
        r(r"(?:exactly|in)\s+(\d+)\s+sentences", Constraint::ExactSentences),
        r(r"(?:из|в)\s+(\d+)\s+пункт", Constraint::ListItems),
        r(r"(\d+)\s+(?:bullet points|bullets|bullet-points)", Constraint::ListItems),
        r(r"list of\s+(\d+)\s+items", Constraint::ListItems),
    ]
});

/// Constraints stated in a request.
pub fn constraints(request: &str) -> Vec<Constraint> {
    let f = fold(request);
    let mut out = Vec::new();
    for rule in RULES.iter() {
        for cap in rule.re.captures_iter(&f) {
            if let Some(n) = cap.get(1).and_then(|m| m.as_str().parse::<usize>().ok()) {
                let c = (rule.make)(n);
                if !out.contains(&c) {
                    out.push(c);
                }
            }
        }
    }
    if has(&f, &["одним словом", "одно слово", "in one word", "in a single word", "one-word answer", "one word answer"])
    {
        out.push(Constraint::ExactWords(1));
    }
    if has(
        &f,
        &["одним предложением", "в одном предложении", "in one sentence", "in a single sentence", "one-sentence"],
    ) {
        out.push(Constraint::ExactSentences(1));
    }
    if has(&f, &["да или нет", "\"да\" или \"нет\"", "«да» или «нет»", "yes or no", "\"yes\" or \"no\""])
    {
        let only = has(&f, &["только", "only", "just "]);
        out.push(Constraint::YesNo { only });
    }
    if has(
        &f,
        &[
            "только число",
            "только цифру",
            "только цифрой",
            "только числом",
            "одним числом",
            "just the number",
            "only the number",
            "number only",
            "only a number",
            "just a number",
            "with a number only",
            "with just a number",
            "only with a number",
        ],
    ) {
        out.push(Constraint::NumberOnly);
    }
    if has(
        &f,
        &[
            "в формате json",
            "в виде json",
            "верни json",
            "ответ в json",
            "только json",
            "as json",
            "in json format",
            "return json",
            "respond with json",
            "respond in json",
            "answer in json",
            "output json",
            "only json",
            "json only",
        ],
    ) {
        out.push(Constraint::JsonOnly);
    }
    out
}

fn word_count(s: &str) -> usize {
    s.unicode_words().count()
}

fn sentence_count(s: &str) -> usize {
    static END: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[.!?…]+\s+").expect("valid regex"));
    // A boundary is a terminator followed by whitespace and an upper-case letter or digit
    // ("т. е. это" stays one sentence).
    let mut n = 1;
    for m in END.find_iter(s.trim()) {
        if s.trim()[m.end()..].starts_with(|c: char| c.is_uppercase() || c.is_ascii_digit()) {
            n += 1;
        }
    }
    if s.trim().is_empty() { 0 } else { n }
}

fn list_items(s: &str) -> usize {
    static ITEM: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\s*(?:[-*•–]|\d+[.)])\s+\S").expect("valid regex"));
    s.lines().filter(|l| ITEM.is_match(l)).count()
}

fn is_number_only(s: &str) -> bool {
    static NUM: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"^[-−+]?(?:\d{1,3}(?:[ \u{a0}]\d{3})+|\d+)(?:[.,]\d+)?(?:/\d+)?\s?%?$").expect("valid regex")
    });
    NUM.is_match(s.trim().trim_end_matches('.'))
}

/// Check one constraint; `Err(reason)` on violation.
pub fn check(c: &Constraint, output: &str) -> Result<(), String> {
    let t = output.trim();
    match *c {
        Constraint::MaxWords(n) => {
            let w = word_count(t);
            if w <= n { Ok(()) } else { Err(format!("{w} words, at most {n} allowed")) }
        }
        Constraint::ExactWords(n) => {
            let w = word_count(t);
            if w == n { Ok(()) } else { Err(format!("{w} words, exactly {n} required")) }
        }
        Constraint::MaxChars(n) => {
            let k = t.graphemes(true).count();
            if k <= n { Ok(()) } else { Err(format!("{k} characters, at most {n} allowed")) }
        }
        Constraint::MaxSentences(n) => {
            let k = sentence_count(t);
            if k <= n { Ok(()) } else { Err(format!("{k} sentences, at most {n} allowed")) }
        }
        Constraint::ExactSentences(n) => {
            let k = sentence_count(t);
            if k == n { Ok(()) } else { Err(format!("{k} sentences, exactly {n} required")) }
        }
        Constraint::YesNo { only } => {
            let f = fold(t);
            let words: Vec<&str> = f.unicode_words().collect();
            let first_ok = words.first().is_some_and(|w| matches!(*w, "да" | "нет" | "yes" | "no"));
            if !first_ok {
                Err("the answer does not start with yes/no".into())
            } else if only && words.len() != 1 {
                Err("only yes/no was requested".into())
            } else {
                Ok(())
            }
        }
        Constraint::NumberOnly => {
            if is_number_only(t) {
                Ok(())
            } else {
                Err("only a number was requested".into())
            }
        }
        Constraint::JsonOnly => output_json(t).map(|_| ()).map_err(|e| format!("not a JSON document: {e}")),
        Constraint::ListItems(n) => {
            let k = list_items(t);
            if k == n { Ok(()) } else { Err(format!("{k} list items, {n} required")) }
        }
    }
}

impl Validator for FormatValidator {
    fn name(&self) -> &str {
        "format_length"
    }

    fn validate(&self, _class: TaskClass, req: &NormalizedRequest, out: &StepOutput) -> Verdict {
        let cs = constraints(&req.text);
        if cs.is_empty() {
            return Verdict::Unknown;
        }
        let text = out.output.to_text();
        let errs: Vec<String> = cs.iter().filter_map(|c| check(c, &text).err()).collect();
        if errs.is_empty() { Verdict::Pass } else { Verdict::Fail(errs.join("; ")) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nano_core::normalize::normalize;
    use nano_core::{HardwareProfile, Output, Request};

    fn req(text: &str) -> NormalizedRequest {
        normalize(Request::prompt(text), &HardwareProfile::B.limits())
    }

    fn out(text: &str) -> StepOutput {
        StepOutput {
            output: Output::Text(text.into()),
            executor: "llm.fast".into(),
            confidence: 0.5,
            model: None,
            gen_stats: None,
            elapsed_ms: 0.0,
        }
    }

    fn v(val: &dyn Validator, class: TaskClass, q: &str, a: &str) -> Verdict {
        val.validate(class, &req(q), &out(a))
    }

    #[test]
    fn arith_claims() {
        let c = claims("Сначала 12 * 3 = 36, затем 36 + 4 = 41.", Language::Ru);
        assert_eq!(c.len(), 2);
        assert!(c[0].holds && !c[1].holds);
        assert!(claims("x + 3 = 7, f(2) = 5, 2x = 4, v1.2 = 3", Language::En).is_empty());
        assert!(
            claims("10/3 = 3.33 and 1/3 = 0.333... and 7/2 = 3.5 and 1/4 = 1/4", Language::En).iter().all(|c| c.holds)
        );
        assert!(!claims("0.1 + 0.2 = 0.30000000000000004", Language::En)[0].holds);
        assert!(!claims("10/3 = 3", Language::En)[0].holds);
        assert!(claims("a == 2 + 2, 2 + 2 >= 3, 2 + 2 = 2 + 2", Language::En).is_empty());
        assert!(claims("2 + 2 = 4 яблока", Language::Ru)[0].holds);
    }

    #[test]
    fn arith_validator() {
        let a = ArithClaimValidator;
        assert_eq!(v(&a, TaskClass::Arith, "сколько будет 17*23", "17*23 = 391"), Verdict::Pass);
        assert!(matches!(v(&a, TaskClass::Arith, "сколько будет 17*23", "Ответ: 381"), Verdict::Fail(_)));
        assert_eq!(v(&a, TaskClass::Arith, "10/3", "≈ 3.33"), Verdict::Pass);
        assert_eq!(v(&a, TaskClass::Arith, "what is 15% of 80", "15% of 80 is 12."), Verdict::Pass);
        assert!(matches!(v(&a, TaskClass::MathWord, "Задача", "3 * 4 = 13, итого 13"), Verdict::Fail(_)));
        assert_eq!(v(&a, TaskClass::ChatSimple, "привет", "Привет! Как дела?"), Verdict::Unknown);
    }

    #[test]
    fn json_schema() {
        let s = r#"{"type":"object","required":["name"],"properties":{"name":{"type":"string"}}}"#;
        let q = format!("Извлеки имя и верни JSON по схеме {s}");
        let j = JsonSchemaValidator::from_request();
        assert_eq!(v(&j, TaskClass::ExtractStructured, &q, "```json\n{\"name\": \"Ann\"}\n```"), Verdict::Pass);
        assert!(matches!(v(&j, TaskClass::ExtractStructured, &q, "{\"name\": 5}"), Verdict::Fail(_)));
        assert!(matches!(v(&j, TaskClass::ExtractStructured, &q, "Имя: Ann"), Verdict::Fail(_)));
        let check = format!("Проверь JSON {{\"a\":1}} по схеме {s}");
        assert_eq!(v(&j, TaskClass::JsonOps, &check, "Не соответствует схеме."), Verdict::Unknown);
        assert_eq!(v(&j, TaskClass::ChatSimple, "привет", "{}"), Verdict::Unknown);
        let fixed = JsonSchemaValidator::with_schema(s).unwrap();
        assert_eq!(v(&fixed, TaskClass::ExtractStructured, "x", "{\"name\":\"B\"}"), Verdict::Pass);
        assert!(JsonSchemaValidator::with_schema(r#"{"unevaluatedProperties":false}"#).is_err());
    }

    #[test]
    fn language() {
        let l = LanguageValidator;
        assert_eq!(v(&l, TaskClass::ChatSimple, "Как дела?", "Хорошо, спасибо!"), Verdict::Pass);
        assert!(matches!(v(&l, TaskClass::ChatSimple, "Как дела?", "Fine, thanks!"), Verdict::Fail(_)));
        assert_eq!(v(&l, TaskClass::ChatSimple, "Как дела? Ответь на английском", "Fine, thanks!"), Verdict::Pass);
        assert_eq!(v(&l, TaskClass::Translate, "Переведи: hello", "привет"), Verdict::Unknown);
        assert_eq!(v(&l, TaskClass::Arith, "2+2", "4"), Verdict::Unknown);
        assert_eq!(v(&l, TaskClass::Code, "Напиши функцию", "fn main() {}"), Verdict::Unknown);
        assert_eq!(
            v(
                &l,
                TaskClass::ChatSimple,
                "Что такое Rust?",
                "Rust — язык. ```fn main() { println!(\"hello world\") }```"
            ),
            Verdict::Pass
        );
    }

    #[test]
    fn format() {
        let f = FormatValidator;
        assert_eq!(v(&f, TaskClass::Summarize, "Перескажи не более 5 слов", "Кот спит на диване."), Verdict::Pass);
        assert!(matches!(
            v(&f, TaskClass::Summarize, "Summarize in at most 3 words", "The cat sleeps on the sofa."),
            Verdict::Fail(_)
        ));
        assert_eq!(v(&f, TaskClass::ChatSimple, "Столица Франции? Ответь одним словом", "Париж."), Verdict::Pass);
        assert_eq!(v(&f, TaskClass::Classify, "Это спам? Ответь только да или нет", "Нет"), Verdict::Pass);
        assert!(matches!(
            v(&f, TaskClass::Classify, "Это спам? Ответь только да или нет", "Нет, это не спам"),
            Verdict::Fail(_)
        ));
        assert_eq!(v(&f, TaskClass::MathWord, "Сколько яблок? Только число", "12"), Verdict::Pass);
        assert!(matches!(
            v(&f, TaskClass::MathWord, "How many? Answer with a number only", "There are 12."),
            Verdict::Fail(_)
        ));
        assert_eq!(v(&f, TaskClass::ExtractStructured, "Return JSON only", "{\"a\": 1}"), Verdict::Pass);
        assert_eq!(v(&f, TaskClass::Summarize, "Дай 3 bullet points", "- a\n- b\n- c"), Verdict::Pass);
        assert_eq!(v(&f, TaskClass::Summarize, "Опиши одним предложением", "Это кот, т. е. животное."), Verdict::Pass);
        assert!(matches!(v(&f, TaskClass::Summarize, "In one sentence", "A cat. It sleeps."), Verdict::Fail(_)));
        assert_eq!(v(&f, TaskClass::ChatSimple, "Привет", "Привет!"), Verdict::Unknown);
        assert_eq!(constraints("Write under 100 words"), vec![Constraint::MaxWords(99)]);
    }

    /// A Unicode minus right after the claimed literal (found by `cargo fuzz`, used to panic).
    #[test]
    fn claim_followed_by_unicode_minus() {
        assert!(claims("how much is 11.25 · 5.42 / (49=8 − 590)", Language::En).is_empty());
        assert!(claims("10 − 4 = 6 − 1", Language::En).is_empty());
        let c = claims("10 − 4 = 6 − x", Language::En);
        assert_eq!(c.len(), 1, "{c:?}");
    }

    /// Offsets shifted by Unicode case mapping must not panic (found by `cargo fuzz`).
    #[test]
    fn schema_phrase_with_shifted_offsets() {
        // The last "схем" sits right after `Ⱥ` (2 bytes, 3 bytes lowercased), so its offset in
        // the lowercase copy is not a char boundary of the original.
        let q = "Верни JSON согласно схеме {\"type\":\"object\"} Ⱥсхемаẞ {}";
        let v = JsonSchemaValidator::from_request().validate(TaskClass::ExtractStructured, &req(q), &out("{}"));
        assert_eq!(v, Verdict::Unknown);
    }
}
