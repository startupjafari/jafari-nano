//! Exact arithmetic over big rationals.
//!
//! Pipeline: fold → lex → number words → politeness/filler words → rounding directive →
//! templates (percentages, "сложи A и B", ...) → operator words → expression parser → eval.
//! The whole input must be consumed; any leftover word or symbol means `NotApplicable`.
//!
//! Deliberate refusals (ambiguous inputs): `-2^2`, `2^3^2`, implicit multiplication
//! `2(3+4)`, `%` between numbers (`15 % 4`), `X + P%`, dashes `–`/`—`, `a:b` without
//! spaces (time), date/phone-like chains (`2/3/2024`, `8-800-555`), leading zeros,
//! word operators of different precedence mixed (`два плюс три умножить на четыре`),
//! word powers/roots combined with other operations, negative operands of `mod`, `0^0`.

use crate::common::{AlgoResult, Answer, Input, Module, NotApplicable, fold, na, refuse};
use crate::num::{self, Q, Scan};
use crate::words;
use nano_core::Language;
use num_bigint::BigInt;
use num_traits::{One, Signed, ToPrimitive, Zero};

const M: Module = Module::Arith;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Op {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Mod,
}

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Num(Q),
    Op(Op),
    LParen,
    RParen,
    Bang,
    Percent,
    Root(u32),
    Comma,
    Colon,
    Word(String),
}

#[derive(Debug, Clone, PartialEq)]
struct T {
    tok: Tok,
    /// Written as a word ("плюс", "двадцать").
    verbal: bool,
}

impl T {
    fn sym(tok: Tok) -> Self {
        T { tok, verbal: false }
    }
    fn word(&self) -> Option<&str> {
        match &self.tok {
            Tok::Word(w) => Some(w),
            _ => None,
        }
    }
    fn num(&self) -> Option<&Q> {
        match &self.tok {
            Tok::Num(q) => Some(q),
            _ => None,
        }
    }
}

/// Public entry: solve an arithmetic request.
pub fn solve(input: &Input<'_>) -> AlgoResult {
    let folded = fold(input.text);
    let s = strip_end(&folded);
    if !s.bytes().any(|c| c.is_ascii_digit()) && !has_number_word(s) {
        return Err(na("no numbers"));
    }
    check_date_phone_like(s)?;
    let toks = lex(s, input.detected)?;
    let toks = number_words(toks)?;
    let toks = strip_politeness(toks);
    let toks = strip_fillers(toks);
    if toks.is_empty() {
        return Err(na("empty expression"));
    }
    let (toks, places) = rounding_directive(toks)?;
    if let Some(res) = templates(&toks) {
        let (value, suffix) = res?;
        return finish(input, value, places, suffix);
    }
    let toks = operator_words(toks);
    let recognized = toks.iter().any(|t| matches!(t.tok, Tok::Op(_) | Tok::Root(_) | Tok::Bang))
        && toks.iter().any(|t| t.num().is_some());
    if let Some(w) = toks.iter().find_map(|t| t.word()) {
        return Err(NotApplicable { reason: format!("unexpected word `{w}` in an expression"), recognized: false });
    }
    let mut p = Parser { t: &toks, i: 0 };
    let node = p.expr().map_err(|e| NotApplicable { recognized, ..e })?;
    if p.i != toks.len() {
        let reason = match &toks[p.i].tok {
            Tok::LParen | Tok::Root(_) => "implicit multiplication is ambiguous (write `*`)".to_string(),
            Tok::Num(_) => "two numbers without an operator".to_string(),
            Tok::Percent => "`%` here is ambiguous (percent or remainder)".to_string(),
            other => format!("unexpected `{other:?}`"),
        };
        return Err(NotApplicable { reason, recognized });
    }
    check_verbal_mix(&node)?;
    if !node.has_operation() && places.is_none() {
        return Err(na("a bare number is not a calculation"));
    }
    match eval(&node) {
        Ok(v) => finish(input, Ev::Value(v), places, Suffix::None),
        Err(EvalErr::DivZero) => finish(input, Ev::DivZero, places, Suffix::None),
        Err(EvalErr::Inexact) => {
            if let (Some(pl), Node::Root { n, x, .. }) = (places, node.unparen()) {
                let xv = eval(x).map_err(|_| refuse("root operand cannot be evaluated exactly"))?;
                if xv.is_negative() {
                    return Err(refuse("even root of a negative number is not real"));
                }
                let s = num::root_places(&xv, *n, pl).ok_or_else(|| refuse("root cannot be computed"))?;
                return Ok(Answer::text(M, s));
            }
            Err(refuse("the result is irrational; ask for a precision (e.g. \"to 5 decimal places\")"))
        }
        Err(EvalErr::Refuse(r)) => Err(refuse(r)),
    }
}

/// Evaluate a purely symbolic expression (`(2 + 3) * 4`, `10 / 4`) exactly. Words, templates
/// and rounding directives are not accepted; division by zero and irrational results are
/// refusals. Used by the claim re-computation validator.
pub fn evaluate(expr: &str, lang: Language) -> Result<Q, NotApplicable> {
    let folded = fold(expr);
    let s = folded.trim();
    if !s.bytes().any(|c| c.is_ascii_digit()) {
        return Err(na("no numbers"));
    }
    check_date_phone_like(s)?;
    let toks = lex(s, lang)?;
    if toks.iter().any(|t| t.word().is_some()) {
        return Err(na("words in a symbolic expression"));
    }
    let mut p = Parser { t: &toks, i: 0 };
    let node = p.expr()?;
    if p.i != toks.len() {
        return Err(na("trailing tokens"));
    }
    if !node.has_operation() {
        return Err(na("no operation"));
    }
    check_verbal_mix(&node)?;
    eval(&node).map_err(|e| match e {
        EvalErr::DivZero => refuse("division by zero"),
        EvalErr::Inexact => refuse("irrational result"),
        EvalErr::Refuse(r) => refuse(r),
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Suffix {
    None,
    Percent,
}

enum Ev {
    Value(Q),
    DivZero,
}

fn finish(input: &Input<'_>, v: Ev, places: Option<u32>, suffix: Suffix) -> AlgoResult {
    let v = match v {
        Ev::Value(v) => v,
        Ev::DivZero => {
            return Ok(Answer::error(
                M,
                input
                    .lang
                    .pick("Деление на ноль: значение не определено.", "Division by zero: the result is undefined."),
            ));
        }
    };
    if num::too_big(&v) {
        return Err(refuse("the result is too large to print"));
    }
    let text = match places {
        Some(p) => num::round_places(&v, p),
        None => num::format_exact(&v),
    };
    if suffix == Suffix::Percent {
        // `25%`, `100/3% = 33.(3)%`, `100/97% = 1.030927835…%`.
        return Ok(match text.split_once(" = ") {
            Some((frac, dec)) => Answer::text(M, format!("{frac}% = {dec}%")),
            None => Answer::text(M, format!("{text}%")).with_bare(text),
        });
    }
    Ok(Answer::text(M, text))
}

fn has_number_word(s: &str) -> bool {
    s.split(|c: char| !c.is_alphabetic() && c != '-').any(|w| !w.is_empty() && words::is_number_word(w))
}

/// Remove trailing `?`, `.`, `=`, whitespace (`2+2 = ?`).
fn strip_end(s: &str) -> &str {
    let mut s = s.trim();
    loop {
        let t = s.trim_end_matches(['?', '.', '…', ' ']).trim_end();
        let t = t.strip_suffix('=').unwrap_or(t).trim_end();
        if t.len() == s.len() {
            return s;
        }
        s = t;
    }
}

/// Refuse inputs that look like dates, times, phone numbers or codes.
fn check_date_phone_like(s: &str) -> Result<(), NotApplicable> {
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if !b[i].is_ascii_digit() || (i > 0 && b[i - 1].is_ascii_digit()) {
            i += 1;
            continue;
        }
        // Fraction digits (`10.05`) and thousands groups (`1 000`) are not new numbers.
        let continues = i >= 2
            && b[i - 2].is_ascii_digit()
            && (matches!(b[i - 1], b'.' | b',')
                || (b[i - 1] == b' ' && b[i..].iter().take_while(|c| c.is_ascii_digit()).count() == 3));
        if continues {
            while i < b.len() && b[i].is_ascii_digit() {
                i += 1;
            }
            continue;
        }
        // A run of digit groups joined by one repeated separator with no spaces.
        let mut groups = vec![];
        let mut j = i;
        let mut sep: Option<u8> = None;
        loop {
            let start = j;
            while j < b.len() && b[j].is_ascii_digit() {
                j += 1;
            }
            groups.push(j - start);
            if j + 1 < b.len()
                && matches!(b[j], b'-' | b'/')
                && b[j + 1].is_ascii_digit()
                && sep.is_none_or(|x| x == b[j])
            {
                sep = Some(b[j]);
                j += 1;
            } else {
                break;
            }
        }
        if groups.len() >= 3 {
            return Err(na("looks like a date, phone number or code, not an expression"));
        }
        // Leading zeros (`03`, `007`) suggest dates/codes.
        if b[i] == b'0' && groups[0] > 1 {
            return Err(na("number with a leading zero looks like a date or a code"));
        }
        i = j.max(i + 1);
    }
    Ok(())
}

fn lex(s: &str, lang: Language) -> Result<Vec<T>, NotApplicable> {
    let mut out: Vec<T> = Vec::new();
    let chars: Vec<(usize, char)> = s.char_indices().collect();
    let mut k = 0;
    while k < chars.len() {
        let (i, c) = chars[k];
        let prev_space = k == 0 || chars[k - 1].1.is_whitespace();
        let next = chars.get(k + 1).map(|x| x.1);
        match c {
            c if c.is_whitespace() => {
                k += 1;
                continue;
            }
            '0'..='9' => {
                let (q, len) = match num::scan_number(&s[i..], lang, true) {
                    Scan::Num(q, len) => (q, len),
                    Scan::Ambiguous(r) => return Err(refuse(r)),
                };
                let end = i + len;
                if let Some(nc) = s[end..].chars().next() {
                    if nc.is_alphabetic() {
                        return Err(na("a number glued to letters (units? codes?)"));
                    }
                    if nc == ':' && s[end + 1..].starts_with(|c: char| c.is_ascii_digit()) {
                        return Err(na("looks like a time of day"));
                    }
                }
                out.push(T::sym(Tok::Num(q)));
                while k < chars.len() && chars[k].0 < end {
                    k += 1;
                }
                continue;
            }
            '+' => out.push(T::sym(Tok::Op(Op::Add))),
            '-' | '−' => out.push(T::sym(Tok::Op(Op::Sub))),
            '*' => {
                if next == Some('*') {
                    out.push(T::sym(Tok::Op(Op::Pow)));
                    k += 1;
                } else {
                    out.push(T::sym(Tok::Op(Op::Mul)));
                }
            }
            '×' | '·' | '∙' | '⋅' | '✕' => out.push(T::sym(Tok::Op(Op::Mul))),
            '/' | '÷' | '∕' => out.push(T::sym(Tok::Op(Op::Div))),
            '^' => out.push(T::sym(Tok::Op(Op::Pow))),
            '(' => out.push(T::sym(Tok::LParen)),
            ')' => out.push(T::sym(Tok::RParen)),
            '!' => out.push(T::sym(Tok::Bang)),
            '%' => out.push(T::sym(Tok::Percent)),
            '√' => out.push(T::sym(Tok::Root(2))),
            '∛' => out.push(T::sym(Tok::Root(3))),
            '∜' => out.push(T::sym(Tok::Root(4))),
            ',' => out.push(T::sym(Tok::Comma)),
            ':' => {
                let next_space = next.is_none_or(|c| c.is_whitespace());
                if prev_space && next_space && !out.is_empty() {
                    out.push(T::sym(Tok::Op(Op::Div)));
                } else {
                    out.push(T::sym(Tok::Colon));
                }
            }
            '–' | '—' => return Err(refuse("a dash is ambiguous (minus or range)")),
            '=' => return Err(na("contains `=`: an equation or a claim, not a calculation")),
            c if c.is_alphabetic() => {
                let mut j = k;
                while j < chars.len() {
                    let ch = chars[j].1;
                    if ch.is_alphabetic()
                        || (matches!(ch, '-' | '\'' | '’')
                            && j + 1 < chars.len()
                            && chars[j + 1].1.is_alphabetic()
                            && j > k)
                    {
                        j += 1;
                    } else {
                        break;
                    }
                }
                let end = chars.get(j).map(|x| x.0).unwrap_or(s.len());
                let w = s[i..end].replace('’', "'");
                // Abbreviation dot: "тыс.", "млн."
                if chars.get(j).map(|x| x.1) == Some('.') && words::scale_word(&w).is_some() {
                    j += 1;
                }
                out.push(T::sym(Tok::Word(w)));
                k = j;
                continue;
            }
            _ => return Err(na(format!("unsupported character `{c}`"))),
        }
        k += 1;
    }
    Ok(out)
}

/// Number words → numbers; "5 тысяч" → 5000; "в 3 степени" handled later.
fn number_words(toks: Vec<T>) -> Result<Vec<T>, NotApplicable> {
    let mut out: Vec<T> = Vec::with_capacity(toks.len());
    let mut i = 0;
    while i < toks.len() {
        if toks[i].word().is_some() {
            let run: Vec<&str> = toks[i..].iter().map_while(|t| t.word()).collect();
            // Scale after a digit literal: "5 тысяч".
            if let (Some(scale), Some(prev)) = (words::scale_word(run[0]), out.last_mut())
                && let Tok::Num(q) = &mut prev.tok
                && !prev.verbal
            {
                *q = &*q * Q::from_integer(BigInt::from(scale));
                i += 1;
                continue;
            }
            if let Some((v, used)) = words::parse(&run) {
                if out.last().is_some_and(|t| t.num().is_some()) {
                    return Err(refuse("two numbers in a row"));
                }
                out.push(T { tok: Tok::Num(num::int(v as i64)), verbal: true });
                i += used;
                if toks.get(i).and_then(T::word).is_some_and(words::is_number_word) {
                    return Err(refuse("malformed number words"));
                }
                continue;
            }
        }
        out.push(toks[i].clone());
        i += 1;
    }
    Ok(out)
}

fn is_word(t: Option<&T>, w: &str) -> bool {
    t.and_then(T::word) == Some(w)
}

/// Does `toks[i..]` start with the word sequence `seq`? Returns the index after it.
fn seq_at(toks: &[T], i: usize, seq: &[&str]) -> Option<usize> {
    for (k, w) in seq.iter().enumerate() {
        if !is_word(toks.get(i + k), w) {
            return None;
        }
    }
    Some(i + seq.len())
}

fn first_seq(toks: &[T], i: usize, seqs: &[&[&str]]) -> Option<usize> {
    seqs.iter().find_map(|s| seq_at(toks, i, s))
}

fn strip_politeness(mut toks: Vec<T>) -> Vec<T> {
    const P: [&str; 3] = ["пожалуйста", "please", "плиз"];
    while toks.first().and_then(T::word).is_some_and(|w| P.contains(&w)) {
        toks.remove(0);
        if matches!(toks.first().map(|t| &t.tok), Some(Tok::Comma)) {
            toks.remove(0);
        }
    }
    while toks.last().and_then(T::word).is_some_and(|w| P.contains(&w)) {
        toks.pop();
        if matches!(toks.last().map(|t| &t.tok), Some(Tok::Comma)) {
            toks.pop();
        }
    }
    toks
}

const FILLERS: &[&[&str]] = &[
    &["сколько", "будет"],
    &["сколько", "это", "будет"],
    &["сколько", "это"],
    &["чему", "равно"],
    &["чему", "равна"],
    &["чему", "равен"],
    &["вычисли"],
    &["вычислите"],
    &["вычислить"],
    &["посчитай"],
    &["посчитайте"],
    &["посчитать"],
    &["подсчитай"],
    &["рассчитай"],
    &["рассчитайте"],
    &["найди", "значение", "выражения"],
    &["найдите", "значение", "выражения"],
    &["найди", "значение"],
    &["найдите", "значение"],
    &["значение", "выражения"],
    &["реши", "пример"],
    &["решите", "пример"],
    &["what", "is", "the", "value", "of"],
    &["what", "is"],
    &["what's"],
    &["whats"],
    &["how", "much", "is"],
    &["calculate"],
    &["compute"],
    &["evaluate"],
    &["work", "out"],
    &["find", "the", "value", "of"],
    &["the", "value", "of"],
    // Bare "найди"/"find" last, after the longer phrases that start with them.
    &["найди"],
    &["найдите"],
    &["find"],
];

fn strip_fillers(mut toks: Vec<T>) -> Vec<T> {
    let mut i = first_seq(&toks, 0, FILLERS).unwrap_or(0);
    if i == 0
        && is_word(toks.first(), "сколько")
        && !toks.get(1).and_then(T::word).is_some_and(|w| w.starts_with("процент"))
    {
        i = 1;
    }
    if i > 0 && matches!(toks.get(i).map(|t| &t.tok), Some(Tok::Comma | Tok::Colon)) {
        i += 1;
    }
    toks.drain(..i);
    // Trailing "равно", "будет", "equals".
    const TRAIL: [&str; 4] = ["равно", "будет", "equals", "equal"];
    if toks.len() > 1 && toks.last().and_then(T::word).is_some_and(|w| TRAIL.contains(&w)) {
        toks.pop();
    }
    toks
}

/// Detect "округли ... до N знаков", "... to N decimal places" etc. Returns the remaining
/// tokens and the number of decimal places.
fn rounding_directive(mut toks: Vec<T>) -> Result<(Vec<T>, Option<u32>), NotApplicable> {
    let prefix = first_seq(&toks, 0, &[&["округли"], &["округлите"], &["округлить"], &["round"]]);
    let n = toks.len();
    let mut found: Option<(usize, u32)> = None;
    // Scan every possible suffix start after the prefix ("round to 2 decimal places" must not
    // let the suffix swallow the prefix).
    for start in prefix.unwrap_or(0)..n {
        if let Some(pl) = rounding_suffix(&toks[start..], prefix.is_some()) {
            found = Some((start, pl));
            break;
        }
    }
    match (prefix, found) {
        (Some(_), None) => Err(refuse("rounding requested without a precision")),
        (p, Some((start, pl))) => {
            toks.truncate(start);
            if matches!(toks.last().map(|t| &t.tok), Some(Tok::Comma)) {
                toks.pop();
            }
            if let Some(p) = p {
                toks.drain(..p);
            }
            if toks.is_empty() {
                return Err(na("nothing to round"));
            }
            Ok((toks, Some(pl)))
        }
        (None, None) => Ok((toks, None)),
    }
}

/// Matches a complete rounding suffix (must run to the end of `t`).
fn rounding_suffix(t: &[T], has_prefix: bool) -> Option<u32> {
    let end = |i: usize| i == t.len();
    let digits = |i: usize| -> Option<(u32, usize)> {
        if let Some(q) = t.get(i).and_then(T::num) {
            let v = num::to_i64(q)?;
            return (0..=50).contains(&v).then_some((v as u32, i + 1));
        }
        let w = t.get(i)?.word()?;
        let v = match w {
            "одного" | "одной" => 1,
            "двух" => 2,
            "трех" => 3,
            "четырех" => 4,
            "пяти" => 5,
            "шести" => 6,
            "семи" => 7,
            "восьми" => 8,
            "девяти" => 9,
            "десяти" => 10,
            _ => return None,
        };
        Some((v, i + 1))
    };
    let named = |w: &str| -> Option<u32> {
        Some(match w {
            "целого" | "целых" | "единиц" => 0,
            "десятых" | "десятой" => 1,
            "сотых" | "сотой" => 2,
            "тысячных" | "тысячной" => 3,
            _ => return None,
        })
    };
    // RU
    let ru_start =
        seq_at(t, 0, &["с", "точностью", "до"]).or_else(|| if has_prefix { seq_at(t, 0, &["до"]) } else { None });
    if let Some(i) = ru_start {
        if let Some(w) = t.get(i).and_then(T::word)
            && let Some(p) = named(w)
            && end(i + 1)
        {
            return Some(p);
        }
        if let Some((p, j)) = digits(i) {
            let j = first_seq(t, j, &[&["знаков"], &["знака"], &["знак"], &["цифр"], &["цифры"]])?;
            let j = seq_at(t, j, &["после", "запятой"]).or_else(|| seq_at(t, j, &["после", "точки"])).unwrap_or(j);
            if end(j) {
                return Some(p);
            }
        }
        return None;
    }
    // EN
    let en_start = first_seq(t, 0, &[&["rounded", "to"], &["round", "to"], &["correct", "to"], &["accurate", "to"]])
        .or_else(|| seq_at(t, 0, &["to"]));
    if let Some(i) = en_start {
        if let Some(j) = seq_at(t, i, &["the", "nearest"]) {
            let p = match t.get(j).and_then(T::word)? {
                "integer" | "unit" | "whole" => 0,
                "tenth" => 1,
                "hundredth" => 2,
                "thousandth" => 3,
                _ => return None,
            };
            let k = if is_word(t.get(j), "whole") { seq_at(t, j + 1, &["number"])? } else { j + 1 };
            return end(k).then_some(p);
        }
        if let Some((p, j)) = digits(i) {
            let j =
                first_seq(t, j, &[&["decimal", "places"], &["decimal", "place"], &["dp"], &["places"], &["decimals"]])?;
            return end(j).then_some(p);
        }
    }
    None
}

/// Optional sign followed by a number.
fn signed(toks: &[T], i: usize) -> Option<(Q, usize)> {
    match toks.get(i).map(|t| &t.tok) {
        Some(Tok::Op(Op::Sub)) => toks.get(i + 1).and_then(T::num).map(|q| (-q.clone(), i + 2)),
        Some(Tok::Num(q)) => Some((q.clone(), i + 1)),
        _ if is_word(toks.get(i), "минус") || is_word(toks.get(i), "minus") => {
            toks.get(i + 1).and_then(T::num).map(|q| (-q.clone(), i + 2))
        }
        _ => None,
    }
}

fn is_percent(toks: &[T], i: usize) -> Option<usize> {
    match toks.get(i).map(|t| &t.tok) {
        Some(Tok::Percent) => Some(i + 1),
        Some(Tok::Word(w)) if matches!(w.as_str(), "процент" | "процента" | "процентов" | "percent" | "pct") => {
            Some(i + 1)
        }
        _ => None,
    }
}

type TemplateResult = Result<(Ev, Suffix), NotApplicable>;

/// Fixed phrasings. `None` = no template matched.
fn templates(t: &[T]) -> Option<TemplateResult> {
    let n = t.len();
    let val = |v: Q| Some(Ok((Ev::Value(v), Suffix::None)));
    let div = |a: Q, b: Q, suffix: Suffix| -> Option<TemplateResult> {
        if b.is_zero() { Some(Ok((Ev::DivZero, suffix))) } else { Some(Ok((Ev::Value(a / b), suffix))) }
    };
    let hundred = num::int(100);

    // P% от/of X
    if let Some((p, i)) = signed(t, 0)
        && let Some(i) = is_percent(t, i)
        && let Some(i) = first_seq(t, i, &[&["от"], &["of"]])
        && let Some((x, i)) = signed(t, i)
        && i == n
    {
        return val(x * p / hundred);
    }
    // увеличь/уменьши X на P%
    for (heads, sign) in [
        (&[&["увеличь"][..], &["увеличить"], &["увеличьте"], &["increase"]][..], 1),
        (&[&["уменьши"][..], &["уменьшить"], &["уменьшите"], &["decrease"], &["reduce"]][..], -1),
    ] {
        if let Some(i) = first_seq(t, 0, heads)
            && let Some((x, i)) = signed(t, i)
            && let Some(i) = first_seq(t, i, &[&["на"], &["by"]])
            && let Some((p, i)) = signed(t, i)
            && let Some(i) = is_percent(t, i)
            && i == n
        {
            let factor = num::int(1) + num::int(sign) * p / &hundred;
            return val(x * factor);
        }
    }
    // сколько процентов (составляет) A от B / what percent(age) of B is A / A is what percent of B
    if let Some(i) = first_seq(
        t,
        0,
        &[
            &["сколько", "процентов", "составляет"],
            &["какой", "процент", "составляет"],
            &["сколько", "процентов"],
            &["какой", "процент"],
        ],
    ) && let Some((a, i)) = signed(t, i)
        && let Some(i) = seq_at(t, i, &["от"])
        && let Some((b, i)) = signed(t, i)
        && i == n
    {
        return div(a * &hundred, b, Suffix::Percent);
    }
    if let Some(i) = first_seq(t, 0, &[&["what", "percent", "of"], &["what", "percentage", "of"]])
        && let Some((b, i)) = signed(t, i)
        && let Some(i) = seq_at(t, i, &["is"])
        && let Some((a, i)) = signed(t, i)
        && i == n
    {
        return div(a * &hundred, b, Suffix::Percent);
    }
    if let Some((a, i)) = signed(t, 0)
        && let Some(i) = first_seq(t, i, &[&["is", "what", "percent", "of"], &["is", "what", "percentage", "of"]])
        && let Some((b, i)) = signed(t, i)
        && i == n
    {
        return div(a * &hundred, b, Suffix::Percent);
    }

    // Operation-first templates: HEAD A SEP B.
    #[derive(Clone, Copy)]
    enum K {
        Add,
        Mul,
        /// result = B − A
        SubFrom,
        /// result = A − B
        Sub,
        Div,
        Mod,
    }
    type Phrases<'a> = &'a [&'a [&'a str]];
    let fams: &[(Phrases, Phrases, K)] = &[
        (
            &[
                &["сложи"],
                &["сложите"],
                &["сложить"],
                &["найди", "сумму"],
                &["найдите", "сумму"],
                &["сумма"],
                &["сумму"],
                &["sum", "of"],
                &["the", "sum", "of"],
                &["find", "the", "sum", "of"],
                &["add"],
            ],
            &[&["и"], &["and"], &["to"], &["с"]],
            K::Add,
        ),
        (
            &[
                &["перемножь"],
                &["произведение"],
                &["найди", "произведение"],
                &["product", "of"],
                &["the", "product", "of"],
                &["multiply"],
            ],
            &[&["и"], &["and"]],
            K::Mul,
        ),
        (&[&["умножь"], &["умножьте"], &["умножить"], &["multiply"]], &[&["на"], &["by"]], K::Mul),
        (&[&["вычти"], &["вычтите"], &["отними"], &["subtract"]], &[&["из"], &["от"], &["from"]], K::SubFrom),
        (&[&["разность"], &["найди", "разность"]], &[&["и"]], K::Sub),
        (&[&["раздели"], &["разделите"], &["разделить"], &["подели"], &["divide"]], &[&["на"], &["by"]], K::Div),
        (&[&["частное"], &["quotient", "of"], &["the", "quotient", "of"]], &[&["и"], &["and"]], K::Div),
        (
            &[
                &["остаток", "от", "деления"],
                &["остаток", "при", "делении"],
                &["остаток", "деления"],
                &["remainder", "of"],
                &["the", "remainder", "of"],
                &["the", "remainder", "when"],
                &["remainder", "when"],
                &["the", "remainder", "after", "dividing"],
                &["remainder", "after", "dividing"],
            ],
            &[&["на"], &["is", "divided", "by"], &["divided", "by"], &["by"]],
            K::Mod,
        ),
    ];
    for (heads, seps, k) in fams {
        if let Some(i) = first_seq(t, 0, heads)
            && let Some((a, i)) = signed(t, i)
            && let Some(i) = first_seq(t, i, seps)
            && let Some((b, i)) = signed(t, i)
            && i == n
        {
            return match k {
                K::Add => val(a + b),
                K::Mul => val(a * b),
                K::SubFrom => val(b - a),
                K::Sub => val(a - b),
                K::Div => div(a, b, Suffix::None),
                K::Mod => Some(modulo(&a, &b).map(|r| match r {
                    Some(v) => (Ev::Value(v), Suffix::None),
                    None => (Ev::DivZero, Suffix::None),
                })),
            };
        }
    }
    // факториал (числа|от) N / factorial of N
    if let Some(i) =
        first_seq(t, 0, &[&["факториал", "числа"], &["факториал", "от"], &["факториал"], &["factorial", "of"]])
        && let Some(q) = t.get(i).and_then(T::num)
        && i + 1 == n
    {
        return Some(factorial(q).map(|v| (Ev::Value(v), Suffix::None)).map_err(refuse));
    }
    None
}

/// Integer remainder for non-negative integers. `Ok(None)` = division by zero.
fn modulo(a: &Q, b: &Q) -> Result<Option<Q>, NotApplicable> {
    if !a.is_integer() || !b.is_integer() {
        return Err(refuse("remainder is defined here only for integers"));
    }
    if a.is_negative() || b.is_negative() {
        return Err(refuse("remainder of negative numbers is convention-dependent"));
    }
    if b.is_zero() {
        return Ok(None);
    }
    Ok(Some(Q::from_integer(a.numer() % b.numer())))
}

fn factorial(q: &Q) -> Result<Q, String> {
    let n = num::to_i64(q).ok_or("factorial needs a non-negative integer")?;
    if !(0..=1000).contains(&n) {
        return Err("factorial is supported for 0..=1000".into());
    }
    let mut acc = BigInt::one();
    for k in 2..=n {
        acc *= k;
    }
    Ok(Q::from_integer(acc))
}

/// Operator words → operator tokens.
fn operator_words(toks: Vec<T>) -> Vec<T> {
    let phrases: &[(&[&str], Tok)] = &[
        (&["квадратный", "корень", "из"], Tok::Root(2)),
        (&["корень", "квадратный", "из"], Tok::Root(2)),
        (&["кубический", "корень", "из"], Tok::Root(3)),
        (&["корень", "кубический", "из"], Tok::Root(3)),
        (&["корень", "третьей", "степени", "из"], Tok::Root(3)),
        (&["корень", "из"], Tok::Root(2)),
        (&["the", "square", "root", "of"], Tok::Root(2)),
        (&["square", "root", "of"], Tok::Root(2)),
        (&["the", "cube", "root", "of"], Tok::Root(3)),
        (&["cube", "root", "of"], Tok::Root(3)),
        (&["умножить", "на"], Tok::Op(Op::Mul)),
        (&["умноженное", "на"], Tok::Op(Op::Mul)),
        (&["помножить", "на"], Tok::Op(Op::Mul)),
        (&["разделить", "на"], Tok::Op(Op::Div)),
        (&["деленное", "на"], Tok::Op(Op::Div)),
        (&["поделить", "на"], Tok::Op(Op::Div)),
        (&["поделенное", "на"], Tok::Op(Op::Div)),
        (&["в", "степени"], Tok::Op(Op::Pow)),
        (&["по", "модулю"], Tok::Op(Op::Mod)),
        (&["multiplied", "by"], Tok::Op(Op::Mul)),
        (&["divided", "by"], Tok::Op(Op::Div)),
        (&["raised", "to", "the", "power", "of"], Tok::Op(Op::Pow)),
        (&["to", "the", "power", "of"], Tok::Op(Op::Pow)),
        (&["плюс"], Tok::Op(Op::Add)),
        (&["прибавить"], Tok::Op(Op::Add)),
        (&["plus"], Tok::Op(Op::Add)),
        (&["минус"], Tok::Op(Op::Sub)),
        (&["отнять"], Tok::Op(Op::Sub)),
        (&["minus"], Tok::Op(Op::Sub)),
        (&["times"], Tok::Op(Op::Mul)),
        (&["mod"], Tok::Op(Op::Mod)),
        (&["modulo"], Tok::Op(Op::Mod)),
    ];
    let mut out: Vec<T> = Vec::with_capacity(toks.len());
    let mut i = 0;
    'outer: while i < toks.len() {
        if let Some(w) = toks[i].word() {
            // Function call syntax: sqrt(…), корень(…), cbrt(…)
            if matches!(toks.get(i + 1).map(|t| &t.tok), Some(Tok::LParen)) {
                let n = match w {
                    "sqrt" | "корень" => Some(2),
                    "cbrt" => Some(3),
                    _ => None,
                };
                if let Some(n) = n {
                    out.push(T::sym(Tok::Root(n)));
                    i += 1;
                    continue;
                }
            }
            // "x"/"х" between operands.
            if (w == "x" || w == "х")
                && out.last().is_some_and(|t| matches!(t.tok, Tok::Num(_) | Tok::RParen))
                && toks.get(i + 1).is_some_and(|t| matches!(t.tok, Tok::Num(_) | Tok::LParen))
            {
                out.push(T::sym(Tok::Op(Op::Mul)));
                i += 1;
                continue;
            }
            // "в 3 степени"
            if w == "в"
                && let Some(q) = toks.get(i + 1).and_then(T::num)
                && is_word(toks.get(i + 2), "степени")
            {
                out.push(T { tok: Tok::Op(Op::Pow), verbal: true });
                out.push(T { tok: Tok::Num(q.clone()), verbal: true });
                i += 3;
                continue;
            }
            // Postfix word powers: "в квадрате", "в кубе", "squared", "cubed".
            for (seq, e) in [(&["в", "квадрате"][..], 2), (&["в", "кубе"], 3), (&["squared"], 2), (&["cubed"], 3)]
            {
                if let Some(j) = seq_at(&toks, i, seq) {
                    out.push(T { tok: Tok::Op(Op::Pow), verbal: true });
                    out.push(T { tok: Tok::Num(num::int(e)), verbal: true });
                    i = j;
                    continue 'outer;
                }
            }
            for (seq, rep) in phrases {
                if let Some(j) = seq_at(&toks, i, seq) {
                    out.push(T { tok: rep.clone(), verbal: true });
                    i = j;
                    continue 'outer;
                }
            }
        }
        out.push(toks[i].clone());
        i += 1;
    }
    out
}

#[derive(Debug, Clone)]
enum Node {
    Num(Q),
    Neg(Box<Node>),
    Bin { op: Op, l: Box<Node>, r: Box<Node>, verbal: bool },
    Pow { b: Box<Node>, e: Box<Node>, verbal: bool },
    Fact(Box<Node>),
    Root { n: u32, x: Box<Node>, verbal: bool },
    Paren(Box<Node>),
}

impl Node {
    fn unparen(&self) -> &Node {
        match self {
            Node::Paren(x) => x.unparen(),
            other => other,
        }
    }
    fn has_operation(&self) -> bool {
        match self {
            Node::Num(_) => false,
            Node::Neg(x) | Node::Paren(x) => x.has_operation(),
            _ => true,
        }
    }
    /// (verbal ops by level, symbolic op count, total binary-ish ops)
    fn ops(&self, acc: &mut OpStats) {
        match self {
            Node::Num(_) => {}
            Node::Neg(x) | Node::Paren(x) | Node::Fact(x) => x.ops(acc),
            Node::Bin { op, l, r, verbal } => {
                acc.total += 1;
                if *verbal {
                    match op {
                        Op::Add | Op::Sub => acc.v_add = true,
                        _ => acc.v_mul = true,
                    }
                } else {
                    acc.symbolic = true;
                }
                l.ops(acc);
                r.ops(acc);
            }
            Node::Pow { b, e, verbal } => {
                acc.total += 1;
                if *verbal {
                    acc.v_pow = true
                } else {
                    acc.symbolic = true
                }
                b.ops(acc);
                e.ops(acc);
            }
            Node::Root { x, verbal, .. } => {
                acc.total += 1;
                if *verbal {
                    acc.v_pow = true
                } else {
                    acc.symbolic = true
                }
                x.ops(acc);
            }
        }
    }
}

#[derive(Default)]
struct OpStats {
    v_add: bool,
    v_mul: bool,
    v_pow: bool,
    symbolic: bool,
    total: usize,
}

/// Spoken operators carry no precedence cues, so mixing levels is ambiguous.
fn check_verbal_mix(n: &Node) -> Result<(), NotApplicable> {
    let mut s = OpStats::default();
    n.ops(&mut s);
    let verbal = s.v_add || s.v_mul || s.v_pow;
    if !verbal {
        return Ok(());
    }
    if s.symbolic {
        return Err(refuse("word operators mixed with symbols are ambiguous"));
    }
    if (s.v_add as u8 + s.v_mul as u8 + s.v_pow as u8) > 1 {
        return Err(refuse("word operators of different precedence are ambiguous (use symbols and parentheses)"));
    }
    if s.v_pow && s.total > 1 {
        return Err(refuse("a word power/root combined with other operations is ambiguous"));
    }
    Ok(())
}

struct Parser<'a> {
    t: &'a [T],
    i: usize,
}

type PR = Result<Node, NotApplicable>;

impl Parser<'_> {
    fn peek_op(&self) -> Option<(Op, bool)> {
        match self.t.get(self.i) {
            Some(T { tok: Tok::Op(op), verbal }) => Some((*op, *verbal)),
            _ => None,
        }
    }

    fn expr(&mut self) -> PR {
        let mut l = self.term()?;
        while let Some((op @ (Op::Add | Op::Sub), verbal)) = self.peek_op() {
            self.i += 1;
            let r = self.term()?;
            l = Node::Bin { op, l: Box::new(l), r: Box::new(r), verbal };
        }
        Ok(l)
    }

    fn term(&mut self) -> PR {
        let mut l = self.factor()?;
        while let Some((op @ (Op::Mul | Op::Div | Op::Mod), verbal)) = self.peek_op() {
            self.i += 1;
            let r = self.factor()?;
            l = Node::Bin { op, l: Box::new(l), r: Box::new(r), verbal };
        }
        Ok(l)
    }

    fn factor(&mut self) -> PR {
        match self.peek_op() {
            Some((Op::Sub, _)) => {
                self.i += 1;
                let inner = self.factor()?;
                if matches!(inner, Node::Pow { .. }) {
                    return Err(refuse("`-a^b` is ambiguous: write `-(a^b)` or `(-a)^b`"));
                }
                Ok(Node::Neg(Box::new(inner)))
            }
            Some((Op::Add, _)) => {
                self.i += 1;
                self.factor()
            }
            _ => self.power(),
        }
    }

    fn power(&mut self) -> PR {
        let base = self.postfix()?;
        if let Some((Op::Pow, verbal)) = self.peek_op() {
            self.i += 1;
            let e = match self.peek_op() {
                Some((Op::Sub, _)) => {
                    self.i += 1;
                    Node::Neg(Box::new(self.postfix()?))
                }
                Some((Op::Add, _)) => {
                    self.i += 1;
                    self.postfix()?
                }
                _ => self.postfix()?,
            };
            if let Some((Op::Pow, _)) = self.peek_op() {
                return Err(refuse("chained powers `a^b^c` are ambiguous without parentheses"));
            }
            return Ok(Node::Pow { b: Box::new(base), e: Box::new(e), verbal });
        }
        Ok(base)
    }

    fn postfix(&mut self) -> PR {
        let mut n = self.primary()?;
        while matches!(self.t.get(self.i).map(|t| &t.tok), Some(Tok::Bang)) {
            self.i += 1;
            n = Node::Fact(Box::new(n));
        }
        Ok(n)
    }

    fn primary(&mut self) -> PR {
        let t = self.t.get(self.i).ok_or_else(|| refuse("incomplete expression"))?;
        self.i += 1;
        match &t.tok {
            Tok::Num(q) => Ok(Node::Num(q.clone())),
            Tok::LParen => {
                let e = self.expr()?;
                match self.t.get(self.i).map(|t| &t.tok) {
                    Some(Tok::RParen) => {
                        self.i += 1;
                        Ok(Node::Paren(Box::new(e)))
                    }
                    _ => Err(refuse("unbalanced parentheses")),
                }
            }
            Tok::Root(n) => {
                let verbal = t.verbal;
                let x = match self.t.get(self.i).map(|t| &t.tok) {
                    Some(Tok::LParen) | Some(Tok::Num(_)) => self.primary()?,
                    _ => return Err(refuse("a root must be followed by a number or parentheses")),
                };
                Ok(Node::Root { n: *n, x: Box::new(x), verbal })
            }
            other => Err(refuse(format!("unexpected `{other:?}`"))),
        }
    }
}

enum EvalErr {
    DivZero,
    Inexact,
    Refuse(String),
}

fn guard(q: Q) -> Result<Q, EvalErr> {
    if num::too_big(&q) { Err(EvalErr::Refuse("intermediate result too large".into())) } else { Ok(q) }
}

fn eval(n: &Node) -> Result<Q, EvalErr> {
    match n {
        Node::Num(q) => Ok(q.clone()),
        Node::Paren(x) => eval(x),
        Node::Neg(x) => Ok(-eval(x)?),
        Node::Bin { op, l, r, .. } => {
            let a = eval(l)?;
            let b = eval(r)?;
            match op {
                Op::Add => guard(a + b),
                Op::Sub => guard(a - b),
                Op::Mul => guard(a * b),
                Op::Div => {
                    if b.is_zero() {
                        Err(EvalErr::DivZero)
                    } else {
                        guard(a / b)
                    }
                }
                Op::Mod => match modulo(&a, &b) {
                    Ok(Some(v)) => Ok(v),
                    Ok(None) => Err(EvalErr::DivZero),
                    Err(e) => Err(EvalErr::Refuse(e.reason)),
                },
                Op::Pow => unreachable_pow(),
            }
        }
        Node::Pow { b, e, .. } => {
            let base = eval(b)?;
            let exp = eval(e)?;
            pow(&base, &exp)
        }
        Node::Fact(x) => factorial(&eval(x)?).map_err(EvalErr::Refuse),
        Node::Root { n, x, .. } => {
            let v = eval(x)?;
            if v.is_negative() && n % 2 == 0 {
                return Err(EvalErr::Refuse("even root of a negative number is not real".into()));
            }
            num::exact_root(&v, *n).ok_or(EvalErr::Inexact)
        }
    }
}

fn unreachable_pow() -> Result<Q, EvalErr> {
    Err(EvalErr::Refuse("internal: power as a binary node".into()))
}

fn pow(base: &Q, exp: &Q) -> Result<Q, EvalErr> {
    if base.is_zero() && exp.is_zero() {
        return Err(EvalErr::Refuse("0^0 is undefined (convention-dependent)".into()));
    }
    if base.is_zero() && exp.is_negative() {
        return Err(EvalErr::DivZero);
    }
    if exp.is_integer() {
        let e = exp.numer().to_i64().ok_or_else(|| EvalErr::Refuse("exponent too large".into()))?;
        return num::checked_pow(base, e).ok_or_else(|| EvalErr::Refuse("power too large".into()));
    }
    // Rational exponent p/q: exact q-th root, then p-th power.
    let q = exp.denom().to_u32().filter(|&q| q <= 64).ok_or_else(|| EvalErr::Refuse("exponent too complex".into()))?;
    if base.is_negative() && q % 2 == 0 {
        return Err(EvalErr::Refuse("even root of a negative number is not real".into()));
    }
    let root = num::exact_root(base, q).ok_or(EvalErr::Inexact)?;
    let p = exp.numer().to_i64().ok_or_else(|| EvalErr::Refuse("exponent too large".into()))?;
    num::checked_pow(&root, p).ok_or_else(|| EvalErr::Refuse("power too large".into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ok(s: &str) -> String {
        match solve(&Input::new(s)) {
            Ok(a) => a.text,
            Err(e) => panic!("`{s}` -> NotApplicable: {e}"),
        }
    }
    fn refused(s: &str) -> bool {
        solve(&Input::new(s)).is_err()
    }

    #[test]
    fn basics() {
        assert_eq!(ok("2+2"), "4");
        assert_eq!(ok("0.1+0.2"), "0.3");
        assert_eq!(ok("(3 + 4) * 5"), "35");
        assert_eq!(ok("2^10"), "1024");
        assert_eq!(ok("2**100"), "1267650600228229401496703205376");
        assert_eq!(ok("-3 * -4"), "12");
        assert_eq!(ok("10/4"), "2.5");
        assert_eq!(ok("10/3"), "10/3 = 3.(3)");
        assert_eq!(ok("6/2*3"), "9");
        assert_eq!(ok("5!"), "120");
        assert_eq!(ok("5² + 3³"), "52");
        assert_eq!(ok("√144 + 1"), "13");
        assert_eq!(ok("sqrt(2.25)"), "1.5");
        assert_eq!(ok("8^(1/3)"), "2");
        assert_eq!(ok("2^-2"), "0.25");
        assert_eq!(ok("1 000 000 + 1"), "1000001");
        assert_eq!(ok("10 : 4"), "2.5");
        assert_eq!(ok("7 × 6"), "42");
        assert_eq!(ok("7 x 6"), "42");
        assert_eq!(ok("17 mod 5"), "2");
    }

    #[test]
    fn phrases() {
        assert_eq!(ok("Сколько будет 2+2?"), "4");
        assert_eq!(ok("what is 12*12"), "144");
        assert_eq!(ok("вычисли: (1/3 + 1/6) * 2"), "1");
        assert_eq!(ok("двадцать пять плюс семь"), "32");
        assert_eq!(ok("twenty five plus seven"), "32");
        assert_eq!(ok("сколько будет пять умножить на три"), "15");
        assert_eq!(ok("15% от 240"), "36");
        assert_eq!(ok("what is 15 percent of 240"), "36");
        assert_eq!(ok("увеличь 200 на 15%"), "230");
        assert_eq!(ok("сколько процентов составляет 36 от 240"), "15%");
        assert_eq!(ok("36 is what percent of 240"), "15%");
        assert_eq!(ok("сложи 5 и 7"), "12");
        assert_eq!(ok("subtract 3 from 10"), "7");
        assert_eq!(ok("раздели 1 на 8"), "0.125");
        assert_eq!(ok("остаток от деления 17 на 5"), "2");
        assert_eq!(ok("найди остаток при делении 100 на 7"), "2");
        assert_eq!(ok("what is the remainder when 100 is divided by 7"), "2");
        assert_eq!(ok("find the remainder after dividing 45 by 6"), "3");
        assert_eq!(ok("корень из 144"), "12");
        assert_eq!(ok("square root of 2 to 5 decimal places"), "1.41421");
        assert_eq!(ok("корень из 2 с точностью до 3 знаков после запятой"), "1.414");
        assert_eq!(ok("округли 2/3 до сотых"), "0.67");
        assert_eq!(ok("два в степени десять"), "1024");
        assert_eq!(ok("2 в 10 степени"), "1024");
        assert_eq!(ok("5 тысяч плюс 300"), "5300");
        assert_eq!(ok("сколько будет 1,5 + 2"), "3.5");
        assert_eq!(ok("what is 1,500 + 2"), "1502");
        assert_eq!(ok("факториал 6"), "720");
    }

    #[test]
    fn division_by_zero_is_an_error_answer() {
        let a = solve(&Input::new("1/0")).unwrap();
        assert!(a.is_error);
        assert!(a.text.contains("Деление на ноль"));
        let a = solve(&Input::new("what is 5 divided by 0")).unwrap();
        assert!(a.text.contains("Division by zero"));
    }

    #[test]
    fn traps_are_refused() {
        for s in [
            "15 % 4",
            "200 + 10%",
            "-2^2",
            "2^3^2",
            "6/2(1+2)",
            "2/3/2024",
            "2024-03-01",
            "8-800-555-35-35",
            "1,5 + 2",
            "what is 1,5 + 2",
            "сколько будет 1,500 + 2",
            "10:30",
            "2+2 в двоичной системе",
            "сколько будет если сложить яблоки",
            "5 – 3",
            "два плюс три умножить на четыре",
            "2 + 2 = 5",
            "sqrt(2)",
            "0^0",
            "-7 mod 3",
            "42",
            "x + 2",
            "1.2.3 + 1",
            "2 яблока плюс 3 яблока",
            "три в квадрате плюс четыре",
            "пять двадцать плюс один",
            "1 2 + 3",
        ] {
            assert!(refused(s), "`{s}` must be NotApplicable, got {:?}", solve(&Input::new(s)));
        }
    }

    /// Inputs found by `cargo fuzz` (crates/nano-algo/fuzz) that used to panic.
    #[test]
    fn fuzz_regressions() {
        for s in ["Round to 0 decimal places", "round to 2 decimal places", "округли до двух знаков"]
        {
            assert!(refused(s), "{s}");
        }
        assert_eq!(ok("round 2.345 to 2 decimal places"), "2.35");
    }
}
