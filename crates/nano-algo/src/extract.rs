//! Deterministic extraction from text: emails, phone numbers (RU/KZ and international),
//! URLs, numbers and dates. One item per line in order of appearance; contacts and dates
//! are deduplicated (first occurrence kept), numbers keep every occurrence (JSON numbers).
//!
//! Rules:
//! - emails: `local@domain.tld`, ASCII/Unicode letters, no quoted local parts, TLD ≥ 2
//!   letters, trailing punctuation stripped;
//! - phones: `+<8–15 digits>` → `+digits` (E.164); RU/KZ `8XXXXXXXXXX` / `7XXXXXXXXXX`
//!   (11 digits) → `+7XXXXXXXXXX`; local `XXX-XX-XX` kept as written; separators are single
//!   spaces, `-`, `.` and parentheses around the area code;
//! - URLs: `http://`, `https://`, `ftp://`, `www.`; trailing `.,;:!?` and unbalanced `)`
//!   stripped; bare domains (`example.com`) are not URLs;
//! - numbers: integers/decimals with an optional sign; the request is refused when the
//!   text has dates, times, versions, space-grouped thousands or ambiguous commas;
//! - dates: as in the date module (ISO output); ambiguous literals refuse the request.

use crate::common::{AlgoResult, Answer, Input, Module, NotApplicable, na, refuse};
use crate::num::{self, Scan};
use crate::text::split_command;
use nano_core::Language;

const M: Module = Module::Extract;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Email,
    Phone,
    Url,
    Number,
    Date,
}

fn has(cmd: &str, keys: &[&str]) -> bool {
    keys.iter().any(|k| cmd.contains(k))
}

fn classify(cmd: &str) -> Result<Option<Kind>, NotApplicable> {
    let verb = has(
        cmd,
        &[
            "извлеки",
            "извлечь",
            "найди",
            "найти",
            "выпиши",
            "выписать",
            "достань",
            "вытащи",
            "выдели",
            "перечисли",
            "покажи",
            "какие",
            "extract",
            "find",
            "list",
            "get",
            "pull out",
            "show",
            "which",
            "what are",
        ],
    );
    if !verb {
        return Ok(None);
    }
    let mut kinds = Vec::new();
    if has(cmd, &["email", "e-mail", "емейл", "имейл", "мейл", "электронн", "почтовые адреса", "адреса почты"])
    {
        kinds.push(Kind::Email);
    }
    if has(cmd, &["телефон", "phone"]) {
        kinds.push(Kind::Phone);
    }
    if has(cmd, &["ссылк", "url", "урл", "веб-адрес", "адреса сайтов", "links", "link", "web address"])
    {
        kinds.push(Kind::Url);
    }
    if has(cmd, &["все числа", "числа", "чисел", "numbers", "numeric values"]) && !has(cmd, &["телефон", "phone"])
    {
        kinds.push(Kind::Number);
    }
    if has(cmd, &["даты", "дат ", "dates"]) {
        kinds.push(Kind::Date);
    }
    match kinds.len() {
        0 => Ok(None),
        1 => Ok(kinds.pop()),
        _ => Err(refuse("several kinds of items requested at once")),
    }
}

/// Words an extraction command may consist of. Modifiers such as "первый"/"first",
/// "уникальные домены" or a custom output format are not interpreted, so they refuse.
const ALLOWED: &[&str] = &[
    "извлеки",
    "извлечь",
    "найди",
    "найти",
    "выпиши",
    "выписать",
    "достань",
    "вытащи",
    "выдели",
    "перечисли",
    "покажи",
    "какие",
    "все",
    "всех",
    "из",
    "в",
    "на",
    "и",
    "тексте",
    "текста",
    "текст",
    "строки",
    "строке",
    "сообщения",
    "сообщении",
    "верни",
    "выведи",
    "дай",
    "список",
    "списком",
    "json",
    "массив",
    "массивом",
    "строк",
    "email",
    "e",
    "mail",
    "емейл",
    "имейл",
    "мейл",
    "почту",
    "почты",
    "почта",
    "электронной",
    "электронные",
    "электронную",
    "адреса",
    "адрес",
    "адресов",
    "почтовые",
    "телефон",
    "телефоны",
    "телефонов",
    "номера",
    "номер",
    "номеров",
    "телефонные",
    "телефонных",
    "ссылки",
    "ссылку",
    "ссылок",
    "url",
    "урл",
    "веб",
    "сайтов",
    "сайты",
    "числа",
    "чисел",
    "даты",
    "дат",
    "которые",
    "есть",
    "встречаются",
    "упомянуты",
    "содержатся",
    "ответь",
    "только",
    "пожалуйста",
    "extract",
    "find",
    "list",
    "get",
    "pull",
    "out",
    "show",
    "which",
    "what",
    "are",
    "all",
    "the",
    "from",
    "in",
    "this",
    "following",
    "given",
    "text",
    "message",
    "return",
    "give",
    "me",
    "as",
    "a",
    "an",
    "array",
    "of",
    "strings",
    "emails",
    "addresses",
    "address",
    "phone",
    "phones",
    "telephone",
    "numbers",
    "urls",
    "links",
    "link",
    "web",
    "dates",
    "there",
    "mentioned",
    "contained",
    "please",
    "them",
    "only",
    "and",
];

pub fn solve(input: &Input<'_>) -> AlgoResult {
    let Some((cmd, payload)) = split_command(input.text) else {
        return Err(na("no command/payload structure"));
    };
    let Some(kind) = classify(&cmd)? else {
        return Err(na("no extraction command"));
    };
    let extra = crate::common::uncovered(&crate::common::strip_quoted(&cmd), ALLOWED, &[], &[]);
    if !extra.is_empty() {
        return Err(refuse(format!("the command has words this module does not interpret: {}", extra.join(", "))));
    }
    if payload.len() > 100_000 {
        return Err(refuse("text too long"));
    }
    let (detected, lang) = input.command_language(&cmd);
    let items = match kind {
        Kind::Email => emails(&payload),
        Kind::Phone => phones(&payload),
        Kind::Url => urls(&payload),
        Kind::Number => numbers(&payload, detected)?,
        Kind::Date => crate::datetime::find_dates(&payload).map_err(refuse)?,
    };
    // Contacts and dates are a set (first occurrence kept); numbers are a sequence: every
    // occurrence in order, as JSON numbers.
    let is_number = matches!(kind, Kind::Number);
    let mut uniq: Vec<String> = Vec::new();
    for it in items {
        if is_number || !uniq.contains(&it) {
            uniq.push(it);
        }
    }
    let text = if uniq.is_empty() {
        lang.pick("Ничего не найдено.", "Nothing found.").to_string()
    } else {
        uniq.join("\n")
    };
    let json = serde_json::Value::Array(
        uniq.into_iter().map(|s| if is_number { json_number(&s) } else { serde_json::Value::String(s) }).collect(),
    );
    Ok(Answer::text(M, text).with_json(json))
}

/// A canonical decimal as a JSON number when it round-trips exactly, else as a string.
fn json_number(s: &str) -> serde_json::Value {
    if let Ok(i) = s.parse::<i64>() {
        return i.into();
    }
    if let Ok(f) = s.parse::<f64>()
        && let Some(n) = serde_json::Number::from_f64(f)
        && n.to_string() == s
    {
        return serde_json::Value::Number(n);
    }
    serde_json::Value::String(s.to_string())
}

fn is_local_char(c: char) -> bool {
    c.is_alphanumeric() || matches!(c, '.' | '_' | '%' | '+' | '-')
}

fn is_domain_char(c: char) -> bool {
    c.is_alphanumeric() || matches!(c, '.' | '-')
}

/// Public for the validators and fuzzing.
pub fn emails(text: &str) -> Vec<String> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut out = Vec::new();
    let mut last_end = 0;
    for (k, &(at, c)) in chars.iter().enumerate() {
        if c != '@' || at < last_end {
            continue;
        }
        let mut s = k;
        while s > 0 && is_local_char(chars[s - 1].1) {
            s -= 1;
        }
        let mut e = k + 1;
        while e < chars.len() && is_domain_char(chars[e].1) {
            e += 1;
        }
        let start = chars.get(s).map(|x| x.0).unwrap_or(0);
        let end = chars.get(e).map(|x| x.0).unwrap_or(text.len());
        let local = text[start..at].trim_start_matches('.');
        let domain = text[at + 1..end].trim_end_matches(['.', '-']);
        if local.is_empty() || local.ends_with('.') || local.contains("..") {
            continue;
        }
        let labels: Vec<&str> = domain.split('.').collect();
        if labels.len() < 2 || labels.iter().any(|l| l.is_empty() || l.starts_with('-') || l.ends_with('-')) {
            continue;
        }
        let tld = labels[labels.len() - 1];
        if tld.chars().count() < 2 || !tld.chars().all(char::is_alphabetic) {
            continue;
        }
        out.push(format!("{local}@{domain}"));
        last_end = at + 1 + domain.len();
    }
    out
}

/// Phone numbers, normalized to E.164 when the country is certain.
pub fn phones(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        let starts = (c == '+' && chars.get(i + 1).is_some_and(char::is_ascii_digit))
            || (c.is_ascii_digit() && (i == 0 || !chars[i - 1].is_alphanumeric()))
            || (c == '(' && chars.get(i + 1).is_some_and(char::is_ascii_digit));
        if !starts {
            i += 1;
            continue;
        }
        // Collect digit groups with single separators.
        let mut j = i;
        let mut groups: Vec<String> = Vec::new();
        let mut seps: Vec<char> = Vec::new();
        let plus = c == '+';
        if plus {
            j += 1;
        }
        let mut cur = String::new();
        let mut parens = 0;
        while j < chars.len() {
            let ch = chars[j];
            if ch.is_ascii_digit() {
                cur.push(ch);
                j += 1;
            } else if matches!(ch, ' ' | '-' | '.' | '(' | ')' | '\u{a0}')
                && j + 1 < chars.len()
                && (chars[j + 1].is_ascii_digit() || chars[j + 1] == '(' || (ch == ')' && chars[j + 1] == ' '))
            {
                if ch == '(' {
                    parens += 1;
                } else if ch == ')' {
                    parens -= 1;
                }
                if !cur.is_empty() {
                    groups.push(std::mem::take(&mut cur));
                    seps.push(ch);
                }
                j += 1;
            } else if ch == ')' && parens > 0 {
                parens -= 1;
                j += 1;
            } else {
                break;
            }
        }
        if !cur.is_empty() {
            groups.push(cur);
        }
        if chars.get(j).is_some_and(|c| c.is_alphanumeric()) || parens != 0 {
            i = j.max(i + 1);
            continue;
        }
        // Try the longest valid prefix of groups (trailing unrelated numbers dropped).
        let mut found = None;
        for n in (1..=groups.len()).rev() {
            let digits: String = groups[..n].concat();
            if let Some(norm) = normalize_phone(&digits, plus, &groups[..n], &seps[..n.saturating_sub(1)]) {
                found = Some(norm);
                break;
            }
        }
        if let Some(f) = found {
            out.push(f);
        }
        i = j.max(i + 1);
    }
    out
}

fn normalize_phone(digits: &str, plus: bool, groups: &[String], seps: &[char]) -> Option<String> {
    let n = digits.len();
    if plus {
        let ok = match digits.as_bytes()[0] {
            b'7' | b'1' => n == 11,
            _ => (8..=15).contains(&n),
        };
        return ok.then(|| format!("+{digits}"));
    }
    if n == 11 && (digits.starts_with('8') || digits.starts_with('7')) {
        let second = digits.as_bytes()[1];
        if matches!(second, b'3' | b'4' | b'7' | b'8' | b'9') {
            return Some(format!("+7{}", &digits[1..]));
        }
        return None;
    }
    // Local RU format XXX-XX-XX.
    if groups.len() == 3
        && seps.iter().all(|&s| s == '-')
        && groups[0].len() == 3
        && groups[1].len() == 2
        && groups[2].len() == 2
    {
        return Some(format!("{}-{}-{}", groups[0], groups[1], groups[2]));
    }
    None
}

pub fn urls(text: &str) -> Vec<String> {
    // Schemes are ASCII; an ASCII-only lowercase view keeps byte offsets identical to `text`
    // (Unicode case mapping can change them even when the total length stays the same).
    urls_ascii(text, &text.to_ascii_lowercase())
}

fn urls_ascii(text: &str, lower: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < text.len() {
        let rest = &lower[i..];
        let scheme = ["https://", "http://", "ftp://", "www."].iter().find(|p| rest.starts_with(*p));
        let boundary =
            i == 0 || !text[..i].chars().next_back().is_some_and(|c| c.is_alphanumeric() || c == '.' || c == '/');
        let Some(sch) = scheme.filter(|_| boundary) else {
            i += text[i..].chars().next().map(char::len_utf8).unwrap_or(1);
            continue;
        };
        let end = text[i..]
            .char_indices()
            .find(|(_, c)| c.is_whitespace() || matches!(c, '<' | '>' | '"' | '«' | '»' | '“' | '”' | '\''))
            .map(|(k, _)| i + k)
            .unwrap_or(text.len());
        let mut u = &text[i..end];
        loop {
            let t = u.trim_end_matches(['.', ',', ';', ':', '!', '?']);
            let t =
                if t.ends_with(')') && t.matches('(').count() < t.matches(')').count() { &t[..t.len() - 1] } else { t };
            if t.len() == u.len() {
                break;
            }
            u = t;
        }
        // Trailing punctuation may have eaten into the scheme itself (`www.` → `www`).
        let host = u.get(sch.len()..).unwrap_or("").split(['/', '?', '#', ':']).next().unwrap_or("");
        let valid = host.contains('.') && !host.starts_with('.') && !host.ends_with('.') && host.len() > 3;
        if valid {
            out.push(u.to_string());
        }
        i = end.max(i + 1);
        while !text.is_char_boundary(i) {
            i += 1;
        }
    }
    out
}

pub fn numbers(text: &str, lang: Language) -> Result<Vec<String>, NotApplicable> {
    let b = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if !text.is_char_boundary(i) {
            i += 1;
            continue;
        }
        let c = b[i];
        let prev = text[..i].chars().next_back();
        let neg = matches!(c, b'-')
            && b.get(i + 1).is_some_and(u8::is_ascii_digit)
            && !prev.is_some_and(char::is_alphanumeric);
        let neg_u = text[i..].starts_with('−')
            && text[i + '−'.len_utf8()..].starts_with(|c: char| c.is_ascii_digit())
            && !prev.is_some_and(char::is_alphanumeric);
        if !(c.is_ascii_digit() || neg || neg_u) {
            i += 1;
            continue;
        }
        let start = if neg {
            i + 1
        } else if neg_u {
            i + '−'.len_utf8()
        } else {
            i
        };
        if c.is_ascii_digit() && prev.is_some_and(char::is_alphabetic) {
            // Identifier like H2O / x2.
            while i < b.len() && (b[i] as char).is_ascii_alphanumeric() {
                i += 1;
            }
            continue;
        }
        // Dates, times, versions, groupings: refuse rather than guess.
        let run_end = start
            + text[start..]
                .find(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | ',' | ':' | '/' | '-')))
                .unwrap_or(text.len() - start);
        let run = text[start..run_end].trim_end_matches(['.', ',', ':', '-', '/']);
        if run.contains([':', '/']) || run.matches('-').count() > 0 || run.matches('.').count() > 1 {
            return Err(refuse(format!("`{run}` looks like a date, time, range or version")));
        }
        let after_digits = &text[start..];
        let n_digits = after_digits.bytes().take_while(u8::is_ascii_digit).count();
        let rest = &after_digits[n_digits..];
        if n_digits <= 3
            && let Some(r) = rest.strip_prefix([' ', '\u{a0}'])
            && r.bytes().take_while(u8::is_ascii_digit).count() == 3
            && !r[3..].starts_with(|c: char| c.is_ascii_digit())
        {
            return Err(refuse("space-grouped digits: one number or several?"));
        }
        if run.len() > 1 && run.starts_with('0') && !run.starts_with("0.") && !run.starts_with("0,") {
            return Err(refuse(format!("`{run}` has a leading zero (a code?)")));
        }
        let (q, len) = match num::scan_number(&text[start..], lang, false) {
            Scan::Num(q, len) => (q, len),
            Scan::Ambiguous(r) => return Err(refuse(r)),
        };
        let q = if neg || neg_u { -q } else { q };
        out.push(num::format_exact(&q));
        i = start + len;
    }
    Ok(out)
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

    #[test]
    fn extraction() {
        assert_eq!(
            ok("Извлеки все email из текста: пишите на info@example.com или Sales.Team@mail.ru. Спасибо!"),
            "info@example.com\nSales.Team@mail.ru"
        );
        assert_eq!(
            ok("найди телефоны: звоните +7 (701) 123-45-67 или 8 800 555-35-35, а также 123-45-67"),
            "+77011234567\n+78005553535\n123-45-67"
        );
        assert_eq!(ok("extract phone numbers: call +44 20 7946 0958 now"), "+442079460958");
        assert_eq!(
            ok("extract URLs: see https://example.com/a?b=1, (www.test.org) and http://x.io/path)."),
            "https://example.com/a?b=1\nwww.test.org\nhttp://x.io/path"
        );
        assert_eq!(ok("извлеки все числа: было 15 яблок, стало -3,5 и 100%"), "15\n-3.5\n100");
        assert_eq!(ok("extract numbers: H2O costs 1,250 or 3.5"), "1250\n3.5");
        assert_eq!(ok("извлеки даты: встреча 1 марта 2024 и 2024-04-15"), "2024-03-01\n2024-04-15");
        assert_eq!(ok("find emails: none here"), "Nothing found.");
    }

    #[test]
    fn refusals() {
        for s in [
            "извлеки все числа: встреча 2024-03-01 в 15:30",
            "извлеки числа: 100 200 300",
            "extract numbers: 1,5 and 2",
            "извлеки даты: 02/03/2024",
            "извлеки email и телефоны: a@b.com",
        ] {
            assert!(solve(&Input::new(s)).is_err(), "`{s}` must be NotApplicable, got {:?}", solve(&Input::new(s)));
        }
    }

    /// Inputs found by `cargo fuzz` (crates/nano-algo/fuzz) that used to panic.
    #[test]
    fn fuzz_regressions() {
        // Trailing `.` trimmed into the scheme (`www.` → `www`).
        let s = "Find all URLs in the text: , reac(www. \u{43f}e\u{435}\u{440}\u{435}\u{447}\u{438}\u{441}\u{43b}\u{438}s and Fi:\nmkn i contain>kz/a/b/";
        let _ = solve(&Input::new(s));
        assert!(urls("see www. and www.").is_empty());
        // Unicode lowercase shifts byte offsets at equal total length (Ⱥ 2→3 bytes, ẞ 3→2 bytes).
        assert_eq!(urls("ȺẞHTTPS://example.com x"), Vec::<String>::new());
        assert_eq!(urls("Ⱥẞ HTTPS://Example.com/A x"), vec!["HTTPS://Example.com/A".to_string()]);
    }
}
