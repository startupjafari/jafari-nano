//! Evaluation harness of the Algorithmic Engine (Phase 3 exit criteria).
//!
//! ```text
//! algo-eval [FILE.jsonl ...] [--iters N] [--json OUT] [--show N] [--slow N] [--na] [--query TEXT ...]
//! ```
//!
//! Without files it reads `datasets/algo/{dev,test,traps}.jsonl`. Every task goes through
//! `AlgoExecutor::run_step("auto", …)` exactly as the engine would call it; the answer is
//! graded with the dataset contract of `datasets/README.md` (re-implemented here so the
//! harness does not depend on `nano-bench`). Reported per split: accuracy among answered,
//! NotApplicable share, wrong answers (on traps: any answered task that fails its check);
//! latency p50/p99 over `--iters` timed runs of every task, with loadavg and CPU affinity.
//!
//! Run the latency measurement as:
//! `taskset -c 0 cargo run --release -p nano-algo --bin algo-eval`.

use nano_algo::AlgoExecutor;
use nano_core::normalize::{detect_language, key_text};
use nano_core::{Language, NanoError};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;
use unicode_normalization::UnicodeNormalization;

struct Task {
    id: String,
    split: String,
    class: String,
    lang: Language,
    input: String,
    context: Option<String>,
    expected: String,
    check: Value,
    trap: bool,
}

fn parse_task(v: &Value) -> Result<Task, String> {
    let s = |k: &str| v.get(k).and_then(Value::as_str).map(str::to_string).ok_or_else(|| format!("missing `{k}`"));
    let expected = match v.get("expected") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Null) | None => String::new(),
        Some(other) => other.to_string(),
    };
    Ok(Task {
        id: s("id")?,
        split: s("split")?,
        class: s("class")?,
        lang: match s("lang")?.as_str() {
            "ru" => Language::Ru,
            "en" => Language::En,
            _ => Language::Unknown,
        },
        input: s("input")?,
        context: v.get("context").and_then(Value::as_str).map(str::to_string),
        expected,
        check: v.get("check").cloned().ok_or("missing `check`")?,
        trap: v.get("trap").and_then(Value::as_bool).unwrap_or(false),
    })
}

fn load(path: &Path) -> Result<Vec<Task>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut out = Vec::new();
    for (n, line) in text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
        let v: Value = serde_json::from_str(line).map_err(|e| format!("{}:{}: {e}", path.display(), n + 1))?;
        out.push(parse_task(&v).map_err(|e| format!("{}:{}: {e}", path.display(), n + 1))?);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------
// Grading (datasets/README.md, contract v1)

enum Ans<'a> {
    Text(&'a str),
    NotApplicable,
}

fn clean_answer(raw: &str) -> String {
    let t = raw.trim();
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

fn strip_decorations(s: &str) -> String {
    let mut t = s.trim();
    for label in ["answer:", "ответ:", "final answer:", "итог:", "result:", "результат:"] {
        if t.len() >= label.len() && t.is_char_boundary(label.len()) && t[..label.len()].to_lowercase() == label {
            t = t[label.len()..].trim();
            break;
        }
    }
    loop {
        let before = t;
        t = t.trim().trim_end_matches(['.', '!', '。']);
        if let (Some(f), Some(l)) = (t.chars().next(), t.chars().last())
            && t.chars().count() >= 2
            && WRAPPERS.contains(&f)
            && WRAPPERS.contains(&l)
        {
            t = &t[f.len_utf8()..t.len() - l.len_utf8()];
        }
        if t == before {
            return t.to_string();
        }
    }
}

fn normalize(s: &str, case_sensitive: bool) -> String {
    if !case_sensitive {
        return key_text(s);
    }
    let nfkc: String = s.nfkc().collect();
    nfkc.split_whitespace()
        .map(|w| {
            w.chars()
                .map(|c| match c {
                    'ё' => 'е',
                    'Ё' => 'Е',
                    o => o,
                })
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn last_line(text: &str) -> Option<&str> {
    text.lines().rev().map(str::trim).find(|l| !l.is_empty())
}

fn check_exact(answer: &str, expected: &str, cs: bool) -> Result<(), String> {
    let e = normalize(&strip_decorations(expected), cs);
    if normalize(&strip_decorations(answer), cs) == e {
        return Ok(());
    }
    let line = last_line(answer).unwrap_or("");
    let after_eq = line.rfind('=').map(|p| &line[p + 1..]);
    for c in [Some(line), after_eq].into_iter().flatten() {
        if normalize(&strip_decorations(c), cs) == e {
            return Ok(());
        }
    }
    Err(format!("expected `{e}`"))
}

fn is_space_sep(c: char) -> bool {
    matches!(c, ' ' | '\u{00A0}' | '\u{202F}' | '\u{2009}')
}

/// Numbers in text: (value, start byte). README "Разбор чисел".
fn find_numbers(text: &str, lang: Language) -> Vec<(f64, usize)> {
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
            while i < chars.len() && chars[i].1.is_alphanumeric() {
                i += 1;
            }
            continue;
        }
        let mut j = if is_sign { i + 1 } else { i };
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
                    if chars[j + 1..].iter().take_while(|(_, d)| d.is_ascii_digit()).count() != 3 {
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
        for (k, (v, s)) in interpret(&raw, lang).into_iter().enumerate() {
            out.push((if is_sign && k == 0 { -v } else { v }, if k == 0 { pos } else { pos + s }));
        }
        i = j.max(i + 1);
    }
    out
}

fn interpret(raw: &str, lang: Language) -> Vec<(f64, usize)> {
    let compact: String = raw.chars().filter(|c| *c != ' ').collect();
    let dots = compact.matches('.').count();
    let commas = compact.matches(',').count();
    let groups_ok = |sep: char| {
        let parts: Vec<&str> = compact.split(sep).collect();
        parts.len() >= 2 && !parts[0].is_empty() && parts[0].len() <= 3 && parts[1..].iter().all(|p| p.len() == 3)
    };
    let whole = |s: String| s.parse::<f64>().ok().map(|v| vec![(v, 0)]).unwrap_or_default();
    let split_on = |seps: &[char]| {
        let mut out = Vec::new();
        let mut start = 0;
        for (i, c) in raw.char_indices().chain(std::iter::once((raw.len(), '.'))) {
            if seps.contains(&c) || i == raw.len() {
                let part: String = raw[start..i].chars().filter(|c| *c != ' ').collect();
                if let Ok(v) = part.parse::<f64>() {
                    out.push((v, start));
                }
                start = i + c.len_utf8();
            }
        }
        out
    };
    match (dots, commas) {
        (0, 0) | (1, 0) => whole(compact),
        _ if dots > 0 && commas > 0 => {
            let (ld, lc) = (compact.rfind('.').unwrap_or(0), compact.rfind(',').unwrap_or(0));
            let (th, dec) = if ld > lc { (',', '.') } else { ('.', ',') };
            if compact.matches(dec).count() != 1 {
                return split_on(&['.', ',']);
            }
            whole(compact.replace(th, "").replace(dec, "."))
        }
        (_, 0) => {
            if groups_ok('.') {
                whole(compact.replace('.', ""))
            } else {
                split_on(&['.'])
            }
        }
        (0, 1) => {
            if lang == Language::En && groups_ok(',') {
                whole(compact.replace(',', ""))
            } else {
                whole(compact.replace(',', "."))
            }
        }
        _ => {
            if lang == Language::En && groups_ok(',') {
                whole(compact.replace(',', ""))
            } else {
                split_on(&[','])
            }
        }
    }
}

fn sole_number(text: &str, lang: Language) -> Option<f64> {
    let stripped = strip_decorations(text);
    let nums = find_numbers(&stripped, lang);
    let no_letters = stripped.chars().filter(|c| c.is_alphanumeric()).all(|c| c.is_ascii_digit());
    (nums.len() == 1 && no_letters).then(|| nums[0].0)
}

fn answer_number(text: &str, lang: Language) -> Option<f64> {
    if let Some(v) = sole_number(text, lang) {
        return Some(v);
    }
    if let Some(v) = last_line(text).and_then(|l| sole_number(l, lang)) {
        return Some(v);
    }
    let nums = find_numbers(text, lang);
    let lower = text.to_lowercase();
    if lower.len() == text.len()
        && let Some(m) = ["answer", "ответ", "итого", "итог", "result", "результат", "=", "≈"]
            .iter()
            .filter_map(|m| lower.rfind(m).map(|p| p + m.len()))
            .max()
        && let Some(n) = nums.iter().find(|n| n.1 >= m)
    {
        return Some(n.0);
    }
    nums.last().map(|n| n.0)
}

fn check_numeric(answer: &str, expected: &str, tol: f64, lang: Language) -> Result<(), String> {
    let e: f64 = expected
        .trim()
        .chars()
        .filter(|c| !is_space_sep(*c))
        .collect::<String>()
        .replace(',', ".")
        .replace('−', "-")
        .parse()
        .map_err(|_| format!("expected `{expected}` is not a number"))?;
    let a = answer_number(answer, lang).ok_or("no number in the answer")?;
    if (a - e).abs() <= tol.max(0.0) + 1e-9 * e.abs().max(1.0) { Ok(()) } else { Err(format!("expected {e}, got {a}")) }
}

fn contains_word(hay: &str, needle: &str) -> bool {
    !needle.is_empty()
        && hay.match_indices(needle).any(|(i, _)| {
            !hay[..i].chars().next_back().is_some_and(char::is_alphanumeric)
                && !hay[i + needle.len()..].chars().next().is_some_and(char::is_alphanumeric)
        })
}

fn first_json(text: &str) -> Option<Value> {
    if let Some(p) = text.find("```json") {
        let body = &text[p + 7..];
        if let Some(end) = body.find("```")
            && let Ok(v) = serde_json::from_str(body[..end].trim())
        {
            return Some(v);
        }
    }
    for (i, c) in text.char_indices() {
        if c == '{' || c == '[' {
            let mut it = serde_json::Deserializer::from_str(&text[i..]).into_iter::<Value>();
            if let Some(Ok(v)) = it.next() {
                return Some(v);
            }
        }
    }
    None
}

#[derive(Clone, Copy)]
struct JsonOpts {
    ignore_extra_keys: bool,
    normalize_strings: bool,
    unordered_arrays: bool,
}

fn json_eq(a: &Value, e: &Value, o: JsonOpts) -> bool {
    match (a, e) {
        (Value::Number(x), Value::Number(y)) => x.as_f64() == y.as_f64(),
        (Value::String(x), Value::String(y)) if o.normalize_strings => key_text(x) == key_text(y),
        (Value::String(s), Value::Number(n)) | (Value::Number(n), Value::String(s)) if o.normalize_strings => {
            s.trim().parse::<f64>().ok() == n.as_f64()
        }
        (Value::Array(x), Value::Array(y)) => {
            if x.len() != y.len() {
                return false;
            }
            if !o.unordered_arrays {
                return x.iter().zip(y).all(|(p, q)| json_eq(p, q, o));
            }
            let mut used = vec![false; y.len()];
            x.iter().all(|p| match (0..y.len()).find(|&k| !used[k] && json_eq(p, &y[k], o)) {
                Some(k) => {
                    used[k] = true;
                    true
                }
                None => false,
            })
        }
        (Value::Object(x), Value::Object(y)) => {
            (o.ignore_extra_keys || x.len() == y.len())
                && y.iter().all(|(k, ev)| x.get(k).is_some_and(|av| json_eq(av, ev, o)))
        }
        _ => a == e,
    }
}

/// `choice` (README "Выбор варианта"): exact option, then a prefix option (longest), then
/// exactly one option anywhere at word boundaries (ignoring matches nested in longer ones).
fn selected_option<'o>(answer: &str, options: &'o [String]) -> Result<&'o str, String> {
    let a = key_text(&strip_decorations(answer));
    let norm: Vec<String> = options.iter().map(|o| key_text(o)).collect();
    if let Some(i) = norm.iter().position(|o| *o == a) {
        return Ok(&options[i]);
    }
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
    let mut outer: Vec<usize> = spans
        .iter()
        .filter(|(s, e, k)| !spans.iter().any(|(s2, e2, k2)| k2 != k && s2 <= s && e <= e2 && (e2 - s2) > (e - s)))
        .map(|(_, _, k)| *k)
        .collect();
    outer.sort_unstable();
    outer.dedup();
    match outer.as_slice() {
        [k] => Ok(&options[*k]),
        [] => Err("no option in answer".into()),
        _ => Err("ambiguous choice".into()),
    }
}

fn grade(t: &Task, ans: &Ans<'_>) -> Result<(), String> {
    let ty = t.check.get("type").and_then(Value::as_str).unwrap_or("");
    let text = match (ans, ty) {
        (Ans::NotApplicable, "not_applicable") => return Ok(()),
        (Ans::NotApplicable, _) => return Err("declined (NotApplicable)".into()),
        (Ans::Text(_), "not_applicable") => return Err("answered a task whose correct outcome is NotApplicable".into()),
        (Ans::Text(t), _) => clean_answer(t),
    };
    let flag = |k: &str| t.check.get(k).and_then(Value::as_bool).unwrap_or(false);
    let values = || -> Vec<String> {
        t.check
            .get("values")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(|v| v.as_str().map(String::from)).collect())
            .unwrap_or_default()
    };
    match ty {
        "exact" => check_exact(&text, &t.expected, flag("case_sensitive")),
        "numeric" => {
            check_numeric(&text, &t.expected, t.check.get("tolerance").and_then(Value::as_f64).unwrap_or(0.0), t.lang)
        }
        "contains_all" | "contains_any" => {
            let a = key_text(&text);
            let vals = values();
            let found = vals.iter().filter(|v| contains_word(&a, &key_text(v))).count();
            let ok = if ty == "contains_all" { found == vals.len() && !vals.is_empty() } else { found > 0 };
            if ok { Ok(()) } else { Err(format!("{found}/{} values found", vals.len())) }
        }
        "regex" => {
            let p = t.check.get("pattern").and_then(Value::as_str).unwrap_or("");
            let re = regex_lite::Regex::new(p).map_err(|e| format!("bad pattern: {e}"))?;
            if re.is_match(&text) { Ok(()) } else { Err(format!("does not match /{p}/")) }
        }
        "json_equal" => {
            let e: Value = serde_json::from_str(&t.expected).map_err(|e| format!("expected is not JSON: {e}"))?;
            let a = first_json(&text).ok_or("no JSON in the answer")?;
            let o = JsonOpts {
                ignore_extra_keys: flag("ignore_extra_keys"),
                normalize_strings: flag("normalize_strings"),
                unordered_arrays: flag("unordered_arrays"),
            };
            if json_eq(&a, &e, o) { Ok(()) } else { Err(format!("expected {e}")) }
        }
        "choice" => {
            let options: Vec<String> = t
                .check
                .get("options")
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(|v| v.as_str().map(String::from)).collect())
                .unwrap_or_default();
            let sel = selected_option(&text, &options)?;
            if key_text(sel) == key_text(&t.expected) { Ok(()) } else { Err(format!("chose `{sel}`")) }
        }
        other => Err(format!("unsupported check `{other}`")),
    }
}

// ---------------------------------------------------------------------------------------

#[derive(Default)]
struct Stats {
    n: usize,
    answered: usize,
    correct: usize,
    wrong: usize,
    na: usize,
    na_expected: usize,
    traps: usize,
    trap_wrong: usize,
}

impl Stats {
    fn add(&mut self, trap: bool, answered: bool, pass: bool, expects_na: bool) {
        self.n += 1;
        self.traps += trap as usize;
        if answered {
            self.answered += 1;
            if pass {
                self.correct += 1;
            } else {
                self.wrong += 1;
                self.trap_wrong += trap as usize;
            }
        } else {
            self.na += 1;
            self.na_expected += expects_na as usize;
        }
    }
    fn json(&self) -> Value {
        let acc = if self.answered == 0 { 1.0 } else { self.correct as f64 / self.answered as f64 };
        json!({
            "n": self.n, "answered": self.answered, "correct_answered": self.correct, "wrong_answered": self.wrong,
            "not_applicable": self.na, "not_applicable_expected": self.na_expected,
            "accuracy_answered": acc, "na_share": self.na as f64 / self.n.max(1) as f64,
            "traps": self.traps, "trap_wrong": self.trap_wrong,
        })
    }
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let rank = ((p / 100.0) * sorted.len() as f64).ceil() as usize;
    sorted[rank.clamp(1, sorted.len()) - 1]
}

fn read_first_line(path: &str) -> String {
    std::fs::read_to_string(path).map(|s| s.lines().next().unwrap_or("").trim().to_string()).unwrap_or_default()
}

fn affinity() -> String {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("Cpus_allowed_list"))
                .map(|l| l.split(':').nth(1).unwrap_or("").trim().to_string())
        })
        .unwrap_or_default()
}

fn run_once(ex: &AlgoExecutor, prompt: &str) -> Result<String, NanoError> {
    ex.run_step("auto", prompt, detect_language(prompt)).map(|o| o.output.to_text())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut files: Vec<PathBuf> = Vec::new();
    let mut iters = 30usize;
    let mut json_out: Option<PathBuf> = None;
    let mut show = 40usize;
    let mut slow = 5usize;
    let mut queries: Vec<String> = Vec::new();
    let mut show_na = false;
    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--iters" => iters = it.next().and_then(|v| v.parse().ok()).unwrap_or(iters),
            "--json" => json_out = it.next().map(PathBuf::from),
            "--show" => show = it.next().and_then(|v| v.parse().ok()).unwrap_or(show),
            "--slow" => slow = it.next().and_then(|v| v.parse().ok()).unwrap_or(slow),
            "--query" => queries.extend(it.next()),
            "--na" => show_na = true,
            "-h" | "--help" => {
                println!(
                    "algo-eval [FILE.jsonl ...] [--iters N] [--json OUT] [--show N] [--slow N] [--na] [--query TEXT]"
                );
                return;
            }
            _ => files.push(PathBuf::from(a)),
        }
    }
    let ex = AlgoExecutor::new();
    if !queries.is_empty() {
        for q in queries {
            match ex.run_step("auto", &q, detect_language(&q)) {
                Ok(o) => println!("{q}\n  -> [{}] {}", o.executor, o.output.to_text()),
                Err(e) => println!("{q}\n  -> {e}"),
            }
        }
        return;
    }
    if files.is_empty() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../datasets/algo");
        files = ["dev.jsonl", "test.jsonl", "traps.jsonl"].iter().map(|f| dir.join(f)).collect();
    }
    let mut tasks = Vec::new();
    for f in &files {
        match load(f) {
            Ok(t) => tasks.extend(t),
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(2);
            }
        }
    }
    let load_before = read_first_line("/proc/loadavg");

    // Correctness pass.
    let mut by_split: BTreeMap<String, Stats> = BTreeMap::new();
    let mut by_class: BTreeMap<String, Stats> = BTreeMap::new();
    let mut failures: Vec<Value> = Vec::new();
    let mut self_check_errors = Vec::new();
    let prompts: Vec<String> = tasks
        .iter()
        .map(|t| match &t.context {
            Some(c) if !c.is_empty() => format!("{c}\n\n{}", t.input),
            _ => t.input.clone(),
        })
        .collect();
    for (t, prompt) in tasks.iter().zip(&prompts) {
        let ty = t.check.get("type").and_then(Value::as_str).unwrap_or("");
        if ty != "not_applicable"
            && let Err(e) = grade(t, &Ans::Text(&t.expected))
        {
            self_check_errors.push(format!("{}: expected answer fails its own check: {e}", t.id));
        }
        let res = run_once(&ex, prompt);
        let (answered, verdict, shown) = match &res {
            Ok(text) => (true, grade(t, &Ans::Text(text)), text.clone()),
            Err(NanoError::NotApplicable { reason }) => {
                (false, grade(t, &Ans::NotApplicable), format!("NotApplicable: {reason}"))
            }
            Err(e) => (true, Err(format!("engine error: {e}")), e.to_string()),
        };
        let pass = verdict.is_ok();
        let expects_na = ty == "not_applicable";
        by_split.entry(t.split.clone()).or_default().add(t.trap, answered, pass, expects_na);
        by_class.entry(format!("{}/{}", t.split, t.class)).or_default().add(t.trap, answered, pass, expects_na);
        if show_na && !answered && !expects_na {
            println!("NA {}: {} -> {}", t.id, t.input.replace('\n', " "), shown);
        }
        if answered && !pass || (!answered && expects_na && !pass) {
            failures.push(
                json!({"id": t.id, "input": t.input, "expected": t.expected, "answer": shown, "why": verdict.err()}),
            );
        }
    }

    // Latency pass: every task `iters` times, round-robin (warm caches like a server would be).
    for p in &prompts {
        let _ = run_once(&ex, p);
    }
    let mut lat: Vec<f64> = Vec::with_capacity(prompts.len() * iters);
    let mut lat_answered: Vec<f64> = Vec::new();
    let mut per_task: Vec<Vec<f64>> = vec![Vec::with_capacity(iters); prompts.len()];
    for _ in 0..iters {
        for (i, p) in prompts.iter().enumerate() {
            let s = Instant::now();
            let r = run_once(&ex, p);
            let ms = s.elapsed().as_secs_f64() * 1000.0;
            lat.push(ms);
            per_task[i].push(ms);
            if r.is_ok() {
                lat_answered.push(ms);
            }
        }
    }
    // Slowest tasks by their median time (stable under scheduler noise, unlike max).
    let mut medians: Vec<(f64, usize)> = per_task
        .iter_mut()
        .enumerate()
        .map(|(i, v)| {
            v.sort_by(f64::total_cmp);
            (percentile(v, 50.0), i)
        })
        .collect();
    medians.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut med_sorted: Vec<f64> = medians.iter().map(|m| m.0).collect();
    med_sorted.sort_by(f64::total_cmp);
    lat.sort_by(f64::total_cmp);
    lat_answered.sort_by(f64::total_cmp);
    let load_after = read_first_line("/proc/loadavg");

    println!("algo-eval: {} tasks from {} file(s)", tasks.len(), files.len());
    println!(
        "{:<8} {:>5} {:>8} {:>8} {:>6} {:>10} {:>8} {:>6} {:>10}",
        "split", "n", "answered", "correct", "wrong", "acc(ans)", "NA", "NA%", "trap_wrong"
    );
    for (k, s) in &by_split {
        let acc = if s.answered == 0 { 100.0 } else { 100.0 * s.correct as f64 / s.answered as f64 };
        println!(
            "{:<8} {:>5} {:>8} {:>8} {:>6} {:>9.2}% {:>8} {:>5.1}% {:>10}",
            k,
            s.n,
            s.answered,
            s.correct,
            s.wrong,
            acc,
            s.na,
            100.0 * s.na as f64 / s.n.max(1) as f64,
            format!("{}/{}", s.trap_wrong, s.traps)
        );
    }
    println!("\nper class (split/class: answered/n, wrong, NA):");
    for (k, s) in &by_class {
        println!("  {:<28} {:>4}/{:<4} wrong {:<3} NA {}", k, s.answered, s.n, s.wrong, s.na);
    }
    println!(
        "\nlatency over {} runs ({} iters): p50 {:.4} ms, p99 {:.4} ms, max {:.4} ms; answered-only p50 {:.4} ms, p99 {:.4} ms",
        lat.len(),
        iters,
        percentile(&lat, 50.0),
        percentile(&lat, 99.0),
        lat.last().copied().unwrap_or(0.0),
        percentile(&lat_answered, 50.0),
        percentile(&lat_answered, 99.0)
    );
    println!(
        "per-task medians (scheduler noise removed): p50 {:.4} ms, p99 {:.4} ms, max {:.4} ms",
        percentile(&med_sorted, 50.0),
        percentile(&med_sorted, 99.0),
        med_sorted.last().copied().unwrap_or(0.0)
    );
    if iters > 0 && slow > 0 {
        println!("slowest tasks by median:");
        for (ms, i) in medians.iter().take(slow) {
            let p: String = prompts[*i].chars().take(90).collect();
            println!("  {ms:>8.4} ms  {}", p.replace('\n', " "));
        }
    }
    println!("cpu affinity: {}; loadavg before: {load_before}; after: {load_after}", affinity());
    println!("build: {}", if cfg!(debug_assertions) { "debug (latency not representative)" } else { "release" });
    if !self_check_errors.is_empty() {
        println!("\nDATASET SELF-CHECK ERRORS ({}):", self_check_errors.len());
        for e in self_check_errors.iter().take(show) {
            println!("  {e}");
        }
    }
    if !failures.is_empty() {
        println!("\nfailures ({}):", failures.len());
        for f in failures.iter().take(show) {
            println!("  {f}");
        }
    }
    if let Some(path) = json_out {
        let report = json!({
            "files": files.iter().map(|f| f.display().to_string()).collect::<Vec<_>>(),
            "splits": by_split.iter().map(|(k, s)| (k.clone(), s.json())).collect::<serde_json::Map<_, _>>(),
            "classes": by_class.iter().map(|(k, s)| (k.clone(), s.json())).collect::<serde_json::Map<_, _>>(),
            "latency_ms": {"runs": lat.len(), "iters": iters, "p50": percentile(&lat, 50.0), "p99": percentile(&lat, 99.0),
                "max": lat.last().copied().unwrap_or(0.0), "answered_p50": percentile(&lat_answered, 50.0),
                "answered_p99": percentile(&lat_answered, 99.0), "task_median_p50": percentile(&med_sorted, 50.0),
                "task_median_p99": percentile(&med_sorted, 99.0), "task_median_max": med_sorted.last().copied().unwrap_or(0.0)},
            "env": {"cpu_affinity": affinity(), "loadavg_before": load_before, "loadavg_after": load_after,
                "release": !cfg!(debug_assertions)},
            "self_check_errors": self_check_errors,
            "failures": failures,
        });
        if let Err(e) = std::fs::write(&path, serde_json::to_string_pretty(&report).unwrap_or_default()) {
            eprintln!("error: {}: {e}", path.display());
        }
    }
    let wrong: usize = by_split.values().map(|s| s.wrong).sum();
    if wrong > 0 || !self_check_errors.is_empty() {
        std::process::exit(1);
    }
}
