//! JSON operations: validate, pretty-print, minify, JSON Schema validation (a documented
//! subset), and simple transforms (count, keys, pick fields, get a path, flatten, sort by
//! a field, sort keys, sort an array, sum/min/max/average).
//!
//! The parser is our own (strict RFC 8259, ~250 lines) instead of `serde_json::Value`
//! because we must keep number lexemes (`12345678901234567890`, `1.10`) and key order
//! exactly, report line/column errors and detect duplicate keys. The alternative —
//! serde_json's `arbitrary_precision` + `preserve_order` features — would change number
//! and map behaviour for every crate in the workspace (feature unification).

use crate::common::{AlgoResult, Answer, Input, Lang, Module, NotApplicable, na, refuse};
use crate::num::{self, Q};
use num_traits::{Signed, Zero};
use std::fmt::Write as _;

const M: Module = Module::Json;
const MAX_DEPTH: usize = 128;

/// JSON value with order-preserving objects and raw number lexemes.
#[derive(Debug, Clone, PartialEq)]
pub enum J {
    Null,
    Bool(bool),
    Num(String),
    Str(String),
    Arr(Vec<J>),
    Obj(Vec<(String, J)>),
}

impl J {
    fn type_name(&self) -> &'static str {
        match self {
            J::Null => "null",
            J::Bool(_) => "boolean",
            J::Num(n) => {
                if num_is_integer(n) {
                    "integer"
                } else {
                    "number"
                }
            }
            J::Str(_) => "string",
            J::Arr(_) => "array",
            J::Obj(_) => "object",
        }
    }

    pub(crate) fn get_key(&self, key: &str) -> Option<&J> {
        self.get(key)
    }

    fn get(&self, key: &str) -> Option<&J> {
        match self {
            J::Obj(m) => m.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// Convert to `serde_json::Value` only when every number round-trips exactly.
    pub fn to_serde(&self) -> Option<serde_json::Value> {
        use serde_json::Value;
        Some(match self {
            J::Null => Value::Null,
            J::Bool(b) => Value::Bool(*b),
            J::Num(n) => {
                if let Ok(i) = n.parse::<i64>() {
                    Value::from(i)
                } else if let Ok(u) = n.parse::<u64>() {
                    Value::from(u)
                } else {
                    let f: f64 = n.parse().ok()?;
                    let v = serde_json::Number::from_f64(f)?;
                    if v.to_string() != *n {
                        return None;
                    }
                    Value::Number(v)
                }
            }
            J::Str(s) => Value::String(s.clone()),
            J::Arr(a) => Value::Array(a.iter().map(J::to_serde).collect::<Option<_>>()?),
            J::Obj(m) => {
                let mut seen = std::collections::HashSet::new();
                let mut map = serde_json::Map::new();
                for (k, v) in m {
                    if !seen.insert(k) {
                        return None;
                    }
                    map.insert(k.clone(), v.to_serde()?);
                }
                // Without serde_json's `preserve_order` the map is sorted: not lossless.
                if !map.keys().eq(m.iter().map(|(k, _)| k)) {
                    return None;
                }
                Value::Object(map)
            }
        })
    }
}

fn num_is_integer(n: &str) -> bool {
    match num::parse_plain(n) {
        Some(q) => q.is_integer(),
        None => !n.contains(['.', 'e', 'E']),
    }
}

// ---------------------------------------------------------------------------------------
// Parser

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ErrKind {
    UnexpectedEnd,
    Unexpected { found: char, expected: &'static str },
    TrailingComma,
    BadNumber,
    BadEscape,
    ControlChar,
    LoneSurrogate,
    Trailing,
    TooDeep,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsonError {
    pub kind: ErrKind,
    /// 1-based line and column (in characters).
    pub line: usize,
    pub col: usize,
}

impl JsonError {
    pub fn render(&self, lang: Lang) -> String {
        let what = match (&self.kind, lang) {
            (ErrKind::UnexpectedEnd, Lang::Ru) => "неожиданный конец текста".to_string(),
            (ErrKind::UnexpectedEnd, Lang::En) => "unexpected end of input".to_string(),
            (ErrKind::Unexpected { found, expected }, Lang::Ru) => {
                format!("неожиданный символ `{found}`, ожидалось {expected}")
            }
            (ErrKind::Unexpected { found, expected }, Lang::En) => format!("unexpected `{found}`, expected {expected}"),
            (ErrKind::TrailingComma, Lang::Ru) => "лишняя запятая перед закрывающей скобкой".to_string(),
            (ErrKind::TrailingComma, Lang::En) => "trailing comma before a closing bracket".to_string(),
            (ErrKind::BadNumber, Lang::Ru) => "некорректное число".to_string(),
            (ErrKind::BadNumber, Lang::En) => "invalid number".to_string(),
            (ErrKind::BadEscape, Lang::Ru) => "некорректная escape-последовательность".to_string(),
            (ErrKind::BadEscape, Lang::En) => "invalid escape sequence".to_string(),
            (ErrKind::ControlChar, Lang::Ru) => "управляющий символ внутри строки".to_string(),
            (ErrKind::ControlChar, Lang::En) => "control character inside a string".to_string(),
            (ErrKind::LoneSurrogate, Lang::Ru) => "одиночный суррогат в \\u-последовательности".to_string(),
            (ErrKind::LoneSurrogate, Lang::En) => "lone surrogate in a \\u escape".to_string(),
            (ErrKind::Trailing, Lang::Ru) => "лишние символы после значения".to_string(),
            (ErrKind::Trailing, Lang::En) => "unexpected characters after the value".to_string(),
            (ErrKind::TooDeep, Lang::Ru) => format!("вложенность глубже {MAX_DEPTH}"),
            (ErrKind::TooDeep, Lang::En) => format!("nesting deeper than {MAX_DEPTH}"),
        };
        match lang {
            Lang::Ru => format!("строка {}, столбец {}: {what}", self.line, self.col),
            Lang::En => format!("line {}, column {}: {what}", self.line, self.col),
        }
    }
}

struct P<'a> {
    s: &'a str,
    b: &'a [u8],
    i: usize,
    dup_keys: Vec<String>,
}

impl P<'_> {
    fn err(&self, kind: ErrKind) -> JsonError {
        self.err_at(self.i, kind)
    }
    fn err_at(&self, at: usize, kind: ErrKind) -> JsonError {
        let at = at.min(self.s.len());
        let mut at = at;
        while !self.s.is_char_boundary(at) {
            at -= 1;
        }
        let before = &self.s[..at];
        let line = before.matches('\n').count() + 1;
        let col = before.rsplit('\n').next().map(|l| l.chars().count()).unwrap_or(0) + 1;
        JsonError { kind, line, col }
    }
    fn unexpected(&self, expected: &'static str) -> JsonError {
        match self.s[self.i..].chars().next() {
            Some(found) => self.err(ErrKind::Unexpected { found, expected }),
            None => self.err(ErrKind::UnexpectedEnd),
        }
    }
    fn ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\n' | b'\r') {
            self.i += 1;
        }
    }
    fn value(&mut self, depth: usize) -> Result<J, JsonError> {
        if depth > MAX_DEPTH {
            return Err(self.err(ErrKind::TooDeep));
        }
        self.ws();
        match self.b.get(self.i) {
            None => Err(self.err(ErrKind::UnexpectedEnd)),
            Some(b'{') => self.object(depth),
            Some(b'[') => self.array(depth),
            Some(b'"') => self.string().map(J::Str),
            Some(b't') => self.lit("true", J::Bool(true)),
            Some(b'f') => self.lit("false", J::Bool(false)),
            Some(b'n') => self.lit("null", J::Null),
            Some(c) if *c == b'-' || c.is_ascii_digit() => self.number(),
            Some(_) => Err(self.unexpected("a value")),
        }
    }
    fn lit(&mut self, word: &str, v: J) -> Result<J, JsonError> {
        if self.s[self.i..].starts_with(word) {
            self.i += word.len();
            Ok(v)
        } else {
            Err(self.unexpected("a value"))
        }
    }
    fn number(&mut self) -> Result<J, JsonError> {
        let start = self.i;
        let b = self.b;
        let mut i = self.i;
        if b[i] == b'-' {
            i += 1;
        }
        let int_start = i;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        let int_len = i - int_start;
        if int_len == 0 || (int_len > 1 && b[int_start] == b'0') {
            return Err(self.err_at(start, ErrKind::BadNumber));
        }
        if i < b.len() && b[i] == b'.' {
            i += 1;
            let f = i;
            while i < b.len() && b[i].is_ascii_digit() {
                i += 1;
            }
            if i == f {
                return Err(self.err_at(start, ErrKind::BadNumber));
            }
        }
        if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
            i += 1;
            if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
                i += 1;
            }
            let e = i;
            while i < b.len() && b[i].is_ascii_digit() {
                i += 1;
            }
            if i == e {
                return Err(self.err_at(start, ErrKind::BadNumber));
            }
        }
        self.i = i;
        Ok(J::Num(self.s[start..i].to_string()))
    }
    fn hex4(&mut self) -> Result<u32, JsonError> {
        let h = self.s.get(self.i..self.i + 4).ok_or_else(|| self.err(ErrKind::BadEscape))?;
        if !h.bytes().all(|c| c.is_ascii_hexdigit()) {
            return Err(self.err(ErrKind::BadEscape));
        }
        self.i += 4;
        u32::from_str_radix(h, 16).map_err(|_| self.err(ErrKind::BadEscape))
    }
    fn string(&mut self) -> Result<String, JsonError> {
        self.i += 1; // opening quote
        let mut out = String::new();
        loop {
            let start = self.i;
            while self.i < self.b.len() && self.b[self.i] != b'"' && self.b[self.i] != b'\\' && self.b[self.i] >= 0x20 {
                self.i += 1;
            }
            out.push_str(&self.s[start..self.i]);
            match self.b.get(self.i) {
                None => return Err(self.err(ErrKind::UnexpectedEnd)),
                Some(b'"') => {
                    self.i += 1;
                    return Ok(out);
                }
                Some(b'\\') => {
                    self.i += 1;
                    let c = *self.b.get(self.i).ok_or_else(|| self.err(ErrKind::UnexpectedEnd))?;
                    self.i += 1;
                    match c {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hi = self.hex4()?;
                            let cp = if (0xD800..0xDC00).contains(&hi) {
                                if !self.s[self.i..].starts_with("\\u") {
                                    return Err(self.err(ErrKind::LoneSurrogate));
                                }
                                self.i += 2;
                                let lo = self.hex4()?;
                                if !(0xDC00..0xE000).contains(&lo) {
                                    return Err(self.err(ErrKind::LoneSurrogate));
                                }
                                0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00)
                            } else if (0xDC00..0xE000).contains(&hi) {
                                return Err(self.err(ErrKind::LoneSurrogate));
                            } else {
                                hi
                            };
                            out.push(char::from_u32(cp).ok_or_else(|| self.err(ErrKind::BadEscape))?);
                        }
                        _ => return Err(self.err_at(self.i - 2, ErrKind::BadEscape)),
                    }
                }
                Some(_) => return Err(self.err(ErrKind::ControlChar)),
            }
        }
    }
    fn array(&mut self, depth: usize) -> Result<J, JsonError> {
        self.i += 1;
        let mut items = Vec::new();
        self.ws();
        if self.b.get(self.i) == Some(&b']') {
            self.i += 1;
            return Ok(J::Arr(items));
        }
        loop {
            items.push(self.value(depth + 1)?);
            self.ws();
            match self.b.get(self.i) {
                Some(b',') => {
                    self.i += 1;
                    self.ws();
                    if self.b.get(self.i) == Some(&b']') {
                        return Err(self.err(ErrKind::TrailingComma));
                    }
                }
                Some(b']') => {
                    self.i += 1;
                    return Ok(J::Arr(items));
                }
                _ => return Err(self.unexpected("`,` or `]`")),
            }
        }
    }
    fn object(&mut self, depth: usize) -> Result<J, JsonError> {
        self.i += 1;
        let mut items: Vec<(String, J)> = Vec::new();
        self.ws();
        if self.b.get(self.i) == Some(&b'}') {
            self.i += 1;
            return Ok(J::Obj(items));
        }
        loop {
            self.ws();
            if self.b.get(self.i) != Some(&b'"') {
                return Err(self.unexpected("a string key"));
            }
            let k = self.string()?;
            self.ws();
            if self.b.get(self.i) != Some(&b':') {
                return Err(self.unexpected("`:`"));
            }
            self.i += 1;
            let v = self.value(depth + 1)?;
            if items.iter().any(|(x, _)| *x == k) && !self.dup_keys.contains(&k) {
                self.dup_keys.push(k.clone());
            }
            items.push((k, v));
            self.ws();
            match self.b.get(self.i) {
                Some(b',') => {
                    self.i += 1;
                    self.ws();
                    if self.b.get(self.i) == Some(&b'}') {
                        return Err(self.err(ErrKind::TrailingComma));
                    }
                }
                Some(b'}') => {
                    self.i += 1;
                    return Ok(J::Obj(items));
                }
                _ => return Err(self.unexpected("`,` or `}`")),
            }
        }
    }
}

/// Parse one JSON value at the start of `s`; returns the value, bytes consumed and the
/// duplicate keys seen.
pub fn parse_prefix(s: &str) -> Result<(J, usize, Vec<String>), JsonError> {
    let mut p = P { s, b: s.as_bytes(), i: 0, dup_keys: Vec::new() };
    let v = p.value(0)?;
    Ok((v, p.i, p.dup_keys))
}

/// Parse exactly one JSON document (only whitespace may follow).
pub fn parse(s: &str) -> Result<J, JsonError> {
    let mut p = P { s, b: s.as_bytes(), i: 0, dup_keys: Vec::new() };
    let v = p.value(0)?;
    p.ws();
    if p.i != s.len() {
        return Err(p.err(ErrKind::Trailing));
    }
    Ok(v)
}

// ---------------------------------------------------------------------------------------
// Serializer

fn esc(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Minified JSON.
pub fn minify(v: &J) -> String {
    let mut out = String::new();
    write_min(v, &mut out);
    out
}

fn write_min(v: &J, out: &mut String) {
    match v {
        J::Null => out.push_str("null"),
        J::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        J::Num(n) => out.push_str(n),
        J::Str(s) => esc(s, out),
        J::Arr(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_min(x, out);
            }
            out.push(']');
        }
        J::Obj(m) => {
            out.push('{');
            for (i, (k, x)) in m.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                esc(k, out);
                out.push(':');
                write_min(x, out);
            }
            out.push('}');
        }
    }
}

/// Pretty JSON with a 2-space indent (same layout as `serde_json::to_string_pretty` and
/// Python's `json.dumps(indent=2, ensure_ascii=False)`).
pub fn pretty(v: &J) -> String {
    let mut out = String::new();
    write_pretty(v, 0, &mut out);
    out
}

fn write_pretty(v: &J, ind: usize, out: &mut String) {
    let pad = |n: usize, out: &mut String| {
        for _ in 0..n {
            out.push_str("  ");
        }
    };
    match v {
        J::Arr(a) if !a.is_empty() => {
            out.push_str("[\n");
            for (i, x) in a.iter().enumerate() {
                pad(ind + 1, out);
                write_pretty(x, ind + 1, out);
                if i + 1 < a.len() {
                    out.push(',');
                }
                out.push('\n');
            }
            pad(ind, out);
            out.push(']');
        }
        J::Obj(m) if !m.is_empty() => {
            out.push_str("{\n");
            for (i, (k, x)) in m.iter().enumerate() {
                pad(ind + 1, out);
                esc(k, out);
                out.push_str(": ");
                write_pretty(x, ind + 1, out);
                if i + 1 < m.len() {
                    out.push(',');
                }
                out.push('\n');
            }
            pad(ind, out);
            out.push('}');
        }
        other => write_min(other, out),
    }
}

// ---------------------------------------------------------------------------------------
// Semantics helpers

fn as_q(n: &str) -> Result<Q, String> {
    num::parse_plain(n).ok_or_else(|| format!("number `{n}` is out of the supported range"))
}

/// JSON equality: numbers mathematically, objects ignoring key order.
fn json_eq(a: &J, b: &J) -> Result<bool, String> {
    Ok(match (a, b) {
        (J::Num(x), J::Num(y)) => as_q(x)? == as_q(y)?,
        (J::Arr(x), J::Arr(y)) => {
            if x.len() != y.len() {
                return Ok(false);
            }
            for (p, q) in x.iter().zip(y) {
                if !json_eq(p, q)? {
                    return Ok(false);
                }
            }
            true
        }
        (J::Obj(x), J::Obj(y)) => {
            if x.len() != y.len() {
                return Ok(false);
            }
            for (k, v) in x {
                match b.get(k) {
                    Some(w) if json_eq(v, w)? => {}
                    _ => return Ok(false),
                }
            }
            let _ = y;
            true
        }
        _ => a == b,
    })
}

// ---------------------------------------------------------------------------------------
// JSON Schema (subset)

/// Keywords we know but do not implement: a schema using them is `NotApplicable`
/// (never a silent "valid").
const UNSUPPORTED_KW: &[&str] = &[
    "unevaluatedProperties",
    "unevaluatedItems",
    "$dynamicRef",
    "$dynamicAnchor",
    "$recursiveRef",
    "$recursiveAnchor",
    "dependentSchemas",
    "dependencies",
    "contentSchema",
];

struct SchemaCtx<'a> {
    root: &'a J,
    /// Work spent so far, shared by sub-contexts (`$ref` can make a small schema
    /// exponential: `{"allOf":[{"$ref":"#"},{"$ref":"#"}]}`).
    work: &'a std::cell::Cell<usize>,
    errors: Vec<String>,
}

/// Upper bound on validation work units (schema nodes visited + item comparisons + pattern
/// input bytes / 64). Real schemas use a few hundred; beyond the bound → unsupported.
const MAX_SCHEMA_WORK: usize = 200_000;

/// Size limit for a compiled `pattern` (bytes of NFA).
const MAX_PATTERN_SIZE: usize = 1 << 20;

fn spend(cx: &SchemaCtx<'_>, units: usize) -> Result<(), String> {
    let w = cx.work.get().saturating_add(units);
    cx.work.set(w);
    if w > MAX_SCHEMA_WORK { Err("schema too complex to validate exactly".into()) } else { Ok(()) }
}

fn path_join(path: &str, key: &str) -> String {
    if key.chars().all(|c| c.is_alphanumeric() || c == '_') && !key.is_empty() {
        format!("{path}.{key}")
    } else {
        let mut k = String::new();
        esc(key, &mut k);
        format!("{path}[{k}]")
    }
}

fn resolve_ref<'a>(root: &'a J, r: &str) -> Result<&'a J, String> {
    let ptr = r.strip_prefix('#').ok_or_else(|| format!("remote $ref `{r}` is not supported"))?;
    if ptr.is_empty() {
        return Ok(root);
    }
    let ptr = ptr.strip_prefix('/').ok_or_else(|| format!("$ref `{r}`: only JSON Pointer fragments are supported"))?;
    let mut cur = root;
    for raw in ptr.split('/') {
        if raw.contains('%') {
            return Err(format!("$ref `{r}`: percent-encoding is not supported"));
        }
        let seg = raw.replace("~1", "/").replace("~0", "~");
        cur = match cur {
            J::Obj(_) => cur.get(&seg).ok_or_else(|| format!("$ref `{r}` not found"))?,
            J::Arr(a) => a
                .get(seg.parse::<usize>().map_err(|_| format!("$ref `{r}` not found"))?)
                .ok_or_else(|| format!("$ref `{r}` not found"))?,
            _ => return Err(format!("$ref `{r}` not found")),
        };
    }
    Ok(cur)
}

/// Validate; `Err` = unsupported schema feature (→ NotApplicable).
fn validate(cx: &mut SchemaCtx<'_>, schema: &J, inst: &J, path: &str, depth: usize) -> Result<bool, String> {
    if depth > 64 {
        return Err("schema recursion too deep".into());
    }
    spend(cx, 1)?;
    let m = match schema {
        J::Bool(true) => return Ok(true),
        J::Bool(false) => {
            cx.errors.push(format!("{path}: schema `false` rejects every value"));
            return Ok(false);
        }
        J::Obj(m) => m,
        _ => return Err("a schema must be an object or a boolean".into()),
    };
    for (k, _) in m {
        if UNSUPPORTED_KW.contains(&k.as_str()) {
            return Err(format!("schema keyword `{k}` is not supported"));
        }
    }
    let before = cx.errors.len();
    let kw = |k: &str| schema.get(k);
    let fail = |cx: &mut SchemaCtx<'_>, msg: String| cx.errors.push(format!("{path}: {msg}"));

    if let Some(J::Str(r)) = kw("$ref") {
        let target = resolve_ref(cx.root, r)?;
        validate(cx, target, inst, path, depth + 1)?;
    }
    if let Some(t) = kw("type") {
        let types: Vec<&str> = match t {
            J::Str(s) => vec![s.as_str()],
            J::Arr(a) => a.iter().filter_map(|x| if let J::Str(s) = x { Some(s.as_str()) } else { None }).collect(),
            _ => return Err("invalid `type`".into()),
        };
        let actual = inst.type_name();
        let ok = types.iter().any(|t| *t == actual || (*t == "number" && actual == "integer"));
        if !ok {
            fail(cx, format!("expected {}, got {actual}", types.join(" | ")));
        }
    }
    if let Some(J::Arr(options)) = kw("enum") {
        let mut found = false;
        for o in options {
            if json_eq(o, inst)? {
                found = true;
                break;
            }
        }
        if !found {
            fail(cx, format!("value {} is not in enum", minify(inst)));
        }
    }
    if let Some(c) = kw("const")
        && !json_eq(c, inst)?
    {
        fail(cx, format!("value must be {}", minify(c)));
    }
    // Numbers.
    if let J::Num(n) = inst {
        let v = as_q(n)?;
        let bound = |k: &str| -> Result<Option<Q>, String> {
            match kw(k) {
                Some(J::Num(b)) => Ok(Some(as_q(b)?)),
                Some(J::Bool(_)) | None => Ok(None),
                Some(_) => Err(format!("invalid `{k}`")),
            }
        };
        let excl_flag = |k: &str| matches!(kw(k), Some(J::Bool(true)));
        if let Some(min) = bound("minimum")? {
            if excl_flag("exclusiveMinimum") {
                if v <= min {
                    fail(cx, format!("{n} must be > {}", num::format_exact(&min)));
                }
            } else if v < min {
                fail(cx, format!("{n} must be >= {}", num::format_exact(&min)));
            }
        }
        if let Some(max) = bound("maximum")? {
            if excl_flag("exclusiveMaximum") {
                if v >= max {
                    fail(cx, format!("{n} must be < {}", num::format_exact(&max)));
                }
            } else if v > max {
                fail(cx, format!("{n} must be <= {}", num::format_exact(&max)));
            }
        }
        if let Some(x) = bound("exclusiveMinimum")?
            && v <= x
        {
            fail(cx, format!("{n} must be > {}", num::format_exact(&x)));
        }
        if let Some(x) = bound("exclusiveMaximum")?
            && v >= x
        {
            fail(cx, format!("{n} must be < {}", num::format_exact(&x)));
        }
        if let Some(d) = bound("multipleOf")? {
            if !d.is_positive() {
                return Err("`multipleOf` must be > 0".into());
            }
            if !(&v / &d).is_integer() {
                fail(cx, format!("{n} is not a multiple of {}", num::format_exact(&d)));
            }
        }
    }
    // Strings.
    if let J::Str(s) = inst {
        let len = s.chars().count();
        if let Some(J::Num(x)) = kw("minLength")
            && (len as i64) < as_q(x)?.numer().try_into().unwrap_or(i64::MAX)
        {
            fail(cx, format!("string shorter than {x}"));
        }
        if let Some(J::Num(x)) = kw("maxLength")
            && (len as i64) > as_q(x)?.numer().try_into().unwrap_or(i64::MAX)
        {
            fail(cx, format!("string longer than {x}"));
        }
        if let Some(J::Str(pat)) = kw("pattern") {
            let risky = pat.contains("\\s")
                || pat.contains("\\S")
                || pat.contains("\\b")
                || pat.contains("\\B")
                || pat.contains("(?i");
            if risky && !s.is_ascii() {
                return Err("`pattern` with \\s/\\b/(?i) on non-ASCII text may differ from ECMA-262".into());
            }
            spend(cx, 1 + s.len() / 64)?;
            let re = regex_lite::RegexBuilder::new(pat)
                .size_limit(MAX_PATTERN_SIZE)
                .build()
                .map_err(|_| format!("`pattern` `{pat}` uses unsupported regex syntax"))?;
            if !re.is_match(s) {
                fail(cx, format!("string does not match pattern `{pat}`"));
            }
        }
    }
    // Arrays.
    if let J::Arr(a) = inst {
        let n = a.len() as i64;
        let int_kw = |k: &str| -> Result<Option<i64>, String> {
            match kw(k) {
                Some(J::Num(x)) => Ok(Some(num::to_i64(&as_q(x)?).ok_or_else(|| format!("invalid `{k}`"))?)),
                None => Ok(None),
                Some(_) => Err(format!("invalid `{k}`")),
            }
        };
        if let Some(x) = int_kw("minItems")?
            && n < x
        {
            fail(cx, format!("array has {n} items, fewer than {x}"));
        }
        if let Some(x) = int_kw("maxItems")?
            && n > x
        {
            fail(cx, format!("array has {n} items, more than {x}"));
        }
        if matches!(kw("uniqueItems"), Some(J::Bool(true))) {
            spend(cx, a.len().saturating_mul(a.len()) / 2)?;
            'outer: for i in 0..a.len() {
                for j in i + 1..a.len() {
                    if json_eq(&a[i], &a[j])? {
                        fail(cx, format!("items {i} and {j} are equal (uniqueItems)"));
                        break 'outer;
                    }
                }
            }
        }
        let mut start = 0;
        if let Some(J::Arr(prefix)) = kw("prefixItems") {
            for (i, (s, x)) in prefix.iter().zip(a).enumerate() {
                validate(cx, s, x, &format!("{path}[{i}]"), depth + 1)?;
            }
            start = prefix.len();
        }
        match kw("items") {
            Some(J::Arr(tuple)) => {
                for (i, (s, x)) in tuple.iter().zip(a).enumerate() {
                    validate(cx, s, x, &format!("{path}[{i}]"), depth + 1)?;
                }
                if let Some(add) = kw("additionalItems") {
                    for (i, x) in a.iter().enumerate().skip(tuple.len()) {
                        validate(cx, add, x, &format!("{path}[{i}]"), depth + 1)?;
                    }
                }
            }
            Some(s) => {
                for (i, x) in a.iter().enumerate().skip(start) {
                    validate(cx, s, x, &format!("{path}[{i}]"), depth + 1)?;
                }
            }
            None => {}
        }
        if let Some(c) = kw("contains") {
            let mut count = 0i64;
            for x in a {
                let mut sub = SchemaCtx { root: cx.root, work: cx.work, errors: Vec::new() };
                if validate(&mut sub, c, x, path, depth + 1)? {
                    count += 1;
                }
            }
            let min = int_kw("minContains")?.unwrap_or(1);
            let max = int_kw("maxContains")?;
            if count < min || max.is_some_and(|m| count > m) {
                fail(cx, format!("{count} items match `contains`"));
            }
        }
    }
    // Objects.
    if let J::Obj(obj) = inst {
        let n = obj.len() as i64;
        if let Some(J::Arr(req)) = kw("required") {
            for r in req {
                if let J::Str(k) = r
                    && inst.get(k).is_none()
                {
                    fail(cx, format!("missing required property `{k}`"));
                }
            }
        }
        if let Some(J::Num(x)) = kw("minProperties")
            && n < num::to_i64(&as_q(x)?).unwrap_or(i64::MAX)
        {
            fail(cx, format!("object has fewer than {x} properties"));
        }
        if let Some(J::Num(x)) = kw("maxProperties")
            && n > num::to_i64(&as_q(x)?).unwrap_or(i64::MAX)
        {
            fail(cx, format!("object has more than {x} properties"));
        }
        if let Some(J::Obj(dr)) = kw("dependentRequired") {
            for (k, deps) in dr {
                if inst.get(k).is_some()
                    && let J::Arr(deps) = deps
                {
                    for d in deps {
                        if let J::Str(d) = d
                            && inst.get(d).is_none()
                        {
                            fail(cx, format!("property `{d}` is required when `{k}` is present"));
                        }
                    }
                }
            }
        }
        let props = match kw("properties") {
            Some(J::Obj(p)) => Some(p),
            None => None,
            Some(_) => return Err("invalid `properties`".into()),
        };
        let pattern_props: Vec<(regex_lite::Regex, &J)> = match kw("patternProperties") {
            Some(J::Obj(pp)) => pp
                .iter()
                .map(|(p, s)| {
                    regex_lite::RegexBuilder::new(p)
                        .size_limit(MAX_PATTERN_SIZE)
                        .build()
                        .map(|r| (r, s))
                        .map_err(|_| format!("unsupported regex `{p}`"))
                })
                .collect::<Result<_, _>>()?,
            _ => Vec::new(),
        };
        spend(cx, obj.len() * pattern_props.len())?;
        for (k, v) in obj {
            let mut matched = false;
            if let Some(p) = props
                && let Some((_, s)) = p.iter().find(|(pk, _)| pk == k)
            {
                matched = true;
                validate(cx, s, v, &path_join(path, k), depth + 1)?;
            }
            for (re, s) in &pattern_props {
                if !k.is_ascii() && (re.as_str().contains("\\w") || re.as_str().contains("\\s")) {
                    return Err("patternProperties with \\w/\\s on non-ASCII keys is not supported".into());
                }
                if re.is_match(k) {
                    matched = true;
                    validate(cx, s, v, &path_join(path, k), depth + 1)?;
                }
            }
            if !matched && let Some(add) = kw("additionalProperties") {
                if matches!(add, J::Bool(false)) {
                    fail(cx, format!("additional property `{k}` is not allowed"));
                } else {
                    validate(cx, add, v, &path_join(path, k), depth + 1)?;
                }
            }
            if let Some(pn) = kw("propertyNames") {
                validate(cx, pn, &J::Str(k.clone()), &path_join(path, k), depth + 1)?;
            }
        }
    }
    // Combinators.
    if let Some(J::Arr(all)) = kw("allOf") {
        for s in all {
            validate(cx, s, inst, path, depth + 1)?;
        }
    }
    if let Some(J::Arr(any)) = kw("anyOf") {
        let mut ok = false;
        for s in any {
            let mut sub = SchemaCtx { root: cx.root, work: cx.work, errors: Vec::new() };
            if validate(&mut sub, s, inst, path, depth + 1)? {
                ok = true;
            }
        }
        if !ok {
            fail(cx, "does not match any schema in anyOf".into());
        }
    }
    if let Some(J::Arr(one)) = kw("oneOf") {
        let mut count = 0;
        for s in one {
            let mut sub = SchemaCtx { root: cx.root, work: cx.work, errors: Vec::new() };
            if validate(&mut sub, s, inst, path, depth + 1)? {
                count += 1;
            }
        }
        if count != 1 {
            fail(cx, format!("matches {count} schemas in oneOf (exactly one required)"));
        }
    }
    if let Some(not) = kw("not") {
        let mut sub = SchemaCtx { root: cx.root, work: cx.work, errors: Vec::new() };
        if validate(&mut sub, not, inst, path, depth + 1)? {
            fail(cx, "must not match the `not` schema".into());
        }
    }
    if let Some(cond) = kw("if") {
        let mut sub = SchemaCtx { root: cx.root, work: cx.work, errors: Vec::new() };
        let branch = if validate(&mut sub, cond, inst, path, depth + 1)? { kw("then") } else { kw("else") };
        if let Some(b) = branch {
            validate(cx, b, inst, path, depth + 1)?;
        }
    }
    Ok(cx.errors.len() == before)
}

/// Validate `inst` against `schema`. `Ok(errors)` (empty = valid), `Err` = unsupported.
pub fn schema_errors(schema: &J, inst: &J) -> Result<Vec<String>, String> {
    let work = std::cell::Cell::new(0);
    let mut cx = SchemaCtx { root: schema, work: &work, errors: Vec::new() };
    validate(&mut cx, schema, inst, "$", 0)?;
    Ok(cx.errors)
}

// ---------------------------------------------------------------------------------------
// Requests

#[derive(Debug, Clone, PartialEq)]
enum Op {
    Validate,
    Schema,
    Pretty,
    Minify,
    Count,
    Keys,
    Pick(Vec<String>),
    Get(String),
    Flatten,
    SortBy(String, bool),
    SortKeys,
    SortArray(bool),
    Agg(Agg, Option<String>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Agg {
    Sum,
    Min,
    Max,
    Avg,
}

fn has_any(s: &str, keys: &[&str]) -> bool {
    keys.iter().any(|k| s.contains(k))
}

/// A field name after a marker phrase: `age`, `"age"`, `«age»`, `user.name`.
fn field_after(cmd: &str, markers: &[&str]) -> Option<String> {
    for m in markers {
        if let Some(p) = cmd.find(m) {
            let rest = cmd[p + m.len()..].trim_start();
            let rest = rest.trim_start_matches(['"', '\'', '«', '`', '“']);
            let name: String =
                rest.chars().take_while(|c| c.is_alphanumeric() || matches!(c, '_' | '-' | '.' | '[' | ']')).collect();
            let name = name.trim_end_matches('.').to_string();
            if !name.is_empty() {
                return Some(name);
            }
        }
    }
    None
}

/// Field list after "поля"/"fields": `a, b и c`, `"a", "b"`.
fn field_list(cmd: &str, markers: &[&str]) -> Option<Vec<String>> {
    for m in markers {
        if let Some(p) = cmd.find(m) {
            let mut rest = &cmd[p + m.len()..];
            for stop in [" из ", " from ", " in ", " в ", ":"] {
                if let Some(q) = rest.find(stop) {
                    rest = &rest[..q];
                }
            }
            let names: Vec<String> = rest
                .split([',', ' '])
                .map(|w| w.trim_matches(|c: char| matches!(c, '"' | '\'' | '«' | '»' | '`' | '“' | '”')))
                .filter(|w| !w.is_empty() && *w != "и" && *w != "and" && *w != "only" && *w != "только")
                .map(String::from)
                .collect();
            if !names.is_empty()
                && names.iter().all(|n| n.chars().all(|c| c.is_alphanumeric() || matches!(c, '_' | '-')))
            {
                return Some(names);
            }
            return None;
        }
    }
    None
}

/// Vocabulary of JSON commands (whole words) and stems (word prefixes). Words outside it —
/// "первый", "filter", "rename", "больше 30" — mean an operation this module does not do.
const CMD_WORDS: &[&str] = &[
    "is",
    "this",
    "the",
    "a",
    "an",
    "of",
    "in",
    "into",
    "to",
    "with",
    "by",
    "from",
    "for",
    "and",
    "as",
    "it",
    "on",
    "one",
    "single",
    "print",
    "if",
    "whether",
    "how",
    "many",
    "number",
    "get",
    "what",
    "are",
    "there",
    "top",
    "level",
    "keep",
    "only",
    "find",
    "make",
    "against",
    "please",
    "given",
    "following",
    "sum",
    "max",
    "min",
    "mean",
    "all",
    "its",
    "at",
    "у",
    "в",
    "во",
    "по",
    "из",
    "и",
    "с",
    "на",
    "для",
    "это",
    "ли",
    "данный",
    "дан",
    "дано",
    "следующий",
    "этот",
    "этом",
    "эту",
    "сколько",
    "число",
    "найди",
    "сделай",
    "выведи",
    "верни",
    "дай",
    "какие",
    "поля",
    "поле",
    "полю",
    "только",
    "пожалуйста",
    "or",
    "not",
    "ответь",
    "весь",
    "все",
    "всех",
    // Questions about elements and edits (json_data).
    "какое",
    "какой",
    "какого",
    "какая",
    "кого",
    "кому",
    "кто",
    "who",
    "which",
    "has",
    "have",
    "its",
    "their",
    "answer",
    "data",
    "дан",
    "дана",
    "даны",
    "посчитай",
    "подсчитай",
    "вычисли",
    "самая",
    "самый",
    "самое",
    "высокая",
    "высокий",
    "высокое",
    "низкая",
    "низкий",
    "низкое",
    "большая",
    "большой",
    "большое",
    "маленькая",
    "маленький",
    "дорогой",
    "дорогая",
    "дешевый",
    "дешевая",
    "старший",
    "младший",
    "молодой",
    "highest",
    "lowest",
    "most",
    "least",
    "expensive",
    "cheapest",
    "oldest",
    "youngest",
    "heaviest",
    "lightest",
    "переименуй",
    "переименовать",
    "rename",
    "добавь",
    "добавить",
    "add",
    "insert",
    "set",
    "со",
    "true",
    "false",
    "null",
    "удали",
    "удалить",
    "убери",
    "remove",
    "delete",
    "drop",
    "original",
    "исходном",
    "порядке",
    "everyone",
    "everybody",
    "names",
    "имена",
    "имен",
    "older",
    "younger",
    "than",
    "больше",
    "меньше",
    "более",
    "менее",
    "старше",
    "младше",
    "моложе",
    "лет",
    "года",
    "years",
    "old",
    "дороже",
    "дешевле",
    "over",
    "under",
    "above",
    "below",
    "least",
    "товар",
    "товара",
    "товаров",
    "предмет",
    "предмета",
    "цена",
    "цену",
    "ценой",
    "price",
    "cost",
    "возраст",
    "age",
    "зарплата",
    "зарплатой",
    "salary",
    "return",
    "property",
    "свойство",
    "people",
    "person",
    "product",
    "products",
    "люди",
    "человек",
    "сотрудник",
    "сотрудники",
    "полей",
    "данные",
    "есть",
];
const CMD_STEMS: &[&str] = &[
    "string",
    "провер",
    "валид",
    "корректн",
    "правильн",
    "отформатир",
    "форматир",
    "красив",
    "отступ",
    "читаем",
    "минифиц",
    "минимизир",
    "сожм",
    "сжат",
    "элемент",
    "количеств",
    "ключ",
    "запис",
    "объект",
    "массив",
    "перечисл",
    "списк",
    "список",
    "выбер",
    "оставь",
    "извлек",
    "значени",
    "получ",
    "достан",
    "плоск",
    "расплющ",
    "уплощ",
    "вложен",
    "сортир",
    "отсортир",
    "упорядоч",
    "убыван",
    "возраст",
    "сумм",
    "максим",
    "наибольш",
    "миним",
    "наименьш",
    "средн",
    "схем",
    "соответств",
    "являет",
    "строк",
    "одн",
    "json",
    "джейсон",
    "valid",
    "verif",
    "pars",
    "pretty",
    "prettif",
    "beautif",
    "format",
    "indent",
    "minif",
    "minimi",
    "compact",
    "compress",
    "element",
    "item",
    "entr",
    "object",
    "count",
    "key",
    "field",
    "pick",
    "select",
    "extract",
    "flatten",
    "sort",
    "order",
    "ascend",
    "descend",
    "revers",
    "total",
    "maxim",
    "minim",
    "averag",
    "larg",
    "small",
    "schema",
    "match",
    "conform",
    "valu",
    "array",
    "list",
    "check",
    "line",
    "compute",
    "calculat",
];

fn classify(cmd: &str) -> Result<Option<Op>, NotApplicable> {
    let mut ops: Vec<Op> = Vec::new();
    let schema = has_any(cmd, &["схем", "schema"]);
    if schema {
        ops.push(Op::Schema);
    } else if has_any(
        cmd,
        &[
            "валид",
            "корректн",
            "правильн",
            "проверь",
            "проверить",
            "valid",
            "check",
            "verify",
            "является ли",
            "parse",
            "распарс",
        ],
    ) {
        ops.push(Op::Validate);
    }
    if has_any(
        cmd,
        &[
            "отформатир",
            "форматир",
            "красиво",
            "pretty",
            "prettify",
            "beautify",
            "format this",
            "format the",
            "format json",
            "format it",
            "reformat",
            "с отступами",
            "indent",
            "читаем",
        ],
    ) {
        ops.push(Op::Pretty);
    }
    if has_any(
        cmd,
        &[
            "минифиц",
            "минимизир",
            "сожми",
            "сжать",
            "одну строку",
            "одной строкой",
            "minify",
            "minimize",
            "compact",
            "compress",
            "one line",
            "single line",
        ],
    ) {
        ops.push(Op::Minify);
    }
    if has_any(
        cmd,
        &[
            "сколько элементов",
            "количество элементов",
            "число элементов",
            "сколько ключей",
            "количество ключей",
            "число ключей",
            "сколько записей",
            "сколько объектов",
            "how many elements",
            "how many items",
            "how many keys",
            "how many entries",
            "how many objects",
            "count the elements",
            "count elements",
            "count items",
            "count the items",
            "count keys",
            "count the keys",
            "number of elements",
            "number of items",
            "number of keys",
            "length of",
        ],
    ) {
        ops.push(Op::Count);
    }
    if has_any(
        cmd,
        &[
            "список ключей",
            "перечисли ключи",
            "какие ключи",
            "выведи ключи",
            "ключи объекта",
            "list keys",
            "list the keys",
            "list all keys",
            "what keys",
            "get keys",
            "keys of",
            "get the keys",
            "top-level keys",
        ],
    ) && !has_any(cmd, &["сортир", "sort", "упорядоч"])
    {
        ops.push(Op::Keys);
    }
    let pick_markers = [
        "выбери поля",
        "оставь только поля",
        "оставь поля",
        "извлеки поля",
        "выбери ключи",
        "оставь только ключи",
        "pick fields",
        "pick the fields",
        "select fields",
        "select the fields",
        "keep only fields",
        "keep only the fields",
        "keep fields",
        "extract fields",
        "extract the fields",
        "pick keys",
        "keep only keys",
    ];
    if has_any(cmd, &pick_markers) {
        match field_list(cmd, &pick_markers) {
            Some(f) => ops.push(Op::Pick(f)),
            None => return Err(refuse("cannot read the field list")),
        }
    }
    let get_markers = [
        "значение у поля",
        "значение у ключа",
        "значение у",
        "значение поля",
        "значение ключа",
        "получи значение",
        "достань значение",
        "get the value of",
        "get value of",
        "value of key",
        "value of field",
        "value of the key",
        "value of the field",
        "value at",
        "the value of",
    ];
    if has_any(cmd, &get_markers) && !has_any(cmd, &pick_markers) {
        let f = field_after(
            cmd,
            &[
                "значение у поля",
                "значение у ключа",
                "значение у",
                "value of the field",
                "value of the key",
                "значение поля",
                "значение ключа",
                "value of key",
                "value of field",
                "value of the key",
                "value of the field",
                "get the value of",
                "get value of",
                "value at",
                "the value of",
                "получи значение",
                "достань значение",
            ],
        );
        match f {
            Some(f) => ops.push(Op::Get(f)),
            None => return Err(refuse("cannot read the key path")),
        }
    }
    if has_any(cmd, &["flatten", "сделай плоским", "плоский", "расплющ", "разверни вложен", "уплощ"])
    {
        ops.push(Op::Flatten);
    }
    let desc = has_any(cmd, &["убыван", "descending", "desc", "reverse", "обратн"]);
    let sort = has_any(cmd, &["сортир", "sort", "упорядоч", "order by"]);
    if sort {
        if has_any(cmd, &["ключи", "ключей", "keys"]) && !has_any(cmd, &["по ключу", "by key"]) {
            ops.push(Op::SortKeys);
        } else if let Some(f) = field_after(
            cmd,
            &[
                "по полю",
                "по ключу",
                "по значению поля",
                "by field",
                "by key",
                "by the field",
                "by the key",
                "by the",
                "order by",
                "sort by",
                " по ",
                " by ",
            ],
        ) {
            if matches!(f.as_str(), "убыванию" | "возрастанию" | "алфавиту" | "descending" | "ascending" | "value")
            {
                ops.push(Op::SortArray(desc));
            } else {
                ops.push(Op::SortBy(f, desc));
            }
        } else {
            ops.push(Op::SortArray(desc));
        }
    }
    for (keys, agg) in [
        (&["сумму", "сумма", "sum of", "total of", "the sum"][..], Agg::Sum),
        (&["максимум", "максимальное", "наибольшее", "maximum", "max ", "largest"][..], Agg::Max),
        (&["минимум", "минимальное", "наименьшее", "minimum", "min ", "smallest"][..], Agg::Min),
        (&["среднее", "average", "mean"][..], Agg::Avg),
    ] {
        if has_any(cmd, keys) {
            // A single quoted name is the field ("the sum of the \"price\" fields").
            let f = match quoted_names(cmd).as_slice() {
                [q] => Some(q.clone()),
                _ => field_after(cmd, &["по полю", "полей", "поля", "of field", "of the field", "fields", "field"]),
            };
            ops.push(Op::Agg(agg, f));
        }
    }
    match ops.len() {
        0 => Ok(None),
        1 => Ok(ops.pop()),
        _ => Err(refuse("several JSON operations requested at once")),
    }
}

pub fn solve(input: &Input<'_>) -> AlgoResult {
    let text = input.text;
    let Some(start) = text.find(['{', '[']) else {
        return Err(na("no JSON payload"));
    };
    let cmd_raw = &text[..start];
    let lang = input.command_language(cmd_raw).1;
    let cmd = cmd_raw.to_lowercase().replace('ё', "е");
    let payload = text[start..].trim_end().trim_end_matches('`').trim_end();
    // The command must mention JSON (before or right after the payload).
    let parsed = parse_prefix(payload);
    let tail = match &parsed {
        Ok((_, used, _)) => payload[*used..].trim(),
        Err(_) => "",
    };
    let tail_low = tail.to_lowercase();
    // Text between the payload and a possible second JSON value (schema connector or a
    // trailing question like "… — это валидный JSON?").
    let tail_text = match tail_low.find(['{', '[']) {
        Some(p) => &tail_low[..p],
        None => tail_low.as_str(),
    };
    let full_cmd = format!("{cmd} {tail_text}");
    // Without the word "JSON" the payload itself must be valid JSON (an array of objects
    // in "Посчитай сумму полей \"price\": [...]"); otherwise this is not a JSON request.
    if !full_cmd.contains("json") && parsed.is_err() {
        return Err(na("no JSON command"));
    }
    // A second JSON value after the payload is only allowed as a schema.
    let single_value = !tail.contains(['{', '[']);
    // Operations that name fields by meaning (edit, best element, filter).
    if let Ok((value, _, _)) = &parsed
        && single_value
        && let Some(dop) = crate::json_data::classify(&full_cmd, &quoted_names(&full_cmd), value)?
    {
        let fields = dop.fields();
        let extra =
            crate::common::uncovered(&crate::common::strip_quoted(&full_cmd), CMD_WORDS, CMD_STEMS, &fields);
        if !extra.is_empty() {
            return Err(refuse(format!(
                "the command has words this module does not interpret: {}",
                extra.join(", ")
            )));
        }
        return scalar_or_json(crate::json_data::run(&dop, value)?);
    }
    let Some(op) = classify(&full_cmd)? else {
        if !full_cmd.contains("json") {
            return Err(na("no JSON command"));
        }
        return Err(NotApplicable { reason: "JSON payload without a supported command".into(), recognized: true });
    };
    // "сумму полей \"price\"": the one quoted name is the aggregated field.
    let op = match op {
        Op::Agg(a, None) => match quoted_names(&full_cmd).as_slice() {
            [f] => Op::Agg(a, Some(f.clone())),
            _ => Op::Agg(a, None),
        },
        other => other,
    };
    let fields: Vec<String> = match &op {
        Op::Pick(f) => f.clone(),
        Op::Get(p) | Op::SortBy(p, _) | Op::Agg(_, Some(p)) => vec![p.clone()],
        _ => Vec::new(),
    };
    let extra = crate::common::uncovered(&crate::common::strip_quoted(&full_cmd), CMD_WORDS, CMD_STEMS, &fields);
    if !extra.is_empty() {
        return Err(refuse(format!("the command has words this module does not interpret: {}", extra.join(", "))));
    }
    // Quoted names in the command must be used by the operation (not silently ignored).
    let quoted: Vec<String> = quoted_names(&full_cmd).into_iter().filter(|q| !fields.contains(q)).collect();
    if !quoted.is_empty() && !matches!(op, Op::Count) {
        return Err(refuse(format!(
            "the command mentions `{}`, which this operation does not use",
            quoted.join("`, `")
        )));
    }
    // Validation reports errors as the answer; other operations need valid JSON.
    let (value, dups) = match parsed {
        Ok((v, _, dups)) => (v, dups),
        Err(e) => {
            return Ok(Answer::error(
                M,
                match lang {
                    Lang::Ru => format!("JSON невалиден: {}.", e.render(lang)),
                    Lang::En => format!("Invalid JSON: {}.", e.render(lang)),
                },
            ));
        }
    };
    let tail_is_text =
        tail.is_empty() || tail_low.contains("json") || tail.chars().all(|c| matches!(c, '?' | '.' | '!' | ' '));
    match op {
        Op::Validate => {
            if !tail_is_text {
                let e = match parse(payload) {
                    Err(e) => e,
                    Ok(_) => return Err(refuse("internal: trailing text")),
                };
                return Ok(Answer::error(
                    M,
                    lang.pick(
                        &format!("JSON невалиден: {}.", e.render(lang)),
                        &format!("Invalid JSON: {}.", e.render(lang)),
                    ),
                ));
            }
            let mut t = lang.pick("JSON валиден.", "Valid JSON.").to_string();
            if !dups.is_empty() {
                t.push_str(&match lang {
                    Lang::Ru => format!(" Внимание: повторяющиеся ключи: {}.", dups.join(", ")),
                    Lang::En => format!(" Warning: duplicate keys: {}.", dups.join(", ")),
                });
            }
            Ok(Answer::text(M, t))
        }
        Op::Schema => {
            // Second JSON value (the schema) in the tail.
            let s_start = tail
                .find(['{', '['])
                .ok_or_else(|| refuse("schema validation needs a second JSON value (the schema)"))?;
            let connector = tail[..s_start].to_lowercase();
            if !has_any(&connector, &["схем", "schema"]) {
                return Err(refuse("expected the schema after the data (\"… по схеме {…}\")"));
            }
            let schema_text = tail[s_start..].trim_end_matches('`').trim();
            let schema =
                parse(schema_text).map_err(|e| refuse(format!("schema is not valid JSON: {}", e.render(Lang::En))))?;
            let errors = schema_errors(&schema, &value).map_err(refuse)?;
            if errors.is_empty() {
                Ok(Answer::text(M, lang.pick("Соответствует схеме.", "Valid against the schema.")))
            } else {
                let shown: Vec<&str> = errors.iter().take(5).map(String::as_str).collect();
                Ok(Answer::text(
                    M,
                    match lang {
                        Lang::Ru => format!("Не соответствует схеме: {}", shown.join("; ")),
                        Lang::En => format!("Does not match the schema: {}", shown.join("; ")),
                    },
                ))
            }
        }
        _ if !tail_is_text && !single_value => Err(refuse("unexpected text after the JSON value")),
        Op::Pretty => Ok(Answer::text(M, pretty(&value))),
        Op::Minify => Ok(Answer::text(M, minify(&value))),
        Op::Count => {
            // `How many elements are in the array "items"?` counts that member.
            let target = match quoted.as_slice() {
                [] => &value,
                [path] => get_path(&value, path).ok_or_else(|| refuse(format!("no `{path}` in the JSON")))?,
                _ => return Err(refuse("several quoted names: count which one?")),
            };
            match target {
                J::Arr(_) if full_cmd.contains("ключ") || full_cmd.contains("key") => {
                    Err(refuse("keys of an array: count of what exactly?"))
                }
                J::Arr(a) => Ok(Answer::text(M, a.len().to_string())),
                J::Obj(o) => Ok(Answer::text(M, o.len().to_string())),
                _ => Err(refuse("count needs an array or an object")),
            }
        }
        Op::Keys => match &value {
            J::Obj(o) => json_answer(J::Arr(o.iter().map(|(k, _)| J::Str(k.clone())).collect())),
            _ => Err(refuse("keys are defined for an object")),
        },
        Op::Pick(fields) => {
            let pick = |v: &J| -> Result<J, NotApplicable> {
                match v {
                    J::Obj(_) => {
                        Ok(J::Obj(fields.iter().filter_map(|f| v.get(f).map(|x| (f.clone(), x.clone()))).collect()))
                    }
                    _ => Err(refuse("pick fields needs an object or an array of objects")),
                }
            };
            let r = match &value {
                J::Arr(a) => J::Arr(a.iter().map(pick).collect::<Result<_, _>>()?),
                other => pick(other)?,
            };
            json_answer(r)
        }
        Op::Get(path) => {
            let v = get_path(&value, &path).ok_or_else(|| refuse(format!("path `{path}` not found")))?;
            scalar_or_json(v.clone())
        }
        Op::Flatten => {
            let flat = |v: &J| -> Result<J, NotApplicable> {
                match v {
                    J::Obj(_) => {
                        let mut out = Vec::new();
                        flatten_into(v, "", &mut out);
                        Ok(J::Obj(out))
                    }
                    _ => Err(refuse("flatten needs an object or an array of objects")),
                }
            };
            let r = match &value {
                J::Arr(a) => J::Arr(a.iter().map(flat).collect::<Result<_, _>>()?),
                other => flat(other)?,
            };
            json_answer(r)
        }
        Op::SortBy(field, desc) => {
            let J::Arr(a) = &value else {
                return Err(refuse("sort by a field needs an array of objects"));
            };
            let keys: Vec<&J> = a
                .iter()
                .map(|x| x.get(&field))
                .collect::<Option<_>>()
                .ok_or_else(|| refuse(format!("not every element has `{field}`")))?;
            let order = sort_order(&keys, desc)?;
            json_answer(J::Arr(order.into_iter().map(|i| a[i].clone()).collect()))
        }
        Op::SortKeys => json_answer(sort_keys(&value)),
        Op::SortArray(desc) => {
            let J::Arr(a) = &value else {
                return Err(refuse("sorting needs an array"));
            };
            let refs: Vec<&J> = a.iter().collect();
            let order = sort_order(&refs, desc)?;
            json_answer(J::Arr(order.into_iter().map(|i| a[i].clone()).collect()))
        }
        Op::Agg(agg, field) => {
            let J::Arr(a) = &value else {
                return Err(refuse("aggregation needs an array"));
            };
            let vals: Vec<Q> = a
                .iter()
                .map(|x| match (&field, x) {
                    (None, J::Num(n)) => num::parse_plain(n),
                    (Some(f), J::Obj(_)) => match x.get(f) {
                        Some(J::Num(n)) => num::parse_plain(n),
                        _ => None,
                    },
                    _ => None,
                })
                .collect::<Option<_>>()
                .ok_or_else(|| refuse("aggregation needs numbers (or objects with a numeric field)"))?;
            if vals.is_empty() {
                return Err(refuse("empty array"));
            }
            let r = match agg {
                Agg::Sum => vals.iter().fold(Q::zero(), |a, b| a + b),
                Agg::Min => vals.iter().min().cloned().unwrap_or_default(),
                Agg::Max => vals.iter().max().cloned().unwrap_or_default(),
                Agg::Avg => vals.iter().fold(Q::zero(), |a, b| a + b) / num::int(vals.len() as i64),
            };
            Ok(Answer::text(M, num::format_exact(&r)))
        }
    }
}

/// A string value is answered as its text (bare), other values as JSON.
fn scalar_or_json(v: J) -> AlgoResult {
    match &v {
        J::Str(s) => Ok(Answer::text(M, s.clone())),
        _ => json_answer(v),
    }
}

fn json_answer(v: J) -> AlgoResult {
    let a = Answer::text(M, pretty(&v));
    Ok(match v.to_serde() {
        Some(s) => a.with_json(s),
        None => a,
    })
}

/// Fragments quoted with `"…"`, `«…»`, `“…”` in a command.
fn quoted_names(cmd: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur: Option<(char, String)> = None;
    for ch in cmd.chars() {
        match &mut cur {
            Some((close, s)) if ch == *close => {
                out.push(std::mem::take(s));
                cur = None;
            }
            Some((_, s)) => s.push(ch),
            None => match ch {
                '"' => cur = Some(('"', String::new())),
                '«' => cur = Some(('»', String::new())),
                '“' => cur = Some(('”', String::new())),
                _ => {}
            },
        }
    }
    out
}

fn get_path<'a>(v: &'a J, path: &str) -> Option<&'a J> {
    let mut cur = v;
    for seg in path.replace('[', ".").replace(']', "").split('.').filter(|s| !s.is_empty()) {
        cur = match cur {
            J::Obj(_) => cur.get(seg)?,
            J::Arr(a) => a.get(seg.parse::<usize>().ok()?)?,
            _ => return None,
        };
    }
    Some(cur)
}

/// Objects are flattened with `.`; arrays and scalars are kept as values.
fn flatten_into(v: &J, prefix: &str, out: &mut Vec<(String, J)>) {
    if let J::Obj(m) = v {
        for (k, x) in m {
            let key = if prefix.is_empty() { k.clone() } else { format!("{prefix}.{k}") };
            match x {
                J::Obj(inner) if !inner.is_empty() => flatten_into(x, &key, out),
                other => out.push((key, other.clone())),
            }
        }
    }
}

fn sort_keys(v: &J) -> J {
    match v {
        J::Obj(m) => {
            let mut items: Vec<(String, J)> = m.iter().map(|(k, x)| (k.clone(), sort_keys(x))).collect();
            items.sort_by(|a, b| a.0.cmp(&b.0));
            J::Obj(items)
        }
        J::Arr(a) => J::Arr(a.iter().map(sort_keys).collect()),
        other => other.clone(),
    }
}

/// Stable sort order: all numbers (by value) or all strings (by code point).
fn sort_order(keys: &[&J], desc: bool) -> Result<Vec<usize>, NotApplicable> {
    let mut idx: Vec<usize> = (0..keys.len()).collect();
    if keys.iter().all(|k| matches!(k, J::Num(_))) {
        let qs: Vec<Q> = keys
            .iter()
            .map(|k| if let J::Num(n) = k { num::parse_plain(n) } else { None })
            .collect::<Option<_>>()
            .ok_or_else(|| refuse("number out of range"))?;
        idx.sort_by(|&a, &b| if desc { qs[b].cmp(&qs[a]) } else { qs[a].cmp(&qs[b]) });
    } else if keys.iter().all(|k| matches!(k, J::Str(_))) {
        let ss: Vec<&str> = keys.iter().map(|k| if let J::Str(s) = k { s.as_str() } else { "" }).collect();
        idx.sort_by(|&a, &b| if desc { ss[b].cmp(ss[a]) } else { ss[a].cmp(ss[b]) });
    } else {
        return Err(refuse("values to sort must be all numbers or all strings"));
    }
    Ok(idx)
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
    fn parse_and_print() {
        let v = parse(r#"{"b": 12345678901234567890, "a": [1.10, true, null, "x\ny"], "c": {}}"#).unwrap();
        assert_eq!(minify(&v), r#"{"b":12345678901234567890,"a":[1.10,true,null,"x\ny"],"c":{}}"#);
        assert_eq!(pretty(&parse("[]").unwrap()), "[]");
        assert_eq!(pretty(&parse(r#"{"a":[1,2]}"#).unwrap()), "{\n  \"a\": [\n    1,\n    2\n  ]\n}");
        assert!(parse("{\"a\":1,}").is_err());
        assert!(parse("[01]").is_err());
        assert!(parse("\"\\ud800\"").is_err());
        let e = parse("{\n  \"a\": 1\n  \"b\": 2\n}").unwrap_err();
        assert_eq!((e.line, e.col), (3, 3));
        assert!(parse(&"[".repeat(500)).is_err());
    }

    #[test]
    fn data_requests_by_meaning() {
        let staff = r#"[{"name":"Ali","salary":900,"age":31},{"name":"Bo","salary":1200,"age":25}]"#;
        assert_eq!(ok(&format!("У кого самая большая зарплата? Данные: {staff}")), "Bo");
        assert_eq!(
            ok(&format!("Return the names of everyone younger than 30 from this array: {staff}")),
            "[\n  \"Bo\"\n]"
        );
        assert_eq!(ok(&format!("Посчитай сумму полей \"salary\": {staff}")), "2100");
        assert_eq!(ok("Удали ключ \"tmp\" из объекта {\"id\":1,\"tmp\":true}"), "{\n  \"id\": 1\n}");
        assert_eq!(
            ok("rename the field \"nm\" to \"name\" in {\"nm\":\"x\"}"),
            "{\n  \"name\": \"x\"\n}"
        );
        assert_eq!(ok("Есть JSON {\"a\":{\"b\":\"c\"}}. Какое значение у a.b?"), "c");
        // Unknown words still refuse; ambiguous comparisons refuse.
        assert!(solve(&Input::new(&format!("У кого самая большая зарплата в прошлом году? {staff}"))).is_err());
        assert!(solve(&Input::new(&format!("кто старше 20 и младше 30: {staff}"))).is_err());
    }

    #[test]
    fn requests() {
        assert_eq!(ok("Проверь валидность JSON: {\"a\": 1}"), "JSON валиден.");
        assert!(ok("is this valid JSON? {\"a\": 1,}").starts_with("Invalid JSON: line 1, column 9"));
        assert_eq!(ok("minify this JSON: { \"a\" : [ 1, 2 ] }"), "{\"a\":[1,2]}");
        assert_eq!(ok("отформатируй JSON {\"a\":1}"), "{\n  \"a\": 1\n}");
        assert_eq!(ok("сколько элементов в JSON массиве [1, 2, 3]"), "3");
        assert_eq!(
            ok("pick fields name, age from JSON: {\"name\": \"A\", \"age\": 3, \"x\": 1}"),
            "{\n  \"name\": \"A\",\n  \"age\": 3\n}"
        );
        assert_eq!(ok("flatten JSON {\"a\": {\"b\": 1, \"c\": {\"d\": 2}}}"), "{\n  \"a.b\": 1,\n  \"a.c.d\": 2\n}");
        assert!(
            ok("отсортируй JSON по полю age: [{\"age\": 30}, {\"age\": 20}]").starts_with("[\n  {\n    \"age\": 20")
        );
        assert_eq!(ok("sort keys of this JSON: {\"b\": 1, \"a\": 2}"), "{\n  \"a\": 2,\n  \"b\": 1\n}");
        assert_eq!(ok("sum of the JSON array [0.1, 0.2]"), "0.3");
        assert_eq!(ok("get the value of user.name in JSON {\"user\": {\"name\": \"Bo\"}}"), "\"Bo\"");
    }

    #[test]
    fn schema() {
        let s = r#"{"type":"object","required":["name"],"properties":{"name":{"type":"string","minLength":2},"age":{"type":"integer","minimum":0}},"additionalProperties":false}"#;
        assert_eq!(
            ok(&format!("validate JSON {{\"name\": \"Al\", \"age\": 3}} against schema {s}")),
            "Valid against the schema."
        );
        let bad = ok(&format!("validate JSON {{\"age\": -1, \"x\": 1}} against schema {s}"));
        assert!(bad.contains("missing required property `name`"), "{bad}");
        assert!(bad.contains("$.age: -1 must be >= 0"), "{bad}");
        assert!(bad.contains("additional property `x`"), "{bad}");
        assert!(
            solve(&Input::new(r#"validate JSON {"a":1} against schema {"unevaluatedProperties": false}"#)).is_err()
        );
        assert!(
            ok(r#"validate JSON {"n": 1.0} against schema {"properties":{"n":{"type":"integer"}}}"#)
                .starts_with("Valid")
        );
        assert!(
            ok(r#"validate JSON {"n": 0.3} against schema {"properties":{"n":{"multipleOf":0.1}}}"#)
                .starts_with("Valid")
        );
    }

    /// `$ref` reuse makes validation exponential without a work bound (would run 2^64 steps).
    #[test]
    fn schema_work_is_bounded() {
        let t = std::time::Instant::now();
        let schema = parse(r##"{"allOf":[{"$ref":"#"},{"$ref":"#"}]}"##).unwrap();
        assert!(schema_errors(&schema, &parse("1").unwrap()).is_err());
        let many: Vec<String> = (0..2000).map(|i| i.to_string()).collect();
        let arr = parse(&format!("[{}]", many.join(","))).unwrap();
        let uniq = parse(r#"{"uniqueItems":true}"#).unwrap();
        assert!(schema_errors(&uniq, &arr).is_err());
        let uniq_small = parse(&format!("[{}]", many[..100].join(","))).unwrap();
        assert_eq!(schema_errors(&uniq, &uniq_small), Ok(vec![]));
        assert!(t.elapsed() < std::time::Duration::from_secs(2), "{:?}", t.elapsed());
    }
}
