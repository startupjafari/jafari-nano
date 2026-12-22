//! Output constraints the request itself asks for (constrained decoding, TD-057).
//!
//! When a user asks for "only JSON with keys "a", "b" (число)" the answer format is fixed by
//! the request. A JSON schema built from that instruction lets the runtime constrain the
//! output (llama-server `response_format`): the model cannot wrap the object in a code
//! fence, add prose, drop or rename a key, or quote a number. A small model then gets the
//! format right as often as a large one, and its answer has no extra tokens.
//!
//! Only explicit instructions count: the word JSON, a "keys/fields" word and at least one
//! quoted key name. Types come from hints next to a key — `"age" (число)`, `(age is a
//! number)`, `"tags" (list)` — and default to a string.

use serde_json::{Map, Value, json};

/// Longest key name taken as a JSON key (longer quoted text is content, not a key).
const MAX_KEY_LEN: usize = 40;
/// At most this many keys: a longer list is unlikely to be a key list.
const MAX_KEYS: usize = 24;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KeyType {
    String,
    Number,
    Boolean,
    StringList,
}

impl KeyType {
    fn schema(self) -> Value {
        match self {
            KeyType::String => json!({"type": "string"}),
            KeyType::Number => json!({"type": "number"}),
            KeyType::Boolean => json!({"type": "boolean"}),
            KeyType::StringList => json!({"type": "array", "items": {"type": "string"}}),
        }
    }
}

fn lower(s: &str) -> String {
    s.to_lowercase()
}

/// The instruction part of a request asks for a JSON answer with named keys.
fn asks_for_json_keys(instr: &str) -> bool {
    let l = lower(instr);
    let json = l.contains("json");
    let keys = ["ключ", "пол", "key", "field", "propert", "кілт", "өріс"].iter().any(|w| l.contains(w));
    // The answer itself must be the JSON ("верни/выведи/ответь JSON", "return/output JSON",
    // "only JSON", "в формате JSON"), not a question about JSON.
    let answer = [
        "верни",
        "вернуть",
        "выведи",
        "ответь",
        "дай ",
        "отдай",
        "сформируй",
        "в формате json",
        "в виде json",
        "только json",
        "return",
        "output",
        "respond",
        "reply",
        "give ",
        "only json",
        "as json",
        "in json",
        "json format",
        "қайтар",
        "тек json",
    ]
    .iter()
    .any(|w| l.contains(w));
    json && keys && answer
}

/// Type hint in a fragment written right after a key (inside parentheses or after a dash).
fn hint_type(hint: &str) -> Option<KeyType> {
    let l = lower(hint);
    let has = |ws: &[&str]| ws.iter().any(|w| l.contains(w));
    if has(&["список", "массив", "list", "array", "тізім"]) {
        Some(KeyType::StringList)
    } else if has(&["true/false", "boolean", "bool", "логическ", "да/нет", "yes/no"]) {
        Some(KeyType::Boolean)
    } else if has(&["числ", "number", "integer", "numeric", "сан", "цифр"]) {
        Some(KeyType::Number)
    } else {
        None
    }
}

/// Characters that open/close a quoted key name.
fn is_quote(c: char) -> bool {
    matches!(c, '"' | '«' | '»' | '“' | '”' | '`' | '\'')
}

fn key_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_' || c == '-' || c == '.'
}

/// Quoted key names of the instruction, in order, with the text that follows each one up
/// to the next key (where a type hint is written).
fn quoted_keys(instr: &str) -> Vec<(String, String)> {
    let chars: Vec<(usize, char)> = instr.char_indices().collect();
    let mut found: Vec<(String, usize, usize)> = Vec::new(); // (key, start byte, end byte)
    let mut i = 0;
    while i < chars.len() {
        let (b, c) = chars[i];
        if is_quote(c) {
            let mut j = i + 1;
            while j < chars.len() && key_char(chars[j].1) {
                j += 1;
            }
            if j > i + 1 && j < chars.len() && is_quote(chars[j].1) {
                let key = &instr[chars[i + 1].0..chars[j].0];
                let first_ok = key.chars().next().is_some_and(|c| c.is_alphabetic() || c == '_');
                if first_ok && key.chars().count() <= MAX_KEY_LEN {
                    let end = chars[j].0 + chars[j].1.len_utf8();
                    found.push((key.to_string(), b, end));
                    i = j + 1;
                    continue;
                }
            }
        }
        i += 1;
    }
    let mut out = Vec::new();
    for (n, (key, _, end)) in found.iter().enumerate() {
        let next = found.get(n + 1).map_or(instr.len(), |f| f.1);
        let tail = &instr[*end..next];
        out.push((key.clone(), tail.to_string()));
    }
    out
}

/// The leading hint of a key's tail: `(…)` right after the key, or `— …` up to a comma.
fn leading_hint(tail: &str) -> &str {
    let t = tail.trim_start();
    if let Some(rest) = t.strip_prefix('(') {
        return rest.split(')').next().unwrap_or("");
    }
    for dash in ["—", "–", "- ", ":"] {
        if let Some(rest) = t.strip_prefix(dash) {
            return rest.split([',', ';', '.', '\n']).next().unwrap_or("");
        }
    }
    ""
}

/// A hint about `key` written elsewhere: `(age — число)`, `(age is a number)`.
fn named_hint(instr: &str, key: &str) -> Option<KeyType> {
    let mut rest = instr;
    while let Some(open) = rest.find('(') {
        let inner = &rest[open + 1..];
        let Some(close) = inner.find(')') else { break };
        let key_l = lower(key);
        // "(pages is a number, year is a number)": one clause per key.
        for clause in lower(&inner[..close]).split([',', ';']) {
            let clause = clause.trim().trim_matches(is_quote);
            if let Some(after) = clause.strip_prefix(&key_l)
                && after.trim_start_matches(is_quote).starts_with([' ', '—', '–', '-', ':'])
                && let Some(t) = hint_type(after)
            {
                return Some(t);
            }
        }
        rest = &inner[close..];
    }
    None
}

/// The text before the data to extract: `Текст: "…"` / `Text: "…"` starts the content, and
/// quoted words in the content are not key names.
fn instruction_part(text: &str) -> &str {
    let l = lower(text);
    let markers = ["текст:", "text:", "мәтін:", "сообщение:", "message:", "данные:", "input:"];
    let cut = markers.iter().filter_map(|m| l.find(m)).min();
    match cut {
        // `to_lowercase` keeps byte offsets for these ASCII/Cyrillic markers only when the
        // prefix lowercases to the same length; fall back to the whole text otherwise.
        Some(i) if text.is_char_boundary(i) && lower(&text[..i]).len() == i => &text[..i],
        _ => text,
    }
}

/// JSON schema for "only JSON with keys …" requests, or `None` when the request does not
/// fix the keys. All keys are required, in the order written, with no other keys.
pub fn requested_json_schema(text: &str) -> Option<Value> {
    let instr = instruction_part(text);
    if !asks_for_json_keys(instr) {
        return None;
    }
    let keys = quoted_keys(instr);
    if keys.is_empty() || keys.len() > MAX_KEYS {
        return None;
    }
    let mut props = Map::new();
    let mut required = Vec::new();
    for (key, tail) in &keys {
        if props.contains_key(key) {
            continue;
        }
        let t = hint_type(leading_hint(tail)).or_else(|| named_hint(instr, key)).unwrap_or(KeyType::String);
        props.insert(key.clone(), t.schema());
        required.push(Value::String(key.clone()));
    }
    Some(json!({
        "type": "object",
        "properties": Value::Object(props),
        "required": required,
        "additionalProperties": false,
    }))
}

/// Lowercase with `ё` folded and runs of whitespace collapsed, for a containment check.
fn fold_text(s: &str) -> String {
    lower(s).replace('ё', "е").split_whitespace().collect::<Vec<_>>().join(" ")
}

fn collect_strings<'a>(v: &'a Value, out: &mut Vec<&'a str>) {
    match v {
        Value::String(s) => out.push(s),
        Value::Array(a) => a.iter().for_each(|x| collect_strings(x, out)),
        Value::Object(o) => o.values().for_each(|x| collect_strings(x, out)),
        _ => {}
    }
}

/// String values of an extraction answer that do not occur in the data of the request.
///
/// An extracted name, city or product is copied from the text; a value that is not there
/// is either normalized (a case form, a translation) or miscopied by the model (a typo).
/// The planner escalates such an answer to the next tier: a correct normalized value costs
/// one more call, a miscopied one is fixed. Only values with at least three letters count
/// (numbers, dates and codes are checked by the schema); an answer that is not JSON gives
/// nothing here (the schema validator reports it).
pub fn values_missing_from_text(text: &str, answer: &str) -> Vec<String> {
    let Ok(v) = serde_json::from_str::<Value>(answer.trim()) else { return Vec::new() };
    let instr = instruction_part(text);
    let data = fold_text(if instr.len() < text.len() { &text[instr.len()..] } else { text });
    let mut values = Vec::new();
    collect_strings(&v, &mut values);
    values
        .into_iter()
        .filter(|s| s.chars().filter(|c| c.is_alphabetic()).count() >= 3)
        .filter(|s| !data.contains(&fold_text(s)))
        .map(str::to_string)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_are_checked_against_the_data() {
        let q = "Верни только JSON с ключами \"city\", \"item\", \"n\" (число). Текст: \"Купил в Алматы два ёлочных шара, всего 2.\"";
        assert!(values_missing_from_text(q, r#"{"city": "Алматы", "item": "елочных шара", "n": 2}"#).is_empty());
        assert_eq!(values_missing_from_text(q, r#"{"city": "Алмата", "item": "шара", "n": 2}"#), vec!["Алмата"]);
        // A key name that also appears in the instruction is not data.
        let q2 = "Return only JSON with keys \"city\". Text: \"We met in Paris.\"";
        assert_eq!(values_missing_from_text(q2, r#"{"city": "city"}"#), vec!["city"]);
        // Short codes, numbers and non-JSON answers are left to the schema check.
        assert!(values_missing_from_text(q2, r#"{"city": "NY", "n": 5}"#).is_empty());
        assert!(values_missing_from_text(q2, "Paris").is_empty());
    }

    fn types(v: &Value) -> Vec<(String, String)> {
        let props = v["properties"].as_object().unwrap();
        v["required"]
            .as_array()
            .unwrap()
            .iter()
            .map(|k| {
                let k = k.as_str().unwrap();
                (k.to_string(), props[k]["type"].as_str().unwrap().to_string())
            })
            .collect()
    }

    fn pairs(p: &[(&str, &str)]) -> Vec<(String, String)> {
        p.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect()
    }

    #[test]
    fn keys_and_types_from_a_russian_request() {
        let s = requested_json_schema(
            "Достань из письма данные и верни только JSON с ключами \"client\", \"total\" (сумма, число), \
             \"paid\" (true/false), \"items\" (список). Текст: \"Клиент «Ромашка» оплатил 3 позиции.\"",
        )
        .unwrap();
        assert_eq!(
            types(&s),
            pairs(&[("client", "string"), ("total", "number"), ("paid", "boolean"), ("items", "array")])
        );
        assert_eq!(s["additionalProperties"], false);
    }

    #[test]
    fn named_hint_after_the_key_list() {
        let s = requested_json_schema(
            "Return only JSON with keys \"title\", \"year\", \"pages\" (pages is a number, year is a number). \
             Text: \"'Dune' came out in 1965 and has 412 pages.\"",
        )
        .unwrap();
        assert_eq!(types(&s), pairs(&[("title", "string"), ("year", "number"), ("pages", "number")]));
    }

    #[test]
    fn quoted_words_in_the_content_are_not_keys() {
        let s = requested_json_schema(
            "Верни JSON с полями «city», «temp» (число). Текст: \"В «Алматы» сегодня \"жарко\", +31.\"",
        )
        .unwrap();
        assert_eq!(types(&s), pairs(&[("city", "string"), ("temp", "number")]));
    }

    #[test]
    fn no_schema_without_an_explicit_key_list() {
        assert!(requested_json_schema("Сделай JSON из этого списка покупок: хлеб, молоко").is_none());
        assert!(requested_json_schema("What is JSON?").is_none());
        assert!(requested_json_schema("Translate \"key\" into Russian").is_none());
        assert!(requested_json_schema("Объясни, что такое ключ \"id\" в JSON-схеме и зачем он нужен").is_none());
    }
}
