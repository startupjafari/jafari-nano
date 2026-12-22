//! JSON operations that name fields by meaning, on a payload the JSON module has parsed:
//! edit an object (add/remove/rename a field), pick the element with the largest/smallest
//! value of a field ("у какого товара самая высокая цена?"), filter elements by a numeric
//! comparison ("всех, кому больше 30 лет") and project one field.
//!
//! Fields are taken from quoted names in the command or from a small dictionary of common
//! field meanings (`цена` → `price`/`cost`, `возраст`/`старше` → `age`) that must match a key
//! that exists in the data; anything unresolved or ambiguous (ties, several candidate
//! fields, missing values) is `NotApplicable`. The JSON module checks the command
//! vocabulary afterwards, so an unknown word still refuses the whole request.

use crate::common::{NotApplicable, refuse};
use crate::json::J;
use crate::num::{self, Q};

/// A recognized data operation.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum DataOp {
    Rename(String, String),
    Remove(String),
    Add(String, J),
    /// Element with the largest (`true`) or smallest value of `by`; answer `out` of it.
    Best {
        by: String,
        max: bool,
        out: Option<String>,
    },
    /// Elements whose `field` compares to `value`; answer `out` of each.
    Filter {
        field: String,
        cmp: Cmp,
        value: Q,
        out: Option<String>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Cmp {
    Gt,
    Ge,
    Lt,
    Le,
}

impl DataOp {
    /// Field names the operation uses (they are allowed words of the command).
    pub(crate) fn fields(&self) -> Vec<String> {
        match self {
            DataOp::Rename(a, b) => vec![a.clone(), b.clone()],
            DataOp::Remove(a) | DataOp::Add(a, _) => vec![a.clone()],
            DataOp::Best { by, out, .. } => std::iter::once(by.clone()).chain(out.clone()).collect(),
            DataOp::Filter { field, out, .. } => std::iter::once(field.clone()).chain(out.clone()).collect(),
        }
    }
}

fn has(s: &str, keys: &[&str]) -> bool {
    keys.iter().any(|k| s.contains(k))
}

fn words(s: &str) -> Vec<&str> {
    s.split(|c: char| !(c.is_alphanumeric() || c == '_' || c == '.')).filter(|w| !w.is_empty()).collect()
}

/// Common field meanings: command stems → candidate key names.
const MEANINGS: &[(&[&str], &[&str])] = &[
    (
        &["цен", "стоимост", "дорог", "дешев", "price", "cost", "expensive", "cheap"],
        &["price", "cost", "цена", "стоимость", "amount"],
    ),
    (&["возраст", "старш", "старе", "молож", "младш", "молод", "лет", "age", "old", "young"], &["age", "возраст"]),
    (&["вес", "тяжел", "легч", "weigh", "heav", "light"], &["weight", "вес", "mass"]),
    (&["рост", "высот", "height", "tall"], &["height", "рост", "высота"]),
    (
        &["оценк", "балл", "score", "grade", "mark", "rating", "рейтинг"],
        &["score", "grade", "rating", "оценка", "балл"],
    ),
    (&["зарплат", "оклад", "salary", "wage", "income"], &["salary", "зарплата", "income"]),
    (&["количеств", "штук", "остат", "quantity", "qty", "stock"], &["quantity", "qty", "count", "stock", "количество"]),
];

/// Keys present in every object of `arr` with a numeric value.
fn numeric_keys(arr: &[J]) -> Vec<String> {
    let Some(J::Obj(first)) = arr.first() else {
        return Vec::new();
    };
    first
        .iter()
        .map(|(k, _)| k.clone())
        .filter(|k| arr.iter().all(|x| matches!(x.get_key(k), Some(J::Num(_)))))
        .collect()
}

fn all_keys(arr: &[J]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for x in arr {
        if let J::Obj(m) = x {
            for (k, _) in m {
                if !out.contains(k) {
                    out.push(k.clone());
                }
            }
        }
    }
    out
}

/// The numeric field a command means: a quoted/parenthesized/literal key name, else the
/// dictionary. Exactly one candidate or `None`.
fn resolve_numeric(cmd: &str, quoted: &[String], arr: &[J]) -> Result<Option<String>, NotApplicable> {
    let keys = numeric_keys(arr);
    let named: Vec<&String> = quoted.iter().filter(|q| keys.contains(q)).collect();
    if named.len() == 1 {
        return Ok(Some(named[0].clone()));
    }
    let ws = words(cmd);
    let literal: Vec<&String> = keys.iter().filter(|k| ws.iter().any(|w| *w == k.to_lowercase())).collect();
    if literal.len() == 1 {
        return Ok(Some(literal[0].clone()));
    }
    let mut found: Vec<String> = Vec::new();
    for (stems, names) in MEANINGS {
        if ws.iter().any(|w| stems.iter().any(|s| w.starts_with(s))) {
            for k in &keys {
                if names.contains(&k.to_lowercase().as_str()) && !found.contains(k) {
                    found.push(k.clone());
                }
            }
        }
    }
    match found.len() {
        0 => Ok(None),
        1 => Ok(found.pop()),
        _ => Err(refuse(format!("which field is meant: {}?", found.join(", ")))),
    }
}

/// The field to answer with: "значением поля name", "value of its name field", "имён
/// (name)", "the names of", "only the name".
fn output_field(cmd: &str, arr: &[J]) -> Option<String> {
    let keys = all_keys(arr);
    for marker in [
        "значением поля ",
        "значение поля ",
        "значения поля ",
        "значениями поля ",
        "value of its ",
        "value of the ",
        "values of the ",
        "values of their ",
        "only its ",
        "only the ",
        "только поле ",
    ] {
        if let Some(p) = cmd.find(marker) {
            let rest = cmd[p + marker.len()..].trim_start_matches(['"', '«', '\'', '`', '“']);
            let name: String = rest.chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect();
            if keys.contains(&name) {
                return Some(name);
            }
        }
    }
    // "(name)" right after a noun.
    if let Some(p) = cmd.find('(') {
        let inner: String = cmd[p + 1..].chars().take_while(|c| *c != ')').collect();
        let inner = inner.trim().trim_matches(['"', '\'', '«', '»', '`']);
        if keys.iter().any(|k| k == inner) {
            return Some(inner.to_string());
        }
    }
    let ws = words(cmd);
    let names = ["names", "имена", "имён", "имен", "названия", "name"];
    if keys.iter().any(|k| k == "name") && ws.iter().any(|w| names.contains(w)) {
        return Some("name".into());
    }
    None
}

fn number_after(cmd: &str, marker: &str) -> Option<(Q, usize)> {
    let p = cmd.find(marker)? + marker.len();
    let rest = cmd[p..].trim_start();
    let skipped = cmd.len() - p - rest.len();
    let lit: String = rest.chars().take_while(|c| c.is_ascii_digit() || matches!(c, '.' | '-')).collect();
    let lit = lit.trim_end_matches('.');
    let q = num::parse_plain(lit)?;
    Some((q, p + skipped + lit.len()))
}

/// Comparison in the command: `(cmp, value, meaning stem)`.
fn comparison(cmd: &str) -> Result<Option<(Cmp, Q)>, NotApplicable> {
    const MARKERS: &[(&str, Cmp)] = &[
        ("не меньше ", Cmp::Ge),
        ("не менее ", Cmp::Ge),
        ("не больше ", Cmp::Le),
        ("не более ", Cmp::Le),
        ("не старше ", Cmp::Le),
        ("не младше ", Cmp::Ge),
        ("at least ", Cmp::Ge),
        ("at most ", Cmp::Le),
        ("no more than ", Cmp::Le),
        ("no less than ", Cmp::Ge),
        ("больше ", Cmp::Gt),
        ("более ", Cmp::Gt),
        ("старше ", Cmp::Gt),
        ("выше ", Cmp::Gt),
        ("дороже ", Cmp::Gt),
        ("тяжелее ", Cmp::Gt),
        ("меньше ", Cmp::Lt),
        ("менее ", Cmp::Lt),
        ("младше ", Cmp::Lt),
        ("моложе ", Cmp::Lt),
        ("ниже ", Cmp::Lt),
        ("дешевле ", Cmp::Lt),
        ("легче ", Cmp::Lt),
        ("older than ", Cmp::Gt),
        ("younger than ", Cmp::Lt),
        ("more than ", Cmp::Gt),
        ("greater than ", Cmp::Gt),
        ("higher than ", Cmp::Gt),
        ("larger than ", Cmp::Gt),
        ("bigger than ", Cmp::Gt),
        ("heavier than ", Cmp::Gt),
        ("more expensive than ", Cmp::Gt),
        ("less than ", Cmp::Lt),
        ("lower than ", Cmp::Lt),
        ("smaller than ", Cmp::Lt),
        ("cheaper than ", Cmp::Lt),
        ("lighter than ", Cmp::Lt),
        ("over ", Cmp::Gt),
        ("above ", Cmp::Gt),
        ("under ", Cmp::Lt),
        ("below ", Cmp::Lt),
        (">= ", Cmp::Ge),
        ("<= ", Cmp::Le),
        ("> ", Cmp::Gt),
        ("< ", Cmp::Lt),
    ];
    let mut hits: Vec<(Cmp, Q, usize)> = Vec::new();
    let mut taken: Vec<std::ops::Range<usize>> = Vec::new();
    for (m, c) in MARKERS {
        let mut from = 0;
        while let Some(p) = cmd[from..].find(m).map(|p| p + from) {
            from = p + m.len();
            if taken.iter().any(|r| r.contains(&p)) {
                continue;
            }
            // Whole-word start.
            if cmd[..p].chars().next_back().is_some_and(char::is_alphanumeric) {
                continue;
            }
            if let Some((q, end)) = number_after(&cmd[p..], m) {
                taken.push(p..p + end);
                hits.push((*c, q, p));
            }
        }
    }
    match hits.len() {
        0 => Ok(None),
        1 => {
            let (c, q, _) = hits.pop().expect("one");
            Ok(Some((c, q)))
        }
        _ => Err(refuse("several conditions: combine them how?")),
    }
}

fn quoted_scalar(s: &str) -> Option<J> {
    let t = s.trim();
    match t {
        "true" | "истина" => Some(J::Bool(true)),
        "false" | "ложь" => Some(J::Bool(false)),
        "null" => Some(J::Null),
        _ => num::parse_plain(t).map(|_| J::Num(t.to_string())),
    }
}

/// Recognize a data operation. `cmd` is the folded command (text around the payload),
/// `quoted` its quoted names, `value` the parsed payload.
pub(crate) fn classify(cmd: &str, quoted: &[String], value: &J) -> Result<Option<DataOp>, NotApplicable> {
    // Object edits.
    if has(cmd, &["переименуй", "переименовать", "rename"]) {
        return match quoted {
            [a, b] => Ok(Some(DataOp::Rename(a.clone(), b.clone()))),
            _ => Err(refuse("rename needs the old and the new key in quotes")),
        };
    }
    let field_noun = has(cmd, &["поле", "ключ", "field", "key", "property", "свойство"]);
    if field_noun
        && has(cmd, &["удали", "убери", "удалить", "убрать", "remove", "delete", "drop"])
        && !has(cmd, &["дубликат", "duplicate", "пробел"])
    {
        return match quoted {
            [a] => Ok(Some(DataOp::Remove(a.clone()))),
            _ => Err(refuse("remove needs exactly one quoted key")),
        };
    }
    if field_noun && has(cmd, &["добавь", "добавить", "add ", "insert"]) {
        let key = quoted.first().cloned().ok_or_else(|| refuse("add needs a quoted key"))?;
        let mut val: Option<J> = None;
        for m in ["со значением", "с значением", "значением", "равным", "with value", "with the value", "set to", "="]
        {
            if let Some(p) = cmd.find(m) {
                let rest = cmd[p + m.len()..].trim_start();
                if let Some(r) = rest.strip_prefix(['"', '«']) {
                    let close = if rest.starts_with('«') { '»' } else { '"' };
                    let s: String = r.chars().take_while(|c| *c != close).collect();
                    val = Some(J::Str(s));
                } else {
                    let lit: String =
                        rest.chars().take_while(|c| c.is_alphanumeric() || matches!(c, '.' | '-')).collect();
                    let lit = lit.trim_end_matches('.');
                    val = quoted_scalar(lit);
                }
                break;
            }
        }
        let val = val.ok_or_else(|| refuse("add needs a value (\"со значением …\" / \"with value …\")"))?;
        // A string value is a second quoted name; any other quoted name is unexplained.
        let expect = if matches!(val, J::Str(_)) { 2 } else { 1 };
        if quoted.len() != expect {
            return Err(refuse("add: unexpected quoted names"));
        }
        return Ok(Some(DataOp::Add(key, val)));
    }
    let J::Arr(arr) = value else {
        return Ok(None);
    };
    if arr.is_empty() || !arr.iter().all(|x| matches!(x, J::Obj(_))) {
        return Ok(None);
    }
    // Which element has the largest/smallest value.
    let which = has(
        cmd,
        &[
            "у какого",
            "у какой",
            "у кого",
            "какой товар",
            "какой элемент",
            "какой предмет",
            "какая позиция",
            "кто ",
            "which",
            "who ",
            "what item",
            "what product",
        ],
    );
    let max = has(
        cmd,
        &[
            "самая высокая",
            "самый высокий",
            "самое высокое",
            "самая большая",
            "самый большой",
            "самое большое",
            "самый дорогой",
            "самая дорогая",
            "самый старший",
            "самый старый",
            "самый тяжелый",
            "наибольш",
            "максимальн",
            "highest",
            "largest",
            "biggest",
            "greatest",
            "most expensive",
            "oldest",
            "heaviest",
            "maximum",
        ],
    );
    let min = has(
        cmd,
        &[
            "самая низкая",
            "самый низкий",
            "самое низкое",
            "самая маленькая",
            "самый маленький",
            "самое маленькое",
            "самый дешевый",
            "самая дешевая",
            "самый молодой",
            "самый младший",
            "самый легкий",
            "наименьш",
            "минимальн",
            "lowest",
            "smallest",
            "cheapest",
            "least expensive",
            "youngest",
            "lightest",
            "minimum",
        ],
    );
    if which && (max ^ min) {
        let by = resolve_numeric(cmd, quoted, arr)?.ok_or_else(|| refuse("compare by which field?"))?;
        let out = output_field(cmd, arr);
        return Ok(Some(DataOp::Best { by, max, out }));
    }
    // Filter by a comparison.
    if let Some((cmp, v)) = comparison(cmd)? {
        let field = resolve_numeric(cmd, quoted, arr)?.ok_or_else(|| refuse("compare which field?"))?;
        let out = output_field(cmd, arr);
        return Ok(Some(DataOp::Filter { field, cmp, value: v, out }));
    }
    Ok(None)
}

fn num_of(x: &J, key: &str) -> Option<Q> {
    match x.get_key(key) {
        Some(J::Num(n)) => num::parse_plain(n),
        _ => None,
    }
}

/// Run a data operation; the result value.
pub(crate) fn run(op: &DataOp, value: &J) -> Result<J, NotApplicable> {
    match op {
        DataOp::Rename(a, b) => {
            let J::Obj(m) = value else {
                return Err(refuse("rename needs an object"));
            };
            if !m.iter().any(|(k, _)| k == a) {
                return Err(refuse(format!("no key `{a}`")));
            }
            if a != b && m.iter().any(|(k, _)| k == b) {
                return Err(refuse(format!("key `{b}` already exists")));
            }
            Ok(J::Obj(m.iter().map(|(k, v)| (if k == a { b.clone() } else { k.clone() }, v.clone())).collect()))
        }
        DataOp::Remove(a) => {
            let J::Obj(m) = value else {
                return Err(refuse("remove a field needs an object"));
            };
            if !m.iter().any(|(k, _)| k == a) {
                return Err(refuse(format!("no key `{a}`")));
            }
            Ok(J::Obj(m.iter().filter(|(k, _)| k != a).cloned().collect()))
        }
        DataOp::Add(a, v) => {
            let J::Obj(m) = value else {
                return Err(refuse("add a field needs an object"));
            };
            if m.iter().any(|(k, _)| k == a) {
                return Err(refuse(format!("key `{a}` already exists: replace it?")));
            }
            let mut m = m.clone();
            m.push((a.clone(), v.clone()));
            Ok(J::Obj(m))
        }
        DataOp::Best { by, max, out } => {
            let J::Arr(arr) = value else {
                return Err(refuse("needs an array"));
            };
            let vals: Vec<Q> =
                arr.iter().map(|x| num_of(x, by)).collect::<Option<_>>().ok_or_else(|| refuse("missing values"))?;
            let best = if *max { vals.iter().max() } else { vals.iter().min() }.ok_or_else(|| refuse("empty"))?;
            let idx: Vec<usize> = (0..vals.len()).filter(|&i| vals[i] == *best).collect();
            if idx.len() != 1 {
                return Err(refuse("a tie: several elements have that value"));
            }
            let el = &arr[idx[0]];
            match out {
                Some(f) => el.get_key(f).cloned().ok_or_else(|| refuse(format!("no `{f}` in the element"))),
                None => match el.get_key("name") {
                    Some(n) => Ok(n.clone()),
                    None => Ok(el.clone()),
                },
            }
        }
        DataOp::Filter { field, cmp, value: v, out } => {
            let J::Arr(arr) = value else {
                return Err(refuse("needs an array"));
            };
            let mut res = Vec::new();
            for x in arr {
                let q = num_of(x, field).ok_or_else(|| refuse(format!("an element has no numeric `{field}`")))?;
                let keep = match cmp {
                    Cmp::Gt => q > *v,
                    Cmp::Ge => q >= *v,
                    Cmp::Lt => q < *v,
                    Cmp::Le => q <= *v,
                };
                if keep {
                    res.push(match out {
                        Some(f) => x.get_key(f).cloned().ok_or_else(|| refuse(format!("no `{f}` in an element")))?,
                        None => x.clone(),
                    });
                }
            }
            Ok(J::Arr(res))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::parse;

    fn op(cmd: &str, quoted: &[&str], data: &str) -> Option<DataOp> {
        let q: Vec<String> = quoted.iter().map(|s| s.to_string()).collect();
        classify(cmd, &q, &parse(data).unwrap()).unwrap()
    }

    #[test]
    fn edits() {
        let obj = r#"{"id":7,"title":"Отчёт"}"#;
        assert_eq!(
            op("переименуй ключ \"title\" в \"name\"", &["title", "name"], obj),
            Some(DataOp::Rename("title".into(), "name".into()))
        );
        assert_eq!(op("delete the key \"id\" from", &["id"], obj), Some(DataOp::Remove("id".into())));
        assert_eq!(
            op("add a field \"done\" with value false to", &["done"], obj),
            Some(DataOp::Add("done".into(), J::Bool(false)))
        );
        assert_eq!(
            op("добавь поле \"status\" со значением \"new\"", &["status", "new"], obj),
            Some(DataOp::Add("status".into(), J::Str("new".into())))
        );
        let r = run(&DataOp::Add("done".into(), J::Bool(false)), &parse(obj).unwrap()).unwrap();
        assert_eq!(crate::json::minify(&r), r#"{"id":7,"title":"Отчёт","done":false}"#);
        assert!(run(&DataOp::Remove("x".into()), &parse(obj).unwrap()).is_err());
    }

    #[test]
    fn best_and_filter() {
        let staff = r#"[{"name":"Ali","salary":900,"age":31},{"name":"Bo","salary":1200,"age":25}]"#;
        let v = parse(staff).unwrap();
        let o = op("у кого самая большая зарплата? ", &[], staff).unwrap();
        assert_eq!(o, DataOp::Best { by: "salary".into(), max: true, out: None });
        assert_eq!(run(&o, &v).unwrap(), J::Str("Bo".into()));
        let o = op("who is the youngest", &[], staff).unwrap();
        assert_eq!(run(&o, &v).unwrap(), J::Str("Bo".into()));
        let o = op("names of everyone older than 30", &[], staff).unwrap();
        assert_eq!(crate::json::minify(&run(&o, &v).unwrap()), r#"["Ali"]"#);
        let o = op("сотрудники с зарплатой не менее 1000", &[], staff).unwrap();
        assert_eq!(crate::json::minify(&run(&o, &v).unwrap()), r#"[{"name":"Bo","salary":1200,"age":25}]"#);
        // Two candidate fields, ties, two conditions: refuse.
        let two = r#"[{"price":1,"cost":2},{"price":3,"cost":4}]"#;
        assert!(classify("which is the most expensive", &[], &parse(two).unwrap()).is_err());
        let tie = parse(r#"[{"name":"a","age":3},{"name":"b","age":3}]"#).unwrap();
        let o = DataOp::Best { by: "age".into(), max: true, out: None };
        assert!(run(&o, &tie).is_err());
        assert!(classify("older than 3 and younger than 9", &[], &tie).is_err());
    }
}
