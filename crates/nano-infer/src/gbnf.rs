//! Compact GBNF grammars for simple JSON schemas (TD-057).
//!
//! llama-server turns a `response_format` JSON schema into a grammar that allows whitespace
//! and newlines between tokens, so a model keeps its pretty-printed habit (`{\n  "name": …`)
//! and pays a decode step for every indentation token. For the schemas Nano builds itself —
//! a flat object whose keys are all required, in order, with string / number / boolean /
//! string-array values — this module writes an equivalent grammar on one line: at most one
//! space after `:` and `,`, no newlines or indentation. The optional space matters: models
//! tokenize `": "` + a word naturally, and a forced bare `":"` pushed Qwen3.5-0.8B to a
//! merged `"A`-style token, writing Russian names with a Latin first letter (dev, half B).
//! Any other schema returns `None` and goes to llama-server unchanged.

use serde_json::Value;

const STRING: &str = r#"str ::= "\"" ( [^"\\\x7F\x00-\x1F] | "\\" ( ["\\/bfnrt] | "u" [0-9a-fA-F]{4} ) )* "\"""#;
const NUMBER: &str = r#"num ::= "-"? ( "0" | [1-9] [0-9]{0,15} ) ( "." [0-9]{1,16} )? ( [eE] [-+]? [0-9]{1,4} )?"#;
const BOOLEAN: &str = r#"bool ::= "true" | "false""#;
const STRINGS: &str = r#"strs ::= "[" ( str ( "," sp str )* )? "]""#;
const SPACE: &str = r#"sp ::= " "?"#;

/// A GBNF string literal for the JSON text `s` (a quoted key), escaped for GBNF.
fn literal(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            _ => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Compact grammar for a flat object schema, or `None` when the schema is anything else.
pub fn compact_object_grammar(schema: &Value) -> Option<String> {
    if schema.get("type")?.as_str()? != "object" || schema.get("additionalProperties") != Some(&Value::Bool(false)) {
        return None;
    }
    let props = schema.get("properties")?.as_object()?;
    let required: Vec<&str> = schema.get("required")?.as_array()?.iter().map(Value::as_str).collect::<Option<_>>()?;
    if required.is_empty() || required.len() != props.len() {
        return None;
    }
    let (mut s, mut n, mut b, mut a) = (false, false, false, false);
    let mut parts = Vec::with_capacity(required.len());
    for (i, key) in required.iter().enumerate() {
        let p = props.get(*key)?;
        let rule = match p.get("type")?.as_str()? {
            "string" => {
                s = true;
                "str"
            }
            "number" | "integer" => {
                n = true;
                "num"
            }
            "boolean" => {
                b = true;
                "bool"
            }
            "array" if p.pointer("/items/type").and_then(Value::as_str) == Some("string") => {
                s = true;
                a = true;
                "strs"
            }
            _ => return None,
        };
        let key_json = serde_json::to_string(key).ok()?;
        let lead = if i == 0 { String::new() } else { "\",\" sp ".to_string() };
        parts.push(format!("{lead}{} sp {rule}", literal(&format!("{key_json}:"))));
    }
    let mut g = format!("root ::= \"{{\" {} \"}}\"\n{SPACE}\n", parts.join(" "));
    for (used, rule) in [(s, STRING), (n, NUMBER), (b, BOOLEAN), (a, STRINGS)] {
        if used {
            g.push_str(rule);
            g.push('\n');
        }
    }
    Some(g)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn flat_object_becomes_a_whitespace_free_grammar() {
        let s = json!({
            "type": "object",
            "properties": {"title": {"type": "string"}, "pages": {"type": "number"}, "tags": {"type": "array", "items": {"type": "string"}}},
            "required": ["title", "pages", "tags"],
            "additionalProperties": false
        });
        let g = compact_object_grammar(&s).unwrap();
        assert!(
            g.starts_with(
                r#"root ::= "{" "\"title\":" sp str "," sp "\"pages\":" sp num "," sp "\"tags\":" sp strs "}""#
            ),
            "{g}"
        );
        assert!(g.contains(r#"sp ::= " "?"#) && !g.contains("\\n"));
        assert!(g.contains("str ::=") && g.contains("num ::=") && g.contains("strs ::="));
        assert!(!g.contains("bool ::="));
    }

    #[test]
    fn other_schemas_are_left_to_the_runtime() {
        assert!(compact_object_grammar(&json!({"type": "array"})).is_none());
        let open = json!({"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]});
        assert!(compact_object_grammar(&open).is_none(), "extra keys allowed");
        let optional = json!({"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
            "required": ["a"], "additionalProperties": false});
        assert!(compact_object_grammar(&optional).is_none());
        let nested = json!({"type": "object", "properties": {"a": {"type": "object"}}, "required": ["a"],
            "additionalProperties": false});
        assert!(compact_object_grammar(&nested).is_none());
    }
}
