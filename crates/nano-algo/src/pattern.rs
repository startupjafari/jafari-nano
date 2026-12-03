//! A tiny phrase-pattern matcher used by the date/time and unit grammars.
//!
//! Syntax (space separated): `word` literal, `(a|b c)` alternatives, `[a|b]` optional,
//! `{slot}` one token accepted by the slot callback. A pattern must consume the whole
//! token stream. Matching backtracks, inputs are short (dozens of tokens).

#[derive(Debug, Clone, PartialEq)]
pub enum Item {
    Lit(String),
    Slot(String),
    Alt(Vec<Vec<Item>>),
    Opt(Vec<Vec<Item>>),
}

#[derive(Debug, Clone)]
pub struct Pattern {
    pub id: &'static str,
    pub src: &'static str,
    items: Vec<Item>,
}

impl Pattern {
    pub fn new(id: &'static str, src: &'static str) -> Pattern {
        let toks = lex(src);
        let mut pos = 0;
        let items = parse_seq(&toks, &mut pos);
        assert!(pos == toks.len(), "pattern `{src}`: unbalanced brackets");
        Pattern { id, src, items }
    }

    /// Try to match all of `toks`. `slot(name, tok)` returns a capture for one token.
    pub fn matches<T, C>(
        &self,
        toks: &[T],
        word: &dyn Fn(&T) -> Option<&str>,
        slot: &dyn Fn(&str, &T) -> Option<C>,
    ) -> Option<Vec<(String, C)>> {
        let mut caps = Vec::new();
        let rest = [];
        if m(&self.items, &rest, toks, 0, word, slot, &mut caps) { Some(caps) } else { None }
    }
}

fn lex(src: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in src.chars() {
        match ch {
            '(' | ')' | '[' | ']' | '|' => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
                out.push(ch.to_string());
            }
            c if c.is_whitespace() => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            c => cur.push(c),
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn parse_seq(t: &[String], pos: &mut usize) -> Vec<Item> {
    let mut seq = Vec::new();
    while *pos < t.len() {
        let s = t[*pos].as_str();
        match s {
            ")" | "]" | "|" => break,
            "(" | "[" => {
                *pos += 1;
                let mut alts = vec![parse_seq(t, pos)];
                while *pos < t.len() && t[*pos] == "|" {
                    *pos += 1;
                    alts.push(parse_seq(t, pos));
                }
                let close = if s == "(" { ")" } else { "]" };
                assert!(*pos < t.len() && t[*pos] == close, "pattern: expected `{close}`");
                *pos += 1;
                seq.push(if s == "(" { Item::Alt(alts) } else { Item::Opt(alts) });
            }
            _ => {
                *pos += 1;
                if let Some(name) = s.strip_prefix('{').and_then(|x| x.strip_suffix('}')) {
                    seq.push(Item::Slot(name.to_string()));
                } else {
                    seq.push(Item::Lit(s.to_string()));
                }
            }
        }
    }
    seq
}

/// Match `items` followed by the continuation `rest` (a stack of remaining sequences).
fn m<T, C>(
    items: &[Item],
    rest: &[&[Item]],
    toks: &[T],
    i: usize,
    word: &dyn Fn(&T) -> Option<&str>,
    slot: &dyn Fn(&str, &T) -> Option<C>,
    caps: &mut Vec<(String, C)>,
) -> bool {
    let Some((first, tail)) = items.split_first() else {
        return match rest.split_first() {
            Some((next, more)) => m(next, more, toks, i, word, slot, caps),
            None => i == toks.len(),
        };
    };
    match first {
        Item::Lit(l) => toks.get(i).and_then(word) == Some(l.as_str()) && m(tail, rest, toks, i + 1, word, slot, caps),
        Item::Slot(name) => {
            let Some(c) = toks.get(i).and_then(|t| slot(name, t)) else {
                return false;
            };
            caps.push((name.clone(), c));
            if m(tail, rest, toks, i + 1, word, slot, caps) {
                return true;
            }
            caps.pop();
            false
        }
        Item::Alt(alts) | Item::Opt(alts) => {
            let mut stack: Vec<&[Item]> = Vec::with_capacity(rest.len() + 1);
            stack.push(tail);
            stack.extend_from_slice(rest);
            for alt in alts {
                let n = caps.len();
                if m(alt, &stack, toks, i, word, slot, caps) {
                    return true;
                }
                caps.truncate(n);
            }
            matches!(first, Item::Opt(_)) && m(tail, rest, toks, i, word, slot, caps)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[allow(clippy::ptr_arg)] // must match `&dyn Fn(&T) -> Option<&str>` with T = String
    fn word(t: &String) -> Option<&str> {
        Some(t.as_str())
    }

    fn run(p: &'static str, s: &str) -> Option<Vec<(String, String)>> {
        let toks: Vec<String> = s.split_whitespace().map(String::from).collect();
        let slot = |name: &str, t: &String| -> Option<String> {
            (name == "n" && t.chars().all(|c| c.is_ascii_digit())).then(|| t.clone())
        };
        Pattern::new("t", p).matches(&toks, &word, &slot)
    }

    #[test]
    fn matching() {
        let p = "сколько (дней|суток) [прошло|пройдет] (между|от) {n} (и|до) {n}";
        assert_eq!(run(p, "сколько дней между 1 и 2").unwrap().len(), 2);
        assert!(run(p, "сколько суток прошло от 1 до 2").is_some());
        assert!(run(p, "сколько дней между 1 и 2 лет").is_none());
        assert!(run(p, "сколько между 1 и 2").is_none());
        assert!(run("[a [b]] c", "a b c").is_some());
        assert!(run("[a [b]] c", "a c").is_some());
        assert!(run("[a [b]] c", "b c").is_none());
        assert!(run("(x|x y) y", "x y").is_some());
    }
}
