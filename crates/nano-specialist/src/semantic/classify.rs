//! Zero-shot classification with the labels the request itself lists.
//!
//! - Labels: after `Options:`/`Варианты:`/`Нұсқалар:`…, or an enumeration before `?`
//!   ("positive, negative or neutral?").
//! - Text: the longest quoted segment, else what follows the last `Label:` marker or the
//!   last line.
//! - Sentiment labels (one positive, one negative, optionally a neutral one — recognised by
//!   their own embeddings, in any language) are decided on a polarity axis built from
//!   general seed words; any other label set by text↔label similarity (mean of the whole
//!   text and of the closest single token), with a margin between the best two labels.
//! - Unsure → `Err(reason)`: the request goes to a model.

use super::text::{asks_explanation, has_any, numbered, quoted, words};
use super::{Decision, SemanticModel, cos};

/// Minimum score gap between the best and the second label (non-sentiment sets).
/// Tuned on the even half of the dev split, checked on the odd half (TD-060).
pub const LABEL_MARGIN: f32 = 0.08;
/// Mean polarity at or below which a text is negative / at or above which it is positive.
pub const NEGATIVE_AT: f32 = -0.10;
pub const POSITIVE_AT: f32 = 0.10;
/// Neutral: mean polarity within ±NEUTRAL_MEAN and no single strongly polar token.
pub const NEUTRAL_MEAN: f32 = 0.06;
pub const NEUTRAL_TOKEN_POS: f32 = 0.14;
pub const NEUTRAL_TOKEN_NEG: f32 = -0.14;
/// A positive/negative answer needs at least one word this polar: a mean drifting on
/// neutral words is not evidence ("Meeting moved to room 204." → +0.11).
pub const POLAR_WORD: f32 = 0.15;
/// A label word is positive/negative when its own polarity passes this.
const LABEL_POLARITY: f32 = 0.12;
/// A label word is the "neutral" label when this close to the neutral seed words.
const LABEL_NEUTRAL: f32 = 0.5;
/// A word right after a negation with at least this polarity counts as negated
/// ("не плохо", "not bad").
const NEGATED_POLAR: f32 = 0.15;

/// Words before a colon that announce a label list ("Options:", "одну из категорий:").
const LIST_MARKERS: &[&str] = &[
    "option",
    "label",
    "categor",
    "class",
    "choice",
    "вариант",
    "категор",
    "класс",
    "метк",
    "нұсқа",
    "санат",
    "one of",
    "одну из",
    "одной из",
    "один из",
    "одного из",
    "біреу",
];
const QUOTES: &[char] = &['«', '»', '"', '“', '”', '„'];
const OR_WORDS: &[&str] = &[" or ", " или ", " либо ", " немесе ", " әлде "];
/// "…, but …": mixed sentiment, the second clause usually wins; a bag of words cannot tell.
const CONTRASTS: &[&str] = &["but", "however", "although", "though", "но", "однако", "хотя", "зато", "бірақ", "алайда"];
const NEGATIONS: &[&str] = &["not", "no", "never", "n't", "не", "ни", "нет", "без", "емес", "жоқ"];
const YES_NO: &[&str] = &["да", "нет", "yes", "no", "иә", "жоқ"];

/// `s` with every quoted span blanked (same byte length), so lists are not looked for
/// inside the text being classified.
fn mask_quotes(s: &str) -> String {
    let mut bytes = s.as_bytes().to_vec();
    let base = s.as_ptr() as usize;
    for q in quoted(s) {
        let start = q.as_ptr() as usize - base;
        bytes[start..start + q.len()].fill(b' ');
    }
    String::from_utf8(bytes).unwrap_or_else(|_| s.to_string())
}

fn clean_label(s: &str) -> Option<String> {
    let t = s.trim().trim_matches(|c: char| !c.is_alphanumeric()).trim();
    let n = t.split_whitespace().count();
    (!t.is_empty() && n <= 4 && t.chars().count() <= 40 && t.chars().any(char::is_alphabetic)).then(|| t.to_string())
}

fn split_list(s: &str) -> Vec<String> {
    let mut parts: Vec<String> = vec![s.to_string()];
    for sep in [",", ";", "/", "|"].iter().copied().chain(OR_WORDS.iter().copied()) {
        parts = parts.iter().flat_map(|p| p.split(sep).map(str::to_string).collect::<Vec<_>>()).collect();
    }
    parts.into_iter().filter(|p| !p.trim().is_empty()).collect()
}

/// All pieces are labels, and there are 2–12 of them.
fn as_labels(parts: &[String]) -> Option<Vec<String>> {
    let ls: Vec<String> = parts.iter().filter_map(|p| clean_label(p)).collect();
    ((2..=12).contains(&ls.len()) && ls.len() == parts.len()).then_some(ls)
}

/// The labels the request offers, in its own spelling:
/// 1. after a colon — "Options: a, b, c", "к одной из категорий: a, b", or any list of three
///    or more short items, or of items joined by "or";
/// 2. in parentheses — "(positive / negative / neutral)";
/// 3. an enumeration ending in "?" — "Is this review positive, negative or neutral?".
pub fn labels(req: &str) -> Option<Vec<String>> {
    let lower = req.to_lowercase();
    // Byte offsets of `lower` and `req` agree for the scripts handled here; otherwise
    // the lower-cased labels are returned.
    let src: &str = if lower.len() == req.len() { req } else { &lower };
    let masked = mask_quotes(src);
    let masked_lower = mask_quotes(&lower);
    if masked_lower.len() != masked.len() {
        return None;
    }
    let ends = ['\n', '.', '?', '!'];
    // 1. Colon lists.
    for (c, _) in masked.match_indices([':', '：']) {
        let clause_start = masked_lower[..c].rfind(ends).map_or(0, |i| i + 1);
        let clause = &masked_lower[clause_start..c];
        let start = c + masked[c..].chars().next().map_or(1, char::len_utf8);
        // The list ends at the sentence end or where a quoted text starts.
        let end = masked[start..]
            .find(|ch: char| ends.contains(&ch) || QUOTES.contains(&ch))
            .map_or(masked.len(), |e| start + e);
        let body = &masked[start..end];
        let parts = split_list(body);
        let marked = LIST_MARKERS.iter().any(|m| clause.contains(m));
        let joined = OR_WORDS.iter().any(|w| body.to_lowercase().contains(w));
        if (marked || joined || parts.len() >= 3)
            && let Some(ls) = as_labels(&parts)
        {
            return Some(ls);
        }
    }
    // 2. Parenthesized lists.
    for (o, _) in masked.match_indices('(') {
        let Some(close) = masked[o..].find(')') else { continue };
        let body = &masked[o + 1..o + close];
        let has_sep = body.contains([',', '/', '|']) || OR_WORDS.iter().any(|w| body.to_lowercase().contains(w));
        if has_sep && let Some(ls) = as_labels(&split_list(body)) {
            return Some(ls);
        }
    }
    // 3. "… a, b or c?"
    for (q, _) in masked.match_indices('?') {
        let clause_start = masked[..q]
            .rfind(['\n', '.', '!', ':', '?', '—'])
            .map_or(0, |i| i + masked[i..].chars().next().map_or(1, char::len_utf8));
        let clause = &masked[clause_start..q];
        let lc = clause.to_lowercase();
        let after_dash = masked[..q].rfind('—').is_some_and(|d| d + 3 == clause_start);
        if !OR_WORDS.iter().any(|w| lc.contains(w)) && !(after_dash && clause.matches(',').count() >= 2) {
            continue;
        }
        let mut parts = split_list(clause);
        if parts.len() < 2 {
            continue;
        }
        if !after_dash {
            // The first part carries the question words: keep as many trailing words as the
            // second label has.
            let width = parts[1].split_whitespace().count().max(1);
            let first: Vec<&str> = parts[0].split_whitespace().collect();
            parts[0] = first[first.len().saturating_sub(width)..].join(" ");
        }
        if let Some(ls) = as_labels(&parts) {
            return Some(ls);
        }
    }
    None
}

/// The text to classify.
pub fn target_text<'a>(req: &'a str, labels: &[String]) -> Option<&'a str> {
    let is_label = |s: &str| labels.iter().any(|l| l.eq_ignore_ascii_case(s) || l.to_lowercase() == s.to_lowercase());
    let long_enough = |s: &str| words(s).len() >= 2;
    let texts: Vec<&str> = quoted(req).into_iter().filter(|q| !is_label(q) && long_enough(q)).collect();
    match texts.as_slice() {
        [one] => return Some(*one),
        // Several texts ("classify these reviews: «…», «…»") need one label each.
        [_, _, ..] => return None,
        [] => {}
    }
    if numbered(req).len() >= 2 {
        return None;
    }
    // "…\nReview: text" or "… Текст: text": what follows the last colon, if it is not the
    // label list itself.
    if let Some(c) = req.rfind(':') {
        let tail = req[c + 1..].trim();
        let tail_labels = labels.iter().filter(|l| tail.to_lowercase().contains(&l.to_lowercase())).count();
        if long_enough(tail) && tail_labels < 2 {
            return Some(tail);
        }
    }
    let last = req.lines().map(str::trim).rfind(|l| !l.is_empty())?;
    let last_labels = labels.iter().filter(|l| last.to_lowercase().contains(&l.to_lowercase())).count();
    (req.lines().filter(|l| !l.trim().is_empty()).count() > 1 && long_enough(last) && last_labels < 2).then_some(last)
}

/// The request asks to pick one of the labels it lists for one text it quotes. Structure
/// only, no embeddings: cheap enough for the router.
pub fn is_classify_request(req: &str) -> bool {
    let Some(ls) = labels(req) else { return false };
    !ls.iter().all(|l| YES_NO.contains(&l.to_lowercase().as_str())) && target_text(req, &ls).is_some()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Polar {
    Pos,
    Neg,
    Neu,
}

pub fn classify(m: &SemanticModel, req: &str) -> Result<Decision, String> {
    let lower = req.to_lowercase();
    if asks_explanation(&lower) {
        return Err("the user asks for an explanation".into());
    }
    let labels = labels(req).ok_or("no label list in the request")?;
    if labels.iter().all(|l| YES_NO.contains(&l.to_lowercase().as_str())) {
        return Err("a yes/no question, not a label set".into());
    }
    if labels.iter().any(|l| words(l).iter().any(|w| NEGATIONS.contains(&w.text.to_lowercase().as_str()))) {
        return Err("a label is a negation of another (\"not spam\")".into());
    }
    let text = target_text(req, &labels).ok_or("no text to classify")?;
    let label_vecs: Vec<Vec<f32>> = labels.iter().map(|l| m.embedder().embed_one(l)).collect();
    if label_vecs.iter().any(|v| v.iter().all(|x| *x == 0.0)) {
        return Err("a label is unknown to the embedder".into());
    }
    let kinds: Vec<Option<Polar>> = label_vecs
        .iter()
        .map(|v| {
            let p = m.polarity(v);
            if cos(v, m.neutral()) > LABEL_NEUTRAL {
                Some(Polar::Neu)
            } else if p > LABEL_POLARITY {
                Some(Polar::Pos)
            } else if p < -LABEL_POLARITY {
                Some(Polar::Neg)
            } else {
                None
            }
        })
        .collect();
    let count = |k: Polar| kinds.iter().filter(|x| **x == Some(k)).count();
    if kinds.iter().all(Option::is_some) && count(Polar::Pos) == 1 && count(Polar::Neg) == 1 && count(Polar::Neu) <= 1 {
        return sentiment(m, text, &labels, &kinds);
    }
    by_label(m, text, &labels, &label_vecs, &lower)
}

fn sentiment(m: &SemanticModel, text: &str, labels: &[String], kinds: &[Option<Polar>]) -> Result<Decision, String> {
    let toks = m.embedder().token_vectors(text);
    if toks.is_empty() {
        return Err("the text has no known words".into());
    }
    let pols: Vec<f32> = toks.iter().map(|t| m.polarity(t)).collect();
    // A negated polar word ("не плохо", "not bad") pulls the bag of words the wrong way.
    let ws = words(text);
    let mut negated: Vec<(String, f32)> = Vec::new();
    for (i, w) in ws.iter().enumerate() {
        let lw = w.text.to_lowercase();
        if NEGATIONS.contains(&lw.as_str()) || lw.ends_with("n't") {
            for n in ws.iter().skip(i + 1).take(2) {
                let p = m.polarity(&m.embedder().embed_one(n.text));
                if p.abs() >= NEGATED_POLAR {
                    negated.push((n.text.to_string(), p));
                }
            }
        }
    }
    if let Some(w) = ws.iter().find(|w| CONTRASTS.contains(&w.text.to_lowercase().as_str())) {
        return Err(format!("mixed sentiment (`{}`)", w.text));
    }
    let mean = m.polarity(&m.embedder().embed_one(text));
    let max = pols.iter().copied().fold(f32::MIN, f32::max);
    let min = pols.iter().copied().fold(f32::MAX, f32::min);
    let pick = if mean <= NEGATIVE_AT && min <= -POLAR_WORD {
        Polar::Neg
    } else if mean >= POSITIVE_AT && max >= POLAR_WORD {
        Polar::Pos
    } else if mean.abs() <= NEUTRAL_MEAN
        && max <= NEUTRAL_TOKEN_POS
        && min >= NEUTRAL_TOKEN_NEG
        // Absence of polar words is not neutrality when the writer exclaims.
        && !text.contains('!')
    {
        Polar::Neu
    } else {
        return Err(format!("polarity {mean:.3} is in the unsure band"));
    };
    // The decision must not rest on a negated word: "не извинился" may count as negative,
    // "не плохо" may not count as negative.
    if let Some((w, _)) = negated.iter().find(|(_, p)| match pick {
        Polar::Pos => *p > 0.0,
        Polar::Neg => *p < 0.0,
        Polar::Neu => true,
    }) {
        return Err(format!("the decision would rest on the negated word `{w}`"));
    }
    let i = kinds.iter().position(|k| *k == Some(pick)).ok_or("no neutral label for a neutral text")?;
    let confidence = match pick {
        Polar::Neu => 0.8,
        _ => (0.8 + mean.abs()).min(0.99),
    };
    Ok(Decision { answer: labels[i].clone(), confidence, reason: format!("polarity {mean:.3}") })
}

fn by_label(
    m: &SemanticModel,
    text: &str,
    labels: &[String],
    label_vecs: &[Vec<f32>],
    lower: &str,
) -> Result<Decision, String> {
    // Several labels may apply ("select all that apply"): one label is not the answer.
    if has_any(lower, &["all that apply", "все подходящие", "несколько вариантов", "multiple"])
    {
        return Err("multi-label request".into());
    }
    let mean = m.embedder().embed_one(text);
    let toks = m.embedder().token_vectors(text);
    if toks.is_empty() {
        return Err("the text has no known words".into());
    }
    let mut scored: Vec<(usize, f32)> = label_vecs
        .iter()
        .enumerate()
        .map(|(i, lv)| {
            let best_token = toks.iter().map(|t| cos(t, lv)).fold(f32::MIN, f32::max);
            (i, 0.5 * cos(&mean, lv) + 0.5 * best_token)
        })
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
    let margin = scored[0].1 - scored[1].1;
    if margin < LABEL_MARGIN {
        return Err(format!("label margin {margin:.3} < {LABEL_MARGIN}"));
    }
    Ok(Decision {
        answer: labels[scored[0].0].clone(),
        confidence: (0.7 + margin).min(0.99),
        reason: format!("label score {:.3}, margin {margin:.3}", scored[0].1),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn label_lists() {
        assert_eq!(
            labels("Классифицируй обращение. Категории: оплата, доставка, возврат.\nГде мой заказ?").unwrap(),
            ["оплата", "доставка", "возврат"]
        );
        assert_eq!(
            labels("Is this tweet happy, sad or angry? \"I lost my keys again\"").unwrap(),
            ["happy", "sad", "angry"]
        );
        assert_eq!(
            labels("Какое настроение у письма: радостное, грустное или злое?").unwrap(),
            ["радостное", "грустное", "злое"]
        );
        assert_eq!(labels("Choose a label. Labels: bug report / feature request / question").unwrap().len(), 3);
        assert!(labels("Сколько будет 2+2?").is_none());
        assert!(labels("Расскажи про кошек или собак").is_none());
    }

    #[test]
    fn text_to_classify() {
        let l = vec!["оплата".to_string(), "доставка".to_string()];
        assert_eq!(
            target_text("Категории: оплата, доставка. Текст: Курьер не приехал вовремя", &l),
            Some("Курьер не приехал вовремя")
        );
        assert_eq!(
            target_text("Категории: оплата, доставка.\n«Списали деньги дважды»", &l),
            Some("Списали деньги дважды")
        );
        assert_eq!(target_text("Категории: оплата, доставка.", &l), None);
        // Several texts: one label is not the answer.
        assert_eq!(
            target_text("Категории: оплата, доставка. «Курьер опоздал на час» и «Списали деньги дважды»", &l),
            None
        );
    }
}
