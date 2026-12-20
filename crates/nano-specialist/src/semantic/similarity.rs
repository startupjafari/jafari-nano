//! Meaning comparison without generation.
//!
//! A static embedder averages word vectors, so it cannot tell "открыт" from "закрыт" or
//! "Tom lent Leo" from "Leo lent Tom". It is used only to rank related sentences; the
//! decisive signal is a **hard difference** between two sentences that no paraphrase has:
//! - a different number with the same unit ("29 percent" vs "19 percent"; times
//!   normalised: "3 pm" = "15:00");
//! - a different named entity in the same slot ("flight to Oslo" vs "flight to Baku");
//! - a different weekday or month.
//!
//! Decisions:
//! - "do these two sentences mean the same?" → "no" when there is a hard difference;
//!   otherwise unsure (paraphrase, negation, antonyms, swapped roles need a model);
//! - "which option is closest in meaning to X?" → options with a hard difference from X are
//!   dropped; one related survivor, or a clear embedding winner over unrelated ones, is the
//!   answer; otherwise unsure.

use super::text::{
    Lang, Word, asks_bare, asks_explanation, before_options, has_any, lang_of, numbered, quoted, stem_eq, words,
};
use super::{Decision, SemanticModel, cos};

/// Closest-option thresholds (cosine of static embeddings), tuned on the even half of dev.
/// A survivor must be at least this related to the reference.
pub const RELATED_AT: f32 = 0.35;
/// Several survivors: the runner-up must be below this (unrelated) …
pub const UNRELATED_BELOW: f32 = 0.30;
/// … and this far behind the winner.
pub const WINNER_GAP: f32 = 0.20;

const WEEKDAYS: &[&[&str]] = &[
    &["monday", "понедельник", "дүйсенбі"],
    &["tuesday", "вторник", "сейсенбі"],
    &["wednesday", "сред", "сәрсенбі"],
    &["thursday", "четверг", "бейсенбі"],
    &["friday", "пятниц", "жұма"],
    &["saturday", "суббот", "сенбі"],
    &["sunday", "воскресен", "жексенбі"],
];
const MONTHS: &[&[&str]] = &[
    &["january", "январ", "қаңтар"],
    &["february", "феврал", "ақпан"],
    &["march", "март", "наурыз"],
    &["april", "апрел", "сәуір"],
    &["may", "мая", "мамыр"],
    &["june", "июн", "маусым"],
    &["july", "июл", "шілде"],
    &["august", "август", "тамыз"],
    &["september", "сентябр", "қыркүйек"],
    &["october", "октябр", "қазан"],
    &["november", "ноябр", "қараша"],
    &["december", "декабр", "желтоқсан"],
];
/// Spelled-out numbers: their presence makes digit comparison unreliable.
const NUMBER_WORDS: &[&str] = &[
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "hundred",
    "dozen",
    "half",
    "ноль",
    "один",
    "одна",
    "одно",
    "два",
    "две",
    "три",
    "четыре",
    "пять",
    "шесть",
    "семь",
    "восемь",
    "девять",
    "десять",
    "двадцать",
    "тридцать",
    "сорок",
    "пятьдесят",
    "сто",
    "дюжина",
    "половина",
    "полтора",
    "бір",
    "екі",
    "үш",
    "төрт",
    "бес",
    "алты",
    "жеті",
    "сегіз",
    "тоғыз",
    "жиырма",
    "отыз",
    "жүз",
];
/// Day-part words change what a bare hour means ("в 3 часа дня").
const DAY_PARTS: &[&str] = &[
    "morning",
    "afternoon",
    "evening",
    "night",
    "noon",
    "midnight",
    "утра",
    "дня",
    "вечера",
    "ночи",
    "полдень",
    "полночь",
    "таңғы",
    "түскі",
    "кешкі",
    "түнгі",
];
const SCALES: &[(&str, f64)] = &[
    ("thousand", 1e3),
    ("тысяч", 1e3),
    ("тысячи", 1e3),
    ("тысяча", 1e3),
    ("тыс", 1e3),
    ("мың", 1e3),
    ("k", 1e3),
    ("million", 1e6),
    ("millions", 1e6),
    ("миллион", 1e6),
    ("миллиона", 1e6),
    ("миллионов", 1e6),
    ("млн", 1e6),
    ("billion", 1e9),
    ("миллиард", 1e9),
    ("миллиарда", 1e9),
    ("миллиардов", 1e9),
    ("млрд", 1e9),
];

/// A number mention: its value (times in hours) and the next word (its unit).
#[derive(Debug, Clone, PartialEq)]
struct Num {
    value: String,
    unit: Option<String>,
    time: bool,
    prev: Option<String>,
}

/// Hard difference between two sentences, for the answer's explanation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Difference {
    Number(String, String),
    Entity(String, String),
    Time(String, String),
}

fn fmt_value(v: f64) -> String {
    if v.fract() == 0.0 && v.abs() < 1e15 { format!("{}", v as i64) } else { format!("{v}") }
}

/// Digit numbers of a sentence; `None` when their reading is unreliable (spelled-out
/// numbers, day parts).
fn numbers(s: &str) -> Option<Vec<Num>> {
    let ws = words(s);
    let lower_words: Vec<String> = ws.iter().map(|w| w.text.to_lowercase()).collect();
    if lower_words.iter().any(|w| NUMBER_WORDS.contains(&w.as_str()) || DAY_PARTS.contains(&w.as_str())) {
        return None;
    }
    let chars: Vec<(usize, char)> = s.char_indices().collect();
    let mut out = Vec::new();
    let mut k = 0;
    while k < chars.len() {
        let (start, c) = chars[k];
        if !c.is_ascii_digit() || (k > 0 && chars[k - 1].1.is_alphanumeric()) {
            k += 1;
            continue;
        }
        // Maximal run of digits and inner separators.
        let mut j = k;
        while j + 1 < chars.len() {
            let n = chars[j + 1].1;
            let next_digit = chars.get(j + 2).is_some_and(|x| x.1.is_ascii_digit());
            if n.is_ascii_digit()
                || (matches!(n, '.' | ',' | ':' | '/' | '\u{a0}' | '\u{202f}') && next_digit)
                || (n == ' ' && next_digit && thousands_group(&chars, j + 2))
            {
                j += 1;
            } else {
                break;
            }
        }
        let end = chars.get(j + 1).map_or(s.len(), |x| x.0);
        let raw: String = s[start..end].chars().filter(|c| !matches!(c, ' ' | '\u{a0}' | '\u{202f}')).collect();
        k = j + 1;
        // Words after the number.
        let after: Vec<&Word> = ws.iter().filter(|w| w.start >= end).take(2).collect();
        let before = ws.iter().rev().find(|w| w.start + w.text.len() <= start).map(|w| w.text.to_lowercase());
        let next = after.first().map(|w| w.text.to_lowercase());
        let mut unit = next.clone();
        let mut time = false;
        let mut value: f64;
        if raw.contains(':') {
            let (h, m) = raw.split_once(':')?;
            let (h, m) = (h.parse::<f64>().ok()?, m.parse::<f64>().ok()?);
            value = h + m / 60.0;
            time = true;
        } else if raw.matches(['.', '/']).count() >= 2 {
            // A date: compared as written.
            out.push(Num { value: raw, unit, time: false, prev: before });
            continue;
        } else {
            let cleaned = if is_thousands(&raw) { raw.replace([',', '.'], "") } else { raw.replace(',', ".") };
            value = cleaned.parse::<f64>().ok()?;
        }
        // "3 pm", "3 p.m.", "9 am".
        let second = after.get(1).map(|w| w.text.to_lowercase());
        let meridiem = match (next.as_deref(), second.as_deref()) {
            (Some("pm"), _) | (Some("p"), Some("m")) => Some(true),
            (Some("am"), _) | (Some("a"), Some("m")) => Some(false),
            _ => None,
        };
        match meridiem {
            Some(pm) => {
                value %= 12.0;
                if pm {
                    value += 12.0;
                }
                time = true;
            }
            None => {
                if let Some((_, f)) = next.as_deref().and_then(|w| SCALES.iter().find(|(name, _)| *name == w)) {
                    value *= f;
                    unit = second;
                }
            }
        }
        if time {
            unit = None;
        }
        out.push(Num { value: fmt_value(value), unit, time, prev: before });
    }
    Some(out)
}

fn thousands_group(chars: &[(usize, char)], from: usize) -> bool {
    (0..3).all(|d| chars.get(from + d).is_some_and(|x| x.1.is_ascii_digit()))
        && !chars.get(from + 3).is_some_and(|x| x.1.is_ascii_digit())
}

/// `1,000` / `12.500.000`: separators before groups of exactly three digits.
fn is_thousands(raw: &str) -> bool {
    let parts: Vec<&str> = raw.split([',', '.']).collect();
    parts.len() >= 2
        && (1..=3).contains(&parts[0].len())
        && parts[1..].iter().all(|p| p.len() == 3)
        && (parts.len() > 2 || raw.contains(','))
        && !(parts.len() == 2 && raw.contains(',') && raw.contains('.'))
}

fn number_difference(a: &str, b: &str) -> Option<Difference> {
    let (na, nb) = (numbers(a)?, numbers(b)?);
    // Same unit (or both times), different value, and neither value appears on the other side.
    for x in &na {
        if nb.iter().any(|y| y.value == x.value) {
            continue;
        }
        for y in &nb {
            if na.iter().any(|z| z.value == y.value) {
                continue;
            }
            let same_unit = match (x.time, y.time) {
                (true, true) => true,
                (false, false) => match (&x.unit, &y.unit) {
                    (Some(u), Some(v)) => stem_eq(u, v),
                    _ => x.prev.as_deref().zip(y.prev.as_deref()).is_some_and(|(p, q)| stem_eq(p, q)),
                },
                _ => false,
            };
            if same_unit {
                return Some(Difference::Number(x.value.clone(), y.value.clone()));
            }
        }
    }
    None
}

/// Names: capitalized words that are not sentence-initial, plus initial capitalized words
/// that appear capitalized mid-sentence somewhere in `context`.
fn entities<'a>(s: &'a str, context: &[&str]) -> Vec<(usize, Word<'a>)> {
    let ws = words(s);
    let mid_caps: Vec<String> = context
        .iter()
        .flat_map(|c| words(c).into_iter().filter(|w| !w.initial && is_capitalized(w.text)).map(|w| w.text.to_string()))
        .collect();
    ws.iter()
        .enumerate()
        .filter(|(_, w)| is_capitalized(w.text) && (!w.initial || mid_caps.iter().any(|m| stem_eq(m, w.text))))
        .map(|(i, w)| (i, *w))
        .collect()
}

fn is_capitalized(w: &str) -> bool {
    let mut c = w.chars();
    c.next().is_some_and(char::is_uppercase) && !w.chars().all(|c| c.is_ascii_digit())
}

fn is_acronym_of(acr: &str, ws: &[Word]) -> bool {
    let n = acr.chars().count();
    if !(2..=6).contains(&n) || !acr.chars().all(char::is_uppercase) {
        return false;
    }
    let initials: Vec<char> =
        ws.iter().filter(|w| is_capitalized(w.text)).filter_map(|w| w.text.chars().next()).collect();
    let a: Vec<char> = acr.chars().collect();
    initials.windows(n).any(|win| win == a.as_slice())
}

fn entity_difference(a: &str, b: &str, context: &[&str]) -> Option<Difference> {
    if lang_of(a) != lang_of(b) && (lang_of(a) == Lang::En || lang_of(b) == Lang::En) {
        // Names change script across languages.
        return None;
    }
    let (wa, wb) = (words(a), words(b));
    let (ea, eb) = (entities(a, context), entities(b, context));
    let unmatched = |es: &[(usize, Word)], other: &[Word]| -> Vec<usize> {
        es.iter()
            .filter(|(_, e)| !other.iter().any(|w| stem_eq(w.text, e.text)) && !is_acronym_of(e.text, other))
            .filter(|(_, e)| !other.iter().any(|w| is_acronym_of(w.text, std::slice::from_ref(e))))
            .map(|(i, _)| *i)
            .collect()
    };
    let (ua, ub) = (unmatched(&ea, &wb), unmatched(&eb, &wa));
    // A substitution in the same slot: the word before or after the names agrees
    // ("flight to Oslo" / "flight to Baku"); otherwise the names may be two references
    // to one thing ("Obama" / "the president").
    let neighbour = |ws: &[Word], i: usize, d: isize| -> String {
        let j = i as isize + d;
        if j < 0 || j as usize >= ws.len() {
            return "<s>".into();
        }
        ws[j as usize].text.to_lowercase()
    };
    for &i in &ua {
        for &j in &ub {
            let same_prev = neighbour(&wa, i, -1) != "<s>" && stem_eq(&neighbour(&wa, i, -1), &neighbour(&wb, j, -1));
            let same_next = neighbour(&wa, i, 1) != "<s>" && stem_eq(&neighbour(&wa, i, 1), &neighbour(&wb, j, 1));
            if same_prev || same_next {
                return Some(Difference::Entity(wa[i].text.to_string(), wb[j].text.to_string()));
            }
        }
    }
    None
}

fn calendar_index(word: &str, table: &[&[&str]]) -> Option<usize> {
    let lw = word.to_lowercase();
    table.iter().position(|forms| {
        forms.iter().any(|f| match *f {
            // English names are capitalized ("may" is also a verb).
            f if f.is_ascii() => lw == f && is_capitalized(word),
            // "среди", "средний" are not Wednesday.
            "сред" => matches!(lw.as_str(), "среда" | "среду" | "среды" | "среде" | "средой"),
            "мая" => matches!(lw.as_str(), "май" | "мая" | "мае" | "маем"),
            f => lw.starts_with(f) && lw.chars().count() <= f.chars().count() + 3,
        })
    })
}

fn calendar_words(s: &str, table: &[&[&str]]) -> Vec<(usize, String)> {
    words(s).iter().filter_map(|w| calendar_index(w.text, table).map(|k| (k, w.text.to_string()))).collect()
}

fn time_difference(a: &str, b: &str) -> Option<Difference> {
    for table in [WEEKDAYS, MONTHS] {
        let (ta, tb) = (calendar_words(a, table), calendar_words(b, table));
        let only_a: Vec<_> = ta.iter().filter(|(k, _)| !tb.iter().any(|(m, _)| m == k)).collect();
        let only_b: Vec<_> = tb.iter().filter(|(k, _)| !ta.iter().any(|(m, _)| m == k)).collect();
        if let (Some(x), Some(y)) = (only_a.first(), only_b.first()) {
            return Some(Difference::Time(x.1.clone(), y.1.clone()));
        }
    }
    None
}

/// `s` mentions `name` (any inflected form).
fn mentions(s: &str, name: &str) -> bool {
    words(s).iter().any(|w| stem_eq(w.text, name))
}

/// A difference no paraphrase has, if any.
pub fn hard_difference(a: &str, b: &str, context: &[&str]) -> Option<Difference> {
    number_difference(a, b).or_else(|| time_difference(a, b)).or_else(|| entity_difference(a, b, context))
}

/// The sentences of a request.
#[derive(Debug)]
enum Shape<'a> {
    Pair(&'a str, &'a str),
    Closest { reference: &'a str, options: Vec<(String, &'a str)> },
}

fn shape(req: &str) -> Option<Shape<'_>> {
    let items = numbered(req);
    let head = before_options(req);
    let lower_head = head.to_lowercase();
    let closest_words = ["closest", "most similar", "ближе всего", "наиболее близк", "больше всего похож", "ең жақын"];
    if items.len() >= 2 && has_any(&lower_head, &closest_words) {
        let reference = quoted(head).into_iter().max_by_key(|q| q.len())?;
        return Some(Shape::Closest { reference, options: items });
    }
    let same_words = [
        "same",
        "paraphrase",
        "mean",
        "equivalent",
        "одно и то же",
        "одинаков",
        "перефраз",
        "смысл",
        "значат",
        "означают",
        "эквивалент",
        "бірдей",
        "мағына",
        "мағынасы",
    ];
    if !has_any(&lower_head, &same_words) {
        return None;
    }
    if items.len() == 2 {
        return Some(Shape::Pair(items[0].1, items[1].1));
    }
    if items.is_empty() {
        let q: Vec<&str> = quoted(req).into_iter().filter(|q| words(q).len() >= 2).collect();
        if q.len() == 2 {
            return Some(Shape::Pair(q[0], q[1]));
        }
    }
    None
}

/// The request compares meanings (a "same meaning?" pair or a "closest option" list).
pub fn is_similarity_request(req: &str) -> bool {
    shape(req).is_some()
}

/// Yes/no words of the request ("Ответь «да» или «нет»" → да/нет).
fn yes_no(req: &str) -> (&'static str, &'static str, Lang) {
    let lower = req.to_lowercase();
    let lang = lang_of(req);
    if lower.contains("иә") || lang == Lang::Kk {
        ("иә", "жоқ", Lang::Kk)
    } else if lower.contains("да") && lower.contains("нет") || lang == Lang::Ru {
        ("да", "нет", Lang::Ru)
    } else {
        ("yes", "no", Lang::En)
    }
}

fn explain(d: &Difference, lang: Lang) -> String {
    let (a, b, kind) = match d {
        Difference::Number(a, b) => (a, b, 0),
        Difference::Entity(a, b) => (a, b, 1),
        Difference::Time(a, b) => (a, b, 2),
    };
    match (lang, kind) {
        (Lang::Ru, 0) => format!("числа различаются: {a} и {b}"),
        (Lang::Ru, 1) => format!("речь о разном: {a} и {b}"),
        (Lang::Ru, _) => format!("разное время: {a} и {b}"),
        (Lang::Kk, 0) => format!("сандар әртүрлі: {a} және {b}"),
        (Lang::Kk, 1) => format!("әртүрлі нәрсе туралы: {a} және {b}"),
        (Lang::Kk, _) => format!("уақыты әртүрлі: {a} және {b}"),
        (Lang::En, 0) => format!("the numbers differ: {a} vs {b}"),
        (Lang::En, 1) => format!("they refer to different things: {a} vs {b}"),
        (Lang::En, _) => format!("different times: {a} vs {b}"),
    }
}

fn capitalize(s: &str) -> String {
    let mut c = s.chars();
    c.next().map(|f| f.to_uppercase().collect::<String>() + c.as_str()).unwrap_or_default()
}

pub fn similarity(m: &SemanticModel, req: &str) -> Result<Decision, String> {
    let lower = req.to_lowercase();
    if asks_explanation(&lower) {
        return Err("the user asks for an explanation".into());
    }
    let bare = asks_bare(&lower);
    match shape(req).ok_or("no sentence pair or option list")? {
        Shape::Pair(a, b) => {
            let d = hard_difference(a, b, &[a, b]).ok_or("no hard difference: the meaning check needs a model")?;
            let (_, no, lang) = yes_no(req);
            let answer = if bare { no.to_string() } else { format!("{} — {}.", capitalize(no), explain(&d, lang)) };
            Ok(Decision { answer, confidence: 0.95, reason: format!("{d:?}") })
        }
        Shape::Closest { reference, options } => {
            let context: Vec<&str> = std::iter::once(reference).chain(options.iter().map(|(_, o)| *o)).collect();
            let rv = m.embedder().embed_one(reference);
            let mut dropped: Vec<bool> =
                options.iter().map(|(_, o)| hard_difference(reference, o, &context).is_some()).collect();
            // Two options that differ only by a name in the same slot contradict each other;
            // the reference names one of them ("…to Baku" keeps "departs for Baku", drops
            // "departs for Almaty" even when the reference words the frame differently).
            for (i, (_, oi)) in options.iter().enumerate() {
                for (j, (_, oj)) in options.iter().enumerate() {
                    if let (true, Some(Difference::Entity(ei, ej))) = (i != j, entity_difference(oi, oj, &context))
                        && mentions(reference, &ei)
                        && !mentions(reference, &ej)
                    {
                        dropped[j] = true;
                    }
                }
            }
            let scored: Vec<(usize, f32, bool)> = options
                .iter()
                .enumerate()
                .map(|(i, (_, o))| (i, cos(&rv, &m.embedder().embed_one(o)), dropped[i]))
                .collect();
            let mut alive: Vec<&(usize, f32, bool)> = scored.iter().filter(|s| !s.2).collect();
            alive.sort_by(|a, b| b.1.total_cmp(&a.1));
            let pick = match alive.as_slice() {
                [only] if only.1 >= RELATED_AT => only.0,
                [first, second, ..]
                    if first.1 >= RELATED_AT && second.1 < UNRELATED_BELOW && first.1 - second.1 >= WINNER_GAP =>
                {
                    first.0
                }
                _ => return Err(format!("{} options without a hard difference are too close to call", alive.len())),
            };
            let (marker, text) = &options[pick];
            let numeric = has_any(&lower, &["number", "номер", "нөмір"]);
            let answer = if bare || numeric { marker.clone() } else { format!("{marker}) {text}") };
            Ok(Decision { answer, confidence: 0.9, reason: format!("option {marker}, cos {:.3}", scored[pick].1) })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn diff(a: &str, b: &str) -> Option<Difference> {
        hard_difference(a, b, &[a, b])
    }

    #[test]
    fn numbers_with_units_and_times() {
        assert!(matches!(diff("The bus costs 40 cents.", "The bus costs 50 cents."), Some(Difference::Number(..))));
        assert_eq!(diff("Встреча в 15:00.", "Встреча в 3 pm."), None);
        assert_eq!(diff("Lunch at 12 p.m. sharp.", "Lunch at 12:00 sharp."), None);
        assert!(diff("Lunch at 12 pm.", "Lunch at 1 pm.").is_some());
        assert!(diff("Встреча в 15:00.", "Встреча в 16:30.").is_some());
        assert_eq!(diff("Он занял 5 тысяч рублей.", "Он занял 5000 рублей."), None);
        assert_eq!(diff("Population: 1,200 people.", "Population: 1200 people."), None);
        // Different units: maybe a conversion, not a difference.
        assert_eq!(diff("I walked 5 km.", "I walked 5000 m."), None);
        // Spelled-out numbers make digits unreliable.
        assert_eq!(diff("Она купила три яблока.", "Она купила 3 яблока."), None);
        // Day parts change the hour.
        assert_eq!(diff("Приходи в 3 часа дня.", "Приходи в 15:00."), None);
    }

    #[test]
    fn entities_in_the_same_slot() {
        assert!(matches!(
            diff("My sister lives in Madrid now.", "My sister lives in Rome now."),
            Some(Difference::Entity(..))
        ));
        assert!(diff("Карина подарила Тимуру книгу.", "Карина подарила Арсену книгу.").is_some());
        // Inflected forms of one name.
        assert_eq!(diff("Книгу подарили Тимуру.", "Тимур получил книгу в подарок."), None);
        // Two references to one thing in different slots.
        assert_eq!(diff("Barack Obama visited Paris.", "The former US president toured the French capital."), None);
        assert_eq!(diff("He works at the United Nations.", "He works at the UN."), None);
    }

    #[test]
    fn calendar() {
        assert!(matches!(diff("Экзамен перенесли на среду.", "Экзамен будет в четверг."), Some(Difference::Time(..))));
        assert_eq!(diff("Экзамен в среду.", "Экзамен будет в среду утром."), None);
        assert!(diff("We fly out in June.", "We fly out in July.").is_some());
        // "may" the verb, "среди" the preposition.
        assert_eq!(diff("It may rain.", "It might rain in June."), None);
        assert_eq!(diff("Среди гостей был Иван.", "Иван пришёл в пятницу."), None);
    }

    #[test]
    fn request_shapes() {
        assert!(matches!(shape("Same meaning?\n1) A cat sat.\n2) A cat was sitting."), Some(Shape::Pair(..))));
        assert!(matches!(
            shape("Which is closest to \"I am hungry\"?\n1) I want to eat.\n2) I am full.\n3) It rains."),
            Some(Shape::Closest { .. })
        ));
        assert!(matches!(
            shape("Это одно и то же: «Я устал» и «Мне нужно отдохнуть»?"),
            Some(Shape::Pair("Я устал", "Мне нужно отдохнуть"))
        ));
        assert!(shape("Перескажи текст").is_none());
        assert!(shape("Which is better?\n1) Phone 15\n2) Phone 16").is_none());
    }
}
