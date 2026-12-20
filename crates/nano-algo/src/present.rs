//! Presentation directives: sentences of a request that say *how* to give the answer
//! ("Ответь только числом.", "Answer with JSON only.", "Округли до сотых.", "Round to two
//! decimal places.") and not *what* to compute.
//!
//! [`split_presentation`] removes such sentences from the request so that a module sees
//! only the task, and returns what they asked for. A sentence is a directive only when it
//! consists entirely of a closed presentation vocabulary (an answer verb, a form, fillers);
//! anything else ("Ответь на английском", "Answer with an explanation") stays in the task,
//! and the module then refuses words it does not interpret. Directives are taken from the
//! end of the request (any number of them) and from the command part before the payload
//! (`Найди все e-mail. Ответь только JSON. Текст: "…"`); quoted text, JSON and the payload
//! after a `:` are never touched.

use crate::common::{Answer, Instr, fold};
use crate::num::{self, Q};

/// What the directive sentences of a request ask for.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Presentation {
    /// Answer forms ("only a number", "only JSON"), in order of appearance.
    pub forms: Vec<Instr>,
    /// Round a numeric answer to this many decimal places.
    pub round: Option<u32>,
}

impl Presentation {
    pub fn is_empty(&self) -> bool {
        self.forms.is_empty() && self.round.is_none()
    }
}

/// One directive sentence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Directive {
    Form(Instr),
    Round(u32),
}

/// Answer verbs that may open a form directive.
const VERBS: &[&str] = &[
    "ответь",
    "ответьте",
    "отвечай",
    "отвечайте",
    "верни",
    "верните",
    "выведи",
    "выведите",
    "напиши",
    "напишите",
    "дай",
    "дайте",
    "укажи",
    "укажите",
    "answer",
    "reply",
    "respond",
    "return",
    "give",
    "output",
    "write",
    "print",
    "provide",
    "state",
];

/// Words that only restrict or decorate the form ("только", "just", "в виде").
const FILLER: &[&str] = &[
    "только",
    "лишь",
    "просто",
    "строго",
    "одним",
    "одно",
    "одной",
    "в",
    "во",
    "виде",
    "формате",
    "с",
    "как",
    "без",
    "пояснений",
    "объяснений",
    "комментариев",
    "лишнего",
    "текста",
    "и",
    "пожалуйста",
    "ответ",
    "ответе",
    "весь",
    "целиком",
    "объект",
    "массив",
    "the",
    "a",
    "an",
    "with",
    "in",
    "as",
    "only",
    "just",
    "single",
    "one",
    "plain",
    "please",
    "no",
    "explanation",
    "explanations",
    "extra",
    "text",
    "and",
    "format",
    "form",
    "your",
    "answer",
    "whole",
    "entire",
    "object",
    "array",
];

/// Form words: the word decides the answer form.
const FORMS: &[(&str, Instr)] = &[
    ("числом", Instr::Number),
    ("число", Instr::Number),
    ("number", Instr::Number),
    ("integer", Instr::Number),
    ("словом", Instr::Word),
    ("слово", Instr::Word),
    ("word", Instr::Word),
    ("json", Instr::Json),
    ("гггг-мм-дд", Instr::IsoDate),
    ("yyyy-mm-dd", Instr::IsoDate),
    ("чч:мм", Instr::HhMm),
    ("hh:mm", Instr::HhMm),
    ("результатом", Instr::Result),
    ("результат", Instr::Result),
    ("значением", Instr::Result),
    ("значение", Instr::Result),
    ("ответом", Instr::Result),
    ("адресом", Instr::Result),
    ("адрес", Instr::Result),
    ("датой", Instr::Result),
    ("дату", Instr::Result),
    ("временем", Instr::Result),
    ("время", Instr::Result),
    ("result", Instr::Result),
    ("value", Instr::Result),
    ("address", Instr::Result),
    ("date", Instr::Result),
    ("time", Instr::Result),
];

/// Tokens of a folded sentence without quotes, commas and final punctuation.
fn tokens(sentence: &str) -> Vec<String> {
    let f = fold(sentence);
    let f: String = f
        .chars()
        .map(|c| if matches!(c, '«' | '»' | '"' | '“' | '”' | '„' | '`' | ',' | ';' | '(' | ')') { ' ' } else { c })
        .collect();
    let f = f.trim().trim_end_matches(['.', '!', '?', '…', ' ']);
    f.split_whitespace().map(|w| w.trim_matches('\'').to_string()).filter(|w| !w.is_empty()).collect()
}

/// Parse one sentence as a directive.
pub fn directive(sentence: &str) -> Option<Directive> {
    let t = tokens(sentence);
    if t.is_empty() || t.len() > 12 {
        return None;
    }
    if let Some(p) = round_directive(&t) {
        return Some(Directive::Round(p));
    }
    form_directive(&t).map(Directive::Form)
}

fn form_directive(t: &[String]) -> Option<Instr> {
    let has_verb = VERBS.contains(&t[0].as_str());
    let restrictive = t.iter().any(|w| matches!(w.as_str(), "только" | "лишь" | "only" | "just" | "строго"));
    // A short verbless sentence ("Одним словом.", "Ответ в формате ЧЧ:ММ.") is a directive
    // only when it is entirely made of form words and fillers (checked below).
    if !has_verb && !restrictive && t.len() > 4 {
        return None;
    }
    // Yes/no: "да или нет", "yes or no", "да/нет".
    let joined = t.join(" ");
    let yes_no = ["да или нет", "yes or no", "да/нет", "yes/no", "да либо нет"].iter().any(|p| joined.contains(p));
    // "Без пояснений." / "No explanation." asks for the bare result.
    let no_expl = [
        "без пояснений",
        "без объяснений",
        "без комментариев",
        "без лишнего текста",
        "no explanation",
        "no explanations",
        "no extra text",
    ]
    .iter()
    .any(|p| joined.contains(p));
    let mut form: Option<Instr> = yes_no.then_some(Instr::YesNo);
    for (i, w) in t.iter().enumerate() {
        let w = w.as_str();
        if i == 0 && has_verb {
            continue;
        }
        if yes_no && matches!(w, "да" | "нет" | "или" | "либо" | "yes" | "no" | "or" | "да/нет" | "yes/no")
        {
            continue;
        }
        if FILLER.contains(&w) {
            continue;
        }
        // "json-массивом", "json-объектом"
        let w = w.strip_suffix("-массивом").or_else(|| w.strip_suffix("-объектом")).unwrap_or(w);
        let Some((_, f)) = FORMS.iter().find(|(k, _)| *k == w) else {
            return None;
        };
        form = match (form, *f) {
            (None, f) => Some(f),
            (Some(a), Instr::Result) => Some(a),
            (Some(Instr::Result), b) => Some(b),
            (Some(a), b) if a == b => Some(a),
            _ => return None,
        };
    }
    // "Время." / "Результат." alone is not clearly an instruction.
    if !has_verb && !restrictive && !no_expl && form == Some(Instr::Result) {
        return None;
    }
    if form.is_none() && no_expl {
        return Some(Instr::Result);
    }
    form
}

fn small_number(w: &str) -> Option<u32> {
    if let Ok(n) = w.parse::<u32>() {
        return (n <= 12).then_some(n);
    }
    Some(match w {
        "ноля" | "нуля" | "zero" => 0,
        "одного" | "один" | "одной" | "one" => 1,
        "двух" | "два" | "two" => 2,
        "трех" | "три" | "three" => 3,
        "четырех" | "четыре" | "four" => 4,
        "пяти" | "пять" | "five" => 5,
        "шести" | "шесть" | "six" => 6,
        _ => return None,
    })
}

/// "Округли до сотых", "округли ответ до 2 знаков после запятой", "с точностью до десятых",
/// "Round to two decimal places", "round the answer to the nearest hundredth".
fn round_directive(t: &[String]) -> Option<u32> {
    let w: Vec<&str> =
        t.iter().map(String::as_str).filter(|w| !matches!(*w, "пожалуйста" | "please" | "плиз")).collect();
    let mut i = match w.first().copied()? {
        "округли" | "округлите" | "округлить" | "округляй" => 1,
        "с" if w.get(1) == Some(&"точностью") => 2,
        "round" | "rounded" => 1,
        _ => return None,
    };
    // Optional object: "ответ", "результат", "it", "the answer", "your answer".
    while let Some(x) = w.get(i)
        && matches!(
            *x,
            "ответ"
                | "результат"
                | "значение"
                | "число"
                | "it"
                | "the"
                | "your"
                | "answer"
                | "result"
                | "value"
        )
    {
        i += 1;
    }
    match w.get(i).copied() {
        Some("до" | "to") => i += 1,
        _ => return None,
    }
    if w.get(i) == Some(&"the") {
        i += 1;
    }
    if w.get(i) == Some(&"nearest") {
        i += 1;
    }
    let rest = &w[i..];
    let places = match rest {
        ["целых"] | ["целого"] | ["целого числа"] | ["единиц"] | ["integer"] | ["whole", "number"] | ["unit"] => {
            0
        }
        ["десятых"] | ["tenth"] | ["tenths"] => 1,
        ["сотых"] | ["hundredth"] | ["hundredths"] | ["cent"] => 2,
        ["тысячных"] | ["thousandth"] | ["thousandths"] => 3,
        [n, tail @ ..] => {
            let n = small_number(n)?;
            let ok = matches!(
                tail,
                ["знаков"]
                    | ["знака"]
                    | ["знак"]
                    | ["знаков", "после", "запятой" | "точки"]
                    | ["знака", "после", "запятой" | "точки"]
                    | ["знак", "после", "запятой" | "точки"]
                    | ["десятичных", "знаков" | "знака"]
                    | ["decimal", "places" | "place" | "digits"]
                    | ["decimals"]
                    | ["places"]
                    | ["dp"]
                    | ["digits", "after", "the", "decimal", "point"]
            );
            if !ok {
                return None;
            }
            n
        }
        _ => return None,
    };
    Some(places)
}

/// Byte ranges of sentences in `text` that lie outside quotes and brackets, as
/// `(start, end)` with `end` after the sentence's final punctuation.
/// How much of a sentence may be payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Guard {
    /// Plain words only.
    None,
    /// Quoted words (`Ответь «да» или «нет».`): a directive only if the whole sentence,
    /// quotes included, is presentation vocabulary.
    Quoted,
    /// JSON/brackets or text after a payload colon: never a directive.
    Payload,
}

fn sentences(text: &str) -> Vec<(usize, usize, Guard)> {
    // (start, end, guard): what payload a sentence may contain.
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut quote: Option<char> = None;
    let mut start = 0;
    let mut protected = Guard::None;
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut k = 0;
    while k < chars.len() {
        let (i, c) = chars[k];
        match quote {
            Some(q) if c == q => quote = None,
            Some(_) => {}
            None => match c {
                '«' => {
                    quote = Some('»');
                    protected = protected.max(Guard::Quoted);
                }
                '“' => {
                    quote = Some('”');
                    protected = protected.max(Guard::Quoted);
                }
                '"' => {
                    quote = Some('"');
                    protected = protected.max(Guard::Quoted);
                }
                '{' | '[' => {
                    depth += 1;
                    protected = Guard::Payload;
                }
                '}' | ']' => depth -= 1,
                ':' if depth == 0 => {
                    // "Текст: …" — everything up to the end of the line is payload.
                    // Only a colon followed by a space, a line end or an opening quote/bracket;
                    // `18:29`, `HH:MM` are not separators.
                    let next = chars.get(k + 1).map(|x| x.1);
                    if next.is_none_or(|n| n.is_whitespace() || matches!(n, '«' | '"' | '“' | '{' | '[')) {
                        protected = Guard::Payload;
                    }
                }
                '\n' if depth == 0 => {
                    out.push((start, i, protected));
                    start = i + 1;
                    protected = Guard::None;
                }
                '.' | '?' | '!' if depth == 0 => {
                    // A sentence ends at punctuation followed by whitespace or the end.
                    let mut j = k + 1;
                    while j < chars.len() && matches!(chars[j].1, '.' | '?' | '!') {
                        j += 1;
                    }
                    let at_end = j >= chars.len();
                    if at_end || chars[j].1.is_whitespace() {
                        let end = if at_end { text.len() } else { chars[j].0 };
                        out.push((start, end, protected));
                        start = end;
                        protected = Guard::None;
                        k = j;
                        continue;
                    }
                }
                _ => {}
            },
        }
        k += 1;
    }
    if start < text.len() && !text[start..].trim().is_empty() {
        let guard = if quote.is_some() || depth != 0 { Guard::Payload } else { protected };
        out.push((start, text.len(), guard));
    }
    out
}

/// Remove directive sentences; return the task text and what they asked for.
///
/// Removed: the trailing run of directive sentences, and directive sentences of the command
/// part (before the first sentence with a payload: quotes, JSON, a `Текст:` colon).
pub fn split_presentation(text: &str) -> (String, Presentation) {
    let sents = sentences(text);
    let mut drop = vec![false; sents.len()];
    let mut found: Vec<(usize, Directive)> = Vec::new();
    // Trailing run.
    for (idx, &(s, e, guard)) in sents.iter().enumerate().rev() {
        if guard == Guard::Payload {
            break;
        }
        match directive(&text[s..e]) {
            Some(d) => {
                drop[idx] = true;
                found.push((idx, d));
            }
            None => break,
        }
    }
    // Command part: until the first protected sentence; never the first sentence (the task).
    for (idx, &(s, e, guard)) in sents.iter().enumerate().skip(1) {
        if guard == Guard::Payload {
            break;
        }
        if drop[idx] {
            continue;
        }
        match directive(&text[s..e]) {
            Some(d) => {
                drop[idx] = true;
                found.push((idx, d));
            }
            // Quoted material that is not a directive starts the payload.
            None if guard == Guard::Quoted => break,
            None => {}
        }
    }
    // Keep at least one task sentence.
    if drop.iter().all(|d| *d) {
        return (text.to_string(), Presentation::default());
    }
    found.sort_by_key(|(i, _)| *i);
    let mut p = Presentation::default();
    for (_, d) in found {
        match d {
            Directive::Form(f) => p.forms.push(f),
            Directive::Round(n) => p.round = Some(n),
        }
    }
    let mut core = String::with_capacity(text.len());
    for (idx, &(s, e, _)) in sents.iter().enumerate() {
        if !drop[idx] {
            core.push_str(&text[s..e]);
        }
    }
    (core.trim().to_string(), p)
}

/// The exact numeric value of an answer: a plain decimal, or `p/q = …`.
pub fn exact_value(a: &Answer) -> Option<Q> {
    let p = a.primary().trim();
    if let Some(q) = num::parse_plain(p) {
        return Some(q);
    }
    let head = p.split(" = ").next()?.trim();
    let (n, d) = head.split_once('/')?;
    let (n, d) = (num::parse_plain(n.trim())?, num::parse_plain(d.trim())?);
    if num_traits::Zero::is_zero(&d) || !n.is_integer() || !d.is_integer() {
        return None;
    }
    Some(n / d)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(s: &str) -> Option<Directive> {
        directive(s)
    }

    #[test]
    fn form_directives() {
        use Instr::*;
        for (s, f) in [
            ("Ответь только числом.", Number),
            ("Answer with just the number.", Number),
            ("Дай ответ одним числом", Number),
            ("Только JSON.", Json),
            ("Return the whole object as JSON only.", Json),
            ("Верни объект, только JSON.", Json),
            ("Выведи только json-массивом", Json),
            ("Ответь «да» или «нет».", YesNo),
            ("Reply yes or no.", YesNo),
            ("Ответь в формате ГГГГ-ММ-ДД.", IsoDate),
            ("Write the answer in HH:MM format.", HhMm),
            ("Answer with the address only.", Result),
            ("Без пояснений, только результат.", Result),
            ("Answer in one word.", Word),
            ("Без пояснений.", Result),
            ("No explanation, please.", Result),
            ("Одним словом.", Word),
            ("Ответ в формате ЧЧ:ММ.", HhMm),
        ] {
            assert_eq!(d(s), Some(Directive::Form(f)), "{s}");
        }
        for s in [
            "Ответь на английском.",
            "Answer with an explanation.",
            "Ответь подробно.",
            "Объясни решение.",
            "Только не забудь про налоги.",
            "Answer the question below.",
            "Ответь числом и словами.",
            "Время.",
            "Это текст.",
        ] {
            assert_eq!(d(s), None, "{s}");
        }
    }

    #[test]
    fn rounding_directives() {
        for (s, n) in [
            ("Округли до сотых.", 2),
            ("Округли ответ до 3 знаков после запятой.", 3),
            ("С точностью до десятых.", 1),
            ("Round to two decimal places.", 2),
            ("Round the answer to the nearest hundredth.", 2),
            ("Round to the nearest whole number.", 0),
            ("round it to 1 decimal place", 1),
        ] {
            assert_eq!(d(s), Some(Directive::Round(n)), "{s}");
        }
        for s in ["Округли.", "Round to the nearest ten.", "Округли до тысяч."] {
            assert_eq!(d(s), None, "{s}");
        }
    }

    #[test]
    fn split_trailing_and_command_part() {
        let (core, p) = split_presentation("Сколько будет 2/3? Округли до сотых. Ответь только числом.");
        assert_eq!(core, "Сколько будет 2/3?");
        assert_eq!(p, Presentation { forms: vec![Instr::Number], round: Some(2) });

        let (core, p) = split_presentation(
            "Найди все e-mail в тексте. Ответь только JSON. Текст: \"a@b.co. Ответь только числом.\"",
        );
        assert_eq!(core, "Найди все e-mail в тексте. Текст: \"a@b.co. Ответь только числом.\"");
        assert_eq!(p.forms, vec![Instr::Json]);

        // A request that is only a directive is left alone.
        let (core, p) = split_presentation("Ответь только числом.");
        assert_eq!(core, "Ответь только числом.");
        assert!(p.is_empty());

        // Directives inside JSON or after a payload colon are payload.
        let t = "Посчитай слова: Ответь только числом. Это текст.";
        assert_eq!(split_presentation(t).0, t);
        let (core, p) = split_presentation("Is 2028 a leap year? Answer «yes» or «no».");
        assert_eq!((core.as_str(), p.forms), ("Is 2028 a leap year?", vec![Instr::YesNo]));
        // A quoted sentence that is not a directive stays (and ends the command part).
        let t = "Замени «a» на «b». Ответь «коротко». Текст: ab";
        assert_eq!(split_presentation(t).0, t);
        let t = "It is 18:29 now. What time will it be in 5 h? Answer in the format HH:MM.";
        assert_eq!(split_presentation(t).0, "It is 18:29 now. What time will it be in 5 h?");
    }
}
