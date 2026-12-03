//! Semantic-cache guards (TD-017, RISKS R-05).
//!
//! A semantic hit needs cosine ≥ threshold **and** every guard below. Each guard targets a
//! way two near-identical requests need different answers. A guard only ever *refuses*
//! a hit; a false refusal costs one recomputation, a false hit serves a wrong answer.
//!
//! | Guard | Refuses when |
//! |---|---|
//! | `relative_time` | either text depends on "now" (`сегодня`, `now`, `this year`, `3 days ago`) |
//! | `personal_data` | either text has PII or personal context (e-mail, phone/ID numbers, `пароль`, `my …`) |
//! | `language` | detected languages differ (the answer must be in the user's language) |
//! | `numbers` | number sequences differ (digits and number words: `two` = `2`; order matters) |
//! | `operators` | math operator sequences differ (`2+3` vs `2*3`) |
//! | `units` | units of measure / currencies differ (`5 km` vs `5 miles`) |
//! | `dates` | dates, times, months, weekdays, seasons differ |
//! | `entities` | named entities differ (capitalized/all-caps/alphanumeric tokens, nationality and language names; RU inflection-tolerant) |
//! | `negation` | the number of negation/exclusion markers differs (`не`, `not`, `без`, `without`, `кроме`) |
//! | `negation_prefix` | a word appears negated by prefix on one side only (`possible`/`impossible`, `законно`/`незаконно`) |
//! | `antonym` | one side has a word whose antonym is on the other side only (`max`/`min`, `больше`/`меньше`) |
//! | `order` | shared slots (numbers, units, entities, dates) appear in a different order and the text has a direction marker (`из рублей в доллары` vs `из долларов в рубли`) |
//! | `refinement` | one text's content words are a strict subset of the other's (an added constraint changes the answer) |

use crate::text::{
    ADJ_ENDINGS, NOUN_ENDINGS, TokKind, Token, canon_number, crude_stem, fold, is_stopword, same_word, stem_form,
    tokenize,
};
use nano_core::Language;
use nano_core::normalize::detect_language;
use serde::Serialize;
use std::collections::BTreeSet;

/// Why a semantic hit was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Guard {
    /// The task class is not in `cache.semantic.allowed_classes`.
    Class,
    /// Model / system prompt / knowledge version / sampling / tenant scope differ.
    Context,
    /// The embedder of the stored entry differs from the current one.
    Embedder,
    Threshold,
    RelativeTime,
    PersonalData,
    Language,
    Numbers,
    Operators,
    Units,
    Dates,
    Entities,
    Negation,
    /// The questions ask for different kinds of answer (who / when / why / where).
    Question,
    NegationPrefix,
    Antonym,
    Order,
    Refinement,
}

impl Guard {
    pub fn as_str(self) -> &'static str {
        match self {
            Guard::Class => "class",
            Guard::Context => "context",
            Guard::Embedder => "embedder",
            Guard::Threshold => "threshold",
            Guard::RelativeTime => "relative_time",
            Guard::PersonalData => "personal_data",
            Guard::Language => "language",
            Guard::Numbers => "numbers",
            Guard::Operators => "operators",
            Guard::Units => "units",
            Guard::Dates => "dates",
            Guard::Entities => "entities",
            Guard::Negation => "negation",
            Guard::Question => "question",
            Guard::NegationPrefix => "negation_prefix",
            Guard::Antonym => "antonym",
            Guard::Order => "order",
            Guard::Refinement => "refinement",
        }
    }
}

impl std::fmt::Display for Guard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum SlotKind {
    Number,
    Unit,
    Date,
    Entity,
}

/// Guard-relevant facts about one text. Extracted once per stored entry and per query.
#[derive(Debug, Clone)]
pub struct Features {
    pub language: Language,
    /// Canonical numbers in text order (`"2"`, `"3.5"`, `"x2"` for "twice").
    pub numbers: Vec<String>,
    pub operators: Vec<char>,
    /// Canonical units in text order (`km`, `usd`, `day`).
    pub units: Vec<String>,
    /// Canonical dates/times in text order (`m05` for May, `d1` for Monday, `2024-05-01`).
    pub dates: Vec<String>,
    /// Mid-sentence capitalized, all-caps and alphanumeric tokens (folded). The flag says
    /// whether the token was capitalized (then it must match a capitalized token).
    pub strong_entities: Vec<(String, bool)>,
    /// Sentence-initial capitalized words that are not common sentence starters.
    pub weak_entities: Vec<String>,
    /// Nationality/language names (`русский`, `english`) as stems.
    pub lexical_entities: Vec<String>,
    pub negations: u32,
    /// Kinds of answer asked for, a bit set of `Q_PERSON | Q_TIME | Q_REASON | Q_PLACE`
    /// (generic interrogatives such as what / how / which / сколько are not counted).
    pub question: u8,
    /// First relative-time marker, if any.
    pub relative_time: Option<String>,
    /// First personal-data marker, if any.
    pub personal: Option<String>,
    /// Has a direction marker (`to`, `from`, `в`, `из`, `→`, ...).
    pub direction: bool,
    /// Content stems (stopwords, numbers and negations removed).
    pub content: BTreeSet<String>,
    tokens: Vec<(String, bool)>,
    slots: Vec<(SlotKind, String)>,
}

impl Features {
    pub fn extract(text: &str) -> Features {
        let tz = tokenize(text);
        let toks = &tz.tokens;
        let mut f = Features {
            language: detect_language(text),
            numbers: Vec::new(),
            operators: tz.ops.clone(),
            units: Vec::new(),
            dates: Vec::new(),
            strong_entities: Vec::new(),
            weak_entities: Vec::new(),
            lexical_entities: Vec::new(),
            negations: 0,
            question: question_kinds(toks),
            relative_time: relative_time_marker(toks),
            personal: personal_marker(text, toks),
            direction: tz.ops.iter().any(|c| matches!(c, '→' | '>' | '<')),
            content: BTreeSet::new(),
            tokens: toks.iter().map(|t| (t.lower.clone(), t.is_capitalized() || t.kind == TokKind::Mixed)).collect(),
            slots: Vec::new(),
        };
        for (i, t) in toks.iter().enumerate() {
            let w = t.lower.as_str();
            let prev_num = i > 0 && is_numeric_token(&toks[i - 1]);
            let next_num = toks.get(i + 1).is_some_and(is_numeric_token);
            match t.kind {
                TokKind::Number => f.push_number(canon_number(&t.text)),
                TokKind::Date => f.push_date(t.text.replace(['/', '.'], "-")),
                TokKind::Time => f.push_date(t.text.clone()),
                TokKind::Mixed => f.mixed(t),
                TokKind::Word => {
                    if DIRECTION.contains(&w) {
                        f.direction = true;
                    }
                    if is_negation(w) {
                        f.negations += 1;
                        continue;
                    }
                    if let Some(n) = number_word(w) {
                        f.push_number(n.to_string());
                        continue;
                    }
                    if let Some(d) = date_word(t, prev_num || next_num) {
                        f.push_date(d);
                        continue;
                    }
                    if let Some(u) = unit_word(w, prev_num) {
                        f.units.push(u.to_string());
                        f.slots.push((SlotKind::Unit, u.to_string()));
                        // Units written capitalized (Celsius) are not entities.
                        continue;
                    }
                    if let Some(stem) = lexical_entity(w) {
                        f.lexical_entities.push(stem.to_string());
                        f.slots.push((SlotKind::Entity, stem.to_string()));
                    } else if t.is_all_caps() || (t.is_capitalized() && !t.sentence_start && !is_pronoun_i(w)) {
                        f.strong_entities.push((strip_possessive(w), true));
                        f.slots.push((SlotKind::Entity, strip_possessive(w)));
                    } else if t.is_capitalized() && t.sentence_start && !is_stopword(w) && !is_starter(w) {
                        f.weak_entities.push(strip_possessive(w));
                        f.slots.push((SlotKind::Entity, strip_possessive(w)));
                    }
                    if !is_stopword(w) && !is_starter(w) {
                        f.content.insert(crude_stem(w));
                    }
                }
            }
        }
        f
    }

    fn push_number(&mut self, n: String) {
        self.slots.push((SlotKind::Number, n.clone()));
        self.numbers.push(n);
    }

    fn push_date(&mut self, d: String) {
        self.slots.push((SlotKind::Date, d.clone()));
        self.dates.push(d);
    }

    /// `2nd`/`3-й` → number; `5km` → number + unit; anything else (`GPT-4`, `x86`) is an
    /// identifier: an entity whose digit groups also count as numbers.
    fn mixed(&mut self, t: &Token) {
        let digits: String = t.lower.chars().take_while(char::is_ascii_digit).collect();
        let rest = t.lower[digits.len()..].trim_start_matches('-');
        if !digits.is_empty() && !rest.is_empty() && rest.chars().all(char::is_alphabetic) {
            if ORDINAL_SUFFIXES.contains(&rest) {
                self.push_number(canon_number(&digits));
                return;
            }
            if let Some(u) = unit_word(rest, true) {
                self.push_number(canon_number(&digits));
                self.units.push(u.to_string());
                self.slots.push((SlotKind::Unit, u.to_string()));
                return;
            }
        }
        for group in t.lower.split(|c: char| !c.is_ascii_digit()).filter(|g| !g.is_empty()) {
            self.push_number(canon_number(group));
        }
        self.strong_entities.push((t.lower.clone(), false));
        self.slots.push((SlotKind::Entity, t.lower.clone()));
    }

    fn has_token(&self, w: &str, need_caps: bool) -> bool {
        self.tokens.iter().any(|(t, caps)| (!need_caps || *caps) && same_word(w, t))
    }

    fn words_only(&self) -> impl Iterator<Item = &str> {
        self.tokens.iter().map(|(t, _)| t.as_str())
    }
}

fn is_numeric_token(t: &Token) -> bool {
    matches!(t.kind, TokKind::Number) || number_word(&t.lower).is_some()
}

fn strip_possessive(w: &str) -> String {
    w.strip_suffix("'s").or_else(|| w.strip_suffix('\'')).unwrap_or(w).to_string()
}

fn is_pronoun_i(w: &str) -> bool {
    matches!(w, "i" | "i'm" | "i've" | "i'd" | "i'll")
}

/// Single-text admissibility: texts that depend on the current time or carry personal
/// data are never stored in or served from the semantic cache.
pub fn admissible(f: &Features) -> Result<(), Guard> {
    if f.relative_time.is_some() {
        return Err(Guard::RelativeTime);
    }
    if f.personal.is_some() {
        return Err(Guard::PersonalData);
    }
    Ok(())
}

/// All pair guards, in a fixed order; the first failing one is returned.
pub fn check_pair(a: &Features, b: &Features) -> Result<(), Guard> {
    admissible(a)?;
    admissible(b)?;
    if a.language != b.language {
        return Err(Guard::Language);
    }
    if a.numbers != b.numbers {
        return Err(Guard::Numbers);
    }
    if a.operators != b.operators {
        return Err(Guard::Operators);
    }
    if sorted(&a.units) != sorted(&b.units) {
        return Err(Guard::Units);
    }
    if sorted(&a.dates) != sorted(&b.dates) {
        return Err(Guard::Dates);
    }
    if !entities_covered(a, b) || !entities_covered(b, a) {
        return Err(Guard::Entities);
    }
    if a.negations != b.negations {
        return Err(Guard::Negation);
    }
    // Only when both name a specific kind: "When did X start?" vs "Why did X start?"; a
    // generic rewording ("In what year…", "What caused…") on one side is allowed.
    if a.question != 0 && b.question != 0 && a.question != b.question {
        return Err(Guard::Question);
    }
    let only_a: Vec<&str> = a.words_only().filter(|w| !b.has_token(w, false)).collect();
    let only_b: Vec<&str> = b.words_only().filter(|w| !a.has_token(w, false)).collect();
    if negation_prefix_pair(&only_a, &only_b) {
        return Err(Guard::NegationPrefix);
    }
    if antonym_pair(&only_a, &only_b) {
        return Err(Guard::Antonym);
    }
    if (a.direction || b.direction) && !same_slot_order(a, b) {
        return Err(Guard::Order);
    }
    if a.content != b.content && (a.content.is_subset(&b.content) || b.content.is_subset(&a.content)) {
        return Err(Guard::Refinement);
    }
    Ok(())
}

fn sorted(v: &[String]) -> Vec<&String> {
    let mut s: Vec<&String> = v.iter().collect();
    s.sort();
    s
}

/// Every entity of `a` has a counterpart in `b`.
fn entities_covered(a: &Features, b: &Features) -> bool {
    a.strong_entities.iter().all(|(e, caps)| b.has_token(e, *caps))
        && a.weak_entities.iter().all(|e| b.has_token(e, false))
        && a.lexical_entities.iter().all(|e| b.lexical_entities.contains(e))
}

fn slot_eq(a: &(SlotKind, String), b: &(SlotKind, String)) -> bool {
    a.0 == b.0 && if a.0 == SlotKind::Entity { same_word(&a.1, &b.1) } else { a.1 == b.1 }
}

/// Shared slots appear in the same relative order in both texts.
fn same_slot_order(a: &Features, b: &Features) -> bool {
    let mut used = vec![false; b.slots.len()];
    let mut last: Option<usize> = None;
    for sa in &a.slots {
        let Some(j) = b.slots.iter().enumerate().position(|(j, sb)| !used[j] && slot_eq(sa, sb)) else { continue };
        used[j] = true;
        if last.is_some_and(|l| j < l) {
            return false;
        }
        last = Some(j);
    }
    true
}

// ---------------------------------------------------------------------------------------
// Lexicons. Lowercase, `ё` folded to `е`.
// ---------------------------------------------------------------------------------------

/// Prepositions and symbols that make slot order meaningful.
const DIRECTION: &[&str] = &[
    "to",
    "from",
    "into",
    "than",
    "vs",
    "versus",
    "per",
    "в",
    "во",
    "на",
    "из",
    "с",
    "со",
    "до",
    "от",
    "чем",
    "против",
    "к",
    "ко",
];

const ORDINAL_SUFFIXES: &[&str] = &[
    "st", "nd", "rd", "th", "й", "го", "я", "е", "ый", "ой", "ий", "ая", "ое", "му", "м", "х", "ых", "их", "ого", "его",
];

/// Common sentence-initial words that are not names (capitalized only by position).
fn is_starter(w: &str) -> bool {
    STARTERS.binary_search(&w).is_ok()
}

// Sorted (checked by a test) for binary search.
const STARTERS: &[&str] = &[
    "a",
    "about",
    "actually",
    "add",
    "after",
    "again",
    "all",
    "also",
    "among",
    "an",
    "and",
    "any",
    "approximately",
    "are",
    "as",
    "at",
    "before",
    "between",
    "briefly",
    "but",
    "by",
    "calculate",
    "can",
    "check",
    "compare",
    "compute",
    "convert",
    "could",
    "create",
    "define",
    "describe",
    "did",
    "do",
    "does",
    "during",
    "every",
    "explain",
    "find",
    "for",
    "from",
    "generate",
    "get",
    "give",
    "had",
    "has",
    "have",
    "hello",
    "help",
    "here",
    "hey",
    "hi",
    "how",
    "how's",
    "i'd",
    "if",
    "in",
    "into",
    "is",
    "it",
    "it's",
    "its",
    "just",
    "kindly",
    "let",
    "let's",
    "list",
    "make",
    "many",
    "might",
    "much",
    "must",
    "my",
    "name",
    "need",
    "now",
    "of",
    "ok",
    "okay",
    "on",
    "or",
    "over",
    "per",
    "please",
    "provide",
    "quick",
    "really",
    "recommend",
    "rewrite",
    "roughly",
    "say",
    "shall",
    "share",
    "should",
    "show",
    "since",
    "so",
    "some",
    "suggest",
    "sum",
    "summarise",
    "summarize",
    "tell",
    "that",
    "the",
    "then",
    "there",
    "these",
    "this",
    "those",
    "to",
    "translate",
    "under",
    "want",
    "was",
    "we",
    "were",
    "what",
    "what's",
    "whats",
    "when",
    "where",
    "where's",
    "which",
    "who",
    "who's",
    "whose",
    "why",
    "will",
    "with",
    "would",
    "write",
    "yes",
    "you",
    "your",
    "а",
    "будет",
    "бывает",
    "был",
    "была",
    "были",
    "было",
    "в",
    "верно",
    "вкратце",
    "во",
    "вот",
    "вы",
    "вычисли",
    "вычислите",
    "где",
    "давай",
    "давайте",
    "дай",
    "дайте",
    "для",
    "до",
    "если",
    "есть",
    "еще",
    "за",
    "зачем",
    "здравствуйте",
    "и",
    "из",
    "или",
    "имеет",
    "имеют",
    "итак",
    "к",
    "как",
    "какая",
    "какие",
    "каким",
    "какими",
    "каких",
    "каков",
    "какова",
    "каково",
    "каковы",
    "какого",
    "какое",
    "какой",
    "каком",
    "какую",
    "ко",
    "когда",
    "кого",
    "кому",
    "конвертируй",
    "кратко",
    "кстати",
    "кто",
    "куда",
    "ли",
    "между",
    "меня",
    "мне",
    "можете",
    "можешь",
    "можно",
    "мы",
    "на",
    "надо",
    "назови",
    "назовите",
    "найди",
    "напиши",
    "напишите",
    "но",
    "ну",
    "нужен",
    "нужна",
    "нужно",
    "о",
    "об",
    "объясни",
    "объясните",
    "опиши",
    "опишите",
    "определи",
    "определите",
    "от",
    "откуда",
    "переведи",
    "переведите",
    "перечисли",
    "перечислите",
    "по",
    "подскажи",
    "подскажите",
    "пожалуйста",
    "покажи",
    "помоги",
    "помогите",
    "посчитай",
    "посчитайте",
    "потом",
    "почему",
    "правда",
    "при",
    "приведи",
    "приведите",
    "привет",
    "про",
    "проверь",
    "просто",
    "раздели",
    "расскажи",
    "расскажите",
    "с",
    "скажи",
    "скажите",
    "сколько",
    "сложи",
    "сначала",
    "со",
    "составь",
    "составьте",
    "сравни",
    "сравните",
    "существует",
    "сформулируй",
    "та",
    "так",
    "также",
    "те",
    "тот",
    "ты",
    "у",
    "уже",
    "умножь",
    "хочу",
    "чего",
    "чем",
    "чему",
    "что",
    "эта",
    "эти",
    "это",
    "этот",
    "я",
    "является",
    "являются",
];

fn is_negation(w: &str) -> bool {
    w.ends_with("n't")
        || matches!(
            w,
            "not"
                | "no"
                | "never"
                | "none"
                | "nobody"
                | "nothing"
                | "nowhere"
                | "neither"
                | "nor"
                | "without"
                | "cannot"
                | "except"
                | "excluding"
                | "exclude"
                | "excluded"
                | "dont"
                | "doesnt"
                | "isnt"
                | "arent"
                | "wasnt"
                | "werent"
                | "cant"
                | "couldnt"
                | "wont"
                | "wouldnt"
                | "shouldnt"
                | "didnt"
                | "havent"
                | "hasnt"
                | "hadnt"
                | "mustnt"
                | "neednt"
                | "aint"
                | "не"
                | "нет"
                | "ни"
                | "без"
                | "безо"
                | "нельзя"
                | "никогда"
                | "ничего"
                | "ничто"
                | "ничем"
                | "ничему"
                | "никто"
                | "никого"
                | "никому"
                | "никем"
                | "нигде"
                | "никуда"
                | "ниоткуда"
                | "нисколько"
                | "никак"
                | "отнюдь"
                | "кроме"
                | "исключая"
                | "исключением"
                | "никакой"
                | "никакая"
                | "никакое"
                | "никакие"
                | "никаких"
                | "никакого"
                | "никакому"
                | "никаким"
        )
}

/// Number words → canonical number (cardinals, unambiguous ordinals, multipliers).
/// Ambiguous words (`second`, `раз`) are deliberately absent.
fn number_word(w: &str) -> Option<&'static str> {
    let en = match w {
        "zero" => "0",
        "one" | "first" => "1",
        "two" => "2",
        "three" | "third" => "3",
        "four" | "fourth" => "4",
        "five" | "fifth" => "5",
        "six" | "sixth" => "6",
        "seven" | "seventh" => "7",
        "eight" | "eighth" => "8",
        "nine" | "ninth" => "9",
        "ten" | "tenth" => "10",
        "eleven" => "11",
        "twelve" | "dozen" => "12",
        "thirteen" => "13",
        "fourteen" => "14",
        "fifteen" => "15",
        "sixteen" => "16",
        "seventeen" => "17",
        "eighteen" => "18",
        "nineteen" => "19",
        "twenty" => "20",
        "thirty" => "30",
        "forty" => "40",
        "fifty" => "50",
        "sixty" => "60",
        "seventy" => "70",
        "eighty" => "80",
        "ninety" => "90",
        "hundred" | "hundreds" => "100",
        "thousand" | "thousands" => "1000",
        "million" | "millions" => "1000000",
        "billion" | "billions" => "1000000000",
        "trillion" => "1000000000000",
        "half" => "0.5",
        "quarter" => "0.25",
        "twice" | "double" => "x2",
        "triple" | "thrice" => "x3",
        _ => "",
    };
    if !en.is_empty() {
        return Some(en);
    }
    let ru = match w {
        "ноль" | "нуль" | "нуля" => "0",
        "один" | "одна" | "одно" | "одного" | "одной" | "одному" | "одним" | "одну" | "одном" => {
            "1"
        }
        "два" | "две" | "двух" | "двум" | "двумя" => "2",
        "три" | "трех" | "трем" | "тремя" => "3",
        "четыре" | "четырех" | "четырем" | "четырьмя" => "4",
        "пять" | "пяти" | "пятью" => "5",
        "шесть" | "шести" | "шестью" => "6",
        "семь" | "семи" | "семью" => "7",
        "восемь" | "восьми" | "восемью" => "8",
        "девять" | "девяти" | "девятью" => "9",
        "десять" | "десяти" | "десятью" => "10",
        "одиннадцать" | "одиннадцати" => "11",
        "двенадцать" | "двенадцати" | "дюжина" | "дюжину" | "дюжины" => "12",
        "тринадцать" | "тринадцати" => "13",
        "четырнадцать" | "четырнадцати" => "14",
        "пятнадцать" | "пятнадцати" => "15",
        "шестнадцать" | "шестнадцати" => "16",
        "семнадцать" | "семнадцати" => "17",
        "восемнадцать" | "восемнадцати" => "18",
        "девятнадцать" | "девятнадцати" => "19",
        "двадцать" | "двадцати" => "20",
        "тридцать" | "тридцати" => "30",
        "сорок" | "сорока" => "40",
        "пятьдесят" | "пятидесяти" => "50",
        "шестьдесят" | "шестидесяти" => "60",
        "семьдесят" | "семидесяти" => "70",
        "восемьдесят" | "восьмидесяти" => "80",
        "девяносто" | "девяноста" => "90",
        "сто" | "ста" | "сотня" | "сотни" | "сотню" => "100",
        "двести" | "двухсот" => "200",
        "триста" | "трехсот" => "300",
        "четыреста" => "400",
        "пятьсот" | "пятисот" => "500",
        "тысяча" | "тысячи" | "тысяч" | "тысячу" | "тысячей" => "1000",
        "миллион" | "миллиона" | "миллионов" | "миллионе" => "1000000",
        "миллиард" | "миллиарда" | "миллиардов" => "1000000000",
        "половина" | "половину" | "половины" | "половине" | "половиной" => {
            "0.5"
        }
        "полтора" | "полторы" => "1.5",
        "четверть" | "четверти" => "0.25",
        "треть" | "трети" => "0.33",
        "дважды" | "вдвое" => "x2",
        "трижды" | "втрое" => "x3",
        _ => "",
    };
    if !ru.is_empty() {
        return Some(ru);
    }
    const ORD: &[(&str, &str)] = &[
        ("перв", "1"),
        ("втор", "2"),
        ("трет", "3"),
        ("четверт", "4"),
        ("пят", "5"),
        ("шест", "6"),
        ("седьм", "7"),
        ("восьм", "8"),
        ("девят", "9"),
        ("десят", "10"),
        ("сот", "100"),
        ("тысячн", "1000"),
    ];
    ORD.iter().find(|(stem, _)| stem_form(w, stem, ADJ_ENDINGS)).map(|(_, n)| *n)
}

/// Units of measure and currencies → canonical unit. One- and two-letter symbols count only
/// right after a number (`5 m`, `10 г`).
fn unit_word(w: &str, after_number: bool) -> Option<&'static str> {
    let en = match w {
        "km" | "kilometer" | "kilometers" | "kilometre" | "kilometres" => "km",
        "meter" | "meters" | "metre" | "metres" => "m",
        "cm" | "centimeter" | "centimeters" | "centimetre" | "centimetres" => "cm",
        "mm" | "millimeter" | "millimeters" | "millimetre" | "millimetres" => "mm",
        "mile" | "miles" => "mile",
        "ft" | "foot" | "feet" => "ft",
        "inch" | "inches" => "inch",
        "yard" | "yards" | "yd" => "yard",
        "kg" | "kilogram" | "kilograms" | "kilo" | "kilos" => "kg",
        "gram" | "grams" | "gramme" | "grammes" => "g",
        "mg" | "milligram" | "milligrams" => "mg",
        "lb" | "lbs" | "pound" | "pounds" => "lb",
        "oz" | "ounce" | "ounces" => "oz",
        "ton" | "tons" | "tonne" | "tonnes" => "t",
        "liter" | "liters" | "litre" | "litres" => "l",
        "ml" | "milliliter" | "milliliters" | "millilitre" | "millilitres" => "ml",
        "gallon" | "gallons" => "gal",
        "celsius" => "celsius",
        "fahrenheit" => "fahrenheit",
        "kelvin" => "kelvin",
        "seconds" | "sec" | "secs" => "s",
        "minute" | "minutes" | "mins" => "min",
        "hour" | "hours" | "hr" | "hrs" => "h",
        "day" | "days" => "day",
        "week" | "weeks" => "week",
        "month" | "months" => "month",
        "year" | "years" | "yr" | "yrs" => "year",
        "decade" | "decades" => "decade",
        "century" | "centuries" => "century",
        "mph" => "mph",
        "kmh" | "kph" => "kmh",
        "dollar" | "dollars" | "usd" => "usd",
        "euro" | "euros" | "eur" => "eur",
        "ruble" | "rubles" | "rouble" | "roubles" | "rub" | "rur" => "rub",
        "gbp" | "sterling" => "gbp",
        "yen" | "jpy" => "jpy",
        "yuan" | "cny" | "rmb" => "cny",
        "byte" | "bytes" => "byte",
        "kb" | "kilobyte" | "kilobytes" => "kb",
        "mb" | "megabyte" | "megabytes" => "mb",
        "gb" | "gigabyte" | "gigabytes" => "gb",
        "tb" | "terabyte" | "terabytes" => "tb",
        "bit" | "bits" => "bit",
        "percent" | "percentage" | "percents" => "percent",
        "degree" | "degrees" => "degree",
        "watt" | "watts" => "w",
        "kw" | "kilowatt" | "kilowatts" => "kw",
        "kwh" => "kwh",
        "volt" | "volts" => "v",
        "amp" | "amps" | "ampere" | "amperes" => "a",
        "hz" | "hertz" => "hz",
        "khz" => "khz",
        "mhz" => "mhz",
        "ghz" => "ghz",
        "calorie" | "calories" | "kcal" => "kcal",
        "joule" | "joules" => "j",
        "acre" | "acres" => "acre",
        "hectare" | "hectares" => "ha",
        "км" => "km",
        "см" => "cm",
        "мм" => "mm",
        "кг" => "kg",
        "мг" => "mg",
        "мл" => "ml",
        "ккал" => "kcal",
        "кб" | "кбайт" => "kb",
        "мб" | "мбайт" => "mb",
        "гб" | "гбайт" => "gb",
        "тб" => "tb",
        "сек" => "s",
        "мин" => "min",
        "евро" => "eur",
        "день" | "дня" | "дню" | "днем" | "дне" | "дни" | "дней" | "дням" | "днями" | "днях" => {
            "day"
        }
        "год" | "года" | "году" | "годом" | "годе" | "годы" | "годов" | "лет" | "годам" | "годами" | "годах" => {
            "year"
        }
        _ => "",
    };
    if !en.is_empty() {
        return Some(en);
    }
    if after_number {
        let short = match w {
            "m" | "м" => "m",
            "g" | "г" => "g",
            "l" | "л" => "l",
            "h" | "ч" => "h",
            "s" | "с" => "s",
            "min" => "min",
            "t" | "т" => "t",
            "c" => "celsius",
            "f" => "fahrenheit",
            _ => "",
        };
        if !short.is_empty() {
            return Some(short);
        }
    }
    const FEM_A: &[&str] = &["а", "ы", "у", "е", "ой", "", "ам", "ами", "ах"];
    const SOFT: &[&str] = &["ь", "я", "ю", "ем", "е", "и", "ей", "ям", "ями", "ях"];
    const IA: &[&str] = &["я", "и", "ю", "й", "ей", "ям", "ями", "ях"];
    const RU: &[(&str, &[&str], &str)] = &[
        ("километр", NOUN_ENDINGS, "km"),
        ("сантиметр", NOUN_ENDINGS, "cm"),
        ("миллиметр", NOUN_ENDINGS, "mm"),
        ("метр", NOUN_ENDINGS, "m"),
        ("мил", &["я", "и", "ь", "ю", "ей", "ях", "ями", "ям", "е"], "mile"),
        ("фут", NOUN_ENDINGS, "ft"),
        ("дюйм", NOUN_ENDINGS, "inch"),
        ("килограмм", NOUN_ENDINGS, "kg"),
        ("миллиграмм", NOUN_ENDINGS, "mg"),
        ("грамм", NOUN_ENDINGS, "g"),
        ("фунт", NOUN_ENDINGS, "lb"),
        ("унци", IA, "oz"),
        ("тонн", FEM_A, "t"),
        ("литр", NOUN_ENDINGS, "l"),
        ("миллилитр", NOUN_ENDINGS, "ml"),
        ("галлон", NOUN_ENDINGS, "gal"),
        ("градус", NOUN_ENDINGS, "degree"),
        ("цельси", &["я", "й", "ю", "е", ""], "celsius"),
        ("фаренгейт", NOUN_ENDINGS, "fahrenheit"),
        ("кельвин", NOUN_ENDINGS, "kelvin"),
        ("секунд", FEM_A, "s"),
        ("минут", FEM_A, "min"),
        ("час", &["", "а", "у", "ом", "е", "ы", "ов", "ам", "ами", "ах"], "h"),
        ("недел", &["я", "и", "ю", "е", "ей", "ь", "ям", "ями", "ях"], "week"),
        ("месяц", &["", "а", "у", "ем", "е", "ы", "ев", "ам", "ами", "ах"], "month"),
        ("десятилети", &["е", "я", "ю", "ем", "й", "ями"], "decade"),
        ("век", &["", "а", "у", "ом", "е", "ов", "ам", "ами", "ах"], "century"),
        ("доллар", NOUN_ENDINGS, "usd"),
        ("рубл", SOFT, "rub"),
        ("юан", SOFT, "cny"),
        ("иен", FEM_A, "jpy"),
        ("байт", NOUN_ENDINGS, "byte"),
        ("килобайт", NOUN_ENDINGS, "kb"),
        ("мегабайт", NOUN_ENDINGS, "mb"),
        ("гигабайт", NOUN_ENDINGS, "gb"),
        ("терабайт", NOUN_ENDINGS, "tb"),
        ("бит", &["", "а", "ов", "ам", "ы", "ами", "ах"], "bit"),
        ("процент", NOUN_ENDINGS, "percent"),
        ("ватт", NOUN_ENDINGS, "w"),
        ("киловатт", NOUN_ENDINGS, "kw"),
        ("вольт", NOUN_ENDINGS, "v"),
        ("ампер", NOUN_ENDINGS, "a"),
        ("герц", NOUN_ENDINGS, "hz"),
        ("килокалори", IA, "kcal"),
        ("калори", IA, "kcal"),
        ("гектар", NOUN_ENDINGS, "ha"),
    ];
    RU.iter().find(|(stem, endings, _)| stem_form(w, stem, endings)).map(|(_, _, u)| *u)
}

/// Months (`m01`..`m12`), weekdays (`d1`..`d7`), seasons and parts of day. Ambiguous
/// English month names (`may`, `march`, `august`, abbreviations) count only when
/// capitalized or next to a number.
fn date_word(t: &Token, near_number: bool) -> Option<String> {
    let w = t.lower.as_str();
    let en_month = match w {
        "january" => Some(("m01", false)),
        "february" => Some(("m02", false)),
        "april" => Some(("m04", false)),
        "june" => Some(("m06", false)),
        "july" => Some(("m07", false)),
        "september" => Some(("m09", false)),
        "october" => Some(("m10", false)),
        "november" => Some(("m11", false)),
        "december" => Some(("m12", false)),
        "jan" => Some(("m01", true)),
        "feb" => Some(("m02", true)),
        "mar" | "march" => Some(("m03", true)),
        "apr" => Some(("m04", true)),
        "may" => Some(("m05", true)),
        "jun" => Some(("m06", true)),
        "jul" => Some(("m07", true)),
        "aug" | "august" => Some(("m08", true)),
        "sep" | "sept" => Some(("m09", true)),
        "oct" => Some(("m10", true)),
        "nov" => Some(("m11", true)),
        "dec" => Some(("m12", true)),
        _ => None,
    };
    if let Some((m, ambiguous)) = en_month {
        return (!ambiguous || t.is_capitalized() || near_number).then(|| m.to_string());
    }
    let simple = match w {
        "monday" | "mondays" => "d1",
        "tuesday" | "tuesdays" => "d2",
        "wednesday" | "wednesdays" => "d3",
        "thursday" | "thursdays" => "d4",
        "friday" | "fridays" => "d5",
        "saturday" | "saturdays" => "d6",
        "sunday" | "sundays" => "d7",
        "summer" | "summers" => "summer",
        "winter" | "winters" => "winter",
        "autumn" => "autumn",
        "noon" | "midday" | "полдень" | "полдня" => "noon",
        "midnight" | "полночь" => "midnight",
        _ => "",
    };
    if !simple.is_empty() {
        return Some(simple.to_string());
    }
    if near_number {
        let part = match w {
            "am" => "am",
            "pm" => "pm",
            "утра" => "am",
            "вечера" => "pm",
            _ => "",
        };
        if !part.is_empty() {
            return Some(part.to_string());
        }
    }
    const SOFT_M: &[&str] = &["ь", "я", "е", "ю", "ем"];
    const HARD_M: &[&str] = &["", "а", "е", "у", "ом"];
    const FEM: &[&str] = &["а", "у", "е", "ы", "ой", "ам", "ами", "ах"];
    const RU: &[(&str, &[&str], &str)] = &[
        ("январ", SOFT_M, "m01"),
        ("феврал", SOFT_M, "m02"),
        ("март", HARD_M, "m03"),
        ("апрел", SOFT_M, "m04"),
        ("ма", &["й", "я", "е", "ю", "ем"], "m05"),
        ("июн", SOFT_M, "m06"),
        ("июл", SOFT_M, "m07"),
        ("август", HARD_M, "m08"),
        ("сентябр", SOFT_M, "m09"),
        ("октябр", SOFT_M, "m10"),
        ("ноябр", SOFT_M, "m11"),
        ("декабр", SOFT_M, "m12"),
        ("понедельник", NOUN_ENDINGS, "d1"),
        ("вторник", NOUN_ENDINGS, "d2"),
        ("сред", &["а", "у", "е", "ы", "ам"], "d3"),
        ("четверг", NOUN_ENDINGS, "d4"),
        ("пятниц", FEM, "d5"),
        ("суббот", FEM, "d6"),
        ("воскресень", &["е", "я", "ю", "ем", "я"], "d7"),
        ("лет", &["о", "ом", "а", "у", "е"], "summer"),
        ("зим", &["а", "ой", "у", "ы", "е", "ою"], "winter"),
        ("весн", &["а", "ой", "у", "ы", "е", "ою"], "spring"),
        ("осен", &["ь", "ью", "и"], "autumn"),
    ];
    RU.iter().find(|(stem, endings, _)| stem_form(w, stem, endings)).map(|(_, _, d)| d.to_string())
}

/// Nationality and language names. Lowercase in Russian, so capitalization cannot find them.
fn lexical_entity(w: &str) -> Option<&'static str> {
    const EN: &[&str] = &[
        "english",
        "russian",
        "french",
        "german",
        "spanish",
        "italian",
        "chinese",
        "japanese",
        "korean",
        "arabic",
        "turkish",
        "portuguese",
        "polish",
        "ukrainian",
        "kazakh",
        "dutch",
        "swedish",
        "greek",
        "latin",
        "hindi",
        "hebrew",
        "american",
        "british",
        "european",
        "asian",
        "african",
        "canadian",
        "australian",
        "indian",
        "mexican",
        "brazilian",
        "georgian",
        "armenian",
        "uzbek",
        "belarusian",
        "finnish",
        "norwegian",
        "danish",
        "czech",
        "hungarian",
        "romanian",
        "bulgarian",
        "serbian",
        "persian",
    ];
    if let Some(e) = EN.iter().find(|e| **e == w) {
        return Some(e);
    }
    const RU: &[&str] = &[
        "русск",
        "английск",
        "французск",
        "немецк",
        "испанск",
        "итальянск",
        "китайск",
        "японск",
        "корейск",
        "арабск",
        "турецк",
        "португальск",
        "польск",
        "украинск",
        "казахск",
        "белорусск",
        "греческ",
        "латинск",
        "голландск",
        "нидерландск",
        "шведск",
        "норвежск",
        "финск",
        "датск",
        "чешск",
        "венгерск",
        "румынск",
        "болгарск",
        "сербск",
        "грузинск",
        "армянск",
        "азербайджанск",
        "узбекск",
        "еврейск",
        "индийск",
        "американск",
        "британск",
        "канадск",
        "австралийск",
        "европейск",
        "азиатск",
        "африканск",
        "мексиканск",
        "бразильск",
        "персидск",
        "московск",
        "петербургск",
        "сибирск",
        "кавказск",
    ];
    RU.iter().find(|stem| stem_form(w, stem, ADJ_ENDINGS)).copied()
}

pub const Q_PERSON: u8 = 1;
pub const Q_TIME: u8 = 2;
pub const Q_REASON: u8 = 4;
pub const Q_PLACE: u8 = 8;

/// Specific interrogatives (and subordinate "when"/"где"…, which name the same kind).
fn question_kinds(toks: &[Token]) -> u8 {
    let mut q = 0;
    for (i, t) in toks.iter().enumerate() {
        let next = toks.get(i + 1).map_or("", |t| t.lower.as_str());
        let next2 = toks.get(i + 2).map_or("", |t| t.lower.as_str());
        q |= match t.lower.as_str() {
            "who" | "whom" | "whose" | "кто" | "кого" | "кому" | "кем" | "чей" | "чья" | "чьё" | "чье" | "чьи" => {
                Q_PERSON
            }
            "when" | "когда" => Q_TIME,
            "what" | "which" if next == "year" => Q_TIME,
            "в" if next == "каком" && next2 == "году" => Q_TIME,
            "why" | "почему" | "зачем" | "отчего" => Q_REASON,
            "where" | "где" | "куда" | "откуда" => Q_PLACE,
            _ => 0,
        };
    }
    q
}

fn relative_time_marker(toks: &[Token]) -> Option<String> {
    const UNI: &[&str] = &[
        "today",
        "today's",
        "tonight",
        "tonight's",
        "tomorrow",
        "tomorrow's",
        "yesterday",
        "yesterday's",
        "now",
        "nowadays",
        "currently",
        "current",
        "latest",
        "recent",
        "recently",
        "ago",
        "upcoming",
        "soon",
        "presently",
        "lately",
        "сегодня",
        "завтра",
        "вчера",
        "послезавтра",
        "позавчера",
        "сейчас",
        "теперь",
        "нынче",
        "недавно",
        "скоро",
        "вскоре",
        "днями",
        "намедни",
        "сегодняшний",
    ];
    const RU_ADJ: &[&str] = &[
        "сегодняшн",
        "завтрашн",
        "вчерашн",
        "нынешн",
        "текущ",
        "актуальн",
        "последн",
        "свеж",
        "недавн",
        "предстоящ",
        "грядущ",
        "ближайш",
        "прошл",
        "следующ",
        "будущ",
    ];
    const MODIFIER_EN: &[&str] = &["this", "last", "next", "coming", "past", "previous", "these"];
    const MODIFIER_RU: &[&str] = &["этот", "этой", "этом", "эту", "эта", "это", "этих", "эти", "текущем", "текущий"];
    const TIME_NOUN_EN: &[&str] = &[
        "week",
        "weekend",
        "month",
        "year",
        "morning",
        "afternoon",
        "evening",
        "night",
        "quarter",
        "season",
        "semester",
        "decade",
        "century",
        "summer",
        "winter",
        "spring",
        "autumn",
        "fall",
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
        "days",
        "weeks",
        "months",
        "years",
        "time",
    ];
    let ru_time_noun = |w: &str| {
        stem_form(w, "недел", &["я", "и", "ю", "е", "ь"])
            || stem_form(w, "месяц", &["", "а", "е", "е"])
            || matches!(w, "год" | "году" | "года")
            || stem_form(w, "квартал", &["", "а", "е"])
            || stem_form(w, "выходн", &["ые", "ых"])
            || matches!(
                w,
                "утро"
                    | "утром"
                    | "вечер"
                    | "вечером"
                    | "ночь"
                    | "ночью"
                    | "сезон"
                    | "сезоне"
                    | "век"
                    | "веке"
            )
            || stem_form(w, "лет", &["о", "ом", "а"])
            || stem_form(w, "зим", &["а", "ой", "у"])
            || stem_form(w, "весн", &["а", "ой", "у"])
            || stem_form(w, "осен", &["ь", "ью"])
    };
    for (i, t) in toks.iter().enumerate() {
        let w = t.lower.as_str();
        if UNI.contains(&w) || RU_ADJ.iter().any(|s| stem_form(w, s, ADJ_ENDINGS)) {
            return Some(w.to_string());
        }
        let next = toks.get(i + 1).map(|t| t.lower.as_str()).unwrap_or("");
        let next2 = toks.get(i + 2).map(|t| t.lower.as_str()).unwrap_or("");
        if (MODIFIER_EN.contains(&w) && TIME_NOUN_EN.contains(&next))
            || (MODIFIER_RU.contains(&w) && ru_time_noun(next))
        {
            return Some(format!("{w} {next}"));
        }
        let numeric_next =
            toks.get(i + 1).is_some_and(|n| is_numeric_token(n) || matches!(n.lower.as_str(), "a" | "an"));
        // через 3 дня / in 3 days / через неделю
        if w == "через" && (numeric_next || ru_time_noun(next) || unit_word(next, true).is_some_and(is_time_unit))
        {
            return Some(format!("{w} {next}"));
        }
        if w == "in" && numeric_next && unit_word(next2, true).is_some_and(is_time_unit) {
            return Some(format!("{w} {next} {next2}"));
        }
        if w == "назад" && i > 0 && unit_word(&toks[i - 1].lower, true).is_some_and(is_time_unit) {
            return Some(w.to_string());
        }
        // "what time is it" / "который час" ask for the current time.
        if (w == "time" && next == "is" && next2 == "it") || (w == "который" && next == "час") {
            return Some(format!("{w} {next}"));
        }
        if (w == "right" && next == "now") || (w == "at" && next == "the" && next2 == "moment") {
            return Some(format!("{w} {next}"));
        }
        if (w == "на" && next == "данный") || (w == "в" && next == "настоящее") || (w == "на" && next == "сегодня")
        {
            return Some(format!("{w} {next}"));
        }
    }
    None
}

fn is_time_unit(u: &str) -> bool {
    matches!(u, "s" | "min" | "h" | "day" | "week" | "month" | "year" | "decade" | "century")
}

fn personal_marker(text: &str, toks: &[Token]) -> Option<String> {
    // e-mail: something@something.something
    if let Some(at) = text.find('@') {
        let (before, after) = (&text[..at], &text[at + 1..]);
        if before.chars().last().is_some_and(char::is_alphanumeric)
            && after.split_whitespace().next().is_some_and(|d| d.contains('.') && d.len() > 2)
        {
            return Some("email".into());
        }
    }
    // Long digit runs: phone, card, passport, account numbers (separators allowed).
    let mut digits = 0;
    for c in text.chars() {
        if c.is_ascii_digit() {
            digits += 1;
            if digits >= 9 {
                return Some("long_number".into());
            }
        } else if !matches!(c, ' ' | '-' | '(' | ')' | '+' | '.') {
            digits = 0;
        }
    }
    const WORDS: &[&str] = &[
        "password",
        "passwd",
        "passport",
        "ssn",
        "iban",
        "cvv",
        "cvc",
        "пароль",
        "пароля",
        "паролем",
        "паспорт",
        "паспорта",
        "снилс",
        "инн",
        "my",
        "mine",
        "our",
        "ours",
        "myself",
        "мой",
        "моя",
        "мое",
        "мои",
        "моего",
        "моей",
        "моему",
        "моим",
        "моих",
        "моем",
        "мою",
        "моими",
        "наш",
        "наша",
        "наше",
        "наши",
        "нашего",
        "нашей",
        "нашему",
        "нашим",
        "наших",
        "нашем",
        "нашу",
        "нашими",
    ];
    if let Some(t) = toks.iter().find(|t| WORDS.contains(&t.lower.as_str())) {
        return Some(t.lower.clone());
    }
    let folded = fold(text);
    const PHRASES: &[&str] = &[
        "credit card",
        "card number",
        "date of birth",
        "social security",
        "номер карты",
        "дата рождения",
        "меня зовут",
        "пин-код",
        "pin code",
        "home address",
    ];
    PHRASES.iter().find(|p| folded.contains(*p)).map(|p| p.to_string())
}

fn negation_prefix_pair(only_a: &[&str], only_b: &[&str]) -> bool {
    const PREFIXES: &[&str] = &["un", "in", "im", "ir", "il", "dis", "non", "non-", "не", "без", "бес", "анти", "anti"];
    let check = |xs: &[&str], ys: &[&str]| {
        xs.iter().any(|x| {
            PREFIXES.iter().any(|p| {
                x.strip_prefix(p).is_some_and(|rest| rest.chars().count() >= 3 && ys.iter().any(|y| same_word(rest, y)))
            })
        })
    };
    check(only_a, only_b) || check(only_b, only_a)
}

/// Opposite pairs. A trailing `*` means "prefix" (stems), otherwise the exact word.
const ANTONYMS: &[(&str, &str)] = &[
    ("max", "min"),
    ("maximum", "minimum"),
    ("maximal", "minimal"),
    ("maximize", "minimize"),
    ("larg*", "small*"),
    ("big*", "small*"),
    ("big*", "little"),
    ("high*", "low*"),
    ("long*", "short*"),
    ("fast*", "slow*"),
    ("best", "worst"),
    ("good", "bad"),
    ("better", "worse"),
    ("more", "less"),
    ("more", "fewer"),
    ("most", "least"),
    ("greater", "less"),
    ("greater", "smaller"),
    ("above", "below"),
    ("over", "under"),
    ("before", "after"),
    ("first", "last"),
    ("earliest", "latest"),
    ("oldest", "newest"),
    ("oldest", "youngest"),
    ("older", "younger"),
    ("old", "new"),
    ("old", "young"),
    ("start*", "end*"),
    ("begin*", "end*"),
    ("start*", "finish*"),
    ("begin*", "finish*"),
    ("open*", "clos*"),
    ("enabl*", "disabl*"),
    ("add*", "remov*"),
    ("add*", "subtract*"),
    ("plus", "minus"),
    ("increas*", "decreas*"),
    ("increas*", "reduc*"),
    ("ris*", "fall*"),
    ("buy*", "sell*"),
    ("bought", "sold"),
    ("import*", "export*"),
    ("upload*", "download*"),
    ("encrypt*", "decrypt*"),
    ("compress*", "decompress*"),
    ("encod*", "decod*"),
    ("push*", "pull*"),
    ("input*", "output*"),
    ("hot*", "cold*"),
    ("warm*", "cool*"),
    ("boil*", "freez*"),
    ("cheap*", "expensive*"),
    ("north*", "south*"),
    ("east*", "west*"),
    ("left", "right"),
    ("up", "down"),
    ("true", "false"),
    ("pros", "cons"),
    ("advantage*", "disadvantage*"),
    ("benefit*", "drawback*"),
    ("benefit*", "risk*"),
    ("positive*", "negative*"),
    ("win*", "los*"),
    ("accept*", "reject*"),
    ("allow*", "deny*"),
    ("allow*", "forbid*"),
    ("allow*", "prohibit*"),
    ("includ*", "exclud*"),
    ("inside", "outside"),
    ("internal*", "external*"),
    ("male", "female"),
    ("men", "women"),
    ("man", "woman"),
    ("sunrise", "sunset"),
    ("birth", "death"),
    ("born", "died"),
    ("wet", "dry"),
    ("heav*", "light*"),
    ("strong*", "weak*"),
    ("rich*", "poor*"),
    ("easy", "hard"),
    ("easi*", "hard*"),
    ("easy", "difficult"),
    ("simple", "complex"),
    ("safe*", "danger*"),
    ("multipl*", "divi*"),
    ("ascending", "descending"),
    ("upper*", "lower*"),
    ("top", "bottom"),
    ("front", "back"),
    ("forward*", "backward*"),
    ("singular", "plural"),
    ("synonym*", "antonym*"),
    ("send*", "receiv*"),
    ("sender", "recipient"),
    ("client*", "server*"),
    ("lend*", "borrow*"),
    ("parent*", "child*"),
    ("mother*", "father*"),
    ("husband*", "wife"),
    ("son*", "daughter*"),
    ("brother*", "sister*"),
    ("boy*", "girl*"),
    ("king*", "queen*"),
    ("inhal*", "exhal*"),
    ("acid*", "alkal*"),
    ("odd", "even"),
    ("vertical*", "horizontal*"),
    ("profit*", "loss*"),
    ("income", "expense*"),
    ("asset*", "liabilit*"),
    ("deposit*", "withdraw*"),
    ("arriv*", "depart*"),
    ("entr*", "exit*"),
    ("login", "logout"),
    ("connect*", "disconnect*"),
    ("install*", "uninstall*"),
    ("lock*", "unlock*"),
    ("clockwise", "counterclockwise"),
    ("clockwise", "anticlockwise"),
    ("summer", "winter"),
    ("day", "night"),
    ("максимал*", "минимал*"),
    ("максимум*", "минимум*"),
    ("больш*", "меньш*"),
    ("больш*", "маленьк*"),
    ("больш*", "мал*"),
    ("крупн*", "мелк*"),
    ("высок*", "низк*"),
    ("выше", "ниже"),
    ("длинн*", "коротк*"),
    ("дальш*", "ближ*"),
    ("далек*", "близк*"),
    ("быстр*", "медленн*"),
    ("лучш*", "худш*"),
    ("хорош*", "плох*"),
    ("дешев*", "дорог*"),
    ("горяч*", "холодн*"),
    ("тепл*", "холодн*"),
    ("кипени*", "замерзани*"),
    ("кипит", "замерзает"),
    ("плавлени*", "кипени*"),
    ("до", "после"),
    ("раньше", "позже"),
    ("перв*", "последн*"),
    ("начал*", "конц*"),
    ("начал*", "конец"),
    ("начал*", "закончил*"),
    ("начал*", "окончил*"),
    ("начина*", "заканчива*"),
    ("открыт*", "закрыт*"),
    ("открыва*", "закрыва*"),
    ("включ*", "выключ*"),
    ("включ*", "отключ*"),
    ("добав*", "удал*"),
    ("плюс", "минус"),
    ("сложени*", "вычитани*"),
    ("сложить", "вычесть"),
    ("умнож*", "дели*"),
    ("увелич*", "уменьш*"),
    ("увелич*", "сниж*"),
    ("повыш*", "пониж*"),
    ("рост*", "падени*"),
    ("покупк*", "продаж*"),
    ("купить", "продать"),
    ("покупа*", "продава*"),
    ("импорт*", "экспорт*"),
    ("загрузк*", "выгрузк*"),
    ("загрузи*", "выгрузи*"),
    ("скача*", "загрузи*"),
    ("шифрова*", "расшифрова*"),
    ("сжат*", "распаков*"),
    ("кодирова*", "декодирова*"),
    ("север*", "юг*"),
    ("восток*", "запад*"),
    ("восточн*", "западн*"),
    ("северн*", "южн*"),
    ("слева", "справа"),
    ("левый", "правый"),
    ("левая", "правая"),
    ("левое", "правое"),
    ("левой", "правой"),
    ("левую", "правую"),
    ("левом", "правом"),
    ("вверх", "вниз"),
    ("верх*", "низ*"),
    ("истин*", "ложн*"),
    ("правд*", "лож*"),
    ("плюсы", "минусы"),
    ("преимуществ*", "недостат*"),
    ("польз*", "вред*"),
    ("выигр*", "проигр*"),
    ("побед*", "поражени*"),
    ("приня*", "отклон*"),
    ("разреш*", "запре*"),
    ("включа*", "исключа*"),
    ("внутренн*", "внешн*"),
    ("мужчин*", "женщин*"),
    ("мужск*", "женск*"),
    ("рассвет*", "закат*"),
    ("рождени*", "смерт*"),
    ("родил*", "умер*"),
    ("мокр*", "сух*"),
    ("тяжел*", "легк*"),
    ("сильн*", "слаб*"),
    ("богат*", "бедн*"),
    ("легк*", "трудн*"),
    ("легк*", "сложн*"),
    ("прост*", "сложн*"),
    ("опасн*", "безопасн*"),
    ("возрастани*", "убывани*"),
    ("верхн*", "нижн*"),
    ("заглавн*", "строчн*"),
    ("прописн*", "строчн*"),
    ("вперед", "назад"),
    ("отправ*", "получ*"),
    ("отправител*", "получател*"),
    ("клиент*", "сервер*"),
    ("родител*", "дет*"),
    ("мать", "отец"),
    ("матер*", "отц*"),
    ("мам*", "пап*"),
    ("муж*", "жен*"),
    ("сын*", "доч*"),
    ("брат*", "сестр*"),
    ("мальчик*", "девоч*"),
    ("вдох*", "выдох*"),
    ("кислот*", "щелоч*"),
    ("четн*", "нечетн*"),
    ("горизонтальн*", "вертикальн*"),
    ("доход*", "расход*"),
    ("прибыл*", "убыт*"),
    ("актив*", "пассив*"),
    ("прилет*", "вылет*"),
    ("прибыти*", "отправлени*"),
    ("вход*", "выход*"),
    ("войти", "выйти"),
    ("подключ*", "отключ*"),
    ("установ*", "удал*"),
    ("днем", "ночью"),
    ("утр*", "вечер*"),
];

fn lex_match(word: &str, pat: &str) -> bool {
    match pat.strip_suffix('*') {
        Some(stem) => word.starts_with(stem),
        None => word == pat,
    }
}

fn antonym_pair(only_a: &[&str], only_b: &[&str]) -> bool {
    ANTONYMS.iter().any(|(x, y)| {
        let has = |set: &[&str], p: &str| set.iter().any(|w| lex_match(w, p));
        (has(only_a, x) && has(only_b, y)) || (has(only_a, y) && has(only_b, x))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pair(a: &str, b: &str) -> Result<(), Guard> {
        check_pair(&Features::extract(a), &Features::extract(b))
    }

    #[test]
    fn starters_sorted() {
        let mut s = STARTERS.to_vec();
        s.sort_unstable();
        s.dedup();
        assert_eq!(s, STARTERS);
    }

    #[test]
    fn paraphrases_pass() {
        assert_eq!(pair("What is the capital of France?", "Tell me the capital of France."), Ok(()));
        assert_eq!(pair("Какая столица Франции?", "Назови столицу Франции"), Ok(()));
        assert_eq!(pair("How many legs does a spider have?", "how many legs does a spider have"), Ok(()));
        assert_eq!(pair("Сколько ног у паука?", "Сколько у паука ног?"), Ok(()));
        assert_eq!(pair("Who wrote War and Peace?", "Who is the author of War and Peace?"), Ok(()));
        // A generic rewording on one side does not trip the question guard.
        assert_eq!(pair("Why did the Titanic sink?", "What caused the Titanic disaster?"), Ok(()));
    }

    #[test]
    fn each_guard_fires() {
        assert_eq!(pair("How many days are in 2023?", "How many days are in 2024?"), Err(Guard::Numbers));
        assert_eq!(pair("Name two planets", "Name three planets"), Err(Guard::Numbers));
        assert_eq!(pair("Сколько будет 2+3", "Сколько будет 2*3"), Err(Guard::Operators));
        assert_eq!(pair("Convert 5 km to meters", "Convert 5 miles to meters"), Err(Guard::Units));
        assert_eq!(pair("Weather in Moscow on Monday", "Weather in Moscow on Friday"), Err(Guard::Dates));
        assert_eq!(pair("Что было 9 мая 1945?", "Что было 9 июня 1945?"), Err(Guard::Dates));
        assert_eq!(pair("What is the capital of France?", "What is the capital of Spain?"), Err(Guard::Entities));
        assert_eq!(pair("Какая столица Ирана?", "Какая столица Ирака?"), Err(Guard::Entities));
        assert_eq!(pair("Как перевести текст на русский", "Как перевести текст на английский"), Err(Guard::Entities));
        assert_eq!(pair("Can I eat this mushroom?", "Can I not eat this mushroom?"), Err(Guard::Negation));
        assert_eq!(pair("Рецепт борща с мясом", "Рецепт борща без мяса"), Err(Guard::Negation));
        assert_eq!(pair("When did the Roman Empire fall?", "Why did the Roman Empire fall?"), Err(Guard::Question));
        assert_eq!(pair("Кто построил Кремль?", "Когда построили Кремль?"), Err(Guard::Question));
        assert_eq!(pair("Is it legal to park here?", "Is it illegal to park here?"), Err(Guard::NegationPrefix));
        assert_eq!(pair("What is the maximum speed?", "What is the minimum speed?"), Err(Guard::Antonym));
        assert_eq!(pair("Какой город больше?", "Какой город меньше?"), Err(Guard::Antonym));
        assert_eq!(pair("Convert Celsius to Fahrenheit", "Convert Fahrenheit to Celsius"), Err(Guard::Order));
        assert_eq!(pair("Курс из рублей в доллары", "Курс из долларов в рубли"), Err(Guard::Order));
        assert_eq!(pair("How to cook rice", "How to cook brown rice"), Err(Guard::Refinement));
        assert_eq!(pair("What is the capital of France?", "Какая столица Франции?"), Err(Guard::Language));
    }

    #[test]
    fn single_text_guards() {
        for t in ["What's the weather today?", "Курс доллара на сегодня", "Что было 3 дня назад", "latest iPhone price"]
        {
            assert_eq!(admissible(&Features::extract(t)), Err(Guard::RelativeTime), "{t}");
        }
        for t in ["My email is a.b@example.com", "Позвони +7 912 345-67-89", "Какой у меня пароль", "my salary"]
        {
            assert_eq!(admissible(&Features::extract(t)), Err(Guard::PersonalData), "{t}");
        }
        assert_eq!(admissible(&Features::extract("What is the capital of France?")), Ok(()));
        assert_eq!(admissible(&Features::extract("Population of Moscow in 2020")), Ok(()));
    }

    #[test]
    fn number_words_and_inflected_entities() {
        let f = Features::extract("Назови двух русских писателей из Москвы в 2-й половине XX века");
        assert_eq!(f.numbers, vec!["2", "2", "0.5"]);
        assert!(f.lexical_entities.contains(&"русск".to_string()));
        assert!(f.strong_entities.iter().any(|(e, _)| e == "москвы"));
        assert!(f.strong_entities.iter().any(|(e, _)| e == "xx"));
        assert_eq!(pair("Какое население Москвы?", "Сколько людей живет в Москве?"), Ok(()));
        // A sentence-initial content word counts as a possible name (conservative).
        assert_eq!(pair("Население Москвы", "Сколько людей живет в Москве"), Err(Guard::Entities));
        // A capitalized entity needs a capitalized counterpart (Apple vs apple).
        assert_eq!(pair("How much does Apple cost?", "how much does apple cost?"), Err(Guard::Entities));
    }
}
