//! Text utilities shared by the semantic-cache guards, the lexical embedder and memory
//! compression: a small RU/EN tokenizer that keeps case, numbers, dates and sentence starts,
//! inflection-tolerant word comparison and a crude stemmer.
//!
//! Nothing here is a linguistic model. Every rule errs on the side of *distinguishing*
//! texts (a guard that sees a difference refuses a cache hit), never on merging them.

use unicode_normalization::UnicodeNormalization;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TokKind {
    /// Letters only (may contain inner `'` or `-`).
    Word,
    /// A number: digits with optional decimal/thousands separators.
    Number,
    /// `12.05.2024`, `2024-05-01`, `12/05/2024`.
    Date,
    /// `10:30`, `10:30:15`.
    Time,
    /// Letters and digits mixed: `GPT-4`, `2nd`, `5km`, `x86`.
    Mixed,
}

#[derive(Debug, Clone)]
pub(crate) struct Token {
    /// Original case (after NFKC and apostrophe normalization).
    pub text: String,
    /// Lowercase, `ё` → `е`.
    pub lower: String,
    pub kind: TokKind,
    /// First token of a sentence (capitalization says nothing about it being a name).
    pub sentence_start: bool,
}

impl Token {
    pub fn is_capitalized(&self) -> bool {
        self.text.chars().next().is_some_and(char::is_uppercase)
    }

    /// Two or more letters, all uppercase (acronyms, roman numerals).
    pub fn is_all_caps(&self) -> bool {
        let mut letters = 0;
        for c in self.text.chars().filter(|c| c.is_alphabetic()) {
            if !c.is_uppercase() {
                return false;
            }
            letters += 1;
        }
        letters >= 2
    }
}

/// Lowercase and fold `ё` → `е`.
pub(crate) fn fold(s: &str) -> String {
    s.chars().flat_map(char::to_lowercase).map(|c| if c == 'ё' { 'е' } else { c }).collect()
}

pub(crate) fn is_cyrillic(c: char) -> bool {
    ('\u{0400}'..='\u{04FF}').contains(&c)
}

fn is_space_like(c: char) -> bool {
    c == ' ' || c == '\u{00A0}' || c == '\u{202F}' || c == '\u{2009}'
}

/// Math operators that change an answer (`2+3` vs `2*3`).
pub(crate) const OPERATORS: &[char] = &['+', '-', '*', '/', '^', '=', '<', '>', '×', '÷', '√', '%', '≤', '≥', '→'];

/// Tokenized text plus the operator sequence (operators outside words/numbers).
#[derive(Debug, Clone, Default)]
pub(crate) struct Tokenized {
    pub tokens: Vec<Token>,
    pub ops: Vec<char>,
}

/// Tokenize after NFKC. See [`TokKind`] for what a token can be.
pub(crate) fn tokenize(text: &str) -> Tokenized {
    let norm: String =
        text.nfkc().map(|c| if matches!(c, '’' | '‘' | '`' | 'ʼ') { '\'' } else { c }).collect::<String>();
    let chars: Vec<char> = norm.chars().collect();
    let mut out = Tokenized::default();
    let mut sentence_start = true;
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_alphanumeric() {
            let start = i;
            let mut j = i + 1;
            while j < chars.len() {
                let cj = chars[j];
                if cj.is_alphanumeric() {
                    j += 1;
                    continue;
                }
                let prev = chars[j - 1];
                let next = chars.get(j + 1).copied();
                let joins = match (cj, next) {
                    // don't, France's, Нью-Йорк, GPT-4, 2-й, 2024-05-01
                    ('\'', Some(n)) => prev.is_alphabetic() && n.is_alphabetic(),
                    ('-', Some(n)) => n.is_alphanumeric() && prev.is_alphanumeric(),
                    // 3.14, 1,000, 12.05.2024, 10:30, 12/05/2024
                    ('.' | ',' | ':' | '/', Some(n)) => prev.is_ascii_digit() && n.is_ascii_digit(),
                    _ => false,
                };
                // 1 000 000 (space as thousands separator): a 3-digit group follows.
                let first_group = chars[start..j].iter().take_while(|c| c.is_ascii_digit()).count();
                let thousands = is_space_like(cj)
                    && prev.is_ascii_digit()
                    && first_group <= 3
                    && chars[start..j].iter().all(|c| c.is_ascii_digit() || is_space_like(*c))
                    && chars.get(j + 1..j + 4).is_some_and(|g| g.iter().all(char::is_ascii_digit))
                    && !chars.get(j + 4).is_some_and(char::is_ascii_digit);
                if joins || thousands {
                    j += 1;
                } else {
                    break;
                }
            }
            let raw: String = chars[start..j].iter().filter(|c| !is_space_like(**c)).collect();
            push_token(&mut out, raw, sentence_start);
            sentence_start = false;
            i = j;
            continue;
        }
        if matches!(c, '.' | '!' | '?' | ';' | ':' | '\n' | '…') {
            sentence_start = true;
        } else if c == '-' && chars.get(i + 1) == Some(&'>') {
            out.ops.push('→');
            i += 2;
            continue;
        } else if OPERATORS.contains(&c) {
            // A dash between words with spaces ("Москва - столица") is punctuation, not minus;
            // only count it as an operator next to a digit.
            let digit_at = |k: usize| chars.get(k).is_some_and(char::is_ascii_digit);
            let space_at = |k: usize| chars.get(k).is_some_and(|c| is_space_like(*c));
            let near_digit = digit_at(i.wrapping_sub(1))
                || digit_at(i + 1)
                || (digit_at(i.wrapping_sub(2)) && space_at(i.wrapping_sub(1)))
                || (digit_at(i + 2) && space_at(i + 1));
            if c != '-' || near_digit {
                out.ops.push(c);
            }
        }
        i += 1;
    }
    out
}

fn push_token(out: &mut Tokenized, raw: String, sentence_start: bool) {
    let has_digit = raw.chars().any(|c| c.is_ascii_digit());
    let has_alpha = raw.chars().any(char::is_alphabetic);
    let kind = if has_alpha && has_digit {
        TokKind::Mixed
    } else if has_alpha {
        TokKind::Word
    } else if raw.contains(':') {
        TokKind::Time
    } else {
        let seps: Vec<char> = raw.chars().filter(|c| matches!(c, '.' | '/' | '-')).collect();
        if seps.len() == 2 && seps[0] == seps[1] {
            TokKind::Date
        } else if seps.len() == 1 && seps[0] == '-' {
            // `3-5`: a range or a subtraction → two numbers and an operator.
            let (a, b) = raw.split_once('-').unwrap_or((&raw, ""));
            for part in [a, b] {
                out.tokens.push(Token {
                    text: part.to_string(),
                    lower: part.to_string(),
                    kind: TokKind::Number,
                    sentence_start: false,
                });
            }
            out.ops.push('-');
            return;
        } else {
            TokKind::Number
        }
    };
    let lower = fold(&raw);
    out.tokens.push(Token { text: raw, lower, kind, sentence_start });
}

/// Canonical form of a number token: thousands separators removed, decimal comma → point,
/// leading zeros and trailing fractional zeros dropped. `"1,000"` → `"1000"`,
/// `"3,50"` → `"3.5"`, `"007"` → `"7"`.
pub(crate) fn canon_number(raw: &str) -> String {
    let s: String = raw.chars().filter(|c| c.is_ascii_digit() || matches!(c, '.' | ',')).collect();
    let commas = s.matches(',').count();
    let dots = s.matches('.').count();
    let three_after = |sep: char| s.rsplit(sep).next().is_some_and(|g| g.len() == 3);
    let mut t = if commas > 0 && dots > 0 {
        // 1,234.5 (EN) or 1.234,5 (RU/DE): the last separator is the decimal one.
        if s.rfind('.') > s.rfind(',') { s.replace(',', "") } else { s.replace('.', "").replace(',', ".") }
    } else if commas > 1 || (commas == 1 && three_after(',')) {
        s.replace(',', "")
    } else if commas == 1 {
        s.replace(',', ".")
    } else if dots > 1 {
        s.replace('.', "")
    } else {
        s
    };
    if let Some((int, frac)) = t.split_once('.') {
        let frac = frac.trim_end_matches('0');
        let int = int.trim_start_matches('0');
        let int = if int.is_empty() { "0" } else { int };
        t = if frac.is_empty() { int.to_string() } else { format!("{int}.{frac}") };
    } else {
        let int = t.trim_start_matches('0');
        t = if int.is_empty() { "0".to_string() } else { int.to_string() };
    }
    t
}

/// Russian noun/adjective endings used for inflection-tolerant comparison.
pub(crate) const RU_ENDINGS: &[&str] = &[
    "", "а", "я", "ы", "и", "у", "ю", "е", "о", "ь", "й", "ой", "ей", "ом", "ем", "ам", "ям", "ах", "ях", "ами", "ями",
    "ов", "ев", "ий", "ый", "ая", "яя", "ое", "ее", "ые", "ие", "ого", "его", "ому", "ему", "ым", "им", "ую", "юю",
    "ых", "их", "ыми", "ими", "ью", "ия", "ии", "ию", "ией",
];

/// Adjective endings (for stem + ending lexicon entries).
pub(crate) const ADJ_ENDINGS: &[&str] = &[
    "ый", "ий", "ой", "ая", "яя", "ое", "ее", "ые", "ие", "ого", "его", "ому", "ему", "ым", "им", "ом", "ем", "ую",
    "юю", "ых", "их", "ыми", "ими", "ья", "ье", "ьи", "ьего", "ьей", "ьему", "ьим", "ьем", "ью", "ьих",
];

/// Noun endings (for stem + ending lexicon entries).
pub(crate) const NOUN_ENDINGS: &[&str] = &[
    "", "а", "я", "ы", "и", "у", "ю", "е", "ь", "ом", "ем", "ой", "ей", "ов", "ев", "ам", "ям", "ами", "ями", "ах",
    "ях",
];

/// `word` = `stem` + one of `endings`.
pub(crate) fn stem_form(word: &str, stem: &str, endings: &[&str]) -> bool {
    word.strip_prefix(stem).is_some_and(|rest| endings.contains(&rest))
}

fn common_prefix_chars(a: &str, b: &str) -> usize {
    a.chars().zip(b.chars()).take_while(|(x, y)| x == y).count()
}

fn char_suffix(s: &str, skip: usize) -> &str {
    s.char_indices().nth(skip).map(|(i, _)| &s[i..]).unwrap_or("")
}

/// Same word up to inflection (both arguments already folded with [`fold`]).
/// - Cyrillic: a common prefix of ≥ 3 letters and both remainders are known endings
///   (`москва`/`москве` match; `иран`/`ирак`, `австрия`/`австралия` do not).
/// - Latin: equal after dropping a possessive `'s` and a plural `s`/`es`.
pub(crate) fn same_word(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    let cyr = a.chars().any(is_cyrillic) && b.chars().any(is_cyrillic);
    if cyr {
        let p = common_prefix_chars(a, b);
        if p < 3 {
            return false;
        }
        return RU_ENDINGS.contains(&char_suffix(a, p)) && RU_ENDINGS.contains(&char_suffix(b, p));
    }
    let strip = |s: &str| -> String {
        let s = s.strip_suffix("'s").or_else(|| s.strip_suffix('\'')).unwrap_or(s);
        s.to_string()
    };
    let (a, b) = (strip(a), strip(b));
    if a == b {
        return true;
    }
    let (short, long) = if a.len() <= b.len() { (&a, &b) } else { (&b, &a) };
    short.len() >= 3 && (long.strip_prefix(short.as_str()).is_some_and(|r| r == "s" || r == "es"))
}

/// Crude stem for content comparison: Cyrillic words lose the longest known ending
/// (keeping ≥ 3 letters); Latin words lose `'s`, `ing`, `ed`, `es`, `s` (keeping ≥ 3).
pub(crate) fn crude_stem(word: &str) -> String {
    let n = word.chars().count();
    if word.chars().any(is_cyrillic) {
        let mut best = word;
        for e in RU_ENDINGS.iter().filter(|e| !e.is_empty()) {
            if let Some(s) = word.strip_suffix(e)
                && s.chars().count() >= 3
                && s.len() < best.len()
            {
                best = s;
            }
        }
        return best.to_string();
    }
    let w = word.strip_suffix("'s").unwrap_or(word);
    for suf in ["ing", "ed", "es", "s"] {
        if let Some(s) = w.strip_suffix(suf)
            && s.len() >= 3
            && n > 3
        {
            return s.to_string();
        }
    }
    w.to_string()
}

/// Function words (RU+EN) ignored when comparing content: articles, prepositions,
/// pronouns, auxiliaries, question words, polite fillers and request verbs.
pub(crate) fn is_stopword(w: &str) -> bool {
    STOPWORDS.binary_search(&w).is_ok()
}

// Sorted (checked by a test) for binary search.
const STOPWORDS: &[&str] = &[
    "a",
    "about",
    "actually",
    "again",
    "all",
    "also",
    "am",
    "an",
    "and",
    "any",
    "anyone",
    "are",
    "as",
    "at",
    "be",
    "been",
    "being",
    "brief",
    "briefly",
    "but",
    "by",
    "can",
    "could",
    "define",
    "describe",
    "detail",
    "detailed",
    "did",
    "do",
    "does",
    "doing",
    "each",
    "exactly",
    "explain",
    "for",
    "from",
    "get",
    "give",
    "hello",
    "help",
    "here",
    "hey",
    "hi",
    "how",
    "how's",
    "i",
    "i'd",
    "i'm",
    "if",
    "in",
    "into",
    "is",
    "it",
    "it's",
    "its",
    "just",
    "kind",
    "kindly",
    "know",
    "let",
    "let's",
    "like",
    "list",
    "me",
    "mean",
    "much",
    "of",
    "ok",
    "okay",
    "on",
    "or",
    "please",
    "quick",
    "quickly",
    "really",
    "say",
    "shall",
    "short",
    "should",
    "show",
    "simple",
    "simply",
    "so",
    "some",
    "tell",
    "that",
    "that's",
    "the",
    "there",
    "there's",
    "these",
    "this",
    "those",
    "to",
    "us",
    "want",
    "was",
    "we",
    "were",
    "what",
    "what's",
    "whats",
    "when",
    "where",
    "which",
    "who",
    "who's",
    "whom",
    "whose",
    "why",
    "will",
    "with",
    "would",
    "write",
    "you",
    "your",
    "а",
    "без",
    "бы",
    "был",
    "была",
    "были",
    "было",
    "быть",
    "в",
    "вкратце",
    "во",
    "вообще",
    "вот",
    "вы",
    "где",
    "да",
    "дай",
    "дайте",
    "для",
    "до",
    "его",
    "ее",
    "если",
    "есть",
    "же",
    "за",
    "зачем",
    "здравствуйте",
    "и",
    "из",
    "или",
    "им",
    "их",
    "к",
    "кажется",
    "как",
    "какая",
    "какие",
    "каким",
    "каков",
    "какова",
    "каково",
    "каковы",
    "какого",
    "какое",
    "какой",
    "какую",
    "когда",
    "кратко",
    "кто",
    "ли",
    "либо",
    "мне",
    "можете",
    "можешь",
    "можно",
    "мы",
    "на",
    "надо",
    "напиши",
    "напишите",
    "ну",
    "нужно",
    "о",
    "об",
    "объясни",
    "объясните",
    "опиши",
    "опишите",
    "от",
    "по",
    "подробно",
    "подскажи",
    "подскажите",
    "пожалуйста",
    "покажи",
    "почему",
    "при",
    "привет",
    "про",
    "просто",
    "расскажи",
    "расскажите",
    "с",
    "сейчас",
    "скажи",
    "скажите",
    "со",
    "так",
    "такое",
    "там",
    "то",
    "только",
    "ты",
    "у",
    "хочу",
    "что",
    "чтобы",
    "это",
    "этого",
    "этой",
    "этом",
    "этот",
    "эту",
    "я",
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stopwords_sorted() {
        let mut s = STOPWORDS.to_vec();
        s.sort_unstable();
        s.dedup();
        assert_eq!(s, STOPWORDS);
    }

    #[test]
    fn tokenizer_keeps_numbers_dates_and_sentence_starts() {
        let t = tokenize("Сколько стоит 1 000 000 руб.? В 2024-05-01 в 10:30, ок. GPT-4 и 3,5 и 3-5.");
        let kinds: Vec<(String, TokKind, bool)> =
            t.tokens.iter().map(|t| (t.text.clone(), t.kind, t.sentence_start)).collect();
        assert_eq!(kinds[0], ("Сколько".into(), TokKind::Word, true));
        assert_eq!(kinds[2], ("1000000".into(), TokKind::Number, false));
        assert_eq!(kinds[4], ("В".into(), TokKind::Word, true));
        assert!(kinds.contains(&("2024-05-01".into(), TokKind::Date, false)));
        assert!(kinds.contains(&("10:30".into(), TokKind::Time, false)));
        assert!(kinds.contains(&("GPT-4".into(), TokKind::Mixed, true)));
        assert!(kinds.contains(&("3,5".into(), TokKind::Number, false)));
        assert_eq!(t.ops, vec!['-']);
        let t = tokenize("Москва - столица, 5 - 3 = 2, don’t");
        assert_eq!(t.ops, vec!['-', '=']);
        assert_eq!(t.tokens.last().unwrap().lower, "don't");
    }

    #[test]
    fn numbers_canonicalize() {
        assert_eq!(canon_number("1,000"), "1000");
        assert_eq!(canon_number("3,50"), "3.5");
        assert_eq!(canon_number("007"), "7");
        assert_eq!(canon_number("1.234,5"), "1234.5");
        assert_eq!(canon_number("1,234.50"), "1234.5");
        assert_eq!(canon_number("0.0"), "0");
    }

    #[test]
    fn inflection_tolerant_matching() {
        assert!(same_word("москва", "москве"));
        assert!(same_word("франция", "франции"));
        assert!(!same_word("иран", "ирак"));
        assert!(!same_word("австрия", "австралия"));
        assert!(!same_word("мария", "марина"));
        assert!(same_word("france's", "france"));
        assert!(same_word("apples", "apple"));
        assert!(!same_word("paris", "parisian"));
        assert_eq!(crude_stem("столицы"), "столиц");
        assert_eq!(crude_stem("capitals"), "capital");
    }
}
