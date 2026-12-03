//! Text analysis for the FTS5 column: NFKC → lowercase → ё→е → words (alphanumeric
//! runs) → Snowball stem (Russian for Cyrillic words, English for Latin words).
//!
//! SQLite's `unicode61` tokenizer does not stem and folds й→и when removing
//! diacritics, so the index stores pre-stemmed text and FTS5 only splits on spaces
//! (`remove_diacritics 0`). Queries go through the same function (TD-006).

use rust_stemmers::{Algorithm, Stemmer};
use std::collections::HashSet;
use std::sync::OnceLock;
use unicode_normalization::UnicodeNormalization;

/// Words longer than this are noise (hashes, base64) and are not indexed.
const MAX_WORD_CHARS: usize = 48;

struct Stemmers {
    ru: Stemmer,
    en: Stemmer,
}

fn stemmers() -> &'static Stemmers {
    static S: OnceLock<Stemmers> = OnceLock::new();
    S.get_or_init(|| Stemmers { ru: Stemmer::create(Algorithm::Russian), en: Stemmer::create(Algorithm::English) })
}

/// Space-separated stems of `text`.
pub fn analyze(text: &str) -> String {
    let mut out = String::with_capacity(text.len() / 2);
    for_each_term(text, |t| {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(t);
    });
    out
}

/// Distinct query terms with stop words removed (all terms if the query is only stop
/// words), at most `max_terms`.
pub fn query_terms(text: &str, max_terms: usize) -> Vec<String> {
    let mut all = Vec::new();
    let mut seen = HashSet::new();
    for_each_word(text, |w, stem| {
        if seen.insert(stem.to_string()) {
            all.push((w.to_string(), stem.to_string()));
        }
    });
    let stop = stop_words();
    let content: Vec<String> = all.iter().filter(|(w, _)| !stop.contains(w.as_str())).map(|(_, s)| s.clone()).collect();
    let mut terms = if content.is_empty() { all.into_iter().map(|(_, s)| s).collect() } else { content };
    terms.truncate(max_terms);
    terms
}

/// FTS5 MATCH expression: OR of quoted terms (quoting makes any FTS syntax inert).
pub fn fts_query(terms: &[String]) -> Option<String> {
    if terms.is_empty() {
        return None;
    }
    Some(terms.iter().map(|t| format!("\"{}\"", t.replace('"', "\"\""))).collect::<Vec<_>>().join(" OR "))
}

fn for_each_term(text: &str, mut f: impl FnMut(&str)) {
    for_each_word(text, |_, stem| f(stem));
}

/// Calls `f(normalized_word, stem)` for every word.
fn for_each_word(text: &str, mut f: impl FnMut(&str, &str)) {
    let st = stemmers();
    let mut word = String::new();
    let mut emit = |word: &mut String| {
        if word.is_empty() {
            return;
        }
        let n = word.chars().count();
        if n <= MAX_WORD_CHARS {
            let cyr = word.chars().any(is_cyrillic);
            let lat = word.chars().any(|c| c.is_ascii_alphabetic());
            let stem = if cyr && !lat {
                st.ru.stem(word).into_owned()
            } else if lat && !cyr && n > 2 {
                st.en.stem(word).into_owned()
            } else {
                word.clone()
            };
            f(word, &stem);
        }
        word.clear();
    };
    for c in text.nfkc() {
        if c.is_alphanumeric() {
            for lc in c.to_lowercase() {
                word.push(if lc == 'ё' { 'е' } else { lc });
            }
        } else if !is_combining_mark(c) {
            // Stress marks (Кари́бский) have no precomposed form after NFKC: they are
            // dropped instead of splitting the word.
            emit(&mut word);
        }
    }
    emit(&mut word);
}

/// Combining diacritical mark blocks (U+0300–036F, Cyrillic U+0483–0489, extended and
/// supplement blocks, combining marks for symbols, half marks).
fn is_combining_mark(c: char) -> bool {
    matches!(
        c,
        '\u{0300}'..='\u{036F}'
            | '\u{0483}'..='\u{0489}'
            | '\u{1AB0}'..='\u{1AFF}'
            | '\u{1DC0}'..='\u{1DFF}'
            | '\u{20D0}'..='\u{20FF}'
            | '\u{FE20}'..='\u{FE2F}'
    )
}

fn is_cyrillic(c: char) -> bool {
    matches!(c, '\u{0400}'..='\u{04FF}' | '\u{0500}'..='\u{052F}')
}

fn stop_words() -> &'static HashSet<&'static str> {
    static S: OnceLock<HashSet<&'static str>> = OnceLock::new();
    S.get_or_init(|| {
        const RU: &str = "а без более бы был была были было быть в вам вас весь во вот все всего всех вы где да даже для до \
            его ее ей ему если есть еще же за здесь и из или им их к как ко когда кто ли либо мне может мы на надо наш \
            не него нее нет ни них но ну о об однако он она они оно от очень по под при с со так также такой там те тем \
            то того тоже той только том ты у уже хотя чего чей чем что чтобы чье чья эта эти это я ли какой какая какие \
            каком сколько почему зачем чем где куда откуда";
        const EN: &str = "a about above after again against all am an and any are as at be because been before being \
            below between both but by can could did do does doing down during each few for from further had has have \
            having he her here hers herself him himself his how i if in into is it its itself just me more most my \
            myself no nor not now of off on once only or other our ours ourselves out over own same she should so some \
            such than that the their theirs them themselves then there these they this those through to too under until \
            up very was we were what when where which while who whom why will with would you your yours yourself";
        RU.split_whitespace().chain(EN.split_whitespace()).collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stems_ru_and_en() {
        assert_eq!(analyze("Кошки ловили мышей"), analyze("кошка ловит мышь"));
        // Stress marks do not split words.
        assert_eq!(analyze("Кари\u{301}бский кризис"), analyze("Карибский кризис"));
        assert_eq!(analyze("Кари\u{301}бский").split(' ').count(), 1);
        assert_eq!(analyze("running runs"), "run run");
        assert_eq!(analyze("Ёлки"), analyze("елка"));
        // й is not folded to и.
        assert_eq!(analyze("йод"), "йод");
        assert_eq!(analyze("ＡＢＣ　１２"), "abc 12");
        assert_eq!(analyze("Wi-Fi 2.4GHz"), "wi fi 2 4ghz");
        assert_eq!(analyze(&"z".repeat(100)), "");
    }

    #[test]
    fn query_terms_drop_stop_words_and_quote() {
        assert_eq!(query_terms("What is the capital of France?", 16), vec!["capit", "franc"]);
        assert_eq!(query_terms("что это", 16).len(), 2);
        let q = fts_query(&["a\"b".to_string(), "c".to_string()]).unwrap();
        assert_eq!(q, "\"a\"\"b\" OR \"c\"");
        assert!(fts_query(&[]).is_none());
    }
}
