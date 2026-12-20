//! Request parsing shared by the zero-shot classifier and the paraphrase checker: quoted
//! segments, numbered options, word spans, the answer form the user asked for.
//!
//! Hand-written (no regex): `regex-lite` classes are ASCII-only and the requests are
//! Russian, Kazakh and English.

/// Language of the answer words (`да`/`yes`/`иә`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lang {
    Ru,
    Kk,
    En,
}

/// Kazakh-only letters mark Kazakh; other Cyrillic is Russian; everything else English.
pub fn lang_of(s: &str) -> Lang {
    let (mut cyr, mut lat, mut kk) = (0usize, 0usize, 0usize);
    for c in s.chars() {
        match c {
            'ә' | 'ғ' | 'қ' | 'ң' | 'ө' | 'ұ' | 'ү' | 'һ' | 'і' | 'Ә' | 'Ғ' | 'Қ' | 'Ң' | 'Ө' | 'Ұ' | 'Ү' | 'Һ'
            | 'І' => {
                kk += 1;
                cyr += 1
            }
            'а'..='я' | 'А'..='Я' | 'ё' | 'Ё' => cyr += 1,
            'a'..='z' | 'A'..='Z' => lat += 1,
            _ => {}
        }
    }
    if kk > 0 && cyr >= lat {
        Lang::Kk
    } else if cyr > lat {
        Lang::Ru
    } else {
        Lang::En
    }
}

/// A word: a maximal run of alphanumeric characters (`-` and `'` inside a word kept, so
/// `из-за`, `don't` stay one word).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Word<'a> {
    pub text: &'a str,
    pub start: usize,
    /// First word of a sentence (capitalization says nothing about names there).
    pub initial: bool,
}

pub fn words(s: &str) -> Vec<Word<'_>> {
    let mut out = Vec::new();
    let mut start: Option<usize> = None;
    let mut sentence_start = true;
    let chars: Vec<(usize, char)> = s.char_indices().collect();
    for (k, &(i, c)) in chars.iter().enumerate() {
        let joiner = (c == '-' || c == '\'' || c == '’')
            && start.is_some()
            && chars.get(k + 1).is_some_and(|&(_, n)| n.is_alphanumeric());
        if c.is_alphanumeric() || joiner {
            if start.is_none() {
                start = Some(i);
            }
            continue;
        }
        if let Some(st) = start.take() {
            out.push(Word { text: &s[st..i], start: st, initial: sentence_start });
            sentence_start = false;
        }
        if matches!(c, '.' | '!' | '?' | '\n' | '…') {
            sentence_start = true;
        }
    }
    if let Some(st) = start {
        out.push(Word { text: &s[st..], start: st, initial: sentence_start });
    }
    out
}

/// Text inside paired quotes: «…», “…”, „…“, "…". Inner text trimmed, empty skipped.
pub fn quoted(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut it = s.char_indices();
    while let Some((i, c)) = it.next() {
        let closers: &[char] = match c {
            '«' => &['»'],
            '“' => &['”'],
            '„' => &['“', '”'],
            '"' => &['"'],
            _ => continue,
        };
        let body = i + c.len_utf8();
        if let Some(end) = s[body..].find(closers) {
            let inner = s[body..body + end].trim();
            if !inner.is_empty() {
                out.push(inner);
            }
            let close_len = s[body + end..].chars().next().map_or(1, char::len_utf8);
            let resume = body + end + close_len;
            // Skip the iterator past the closing quote.
            while it.clone().next().is_some_and(|(j, _)| j < resume) {
                it.next();
            }
        }
    }
    out
}

/// Numbered options, one per line: `1) …`, `1. …`, `(1) …`, `A) …`. Returns
/// `(marker, text)` pairs when the markers run 1, 2, 3… (or A, B, C…) without gaps.
pub fn numbered(s: &str) -> Vec<(String, &str)> {
    let mut out: Vec<(String, &str)> = Vec::new();
    for line in s.lines() {
        let t = line.trim_start();
        let t2 = t.strip_prefix('(').unwrap_or(t);
        let mut chars = t2.char_indices();
        let Some((_, first)) = chars.next() else { continue };
        let (marker, rest_at) = if first.is_ascii_digit() {
            let end = t2.find(|c: char| !c.is_ascii_digit()).unwrap_or(t2.len());
            (t2[..end].to_string(), end)
        } else if first.is_ascii_alphabetic() || matches!(first, 'А'..='Е' | 'а'..='е') {
            (first.to_string(), first.len_utf8())
        } else {
            continue;
        };
        let rest = &t2[rest_at..];
        let Some(body) = rest.strip_prefix(')').or_else(|| rest.strip_prefix('.')) else { continue };
        if !body.starts_with(char::is_whitespace) {
            continue;
        }
        let body = body.trim();
        if body.is_empty() {
            continue;
        }
        out.push((marker, body));
    }
    // Keep only a gapless run from the first marker.
    let expected = |k: usize, m: &str| -> bool {
        if let Ok(n) = m.parse::<usize>() {
            return n == k + 1;
        }
        let c = m.chars().next().unwrap_or(' ').to_lowercase().next().unwrap_or(' ');
        let latin = (b'a' + k as u8) as char;
        let cyr = ['а', 'б', 'в', 'г', 'д', 'е'].get(k).copied().unwrap_or(' ');
        c == latin || c == cyr
    };
    if out.iter().enumerate().all(|(k, (m, _))| expected(k, m)) { out } else { Vec::new() }
}

/// The part of the request before its first numbered option (the instruction).
pub fn before_options(s: &str) -> &str {
    for (i, _) in s.match_indices('\n') {
        let rest = &s[i + 1..];
        if !numbered(rest.lines().next().unwrap_or("")).is_empty() {
            return &s[..i];
        }
    }
    s
}

/// Lower-cased text contains any of the phrases.
pub fn has_any(lower: &str, phrases: &[&str]) -> bool {
    phrases.iter().any(|p| lower.contains(p))
}

/// The user wants a reasoned answer: a model writes it.
pub fn asks_explanation(lower: &str) -> bool {
    has_any(
        lower,
        &[
            "объясни",
            "поясни",
            "почему",
            "обоснуй",
            "explain",
            "why",
            "justify",
            "reasoning",
            "түсіндір",
            "неліктен",
            "себебі",
        ],
    )
}

/// The user limits the answer to the bare value ("ответь одним словом", "answer yes or no",
/// "only the number").
pub fn asks_bare(lower: &str) -> bool {
    has_any(
        lower,
        &[
            "одним слов",
            "одно слово",
            "только",
            "ответь «да» или «нет»",
            "ответь да или нет",
            "ответь \"да\" или \"нет\"",
            "one word",
            "single word",
            "only",
            "answer yes or no",
            "answer with yes or no",
            "answer \"yes\" or \"no\"",
            "бір сөзбен",
            "тек",
            "иә немесе жоқ",
        ],
    )
}

/// Same word up to an inflected ending: equal, or a shared prefix of ≥ 4 characters that
/// leaves at most 2 characters of the longer word (`Ивана`/`Иван`, `пятницу`/`пятница`).
pub fn stem_eq(a: &str, b: &str) -> bool {
    let a: Vec<char> = a.chars().flat_map(char::to_lowercase).collect();
    let b: Vec<char> = b.chars().flat_map(char::to_lowercase).collect();
    if a == b {
        return true;
    }
    let common = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
    common >= 4 && common + 2 >= a.len().max(b.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn languages() {
        assert_eq!(lang_of("Это спам?"), Lang::Ru);
        assert_eq!(lang_of("Бұл хат спам ба?"), Lang::Kk);
        assert_eq!(lang_of("Is this spam?"), Lang::En);
    }

    #[test]
    fn words_and_sentence_starts() {
        let w = words("Из-за дождя Анна осталась дома. Она don't знала");
        let t: Vec<&str> = w.iter().map(|w| w.text).collect();
        assert_eq!(t, ["Из-за", "дождя", "Анна", "осталась", "дома", "Она", "don't", "знала"]);
        assert!(w[0].initial && !w[2].initial && w[5].initial);
    }

    #[test]
    fn quotes_of_all_kinds() {
        assert_eq!(quoted("Отзыв: «Всё сломалось» и \"второй\" и “third”"), ["Всё сломалось", "второй", "third"]);
        assert!(quoted("no quotes").is_empty());
        assert_eq!(quoted("«незакрытая"), Vec::<&str>::new());
    }

    #[test]
    fn numbered_lines() {
        let s = "Pick one:\n1) Cats purr.\n2) Dogs bark.\n";
        assert_eq!(numbered(s), [("1".to_string(), "Cats purr."), ("2".to_string(), "Dogs bark.")]);
        assert_eq!(numbered("(1) a\n(2) b").len(), 2);
        assert_eq!(numbered("A. first\nB. second").len(), 2);
        // A gap is not an option list.
        assert!(numbered("1) a\n3) b").is_empty());
        assert_eq!(before_options(s), "Pick one:");
    }

    #[test]
    fn stems() {
        assert!(stem_eq("Ивана", "Иван"));
        assert!(stem_eq("пятницу", "пятница"));
        assert!(stem_eq("Tickets", "ticket"));
        assert!(!stem_eq("Leo", "Leon"));
        assert!(!stem_eq("Australia", "Austria"));
    }
}
