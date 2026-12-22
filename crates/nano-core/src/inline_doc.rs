//! Inline documents: a user message that carries a pasted document and a short question
//! about it — `"<document>\n\n<question>"` (the usual order) or `"<question>\n\n<document>"`.
//!
//! The split is purely structural (blank-line blocks, lengths, a question cue); it never
//! looks at what the document is about. A message that does not split cleanly is not an
//! inline document, and callers keep their whole-text behaviour.

/// An inline document and the question asked about it (both trimmed slices of the text).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InlineDocument<'a> {
    pub document: &'a str,
    pub question: &'a str,
    /// The question came before the document.
    pub question_first: bool,
}

/// `Citation::document_id` of passages taken from an inline document.
pub const INLINE_DOCUMENT_ID: &str = "inline";

/// Shorter documents are not worth splitting: the whole text is cheap anyway.
pub const MIN_DOCUMENT_CHARS: usize = 600;
/// A longer "question" block is part of the document (or a second document).
const MAX_QUESTION_CHARS: usize = 600;
/// The document must dominate the message.
const MIN_DOC_TO_QUESTION: usize = 3;

/// First words that make a sentence a question or a request about the text (RU/EN/KK).
#[rustfmt::skip]
const CUE_WORDS: &[&str] = &[
    // en
    "what", "when", "where", "who", "whom", "whose", "which", "why", "how", "is", "are", "does", "do", "did", "can",
    "answer", "find", "name", "tell", "according", "question",
    // ru
    "что", "чем", "чего", "когда", "где", "куда", "откуда", "кто", "кого", "кому", "какой", "какая", "какое", "какие",
    "каков", "какова", "каково", "каковы", "каким", "какую", "каких", "почему", "зачем", "как", "сколько", "ответь",
    "ответьте", "найди", "найдите", "перечисли", "перечислите", "назови", "назовите", "скажи", "скажите", "вопрос",
    "можно", "нужно", "верно", "правда",
    // kk
    "қанша", "қашан", "қайда", "қандай", "кім", "неше", "неге", "қалай", "жауап", "сұрақ", "атаңыз",
];

fn has_cue(block: &str) -> bool {
    if block.contains('?') {
        return true;
    }
    let lower = block.to_lowercase();
    lower.split(['\n', '.', '!', ':', ';']).any(|sentence| {
        let first = sentence.split(|c: char| !c.is_alphanumeric()).find(|w| !w.is_empty()).unwrap_or("");
        CUE_WORDS.contains(&first)
    })
}

/// Stems of requests about the whole text (summaries, translations, rewrites, lists of
/// everything): a few relevant passages cannot answer them.
#[rustfmt::skip]
const WHOLE_TEXT_STEMS: &[&str] = &[
    "summar", "summaris", "overview", "translat", "rewrite", "rephrase", "paraphras", "proofread", "all the", "every",
    "each", "main idea", "key point", "outline", "резюм", "суммир", "перескаж", "пересказ", "кратко излож",
    "краткое содерж", "изложи", "основн", "главн", "перевед", "перевод", "перепиш", "перефраз", "исправ", "все ",
    "всех", "каждый", "каждого", "каждой", "весь", "целиком", "конспект", "тезис", "қорыт", "аудар", "барлық",
    "түйін", "мазмұн", "evaluat", "review", "assess", "critique", "feedback", "improve", "mistake", "error", "typo",
    "grammar", "check", "оцени", "оценк", "отзыв", "рецензи", "улучш", "ошибк", "опечат", "провер", "критик",
    "бағала", "тексер", "қате",
];

/// The request is about the whole text (see [`WHOLE_TEXT_STEMS`]).
pub fn is_whole_text_request(question: &str) -> bool {
    let lower = question.to_lowercase();
    WHOLE_TEXT_STEMS.iter().any(|s| {
        lower.match_indices(s).any(|(i, _)| lower[..i].chars().next_back().is_none_or(|c| !c.is_alphanumeric()))
    })
}

/// Byte ranges `(end_of_previous_block, start_of_next_block)` of the blank-line separators.
fn separators(text: &str) -> Vec<(usize, usize)> {
    let b = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'\n' {
            // a blank line: '\n', optional spaces/tabs/'\r', '\n'
            let mut j = i + 1;
            while j < b.len() && matches!(b[j], b' ' | b'\t' | b'\r') {
                j += 1;
            }
            if j < b.len() && b[j] == b'\n' {
                let mut k = j + 1;
                while k < b.len() && matches!(b[k], b'\n' | b' ' | b'\t' | b'\r') {
                    k += 1;
                }
                out.push((i, k));
                i = k;
                continue;
            }
        }
        i += 1;
    }
    out
}

fn accept<'a>(document: &'a str, question: &'a str, question_first: bool) -> Option<InlineDocument<'a>> {
    let (document, question) = (document.trim(), question.trim());
    let (d, q) = (document.chars().count(), question.chars().count());
    (q > 0
        && q <= MAX_QUESTION_CHARS
        && d >= MIN_DOCUMENT_CHARS
        && d >= MIN_DOC_TO_QUESTION * q
        && has_cue(question)
        && !is_whole_text_request(question))
    .then_some(InlineDocument { document, question, question_first })
}

/// Split `text` into an inline document and the question about it, if it is one.
pub fn split_inline_document(text: &str) -> Option<InlineDocument<'_>> {
    let seps = separators(text);
    let &(last_end, last_start) = seps.last()?;
    accept(&text[..last_end], &text[last_start..], false).or_else(|| {
        let &(first_end, first_start) = seps.first()?;
        accept(&text[first_start..], &text[..first_end], true)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn doc(paragraphs: usize) -> String {
        (0..paragraphs)
            .map(|i| format!("Paragraph {i}. The warehouse in district {i} ships parcels every weekday morning and keeps a log of every delivery for audit purposes."))
            .collect::<Vec<_>>()
            .join("\n\n")
    }

    #[test]
    fn document_then_question() {
        let text = format!("{}\n\nAccording to the note, when does the warehouse ship parcels?", doc(6));
        let d = split_inline_document(&text).expect("split");
        assert!(!d.question_first);
        assert_eq!(d.question, "According to the note, when does the warehouse ship parcels?");
        assert!(d.document.starts_with("Paragraph 0.") && d.document.ends_with("audit purposes."));
    }

    #[test]
    fn question_then_document_and_cyrillic_cue() {
        let text = format!("Скажи кратко, сколько складов упомянуто в тексте\n \n{}", doc(6));
        let d = split_inline_document(&text).expect("split");
        assert!(d.question_first);
        assert!(d.question.starts_with("Скажи кратко"));
    }

    #[test]
    fn not_an_inline_document() {
        // Short text, no blank line, no question cue, or a question block that is too long.
        assert!(split_inline_document("What is 2 + 2?").is_none());
        assert!(split_inline_document(&doc(6).replace("\n\n", " ")).is_none());
        assert!(split_inline_document(&format!("{}\n\nThanks for reading.", doc(6))).is_none());
        let long_q = format!("{}?", "why ".repeat(200));
        assert!(split_inline_document(&format!("{}\n\n{long_q}", doc(6))).is_none());
        // A short "document" is not worth splitting.
        assert!(split_inline_document(&format!("{}\n\nWhen does it ship?", doc(1))).is_none());
    }

    #[test]
    fn whole_text_requests_are_not_split() {
        for q in [
            "Summarize the text above in three sentences.",
            "Перескажи этот документ кратко?",
            "Какие основные мысли в тексте?",
            "Translate the document into Russian, please?",
            "List all the dates mentioned in the note?",
        ] {
            assert!(split_inline_document(&format!("{}\n\n{q}", doc(6))).is_none(), "{q}");
        }
        // A word that only contains a stem is not one.
        assert!(!is_whole_text_request("When does the delivery van arrive?"));
        assert!(split_inline_document(&format!("{}\n\nWhen is the log archived?", doc(6))).is_some());
    }

    #[test]
    fn blank_lines_with_spaces_and_crlf() {
        let text = format!("{}\r\n  \r\nWhat is logged?", doc(6).replace("\n\n", "\r\n\r\n"));
        let d = split_inline_document(&text).expect("split");
        assert_eq!(d.question, "What is logged?");
    }
}
