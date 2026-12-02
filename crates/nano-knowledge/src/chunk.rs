//! Chunking: 200–400 token windows with overlap, aligned to paragraph → sentence →
//! word boundaries, never crossing a heading when the current chunk is already
//! substantial. Every chunk keeps byte offsets into the extracted text (citations)
//! and the heading path it belongs to.

use crate::extract::{ExtractedDoc, Heading};

/// Counts tokens of the *generative* model, for chunk sizes and context budgets.
pub trait TokenCounter: Send + Sync + std::fmt::Debug {
    fn count(&self, text: &str) -> usize;
}

/// Tokenizer-free estimate tuned to over-count slightly for BPE vocabularies of the
/// Qwen/Llama families: ASCII words ≈ 1 token per 4 chars, other letters (Cyrillic…)
/// ≈ 1 per 3 chars, every digit and every symbol 1 token. Over-counting keeps context
/// budgets safe; plug the backend tokenizer in when exact counts matter.
#[derive(Debug, Clone, Copy, Default)]
pub struct HeuristicTokenCounter;

impl TokenCounter for HeuristicTokenCounter {
    fn count(&self, text: &str) -> usize {
        let mut tokens = 0usize;
        let (mut ascii_run, mut other_run) = (0usize, 0usize);
        let flush = |a: &mut usize, o: &mut usize, t: &mut usize| {
            if *a + *o > 0 {
                *t += (*a).div_ceil(4) + (*o).div_ceil(3);
                if *a > 0 && *o > 0 {
                    *t += 1;
                }
            }
            *a = 0;
            *o = 0;
        };
        for c in text.chars() {
            if c.is_alphabetic() {
                if c.is_ascii() {
                    ascii_run += 1;
                } else {
                    other_run += 1;
                }
            } else {
                flush(&mut ascii_run, &mut other_run, &mut tokens);
                if !c.is_whitespace() {
                    tokens += 1;
                }
            }
        }
        flush(&mut ascii_run, &mut other_run, &mut tokens);
        tokens
    }
}

/// Chunk size settings (`KnowledgeConfig.chunk_tokens` / `chunk_overlap_tokens`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkParams {
    pub target_tokens: usize,
    pub overlap_tokens: usize,
}

impl ChunkParams {
    pub fn new(target_tokens: usize, overlap_tokens: usize) -> Self {
        let target_tokens = target_tokens.max(16);
        ChunkParams { target_tokens, overlap_tokens: overlap_tokens.min(target_tokens / 2) }
    }
}

/// One chunk of a document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Chunk {
    pub ord: usize,
    /// Byte range in the extracted text.
    pub start: usize,
    pub end: usize,
    /// "H1 › H2 › p. 3" (empty when the document has no structure).
    pub heading_path: String,
    pub tokens: usize,
}

#[derive(Debug, Clone, Copy)]
struct Unit {
    start: usize,
    end: usize,
    tokens: usize,
    /// Index of the section (heading) this unit starts in.
    section: usize,
    /// A hard heading starts exactly at this unit.
    heading_start: bool,
}

/// Split a document into chunks.
pub fn chunk(doc: &ExtractedDoc, params: ChunkParams, counter: &dyn TokenCounter) -> Vec<Chunk> {
    let text = doc.text.as_str();
    if text.trim().is_empty() {
        return Vec::new();
    }
    let sections = section_starts(&doc.headings);
    let mut units = Vec::new();
    for (ps, pe) in split_ranges(text, 0, text.len(), Level::Paragraph) {
        push_units(text, ps, pe, params.target_tokens, counter, &mut units);
    }
    let hard: std::collections::HashSet<usize> =
        doc.headings.iter().filter(|h| h.level > 0).map(|h| h.offset).collect();
    for u in &mut units {
        u.section = section_of(&sections, u.start);
        u.heading_start = hard.contains(&u.start);
    }

    let min_tokens = params.target_tokens / 4;
    let mut chunks: Vec<Chunk> = Vec::new();
    let mut cur: Vec<Unit> = Vec::new();
    let mut cur_tokens = 0usize;
    let mut i = 0;
    while i < units.len() {
        let u = units[i];
        let break_heading = u.heading_start && cur_tokens >= min_tokens;
        let overflow = !cur.is_empty() && cur_tokens + u.tokens > params.target_tokens;
        if break_heading || overflow {
            emit(&cur, doc, &mut chunks);
            // Overlap: carry trailing units of the same section (not across headings).
            let mut carry: Vec<Unit> = Vec::new();
            let mut carried = 0usize;
            if !break_heading && params.overlap_tokens > 0 {
                for prev in cur.iter().rev() {
                    if prev.section != u.section || carried + prev.tokens > params.overlap_tokens {
                        break;
                    }
                    carried += prev.tokens;
                    carry.push(*prev);
                }
                carry.reverse();
                // Never carry everything (that would make no progress).
                if carry.len() == cur.len() {
                    carry.clear();
                    carried = 0;
                }
            }
            cur = carry;
            cur_tokens = carried;
        }
        cur.push(u);
        cur_tokens += u.tokens;
        i += 1;
    }
    emit(&cur, doc, &mut chunks);
    chunks
}

fn emit(units: &[Unit], doc: &ExtractedDoc, out: &mut Vec<Chunk>) {
    let (Some(first), Some(last)) = (units.first(), units.last()) else { return };
    let tokens = units.iter().map(|u| u.tokens).sum();
    out.push(Chunk {
        ord: out.len(),
        start: first.start,
        end: last.end,
        heading_path: heading_path_range(&doc.headings, first.start, last.end),
        tokens,
    });
}

/// Heading path of a chunk `[start, end)`: headings in effect at `start`, plus the
/// page or page range (`p. 3` / `p. 3–4`) it covers.
pub fn heading_path_range(headings: &[Heading], start: usize, end: usize) -> String {
    let path = heading_path(headings, start);
    let last_page = headings.iter().rfind(|h| h.level == 0 && h.offset < end);
    let first_page = headings.iter().rfind(|h| h.level == 0 && h.offset <= start);
    match (first_page, last_page) {
        (Some(a), Some(b)) if a.offset != b.offset => {
            let n = b.title.strip_prefix("p. ").unwrap_or(&b.title);
            format!("{path}–{n}")
        }
        _ => path,
    }
}

/// Heading path in effect at `offset`: the nearest heading of each level above, plus
/// the current page marker.
pub fn heading_path(headings: &[Heading], offset: usize) -> String {
    let mut stack: Vec<&Heading> = Vec::new();
    let mut page: Option<&Heading> = None;
    for h in headings.iter().filter(|h| h.offset <= offset) {
        if h.level == 0 {
            page = Some(h);
            continue;
        }
        while stack.last().is_some_and(|top| top.level >= h.level) {
            stack.pop();
        }
        stack.push(h);
    }
    let mut parts: Vec<&str> = stack.iter().map(|h| h.title.as_str()).collect();
    if let Some(p) = page {
        parts.push(p.title.as_str());
    }
    parts.join(" › ")
}

fn section_starts(headings: &[Heading]) -> Vec<usize> {
    let mut v: Vec<usize> = headings.iter().filter(|h| h.level > 0).map(|h| h.offset).collect();
    v.sort_unstable();
    v
}

fn section_of(starts: &[usize], offset: usize) -> usize {
    starts.partition_point(|&s| s <= offset)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Level {
    Paragraph,
    Sentence,
    Word,
}

/// Units: sentences of a paragraph (so overlap can carry whole sentences); a sentence
/// longer than `max` is cut into word groups, a giant "word" into character runs.
fn push_units(text: &str, s: usize, e: usize, max: usize, counter: &dyn TokenCounter, out: &mut Vec<Unit>) {
    for (ss, se) in split_ranges(text, s, e, Level::Sentence) {
        let tokens = counter.count(&text[ss..se]);
        if tokens <= max {
            out.push(Unit { start: ss, end: se, tokens: tokens.max(1), section: 0, heading_start: false });
            continue;
        }
        let words = split_ranges(text, ss, se, Level::Word);
        if words.len() > 1 {
            let (mut gs, mut ge, mut gt) = (words[0].0, words[0].0, 0usize);
            for (ws, we) in words {
                let wt = counter.count(&text[ws..we]);
                if gt > 0 && gt + wt > max {
                    push_long(text, gs, ge, max, counter, out);
                    gs = ws;
                    gt = 0;
                }
                ge = we;
                gt += wt;
            }
            if gs < ge {
                push_long(text, gs, ge, max, counter, out);
            }
        } else {
            push_long(text, ss, se, max, counter, out);
        }
    }
}

/// A word group (≤ max tokens) or one giant word, cut by characters if needed.
fn push_long(text: &str, s: usize, e: usize, max: usize, counter: &dyn TokenCounter, out: &mut Vec<Unit>) {
    let tokens = counter.count(&text[s..e]);
    if tokens <= max {
        out.push(Unit { start: s, end: e, tokens: tokens.max(1), section: 0, heading_start: false });
        return;
    }
    let mut start = s;
    let mut count = 0usize;
    for (i, c) in text[s..e].char_indices() {
        count += 1;
        if count >= max * 3 {
            let end = s + i + c.len_utf8();
            out.push(Unit { start, end, tokens: max, section: 0, heading_start: false });
            start = end;
            count = 0;
        }
    }
    if start < e {
        out.push(Unit {
            start,
            end: e,
            tokens: counter.count(&text[start..e]).max(1),
            section: 0,
            heading_start: false,
        });
    }
}

/// Non-empty trimmed byte ranges of `text[s..e]` split at the given level.
fn split_ranges(text: &str, s: usize, e: usize, level: Level) -> Vec<(usize, usize)> {
    let slice = &text[s..e];
    let mut out = Vec::new();
    let mut start = 0usize;
    let push = |a: usize, b: usize, out: &mut Vec<(usize, usize)>| {
        let part = &slice[a..b];
        let lead = part.len() - part.trim_start().len();
        let trail = part.len() - part.trim_end().len();
        if a + lead < b - trail {
            out.push((s + a + lead, s + b - trail));
        }
    };
    let mut chars = slice.char_indices().peekable();
    while let Some((i, c)) = chars.next() {
        let next = chars.peek().map(|&(_, n)| n);
        let cut = match level {
            Level::Paragraph => c == '\n' && next == Some('\n'),
            Level::Sentence => {
                (matches!(c, '.' | '!' | '?' | '…' | ';') && next.is_none_or(char::is_whitespace)) || c == '\n'
            }
            Level::Word => c.is_whitespace(),
        };
        if cut {
            let end = i + c.len_utf8();
            push(start, end, &mut out);
            start = end;
        }
    }
    push(start, slice.len(), &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::extract::text::extract_markdown;

    #[test]
    fn heuristic_counts() {
        let c = HeuristicTokenCounter;
        assert_eq!(c.count(""), 0);
        assert_eq!(c.count("hello world"), 4);
        assert_eq!(c.count("привет"), 2);
        assert_eq!(c.count("2026, ok!"), 7);
    }

    #[test]
    fn chunks_respect_size_overlap_and_offsets() {
        let para = "Это предложение про кота и собаку. ".repeat(20);
        let md = format!("# Глава 1\n\n{para}\n\n{para}\n\n## Раздел 1.1\n\n{para}\n\n# Глава 2\n\nКороткий текст.");
        let doc = extract_markdown(&md);
        let params = ChunkParams::new(120, 20);
        let chunks = chunk(&doc, params, &HeuristicTokenCounter);
        assert!(chunks.len() >= 4, "{chunks:#?}");
        for (i, c) in chunks.iter().enumerate() {
            assert_eq!(c.ord, i);
            assert!(c.start < c.end && c.end <= doc.text.len());
            assert!(doc.text.is_char_boundary(c.start) && doc.text.is_char_boundary(c.end));
            assert!(c.tokens <= params.target_tokens, "{c:?}");
            assert!(!c.heading_path.is_empty());
        }
        // Overlap: consecutive chunks of one section share text.
        assert!(chunks.windows(2).any(|w| w[1].start < w[0].end));
        let last = chunks.last().unwrap();
        assert_eq!(last.heading_path, "Глава 2");
        assert!(chunks.iter().any(|c| c.heading_path == "Глава 1 › Раздел 1.1"));
    }

    #[test]
    fn giant_word_is_split() {
        let doc = ExtractedDoc { text: "x".repeat(10_000), ..Default::default() };
        let chunks = chunk(&doc, ChunkParams::new(100, 10), &HeuristicTokenCounter);
        assert!(chunks.len() > 5);
        assert_eq!(chunks.last().unwrap().end, 10_000);
    }

    #[test]
    fn empty_doc_has_no_chunks() {
        assert!(chunk(&ExtractedDoc::default(), ChunkParams::new(300, 40), &HeuristicTokenCounter).is_empty());
    }
}
