//! Planning "read the whole document" (map-reduce over a document's chunks).
//!
//! A document longer than one model context is read in **parts** (windows of consecutive
//! chunks, at most `budget` tokens each, in document order); each part gives a short set
//! of notes (*map*). Notes are then merged in order, in groups that fit one context
//! (*reduce*), level after level, until one group is left: its call writes the final
//! answer. Everything here is pure and deterministic — the same spans and budgets always
//! give the same parts and groups — so the executor (`nano-api`, `knowledge_digest` job)
//! only runs the calls.
//!
//! Chunks overlap (`chunk_overlap_tokens`); a part covers the text from where the
//! previous part ended, so no text is read twice ([`crate::KnowledgeStore::read_span_text`]).

use crate::store::ChunkSpan;
use std::ops::Range;

/// One part of a document: a run of consecutive chunks (indices into the span list).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Window {
    /// Indices into the span list given to [`plan_windows`].
    pub spans: Range<usize>,
    /// Byte offset where the previous part ended (`None` for the first part): text before
    /// it was already read.
    pub from: Option<usize>,
    /// Estimated tokens of the part's text (without the overlap).
    pub tokens: usize,
}

impl Window {
    /// Byte offset where this part ends.
    pub fn end(&self, spans: &[ChunkSpan]) -> usize {
        spans[self.spans.end - 1].end
    }
}

/// Estimated tokens of `span` when the text before `cursor` was already read.
pub fn effective_tokens(span: &ChunkSpan, cursor: Option<usize>) -> usize {
    let len = span.end.saturating_sub(span.start);
    match cursor {
        Some(c) if c >= span.end => 0,
        Some(c) if c > span.start && len > 0 => (span.tokens * (span.end - c)).div_ceil(len),
        _ => span.tokens,
    }
}

/// Cut the document into parts of at most `budget` estimated tokens (a single chunk
/// larger than the budget is a part of its own). Spans must be in document order.
pub fn plan_windows(spans: &[ChunkSpan], budget: usize) -> Vec<Window> {
    let budget = budget.max(1);
    let mut out = Vec::new();
    let mut cursor: Option<usize> = None;
    let mut i = 0;
    while i < spans.len() {
        let from = cursor;
        let start = i;
        let mut tokens = 0usize;
        let mut c = cursor;
        while i < spans.len() {
            let t = effective_tokens(&spans[i], c);
            if i > start && tokens + t > budget {
                break;
            }
            tokens += t;
            c = Some(c.map_or(spans[i].end, |c| c.max(spans[i].end)));
            i += 1;
        }
        cursor = c;
        // A run that adds no new text (fully covered by the previous part) is dropped.
        if tokens == 0 && from.is_some() {
            continue;
        }
        out.push(Window { spans: start..i, from, tokens });
    }
    out
}

/// Split a part in two at the chunk boundary nearest to half of its tokens (when the
/// exact token count of its text turned out larger than the budget). `None` for a part
/// of one chunk.
pub fn split_window(w: &Window, spans: &[ChunkSpan]) -> Option<(Window, Window)> {
    if w.spans.len() < 2 {
        return None;
    }
    // Effective tokens per chunk and the cursor after each one.
    let mut c = w.from;
    let mut per = Vec::with_capacity(w.spans.len());
    for s in &spans[w.spans.clone()] {
        per.push((effective_tokens(s, c), c.map_or(s.end, |x| x.max(s.end))));
        c = Some(per.last().map_or(s.end, |p| p.1));
    }
    let total: usize = per.iter().map(|p| p.0).sum();
    // Cut after `k` chunks (1..len), as close to half of the tokens as possible.
    let mut best = (usize::MAX, 1usize, 0usize);
    let mut acc = 0;
    for (k, p) in per.iter().enumerate().take(per.len() - 1) {
        acc += p.0;
        let d = acc.abs_diff(total - acc);
        if d < best.0 {
            best = (d, k + 1, acc);
        }
    }
    let (_, k, first_tokens) = best;
    let cut = w.spans.start + k;
    let first = Window { spans: w.spans.start..cut, from: w.from, tokens: first_tokens };
    let second = Window { spans: cut..w.spans.end, from: Some(per[k - 1].1), tokens: total - first_tokens };
    Some((first, second))
}

/// Group consecutive notes (their token counts) into runs of at most `budget` tokens for
/// one reduce call. Every group has at least two notes (when there are two or more), so
/// each level at least halves the count and the reduce always ends.
pub fn plan_groups(tokens: &[usize], budget: usize) -> Vec<Range<usize>> {
    let n = tokens.len();
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let start = i;
        let mut sum = 0usize;
        while i < n {
            let t = tokens[i];
            if i - start >= 2 && sum + t > budget {
                break;
            }
            sum += t;
            i += 1;
        }
        // A lone last note joins the previous group (never a group of one).
        if i - start == 1 && !out.is_empty() {
            let prev: Range<usize> = out.pop().unwrap_or(0..0);
            out.push(prev.start..i);
        } else {
            out.push(start..i);
        }
    }
    out
}

/// Calls after the map step: notes (`note_tokens`, in order) are merged in ordered groups
/// of at most `group_budget` tokens, each group into one note of about `merged_tokens`,
/// level after level, until all notes fit `final_budget`; then one final call. Every
/// level at least halves the number of notes, so this terminates.
pub fn merge_calls(note_tokens: &[usize], group_budget: usize, merged_tokens: usize, final_budget: usize) -> usize {
    let mut tokens = note_tokens.to_vec();
    let mut calls = 0;
    loop {
        if tokens.len() <= 1 || tokens.iter().sum::<usize>() <= final_budget {
            return calls + 1;
        }
        let groups = plan_groups(&tokens, group_budget).len();
        calls += groups;
        tokens = vec![merged_tokens.max(1); groups];
    }
}

/// All calls for a document of `parts` parts (map + merges + final); one part is
/// answered directly with one call.
pub fn estimate_calls(
    parts: usize,
    note_tokens: usize,
    group_budget: usize,
    merged_tokens: usize,
    final_budget: usize,
) -> usize {
    match parts {
        0 => 0,
        1 => 1,
        _ => parts + merge_calls(&vec![note_tokens; parts], group_budget, merged_tokens, final_budget),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Chunks of `len` bytes with `overlap` bytes shared with the previous one; 1 token
    /// per 4 bytes.
    fn spans(n: usize, len: usize, overlap: usize) -> Vec<ChunkSpan> {
        (0..n)
            .map(|i| {
                let start = i * (len - overlap);
                ChunkSpan { id: 100 + i as i64, ord: i, start, end: start + len, tokens: len / 4 }
            })
            .collect()
    }

    #[test]
    fn windows_cover_everything_once_in_order() {
        let s = spans(50, 400, 40);
        let w = plan_windows(&s, 1000);
        assert!(w.len() > 1);
        // Contiguous, ordered, no chunk twice.
        assert_eq!(w[0].spans.start, 0);
        assert_eq!(w.last().unwrap().spans.end, 50);
        for pair in w.windows(2) {
            assert_eq!(pair[0].spans.end, pair[1].spans.start);
            assert_eq!(pair[1].from, Some(pair[0].end(&s)));
        }
        assert_eq!(w[0].from, None);
        for x in &w {
            assert!(x.tokens <= 1000, "{x:?}");
        }
        // The overlap is not counted twice: total ≈ text length / 4.
        let total: usize = w.iter().map(|x| x.tokens).sum();
        let text_len = s.last().unwrap().end;
        assert!(total.abs_diff(text_len / 4) <= w.len() + 50, "{total} vs {}", text_len / 4);
        // Same input → same plan.
        assert_eq!(plan_windows(&s, 1000), w);
    }

    #[test]
    fn oversized_chunk_is_its_own_window_and_empty_doc_has_none() {
        let mut s = spans(3, 400, 0);
        s[1].tokens = 5000;
        let w = plan_windows(&s, 1000);
        assert_eq!(w.iter().map(|x| x.spans.clone()).collect::<Vec<_>>(), vec![0..1, 1..2, 2..3]);
        assert!(plan_windows(&[], 1000).is_empty());
        // One small document: one part.
        assert_eq!(plan_windows(&spans(3, 400, 40), 10_000).len(), 1);
    }

    #[test]
    fn split_keeps_order_and_coverage() {
        let s = spans(10, 400, 40);
        let w = plan_windows(&s, 100_000).remove(0);
        let (a, b) = split_window(&w, &s).unwrap();
        assert_eq!(a.spans.start, 0);
        assert_eq!(a.spans.end, b.spans.start);
        assert_eq!(b.spans.end, 10);
        assert_eq!(b.from, Some(a.end(&s)));
        assert_eq!(a.tokens + b.tokens, w.tokens);
        assert!(a.tokens.abs_diff(b.tokens) <= 100, "{a:?} {b:?}");
        let one = Window { spans: 3..4, from: None, tokens: 100 };
        assert!(split_window(&one, &s).is_none());
        // A two-chunk part splits into one + one.
        let two = Window { spans: 3..5, from: Some(s[2].end), tokens: 180 };
        let (x, y) = split_window(&two, &s).unwrap();
        assert_eq!((x.spans, y.spans), (3..4, 4..5));
    }

    #[test]
    fn groups_fit_budget_and_terminate() {
        let g = plan_groups(&[100; 10], 350);
        assert_eq!(g, vec![0..3, 3..6, 6..10], "a lone last note joins the previous group");
        // Always at least two per group, even when notes are larger than the budget.
        let g = plan_groups(&[500; 5], 300);
        assert!(g.iter().all(|r| r.len() >= 2), "{g:?}");
        assert_eq!(g.iter().map(|r| r.len()).sum::<usize>(), 5);
        assert_eq!(plan_groups(&[10], 300), vec![0..1]);
        assert!(plan_groups(&[], 300).is_empty());
    }

    #[test]
    fn hierarchical_reduce_call_count() {
        // 1 part: answered directly.
        assert_eq!(estimate_calls(1, 200, 3000, 400, 7000), 1);
        // 10 notes of 200 fit the final call: 10 map + 1 final.
        assert_eq!(estimate_calls(10, 200, 1200, 400, 7000), 11);
        // 100 notes of 200 = 20 000 > 7 000: groups of 6 → 17 merges of 400 = 6 800 → final.
        assert_eq!(estimate_calls(100, 200, 1200, 400, 7000), 100 + 17 + 1);
        // Two levels when the merged notes still do not fit.
        assert_eq!(merge_calls(&[200; 100], 1200, 400, 3000), 17 + 6 + 1);
        // Deep tree terminates even when merges do not shrink the text.
        let c = estimate_calls(10_000, 1000, 1500, 1000, 1500);
        assert!(c > 10_000 && c < 20_100, "{c}");
    }
}
