//! Passages of an **inline document** (a document pasted into the user message,
//! [`nano_core::inline_doc`]) most relevant to the question about it.
//!
//! A model answering a question about a pasted document needs the passages that hold the
//! answer, not the whole text: prefill grows linearly with the prompt, and on a CPU it is
//! most of the cost of a short answer. The document is split into passages (paragraphs;
//! long paragraphs into sentence windows; a Markdown heading travels with the paragraph
//! under it), ranked by BM25 over Snowball stems and, when an embedder is available, by
//! cosine similarity, fused with RRF, and the best passages within a token budget are
//! returned **in document order**. HTML is reduced to its text first. A document that fits
//! the budget is returned whole.

use crate::analyze::{analyze, query_terms};
use crate::chunk::{HeuristicTokenCounter, TokenCounter};
use crate::search::{SearchHit, rrf_weighted};
use nano_core::{Citation, EmbedKind, Embedder};
use std::collections::HashMap;

pub use nano_core::inline_doc::INLINE_DOCUMENT_ID;
/// `Citation::source` of those passages.
pub const INLINE_SOURCE: &str = "message";

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PassageOptions {
    /// Token budget of the selected passages (heuristic counter).
    pub budget_tokens: usize,
    /// At most this many passages.
    pub max_passages: usize,
    /// Paragraphs longer than this are split into sentence windows of about this size.
    pub passage_tokens: usize,
}

impl Default for PassageOptions {
    fn default() -> Self {
        PassageOptions { budget_tokens: 220, max_passages: 3, passage_tokens: 80 }
    }
}

#[derive(Debug, Clone)]
struct Passage {
    start: usize,
    end: usize,
    /// Heading line(s) shown before the passage (not part of the span).
    heading: Option<String>,
}

fn is_heading(line: &str) -> bool {
    let t = line.trim_start();
    t.starts_with('#') && t.trim_start_matches('#').starts_with(' ')
}

/// Sentence ends inside `text[start..end]` (byte offsets after the terminator and spaces).
fn sentence_bounds(text: &str, start: usize, end: usize) -> Vec<usize> {
    let s = &text[start..end];
    let mut out = Vec::new();
    let mut it = s.char_indices().peekable();
    while let Some((i, c)) = it.next() {
        if matches!(c, '.' | '!' | '?' | '…' | '\n')
            && let Some(&(j, n)) = it.peek()
            && (n.is_whitespace() || c == '\n')
        {
            let _ = i;
            let mut k = j;
            for (jj, cc) in s[j..].char_indices() {
                if !cc.is_whitespace() {
                    k = j + jj;
                    break;
                }
                k = j + jj + cc.len_utf8();
            }
            if k < s.len() {
                out.push(start + k);
            }
        }
    }
    out.dedup();
    out
}

/// Split `text` into passages: blank-line paragraphs, a heading attached to the paragraph
/// under it, long paragraphs into sentence windows of about `target` tokens.
fn passages(text: &str, target: usize, counter: &dyn TokenCounter) -> Vec<Passage> {
    let mut paras: Vec<(usize, usize)> = Vec::new();
    let mut cur: Option<usize> = None;
    let mut pos = 0;
    for line in text.split_inclusive('\n') {
        let blank = line.trim().is_empty();
        match (blank, cur) {
            (true, Some(s)) => {
                paras.push((s, pos));
                cur = None;
            }
            (false, None) => cur = Some(pos),
            _ => {}
        }
        pos += line.len();
    }
    if let Some(s) = cur {
        paras.push((s, text.len()));
    }
    let mut out = Vec::new();
    let mut heading: Option<String> = None;
    for (s, e) in paras {
        let body = text[s..e].trim_end();
        let e = s + body.len();
        // Leading heading lines of the paragraph (Markdown keeps a heading in its own block).
        let mut b = s;
        let mut h = Vec::new();
        for line in text[s..e].split_inclusive('\n') {
            if is_heading(line) {
                h.push(line.trim().trim_start_matches('#').trim().to_string());
                b += line.len();
            } else {
                break;
            }
        }
        if !h.is_empty() {
            heading = Some(h.join(" › "));
        }
        if b >= e {
            continue;
        }
        if counter.count(&text[b..e]) <= target {
            out.push(Passage { start: b, end: e, heading: heading.clone() });
            continue;
        }
        let mut ws = b;
        let mut last = b;
        for cut in sentence_bounds(text, b, e).into_iter().chain(std::iter::once(e)) {
            if counter.count(&text[ws..cut]) > target && last > ws {
                out.push(Passage { start: ws, end: last, heading: heading.clone() });
                ws = last;
            }
            last = cut;
        }
        if ws < e {
            out.push(Passage { start: ws, end: e, heading: heading.clone() });
        }
    }
    out
}

/// BM25 ranking of `docs` (stemmed) for `terms`; ids are indexes, best first, score > 0 only.
fn bm25_rank(docs: &[Vec<String>], terms: &[String]) -> Vec<i64> {
    let (k1, b) = (1.2f32, 0.75f32);
    let n = docs.len() as f32;
    let avg = docs.iter().map(Vec::len).sum::<usize>() as f32 / n.max(1.0);
    let mut df: HashMap<&str, f32> = HashMap::new();
    for d in docs {
        let mut seen: Vec<&str> = d.iter().map(String::as_str).collect();
        seen.sort_unstable();
        seen.dedup();
        for t in seen {
            *df.entry(t).or_default() += 1.0;
        }
    }
    let mut scored: Vec<(i64, f32)> = docs
        .iter()
        .enumerate()
        .map(|(i, d)| {
            let len = d.len() as f32;
            let s: f32 = terms
                .iter()
                .map(|t| {
                    let tf = d.iter().filter(|w| *w == t).count() as f32;
                    if tf == 0.0 {
                        return 0.0;
                    }
                    let dft = df.get(t.as_str()).copied().unwrap_or(0.0);
                    let idf = ((n - dft + 0.5) / (dft + 0.5) + 1.0).ln();
                    idf * tf * (k1 + 1.0) / (tf + k1 * (1.0 - b + b * len / avg.max(1.0)))
                })
                .sum();
            (i as i64, s)
        })
        .filter(|(_, s)| *s > 0.0)
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    scored.into_iter().map(|(i, _)| i).collect()
}

fn dense_rank(emb: &dyn Embedder, question: &str, texts: &[&str]) -> Option<Vec<i64>> {
    let q = emb.embed(&[question], EmbedKind::Query).ok()?.into_iter().next()?;
    let vs = emb.embed(texts, EmbedKind::Passage).ok()?;
    let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
    let qn = norm(&q);
    let mut scored: Vec<(i64, f32)> = vs
        .iter()
        .enumerate()
        .map(|(i, v)| (i as i64, v.iter().zip(&q).map(|(a, b)| a * b).sum::<f32>() / (norm(v) * qn)))
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    Some(scored.into_iter().map(|(i, _)| i).collect())
}

fn citation(text: &str, start: usize, end: usize, heading: Option<&str>, score: f32) -> Citation {
    let body = text[start..end].trim();
    let shown = match heading {
        Some(h) if !h.is_empty() => format!("{h}\n{body}"),
        _ => body.to_string(),
    };
    Citation {
        document_id: INLINE_DOCUMENT_ID.to_string(),
        source: match heading {
            Some(h) if !h.is_empty() => format!("{INLINE_SOURCE} › {h}"),
            _ => INLINE_SOURCE.to_string(),
        },
        chunk_id: format!("{INLINE_DOCUMENT_ID}#{start}"),
        text: shown,
        start,
        end,
        score,
    }
}

/// The text a model should read of an inline document: HTML reduced to its text, other
/// formats as they are.
pub fn document_text(document: &str) -> String {
    if crate::extract::html::sniff(document.as_bytes()) {
        let d = crate::extract::html::extract(document);
        if !d.text.trim().is_empty() {
            return d.text;
        }
    }
    document.to_string()
}

/// The part of a request that says what is asked: the last line with a question mark when
/// the request has several lines (format instructions such as "answer briefly" are not what
/// the passages must match), otherwise the whole text.
pub fn focus_question(text: &str) -> &str {
    let lines: Vec<&str> = text.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    if lines.len() < 2 {
        return text.trim();
    }
    lines.iter().rev().find(|l| l.contains('?')).copied().unwrap_or(text.trim())
}

fn prior_weight() -> f32 {
    // TUNING ONLY (pos/hybrid): remove before the final commit.
    std::env::var("NANO_TUNE_PRIOR_W").ok().and_then(|x| x.parse().ok()).unwrap_or(1.0)
}

/// Every candidate ranked for `question`: BM25 and (with an embedder) dense rankings fused
/// with RRF, plus `prior` (an earlier ranking of the candidates, e.g. the search order of the
/// chunks they come from) when given. Candidates no ranking found follow in input order.
fn rank(shown: &[String], question: &str, embedder: Option<&dyn Embedder>, prior: Option<&[i64]>) -> Vec<(usize, f32)> {
    let question = focus_question(question);
    let stems: Vec<Vec<String>> = shown.iter().map(|s| analyze(s).split(' ').map(str::to_string).collect()).collect();
    let terms = query_terms(question, 32);
    let bm25 = bm25_rank(&stems, &terms);
    let refs: Vec<&str> = shown.iter().map(String::as_str).collect();
    let dense = embedder.and_then(|e| dense_rank(e, question, &refs));
    let mut lists: Vec<(&[i64], f32)> = vec![(bm25.as_slice(), 1.0)];
    if let Some(d) = &dense {
        lists.push((d.as_slice(), 1.0));
    }
    if let Some(p) = prior {
        lists.push((p, prior_weight()));
    }
    let mut out: Vec<(usize, f32)> = rrf_weighted(&lists, 60.0).into_iter().map(|(i, s)| (i as usize, s)).collect();
    let mut seen = vec![false; shown.len()];
    for (i, _) in &out {
        seen[*i] = true;
    }
    out.extend((0..shown.len()).filter(|i| !seen[*i]).map(|i| (i, 0.0)));
    out
}

/// The best of `ranked` within the budget: at most `max_passages`, the first always.
fn take_budget(ranked: Vec<(usize, f32)>, shown: &[String], opts: &PassageOptions) -> Vec<(usize, f32)> {
    let counter = HeuristicTokenCounter;
    let mut chosen: Vec<(usize, f32)> = Vec::new();
    let mut used = 0usize;
    for (i, score) in ranked {
        if chosen.len() >= opts.max_passages {
            break;
        }
        let cost = counter.count(&shown[i]);
        // The best passage always goes in, even when it alone exceeds the budget.
        if chosen.is_empty() || used + cost <= opts.budget_tokens {
            used += cost;
            chosen.push((i, score));
        }
    }
    chosen
}

fn shown_text(text: &str, p: &Passage) -> String {
    match &p.heading {
        Some(h) => format!("{h}\n{}", &text[p.start..p.end]),
        None => text[p.start..p.end].to_string(),
    }
}

/// The passages of `document` most relevant to `question` (see the module docs). Offsets
/// are byte offsets in [`document_text`]`(document)`.
pub fn select_passages(
    document: &str,
    question: &str,
    embedder: Option<&dyn Embedder>,
    opts: &PassageOptions,
) -> Vec<Citation> {
    let counter = HeuristicTokenCounter;
    let text = document_text(document);
    if text.trim().is_empty() {
        return Vec::new();
    }
    if counter.count(&text) <= opts.budget_tokens {
        return vec![citation(&text, 0, text.len(), None, 1.0)];
    }
    let ps = passages(&text, opts.passage_tokens, &counter);
    let shown: Vec<String> = ps.iter().map(|p| shown_text(&text, p)).collect();
    let mut chosen = take_budget(rank(&shown, question, embedder, None), &shown, opts);
    chosen.sort_by_key(|(i, _)| ps[*i].start);
    chosen
        .into_iter()
        .map(|(i, score)| citation(&text, ps[i].start, ps[i].end, ps[i].heading.as_deref(), score))
        .collect()
}

/// Narrow retrieved chunks to their passages most relevant to `question` within the budget
/// (the chunk ranking of the search is kept as a prior). Each passage keeps the source of
/// its chunk; passages of one chunk stay in text order, chunks in search order.
pub fn narrow_hits(
    hits: &[SearchHit],
    question: &str,
    embedder: Option<&dyn Embedder>,
    opts: &PassageOptions,
) -> Vec<Citation> {
    let counter = HeuristicTokenCounter;
    let total: usize = hits.iter().map(|h| counter.count(&h.text)).sum();
    if total <= opts.budget_tokens {
        return hits.iter().map(SearchHit::citation).collect();
    }
    // (hit index, passage)
    let mut cands: Vec<(usize, Passage)> = Vec::new();
    for (h, hit) in hits.iter().enumerate() {
        for p in passages(&hit.text, opts.passage_tokens, &counter) {
            cands.push((h, p));
        }
    }
    let shown: Vec<String> = cands.iter().map(|(h, p)| shown_text(&hits[*h].text, p)).collect();
    // Prior: passages ordered by the rank of their chunk (stable within a chunk).
    let prior: Vec<i64> = (0..cands.len() as i64).collect();
    let ranked = rank(&shown, question, embedder, Some(&prior));
    // The best passage of each found chunk first, in chunk rank order, then the rest by
    // score: the chunk the retrievers ranked second often holds the answer (a question in
    // one language over a document in another), and a global top-k would spend the whole
    // budget on the passages of the first chunk.
    let mut seen = vec![false; hits.len()];
    let (mut firsts, mut rest): (Vec<(usize, f32)>, Vec<(usize, f32)>) = (Vec::new(), Vec::new());
    for (i, score) in ranked {
        let h = cands[i].0;
        if seen[h] {
            rest.push((i, score));
        } else {
            seen[h] = true;
            firsts.push((i, score));
        }
    }
    firsts.sort_by_key(|(i, _)| cands[*i].0);
    firsts.extend(rest);
    let mut chosen = take_budget(firsts, &shown, opts);
    chosen.sort_by_key(|(i, _)| (cands[*i].0, cands[*i].1.start));
    chosen
        .into_iter()
        .map(|(i, score)| {
            let (h, p) = &cands[i];
            let hit = &hits[*h];
            let mut c = hit.citation();
            c.text = hit.text[p.start..p.end].trim().to_string();
            c.chunk_id = format!("{}@{}", c.chunk_id, p.start);
            c.start = hit.start + p.start;
            c.end = hit.start + p.end;
            c.score = score;
            c
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const MANUAL: &str = "# Coffee grinder — user guide\n\n\
## Cleaning\n\n\
Unplug the grinder before cleaning. Brush the burrs once a week and never wash them with water, \
because moisture makes the grounds clump and rusts the steel.\n\n\
## Grind size\n\n\
Turn the ring clockwise for a finer grind. Espresso needs the finest setting, a French press the \
coarsest one. Each click changes the size by about 25 microns.\n\n\
## Warranty\n\n\
The warranty lasts two years from the date of purchase and covers the motor and the burrs. \
It does not cover damage caused by grinding rice or spices.\n\n\
## Noise\n\n\
At full speed the grinder is about as loud as a hair dryer. Grinding in short bursts keeps the \
beans cool and the noise down.";

    #[test]
    fn picks_the_passage_with_the_answer_in_document_order() {
        let opts = PassageOptions { budget_tokens: 60, max_passages: 2, passage_tokens: 80 };
        let got = select_passages(MANUAL, "How long does the warranty last?", None, &opts);
        assert!(!got.is_empty());
        assert!(got[0].text.contains("two years"), "{got:#?}");
        assert!(got[0].source.contains("Warranty"));
        assert!(got.iter().all(|c| c.document_id == INLINE_DOCUMENT_ID));
        let starts: Vec<usize> = got.iter().map(|c| c.start).collect();
        let mut sorted = starts.clone();
        sorted.sort_unstable();
        assert_eq!(starts, sorted);
    }

    #[test]
    fn small_documents_go_whole_and_html_is_text() {
        let got =
            select_passages("Short note. Ships on Monday.", "When does it ship?", None, &PassageOptions::default());
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].text, "Short note. Ships on Monday.");
        let html = "<!DOCTYPE html><html><head><style>.x{}</style><script>var a=1;</script></head>\
                    <body><p>The lake is 25 million years old.</p></body></html>";
        let got = select_passages(html, "How old is the lake?", None, &PassageOptions::default());
        assert_eq!(got.len(), 1);
        assert!(got[0].text.contains("25 million") && !got[0].text.contains("script"), "{got:#?}");
    }

    #[test]
    fn the_question_line_is_the_focus() {
        assert_eq!(focus_question("Answer briefly.\nQuestion: When does it open?"), "Question: When does it open?");
        assert_eq!(focus_question("When does it open? Answer briefly."), "When does it open? Answer briefly.");
        assert_eq!(focus_question("Line one.\nLine two."), "Line one.\nLine two.");
    }

    fn hit(rank: usize, text: &str) -> SearchHit {
        SearchHit {
            chunk_id: rank as i64,
            ord: 0,
            document_id: format!("doc{rank}"),
            source: format!("doc{rank}.md"),
            collection: "kb".into(),
            heading_path: String::new(),
            text: text.into(),
            start: 0,
            end: text.len(),
            score: 1.0 / (rank + 1) as f32,
            bm25_rank: Some(rank + 1),
            dense_rank: None,
            bm25_score: None,
            dense_score: None,
        }
    }

    #[test]
    fn every_found_chunk_gets_its_best_passage_first() {
        // The first chunk matches the question words everywhere; the second (a translation
        // the lexical ranker cannot match) holds the answer. Both must reach the prompt.
        let first = (0..6)
            .map(|i| format!("Vacation request number {i} is filed on the portal for the vacation days."))
            .collect::<Vec<_>>()
            .join("\n\n");
        let second = "Неиспользованные дни отпуска можно перенести на следующий год, но не более пяти.";
        let hits = vec![hit(0, &first), hit(1, second)];
        let opts = PassageOptions { budget_tokens: 60, max_passages: 3, passage_tokens: 40 };
        let got = narrow_hits(&hits, "How many vacation days can be carried over?", None, &opts);
        assert!(got.iter().any(|c| c.document_id == "doc1"), "{got:#?}");
        assert!(got.iter().any(|c| c.document_id == "doc0"), "{got:#?}");
    }

    #[test]
    fn long_paragraphs_split_into_sentence_windows() {
        let para = (0..30).map(|i| format!("Sentence number {i} talks about item {i}.")).collect::<Vec<_>>().join(" ");
        let ps = passages(&para, 40, &HeuristicTokenCounter);
        assert!(ps.len() > 3, "{}", ps.len());
        for w in ps.windows(2) {
            assert!(w[0].end <= w[1].start);
        }
        assert!(para[ps[0].start..ps[0].end].starts_with("Sentence number 0"));
    }
}
