//! Extractive compression of the oldest part of a session: split into sentences, pick a
//! subset by Maximal Marginal Relevance (relevant to the recent turns, not redundant with
//! each other) within a token budget, keep the original order.
//!
//! Embeddings come from the injected [`Embedder`]; without one, the deterministic
//! [`LexicalEmbedder`] is used. No model call, so this is safe to run inline.

use crate::lexical::{LexicalEmbedder, cosine};
use crate::tokens::TokenCounter;
use nano_core::{EmbedKind, Embedder, NanoResult, Role};

#[derive(Debug, Clone)]
pub(crate) struct Unit {
    pub text: String,
    /// `user` / `assistant` / `system`, or `None` for a unit taken from the previous summary.
    pub label: Option<&'static str>,
    pub tokens: u32,
}

fn role_label(r: Role) -> &'static str {
    match r {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
    }
}

/// Header of an extractive summary (also used to recognize one when re-compressing).
pub(crate) const EXTRACT_HEADER: &str = "Earlier in this conversation (extract):";

fn sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch == '\n' {
            if !cur.trim().is_empty() {
                out.push(cur.trim().to_string());
            }
            cur.clear();
            continue;
        }
        cur.push(ch);
        if matches!(ch, '.' | '!' | '?' | '…') {
            out.push(cur.trim().to_string());
            cur.clear();
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_string());
    }
    out.retain(|s| s.split_whitespace().count() >= 2);
    out
}

/// Units from the previous summary (its lines/sentences) and the messages being compressed.
pub(crate) fn split_units(
    previous_summary: Option<&str>,
    messages: &[(Role, String)],
    counter: &dyn TokenCounter,
) -> Vec<Unit> {
    let mut units = Vec::new();
    if let Some(s) = previous_summary {
        for line in s.lines().map(str::trim).filter(|l| !l.is_empty() && *l != EXTRACT_HEADER) {
            let line = line.strip_prefix("- ").unwrap_or(line);
            for sent in sentences(line) {
                units.push(Unit { tokens: counter.count(&sent) + 2, text: sent, label: None });
            }
        }
    }
    for (role, content) in messages {
        let label = role_label(*role);
        for sent in sentences(content) {
            units.push(Unit { tokens: counter.count(&sent) + 4, text: sent, label: Some(label) });
        }
    }
    units
}

/// MMR: argmax λ·sim(u, query) − (1 − λ)·max sim(u, selected), skipping units that do not
/// fit the remaining budget. Returns selected indices in original order.
pub(crate) fn mmr_select(vecs: &[Vec<f32>], tokens: &[u32], query: &[f32], budget: u32, lambda: f32) -> Vec<usize> {
    let n = vecs.len();
    let relevance: Vec<f32> = vecs.iter().map(|v| cosine(v, query)).collect();
    let mut max_sim_to_selected = vec![f32::NEG_INFINITY; n];
    let mut chosen = vec![false; n];
    let mut selected = Vec::new();
    let mut used = 0u32;
    loop {
        let mut best: Option<(usize, f32)> = None;
        for i in 0..n {
            if chosen[i] || used + tokens[i] > budget {
                continue;
            }
            let redundancy = if selected.is_empty() { 0.0 } else { max_sim_to_selected[i] };
            let score = lambda * relevance[i] - (1.0 - lambda) * redundancy;
            if best.is_none_or(|(_, s)| score > s) {
                best = Some((i, score));
            }
        }
        let Some((pick, _)) = best else { break };
        chosen[pick] = true;
        used += tokens[pick];
        selected.push(pick);
        for i in 0..n {
            if !chosen[i] {
                max_sim_to_selected[i] = max_sim_to_selected[i].max(cosine(&vecs[i], &vecs[pick]));
            }
        }
    }
    selected.sort_unstable();
    selected
}

pub(crate) fn render(units: &[Unit], selected: &[usize]) -> String {
    let mut s = String::from(EXTRACT_HEADER);
    for &i in selected {
        let u = &units[i];
        s.push_str("\n- ");
        if let Some(l) = u.label {
            s.push_str(l);
            s.push_str(": ");
        }
        s.push_str(&u.text);
    }
    s
}

/// Build an extractive summary of `units` relevant to `recent` within `budget` tokens.
pub(crate) fn extractive_summary(
    units: &[Unit],
    recent: &[String],
    budget: u32,
    lambda: f32,
    embedder: Option<&dyn Embedder>,
) -> NanoResult<String> {
    if units.is_empty() {
        return Ok(String::from(EXTRACT_HEADER));
    }
    let lexical = LexicalEmbedder::default();
    let emb: &dyn Embedder = embedder.unwrap_or(&lexical);
    let texts: Vec<&str> = units.iter().map(|u| u.text.as_str()).collect();
    let vecs = emb.embed(&texts, EmbedKind::Passage)?;
    let query = if recent.is_empty() {
        centroid(&vecs, emb.dim())
    } else {
        let r: Vec<&str> = recent.iter().map(String::as_str).collect();
        centroid(&emb.embed(&r, EmbedKind::Query)?, emb.dim())
    };
    let tokens: Vec<u32> = units.iter().map(|u| u.tokens).collect();
    let selected = mmr_select(&vecs, &tokens, &query, budget.saturating_sub(8), lambda);
    Ok(render(units, &selected))
}

fn centroid(vecs: &[Vec<f32>], dim: usize) -> Vec<f32> {
    let mut c = vec![0f32; dim];
    for v in vecs {
        for (a, b) in c.iter_mut().zip(v) {
            *a += b;
        }
    }
    c
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokens::HeuristicTokenCounter;

    #[test]
    fn mmr_prefers_relevant_and_diverse_within_budget() {
        let msgs = vec![
            (Role::User, "I am planning a trip to Kazan in May. I like old architecture.".to_string()),
            (
                Role::Assistant,
                "Kazan has the Kremlin and the Kul Sharif mosque. The Kremlin is a UNESCO site.".to_string(),
            ),
            (Role::User, "The Kremlin is a UNESCO site, right? The Kremlin is a UNESCO site indeed.".to_string()),
            (Role::Assistant, "Yes. Also try local food like chak-chak and echpochmak.".to_string()),
        ];
        let units = split_units(None, &msgs, &HeuristicTokenCounter);
        assert!(units.len() >= 6);
        let recent = ["Tell me more about the local food in Kazan".to_string()];
        let s = extractive_summary(&units, &recent, 60, 0.7, None).unwrap();
        assert!(s.starts_with(EXTRACT_HEADER));
        assert!(s.contains("chak-chak"), "{s}");
        // The three near-identical UNESCO sentences are not all kept (diversity).
        assert!(s.matches("UNESCO site").count() <= 1, "{s}");
        let total: u32 = s.lines().skip(1).map(|l| HeuristicTokenCounter.count(l) + 2).sum();
        assert!(total <= 60, "{total}: {s}");
    }

    #[test]
    fn previous_summary_units_are_reused() {
        let prev = format!("{EXTRACT_HEADER}\n- user: I live in Omsk and work as a nurse.");
        let units = split_units(Some(&prev), &[], &HeuristicTokenCounter);
        assert_eq!(units.len(), 1);
        assert_eq!(units[0].label, None);
        assert!(units[0].text.contains("Omsk"));
    }
}
