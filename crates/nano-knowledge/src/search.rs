//! Search types, RRF fusion and the reranker extension point.

use nano_core::{Citation, NanoResult};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Which retrievers to use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SearchMode {
    Bm25,
    Dense,
    #[default]
    Hybrid,
}

impl SearchMode {
    pub fn as_str(self) -> &'static str {
        match self {
            SearchMode::Bm25 => "bm25",
            SearchMode::Dense => "dense",
            SearchMode::Hybrid => "hybrid",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchOptions {
    /// Results to return.
    pub k: usize,
    /// Restrict to these collections (empty = all of the tenant's, except the service
    /// collections such as `_chat`, which are searched only when named).
    pub collections: Vec<String>,
    /// Restrict to these documents (ids; empty = no restriction). Chat attachments: the
    /// answer may only use the files attached to the request.
    #[serde(default)]
    pub documents: Vec<String>,
    pub mode: SearchMode,
    /// Rerank the fused top `rerank_pool` with the configured [`Reranker`] (ignored
    /// when none is configured; [`SearchResults::reranked`] says what happened).
    pub rerank: bool,
    pub rerank_pool: usize,
    /// Candidates taken from each retriever before fusion.
    pub candidates: usize,
    /// RRF constant (60 in the original paper and in RESEARCH §6).
    pub rrf_k: f32,
    /// Weight of the BM25 list in hybrid fusion (the dense list has weight 1.0);
    /// 1.0 = plain RRF. Default [`DEFAULT_BM25_WEIGHT`].
    pub bm25_weight: f32,
    /// Dense candidates with cosine ≤ this are dropped (a dense retriever always has a
    /// "nearest" chunk; this keeps unrelated chunks out so "no knowledge" is possible).
    pub min_dense_score: f32,
}

/// BM25 weight in hybrid RRF: plain RRF. On the Phase 7 eval (docs/phases/PHASE-7.md
/// §3.2–3.4) a lower weight (0.25) helps cross-lingual queries (the answer shares no
/// terms with the query, so BM25 only adds noise) but costs ~0.02 Recall@5 / MRR@10 on
/// monolingual MIRACL-ru at 100k chunks; with the dense floor most of the
/// cross-lingual loss is recovered anyway.
pub const DEFAULT_BM25_WEIGHT: f32 = 1.0;

impl Default for SearchOptions {
    fn default() -> Self {
        SearchOptions {
            k: 5,
            collections: Vec::new(),
            documents: Vec::new(),
            mode: SearchMode::Hybrid,
            rerank: false,
            rerank_pool: 20,
            candidates: 50,
            rrf_k: 60.0,
            bm25_weight: DEFAULT_BM25_WEIGHT,
            min_dense_score: 0.0,
        }
    }
}

/// One retrieved chunk.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchHit {
    pub chunk_id: i64,
    /// Chunk position inside its document.
    pub ord: usize,
    pub document_id: String,
    pub source: String,
    pub collection: String,
    pub heading_path: String,
    pub text: String,
    /// Byte offsets in the extracted document text.
    pub start: usize,
    pub end: usize,
    /// Final score (RRF, raw retriever score for single-retriever modes, or reranker).
    pub score: f32,
    pub bm25_rank: Option<usize>,
    pub dense_rank: Option<usize>,
    /// SQLite `bm25()` (lower = better, negative).
    pub bm25_score: Option<f32>,
    /// Approximate cosine similarity.
    pub dense_score: Option<f32>,
}

impl SearchHit {
    /// `file.pdf › Section › p. 3`.
    pub fn display_source(&self) -> String {
        if self.heading_path.is_empty() {
            self.source.clone()
        } else {
            format!("{} › {}", self.source, self.heading_path)
        }
    }

    pub fn citation(&self) -> Citation {
        Citation {
            document_id: self.document_id.clone(),
            source: self.display_source(),
            chunk_id: format!("{}#{}", self.document_id, self.ord),
            text: self.text.clone(),
            start: self.start,
            end: self.end,
            score: self.score,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchResults {
    pub hits: Vec<SearchHit>,
    /// Mode actually used (Hybrid falls back to Bm25 without a ready embedder).
    pub mode: SearchMode,
    pub reranked: bool,
    pub bm25_ms: f64,
    pub dense_ms: f64,
    pub total_ms: f64,
}

/// Optional second-stage reranker (cross-encoder etc.). **No reranker model ships in
/// Phase 7**: this is the extension point for Profile C+ (RESEARCH §6, TD-005).
pub trait Reranker: Send + Sync + std::fmt::Debug {
    fn id(&self) -> &str;
    /// Relevance scores (higher = better), one per passage, in input order.
    fn score(&self, query: &str, passages: &[&str]) -> NanoResult<Vec<f32>>;
}

/// Reciprocal Rank Fusion over ranked id lists: `Σ 1 / (k + rank)`, rank from 1.
/// Ties keep the order of first appearance (deterministic).
pub fn rrf(lists: &[&[i64]], k: f32) -> Vec<(i64, f32)> {
    let weighted: Vec<(&[i64], f32)> = lists.iter().map(|l| (*l, 1.0)).collect();
    rrf_weighted(&weighted, k)
}

/// Weighted RRF: `score(d) = Σ w_i / (k + rank_i(d))`. Ties keep first-seen order.
pub fn rrf_weighted(lists: &[(&[i64], f32)], k: f32) -> Vec<(i64, f32)> {
    let mut scores: HashMap<i64, (f32, usize)> = HashMap::new();
    let mut order = 0usize;
    for &(list, w) in lists {
        for (rank, &id) in list.iter().enumerate() {
            let e = scores.entry(id).or_insert_with(|| {
                order += 1;
                (0.0, order)
            });
            e.0 += w / (k + rank as f32 + 1.0);
        }
    }
    let mut v: Vec<(i64, f32, usize)> = scores.into_iter().map(|(id, (s, o))| (id, s, o)).collect();
    v.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.2.cmp(&b.2)));
    v.into_iter().map(|(id, s, _)| (id, s)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rrf_rewards_agreement() {
        let bm25 = [1i64, 2, 3];
        let dense = [3i64, 1, 4];
        let fused = rrf(&[&bm25, &dense], 60.0);
        let ids: Vec<i64> = fused.iter().map(|x| x.0).collect();
        assert_eq!(ids, vec![1, 3, 2, 4]);
        assert!((fused[0].1 - (1.0 / 61.0 + 1.0 / 62.0)).abs() < 1e-6);
        assert!(rrf(&[], 60.0).is_empty());
        // Down-weighting BM25 lets the dense list's top result win.
        let w = rrf_weighted(&[(&[7i64, 8], 0.5), (&[8i64, 7], 1.0)], 60.0);
        assert_eq!(w[0].0, 8);
    }
}
