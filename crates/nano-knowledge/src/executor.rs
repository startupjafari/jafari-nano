//! `RetrievalExecutor`: the RETRIEVAL route (`StepKind::Retrieval`) on top of
//! [`KnowledgeStore`]. Output: `Output::Chunks(Vec<Citation>)`.

use crate::search::{SearchMode, SearchOptions};
use crate::store::KnowledgeStore;
use async_trait::async_trait;
use nano_core::{ExecCtx, Executor, NanoError, NanoResult, Output, RouteKind, Step, StepKind, StepOutput};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct RetrievalExecutor {
    store: Arc<KnowledgeStore>,
    mode: SearchMode,
    candidates: usize,
    min_dense_score: f32,
}

/// Default dense-similarity floor for the RETRIEVAL route (see `docs/phases/PHASE-7.md`:
/// calibrated on the RU/EN eval set with the static embedder).
pub const DEFAULT_MIN_DENSE_SCORE: f32 = 0.30;

impl RetrievalExecutor {
    pub fn new(store: Arc<KnowledgeStore>) -> Self {
        RetrievalExecutor { store, mode: SearchMode::Hybrid, candidates: 50, min_dense_score: DEFAULT_MIN_DENSE_SCORE }
    }

    /// Dense-similarity floor below which a chunk is not considered relevant.
    pub fn with_min_dense_score(mut self, score: f32) -> Self {
        self.min_dense_score = score;
        self
    }

    /// Force a retrieval mode (benchmarks, A/B).
    pub fn with_mode(mut self, mode: SearchMode) -> Self {
        self.mode = mode;
        self
    }

    pub fn store(&self) -> &Arc<KnowledgeStore> {
        &self.store
    }
}

#[async_trait]
impl Executor for RetrievalExecutor {
    fn route(&self) -> RouteKind {
        RouteKind::Retrieval
    }

    async fn execute(&self, step: &Step, ctx: &ExecCtx) -> NanoResult<StepOutput> {
        let t0 = Instant::now();
        let StepKind::Retrieval { k, rerank, collections } = &step.kind else {
            return Err(NanoError::InvalidInput(format!("retrieval executor got a {:?} step", step.route())));
        };
        if ctx.cancel.is_cancelled() {
            return Err(NanoError::Cancelled);
        }
        let collections =
            if collections.is_empty() { ctx.request.request.collections.clone() } else { collections.clone() };
        let opts = SearchOptions {
            k: (*k as usize).max(1),
            collections,
            mode: self.mode,
            rerank: *rerank,
            candidates: self.candidates,
            min_dense_score: self.min_dense_score,
            ..SearchOptions::default()
        };
        let query = ctx.request.text.clone();
        let tenant = ctx.request.request.tenant.clone();
        let store = self.store.clone();
        let budget_ms = step.timeout_ms.min(ctx.remaining_ms()).max(1);
        let task = tokio::task::spawn_blocking(move || store.search(&tenant, &query, &opts));
        let results = tokio::select! {
            _ = ctx.cancel.cancelled() => return Err(NanoError::Cancelled),
            r = tokio::time::timeout(Duration::from_millis(budget_ms), task) => match r {
                Err(_) => return Err(NanoError::Timeout(budget_ms)),
                Ok(Err(join)) => return Err(NanoError::Internal(format!("retrieval task failed: {join}"))),
                Ok(Ok(res)) => res?,
            },
        };
        if results.hits.is_empty() {
            return Err(NanoError::not_applicable("no matching knowledge for this request"));
        }
        let confidence = confidence(&results);
        let citations = results.hits.iter().map(|h| h.citation()).collect();
        Ok(StepOutput {
            output: Output::Chunks(citations),
            executor: format!("knowledge.{}", results.mode.as_str()),
            confidence,
            model: None,
            gen_stats: None,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

/// Heuristic, not calibrated: 1.0 when the top hit is first in both retrievers, lower
/// as the retrievers disagree. Single-retriever modes report 0.5 (no agreement signal).
fn confidence(r: &crate::search::SearchResults) -> f32 {
    let Some(top) = r.hits.first() else { return 0.0 };
    match (top.bm25_rank, top.dense_rank) {
        (Some(a), Some(b)) => (2.0 / (a + b) as f32).min(1.0),
        _ if r.mode == SearchMode::Hybrid => 0.4,
        _ => 0.5,
    }
}
