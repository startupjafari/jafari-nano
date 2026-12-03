//! Cache Engine (ARCHITECTURE §6.9): five layers, each with its own TTL, size limits, LRU
//! eviction, statistics and protection against wrong reuse.
//!
//! | Layer | Key | Storage | Default |
//! |---|---|---|---|
//! | exact | hash(key text, model+rev, sampling, system prompt, knowledge version, conversation, scope) | LRU + `cache_exact` | on, deterministic classes only |
//! | prompt | — (KV prefix lives in the runtime) | none: policy + stats | `cache.prompt_cache` |
//! | retrieval | hash(scope, collections, query, k, rerank) → chunk ids, checked against the index version | LRU | on |
//! | computation | hash(scope, handler, handler version, canonical input) → output | LRU | on |
//! | semantic | embedding cosine ≥ threshold **and** all [`guards`] within one context partition | LRU + `cache_semantic` | **off** (TD-017) |
//!
//! Every method is synchronous and short; no lock is held across `.await`, so the engine
//! can call the cache from any number of tokio tasks. SQLite writes are small
//! (one row); bulk work (load, cleanup) should run in `spawn_blocking`.

pub mod computation;
pub mod exact;
pub mod guards;
pub mod key;
pub mod prompt;
pub mod retrieval;
pub mod semantic;

pub use computation::ComputationCache;
pub use exact::ExactCache;
pub use guards::{Features, Guard};
pub use key::{AnswerContext, CacheScope, ExactKey, hash_text};
pub use prompt::{PromptCachePolicy, PromptCacheStats};
pub use retrieval::{ChunkRef, RetrievalCache, RetrievalKey};
pub use semantic::{SemanticCache, SemanticHit, SemanticOutcome, SemanticQuery};

use crate::clock::Clock;
use crate::stats::LayerStats;
use crate::storage::Storage;
use guards::admissible;
use nano_core::config::CacheConfig;
use nano_core::{FinishReason, NanoResult, Response, TaskClass, TenantId};
use serde::Serialize;
use std::collections::BTreeMap;
use std::sync::Arc;

/// What the engine knows about a result when it offers it to a cache.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Admission {
    /// Task class decided by the router (`None` = unknown → not cacheable unless `cacheable`).
    pub class: Option<TaskClass>,
    /// The producer declares the result reusable although its class is not deterministic
    /// (e.g. a pure function behind a neural route). Off by default.
    pub cacheable: bool,
    pub finish_reason: Option<FinishReason>,
    /// Validation failed and the result was returned anyway (escalations exhausted).
    pub validation_failed: bool,
}

impl Admission {
    pub fn for_class(class: TaskClass) -> Self {
        Admission { class: Some(class), ..Admission::default() }
    }
}

/// Result of offering a response to a layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PutOutcome {
    /// Stored; `evicted` entries were removed to make room.
    Stored { evicted: usize },
    /// Refused by policy or guards (reason is also counted in the layer stats).
    Rejected(&'static str),
    /// The layer is disabled.
    Disabled,
}

/// Limits that `nano_core::config::CacheConfig` does not carry (yet).
#[derive(Debug, Clone, PartialEq)]
pub struct CacheOptions {
    /// Byte limit of the semantic layer's in-memory front and its table.
    /// `SemanticCacheConfig` has no `max_mb`; proposed as a contract change.
    pub semantic_max_bytes: u64,
    /// At most this many candidates above the threshold are checked by the guards.
    pub semantic_max_candidates: usize,
    /// Computations cheaper than this are not worth caching (hashing costs more).
    pub computation_min_cost_us: u64,
    /// Mirror exact / semantic entries into SQLite when a `Storage` is given.
    pub persist: bool,
}

impl Default for CacheOptions {
    fn default() -> Self {
        CacheOptions {
            semantic_max_bytes: 16 * 1024 * 1024,
            semantic_max_candidates: 4,
            computation_min_cost_us: 200,
            persist: true,
        }
    }
}

/// All cache layers of one engine.
#[derive(Debug)]
pub struct CacheEngine {
    exact: ExactCache,
    retrieval: RetrievalCache,
    computation: ComputationCache,
    prompt: PromptCachePolicy,
    semantic: SemanticCache,
}

/// Snapshot of every layer.
#[derive(Debug, Clone, Serialize)]
pub struct CacheStats {
    pub layers: Vec<LayerStats>,
    pub prompt: PromptCacheStats,
}

/// What a cleanup pass removed.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct CacheCleanupReport {
    /// Expired entries removed per layer.
    pub expired: BTreeMap<&'static str, usize>,
    /// Persisted rows deleted (expired, over the limits, or no longer in memory).
    pub persisted_pruned: usize,
    /// Last-access times written back to SQLite.
    pub touches_flushed: usize,
}

impl CacheEngine {
    /// Build all layers from the config. With `storage`, exact and semantic entries are
    /// mirrored into SQLite and reloaded (most recently used first, within the limits).
    pub fn new(config: &CacheConfig, storage: Option<Storage>, clock: Arc<dyn Clock>) -> NanoResult<Self> {
        Self::with_options(config, CacheOptions::default(), storage, clock)
    }

    pub fn with_options(
        config: &CacheConfig,
        options: CacheOptions,
        storage: Option<Storage>,
        clock: Arc<dyn Clock>,
    ) -> NanoResult<Self> {
        let storage = if options.persist { storage } else { None };
        Ok(CacheEngine {
            exact: ExactCache::new(&config.exact, storage.clone(), clock.clone())?,
            retrieval: RetrievalCache::new(&config.retrieval, clock.clone()),
            computation: ComputationCache::new(&config.computation, options.computation_min_cost_us, clock.clone()),
            prompt: PromptCachePolicy::new(config.prompt_cache),
            semantic: SemanticCache::new(&config.semantic, &options, storage, clock)?,
        })
    }

    pub fn exact(&self) -> &ExactCache {
        &self.exact
    }

    pub fn retrieval(&self) -> &RetrievalCache {
        &self.retrieval
    }

    pub fn computation(&self) -> &ComputationCache {
        &self.computation
    }

    pub fn prompt(&self) -> &PromptCachePolicy {
        &self.prompt
    }

    pub fn semantic(&self) -> &SemanticCache {
        &self.semantic
    }

    pub fn stats(&self) -> CacheStats {
        CacheStats {
            layers: vec![self.exact.stats(), self.retrieval.stats(), self.computation.stats(), self.semantic.stats()],
            prompt: self.prompt.stats(),
        }
    }

    /// Remove expired entries everywhere, flush access times, keep SQLite within limits.
    /// Call it from a timer (see [`crate::spawn_periodic_cleanup`]) or on demand.
    pub fn cleanup(&self) -> CacheCleanupReport {
        let mut r = CacheCleanupReport::default();
        let (e, p, t) = self.exact.cleanup();
        r.expired.insert("exact", e);
        r.persisted_pruned += p;
        r.touches_flushed += t;
        r.expired.insert("retrieval", self.retrieval.cleanup());
        r.expired.insert("computation", self.computation.cleanup());
        let (e, p, t) = self.semantic.cleanup();
        r.expired.insert("semantic", e);
        r.persisted_pruned += p;
        r.touches_flushed += t;
        r
    }

    /// Drop every entry of every layer (memory and SQLite). Returns the number removed.
    pub fn clear_all(&self) -> NanoResult<usize> {
        Ok(self.exact.clear(None)?
            + self.retrieval.clear(None)
            + self.computation.clear(None)
            + self.semantic.clear(None)?)
    }

    /// Drop the entries scoped to one tenant (global entries stay).
    pub fn clear_tenant(&self, tenant: &TenantId) -> NanoResult<usize> {
        Ok(self.exact.clear(Some(tenant))?
            + self.retrieval.clear(Some(tenant))
            + self.computation.clear(Some(tenant))
            + self.semantic.clear(Some(tenant))?)
    }

    pub fn reset_stats(&self) {
        self.exact.reset_stats();
        self.retrieval.reset_stats();
        self.computation.reset_stats();
        self.semantic.reset_stats();
        self.prompt.reset_stats();
    }
}

/// Response-level admission shared by exact and semantic: never cache errors (callers
/// cannot pass one), cache hits, degraded, cancelled, truncated or failed-validation
/// results, or time-dependent questions.
pub(crate) fn admit_response(
    text: &str,
    response: &Response,
    adm: &Admission,
    scope: &CacheScope,
) -> Result<(), &'static str> {
    if response.provenance.cache_layer.is_some() {
        return Err("cache_hit");
    }
    if response.provenance.degraded {
        return Err("degraded");
    }
    match adm.finish_reason {
        Some(FinishReason::Cancelled) => return Err("cancelled"),
        Some(FinishReason::Length) => return Err("truncated"),
        _ => {}
    }
    if adm.validation_failed {
        return Err("validation_failed");
    }
    if response.text().trim().is_empty() {
        return Err("empty");
    }
    let f = Features::extract(text);
    match admissible(&f) {
        Err(Guard::RelativeTime) => return Err("time_dependent"),
        Err(Guard::PersonalData) if *scope == CacheScope::Global => return Err("personal_data_global"),
        _ => {}
    }
    Ok(())
}

/// A cache hit served to the client: route `cache`, layer name in provenance, stats of
/// this lookup only (no tokens were generated).
pub(crate) fn as_hit(mut response: Response, id: &nano_core::RequestId, layer: &str, elapsed_ms: f64) -> Response {
    response.id = id.clone();
    response.provenance.route = nano_core::RouteKind::Cache;
    response.provenance.cache_layer = Some(layer.to_string());
    response.stats = nano_core::ExecStats { total_ms: elapsed_ms, ..nano_core::ExecStats::default() };
    response
}

/// Approximate heap bytes of a response (JSON size is a good proxy).
pub(crate) fn response_bytes(payload_len: usize) -> usize {
    payload_len + 160
}
