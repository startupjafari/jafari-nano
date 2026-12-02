//! # nano-memory
//!
//! Memory Engine and Cache Engine of Jafari Nano (Phase 8, ARCHITECTURE §6.9).
//!
//! - [`memory::MemoryStore`]: session messages, conversation summaries (extractive MMR +
//!   optional LLM [`memory::Summarizer`]), persistent facts with decay, knowledge references;
//!   TTLs, limits, cleanup, strict tenant/session isolation, can be disabled.
//! - [`cache::CacheEngine`]: exact, prompt (policy only), retrieval, computation and
//!   semantic layers, each with TTL, size limits, LRU eviction and statistics. The semantic
//!   layer is off by default and guarded (TD-017).
//! - [`calibration`]: trap-set evaluation of the semantic cache with exact confidence bounds.
//!
//! Persistence goes to the shared `nano.db` (tables `mem_*` / `cache_*`, TD-021) through
//! [`Storage`]. Nothing here starts a thread or task unless [`spawn_periodic_cleanup`] is
//! called explicitly.

pub mod cache;
pub mod calibration;
pub mod clock;
pub mod lexical;
mod lru;
pub mod memory;
mod stats;
pub mod storage;
mod text;
pub mod tokens;

pub use cache::{Admission, CacheEngine, CacheOptions, CacheStats, PutOutcome};
pub use clock::{Clock, ManualClock, SystemClock};
pub use lexical::LexicalEmbedder;
pub use memory::{MemoryContext, MemoryOptions, MemoryStore, Summarizer, SummaryInput};
pub use stats::LayerStats;
pub use storage::Storage;
pub use tokens::{HeuristicTokenCounter, TokenCounter};

use nano_core::CancellationToken;
use std::sync::Arc;
use std::time::Duration;

/// Run memory and cache cleanup every `interval` until `cancel` fires. The SQLite work runs
/// on the blocking pool, so the async runtime is never stalled. This is the only place the
/// crate spawns anything, and only when called.
pub fn spawn_periodic_cleanup(
    memory: Option<Arc<MemoryStore>>,
    cache: Option<Arc<CacheEngine>>,
    interval: Duration,
    cancel: CancellationToken,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut tick = tokio::time::interval(interval.max(Duration::from_millis(10)));
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        tick.tick().await; // the first tick fires immediately; skip it
        loop {
            tokio::select! {
                _ = cancel.cancelled() => break,
                _ = tick.tick() => {}
            }
            let (m, c) = (memory.clone(), cache.clone());
            let res = tokio::task::spawn_blocking(move || {
                if let Some(m) = m
                    && let Err(e) = m.cleanup()
                {
                    tracing::warn!(error = %e, "memory cleanup failed");
                }
                if let Some(c) = c {
                    c.cleanup();
                }
            })
            .await;
            if let Err(e) = res {
                tracing::warn!(error = %e, "cleanup task panicked");
            }
        }
    })
}
