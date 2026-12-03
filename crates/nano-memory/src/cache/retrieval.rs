//! Retrieval cache: query → chunk ids. An entry remembers the knowledge index version it
//! was computed on; a lookup with another version is a miss and drops the entry
//! (re-ingestion, deletion or re-embedding bump the version in `nano-knowledge`).

use super::exact::mb;
use super::key::{CacheScope, KeyHasher};
use crate::clock::{Clock, expiry};
use crate::lru::{BoundedLru, Inserted, Lookup};
use crate::stats::{Counters, Gauges, LayerStats};
use nano_core::TenantId;
use nano_core::config::CacheLayerConfig;
use serde::{Deserialize, Serialize};
use std::sync::{Arc, Mutex};

/// A retrieved fragment by reference (the text stays in the knowledge store).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChunkRef {
    pub document_id: String,
    pub chunk_id: String,
    pub score: f32,
}

/// Key of the retrieval cache.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct RetrievalKey {
    hash: [u8; 32],
    scope: Option<String>,
}

impl RetrievalKey {
    /// hash(scope, sorted collections, normalized query, k, rerank, embedder id).
    pub fn new(
        scope: &CacheScope,
        collections: &[String],
        key_text: &str,
        k: u32,
        rerank: bool,
        embedder: &str,
    ) -> Self {
        let mut cols = collections.to_vec();
        cols.sort();
        cols.dedup();
        let mut h = KeyHasher::new("retrieval/v1");
        h.scope(scope);
        for c in &cols {
            h.field("collection", c.as_bytes());
        }
        h.field("query", key_text.as_bytes());
        h.field("k", &k.to_le_bytes());
        h.field("rerank", &[u8::from(rerank)]);
        h.field("embedder", embedder.as_bytes());
        RetrievalKey { hash: h.finish(), scope: scope.tag() }
    }
}

#[derive(Debug)]
struct Entry {
    index_version: String,
    chunks: Arc<[ChunkRef]>,
    scope: Option<String>,
}

#[derive(Debug)]
pub struct RetrievalCache {
    cfg: CacheLayerConfig,
    lru: Mutex<BoundedLru<[u8; 32], Entry>>,
    counters: Counters,
    clock: Arc<dyn Clock>,
}

impl RetrievalCache {
    pub(crate) fn new(cfg: &CacheLayerConfig, clock: Arc<dyn Clock>) -> Self {
        RetrievalCache {
            cfg: cfg.clone(),
            lru: Mutex::new(BoundedLru::new(usize::try_from(cfg.max_entries).unwrap_or(usize::MAX), mb(cfg.max_mb))),
            counters: Counters::default(),
            clock,
        }
    }

    pub fn enabled(&self) -> bool {
        self.cfg.enabled
    }

    /// Chunk ids for `key` if they were computed on `index_version`.
    pub fn get(&self, key: &RetrievalKey, index_version: &str) -> Option<Arc<[ChunkRef]>> {
        if !self.cfg.enabled {
            return None;
        }
        let now = self.clock.now_ms();
        let mut lru = self.lru.lock().expect("retrieval lru");
        let outcome = match lru.get(&key.hash, now) {
            Lookup::Hit(e) if e.index_version == index_version => Ok(e.chunks.clone()),
            Lookup::Hit(_) => Err("stale"),
            Lookup::Expired => Err("expired"),
            Lookup::Miss => Err("miss"),
        };
        match outcome {
            Ok(chunks) => {
                drop(lru);
                self.counters.hit();
                Some(chunks)
            }
            Err(why) => {
                if why == "stale" {
                    lru.remove(&key.hash);
                    self.counters.invalidated(1);
                }
                drop(lru);
                if why == "expired" {
                    self.counters.expired(1);
                }
                self.counters.miss();
                None
            }
        }
    }

    pub fn put(&self, key: &RetrievalKey, index_version: &str, chunks: Vec<ChunkRef>) -> super::PutOutcome {
        if !self.cfg.enabled {
            return super::PutOutcome::Disabled;
        }
        let bytes = 96
            + index_version.len()
            + chunks.iter().map(|c| c.document_id.len() + c.chunk_id.len() + 4 + 48).sum::<usize>();
        let entry = Entry { index_version: index_version.to_string(), chunks: chunks.into(), scope: key.scope.clone() };
        let expires = expiry(self.clock.now_ms(), self.cfg.ttl_secs);
        let inserted = self.lru.lock().expect("retrieval lru").insert(key.hash, entry, bytes, expires);
        match inserted {
            Inserted::TooLarge => {
                self.counters.rejected("too_large");
                super::PutOutcome::Rejected("too_large")
            }
            Inserted::Stored { evicted, .. } => {
                self.counters.insert();
                self.counters.evicted(evicted.len());
                super::PutOutcome::Stored { evicted: evicted.len() }
            }
        }
    }

    /// Drop every entry not computed on `current_version` (eager invalidation after
    /// re-indexing; lookups also do this lazily). Returns the number dropped.
    pub fn invalidate_except(&self, current_version: &str) -> usize {
        let n = self.lru.lock().expect("retrieval lru").retain(|_, e| e.index_version == current_version).len();
        self.counters.invalidated(n);
        n
    }

    pub fn stats(&self) -> LayerStats {
        let g = {
            let l = self.lru.lock().expect("retrieval lru");
            Gauges {
                entries: l.len() as u64,
                bytes: l.bytes() as u64,
                max_entries: l.max_entries() as u64,
                max_bytes: l.max_bytes() as u64,
            }
        };
        self.counters.snapshot("retrieval", self.cfg.enabled, g)
    }

    pub(crate) fn reset_stats(&self) {
        self.counters.reset();
    }

    pub(crate) fn cleanup(&self) -> usize {
        let n = self.lru.lock().expect("retrieval lru").purge_expired(self.clock.now_ms()).len();
        self.counters.expired(n);
        n
    }

    pub(crate) fn clear(&self, tenant: Option<&TenantId>) -> usize {
        let mut lru = self.lru.lock().expect("retrieval lru");
        match tenant {
            None => lru.clear(),
            Some(t) => lru.retain(|_, e| e.scope.as_deref() != Some(t.as_str())).len(),
        }
    }
}
