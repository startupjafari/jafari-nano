//! Computation cache: (handler, handler version, canonical input) → output, for expensive
//! deterministic computations (algorithmic handlers, validators, parsers).
//!
//! The canonical input is its `serde_json` encoding (struct fields in declaration order,
//! maps as `BTreeMap`); the handler version must change whenever the handler's output for
//! the same input could change. Results cheaper than `min_cost_us` are not stored: hashing
//! and copying would cost more than recomputing.

use super::PutOutcome;
use super::exact::mb;
use super::key::{CacheScope, KeyHasher};
use crate::clock::{Clock, expiry};
use crate::lru::{BoundedLru, Inserted, Lookup};
use crate::stats::{Counters, Gauges, LayerStats};
use nano_core::config::CacheLayerConfig;
use nano_core::{NanoResult, TenantId};
use serde::Serialize;
use serde::de::DeserializeOwned;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Debug)]
struct Entry {
    output: Arc<[u8]>,
    scope: Option<String>,
}

#[derive(Debug)]
pub struct ComputationCache {
    cfg: CacheLayerConfig,
    min_cost: Duration,
    lru: Mutex<BoundedLru<[u8; 32], Entry>>,
    counters: Counters,
    clock: Arc<dyn Clock>,
}

fn key_of<I: Serialize + ?Sized>(scope: &CacheScope, handler: &str, version: &str, input: &I) -> Option<[u8; 32]> {
    let canonical = serde_json::to_vec(input).ok()?;
    let mut h = KeyHasher::new("computation/v1");
    h.scope(scope);
    h.field("handler", handler.as_bytes());
    h.field("version", version.as_bytes());
    h.field("input", &canonical);
    Some(h.finish())
}

impl ComputationCache {
    pub(crate) fn new(cfg: &CacheLayerConfig, min_cost_us: u64, clock: Arc<dyn Clock>) -> Self {
        ComputationCache {
            cfg: cfg.clone(),
            min_cost: Duration::from_micros(min_cost_us),
            lru: Mutex::new(BoundedLru::new(usize::try_from(cfg.max_entries).unwrap_or(usize::MAX), mb(cfg.max_mb))),
            counters: Counters::default(),
            clock,
        }
    }

    pub fn enabled(&self) -> bool {
        self.cfg.enabled
    }

    pub fn get<I: Serialize + ?Sized, T: DeserializeOwned>(
        &self,
        scope: &CacheScope,
        handler: &str,
        version: &str,
        input: &I,
    ) -> Option<T> {
        if !self.cfg.enabled {
            return None;
        }
        let key = key_of(scope, handler, version, input)?;
        let now = self.clock.now_ms();
        let found = {
            let mut lru = self.lru.lock().expect("computation lru");
            match lru.get(&key, now) {
                Lookup::Hit(e) => Ok(e.output.clone()),
                Lookup::Expired => Err(true),
                Lookup::Miss => Err(false),
            }
        };
        match found {
            Ok(bytes) => match serde_json::from_slice(&bytes) {
                Ok(v) => {
                    self.counters.hit();
                    Some(v)
                }
                Err(_) => {
                    // Same key, different output type: a caller bug; never serve it.
                    self.counters.rejected("type_mismatch");
                    self.counters.miss();
                    None
                }
            },
            Err(expired) => {
                if expired {
                    self.counters.expired(1);
                }
                self.counters.miss();
                None
            }
        }
    }

    /// Store `output` if computing it took at least `min_cost_us`.
    pub fn put<I: Serialize + ?Sized, T: Serialize>(
        &self,
        scope: &CacheScope,
        handler: &str,
        version: &str,
        input: &I,
        output: &T,
        cost: Duration,
    ) -> PutOutcome {
        if !self.cfg.enabled {
            return PutOutcome::Disabled;
        }
        if cost < self.min_cost {
            self.counters.rejected("too_cheap");
            return PutOutcome::Rejected("too_cheap");
        }
        let (Some(key), Ok(bytes)) = (key_of(scope, handler, version, input), serde_json::to_vec(output)) else {
            self.counters.rejected("unserializable");
            return PutOutcome::Rejected("unserializable");
        };
        let size = bytes.len() + 32 + 96;
        let entry = Entry { output: bytes.into(), scope: scope.tag() };
        let expires = expiry(self.clock.now_ms(), self.cfg.ttl_secs);
        let inserted = self.lru.lock().expect("computation lru").insert(key, entry, size, expires);
        match inserted {
            Inserted::TooLarge => {
                self.counters.rejected("too_large");
                PutOutcome::Rejected("too_large")
            }
            Inserted::Stored { evicted, .. } => {
                self.counters.insert();
                self.counters.evicted(evicted.len());
                PutOutcome::Stored { evicted: evicted.len() }
            }
        }
    }

    /// Return the cached output or run `compute` (timed) and offer its result. Errors are
    /// returned and never cached.
    pub fn get_or_compute<I, T, F>(
        &self,
        scope: &CacheScope,
        handler: &str,
        version: &str,
        input: &I,
        compute: F,
    ) -> NanoResult<T>
    where
        I: Serialize + ?Sized,
        T: Serialize + DeserializeOwned,
        F: FnOnce() -> NanoResult<T>,
    {
        if let Some(v) = self.get(scope, handler, version, input) {
            return Ok(v);
        }
        let started = Instant::now();
        let out = compute()?;
        self.put(scope, handler, version, input, &out, started.elapsed());
        Ok(out)
    }

    pub fn stats(&self) -> LayerStats {
        let g = {
            let l = self.lru.lock().expect("computation lru");
            Gauges {
                entries: l.len() as u64,
                bytes: l.bytes() as u64,
                max_entries: l.max_entries() as u64,
                max_bytes: l.max_bytes() as u64,
            }
        };
        self.counters.snapshot("computation", self.cfg.enabled, g)
    }

    pub(crate) fn reset_stats(&self) {
        self.counters.reset();
    }

    pub(crate) fn cleanup(&self) -> usize {
        let n = self.lru.lock().expect("computation lru").purge_expired(self.clock.now_ms()).len();
        self.counters.expired(n);
        n
    }

    pub(crate) fn clear(&self, tenant: Option<&TenantId>) -> usize {
        let mut lru = self.lru.lock().expect("computation lru");
        match tenant {
            None => lru.clear(),
            Some(t) => lru.retain(|_, e| e.scope.as_deref() != Some(t.as_str())).len(),
        }
    }
}
