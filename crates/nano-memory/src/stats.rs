//! Per-layer hit/miss/eviction counters. Atomics, so recording never takes a lock.

use serde::Serialize;
use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Debug, Default)]
pub(crate) struct Counters {
    pub hits: AtomicU64,
    pub misses: AtomicU64,
    pub inserts: AtomicU64,
    pub evictions: AtomicU64,
    pub expirations: AtomicU64,
    /// Refused by policy or guards (not stored / not served).
    pub rejections: AtomicU64,
    /// Removed because a version they depend on changed.
    pub invalidations: AtomicU64,
    /// Rejection reasons (guard or policy name → count). Small, bounded key set.
    reasons: Mutex<BTreeMap<&'static str, u64>>,
}

impl Counters {
    pub fn hit(&self) {
        self.hits.fetch_add(1, Ordering::Relaxed);
    }
    pub fn miss(&self) {
        self.misses.fetch_add(1, Ordering::Relaxed);
    }
    pub fn insert(&self) {
        self.inserts.fetch_add(1, Ordering::Relaxed);
    }
    pub fn evicted(&self, n: usize) {
        self.evictions.fetch_add(n as u64, Ordering::Relaxed);
    }
    pub fn expired(&self, n: usize) {
        self.expirations.fetch_add(n as u64, Ordering::Relaxed);
    }
    pub fn invalidated(&self, n: usize) {
        self.invalidations.fetch_add(n as u64, Ordering::Relaxed);
    }
    pub fn rejected(&self, reason: &'static str) {
        self.rejections.fetch_add(1, Ordering::Relaxed);
        if let Ok(mut r) = self.reasons.lock() {
            *r.entry(reason).or_insert(0) += 1;
        }
    }

    pub fn reset(&self) {
        for c in [
            &self.hits,
            &self.misses,
            &self.inserts,
            &self.evictions,
            &self.expirations,
            &self.rejections,
            &self.invalidations,
        ] {
            c.store(0, Ordering::Relaxed);
        }
        if let Ok(mut r) = self.reasons.lock() {
            r.clear();
        }
    }

    pub fn snapshot(&self, layer: &'static str, enabled: bool, gauges: Gauges) -> LayerStats {
        let hits = self.hits.load(Ordering::Relaxed);
        let misses = self.misses.load(Ordering::Relaxed);
        let lookups = hits + misses;
        LayerStats {
            layer,
            enabled,
            hits,
            misses,
            hit_rate: if lookups == 0 { 0.0 } else { hits as f64 / lookups as f64 },
            inserts: self.inserts.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
            expirations: self.expirations.load(Ordering::Relaxed),
            rejections: self.rejections.load(Ordering::Relaxed),
            invalidations: self.invalidations.load(Ordering::Relaxed),
            rejection_reasons: self
                .reasons
                .lock()
                .map(|r| r.iter().map(|(k, v)| (k.to_string(), *v)).collect())
                .unwrap_or_default(),
            entries: gauges.entries,
            bytes: gauges.bytes,
            max_entries: gauges.max_entries,
            max_bytes: gauges.max_bytes,
        }
    }
}

/// Current size of a layer's in-memory front.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Gauges {
    pub entries: u64,
    pub bytes: u64,
    pub max_entries: u64,
    pub max_bytes: u64,
}

/// Snapshot of one cache layer (exposed by `jafari-nano cache stats` and `/metrics`).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LayerStats {
    pub layer: &'static str,
    pub enabled: bool,
    pub hits: u64,
    pub misses: u64,
    /// hits / (hits + misses); 0 when there were no lookups.
    pub hit_rate: f64,
    pub inserts: u64,
    /// Removed to respect `max_entries` / `max_bytes` (LRU).
    pub evictions: u64,
    /// Removed because their TTL elapsed.
    pub expirations: u64,
    /// Refused by policy or guards.
    pub rejections: u64,
    /// Removed because a version they depend on (knowledge index, handler) changed.
    pub invalidations: u64,
    pub rejection_reasons: BTreeMap<String, u64>,
    pub entries: u64,
    pub bytes: u64,
    pub max_entries: u64,
    pub max_bytes: u64,
}
