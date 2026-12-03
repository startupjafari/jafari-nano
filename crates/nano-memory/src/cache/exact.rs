//! Exact cache: identical normalized request + identical context → stored response.
//!
//! Admission (see [`super::admit_response`]): only deterministic classes
//! (`TaskClass::is_deterministic`) or responses explicitly marked cacheable; never errors,
//! cache hits, degraded / cancelled / truncated / failed-validation results or
//! time-dependent questions. Entries live in a bounded LRU and are mirrored into
//! `cache_exact` so a restart keeps the hot set.

use super::key::ExactKey;
use super::{Admission, PutOutcome, admit_response, as_hit, response_bytes};
use crate::clock::{Clock, expiry};
use crate::lru::{BoundedLru, Inserted, Lookup};
use crate::stats::{Counters, Gauges, LayerStats};
use crate::storage::{Storage, ms_from_sql, ms_to_sql};
use nano_core::config::CacheLayerConfig;
use nano_core::{NanoResult, NormalizedRequest, RequestId, Response, TaskClass, TenantId};
use rusqlite::params;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

#[derive(Debug)]
struct Entry {
    response: Response,
    scope: Option<String>,
}

type Key = [u8; 32];

#[derive(Debug)]
pub struct ExactCache {
    cfg: CacheLayerConfig,
    lru: Mutex<BoundedLru<Key, Arc<Entry>>>,
    counters: Counters,
    storage: Option<Storage>,
    clock: Arc<dyn Clock>,
    /// Hits since the last flush (key → last access ms); bounded by `max_entries`.
    touched: Mutex<HashMap<Key, u64>>,
}

pub(crate) fn mb(v: u64) -> usize {
    usize::try_from(v.saturating_mul(1024 * 1024)).unwrap_or(usize::MAX)
}

impl ExactCache {
    pub(crate) fn new(cfg: &CacheLayerConfig, storage: Option<Storage>, clock: Arc<dyn Clock>) -> NanoResult<Self> {
        let max_entries = usize::try_from(cfg.max_entries).unwrap_or(usize::MAX);
        let cache = ExactCache {
            cfg: cfg.clone(),
            lru: Mutex::new(BoundedLru::new(max_entries, mb(cfg.max_mb))),
            counters: Counters::default(),
            storage,
            clock,
            touched: Mutex::new(HashMap::new()),
        };
        if cfg.enabled {
            cache.load()?;
        }
        Ok(cache)
    }

    pub fn enabled(&self) -> bool {
        self.cfg.enabled
    }

    /// Reload persisted entries, least recently used first, so the LRU order survives and
    /// anything beyond the current limits is evicted (and deleted).
    fn load(&self) -> NanoResult<()> {
        let Some(st) = &self.storage else { return Ok(()) };
        let now = self.clock.now_ms();
        let rows = st.with(|c| {
            c.execute("DELETE FROM cache_exact WHERE expires_ms <= ?1", [ms_to_sql(now)])?;
            let mut stmt = c.prepare(
                "SELECT key, scope, payload, expires_ms FROM cache_exact ORDER BY last_access_ms ASC, created_ms ASC",
            )?;
            let rows = stmt
                .query_map([], |r| {
                    Ok((
                        r.get::<_, Vec<u8>>(0)?,
                        r.get::<_, Option<String>>(1)?,
                        r.get::<_, Vec<u8>>(2)?,
                        r.get::<_, i64>(3)?,
                    ))
                })?
                .collect::<Result<Vec<_>, _>>()?;
            Ok(rows)
        })?;
        let mut drop_keys = Vec::new();
        {
            let mut lru = self.lru.lock().expect("exact lru");
            for (k, scope, payload, exp) in rows {
                let Ok(key) = <Key>::try_from(k.as_slice()) else { continue };
                let Ok(response) = serde_json::from_slice::<Response>(&payload) else {
                    drop_keys.push(key);
                    continue;
                };
                let bytes = response_bytes(payload.len());
                match lru.insert(key, Arc::new(Entry { response, scope }), bytes, ms_from_sql(exp)) {
                    Inserted::Stored { evicted, .. } => drop_keys.extend(evicted.into_iter().map(|e| e.0)),
                    Inserted::TooLarge => drop_keys.push(key),
                }
            }
        }
        self.delete_rows(&drop_keys);
        Ok(())
    }

    /// Look up; a hit is returned ready to send (route `cache`, `cache_layer = "exact"`).
    pub fn get(&self, key: &ExactKey, request_id: &RequestId) -> Option<Response> {
        if !self.cfg.enabled {
            return None;
        }
        let started = Instant::now();
        let now = self.clock.now_ms();
        let found = {
            let mut lru = self.lru.lock().expect("exact lru");
            match lru.get(&key.hash, now) {
                Lookup::Hit(e) => Ok(e.clone()),
                Lookup::Expired => Err(true),
                Lookup::Miss => Err(false),
            }
        };
        match found {
            Ok(entry) => {
                self.counters.hit();
                self.note_touch(key.hash, now);
                Some(as_hit(entry.response.clone(), request_id, "exact", started.elapsed().as_secs_f64() * 1000.0))
            }
            Err(expired) => {
                if expired {
                    self.counters.expired(1);
                    self.delete_rows(&[key.hash]);
                }
                self.counters.miss();
                None
            }
        }
    }

    /// Offer a response. Errors are not representable here; use [`ExactCache::put_result`]
    /// to pass a `NanoResult` directly.
    pub fn put(&self, req: &NormalizedRequest, key: &ExactKey, response: &Response, adm: &Admission) -> PutOutcome {
        if !self.cfg.enabled {
            return PutOutcome::Disabled;
        }
        let deterministic = adm.class.is_some_and(TaskClass::is_deterministic);
        if !deterministic && !adm.cacheable {
            self.counters.rejected("class_not_cacheable");
            return PutOutcome::Rejected("class_not_cacheable");
        }
        let scope = match &key.scope {
            Some(t) => super::CacheScope::Tenant(TenantId::new(t.clone())),
            None => super::CacheScope::Global,
        };
        if let Err(reason) = admit_response(&req.text, response, adm, &scope) {
            self.counters.rejected(reason);
            return PutOutcome::Rejected(reason);
        }
        let payload = match serde_json::to_vec(response) {
            Ok(p) => p,
            Err(_) => {
                self.counters.rejected("unserializable");
                return PutOutcome::Rejected("unserializable");
            }
        };
        let bytes = response_bytes(payload.len());
        let now = self.clock.now_ms();
        let expires = expiry(now, self.cfg.ttl_secs);
        let entry = Arc::new(Entry { response: response.clone(), scope: key.scope.clone() });
        let inserted = self.lru.lock().expect("exact lru").insert(key.hash, entry, bytes, expires);
        match inserted {
            Inserted::TooLarge => {
                self.counters.rejected("too_large");
                PutOutcome::Rejected("too_large")
            }
            Inserted::Stored { evicted, .. } => {
                self.counters.insert();
                self.counters.evicted(evicted.len());
                let evicted_keys: Vec<Key> = evicted.into_iter().map(|e| e.0).collect();
                self.persist(key, adm.class, &payload, bytes, now, expires, &evicted_keys);
                PutOutcome::Stored { evicted: evicted_keys.len() }
            }
        }
    }

    /// Like [`ExactCache::put`] but takes the engine's result; errors are never cached.
    pub fn put_result(
        &self,
        req: &NormalizedRequest,
        key: &ExactKey,
        result: &NanoResult<Response>,
        adm: &Admission,
    ) -> PutOutcome {
        match result {
            Ok(r) => self.put(req, key, r, adm),
            Err(_) if !self.cfg.enabled => PutOutcome::Disabled,
            Err(_) => {
                self.counters.rejected("error");
                PutOutcome::Rejected("error")
            }
        }
    }

    pub fn remove(&self, key: &ExactKey) -> bool {
        let removed = self.lru.lock().expect("exact lru").remove(&key.hash).is_some();
        self.delete_rows(&[key.hash]);
        removed
    }

    pub fn stats(&self) -> LayerStats {
        let g = {
            let l = self.lru.lock().expect("exact lru");
            Gauges {
                entries: l.len() as u64,
                bytes: l.bytes() as u64,
                max_entries: l.max_entries() as u64,
                max_bytes: l.max_bytes() as u64,
            }
        };
        self.counters.snapshot("exact", self.cfg.enabled, g)
    }

    pub(crate) fn reset_stats(&self) {
        self.counters.reset();
    }

    fn note_touch(&self, key: Key, now: u64) {
        if self.storage.is_none() {
            return;
        }
        if let Ok(mut t) = self.touched.lock()
            && (t.len() < self.cfg.max_entries as usize || t.contains_key(&key))
        {
            t.insert(key, now);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn persist(
        &self,
        key: &ExactKey,
        class: Option<TaskClass>,
        payload: &[u8],
        bytes: usize,
        now: u64,
        expires: u64,
        evicted: &[Key],
    ) {
        let Some(st) = &self.storage else { return };
        let res = st.with(|c| {
            let tx = c.transaction()?;
            tx.execute(
                "INSERT OR REPLACE INTO cache_exact(key, scope, class, payload, bytes, created_ms, expires_ms, last_access_ms)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?6)",
                params![
                    key.hash.as_slice(),
                    key.scope,
                    class.map(|c| c.as_str()),
                    payload,
                    bytes as i64,
                    ms_to_sql(now),
                    ms_to_sql(expires)
                ],
            )?;
            for k in evicted {
                tx.execute("DELETE FROM cache_exact WHERE key = ?1", [k.as_slice()])?;
            }
            tx.commit()
        });
        if let Err(e) = res {
            tracing::warn!(error = %e, "exact cache: persisting an entry failed");
        }
    }

    fn delete_rows(&self, keys: &[Key]) {
        let Some(st) = &self.storage else { return };
        if keys.is_empty() {
            return;
        }
        let res = st.with(|c| {
            let tx = c.transaction()?;
            for k in keys {
                tx.execute("DELETE FROM cache_exact WHERE key = ?1", [k.as_slice()])?;
            }
            tx.commit()
        });
        if let Err(e) = res {
            tracing::warn!(error = %e, "exact cache: deleting rows failed");
        }
    }

    /// Returns (expired removed, persisted rows pruned, touches flushed).
    pub(crate) fn cleanup(&self) -> (usize, usize, usize) {
        let now = self.clock.now_ms();
        let expired = self.lru.lock().expect("exact lru").purge_expired(now);
        self.counters.expired(expired.len());
        let Some(st) = &self.storage else { return (expired.len(), 0, 0) };
        let touched: Vec<(Key, u64)> = self.touched.lock().map(|mut t| t.drain().collect()).unwrap_or_default();
        let live: std::collections::HashSet<Key> =
            self.lru.lock().expect("exact lru").iter().map(|(k, _, _)| *k).collect();
        let res = st.with(|c| {
            let tx = c.transaction()?;
            for (k, ts) in &touched {
                tx.execute(
                    "UPDATE cache_exact SET last_access_ms = ?2 WHERE key = ?1",
                    params![k.as_slice(), ms_to_sql(*ts)],
                )?;
            }
            let mut pruned = tx.execute("DELETE FROM cache_exact WHERE expires_ms <= ?1", [ms_to_sql(now)])?;
            // Rows whose entry is no longer in memory (lost a race with eviction): the
            // table mirrors the in-memory front, so its size is bounded by the same limits.
            let keys: Vec<Vec<u8>> = {
                let mut stmt = tx.prepare("SELECT key FROM cache_exact")?;
                stmt.query_map([], |r| r.get::<_, Vec<u8>>(0))?.collect::<Result<_, _>>()?
            };
            for k in keys {
                let gone = <Key>::try_from(k.as_slice()).map(|k| !live.contains(&k)).unwrap_or(true);
                if gone {
                    pruned += tx.execute("DELETE FROM cache_exact WHERE key = ?1", [k.as_slice()])?;
                }
            }
            tx.commit()?;
            Ok(pruned)
        });
        match res {
            Ok(p) => (expired.len(), p, touched.len()),
            Err(e) => {
                tracing::warn!(error = %e, "exact cache: cleanup of persisted rows failed");
                (expired.len(), 0, 0)
            }
        }
    }

    /// Clear everything (`None`) or one tenant's entries.
    pub(crate) fn clear(&self, tenant: Option<&TenantId>) -> NanoResult<usize> {
        let n = {
            let mut lru = self.lru.lock().expect("exact lru");
            match tenant {
                None => lru.clear(),
                Some(t) => lru.retain(|_, e| e.scope.as_deref() != Some(t.as_str())).len(),
            }
        };
        if let Some(st) = &self.storage {
            st.with(|c| match tenant {
                None => c.execute("DELETE FROM cache_exact", []),
                Some(t) => c.execute("DELETE FROM cache_exact WHERE scope = ?1", [t.as_str()]),
            })?;
        }
        Ok(n)
    }

    /// Rows currently in `cache_exact` (for tests and `cache stats`).
    pub fn persisted_rows(&self) -> NanoResult<u64> {
        match &self.storage {
            None => Ok(0),
            Some(st) => st
                .with(|c| c.query_row("SELECT COUNT(*) FROM cache_exact", [], |r| r.get::<_, i64>(0)))
                .map(|n| n as u64),
        }
    }
}
