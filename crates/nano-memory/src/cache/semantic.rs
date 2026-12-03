//! Semantic cache for answers: **off by default** (TD-017, RISKS R-05).
//!
//! A stored answer is served for a new request only if all of these hold:
//! 1. the layer is enabled and the task class is in `allowed_classes`;
//! 2. neither text depends on the current time nor carries personal data;
//! 3. both requests are in the same *partition*: identical scope, mode, conversation before
//!    the task, model + revision, sampling, system prompt, knowledge version;
//! 4. the stored entry was embedded by the same embedder (id and dimension);
//! 5. cosine(query, stored) ≥ `threshold`;
//! 6. every pair guard in [`super::guards`] passes (numbers, operators, units, dates,
//!    entities, negation, antonyms, slot order, refinement, language).
//!
//! Similar wording alone is never enough: (5) without (6) is exactly the failure mode the
//! literature reports (RESEARCH §6). [`decide`] is the single decision function used both
//! here and by the calibration tool, so the calibrated behaviour is the shipped behaviour.

use super::guards::{Features, Guard, admissible, check_pair};
use super::key::{AnswerContext, CacheScope, KeyHasher, context_hash};
use super::{Admission, CacheOptions, PutOutcome, admit_response, as_hit, response_bytes};
use crate::clock::{Clock, expiry};
use crate::lexical::normalize;
use crate::lru::{BoundedLru, Inserted};
use crate::stats::{Counters, Gauges, LayerStats};
use crate::storage::{Storage, ms_from_sql, ms_to_sql};
use nano_core::config::SemanticCacheConfig;
use nano_core::{EmbedKind, Embedder, NanoError, NanoResult, NormalizedRequest, Response, TaskClass, TenantId};
use rusqlite::params;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::Instant;

type Key = [u8; 32];

/// The single decision rule: cosine ≥ threshold, then every guard.
pub fn decide(stored: &Features, query: &Features, cosine: f32, threshold: f32) -> Result<(), Guard> {
    if cosine < threshold {
        return Err(Guard::Threshold);
    }
    check_pair(stored, query)
}

/// What a lookup or store is about.
#[derive(Debug, Clone, Copy)]
pub struct SemanticQuery<'a> {
    pub request: &'a NormalizedRequest,
    pub class: TaskClass,
    pub scope: &'a CacheScope,
    pub context: &'a AnswerContext,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SemanticHit {
    /// Ready to send: route `cache`, `cache_layer = "semantic"`.
    pub response: Response,
    pub similarity: f32,
    /// The stored request text that matched (for `--explain`).
    pub matched_query: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum SemanticOutcome {
    /// Boxed: a hit carries a whole `Response`, the other variants are small.
    Hit(Box<SemanticHit>),
    /// No candidate passed. `best_similarity` is the highest cosine in the partition;
    /// `refused_by` is the guard that refused the best candidate above the threshold.
    Miss {
        best_similarity: Option<f32>,
        refused_by: Option<Guard>,
    },
    /// The request is not eligible (class not allowed, time-dependent, personal data).
    Bypassed(Guard),
    Disabled,
}

#[derive(Debug)]
struct Entry {
    partition: Key,
    scope: Option<String>,
    class: TaskClass,
    embedder: String,
    embedding: Vec<f32>,
    features: Features,
    query: String,
    response: Response,
}

#[derive(Debug)]
pub struct SemanticCache {
    cfg: SemanticCacheConfig,
    max_candidates: usize,
    allowed: HashSet<TaskClass>,
    lru: Mutex<BoundedLru<Key, Arc<Entry>>>,
    counters: Counters,
    storage: Option<Storage>,
    clock: Arc<dyn Clock>,
    touched: Mutex<HashMap<Key, u64>>,
}

fn embed_one(embedder: &dyn Embedder, text: &str) -> NanoResult<Vec<f32>> {
    let mut v = embedder
        .embed(&[text], EmbedKind::Query)?
        .pop()
        .ok_or_else(|| NanoError::Internal(format!("embedder `{}` returned no vector", embedder.id())))?;
    if v.len() != embedder.dim() {
        return Err(NanoError::Internal(format!(
            "embedder `{}` returned dim {} instead of {}",
            embedder.id(),
            v.len(),
            embedder.dim()
        )));
    }
    normalize(&mut v);
    Ok(v)
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn f32s_to_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn bytes_to_f32s(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
}

fn class_from_str(s: &str) -> Option<TaskClass> {
    TaskClass::ALL.into_iter().find(|c| c.as_str() == s)
}

impl SemanticCache {
    pub(crate) fn new(
        cfg: &SemanticCacheConfig,
        options: &CacheOptions,
        storage: Option<Storage>,
        clock: Arc<dyn Clock>,
    ) -> NanoResult<Self> {
        let max_bytes = usize::try_from(options.semantic_max_bytes).unwrap_or(usize::MAX);
        let cache = SemanticCache {
            cfg: cfg.clone(),
            max_candidates: options.semantic_max_candidates.max(1),
            allowed: cfg.allowed_classes.iter().copied().collect(),
            lru: Mutex::new(BoundedLru::new(usize::try_from(cfg.max_entries).unwrap_or(usize::MAX), max_bytes)),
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

    pub fn threshold(&self) -> f32 {
        self.cfg.threshold
    }

    fn load(&self) -> NanoResult<()> {
        let Some(st) = &self.storage else { return Ok(()) };
        let now = self.clock.now_ms();
        type Row = (Vec<u8>, Vec<u8>, Option<String>, String, String, i64, Vec<u8>, String, Vec<u8>, i64);
        let rows: Vec<Row> = st.with(|c| {
            c.execute("DELETE FROM cache_semantic WHERE expires_ms <= ?1", [ms_to_sql(now)])?;
            let mut stmt = c.prepare(
                "SELECT id, partition, scope, class, embedder, dim, embedding, query, payload, expires_ms
                 FROM cache_semantic ORDER BY last_access_ms ASC, created_ms ASC",
            )?;
            let rows = stmt
                .query_map([], |r| {
                    Ok((
                        r.get(0)?,
                        r.get(1)?,
                        r.get(2)?,
                        r.get(3)?,
                        r.get(4)?,
                        r.get(5)?,
                        r.get(6)?,
                        r.get(7)?,
                        r.get(8)?,
                        r.get(9)?,
                    ))
                })?
                .collect::<Result<Vec<Row>, _>>()?;
            Ok(rows)
        })?;
        let mut drop_keys = Vec::new();
        {
            let mut lru = self.lru.lock().expect("semantic lru");
            for (id, partition, scope, class, embedder, dim, emb, query, payload, exp) in rows {
                let (Ok(key), Ok(partition)) = (<Key>::try_from(id.as_slice()), <Key>::try_from(partition.as_slice()))
                else {
                    continue;
                };
                let embedding = bytes_to_f32s(&emb);
                let (Some(class), Ok(response)) =
                    (class_from_str(&class), serde_json::from_slice::<Response>(&payload))
                else {
                    drop_keys.push(key);
                    continue;
                };
                if embedding.len() != dim as usize {
                    drop_keys.push(key);
                    continue;
                }
                let bytes = response_bytes(payload.len()) + emb.len() + query.len() * 3;
                let features = Features::extract(&query);
                let entry = Entry { partition, scope, class, embedder, embedding, features, query, response };
                match lru.insert(key, Arc::new(entry), bytes, ms_from_sql(exp)) {
                    Inserted::Stored { evicted, .. } => drop_keys.extend(evicted.into_iter().map(|e| e.0)),
                    Inserted::TooLarge => drop_keys.push(key),
                }
            }
        }
        self.delete_rows(&drop_keys);
        Ok(())
    }

    /// Find a stored answer that may be reused for `q`. Embedding happens outside any lock;
    /// the scan holds the lock for a brute-force pass over at most `max_entries` vectors.
    pub fn lookup(&self, q: &SemanticQuery<'_>, embedder: &dyn Embedder) -> NanoResult<SemanticOutcome> {
        if !self.cfg.enabled {
            return Ok(SemanticOutcome::Disabled);
        }
        let started = Instant::now();
        if !self.allowed.contains(&q.class) {
            self.counters.rejected(Guard::Class.as_str());
            return Ok(SemanticOutcome::Bypassed(Guard::Class));
        }
        let features = Features::extract(&q.request.text);
        if let Err(g) = admissible(&features) {
            self.counters.rejected(g.as_str());
            return Ok(SemanticOutcome::Bypassed(g));
        }
        let partition = context_hash(q.request, q.scope, q.context);
        let emb = embed_one(embedder, &q.request.text)?;
        let now = self.clock.now_ms();
        let mut best: Option<f32> = None;
        let mut candidates: Vec<(f32, Key, Arc<Entry>)> = {
            let lru = self.lru.lock().expect("semantic lru");
            let mut c = Vec::new();
            for (k, e, exp) in lru.iter() {
                if exp <= now || e.partition != partition || e.class != q.class {
                    continue;
                }
                if e.embedder != embedder.id() || e.embedding.len() != emb.len() {
                    continue;
                }
                let sim = dot(&e.embedding, &emb);
                best = Some(best.map_or(sim, |b: f32| b.max(sim)));
                if sim >= self.cfg.threshold {
                    c.push((sim, *k, e.clone()));
                }
            }
            c
        };
        candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
        candidates.truncate(self.max_candidates);
        let mut refused_by = None;
        for (sim, key, entry) in candidates {
            match decide(&entry.features, &features, sim, self.cfg.threshold) {
                Ok(()) => {
                    self.lru.lock().expect("semantic lru").touch(&key);
                    self.note_touch(key, now);
                    self.counters.hit();
                    let elapsed = started.elapsed().as_secs_f64() * 1000.0;
                    return Ok(SemanticOutcome::Hit(Box::new(SemanticHit {
                        response: as_hit(entry.response.clone(), &q.request.request.id, "semantic", elapsed),
                        similarity: sim,
                        matched_query: entry.query.clone(),
                    })));
                }
                Err(g) => {
                    refused_by.get_or_insert(g);
                }
            }
        }
        if let Some(g) = refused_by {
            self.counters.rejected(g.as_str());
        }
        self.counters.miss();
        Ok(SemanticOutcome::Miss { best_similarity: best, refused_by })
    }

    /// Offer a response for future semantic reuse.
    pub fn put(
        &self,
        q: &SemanticQuery<'_>,
        response: &Response,
        adm: &Admission,
        embedder: &dyn Embedder,
    ) -> NanoResult<PutOutcome> {
        if !self.cfg.enabled {
            return Ok(PutOutcome::Disabled);
        }
        if !self.allowed.contains(&q.class) {
            self.counters.rejected("class_not_allowed");
            return Ok(PutOutcome::Rejected("class_not_allowed"));
        }
        if let Err(reason) = admit_response(&q.request.text, response, adm, q.scope) {
            self.counters.rejected(reason);
            return Ok(PutOutcome::Rejected(reason));
        }
        let features = Features::extract(&q.request.text);
        if let Err(g) = admissible(&features) {
            self.counters.rejected(g.as_str());
            return Ok(PutOutcome::Rejected(g.as_str()));
        }
        let Ok(payload) = serde_json::to_vec(response) else {
            self.counters.rejected("unserializable");
            return Ok(PutOutcome::Rejected("unserializable"));
        };
        let embedding = embed_one(embedder, &q.request.text)?;
        let partition = context_hash(q.request, q.scope, q.context);
        let mut h = KeyHasher::new("semantic/v1");
        h.field("partition", &partition);
        h.field("key_text", q.request.key_text.as_bytes());
        let key = h.finish();
        let emb_bytes = f32s_to_bytes(&embedding);
        let bytes = response_bytes(payload.len()) + emb_bytes.len() + q.request.text.len() * 3;
        let now = self.clock.now_ms();
        let expires = expiry(now, self.cfg.ttl_secs);
        let entry = Arc::new(Entry {
            partition,
            scope: q.scope.tag(),
            class: q.class,
            embedder: embedder.id().to_string(),
            embedding,
            features,
            query: q.request.text.clone(),
            response: response.clone(),
        });
        let inserted = self.lru.lock().expect("semantic lru").insert(key, entry.clone(), bytes, expires);
        match inserted {
            Inserted::TooLarge => {
                self.counters.rejected("too_large");
                Ok(PutOutcome::Rejected("too_large"))
            }
            Inserted::Stored { evicted, .. } => {
                self.counters.insert();
                self.counters.evicted(evicted.len());
                let evicted: Vec<Key> = evicted.into_iter().map(|e| e.0).collect();
                self.persist(key, &entry, &emb_bytes, &payload, bytes, now, expires, &evicted);
                Ok(PutOutcome::Stored { evicted: evicted.len() })
            }
        }
    }

    pub fn stats(&self) -> LayerStats {
        let g = {
            let l = self.lru.lock().expect("semantic lru");
            Gauges {
                entries: l.len() as u64,
                bytes: l.bytes() as u64,
                max_entries: l.max_entries() as u64,
                max_bytes: l.max_bytes() as u64,
            }
        };
        self.counters.snapshot("semantic", self.cfg.enabled, g)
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
        key: Key,
        e: &Entry,
        emb: &[u8],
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
                "INSERT OR REPLACE INTO cache_semantic(id, partition, scope, class, embedder, dim, embedding, query, payload,
                     bytes, created_ms, expires_ms, last_access_ms)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?11)",
                params![
                    key.as_slice(),
                    e.partition.as_slice(),
                    e.scope,
                    e.class.as_str(),
                    e.embedder,
                    e.embedding.len() as i64,
                    emb,
                    e.query,
                    payload,
                    bytes as i64,
                    ms_to_sql(now),
                    ms_to_sql(expires)
                ],
            )?;
            for k in evicted {
                tx.execute("DELETE FROM cache_semantic WHERE id = ?1", [k.as_slice()])?;
            }
            tx.commit()
        });
        if let Err(err) = res {
            tracing::warn!(error = %err, "semantic cache: persisting an entry failed");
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
                tx.execute("DELETE FROM cache_semantic WHERE id = ?1", [k.as_slice()])?;
            }
            tx.commit()
        });
        if let Err(e) = res {
            tracing::warn!(error = %e, "semantic cache: deleting rows failed");
        }
    }

    /// Returns (expired removed, persisted rows pruned, touches flushed).
    pub(crate) fn cleanup(&self) -> (usize, usize, usize) {
        let now = self.clock.now_ms();
        let expired = self.lru.lock().expect("semantic lru").purge_expired(now);
        self.counters.expired(expired.len());
        let Some(st) = &self.storage else { return (expired.len(), 0, 0) };
        let touched: Vec<(Key, u64)> = self.touched.lock().map(|mut t| t.drain().collect()).unwrap_or_default();
        let live: HashSet<Key> = self.lru.lock().expect("semantic lru").iter().map(|(k, _, _)| *k).collect();
        let res = st.with(|c| {
            let tx = c.transaction()?;
            for (k, ts) in &touched {
                tx.execute(
                    "UPDATE cache_semantic SET last_access_ms = ?2 WHERE id = ?1",
                    params![k.as_slice(), ms_to_sql(*ts)],
                )?;
            }
            let mut pruned = tx.execute("DELETE FROM cache_semantic WHERE expires_ms <= ?1", [ms_to_sql(now)])?;
            let keys: Vec<Vec<u8>> = {
                let mut stmt = tx.prepare("SELECT id FROM cache_semantic")?;
                stmt.query_map([], |r| r.get::<_, Vec<u8>>(0))?.collect::<Result<_, _>>()?
            };
            for k in keys {
                let gone = <Key>::try_from(k.as_slice()).map(|k| !live.contains(&k)).unwrap_or(true);
                if gone {
                    pruned += tx.execute("DELETE FROM cache_semantic WHERE id = ?1", [k.as_slice()])?;
                }
            }
            tx.commit()?;
            Ok(pruned)
        });
        match res {
            Ok(p) => (expired.len(), p, touched.len()),
            Err(e) => {
                tracing::warn!(error = %e, "semantic cache: cleanup of persisted rows failed");
                (expired.len(), 0, 0)
            }
        }
    }

    pub(crate) fn clear(&self, tenant: Option<&TenantId>) -> NanoResult<usize> {
        let n = {
            let mut lru = self.lru.lock().expect("semantic lru");
            match tenant {
                None => lru.clear(),
                Some(t) => lru.retain(|_, e| e.scope.as_deref() != Some(t.as_str())).len(),
            }
        };
        if let Some(st) = &self.storage {
            st.with(|c| match tenant {
                None => c.execute("DELETE FROM cache_semantic", []),
                Some(t) => c.execute("DELETE FROM cache_semantic WHERE scope = ?1", [t.as_str()]),
            })?;
        }
        Ok(n)
    }

    /// Rows currently in `cache_semantic`.
    pub fn persisted_rows(&self) -> NanoResult<u64> {
        match &self.storage {
            None => Ok(0),
            Some(st) => st
                .with(|c| c.query_row("SELECT COUNT(*) FROM cache_semantic", [], |r| r.get::<_, i64>(0)))
                .map(|n| n as u64),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::CacheEngine;
    use crate::clock::ManualClock;
    use crate::lexical::LexicalEmbedder;
    use nano_core::config::CacheConfig;
    use nano_core::normalize::normalize;
    use nano_core::{HardwareProfile, Output, Provenance, Request, RequestId, RouteKind};

    fn response(text: &str) -> Response {
        Response {
            finish_reason: None,
            id: RequestId::random(),
            output: Output::Text(text.into()),
            citations: vec![],
            provenance: Provenance {
                route: RouteKind::Neural,
                executor: "test".into(),
                model: None,
                cache_layer: None,
                decision: None,
                escalations: vec![],
                degraded: false,
            },
            stats: Default::default(),
        }
    }

    fn engine(threshold: f32) -> CacheEngine {
        let mut cfg = CacheConfig::default();
        cfg.semantic.enabled = true;
        cfg.semantic.threshold = threshold;
        cfg.semantic.allowed_classes = vec![TaskClass::ChatSimple];
        CacheEngine::new(&cfg, None, Arc::new(ManualClock::new(1_000))).unwrap()
    }

    fn req(t: &str, tenant: &str) -> NormalizedRequest {
        let mut r = Request::prompt(t);
        r.tenant = tenant.into();
        normalize(r, &HardwareProfile::B.limits())
    }

    #[test]
    fn hit_needs_similarity_and_guards() {
        let e = engine(0.85);
        let emb = LexicalEmbedder::default();
        let ctx = AnswerContext::default();
        let scope = CacheScope::tenant(&"t1".into());
        let stored = req("What is the capital of France?", "t1");
        fn q<'a>(r: &'a NormalizedRequest, scope: &'a CacheScope, ctx: &'a AnswerContext) -> SemanticQuery<'a> {
            SemanticQuery { request: r, class: TaskClass::ChatSimple, scope, context: ctx }
        }
        let put = e.semantic().put(
            &q(&stored, &scope, &ctx),
            &response("Paris"),
            &Admission::for_class(TaskClass::ChatSimple),
            &emb,
        );
        assert_eq!(put.unwrap(), PutOutcome::Stored { evicted: 0 });

        let same = req("what is the capital of France", "t1");
        let SemanticOutcome::Hit(hit) = e.semantic().lookup(&q(&same, &scope, &ctx), &emb).unwrap() else { panic!() };
        assert_eq!(hit.response.text(), "Paris");
        assert_eq!(hit.response.provenance.cache_layer.as_deref(), Some("semantic"));

        // Lexically very close, different entity: refused by the entity guard.
        let spain = req("What is the capital of Spain?", "t1");
        match e.semantic().lookup(&q(&spain, &scope, &ctx), &emb).unwrap() {
            SemanticOutcome::Miss { refused_by, best_similarity } => {
                assert!(best_similarity.unwrap() > 0.5);
                if best_similarity.unwrap() >= 0.85 {
                    assert_eq!(refused_by, Some(Guard::Entities));
                }
            }
            other => panic!("{other:?}"),
        }
        // Time-dependent and other classes are bypassed.
        let today = req("What is the capital of France today?", "t1");
        assert_eq!(
            e.semantic().lookup(&q(&today, &scope, &ctx), &emb).unwrap(),
            SemanticOutcome::Bypassed(Guard::RelativeTime)
        );
        let code = SemanticQuery { class: TaskClass::Code, ..q(&same, &scope, &ctx) };
        assert_eq!(e.semantic().lookup(&code, &emb).unwrap(), SemanticOutcome::Bypassed(Guard::Class));
    }

    #[test]
    fn partitions_isolate_tenants_and_context() {
        let e = engine(0.85);
        let emb = LexicalEmbedder::default();
        let ctx = AnswerContext::default();
        let t1 = CacheScope::tenant(&"t1".into());
        let t2 = CacheScope::tenant(&"t2".into());
        let r1 = req("What is the capital of France?", "t1");
        let adm = Admission::for_class(TaskClass::ChatSimple);
        let q1 = SemanticQuery { request: &r1, class: TaskClass::ChatSimple, scope: &t1, context: &ctx };
        e.semantic().put(&q1, &response("Paris"), &adm, &emb).unwrap();
        let r2 = req("What is the capital of France?", "t2");
        let q2 = SemanticQuery { request: &r2, class: TaskClass::ChatSimple, scope: &t2, context: &ctx };
        assert!(matches!(e.semantic().lookup(&q2, &emb).unwrap(), SemanticOutcome::Miss { best_similarity: None, .. }));
        let other_model = AnswerContext { model: Some("m2".into()), ..AnswerContext::default() };
        let q3 = SemanticQuery { context: &other_model, ..q1 };
        assert!(matches!(e.semantic().lookup(&q3, &emb).unwrap(), SemanticOutcome::Miss { best_similarity: None, .. }));
        // A different embedder never matches stored vectors.
        let other_emb = LexicalEmbedder::new(256);
        assert!(matches!(
            e.semantic().lookup(&q1, &other_emb).unwrap(),
            SemanticOutcome::Miss { best_similarity: None, .. }
        ));
        assert!(matches!(e.semantic().lookup(&q1, &emb).unwrap(), SemanticOutcome::Hit(_)));
    }

    #[test]
    fn disabled_by_default() {
        let e = CacheEngine::new(&CacheConfig::default(), None, Arc::new(ManualClock::new(0))).unwrap();
        let r = req("hi", "t");
        let ctx = AnswerContext::default();
        let s = CacheScope::Global;
        let q = SemanticQuery { request: &r, class: TaskClass::ChatSimple, scope: &s, context: &ctx };
        let emb = LexicalEmbedder::default();
        assert_eq!(e.semantic().lookup(&q, &emb).unwrap(), SemanticOutcome::Disabled);
        assert_eq!(e.semantic().put(&q, &response("x"), &Admission::default(), &emb).unwrap(), PutOutcome::Disabled);
    }
}
