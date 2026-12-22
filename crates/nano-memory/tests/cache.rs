//! Cache Engine behaviour: admission, keys, TTL, persistence, invalidation, stats, isolation.

use nano_core::config::CacheConfig;
use nano_core::normalize::normalize;
use nano_core::{
    FinishReason, GenStats, HardwareProfile, NanoError, NormalizedRequest, Output, Provenance, Request, RequestId,
    Response, RouteKind, TaskClass, TenantId,
};
use nano_memory::cache::{AnswerContext, CacheScope, ChunkRef, ExactKey, RetrievalKey};
use nano_memory::{Admission, CacheEngine, ManualClock, PutOutcome, Storage};
use std::sync::Arc;
use std::time::Duration;

fn req(text: &str, tenant: &str) -> NormalizedRequest {
    let mut r = Request::prompt(text);
    r.tenant = TenantId::new(tenant);
    normalize(r, &HardwareProfile::B.limits())
}

fn resp(text: &str) -> Response {
    Response {
        finish_reason: None,
        id: RequestId::random(),
        output: Output::Text(text.into()),
        citations: vec![],
        provenance: Provenance {
            route: RouteKind::Algorithmic,
            executor: "algo.arith".into(),
            model: None,
            cache_layer: None,
            decision: None,
            escalations: vec![],
            degraded: false,
        },
        stats: Default::default(),
    }
}

fn engine() -> (CacheEngine, Arc<ManualClock>) {
    let clock = Arc::new(ManualClock::new(1_700_000_000_000));
    (CacheEngine::new(&CacheConfig::default(), None, clock.clone()).unwrap(), clock)
}

fn key(r: &NormalizedRequest) -> ExactKey {
    ExactKey::for_request(r, &CacheScope::tenant(&r.request.tenant), &AnswerContext::default())
}

#[test]
fn exact_hit_is_marked_and_scoped() {
    let (c, _) = engine();
    let r = req("2+2", "t1");
    assert!(c.exact().get(&key(&r), &RequestId::random()).is_none());
    assert_eq!(
        c.exact().put(&r, &key(&r), &resp("4"), &Admission::for_class(TaskClass::Arith)),
        PutOutcome::Stored { evicted: 0 }
    );
    let id = RequestId::new("req-2");
    let hit = c.exact().get(&key(&req("  2+2  ", "t1")), &id).unwrap();
    assert_eq!(hit.text(), "4");
    assert_eq!(hit.id, id);
    assert_eq!(hit.provenance.route, RouteKind::Cache);
    assert_eq!(hit.provenance.cache_layer.as_deref(), Some("exact"));
    assert_eq!(hit.provenance.executor, "algo.arith");
    // Another tenant does not see it.
    let other = req("2+2", "t2");
    assert!(c.exact().get(&key(&other), &id).is_none());
    let s = c.exact().stats();
    assert_eq!((s.hits, s.misses, s.inserts, s.entries), (1, 2, 1, 1));
}

#[test]
fn exact_admission_policy() {
    let (c, _) = engine();
    let r = req("Summarize this text please", "t");
    let k = key(&r);
    let put = |resp: &Response, adm: Admission| c.exact().put(&r, &k, resp, &adm);
    // Non-deterministic class: refused unless explicitly cacheable.
    assert_eq!(
        put(&resp("x"), Admission::for_class(TaskClass::Summarize)),
        PutOutcome::Rejected("class_not_cacheable")
    );
    assert_eq!(put(&resp("x"), Admission::default()), PutOutcome::Rejected("class_not_cacheable"));
    let explicit = Admission { class: Some(TaskClass::Summarize), cacheable: true, ..Admission::default() };
    assert!(matches!(put(&resp("x"), explicit), PutOutcome::Stored { .. }));
    // Degraded, cancelled, truncated, failed validation, cache hits, empty: refused.
    let mut degraded = resp("x");
    degraded.provenance.degraded = true;
    assert_eq!(put(&degraded, Admission::for_class(TaskClass::Arith)), PutOutcome::Rejected("degraded"));
    let cancelled =
        Admission { finish_reason: Some(FinishReason::Cancelled), ..Admission::for_class(TaskClass::Arith) };
    assert_eq!(put(&resp("x"), cancelled), PutOutcome::Rejected("cancelled"));
    let truncated = Admission { finish_reason: Some(FinishReason::Length), ..Admission::for_class(TaskClass::Arith) };
    assert_eq!(put(&resp("x"), truncated), PutOutcome::Rejected("truncated"));
    let failed = Admission { validation_failed: true, ..Admission::for_class(TaskClass::Arith) };
    assert_eq!(put(&resp("x"), failed), PutOutcome::Rejected("validation_failed"));
    let mut hit = resp("x");
    hit.provenance.cache_layer = Some("exact".into());
    assert_eq!(put(&hit, Admission::for_class(TaskClass::Arith)), PutOutcome::Rejected("cache_hit"));
    assert_eq!(put(&resp("  "), Admission::for_class(TaskClass::Arith)), PutOutcome::Rejected("empty"));
    // Errors are never cached.
    let err: Result<Response, NanoError> = Err(NanoError::Timeout(5));
    assert_eq!(
        c.exact().put_result(&r, &k, &err, &Admission::for_class(TaskClass::Arith)),
        PutOutcome::Rejected("error")
    );
    // Time-dependent questions are refused even for deterministic classes.
    let today = req("What day of the week is today?", "t");
    assert_eq!(
        c.exact().put(&today, &key(&today), &resp("Monday"), &Admission::for_class(TaskClass::DateTime)),
        PutOutcome::Rejected("time_dependent")
    );
    let fixed = req("What day of the week was 1 May 2024?", "t");
    assert!(matches!(
        c.exact().put(&fixed, &key(&fixed), &resp("Wednesday"), &Admission::for_class(TaskClass::DateTime)),
        PutOutcome::Stored { .. }
    ));
    // Personal data never goes to the global scope.
    let pii = req("My phone is +7 912 345 67 89, format it", "t");
    let gk = ExactKey::for_request(&pii, &CacheScope::Global, &AnswerContext::default());
    assert_eq!(
        c.exact().put(&pii, &gk, &resp("x"), &Admission::for_class(TaskClass::TextTransform)),
        PutOutcome::Rejected("personal_data_global")
    );
    let reasons = c.exact().stats().rejection_reasons;
    assert_eq!(reasons["class_not_cacheable"], 2);
    assert_eq!(reasons["time_dependent"], 1);
}

#[test]
fn exact_ttl_and_limits() {
    let mut cfg = CacheConfig::default();
    cfg.exact.ttl_secs = 60;
    cfg.exact.max_entries = 10;
    let clock = Arc::new(ManualClock::new(0));
    let c = CacheEngine::new(&cfg, None, clock.clone()).unwrap();
    let r = req("1+1", "t");
    c.exact().put(&r, &key(&r), &resp("2"), &Admission::for_class(TaskClass::Arith));
    clock.advance_secs(59);
    assert!(c.exact().get(&key(&r), &RequestId::random()).is_some());
    clock.advance_secs(1);
    assert!(c.exact().get(&key(&r), &RequestId::random()).is_none());
    assert_eq!(c.exact().stats().expirations, 1);
    for i in 0..25 {
        let r = req(&format!("{i}+1"), "t");
        c.exact().put(&r, &key(&r), &resp("x"), &Admission::for_class(TaskClass::Arith));
    }
    let s = c.exact().stats();
    assert_eq!(s.entries, 10);
    assert_eq!(s.evictions, 15);
    // The most recent entry survives, the oldest is gone.
    assert!(c.exact().get(&key(&req("24+1", "t")), &RequestId::random()).is_some());
    assert!(c.exact().get(&key(&req("0+1", "t")), &RequestId::random()).is_none());
    // Cleanup purges expired entries.
    clock.advance_secs(61);
    assert_eq!(c.cleanup().expired["exact"], 10);
    assert_eq!(c.exact().stats().entries, 0);
}

#[test]
fn exact_persists_and_reloads_within_limits() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("nano.db");
    let clock = Arc::new(ManualClock::new(1_700_000_000_000));
    let mut cfg = CacheConfig::default();
    cfg.exact.max_entries = 50;
    {
        let c = CacheEngine::new(&cfg, Some(Storage::open(&path).unwrap()), clock.clone()).unwrap();
        for i in 0..80 {
            clock.advance_ms(1);
            let r = req(&format!("{i}*3"), "t");
            c.exact().put(&r, &key(&r), &resp(&format!("{}", i * 3)), &Admission::for_class(TaskClass::Arith));
        }
        assert_eq!(c.exact().persisted_rows().unwrap(), 50, "table mirrors the in-memory front");
        // Touch an old entry so it is most recent at reload.
        assert!(c.exact().get(&key(&req("30*3", "t")), &RequestId::random()).is_some());
        clock.advance_ms(1);
        assert_eq!(c.cleanup().touches_flushed, 1);
    }
    // Reload with a smaller limit: only the most recently used survive.
    cfg.exact.max_entries = 5;
    let c = CacheEngine::new(&cfg, Some(Storage::open(&path).unwrap()), clock.clone()).unwrap();
    assert_eq!(c.exact().stats().entries, 5);
    assert_eq!(c.exact().persisted_rows().unwrap(), 5);
    let hit = c.exact().get(&key(&req("30*3", "t")), &RequestId::random()).unwrap();
    assert_eq!(hit.text(), "90");
    assert!(c.exact().get(&key(&req("79*3", "t")), &RequestId::random()).is_some());
    assert!(c.exact().get(&key(&req("40*3", "t")), &RequestId::random()).is_none());
    // clear_tenant removes rows too.
    assert_eq!(c.clear_tenant(&TenantId::new("t")).unwrap(), 5);
    assert_eq!(c.exact().persisted_rows().unwrap(), 0);
}

#[test]
fn retrieval_is_invalidated_by_index_version() {
    let (c, _) = engine();
    let scope = CacheScope::tenant(&TenantId::local());
    let k = RetrievalKey::new(&scope, &["notes".into()], "baikal depth", 5, false, "static-v1");
    let chunks = vec![ChunkRef { document_id: "d1".into(), chunk_id: "c3".into(), score: 0.8 }];
    c.retrieval().put(&k, "kn:1", chunks.clone());
    assert_eq!(&*c.retrieval().get(&k, "kn:1").unwrap(), chunks.as_slice());
    // Index changed: miss, entry dropped, counted as invalidation.
    assert!(c.retrieval().get(&k, "kn:2").is_none());
    assert!(c.retrieval().get(&k, "kn:1").is_none());
    let s = c.retrieval().stats();
    assert_eq!((s.hits, s.misses, s.invalidations), (1, 2, 1));
    // Different k / collections / embedder → different key.
    assert_ne!(k, RetrievalKey::new(&scope, &["notes".into()], "baikal depth", 3, false, "static-v1"));
    assert_ne!(k, RetrievalKey::new(&scope, &["docs".into()], "baikal depth", 5, false, "static-v1"));
    assert_ne!(k, RetrievalKey::new(&scope, &["notes".into()], "baikal depth", 5, false, "e5-small"));
    c.retrieval().put(&k, "kn:3", chunks.clone());
    assert_eq!(c.retrieval().invalidate_except("kn:4"), 1);
}

#[test]
fn computation_cache_skips_cheap_and_type_mismatch() {
    let (c, _) = engine();
    let g = CacheScope::Global;
    let input = ("2024-05-01", "2024-12-31");
    assert_eq!(
        c.computation().put(&g, "datetime.diff", "1", &input, &244u32, Duration::from_micros(5)),
        PutOutcome::Rejected("too_cheap")
    );
    assert!(matches!(
        c.computation().put(&g, "datetime.diff", "1", &input, &244u32, Duration::from_millis(2)),
        PutOutcome::Stored { .. }
    ));
    assert_eq!(c.computation().get::<_, u32>(&g, "datetime.diff", "1", &input), Some(244));
    // A new handler version is a different key.
    assert_eq!(c.computation().get::<_, u32>(&g, "datetime.diff", "2", &input), None);
    // Wrong output type is never served.
    assert_eq!(c.computation().get::<_, String>(&g, "datetime.diff", "1", &input), None);
    let mut runs = 0;
    for _ in 0..3 {
        let v: u64 = c
            .computation()
            .get_or_compute(&g, "slow.fib", "1", &30u32, || {
                runs += 1;
                std::thread::sleep(Duration::from_millis(1));
                Ok(832_040)
            })
            .unwrap();
        assert_eq!(v, 832_040);
    }
    assert_eq!(runs, 1);
    let err = c.computation().get_or_compute::<_, u64, _>(&g, "slow.fail", "1", &1u32, || Err(NanoError::Timeout(1)));
    assert!(err.is_err());
    assert_eq!(c.computation().get::<_, u64>(&g, "slow.fail", "1", &1u32), None);
}

#[test]
fn prompt_cache_is_policy_and_stats_only() {
    let cfg = CacheConfig { prompt_cache: true, ..CacheConfig::default() };
    let c = CacheEngine::new(&cfg, None, Arc::new(ManualClock::new(0))).unwrap();
    assert!(c.prompt().cache_prompt());
    c.prompt().record(&GenStats { prompt_tokens: 1000, cached_tokens: 900, ..GenStats::default() });
    c.prompt().record(&GenStats { prompt_tokens: 1000, cached_tokens: 0, ..GenStats::default() });
    let s = c.stats().prompt;
    assert_eq!((s.requests, s.requests_with_reuse, s.cached_tokens), (2, 1, 900));
    assert!((s.reuse_ratio - 0.45).abs() < 1e-9);
    let off_cfg = CacheConfig { prompt_cache: false, ..CacheConfig::default() };
    let off = CacheEngine::new(&off_cfg, None, Arc::new(ManualClock::new(1_700_000_000_000))).unwrap();
    assert!(!off.prompt().cache_prompt());
}

#[test]
fn clear_all_and_disabled_layers() {
    let mut cfg = CacheConfig::default();
    cfg.exact.enabled = false;
    let c = CacheEngine::new(&cfg, None, Arc::new(ManualClock::new(0))).unwrap();
    let r = req("1+1", "t");
    assert_eq!(c.exact().put(&r, &key(&r), &resp("2"), &Admission::for_class(TaskClass::Arith)), PutOutcome::Disabled);
    assert!(c.exact().get(&key(&r), &RequestId::random()).is_none());
    assert_eq!(c.exact().stats().misses, 0, "a disabled layer records nothing");
    c.computation().put(&CacheScope::Global, "h", "1", &1, &2, Duration::from_secs(1));
    assert_eq!(c.clear_all().unwrap(), 1);
    let stats = c.stats();
    assert_eq!(stats.layers.len(), 4);
    assert!(stats.layers.iter().all(|l| l.entries == 0));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_lookups_and_puts() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<CacheEngine>();
    let mut cfg = CacheConfig::default();
    cfg.exact.max_entries = 100;
    let dir = tempfile::tempdir().unwrap();
    let st = Storage::open(&dir.path().join("nano.db")).unwrap();
    let c = Arc::new(CacheEngine::new(&cfg, Some(st), Arc::new(nano_memory::SystemClock)).unwrap());
    let mut hs = Vec::new();
    for task in 0..16 {
        let c = c.clone();
        hs.push(tokio::spawn(async move {
            for i in 0..200 {
                let r = req(&format!("{}+{}", task, i % 50), "t");
                let k = key(&r);
                if c.exact().get(&k, &RequestId::random()).is_none() {
                    c.exact().put(&r, &k, &resp("x"), &Admission::for_class(TaskClass::Arith));
                }
                if i % 50 == 0 {
                    tokio::task::yield_now().await;
                }
            }
        }));
    }
    for h in hs {
        h.await.unwrap();
    }
    let s = c.exact().stats();
    assert!(s.entries <= 100);
    assert_eq!(s.hits + s.misses, 16 * 200);
    c.cleanup();
    assert!(c.exact().persisted_rows().unwrap() <= 100);
}
