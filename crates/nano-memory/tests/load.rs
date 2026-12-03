//! Exit criterion "limits hold under load": insert far more than every limit allows and
//! check entry counts, byte totals, persisted rows and eviction statistics.

use nano_core::config::{CacheConfig, MemoryConfig};
use nano_core::normalize::normalize;
use nano_core::{
    HardwareProfile, Message, NormalizedRequest, Output, Provenance, Request, RequestId, Response, RouteKind,
    SessionId, TaskClass, TenantId,
};
use nano_memory::cache::{AnswerContext, CacheScope, ChunkRef, ExactKey, RetrievalKey, SemanticQuery};
use nano_memory::{Admission, CacheEngine, CacheOptions, LexicalEmbedder, ManualClock, MemoryStore, Storage};
use std::sync::Arc;
use std::time::Duration;

fn req(text: &str) -> NormalizedRequest {
    normalize(Request::prompt(text), &HardwareProfile::B.limits())
}

fn resp(text: String) -> Response {
    Response {
        finish_reason: None,
        id: RequestId::random(),
        output: Output::Text(text),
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

#[test]
fn cache_limits_hold_under_load() {
    let mut cfg = CacheConfig::default();
    cfg.exact.max_entries = 1_000;
    cfg.exact.max_mb = 1;
    cfg.retrieval.max_entries = 500;
    cfg.retrieval.max_mb = 1;
    cfg.computation.max_entries = 300;
    cfg.computation.max_mb = 1;
    cfg.semantic.enabled = true;
    cfg.semantic.max_entries = 400;
    cfg.semantic.threshold = 0.9;
    cfg.semantic.allowed_classes = vec![TaskClass::ChatSimple];
    let opts = CacheOptions { semantic_max_bytes: 512 * 1024, ..CacheOptions::default() };
    let dir = tempfile::tempdir().unwrap();
    let st = Storage::open(&dir.path().join("nano.db")).unwrap();
    let clock = Arc::new(ManualClock::new(1_700_000_000_000));
    let c = CacheEngine::with_options(&cfg, opts, Some(st.clone()), clock.clone()).unwrap();
    let emb = LexicalEmbedder::default();
    let scope = CacheScope::tenant(&TenantId::local());
    let ctx = AnswerContext::default();
    let n_exact = 20_000u64;
    for i in 0..n_exact {
        clock.advance_ms(1);
        let r = req(&format!("compute {i} * 17"));
        let k = ExactKey::for_request(&r, &scope, &ctx);
        // Varying payload sizes (0.2–2 KiB) so the byte limit binds, not only the count.
        let payload = "y".repeat(200 + (i as usize * 37) % 1800);
        c.exact().put(&r, &k, &resp(payload), &Admission::for_class(TaskClass::Arith));
    }
    for i in 0..10_000u32 {
        let k = RetrievalKey::new(&scope, &["c".into()], &format!("query {i}"), 5, false, "e");
        let chunks = (0..5)
            .map(|j| ChunkRef { document_id: format!("doc{i}"), chunk_id: format!("c{j}"), score: 0.5 })
            .collect();
        c.retrieval().put(&k, "kn:1", chunks);
        c.computation().put(&CacheScope::Global, "h", "1", &i, &vec![i; 64], Duration::from_millis(1));
    }
    let n_sem = 3_000u64;
    for i in 0..n_sem {
        let r = req(&format!("Tell me fact number {i} about the river Volga and its tributaries"));
        let q = SemanticQuery { request: &r, class: TaskClass::ChatSimple, scope: &scope, context: &ctx };
        c.semantic().put(&q, &resp(format!("answer {i}")), &Admission::for_class(TaskClass::ChatSimple), &emb).unwrap();
    }
    c.cleanup();

    for l in c.stats().layers {
        println!(
            "{:<12} entries {:>5}/{:<5} bytes {:>8}/{:<8} inserts {:>6} evictions {:>6}",
            l.layer, l.entries, l.max_entries, l.bytes, l.max_bytes, l.inserts, l.evictions
        );
        assert!(l.entries <= l.max_entries, "{}: {} > {}", l.layer, l.entries, l.max_entries);
        assert!(l.bytes <= l.max_bytes, "{}: {} > {}", l.layer, l.bytes, l.max_bytes);
        assert_eq!(l.inserts - l.evictions, l.entries, "{}: every insert is either live or evicted", l.layer);
        if l.inserts > l.max_entries {
            assert!(l.evictions > 0, "{}", l.layer);
        }
    }
    let ex = c.exact().stats();
    assert_eq!(ex.inserts, n_exact);
    assert!(ex.bytes > 900 * 1024, "the byte limit was the binding one: {}", ex.bytes);
    assert!(ex.entries < 1_000);
    // Persisted rows mirror the in-memory front.
    assert_eq!(c.exact().persisted_rows().unwrap(), ex.entries);
    assert_eq!(c.semantic().persisted_rows().unwrap(), c.semantic().stats().entries);
    let bytes = st.logical_bytes().unwrap();
    assert!(bytes.cache_exact <= 1024 * 1024 && bytes.cache_semantic <= 512 * 1024, "{bytes:?}");
}

#[test]
fn memory_limits_hold_under_load() {
    let cfg = MemoryConfig {
        max_db_mb: 2,
        max_session_messages: 100,
        max_session_tokens: 2_000,
        max_facts_per_tenant: 50,
        ..MemoryConfig::default()
    };
    let dir = tempfile::tempdir().unwrap();
    let clock = Arc::new(ManualClock::new(1_700_000_000_000));
    let m = MemoryStore::new(&cfg, Storage::open(&dir.path().join("nano.db")).unwrap(), clock.clone());
    let text = "Sentence about the weather in Tomsk and the price of buckwheat. ".repeat(8);
    for i in 0..12_000u32 {
        clock.advance_ms(10);
        let tenant = TenantId::new(format!("t{}", i % 7));
        let session = SessionId::new(format!("s{}", i % 97));
        let out = m.append(&tenant, &session, &Message::user(format!("{i}: {text}"))).unwrap();
        if out.needs_compression {
            m.compress_extractive(&tenant, &session, None).unwrap();
        }
        if i.is_multiple_of(3) {
            m.remember_fact(&tenant, &format!("fact {i} about the user"), (i % 10) as f32 / 10.0, None).unwrap();
        }
    }
    m.cleanup().unwrap();
    let st = m.stats().unwrap();
    println!("memory: {st:?}");
    assert!(st.bytes <= 2 * 1024 * 1024, "{} bytes", st.bytes);
    assert!(st.facts <= 7 * 50);
    for t in 0..7 {
        assert!(m.facts(&TenantId::new(format!("t{t}"))).unwrap().len() <= 50);
    }
    for sess in m.list_sessions(&TenantId::new("t0")).unwrap() {
        assert!(sess.messages <= 100);
        assert!(sess.tokens <= 2_000 + 600, "{sess:?}");
    }
    assert!(st.compressions > 0 && st.facts_evicted > 0);
}
