//! Exit criterion "no RSS growth over 1000 requests".
//!
//! Simulates the engine's per-request memory/cache traffic (exact lookup → semantic lookup →
//! memory append → context build → compression when needed → cache puts → retrieval and
//! computation caches → periodic cleanup) against a file-backed `nano.db`. After a warm-up
//! that fills every layer to its limit, the process RSS (`/proc/self/status` VmRSS) is
//! sampled before and after 1000 more requests (twice). This file holds a single test so
//! no other test shares the process while it measures.

#![cfg(target_os = "linux")]

use nano_core::config::{CacheConfig, MemoryConfig};
use nano_core::normalize::normalize;
use nano_core::{
    HardwareProfile, Message, Output, Provenance, Request, RequestId, Response, RouteKind, SessionId, TaskClass,
    TenantId,
};
use nano_memory::cache::{AnswerContext, CacheScope, ChunkRef, ExactKey, RetrievalKey, SemanticQuery};
use nano_memory::{Admission, CacheEngine, LexicalEmbedder, MemoryStore, Storage, SystemClock};
use std::sync::Arc;

/// Allowed RSS drift over 1000 requests after warm-up. The steady-state working set is
/// bounded by the configured limits; this tolerance covers allocator and SQLite page-cache
/// jitter (the SQLite page cache alone may vary by up to 2 MiB per connection).
const TOLERANCE_KIB: u64 = 1024;

fn rss_kib() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .unwrap()
        .lines()
        .find_map(|l| l.strip_prefix("VmRSS:").map(|v| v.trim().trim_end_matches("kB").trim().parse().unwrap()))
        .unwrap()
}

fn resp(text: String) -> Response {
    Response {
        finish_reason: None,
        id: RequestId::random(),
        output: Output::Text(text),
        citations: vec![],
        provenance: Provenance {
            route: RouteKind::Neural,
            executor: "sim".into(),
            model: None,
            cache_layer: None,
            decision: None,
            escalations: vec![],
            degraded: false,
        },
        stats: Default::default(),
    }
}

struct Sim {
    memory: MemoryStore,
    cache: CacheEngine,
    emb: LexicalEmbedder,
    ctx: AnswerContext,
}

const TOPICS: &[&str] = &[
    "What is the population of Novosibirsk in {n}?",
    "Сколько будет {n} умножить на 17?",
    "Explain how photosynthesis works for a {n} year old child",
    "Переведи на английский фразу номер {n}: хорошая погода",
    "Convert {n} km to miles",
    "Как приготовить борщ на {n} человек?",
];

impl Sim {
    fn request(&self, i: u64) {
        // Mostly fresh texts (cache churn); every 4th request comes from a pool of 50 that
        // recurs every 200 requests with the same tenant, so the hit path is exercised too.
        let n = if i.is_multiple_of(4) { (i / 4) % 50 } else { i };
        let topic = (n % TOPICS.len() as u64) as usize;
        let tenant = TenantId::new(format!("tenant{}", n % 5));
        let session = SessionId::new(format!("s{}", i % 40));
        let text = TOPICS[topic].replace("{n}", &n.to_string());
        let mut r = Request::prompt(&text);
        r.tenant = tenant.clone();
        r.session = Some(session.clone());
        let req = normalize(r, &HardwareProfile::B.limits());
        let scope = CacheScope::tenant(&tenant);
        let key = ExactKey::for_request(&req, &scope, &self.ctx);
        let class = if topic.is_multiple_of(2) { TaskClass::Arith } else { TaskClass::ChatSimple };
        let sq = SemanticQuery { request: &req, class, scope: &scope, context: &self.ctx };
        let hit = self.cache.exact().get(&key, &req.request.id).is_some()
            || matches!(
                self.cache.semantic().lookup(&sq, &self.emb).unwrap(),
                nano_memory::cache::SemanticOutcome::Hit(_)
            );
        let out = self.memory.append(&tenant, &session, &Message::user(text.clone())).unwrap();
        let ctx = self.memory.build_context(&tenant, &session, 512).unwrap();
        assert!(ctx.tokens <= 512);
        if out.needs_compression {
            self.memory.compress_extractive(&tenant, &session, None).unwrap();
        }
        let answer = format!("Answer {i} to «{text}». {}", "Detail. ".repeat((i % 20) as usize));
        if !hit {
            let adm = Admission::for_class(class);
            self.cache.exact().put(&req, &key, &resp(answer.clone()), &adm);
            self.cache.semantic().put(&sq, &resp(answer.clone()), &adm, &self.emb).unwrap();
        }
        self.memory.append(&tenant, &session, &Message::assistant(answer)).unwrap();
        let rk = RetrievalKey::new(&scope, &["kb".into()], &req.key_text, 5, false, self.emb_id());
        if self.cache.retrieval().get(&rk, "kn:1").is_none() {
            let chunks = (0..5)
                .map(|j| ChunkRef { document_id: format!("d{n}"), chunk_id: format!("c{j}"), score: 0.4 })
                .collect();
            self.cache.retrieval().put(&rk, "kn:1", chunks);
        }
        let _: u64 = self
            .cache
            .computation()
            .get_or_compute(&CacheScope::Global, "sum", "1", &n, || {
                std::thread::sleep(std::time::Duration::from_micros(250));
                Ok((0..n).sum())
            })
            .unwrap();
        if i.is_multiple_of(7) {
            self.memory.remember_fact(&tenant, &format!("fact {} about the user", i % 300), 0.5, None).unwrap();
        }
        if i.is_multiple_of(100) {
            self.memory.cleanup().unwrap();
            self.cache.cleanup();
        }
    }

    fn emb_id(&self) -> &str {
        use nano_core::Embedder;
        self.emb.id()
    }
}

#[test]
fn no_rss_growth_over_1000_requests() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("nano.db");
    let mut ccfg = CacheConfig::default();
    ccfg.exact.max_entries = 400;
    ccfg.retrieval.max_entries = 400;
    ccfg.computation.max_entries = 400;
    ccfg.semantic.enabled = true;
    ccfg.semantic.max_entries = 300;
    ccfg.semantic.threshold = 0.9;
    ccfg.semantic.allowed_classes = vec![TaskClass::ChatSimple];
    let mcfg =
        MemoryConfig { max_session_tokens: 400, max_facts_per_tenant: 40, max_db_mb: 4, ..MemoryConfig::default() };
    let clock = Arc::new(SystemClock);
    let sim = Sim {
        memory: MemoryStore::new(&mcfg, Storage::open(&path).unwrap(), clock.clone()),
        cache: CacheEngine::new(&ccfg, Some(Storage::open(&path).unwrap()), clock).unwrap(),
        emb: LexicalEmbedder::default(),
        ctx: AnswerContext::default(),
    };
    let start = rss_kib();
    let mut i = 0u64;
    for _ in 0..3000 {
        sim.request(i);
        i += 1;
    }
    let warm = rss_kib();
    for _ in 0..1000 {
        sim.request(i);
        i += 1;
    }
    let after_1k = rss_kib();
    for _ in 0..1000 {
        sim.request(i);
        i += 1;
    }
    let after_2k = rss_kib();
    let stats = sim.cache.stats();
    let mem = sim.memory.stats().unwrap();
    println!("RSS KiB: start {start}, after 3000 warm-up {warm}, +1000 {after_1k}, +2000 {after_2k}");
    println!(
        "delta over 1000 requests: {} KiB; over 2000: {} KiB",
        after_1k as i64 - warm as i64,
        after_2k as i64 - warm as i64
    );
    for l in &stats.layers {
        println!(
            "{:<12} entries {:>4}/{:<4} hits {:>5} misses {:>5} evictions {:>5}",
            l.layer, l.entries, l.max_entries, l.hits, l.misses, l.evictions
        );
    }
    println!(
        "memory: sessions {} messages {} facts {} bytes {} compressions {}",
        mem.sessions, mem.messages, mem.facts, mem.bytes, mem.compressions
    );
    assert!(stats.layers.iter().all(|l| l.entries <= l.max_entries));
    assert!(after_1k <= warm + TOLERANCE_KIB, "RSS grew {} KiB over 1000 requests", after_1k - warm);
    assert!(after_2k <= warm + TOLERANCE_KIB, "RSS grew {} KiB over 2000 requests", after_2k - warm);
}
