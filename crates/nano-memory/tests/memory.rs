//! Memory Engine behaviour: isolation, TTL, limits, compression, facts, disabling, cleanup.

use async_trait::async_trait;
use nano_core::config::MemoryConfig;
use nano_core::{Message, NanoError, NanoResult, SessionId, TenantId};
use nano_memory::memory::{KnowledgeRef, SummaryKind};
use nano_memory::{ManualClock, MemoryStore, Storage, Summarizer, SummaryInput};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

const DAY: u64 = 24 * 3600;

fn store(cfg: MemoryConfig) -> (MemoryStore, Arc<ManualClock>) {
    let clock = Arc::new(ManualClock::new(1_700_000_000_000));
    (MemoryStore::new(&cfg, Storage::in_memory().unwrap(), clock.clone()), clock)
}

fn t(s: &str) -> TenantId {
    TenantId::new(s)
}

fn s(s: &str) -> SessionId {
    SessionId::new(s)
}

#[test]
fn tenants_and_sessions_are_isolated() {
    let (m, _) = store(MemoryConfig::default());
    m.append(&t("alice"), &s("s1"), &Message::user("Alice secret: the vault code is 4711")).unwrap();
    m.append(&t("alice"), &s("s2"), &Message::user("Alice second session")).unwrap();
    m.append(&t("bob"), &s("s1"), &Message::user("Bob says hi")).unwrap();
    m.remember_fact(&t("alice"), "Alice is allergic to peanuts", 0.9, None).unwrap();

    // Same session id, other tenant: nothing of Alice is visible.
    let bob = m.build_context(&t("bob"), &s("s1"), 4096).unwrap();
    let all: String = bob.messages.iter().map(|m| m.content.clone()).collect();
    assert!(all.contains("Bob says hi"));
    assert!(!all.contains("vault") && !all.contains("peanuts"), "{all}");
    assert!(m.facts(&t("bob")).unwrap().is_empty());
    assert!(m.messages(&t("bob"), &s("s2")).unwrap().is_empty());

    // Sessions of one tenant do not mix.
    let a2 = m.messages(&t("alice"), &s("s2")).unwrap();
    assert_eq!(a2.len(), 1);
    assert!(!a2[0].content.contains("vault"));

    // A fact id of Alice cannot be deleted through Bob.
    let fid = m.facts(&t("alice")).unwrap()[0].id;
    assert!(!m.forget_fact(&t("bob"), fid).unwrap());
    assert_eq!(m.facts(&t("alice")).unwrap().len(), 1);

    // Clearing Bob leaves Alice intact; clearing one Alice session leaves the other.
    m.clear(&t("bob"), None).unwrap();
    assert_eq!(m.messages(&t("alice"), &s("s1")).unwrap().len(), 1);
    let r = m.clear(&t("alice"), Some(&s("s1"))).unwrap();
    assert_eq!((r.sessions, r.messages), (1, 1));
    assert!(m.messages(&t("alice"), &s("s1")).unwrap().is_empty());
    assert_eq!(m.messages(&t("alice"), &s("s2")).unwrap().len(), 1);
    assert_eq!(m.facts(&t("alice")).unwrap().len(), 1);
    let r = m.clear(&t("alice"), None).unwrap();
    assert_eq!((r.sessions, r.facts), (1, 1));
    assert_eq!(m.stats().unwrap().messages, 0);
}

#[test]
fn empty_ids_are_rejected() {
    let (m, _) = store(MemoryConfig::default());
    assert!(matches!(m.append(&t(""), &s("x"), &Message::user("a")), Err(NanoError::InvalidInput(_))));
    assert!(matches!(m.append(&t("a"), &s(""), &Message::user("a")), Err(NanoError::InvalidInput(_))));
}

#[test]
fn disabled_memory_stores_nothing() {
    let cfg = MemoryConfig { enabled: false, ..MemoryConfig::default() };
    let (m, _) = store(cfg);
    let out = m.append(&t("a"), &s("s"), &Message::user("hello there")).unwrap();
    assert!(!out.stored);
    assert_eq!(m.remember_fact(&t("a"), "fact", 1.0, None).unwrap(), None);
    m.add_knowledge_ref(
        &t("a"),
        &s("s"),
        &KnowledgeRef { document_id: "d".into(), chunk_id: "c".into(), collection: None, source: None },
    )
    .unwrap();
    assert!(m.build_context(&t("a"), &s("s"), 1000).unwrap().messages.is_empty());
    let st = m.stats().unwrap();
    assert_eq!((st.sessions, st.messages, st.facts, st.knowledge_refs, st.bytes), (0, 0, 0, 0, 0));
    assert!(!st.enabled);
}

#[test]
fn session_ttl_expires_lazily_and_in_cleanup() {
    let cfg = MemoryConfig { session_ttl_secs: 3600, ..MemoryConfig::default() };
    let (m, clock) = store(cfg);
    m.append(&t("a"), &s("old"), &Message::user("first message here")).unwrap();
    m.append(&t("a"), &s("old2"), &Message::user("another old one")).unwrap();
    clock.advance_secs(3601);
    // Reads treat it as gone.
    assert!(m.messages(&t("a"), &s("old")).unwrap().is_empty());
    assert!(m.build_context(&t("a"), &s("old"), 1000).unwrap().messages.is_empty());
    assert!(m.list_sessions(&t("a")).unwrap().is_empty());
    // Appending to an expired session starts it fresh.
    m.append(&t("a"), &s("old"), &Message::user("new start")).unwrap();
    let msgs = m.messages(&t("a"), &s("old")).unwrap();
    assert_eq!(msgs.len(), 1);
    assert_eq!(msgs[0].content, "new start");
    // Cleanup deletes the other expired session.
    let r = m.cleanup().unwrap();
    assert_eq!(r.sessions_expired, 1);
    assert_eq!(m.stats().unwrap().sessions, 1);
}

#[test]
fn message_limits_hold() {
    let cfg = MemoryConfig { max_session_messages: 5, max_session_tokens: 100_000, ..MemoryConfig::default() };
    let (m, _) = store(cfg);
    let mut trimmed = 0;
    for i in 0..20 {
        trimmed += m.append(&t("a"), &s("s"), &Message::user(format!("message number {i}"))).unwrap().trimmed;
    }
    let msgs = m.messages(&t("a"), &s("s")).unwrap();
    assert_eq!(msgs.len(), 5);
    assert_eq!(trimmed, 15);
    assert_eq!(msgs[0].content, "message number 15");
    // Over-long message is truncated, not rejected.
    let big = "x".repeat(200_000);
    let out = m.append(&t("a"), &s("s"), &Message::user(big)).unwrap();
    assert!(out.truncated);
    let last = m.messages(&t("a"), &s("s")).unwrap().pop().unwrap();
    assert!(last.content.len() <= 64 * 1024 && last.content.ends_with("[truncated]"));
}

#[test]
fn build_context_respects_budget_and_order() {
    let (m, _) = store(MemoryConfig::default());
    for i in 0..30 {
        m.append(&t("a"), &s("s"), &Message::user(format!("question {i} about rivers and lakes of Siberia"))).unwrap();
        m.append(&t("a"), &s("s"), &Message::assistant(format!("answer {i}: the Ob, the Yenisei and Lake Baikal")))
            .unwrap();
    }
    m.remember_fact(&t("a"), "The user is a geography teacher", 0.8, None).unwrap();
    let ctx = m.build_context(&t("a"), &s("s"), 300).unwrap();
    assert!(ctx.tokens <= 300, "{}", ctx.tokens);
    assert_eq!(ctx.facts.len(), 1);
    assert!(ctx.messages[0].content.contains("geography teacher"));
    assert!(ctx.messages_omitted > 0);
    // The newest message is last, and included messages are contiguous and chronological.
    assert!(ctx.messages.last().unwrap().content.starts_with("answer 29"));
    let nums: Vec<u32> = ctx
        .messages
        .iter()
        .filter_map(|m| m.content.split_whitespace().nth(1).and_then(|n| n.trim_end_matches(':').parse().ok()))
        .collect();
    assert!(nums.windows(2).all(|w| w[0] <= w[1]), "{nums:?}");
    assert!(ctx.content_hash().is_some());
    assert!(m.build_context(&t("a"), &s("s"), 0).unwrap().messages.is_empty());
}

fn long_session(m: &MemoryStore, n: usize) {
    let topics = [
        "My daughter Anna starts school in September and needs a backpack.",
        "We live near the Volga, so weekend walks by the river are common.",
        "I prefer vegetarian recipes without mushrooms.",
        "The budget for the trip to Kazan is about thirty thousand rubles.",
        "My laptop is an old ThinkPad that overheats when compiling Rust.",
    ];
    for i in 0..n {
        let topic = topics[i % topics.len()];
        m.append(&t("a"), &s("s"), &Message::user(format!("{topic} Question {i}: what do you suggest?"))).unwrap();
        m.append(
            &t("a"),
            &s("s"),
            &Message::assistant(format!("Suggestion {i}. Consider the details carefully. {topic}")),
        )
        .unwrap();
    }
}

#[test]
fn extractive_compression_bounds_the_session() {
    let cfg = MemoryConfig { max_session_tokens: 400, ..MemoryConfig::default() };
    let (m, _) = store(cfg);
    long_session(&m, 20);
    let last = m.append(&t("a"), &s("s"), &Message::user("Final question about the ThinkPad fan?")).unwrap();
    assert!(last.needs_compression);
    let r = m.compress_extractive(&t("a"), &s("s"), None).unwrap();
    assert!(r.compressed && r.messages_removed > 0, "{r:?}");
    assert_eq!(r.kind, Some(SummaryKind::Extractive));
    assert!(r.tokens_after < r.tokens_before);
    assert!(r.tokens_after <= 400 + 120, "{r:?}");
    let summary = m.summary(&t("a"), &s("s")).unwrap().unwrap();
    assert!(summary.text.starts_with("Earlier in this conversation"));
    assert!(summary.tokens <= 100 + 8, "{}", summary.tokens);
    // The newest message is kept verbatim.
    assert_eq!(m.messages(&t("a"), &s("s")).unwrap().last().unwrap().content, "Final question about the ThinkPad fan?");
    // Context now carries the summary.
    let ctx = m.build_context(&t("a"), &s("s"), 1000).unwrap();
    assert!(ctx.summary_included);
    // Nothing to do when under the limit.
    let again = m.compress_extractive(&t("a"), &s("s"), None).unwrap();
    assert!(!again.compressed);
}

#[derive(Debug)]
struct FakeSummarizer {
    reply: NanoResult<String>,
    calls: AtomicUsize,
}

#[async_trait]
impl Summarizer for FakeSummarizer {
    async fn summarize(&self, input: &SummaryInput) -> NanoResult<String> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        assert!(!input.messages.is_empty());
        assert!(input.extractive.starts_with("Earlier in this conversation"));
        tokio::task::yield_now().await;
        match &self.reply {
            Ok(s) => Ok(s.clone()),
            Err(_) => Err(NanoError::backend("fake", "model unavailable")),
        }
    }
}

#[tokio::test]
async fn llm_summary_replaces_extract_and_falls_back() {
    let cfg = MemoryConfig { max_session_tokens: 400, ..MemoryConfig::default() };
    let (m, _) = store(cfg.clone());
    long_session(&m, 20);
    let good = FakeSummarizer {
        reply: Ok("User: parent of Anna, vegetarian, Kazan trip budget 30k RUB.".into()),
        calls: 0.into(),
    };
    let r = m.compress(&t("a"), &s("s"), None, Some(&good)).await.unwrap();
    assert_eq!(r.kind, Some(SummaryKind::Llm));
    assert_eq!(good.calls.load(Ordering::SeqCst), 1);
    assert_eq!(m.summary(&t("a"), &s("s")).unwrap().unwrap().kind, SummaryKind::Llm);

    // Failing summarizer: extractive summary is kept.
    let (m2, _) = store(cfg.clone());
    long_session(&m2, 20);
    let bad = FakeSummarizer { reply: Err(NanoError::Cancelled), calls: 0.into() };
    let r = m2.compress(&t("a"), &s("s"), None, Some(&bad)).await.unwrap();
    assert_eq!(r.kind, Some(SummaryKind::Extractive));
    assert_eq!(r.llm_fallback.as_deref(), Some("backend_error"));

    // Over-long summary is rejected.
    let (m3, _) = store(cfg);
    long_session(&m3, 20);
    let verbose = FakeSummarizer { reply: Ok("word ".repeat(2000)), calls: 0.into() };
    let r = m3.compress(&t("a"), &s("s"), None, Some(&verbose)).await.unwrap();
    assert_eq!(r.kind, Some(SummaryKind::Extractive));
    assert_eq!(r.llm_fallback.as_deref(), Some("too_long"));
}

#[test]
fn facts_decay_dedupe_limit_and_ttl() {
    let cfg = MemoryConfig { max_facts_per_tenant: 3, fact_ttl_secs: 90 * DAY, ..MemoryConfig::default() };
    let (m, clock) = store(cfg);
    let a = t("a");
    let id1 = m.remember_fact(&a, "Prefers answers in Russian", 0.9, None).unwrap().unwrap();
    // Same text after normalization → same fact, counted as an access.
    assert_eq!(m.remember_fact(&a, "  prefers answers in russian ", 0.2, None).unwrap(), Some(id1));
    let f = &m.facts(&a).unwrap()[0];
    assert_eq!((f.access_count, f.importance), (1, 0.9));

    clock.advance_secs(30 * DAY);
    m.remember_fact(&a, "Has a cat named Barsik", 0.5, None).unwrap();
    m.remember_fact(&a, "Works night shifts", 0.4, None).unwrap();
    // Recency matters: the 30-day-old fact with high importance vs fresh ones.
    let facts = m.facts(&a).unwrap();
    assert_eq!(facts.len(), 3);
    assert!(facts.windows(2).all(|w| w[0].score >= w[1].score));
    // Decay score = recency × frequency × importance (check the formula directly).
    let now = 1_700_000_000_000 + 30 * DAY * 1000;
    let expected = 0.5f64.powf(30.0 / 30.0) * (1.0 + 2f64.ln()) * 0.9f32 as f64;
    assert!((m.decay_score(0.9, 1, 1_700_000_000_000, now) - expected).abs() < 1e-9);

    // A 4th fact evicts the lowest score; limit holds.
    m.remember_fact(&a, "Lives in Samara", 0.95, None).unwrap();
    let facts = m.facts(&a).unwrap();
    assert_eq!(facts.len(), 3);
    assert!(facts.iter().any(|f| f.text == "Lives in Samara"));
    assert!(!facts.iter().any(|f| f.text == "Works night shifts"), "{facts:?}");

    // Recall bumps access and finds the relevant one lexically.
    let got = m.recall_facts(&a, "what is the name of my cat?", 1, None).unwrap();
    assert_eq!(got[0].text, "Has a cat named Barsik");
    assert_eq!(m.facts(&a).unwrap().iter().find(|f| f.text.contains("Barsik")).unwrap().access_count, 1);

    // TTL: untouched facts disappear.
    clock.advance_secs(91 * DAY);
    assert!(m.facts(&a).unwrap().is_empty());
    let r = m.cleanup().unwrap();
    assert_eq!(r.facts_expired, 3);
}

#[test]
fn knowledge_refs_are_bounded_and_ordered() {
    let (m, clock) = store(MemoryConfig::default());
    for i in 0..80 {
        clock.advance_ms(1);
        m.add_knowledge_ref(
            &t("a"),
            &s("s"),
            &KnowledgeRef {
                document_id: format!("doc{i}"),
                chunk_id: "c0".into(),
                collection: Some("notes".into()),
                source: None,
            },
        )
        .unwrap();
    }
    let refs = m.knowledge_refs(&t("a"), &s("s")).unwrap();
    assert_eq!(refs.len(), 64);
    assert_eq!(refs[0].document_id, "doc79");
    assert!(m.knowledge_refs(&t("b"), &s("s")).unwrap().is_empty());
}

#[test]
fn db_size_limit_holds() {
    let cfg = MemoryConfig {
        max_db_mb: 1,
        max_session_tokens: 1_000_000,
        max_session_messages: 10_000,
        ..MemoryConfig::default()
    };
    let (m, clock) = store(cfg);
    let filler = "lorem ipsum dolor sit amet ".repeat(40); // ~1 KiB
    for i in 0..3000 {
        clock.advance_ms(1);
        m.append(&t("a"), &s(&format!("s{}", i / 50)), &Message::user(format!("{i} {filler}"))).unwrap();
    }
    // ~3 MiB appended; the store keeps itself near/below the 1 MiB limit.
    let st = m.stats().unwrap();
    assert!(st.bytes <= 1024 * 1024 + 70 * 1024, "{} bytes", st.bytes);
    m.cleanup().unwrap();
    let st = m.stats().unwrap();
    assert!(st.bytes <= 1024 * 1024, "{} bytes", st.bytes);
    // The newest session survives (least recently active are evicted first).
    assert!(!m.messages(&t("a"), &s("s59")).unwrap().is_empty());
    assert!(m.messages(&t("a"), &s("s0")).unwrap().is_empty());
}

#[test]
fn file_storage_persists_across_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("nano.db");
    let clock = Arc::new(ManualClock::new(1_700_000_000_000));
    {
        let m = MemoryStore::new(&MemoryConfig::default(), Storage::open(&path).unwrap(), clock.clone());
        m.append(&t("a"), &s("s"), &Message::user("persist me")).unwrap();
        m.remember_fact(&t("a"), "Likes tea", 0.5, None).unwrap();
    }
    let m = MemoryStore::new(&MemoryConfig::default(), Storage::open(&path).unwrap(), clock);
    assert_eq!(m.messages(&t("a"), &s("s")).unwrap()[0].content, "persist me");
    assert_eq!(m.facts(&t("a")).unwrap()[0].text, "Likes tea");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_tasks_are_safe() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<MemoryStore>();
    let cfg = MemoryConfig { max_session_tokens: 300, ..MemoryConfig::default() };
    let (m, _) = store(cfg);
    let m = Arc::new(m);
    let mut handles = Vec::new();
    for task in 0..16 {
        let m = m.clone();
        handles.push(tokio::spawn(async move {
            let tenant = t(&format!("tenant{}", task % 4));
            let session = s(&format!("s{task}"));
            for i in 0..40 {
                m.append(&tenant, &session, &Message::user(format!("task {task} message {i} with some words")))
                    .unwrap();
                if i % 10 == 9 {
                    m.compress(&tenant, &session, None, None).await.unwrap();
                }
                let ctx = m.build_context(&tenant, &session, 200).unwrap();
                assert!(ctx.tokens <= 200);
                assert!(
                    ctx.messages
                        .iter()
                        .all(|msg| !msg.content.contains("task") || msg.content.contains(&format!("task {task} ")))
                );
            }
        }));
    }
    for h in handles {
        h.await.unwrap();
    }
    assert_eq!(m.stats().unwrap().sessions, 16);
}
