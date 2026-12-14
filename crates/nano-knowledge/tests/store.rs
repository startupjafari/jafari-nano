//! Store operations end to end: ingestion of every format, dedup, update, delete,
//! stats, search modes, collections, tenant isolation, reindex, executor.

mod common;

use common::*;
use nano_core::normalize::normalize;
use nano_core::{
    CancellationToken, ExecCtx, Executor, HardwareProfile, NanoError, Output, Request, Step, StepKind, TenantId,
};
use nano_knowledge::{
    AddRequest, AddStatus, DocType, PreambleLang, RetrievalExecutor, SearchMode, SearchOptions, assemble_from_citations,
};
use std::sync::Arc;
use std::time::{Duration, Instant};

fn add(
    store: &nano_knowledge::KnowledgeStore,
    tenant: &TenantId,
    coll: &str,
    name: &str,
    bytes: &[u8],
) -> nano_knowledge::AddOutcome {
    store
        .add_bytes(&AddRequest { tenant, collection: coll, source: name, bytes, replace_same_source: true })
        .unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn opts(mode: SearchMode) -> SearchOptions {
    SearchOptions { k: 5, mode, ..SearchOptions::default() }
}

#[test]
fn ingests_every_format_and_finds_it() {
    let store = store();
    let t = TenantId::local();
    let md = "# Отпуск\n\nСотрудники могут перенести до пяти неиспользованных дней отпуска на следующий год.\n\n## Больничный\n\nБольничный оформляется через портал.";
    let html = "<html><head><title>Доставка</title><script>var secret='x'</script></head><body><h1>Доставка</h1><p>Доставка бесплатна для заказов дороже 50 долларов.</p></body></html>";
    let docx = make_docx(&["# Гарантия", "Гарантийный срок на ноутбуки составляет 24 месяца с даты покупки."]);
    let pdf = make_pdf(&["Backups follow the 3-2-1 rule.", "Three copies, two media, one off-site."]);
    let a = add(&store, &t, "default", "policy.md", md.as_bytes());
    let b = add(&store, &t, "default", "shipping.html", html.as_bytes());
    let c = add(&store, &t, "default", "warranty.docx", &docx);
    let d = add(&store, &t, "default", "backup.pdf", &pdf);
    let e = add(&store, &t, "default", "notes.txt", "Офис работает с 9 до 18.".as_bytes());
    assert_eq!(
        [a.document.doc_type, b.document.doc_type, c.document.doc_type, d.document.doc_type, e.document.doc_type],
        [DocType::Markdown, DocType::Html, DocType::Docx, DocType::Pdf, DocType::Text]
    );
    assert!([&a, &b, &c, &d, &e].iter().all(|o| o.status == AddStatus::Added && o.document.chunks >= 1));
    assert_eq!(b.document.title.as_deref(), Some("Доставка"));

    for (query, source) in [
        ("перенести дни отпуска", "policy.md"),
        ("бесплатная доставка заказов", "shipping.html"),
        ("гарантия на ноутбук", "warranty.docx"),
        ("backup rule copies", "backup.pdf"),
    ] {
        for mode in [SearchMode::Bm25, SearchMode::Hybrid] {
            let r = store.search(&t, query, &opts(mode)).unwrap();
            assert_eq!(r.hits.first().map(|h| h.source.as_str()), Some(source), "{query} ({mode:?})");
        }
    }
    // Scripts never reach the index.
    assert!(store.search(&t, "secret", &opts(SearchMode::Bm25)).unwrap().hits.is_empty());
    // Citations point into the stored text, with headings / pages in the label.
    let r = store.search(&t, "больничный портал", &opts(SearchMode::Bm25)).unwrap();
    let hit = &r.hits[0];
    let text = store.document_text(&t, &hit.document_id).unwrap();
    assert_eq!(&text[hit.start..hit.end], hit.text);
    assert!(hit.citation().source.starts_with("policy.md › Отпуск"));
    let r = store.search(&t, "off-site media", &opts(SearchMode::Bm25)).unwrap();
    assert!(r.hits[0].citation().source.ends_with("p. 1–2"), "{:?}", r.hits[0]);

    let stats = store.stats(Some(&t)).unwrap();
    assert_eq!(stats.documents, 5);
    assert!(stats.chunks >= 5 && stats.vectors == stats.chunks);
    assert!(stats.index_bytes > 0 && stats.raw_bytes > 0 && stats.text_bytes > 0);
    assert!(stats.dense_ready);
}

#[test]
fn dedup_update_delete_and_collections() {
    let store = store();
    let t = TenantId::local();
    let v1 = add(&store, &t, "hr", "a.txt", b"Version one about vacations.");
    assert_eq!(add(&store, &t, "hr", "copy.txt", b"Version one about vacations.").status, AddStatus::Duplicate);
    // Same content in another collection is a separate document.
    assert_eq!(add(&store, &t, "other", "a.txt", b"Version one about vacations.").status, AddStatus::Added);
    let v2 = add(&store, &t, "hr", "a.txt", b"Version two about holidays.");
    assert_eq!(v2.status, AddStatus::Replaced);
    assert!(store.get(&t, &v1.document.id).is_err());
    let hr = store.list(&t, Some("hr")).unwrap();
    assert_eq!(hr.len(), 1);
    assert_eq!(hr[0].id, v2.document.id);
    let only_hr = SearchOptions { collections: vec!["hr".into()], ..opts(SearchMode::Hybrid) };
    let r = store.search(&t, "vacations", &only_hr).unwrap();
    assert!(r.hits.iter().all(|h| h.collection == "hr"));
    assert!(r.hits.iter().all(|h| !h.text.contains("one")));

    store.delete(&t, &v2.document.id).unwrap();
    assert!(matches!(store.delete(&t, &v2.document.id), Err(NanoError::NotFound { .. })));
    assert_eq!(store.delete_collection(&t, "other").unwrap(), 1);
    assert_eq!(store.stats(Some(&t)).unwrap().documents, 0);
    assert!(store.search(&t, "vacations", &opts(SearchMode::Hybrid)).unwrap().hits.is_empty());
    assert!(
        store
            .search(&t, "x", &SearchOptions { collections: vec!["bad name!".into()], ..opts(SearchMode::Bm25) })
            .is_err()
    );
}

#[test]
fn tenants_are_isolated() {
    let store = store();
    let alice = TenantId::new("alice");
    let bob = TenantId::new("bob");
    let doc = add(&store, &alice, "default", "secret.txt", b"Alice's salary is 9000 credits per month.");
    for mode in [SearchMode::Bm25, SearchMode::Dense, SearchMode::Hybrid] {
        assert!(store.search(&bob, "salary credits month", &opts(mode)).unwrap().hits.is_empty(), "{mode:?}");
        assert!(!store.search(&alice, "salary credits month", &opts(mode)).unwrap().hits.is_empty());
    }
    assert!(store.get(&bob, &doc.document.id).is_err());
    assert!(store.delete(&bob, &doc.document.id).is_err());
    assert!(store.list(&bob, None).unwrap().is_empty());
    assert_eq!(store.stats(Some(&bob)).unwrap().documents, 0);
}

#[test]
fn reindex_rechunks_and_reembeds() {
    let store = store();
    let t = TenantId::local();
    let long = "Каждый абзац рассказывает о хранении резервных копий данных. ".repeat(60);
    let out = add(&store, &t, "default", "long.txt", long.as_bytes());
    assert!(out.document.chunks > 1);
    assert_eq!(store.reindex(None, None).unwrap(), 1);
    assert_eq!(store.reindex(Some(&t), Some(&out.document.id)).unwrap(), 1);
    assert!(store.reindex(Some(&t), Some("doc_missing")).is_err());
    let r = store.search(&t, "резервные копии", &opts(SearchMode::Dense)).unwrap();
    assert!(!r.hits.is_empty());
}

/// The dense index keeps 1-bit sketches in RAM (dim/8 + 12 bytes per chunk, not the int8
/// vectors), and re-scores sketch candidates exactly: with more chunks than the re-scoring
/// pool, the chunk with the query's text still comes first.
#[test]
fn dense_index_holds_sketches_and_rescores_exactly() {
    let store = store();
    let t = TenantId::local();
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut word = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        format!("w{:04}", state % 400)
    };
    let mut texts = Vec::new();
    for i in 0..600 {
        let text = (0..6).map(|_| word()).collect::<Vec<_>>().join(" ");
        add(&store, &t, "default", &format!("d{i}.txt"), text.as_bytes());
        texts.push(text);
    }
    let r = store.search(&t, &texts[123], &SearchOptions { k: 3, ..opts(SearchMode::Dense) }).unwrap();
    assert_eq!(r.hits[0].source, "d123.txt");
    assert!(r.hits.windows(2).all(|w| w[0].dense_score >= w[1].dense_score));
    let chunks = store.stats(Some(&t)).unwrap().chunks as usize;
    assert_eq!(chunks, 600);
    assert_eq!(store.cached_vector_bytes(), chunks * (64 / 8 + 8 + 4));
}

#[test]
fn file_store_persists_and_detects_embedder_change() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("nano.db");
    let t = TenantId::local();
    {
        let s =
            nano_knowledge::KnowledgeStore::open(&db, cfg(), Some(Arc::new(ToyEmbedder)), Default::default()).unwrap();
        add(&s, &t, "default", "a.txt", b"Persistent knowledge about lighthouses.");
    }
    // Reopen without an embedder: BM25 still works, hybrid falls back to BM25.
    let s = nano_knowledge::KnowledgeStore::open(&db, cfg(), None, Default::default()).unwrap();
    let r = s.search(&t, "lighthouses", &opts(SearchMode::Hybrid)).unwrap();
    assert_eq!(r.mode, SearchMode::Bm25);
    assert_eq!(r.hits.len(), 1);
    assert!(matches!(s.search(&t, "lighthouses", &opts(SearchMode::Dense)), Err(NanoError::NotReady(_))));
    // The quota's running total follows adds, replaces and deletes.
    add(&s, &t, "default", "b.txt", b"Second document.");
    add(&s, &t, "default", "b.txt", b"Second document, replaced with a longer body.");
    let c = add(&s, &t, "other", "c.txt", b"Third.");
    s.delete(&t, &c.document.id).unwrap();
    let conn = rusqlite::Connection::open(&db).unwrap();
    let (total, sum): (i64, i64) = conn
        .query_row(
            "SELECT (SELECT CAST(value AS INTEGER) FROM kn_meta WHERE key = 'total_raw_bytes'),
                    (SELECT SUM(raw_bytes) FROM kn_documents)",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .unwrap();
    assert_eq!(total, sum);
    assert_eq!(sum as usize, "Persistent knowledge about lighthouses.".len() + 45);
    // Other crates' tables can live in the same file; ours are all prefixed kn_.
    let names = rusqlite_tables(&db);
    assert!(names.iter().any(|n| n == "kn_fts"));
    assert!(names.iter().all(|n| n.starts_with("kn_") || n.starts_with("sqlite_")), "{names:?}");
}

/// Names of all tables/indexes in the file (integration tests may use the package's
/// own dependencies, so rusqlite is available here).
fn rusqlite_tables(db: &std::path::Path) -> Vec<String> {
    let conn = rusqlite::Connection::open(db).unwrap();
    let mut st = conn.prepare("SELECT name FROM sqlite_master WHERE type IN ('table', 'index', 'trigger')").unwrap();
    st.query_map([], |r| r.get(0)).unwrap().map(Result::unwrap).collect()
}

#[tokio::test]
async fn retrieval_executor_returns_chunks_and_respects_cancel() {
    let store = Arc::new(store());
    let t = TenantId::local();
    add(
        &store,
        &t,
        "default",
        "eclipse.txt",
        b"A solar eclipse happens when the Moon passes between the Earth and the Sun.",
    );
    add(&store, &t, "default", "honey.txt", b"Honey never spoils if it is sealed properly.");
    let exec = RetrievalExecutor::new(store.clone());
    let step = Step { kind: StepKind::Retrieval { k: 3, rerank: false, collections: vec![] }, timeout_ms: 5_000 };
    let ctx = |text: &str| ExecCtx {
        request: Arc::new(normalize(Request::prompt(text), &HardwareProfile::B.limits())),
        cancel: CancellationToken::new(),
        deadline: Instant::now() + Duration::from_secs(10),
        sink: None,
        previous: vec![],
    };
    let out = exec.execute(&step, &ctx("why does the moon block the sun during an eclipse")).await.unwrap();
    let Output::Chunks(cits) = &out.output else { panic!("expected chunks") };
    assert_eq!(cits[0].source, "eclipse.txt");
    assert!(cits[0].chunk_id.starts_with(&cits[0].document_id));
    assert!(out.executor.starts_with("knowledge."));
    assert!((0.0..=1.0).contains(&out.confidence));

    let none = exec.execute(&step, &ctx("квантовая хромодинамика")).await;
    assert!(matches!(none, Err(NanoError::NotApplicable { .. })), "{none:?}");

    let c = ctx("honey");
    c.cancel.cancel();
    assert!(matches!(exec.execute(&step, &c).await, Err(NanoError::Cancelled)));

    let wrong = Step { kind: StepKind::Algorithmic { handler: "auto".into() }, timeout_ms: 10 };
    assert!(exec.execute(&wrong, &ctx("honey")).await.is_err());

    // The engine turns the chunks into a delimited prompt section.
    let assembled = assemble_from_citations(cits, 1024, &nano_knowledge::HeuristicTokenCounter, PreambleLang::Ru);
    assert!(assembled.text.starts_with("Ниже — фрагменты"));
    assert_eq!(assembled.citations[0].source, "eclipse.txt");
}
