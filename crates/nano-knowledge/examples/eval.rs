//! Phase 7 retrieval evaluation: Recall@5 / MRR@10 for BM25, dense and hybrid, plus
//! ingestion throughput, search latency and RSS, on
//! - the project's RU+EN set (`datasets/knowledge`: corpus files + queries with
//!   evidence spans; a chunk is relevant if it contains the evidence span), and
//! - the MIRACL-ru dev subset (`datasets/knowledge/miracl-ru/fetch.py`; passage-level
//!   qrels; judged-passage pool, not the full corpus; `--miracl-distractors` adds the
//!   unjudged passages from `fetch.py --distractors N` for the 100k-scale check).
//!
//! ```text
//! cargo run --release -p nano-knowledge --example eval -- \
//!     --own datasets/knowledge [--miracl ~/.cache/jafari-nano/datasets/miracl-ru-dev] \
//!     [--miracl-queries 1252] [--miracl-distractors] [--embedder <model_dir>] [--out results.json] \
//!     [--db <dir>]
//! ```
//! `--db <dir>` keeps the MIRACL index in `<dir>/nano.db` and reuses it on the next run
//! (ingestion at 100k passages takes minutes); the RSS "before" point is then taken after
//! opening the existing store.
//! RSS comes from `/proc/self/status` (Linux).

use nano_core::config::KnowledgeConfig;
use nano_core::{Embedder, TenantId};
use nano_knowledge::{AddRequest, KnowledgeStore, PathPolicy, SearchHit, SearchMode, SearchOptions, StoreOptions};
use nano_specialist::StaticEmbedder;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// Retrieval configurations compared: the three modes with defaults, plus hybrid
/// variants (BM25 down-weighted in RRF; the executor's dense floor).
struct Variant {
    name: &'static str,
    mode: SearchMode,
    bm25_weight: f32,
    floor: f32,
}

const VARIANTS: [Variant; 8] = [
    Variant { name: "bm25", mode: SearchMode::Bm25, bm25_weight: 1.0, floor: 0.0 },
    Variant { name: "dense", mode: SearchMode::Dense, bm25_weight: 1.0, floor: 0.0 },
    Variant { name: "hybrid", mode: SearchMode::Hybrid, bm25_weight: 1.0, floor: 0.0 },
    Variant { name: "hybrid_w0.5", mode: SearchMode::Hybrid, bm25_weight: 0.5, floor: 0.0 },
    Variant { name: "hybrid_w0.25", mode: SearchMode::Hybrid, bm25_weight: 0.25, floor: 0.0 },
    Variant { name: "hybrid_floor0.30", mode: SearchMode::Hybrid, bm25_weight: 1.0, floor: 0.30 },
    Variant { name: "hybrid_w0.25_floor0.30", mode: SearchMode::Hybrid, bm25_weight: 0.25, floor: 0.30 },
    Variant { name: "dense_floor0.30", mode: SearchMode::Dense, bm25_weight: 1.0, floor: 0.30 },
];

impl Variant {
    fn opts(&self) -> SearchOptions {
        SearchOptions {
            k: 10,
            mode: self.mode,
            bm25_weight: self.bm25_weight,
            min_dense_score: self.floor,
            ..SearchOptions::default()
        }
    }
}

fn proc_status(key: &str) -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines().find(|l| l.starts_with(key)).and_then(|l| l.split_whitespace().nth(1)?.parse::<f64>().ok())
        })
        .map_or(0.0, |kb| kb / 1024.0)
}

fn rss() -> Value {
    json!({"rss_mib": proc_status("VmRSS:"), "hwm_mib": proc_status("VmHWM:")})
}

fn pct(v: &mut [f64], p: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * p).round() as usize]
}

#[derive(Default)]
struct Acc {
    n: usize,
    hit5: f64,
    rr10: f64,
    doc_hit5: f64,
    recall5: f64,
    ndcg10: f64,
    lat: Vec<f64>,
}

impl Acc {
    fn json(&mut self) -> Value {
        let n = self.n.max(1) as f64;
        json!({
            "n": self.n,
            "recall@5": self.hit5 / n,
            "mrr@10": self.rr10 / n,
            "doc_recall@5": self.doc_hit5 / n,
            "passage_recall@5": self.recall5 / n,
            "ndcg@10": self.ndcg10 / n,
            "latency_ms_p50": pct(&mut self.lat, 0.5),
            "latency_ms_p95": pct(&mut self.lat, 0.95),
        })
    }
}

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

fn read_jsonl(path: &Path) -> Vec<Value> {
    std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("jsonl"))
        .collect()
}

fn open_store(dir: &Path, emb: Arc<dyn Embedder>) -> KnowledgeStore {
    let cfg = KnowledgeConfig::default();
    let opts = StoreOptions { pdf: nano_knowledge::PdfExtractor::in_process(), ..StoreOptions::default() };
    KnowledgeStore::open(&dir.join("nano.db"), cfg, Some(emb), opts).expect("open store")
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out_path = arg(&args, "--out");
    let rss_start = rss();
    let dir = arg(&args, "--embedder").map(PathBuf::from).or_else(|| StaticEmbedder::resolve_dir(None, None));
    let Some(dir) = dir else {
        eprintln!("static embedder not found (--embedder <dir>)");
        std::process::exit(2);
    };
    let t = Instant::now();
    let emb: Arc<dyn Embedder> = Arc::new(StaticEmbedder::load(&dir).expect("embedder"));
    let embedder_load_s = t.elapsed().as_secs_f64();
    let rss_embedder = rss();
    let mut report = json!({
        "embedder": emb.id(),
        "embedder_load_s": embedder_load_s,
        "config": {"chunk_tokens": KnowledgeConfig::default().chunk_tokens, "chunk_overlap_tokens": KnowledgeConfig::default().chunk_overlap_tokens, "candidates": 50, "rrf_k": 60, "variants": VARIANTS.iter().map(|v| json!({"name": v.name, "mode": v.mode.as_str(), "bm25_weight": v.bm25_weight, "min_dense_score": v.floor})).collect::<Vec<_>>()},
        "rss": {"start": rss_start, "after_embedder_load": rss_embedder},
        "host": {"loadavg": std::fs::read_to_string("/proc/loadavg").unwrap_or_default().trim()},
    });
    if let Some(own) = arg(&args, "--own") {
        report["own"] = eval_own(Path::new(&own), emb.clone());
    }
    if let Some(m) = arg(&args, "--miracl") {
        let limit = arg(&args, "--miracl-queries").and_then(|s| s.parse().ok()).unwrap_or(usize::MAX);
        let distractors = args.iter().any(|a| a == "--miracl-distractors");
        let key = if distractors { "miracl_ru_distractors" } else { "miracl_ru" };
        let db = arg(&args, "--db").map(PathBuf::from);
        report[key] = eval_miracl(Path::new(&m), emb.clone(), limit, distractors, db.as_deref());
    }
    report["rss"]["end"] = rss();
    let text = serde_json::to_string_pretty(&report).unwrap();
    println!("{text}");
    if let Some(p) = out_path {
        std::fs::write(p, text + "\n").expect("write --out");
    }
}

fn eval_own(root: &Path, emb: Arc<dyn Embedder>) -> Value {
    let tmp = tempfile::tempdir().unwrap();
    let store = open_store(tmp.path(), emb);
    let tenant = TenantId::local();
    let corpus = root.join("corpus").canonicalize().expect("corpus dir");
    let policy = PathPolicy::new([corpus.clone()]);
    let rss_before = rss();
    let t = Instant::now();
    let results = store.add_dir(&tenant, "eval", &corpus, &policy).expect("add_dir");
    let ingest_s = t.elapsed().as_secs_f64();
    for (name, r) in &results {
        if let Err(e) = r {
            panic!("ingest {name}: {e}");
        }
    }
    let docs: HashMap<String, String> =
        results.iter().map(|(name, r)| (name.clone(), r.as_ref().unwrap().document.id.clone())).collect();
    let stats = store.stats(None).unwrap();
    let rss_after_ingest = rss();

    let queries = read_jsonl(&root.join("queries.jsonl"));
    let mut acc: BTreeMap<String, Acc> = BTreeMap::new();
    let mut top1_dense: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
    let mut rel_dense: Vec<f64> = Vec::new();
    let mut failures: Vec<Value> = Vec::new();
    for q in &queries {
        let text = q["query"].as_str().unwrap();
        let typ = q["type"].as_str().unwrap();
        let lang = q["lang"].as_str().unwrap();
        let target = q["doc"].as_str().map(|d| {
            let id = docs.get(d).unwrap_or_else(|| panic!("query {} names unknown doc {d}", q["id"]));
            let ev = q["evidence"].as_str().unwrap();
            let body = store.document_text(&tenant, id).unwrap();
            let s = body.find(ev).unwrap_or_else(|| panic!("evidence {ev:?} not in extracted {d}"));
            (id.clone(), s, s + ev.len())
        });
        for v in &VARIANTS {
            let t = Instant::now();
            let r = store.search(&tenant, text, &v.opts()).unwrap();
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            if v.name == "dense" {
                let s = r.hits.first().and_then(|h| h.dense_score).unwrap_or(0.0) as f64;
                top1_dense.entry(if typ == "none" { "unanswerable" } else { "answerable" }).or_default().push(s);
            }
            let Some((doc_id, es, ee)) = &target else { continue };
            let relevant = |h: &SearchHit| &h.document_id == doc_id && overlaps(h.start, h.end, *es, *ee);
            let rank = r.hits.iter().position(relevant).map(|p| p + 1);
            let doc_rank = r.hits.iter().position(|h| &h.document_id == doc_id).map(|p| p + 1);
            if v.name == "dense"
                && let Some(h) = r.hits.iter().find(|h| relevant(h))
            {
                rel_dense.push(h.dense_score.unwrap_or(0.0) as f64);
            }
            if v.name == "hybrid" && rank.is_none_or(|r| r > 5) {
                failures.push(json!({"id": q["id"], "type": typ, "query": text, "rank": rank}));
            }
            for key in [format!("{}/all", v.name), format!("{}/{typ}", v.name), format!("{}/{lang}", v.name)] {
                let a = acc.entry(key).or_default();
                a.n += 1;
                a.hit5 += rank.is_some_and(|r| r <= 5) as u8 as f64;
                a.rr10 += rank.filter(|&r| r <= 10).map_or(0.0, |r| 1.0 / r as f64);
                a.doc_hit5 += doc_rank.is_some_and(|r| r <= 5) as u8 as f64;
                a.recall5 += rank.is_some_and(|r| r <= 5) as u8 as f64;
                a.ndcg10 += rank.filter(|&r| r <= 10).map_or(0.0, |r| 1.0 / ((r as f64) + 1.0).log2());
                a.lat.push(ms);
            }
        }
    }
    let rss_after_search = rss();
    let floors: Vec<Value> = [0.2f64, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]
        .iter()
        .map(|&f| {
            let keep = rel_dense.iter().filter(|&&s| s > f).count() as f64 / rel_dense.len().max(1) as f64;
            let none = top1_dense
                .get("unanswerable")
                .map_or(0.0, |v| v.iter().filter(|&&s| s <= f).count() as f64 / v.len().max(1) as f64);
            json!({"floor": f, "relevant_dense_hits_kept": keep, "unanswerable_dense_empty": none})
        })
        .collect();
    let summary = |v: &mut Vec<f64>| json!({"min": pct(v, 0.0), "p10": pct(v, 0.1), "median": pct(v, 0.5), "p90": pct(v, 0.9), "max": pct(v, 1.0)});
    json!({
        "documents": stats.documents,
        "chunks": stats.chunks,
        "raw_bytes": stats.raw_bytes,
        "index_bytes": stats.index_bytes,
        "queries": queries.len(),
        "ingest": {"seconds": ingest_s, "docs_per_s": stats.documents as f64 / ingest_s, "chunks_per_s": stats.chunks as f64 / ingest_s, "mb_per_s": stats.raw_bytes as f64 / 1048576.0 / ingest_s},
        "metrics": acc.iter_mut().map(|(k, a)| (k.clone(), a.json())).collect::<serde_json::Map<_, _>>(),
        "dense_top1_score": top1_dense.iter_mut().map(|(k, v)| (k.to_string(), summary(v))).collect::<serde_json::Map<_, _>>(),
        "relevant_chunk_dense_score": summary(&mut rel_dense),
        "dense_floor_calibration": floors,
        "hybrid_misses_at_5": failures,
        "rss": {"before_ingest": rss_before, "after_ingest": rss_after_ingest, "after_search": rss_after_search},
        "cached_vector_bytes": store.cached_vector_bytes(),
    })
}

fn overlaps(s: usize, e: usize, es: usize, ee: usize) -> bool {
    let inter = e.min(ee).saturating_sub(s.max(es));
    inter * 2 >= (ee - es).max(1)
}

/// Streams a passages JSONL file into the store (one line in memory at a time, so the
/// harness does not inflate the measured RSS). Returns (docids, raw bytes).
fn ingest_jsonl(store: &KnowledgeStore, tenant: &TenantId, path: &Path) -> (HashSet<String>, usize) {
    use std::io::BufRead;
    let file = std::fs::File::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut ids = HashSet::new();
    let mut raw = 0usize;
    for line in std::io::BufReader::new(file).lines() {
        let line = line.expect("read jsonl");
        if line.trim().is_empty() {
            continue;
        }
        let p: Value = serde_json::from_str(&line).expect("jsonl");
        let body = format!("# {}\n\n{}", p["title"].as_str().unwrap_or(""), p["text"].as_str().unwrap_or(""));
        raw += body.len();
        let docid = p["docid"].as_str().unwrap();
        let req = AddRequest {
            tenant,
            collection: "miracl",
            source: &format!("{docid}.md"),
            bytes: body.as_bytes(),
            replace_same_source: false,
        };
        store.add_bytes(&req).unwrap_or_else(|e| panic!("{docid}: {e}"));
        ids.insert(docid.to_string());
    }
    (ids, raw)
}

/// Docids of a passages JSONL file (without ingesting it).
fn jsonl_docids(path: &Path) -> HashSet<String> {
    use std::io::BufRead;
    let file = std::fs::File::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    std::io::BufReader::new(file)
        .lines()
        .map(|l| l.expect("read jsonl"))
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str::<Value>(&l).expect("jsonl")["docid"].as_str().unwrap().to_string())
        .collect()
}

fn eval_miracl(root: &Path, emb: Arc<dyn Embedder>, limit: usize, distractors: bool, db: Option<&Path>) -> Value {
    let mut qrels: HashMap<String, HashSet<String>> = HashMap::new();
    for line in std::fs::read_to_string(root.join("qrels.tsv")).unwrap().lines() {
        let p: Vec<&str> = line.split_whitespace().collect();
        if p.len() >= 4 && p[3] == "1" {
            qrels.entry(p[0].to_string()).or_default().insert(p[2].to_string());
        }
    }
    let topics: Vec<(String, String)> = std::fs::read_to_string(root.join("topics.tsv"))
        .unwrap()
        .lines()
        .filter_map(|l| l.split_once('\t').map(|(a, b)| (a.to_string(), b.to_string())))
        .collect();
    let tmp = tempfile::tempdir().unwrap();
    let dir = db.unwrap_or(tmp.path());
    std::fs::create_dir_all(dir).expect("--db dir");
    let store = open_store(dir, emb);
    let tenant = TenantId::new("miracl");
    let reuse = store.stats(None).unwrap().documents > 0;
    let rss_before = rss();
    let t = Instant::now();
    let (available, mut raw, mut distractor_count) = if reuse {
        let d = if distractors { jsonl_docids(&root.join("distractors.jsonl")).len() } else { 0 };
        (jsonl_docids(&root.join("passages.jsonl")), 0, d)
    } else {
        let (a, r) = ingest_jsonl(&store, &tenant, &root.join("passages.jsonl"));
        (a, r, 0)
    };
    if distractors && !reuse {
        let (d, r) = ingest_jsonl(&store, &tenant, &root.join("distractors.jsonl"));
        distractor_count = d.len();
        raw += r;
    }
    let ingest_s = t.elapsed().as_secs_f64();
    let stats = store.stats(None).unwrap();
    let rss_after_ingest = rss();

    let mut acc: BTreeMap<String, Acc> = BTreeMap::new();
    let mut used = 0usize;
    for (qid, text) in &topics {
        let Some(pos) = qrels.get(qid) else { continue };
        let pos: HashSet<&str> = pos.iter().map(String::as_str).filter(|d| available.contains(*d)).collect();
        if pos.is_empty() {
            continue;
        }
        if used >= limit {
            break;
        }
        used += 1;
        for v in &VARIANTS {
            let t = Instant::now();
            let r = store.search(&tenant, text, &v.opts()).unwrap();
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            // A passage can yield several chunks: collapse to passages, first hit wins.
            let mut seen = HashSet::new();
            let ids: Vec<&str> =
                r.hits.iter().map(|h| h.source.trim_end_matches(".md")).filter(|d| seen.insert(*d)).collect();
            let rank = ids.iter().position(|d| pos.contains(d)).map(|p| p + 1);
            let found5 = ids.iter().take(5).filter(|d| pos.contains(*d)).count();
            let dcg: f64 = ids
                .iter()
                .enumerate()
                .filter(|(_, d)| pos.contains(*d))
                .map(|(i, _)| 1.0 / ((i as f64) + 2.0).log2())
                .sum();
            let idcg: f64 = (0..pos.len().min(10)).map(|i| 1.0 / ((i as f64) + 2.0).log2()).sum();
            let a = acc.entry(v.name.to_string()).or_default();
            a.n += 1;
            a.hit5 += rank.is_some_and(|r| r <= 5) as u8 as f64;
            a.rr10 += rank.filter(|&r| r <= 10).map_or(0.0, |r| 1.0 / r as f64);
            a.doc_hit5 += rank.is_some_and(|r| r <= 5) as u8 as f64;
            a.recall5 += found5 as f64 / pos.len().min(5) as f64;
            a.ndcg10 += dcg / idcg;
            a.lat.push(ms);
        }
    }
    json!({
        "passages": stats.documents,
        "distractors": distractor_count,
        "chunks": stats.chunks,
        "raw_mib": raw as f64 / 1048576.0,
        "index_bytes": stats.index_bytes,
        "queries": used,
        "reused_index": reuse,
        "ingest": {"seconds": ingest_s, "docs_per_s": stats.documents as f64 / ingest_s, "chunks_per_s": stats.chunks as f64 / ingest_s, "mb_per_s": raw as f64 / 1048576.0 / ingest_s},
        "metrics": acc.iter_mut().map(|(k, a)| (k.clone(), a.json())).collect::<serde_json::Map<_, _>>(),
        "note": "recall@5 = share of queries with a relevant passage in the top 5 (success@5); passage_recall@5 = relevant passages found in top 5 / min(5, #relevant)",
        "rss": {"before_ingest": rss_before, "after_ingest": rss_after_ingest, "after_search": rss()},
        "cached_vector_bytes": store.cached_vector_bytes(),
    })
}
