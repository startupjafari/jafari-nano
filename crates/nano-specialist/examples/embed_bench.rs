//! Static embedder micro-benchmark, comparable to the Phase 0 Python harness
//! (`research/phase0-spike/embed_bench.py`): load time, RSS deltas, single-query
//! latency, long-passage throughput and the 32-query retrieval pilot.
//!
//! `taskset -c 0 cargo run --release -p nano-specialist --example embed_bench [-- <model_dir>]`
//! Prints one JSON object. RSS is read from `/proc/self/status` (Linux).

use nano_core::{EmbedKind, Embedder};
use nano_specialist::StaticEmbedder;
use serde_json::{Value, json};
use std::path::PathBuf;
use std::time::Instant;

fn rss_mib() -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines().find(|l| l.starts_with("VmRSS:")).and_then(|l| l.split_whitespace().nth(1)?.parse::<f64>().ok())
        })
        .map_or(0.0, |kb| kb / 1024.0)
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

fn main() {
    let dir = std::env::args().nth(1).map(PathBuf::from).or_else(|| StaticEmbedder::resolve_dir(None, None));
    let Some(dir) = dir else {
        eprintln!("static embedder not found; pass the model directory");
        std::process::exit(2);
    };
    let texts: Value = serde_json::from_str(include_str!("phase0_texts.json")).expect("fixture");
    let passages: Vec<(String, String)> = texts["passages"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), v.as_str().unwrap().to_string()))
        .collect();
    let queries: Vec<(String, String, String)> = texts["queries"]
        .as_array()
        .unwrap()
        .iter()
        .map(|q| {
            (
                q["kind"].as_str().unwrap().into(),
                q["passage"].as_str().unwrap().into(),
                q["text"].as_str().unwrap().into(),
            )
        })
        .collect();

    let rss0 = rss_mib();
    let t = Instant::now();
    let emb = StaticEmbedder::load(&dir).expect("load");
    let load_s = t.elapsed().as_secs_f64();
    let rss_load = rss_mib();

    // Single-query latency: 32 queries × 50 rounds, one at a time.
    let mut lat = Vec::new();
    for _ in 0..50 {
        for (_, _, q) in &queries {
            let t = Instant::now();
            let v = emb.embed(&[q.as_str()], EmbedKind::Query).unwrap();
            lat.push(t.elapsed().as_secs_f64() * 1000.0);
            std::hint::black_box(v);
        }
    }
    lat.sort_by(f64::total_cmp);
    let rss_queries = rss_mib();

    // Long passages: all 24 passages joined (as in Phase 0), batches of 16.
    let long: String = passages.iter().map(|(_, p)| p.as_str()).collect::<Vec<_>>().join(" ");
    let long_tokens = emb.token_ids(&long).len();
    let batch: Vec<&str> = vec![long.as_str(); 16];
    let t = Instant::now();
    let mut n = 0;
    while t.elapsed().as_secs_f64() < 3.0 {
        std::hint::black_box(emb.embed(&batch, EmbedKind::Passage).unwrap());
        n += batch.len();
    }
    let docs_per_s = n as f64 / t.elapsed().as_secs_f64();
    let rss_long = rss_mib();

    // Retrieval pilot (same metric as Phase 0: recall@1/@3, MRR over 24 passages).
    let pv: Vec<Vec<f32>> =
        emb.embed(&passages.iter().map(|(_, p)| p.as_str()).collect::<Vec<_>>(), EmbedKind::Passage).unwrap();
    let mut by_kind: std::collections::BTreeMap<String, (usize, usize, usize, f64)> = Default::default();
    for (kind, target, q) in &queries {
        let qv = emb.embed_one(q);
        let mut scored: Vec<(f32, &str)> =
            pv.iter().zip(&passages).map(|(v, (id, _))| (dot(&qv, v), id.as_str())).collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        let rank = scored.iter().position(|(_, id)| id == target).unwrap() + 1;
        for k in [kind.as_str(), "all"] {
            let e = by_kind.entry(k.to_string()).or_default();
            e.0 += 1;
            e.1 += (rank == 1) as usize;
            e.2 += (rank <= 3) as usize;
            e.3 += 1.0 / rank as f64;
        }
    }
    let pilot: serde_json::Map<String, Value> = by_kind
        .into_iter()
        .map(|(k, (n, r1, r3, mrr))| {
            (k, json!({"n": n, "recall@1": r1 as f64 / n as f64, "recall@3": r3 as f64 / n as f64, "mrr": mrr / n as f64}))
        })
        .collect();

    let out = json!({
        "embedder": emb.id(),
        "dim": emb.dim(),
        "table_mib": emb.table_bytes() as f64 / 1048576.0,
        "load_s": load_s,
        "rss_mib": {"before_load": rss0, "after_load": rss_load, "after_queries": rss_queries, "after_long_batches": rss_long},
        "rss_increase_mib": {"after_load": rss_load - rss0, "after_queries": rss_queries - rss0, "after_long_batches": rss_long - rss0},
        "query_latency_ms": {"median": percentile(&lat, 0.5), "p95": percentile(&lat, 0.95), "p99": percentile(&lat, 0.99), "n": lat.len()},
        "long_passage": {"tokens": long_tokens, "docs_per_s": docs_per_s},
        "retrieval_pilot": pilot,
    });
    println!("{}", serde_json::to_string_pretty(&out).unwrap());
}
