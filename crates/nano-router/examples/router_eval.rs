//! Evaluate the router (Stage 1 + Stage 2 + route policy) on the router test split and on
//! external slices, and measure routing latency.
//!
//! ```text
//! cargo build -p nano-router --release --example router_eval
//! taskset -c 0 target/release/examples/router_eval [--classifier FILE] [--split test|dev]
//!     [--latency-passes 5] [--errors 40] [--out FILE.json]
//! ```
//!
//! Slices:
//! - `router-<split>`  — `datasets/router/<split>.jsonl` (expected route = the `route` field);
//! - `jafari-mix`      — the dev split of `datasets/quality/jafari-mix` (the flat folder,
//!   2757 tasks in Mix v1; the frozen `test/` split is not read), context + input as the
//!   engine receives them; never used for training;
//! - `algo-test`, `algo-traps` — `datasets/algo` (algorithmic classes; traps must *not* be
//!   answered by the Algorithmic Engine, routing them to it is fine because it refuses).
//!
//! Availability for the expected routes: knowledge engine wired, no specialist executors.
//! "False ALGORITHMIC" = route ALGORITHMIC for a task whose class is not algorithmic;
//! "false algorithmic answer" = additionally the Algorithmic Engine produces an answer
//! (what the user would actually see; otherwise the engine re-plans to NEURAL).

use nano_algo::AlgoExecutor;
use nano_algo::common::Module;
use nano_core::config::RouterConfig;
use nano_core::normalize::normalize;
use nano_core::profile::HardwareProfile;
use nano_core::{NormalizedRequest, Request, RouteKind, TaskClass};
use nano_router::classifier::Classifier;
use nano_router::{Availability, NanoRouter, algorithmic_handler, class_route, is_algorithmic};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

struct Row {
    id: String,
    class: TaskClass,
    route: RouteKind,
    text: String,
    tags: Vec<String>,
    /// Expected answer is a refusal (`check.type = not_applicable`).
    trap: bool,
}

fn load(path: &Path, avail: &Availability) -> Vec<Row> {
    let raw = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    raw.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let v: Value = serde_json::from_str(l).expect("valid JSONL");
            let input = v["input"].as_str().expect("input").to_string();
            let text = match v["context"].as_str() {
                Some(c) if !c.is_empty() => format!("{c}\n\n{input}"),
                _ => input,
            };
            let class: TaskClass = serde_json::from_value(v["class"].clone()).expect("known class");
            let route = match v["route"].as_str() {
                Some(r) => serde_json::from_value(Value::String(r.to_string())).expect("known route"),
                None => class_route(class, avail).0,
            };
            let tags = v["tags"]
                .as_array()
                .map(|a| a.iter().filter_map(|t| t.as_str().map(String::from)).collect())
                .unwrap_or_default();
            Row {
                id: v["id"].as_str().unwrap_or("").to_string(),
                class,
                route,
                text,
                tags,
                trap: v["check"]["type"].as_str() == Some("not_applicable"),
            }
        })
        .collect()
}

#[derive(Default)]
struct Acc {
    n: usize,
    route_ok: usize,
    class_ok: usize,
    non_algo: usize,
    false_algo: usize,
    false_algo_answered: usize,
    algo: usize,
    algo_routed: usize,
    traps_answered: usize,
    traps: usize,
    /// Algorithmic-class tasks not routed ALGORITHMIC that the class module would answer.
    algo_miss_answerable: usize,
    /// ... and that no module answers (ALGORITHMIC would re-plan to NEURAL anyway).
    algo_miss_unanswerable: usize,
}

impl Acc {
    fn json(&self) -> Value {
        let r = |a: usize, b: usize| {
            if b == 0 { Value::Null } else { json!((a as f64 / b as f64 * 10_000.0).round() / 10_000.0) }
        };
        json!({
            "n": self.n,
            "route_accuracy": r(self.route_ok, self.n),
            "class_accuracy": r(self.class_ok, self.n),
            "false_algorithmic": self.false_algo,
            "false_algorithmic_rate_all": r(self.false_algo, self.n),
            "false_algorithmic_rate_non_algo": r(self.false_algo, self.non_algo),
            "false_algorithmic_answered": self.false_algo_answered,
            "algorithmic_recall": r(self.algo_routed, self.algo),
            "traps": self.traps,
            "traps_answered_by_algo": self.traps_answered,
            "algo_miss_answerable": self.algo_miss_answerable,
            "algo_miss_unanswerable": self.algo_miss_unanswerable,
            "effective_route_accuracy": r(self.route_ok + self.algo_miss_unanswerable, self.n),
        })
    }
}

fn pct(v: &mut [f64], q: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f64::total_cmp);
    let i = ((v.len() as f64 - 1.0) * q).round() as usize;
    v[i]
}

fn main() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let ds = root.join("../../datasets");
    let mut classifier: Option<PathBuf> = None;
    let mut split = "test".to_string();
    let mut passes = 5usize;
    let mut show_errors = 40usize;
    let mut out: Option<PathBuf> = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = || args.next().expect("value");
        match a.as_str() {
            "--classifier" => classifier = Some(PathBuf::from(val())),
            "--split" => split = val(),
            "--latency-passes" => passes = val().parse().expect("number"),
            "--errors" => show_errors = val().parse().expect("number"),
            "--out" => out = Some(PathBuf::from(val())),
            _ => {
                eprintln!(
                    "usage: router_eval [--classifier FILE] [--split test|dev] [--latency-passes N] [--errors N] [--out FILE]"
                );
                std::process::exit(2);
            }
        }
    }
    let avail = Availability { neural: true, retrieval: true, rerank: false, specialists: Default::default() };
    let cfg = RouterConfig::default();
    let clf = Arc::new(match &classifier {
        Some(p) => Classifier::load(p).expect("classifier"),
        None => Classifier::builtin().expect("builtin classifier"),
    });
    let router = NanoRouter::with_classifier(clf.clone(), &cfg, avail.clone());
    let algo = AlgoExecutor::new();
    let limits = HardwareProfile::C.limits();

    let mix: Vec<PathBuf> = {
        let mut v: Vec<PathBuf> = std::fs::read_dir(ds.join("quality/jafari-mix"))
            .expect("jafari-mix")
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "jsonl"))
            .collect();
        v.sort();
        v
    };
    let mut slices: Vec<(String, Vec<Row>)> =
        vec![(format!("router-{split}"), load(&ds.join(format!("router/{split}.jsonl")), &avail))];
    slices.push(("jafari-mix".into(), mix.iter().flat_map(|p| load(p, &avail)).collect()));
    slices.push(("algo-test".into(), load(&ds.join("algo/test.jsonl"), &avail)));
    slices.push(("algo-traps".into(), load(&ds.join("algo/traps.jsonl"), &avail)));

    let mut report = serde_json::Map::new();
    let mut all_reqs: Vec<NormalizedRequest> = Vec::new();
    for (name, rows) in &slices {
        let mut total = Acc::default();
        let mut groups: BTreeMap<String, Acc> = BTreeMap::new();
        let mut per_class: BTreeMap<String, Acc> = BTreeMap::new();
        let mut by_stage: BTreeMap<String, usize> = BTreeMap::new();
        let mut confusion: BTreeMap<String, usize> = BTreeMap::new();
        let mut errors = Vec::new();
        let mut traps_answered = Vec::new();
        for row in rows {
            let req = normalize(Request::prompt(row.text.clone()), &limits);
            let d = router.decide(&req);
            let stage = d.decided_by.split(':').next().unwrap_or("").to_string();
            *by_stage.entry(stage).or_default() += 1;
            let route_ok = d.route == row.route;
            let class_ok = d.class == row.class;
            let answered =
                d.route == RouteKind::Algorithmic && algo.run(algorithmic_handler(&d), &req.text, req.language).is_ok();
            // Would the module of the true class answer it? (coverage of the Algorithmic Engine)
            let coverable = is_algorithmic(row.class)
                && d.route != RouteKind::Algorithmic
                && Module::ALL
                    .iter()
                    .find(|m| m.class() == row.class)
                    .is_some_and(|m| algo.run(m.as_str(), &req.text, req.language).is_ok());
            let mut keys = vec!["all".to_string()];
            if row.tags.iter().any(|t| t == "hard_negative") {
                keys.push("hard_negative".into());
            }
            if row.tags.iter().any(|t| t == "tpl:heldout") {
                keys.push("heldout_templates".into());
            }
            for k in [row.class.as_str().to_string()].iter().chain(keys.iter()) {
                let acc = if k == "all" {
                    &mut total
                } else if keys.contains(k) {
                    groups.entry(k.clone()).or_default()
                } else {
                    per_class.entry(k.clone()).or_default()
                };
                acc.n += 1;
                acc.route_ok += usize::from(route_ok);
                acc.class_ok += usize::from(class_ok);
                if is_algorithmic(row.class) {
                    acc.algo += 1;
                    acc.algo_routed += usize::from(d.route == RouteKind::Algorithmic);
                    if d.route != RouteKind::Algorithmic {
                        acc.algo_miss_answerable += usize::from(coverable);
                        acc.algo_miss_unanswerable += usize::from(!coverable && !row.trap);
                    }
                } else {
                    acc.non_algo += 1;
                    if d.route == RouteKind::Algorithmic {
                        acc.false_algo += 1;
                        acc.false_algo_answered += usize::from(answered);
                    }
                }
                if row.trap {
                    acc.traps += 1;
                    acc.traps_answered += usize::from(answered);
                }
            }
            if row.trap && answered && traps_answered.len() < show_errors {
                traps_answered.push(json!({"id": row.id, "decided_by": d.decided_by, "text": row.text.chars().take(100).collect::<String>()}));
            }
            if !route_ok {
                *confusion.entry(format!("{}→{} ({}→{})", row.route, d.route, row.class, d.class)).or_default() += 1;
                if errors.len() < show_errors {
                    errors.push(json!({
                        "id": row.id, "class": row.class, "route": row.route, "got_class": d.class, "got_route": d.route,
                        "confidence": d.confidence, "decided_by": d.decided_by,
                        "text": row.text.chars().take(140).collect::<String>(),
                    }));
                }
            }
            all_reqs.push(req);
        }
        let mut conf: Vec<(String, usize)> = confusion.into_iter().collect();
        conf.sort_by_key(|c| std::cmp::Reverse(c.1));
        eprintln!("== {name}: {}", total.json());
        for (k, g) in &groups {
            eprintln!("   {k}: {}", g.json());
        }
        for (k, n) in conf.iter().take(12) {
            eprintln!("   miss {n:>3}  {k}");
        }
        report.insert(
            name.clone(),
            json!({
                "total": total.json(),
                "groups": groups.iter().map(|(k, g)| (k.clone(), g.json())).collect::<serde_json::Map<_, _>>(),
                "per_class": per_class.iter().map(|(k, g)| (k.clone(), g.json())).collect::<serde_json::Map<_, _>>(),
                "decided_by_stage": by_stage,
                "top_confusions": conf.iter().take(25).map(|(k, n)| json!([k, n])).collect::<Vec<_>>(),
                "errors": errors,
                "refusal_traps_answered": traps_answered,
            }),
        );
    }

    // Latency of the full decision (normalize excluded; it is the engine's step 1).
    let mut lat = Vec::with_capacity(all_reqs.len() * passes);
    let mut per_req: Vec<Vec<f64>> = vec![Vec::with_capacity(passes); all_reqs.len()];
    for _ in 0..passes {
        for (i, r) in all_reqs.iter().enumerate() {
            let t0 = Instant::now();
            let d = router.decide(r);
            let us = t0.elapsed().as_secs_f64() * 1e6;
            lat.push(us);
            per_req[i].push(us);
            std::hint::black_box(d);
        }
    }
    // On a shared host a raw sample includes preemption by other processes. The median of a
    // request's repeats is its routing cost without those spikes; the p99 over requests of
    // that median is the tail of the routing cost itself (long inputs, many detectors).
    let mut medians: Vec<(f64, usize)> = per_req
        .iter_mut()
        .enumerate()
        .map(|(i, v)| {
            v.sort_by(f64::total_cmp);
            (v[v.len() / 2], i)
        })
        .collect();
    let mut med: Vec<f64> = medians.iter().map(|m| m.0).collect();
    medians.sort_by(|a, b| b.0.total_cmp(&a.0));
    let slowest: Vec<Value> = medians
        .iter()
        .take(5)
        .map(|(us, i)| {
            json!({"median_us": us, "chars": all_reqs[*i].text.chars().count(),
            "text": all_reqs[*i].text.chars().take(80).collect::<String>()})
        })
        .collect();
    let loadavg = std::fs::read_to_string("/proc/loadavg").unwrap_or_default().trim().to_string();
    let latency = json!({
        "n": lat.len(),
        "requests": all_reqs.len(),
        "passes": passes,
        "p50_us": pct(&mut lat, 0.50),
        "p95_us": pct(&mut lat, 0.95),
        "p99_us": pct(&mut lat, 0.99),
        "max_us": pct(&mut lat, 1.0),
        "request_median_p50_us": pct(&mut med, 0.50),
        "request_median_p99_us": pct(&mut med, 0.99),
        "request_median_max_us": pct(&mut med, 1.0),
        "slowest_requests": slowest,
        "loadavg": loadavg,
        "note": "run under `taskset -c 0` to approximate Profile A (1 core); host shared with other jobs = noisy; \
                 request_median_* = per-request median over the passes (preemption spikes removed)",
    });
    eprintln!("== latency: {latency}");
    let summary = json!({
        "classifier": {"id": clf.id(), "bytes": clf.size_bytes(), "meta": clf.meta()},
        "router_config": {"algorithmic_min_confidence": cfg.algorithmic_min_confidence, "min_confidence": cfg.min_confidence},
        "availability": {"retrieval": true, "specialists": []},
        "slices": report,
        "latency": latency,
    });
    let text = serde_json::to_string_pretty(&summary).expect("json");
    match out {
        Some(p) => std::fs::write(&p, text).expect("write report"),
        None => println!("{text}"),
    }
}
