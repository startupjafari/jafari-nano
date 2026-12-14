//! Phase 6 measurement: the jafari-mix dev split through the whole engine (router →
//! planner → executors → validators → escalation) with real models, per mode, against the
//! B-0 baseline (direct model calls, same split, same models, same host, same checkers).
//!
//! ```text
//! NANO_TEST_LLAMA_DIR=~/.cache/jafari-nano/runtimes/llama-b12859/llama-b12859 \
//! NANO_TEST_MODELS_DIR=~/.cache/jafari-nano/models \
//! cargo run -p nano-engine --release --example engine_eval -- \
//!     [--modes fast,standard,deep] [--baseline small,standard] [--deep-per-class 2] \
//!     [--limit N] [--per-class N] [--threads 2] [--out FILE.json] [--table-out FRAGMENT.json]
//! ```
//!
//! CPU = user+system time of this process tree (engine + llama-server children) around
//! each request, the same `proc_tree` method as nano-bench B-0. The exact cache is off so
//! every request is computed. Models: tiers small/standard/deep = Qwen3.5-0.8B/2B/4B
//! (Q4_K_M), registered with explicit tiers; profile C limits (two models resident, so
//! Fast/Standard never reload), 2 inference threads like B-0.

use nano_bench::checker::{self, Answer};
use nano_bench::dataset::{self, Filter, Split, Task};
use nano_bench::procfs;
use nano_bench::stats::wilson;
use nano_core::config::NanoConfig;
use nano_core::{
    GenParams, GenRequest, HardwareProfile, Message, Mode, ModelId, NanoError, NeuralTier, Request, Response, TaskClass,
};
use nano_engine::{EngineBuilder, Sampling};
use nano_infer::{
    BackendEntry, ImportMode, ImportOptions, LlamaServerBackend, LlamaServerConfig, ManagerConfig, ModelManager,
    ModelRegistry,
};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

const MODELS: [(&str, NeuralTier, &str); 3] = [
    ("Qwen3.5-0.8B-Q4_K_M.gguf", NeuralTier::Small, "small"),
    ("Qwen3.5-2B-Q4_K_M.gguf", NeuralTier::Standard, "standard"),
    ("Qwen3.5-4B-Q4_K_M.gguf", NeuralTier::Deep, "deep"),
];

#[derive(Debug, Clone)]
struct Row {
    id: String,
    class: TaskClass,
    pass: bool,
    detail: String,
    latency_ms: f64,
    cpu_s: f64,
    route: String,
    executor: String,
    model: Option<String>,
    first_attempt: Option<String>,
    escalations: usize,
    replanned: bool,
    degraded: bool,
    completion_tokens: u32,
    error: Option<String>,
}

fn tree_cpu() -> f64 {
    procfs::cpu_seconds_of(std::process::id()).unwrap_or(f64::NAN)
}

fn first_attempt(r: &Response) -> Option<String> {
    r.provenance.decision.as_ref()?.reasons.iter().find_map(|x| x.strip_prefix("attempt: ").map(|s| s.to_string()))
}

fn row_of(task: &Task, res: &Result<Response, NanoError>, latency_ms: f64, cpu_s: f64) -> Row {
    let (verdict, error) = match res {
        Ok(r) => (checker::check(task, &Answer::Text(&r.text())), None),
        Err(NanoError::NotApplicable { .. }) => (checker::check(task, &Answer::NotApplicable), None),
        Err(e) => (
            checker::Verdict { pass: false, detail: format!("error: {e}"), ungraded: false },
            Some(e.code().to_string()),
        ),
    };
    let (route, executor, model, first, escalations, replanned, degraded, toks) = match res {
        Ok(r) => (
            r.provenance.route.to_string(),
            r.provenance.executor.clone(),
            r.provenance.model.as_ref().map(|m| m.to_string()),
            first_attempt(r),
            r.provenance.escalations.len(),
            r.provenance.decision.as_ref().is_some_and(|d| d.decided_by.starts_with("replan:")),
            r.provenance.degraded,
            r.stats.completion_tokens,
        ),
        Err(_) => ("error".into(), String::new(), None, None, 0, false, false, 0),
    };
    Row {
        id: task.id.clone(),
        class: task.class,
        pass: verdict.pass,
        detail: verdict.detail,
        latency_ms,
        cpu_s,
        route,
        executor,
        model,
        first_attempt: first,
        escalations,
        replanned,
        degraded,
        completion_tokens: toks,
        error,
    }
}

fn pct(v: &[f64], q: f64) -> Option<f64> {
    let mut s: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect();
    if s.is_empty() {
        return None;
    }
    s.sort_by(f64::total_cmp);
    Some(s[((s.len() as f64 - 1.0) * q).round() as usize])
}

fn summary(rows: &[Row]) -> Value {
    let n = rows.len() as u64;
    let k = rows.iter().filter(|r| r.pass).count() as u64;
    let cpu: f64 = rows.iter().map(|r| r.cpu_s).filter(|c| c.is_finite()).sum();
    let lat: Vec<f64> = rows.iter().map(|r| r.latency_ms).collect();
    let (lo, hi) = wilson(k, n, 1.959964);
    let mut by_route: BTreeMap<String, u64> = BTreeMap::new();
    for r in rows {
        *by_route.entry(r.route.clone()).or_default() += 1;
    }
    json!({
        "n": n, "correct": k, "accuracy": if n > 0 { k as f64 / n as f64 } else { 0.0 },
        "ci95": [lo, hi],
        "cpu_s": cpu,
        "cpu_s_per_task": if n > 0 { cpu / n as f64 } else { 0.0 },
        "cpu_s_per_correct": if k > 0 { Some(cpu / k as f64) } else { None },
        "latency_ms_p50": pct(&lat, 0.5), "latency_ms_p95": pct(&lat, 0.95),
        "by_route": by_route,
        "escalated": rows.iter().filter(|r| r.escalations > 0).count(),
        "replanned": rows.iter().filter(|r| r.replanned).count(),
        "degraded": rows.iter().filter(|r| r.degraded).count(),
        "errors": rows.iter().filter(|r| r.error.is_some()).count(),
        "completion_tokens": rows.iter().map(|r| u64::from(r.completion_tokens)).sum::<u64>(),
    })
}

fn by_class(rows: &[Row]) -> Value {
    let mut m: BTreeMap<String, Vec<Row>> = BTreeMap::new();
    for r in rows {
        m.entry(r.class.as_str().to_string()).or_default().push(r.clone());
    }
    Value::Object(m.into_iter().map(|(c, rs)| (c, summary(&rs))).collect())
}

fn rows_json(rows: &[Row]) -> Value {
    Value::Array(
        rows.iter()
            .map(|r| {
                json!({
                    "id": r.id, "class": r.class, "pass": r.pass, "detail": r.detail.chars().take(160).collect::<String>(),
                    "latency_ms": r.latency_ms, "cpu_s": r.cpu_s, "route": r.route, "executor": r.executor,
                    "model": r.model, "first_attempt": r.first_attempt, "escalations": r.escalations,
                    "replanned": r.replanned, "degraded": r.degraded, "completion_tokens": r.completion_tokens,
                    "error": r.error,
                })
            })
            .collect(),
    )
}

/// Table fragment (quality/cost table) for options the B-0 smoke cannot measure:
/// `algorithmic` (tasks the router sent to the Algorithmic Engine) and `formalize:<tier>`
/// (program-aided attempts; a refusal that fell back to direct neural counts as a miss).
fn table_fragment(mode_rows: &BTreeMap<String, Vec<Row>>, source_id: &str) -> Vec<Value> {
    let mut cells: BTreeMap<(String, String), Vec<&Row>> = BTreeMap::new();
    // Deep runs self-consistency and thinking: a different procedure, not this cell.
    for (_, rows) in mode_rows.iter().filter(|(m, _)| m.as_str() != "deep") {
        for r in rows {
            let Some(a) = &r.first_attempt else { continue };
            let option = if a.starts_with("algorithmic") {
                "algorithmic".to_string()
            } else if a.starts_with("formalize:") {
                a.clone()
            } else {
                continue;
            };
            cells.entry((r.class.as_str().to_string(), option)).or_default().push(r);
        }
    }
    cells
        .into_iter()
        .map(|((class, option), rs)| {
            let n = rs.len() as u64;
            // Credit the option only when it produced the final answer itself.
            let own = |r: &&Row| !r.replanned && r.escalations == 0;
            let k = rs.iter().filter(|r| own(r) && r.pass).count() as u64;
            let answered = rs.iter().filter(|r| own(r) && r.executor.starts_with("algo.")).count() as f64;
            let (lo, hi) = wilson(k, n, 1.959964);
            let cpu: Vec<f64> = rs.iter().map(|r| r.cpu_s).filter(|c| c.is_finite()).collect();
            let lat: Vec<f64> = rs.iter().map(|r| r.latency_ms).collect();
            let toks: Vec<f64> = rs.iter().map(|r| f64::from(r.completion_tokens)).collect();
            json!({
                "class": class, "option": option, "n": n,
                "quality": (k as f64 / n as f64 * 10_000.0).round() / 10_000.0,
                "ci95": [(lo * 10_000.0).round() / 10_000.0, (hi * 10_000.0).round() / 10_000.0],
                "coverage": (answered / n as f64 * 10_000.0).round() / 10_000.0,
                "cpu_s_per_task": if cpu.is_empty() { None } else { Some(cpu.iter().sum::<f64>() / cpu.len() as f64) },
                "latency_ms_p50": pct(&lat, 0.5), "latency_ms_p95": pct(&lat, 0.95),
                "completion_tokens_p99": pct(&toks, 0.99).map(|v| v as u32),
                "source": source_id,
            })
        })
        .collect()
}

fn usage() -> ! {
    eprintln!(
        "usage: engine_eval [--modes fast,standard,deep] [--baseline small,standard|none] [--deep-per-class N] \
         [--limit N] [--per-class N] [--threads N] [--out FILE] [--table-out FILE]"
    );
    std::process::exit(2)
}

#[tokio::main(flavor = "multi_thread", worker_threads = 2)]
async fn main() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut modes = vec!["fast".to_string(), "standard".to_string(), "deep".to_string()];
    let mut baseline = vec!["small".to_string(), "standard".to_string()];
    let mut deep_per_class = 2usize;
    let mut limit: Option<usize> = None;
    let mut per_class: Option<usize> = None;
    let mut threads = 2u32;
    let mut out: Option<PathBuf> = None;
    let mut table_out: Option<PathBuf> = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = || args.next().unwrap_or_else(|| usage());
        match a.as_str() {
            "--modes" => modes = val().split(',').map(String::from).collect(),
            "--baseline" => {
                baseline = val().split(',').filter(|s| *s != "none" && !s.is_empty()).map(String::from).collect()
            }
            "--deep-per-class" => deep_per_class = val().parse().unwrap_or_else(|_| usage()),
            "--limit" => limit = Some(val().parse().unwrap_or_else(|_| usage())),
            "--per-class" => per_class = Some(val().parse().unwrap_or_else(|_| usage())),
            "--threads" => threads = val().parse().unwrap_or_else(|_| usage()),
            "--out" => out = Some(PathBuf::from(val())),
            "--table-out" => table_out = Some(PathBuf::from(val())),
            _ => usage(),
        }
    }
    let llama = std::env::var_os("NANO_TEST_LLAMA_DIR").map(PathBuf::from).unwrap_or_else(|| usage());
    let models_dir = std::env::var_os("NANO_TEST_MODELS_DIR").map(PathBuf::from).unwrap_or_else(|| usage());

    // Dataset: jafari-mix dev split; `--per-class N` selects exactly what
    // `nano-bench quality --split dev --limit-per-class N` selects (RU/EN round-robin in
    // file order), so a B-0 file of nano-bench covers the same tasks.
    let mix = root.join("datasets/quality/jafari-mix");
    let ds = dataset::load(&[mix]).expect("jafari-mix");
    let dev = |n: Option<usize>, from: &[Task]| {
        Filter { splits: vec![Split::Dev], limit_per_class: n, ..Default::default() }.apply(from)
    };
    let mut tasks: Vec<Task> = dev(per_class, &ds.tasks);
    if let Some(l) = limit {
        tasks.truncate(l);
    }
    // Tasks that need the knowledge corpus (B-0 pastes its first KBs; the engine needs a
    // Knowledge Engine, which this harness does not wire): reported separately.
    let needs_kb: BTreeSet<String> = tasks.iter().filter(|t| t.needs_collection()).map(|t| t.id.clone()).collect();
    eprintln!("{} dev tasks ({} need the knowledge corpus)", tasks.len(), needs_kb.len());
    let contained = |rows: &[Row]| -> Value {
        let r: Vec<Row> = rows.iter().filter(|r| !needs_kb.contains(&r.id)).cloned().collect();
        summary(&r)
    };

    // Registry with explicit tiers; one Model Manager shared by all runs (models stay warm).
    let tmp = tempfile::TempDir::new().expect("tempdir");
    let registry = ModelRegistry::open(&tmp.path().join("nano.db"), &models_dir, &[]).expect("registry");
    let mut ids: BTreeMap<&str, ModelId> = BTreeMap::new();
    for (file, tier, name) in MODELS {
        let path = models_dir.join(file);
        if !path.is_file() {
            eprintln!("missing {file}: tier {name} unavailable");
            continue;
        }
        let rec = registry
            .add_local(&path, &ImportOptions { mode: ImportMode::InPlace, tier: Some(tier), ..Default::default() })
            .expect("register model");
        ids.insert(name, rec.spec.id.clone());
    }
    let limits = HardwareProfile::C.limits();
    let mut mc = ManagerConfig::new(limits);
    mc.threads = Some(threads);
    mc.unload_idle = None;
    let backend = LlamaServerBackend::new(LlamaServerConfig::new(&llama)).expect("usable llama.cpp runtime");
    let manager =
        ModelManager::builder(mc, Arc::new(registry)).local_backend(BackendEntry::llama(Arc::new(backend))).build();

    let load_before = procfs::loadavg();
    let started = Instant::now();
    let mut report = serde_json::Map::new();
    let mut baselines = serde_json::Map::new();
    let models: BTreeMap<&str, String> = ids.iter().map(|(k, v)| (*k, v.to_string())).collect();
    let meta = json!({
        "schema": "jafari-nano.engine-eval.v1",
        "split": "dev",
        "dataset": "datasets/quality/jafari-mix",
        "tasks": tasks.len(),
        "models": models,
        "profile_limits": "C (2 resident models); models preloaded before every run",
        "threads": threads,
        "baseline_generation": "B-0 settings: one user message, temperature 0, max_tokens 256, seed 42, thinking off, cache_prompt false",
        "engine_config": "NanoConfig::default() with exact/semantic cache and memory off (every request is computed); greedy sampling (temperature 0, seed 42) like B-0",
        "cpu_method": "proc_tree: user+system s of this process, reaped children and live llama-server children, per request",
        "selection": format!("Filter{{split dev, limit_per_class {per_class:?}}} (= nano-bench --limit-per-class)"),
        "deep_subset": format!("limit_per_class {deep_per_class} of the selection"),
        "needs_knowledge_corpus": needs_kb.iter().collect::<Vec<_>>(),
        "loadavg_before": load_before,
        "host_cpus": std::thread::available_parallelism().map_or(0, |n| n.get()),
    });
    // Partial results are written after every run, so a late failure loses nothing.
    let save = |baselines: &serde_json::Map<String, Value>, report: &serde_json::Map<String, Value>| {
        if let Some(p) = &out {
            let mut v = meta.clone();
            v["complete"] = json!(false);
            v["wall_s"] = json!(started.elapsed().as_secs_f64());
            v["baseline_b0_rerun"] = Value::Object(baselines.clone());
            v["modes"] = Value::Object(report.clone());
            std::fs::write(p, serde_json::to_string_pretty(&v).unwrap()).expect("write report");
        }
    };

    // B-0 rerun in this harness: direct calls with the B-0 generation settings.
    for name in &baseline {
        let Some(id) = ids.get(name.as_str()).cloned() else { continue };
        manager.load(&id).await.expect("load baseline model");
        let mut rows = Vec::new();
        for t in &tasks {
            let req = GenRequest {
                messages: vec![Message::user(t.prompt())],
                prompt: None,
                params: GenParams {
                    max_tokens: 256,
                    temperature: 0.0,
                    seed: Some(42),
                    thinking: false,
                    ..GenParams::default()
                },
                json_schema: None,
                cache_prompt: false,
            };
            let c0 = tree_cpu();
            let t0 = Instant::now();
            let res = manager.generate(&id, req, None, nano_core::CancellationToken::new()).await;
            let lat = t0.elapsed().as_secs_f64() * 1000.0;
            let cpu = tree_cpu() - c0;
            let (pass, detail, toks, err) = match &res {
                Ok(o) => {
                    let v = checker::check(t, &Answer::Text(&o.text));
                    (v.pass, v.detail, o.stats.completion_tokens, None)
                }
                Err(e) => (false, e.to_string(), 0, Some(e.code().to_string())),
            };
            rows.push(Row {
                id: t.id.clone(),
                class: t.class,
                pass,
                detail,
                latency_ms: lat,
                cpu_s: cpu,
                route: "b0".into(),
                executor: "b0".into(),
                model: Some(id.to_string()),
                first_attempt: None,
                escalations: 0,
                replanned: false,
                degraded: false,
                completion_tokens: toks,
                error: err,
            });
        }
        let s = summary(&rows);
        eprintln!("B-0 {name} ({id}): {s}");
        baselines.insert(
            name.clone(),
            json!({"model": id, "summary": s, "summary_self_contained": contained(&rows), "by_class": by_class(&rows),
                "tasks": rows_json(&rows)}),
        );
        save(&baselines, &report);
    }

    // The engine, one run per mode.
    let mut cfg = NanoConfig::default();
    cfg.cache.exact.enabled = false;
    cfg.cache.semantic.enabled = false;
    cfg.memory.enabled = false;
    // Official numbers stay comparable with B-0: greedy, whatever `inference.sampling` says.
    let engine = EngineBuilder::new(cfg)
        .limits(HardwareProfile::C, limits)
        .model_manager(manager.clone())
        .sampling(Sampling::Greedy)
        .build()
        .expect("engine");
    let mut mode_rows: BTreeMap<String, Vec<Row>> = BTreeMap::new();
    for mode_name in &modes {
        let mode = match mode_name.as_str() {
            "fast" => Mode::Fast,
            "standard" => Mode::Standard,
            "deep" => Mode::Deep,
            _ => usage(),
        };
        // Deep: a stratified subset (same rule, N per class), it is slow on CPU.
        let deep_tasks = if mode == Mode::Deep { dev(Some(deep_per_class), &tasks) } else { Vec::new() };
        let subset: Vec<&Task> = if mode == Mode::Deep { deep_tasks.iter().collect() } else { tasks.iter().collect() };
        // Warm models, like the baseline: Fast/Standard use small+standard, Deep the deep tier.
        let warm: &[&str] = if mode == Mode::Deep { &["deep"] } else { &["small", "standard"] };
        for name in warm {
            if let Some(id) = ids.get(name) {
                manager.load(id).await.expect("preload model");
            }
        }
        let mut rows = Vec::new();
        for (i, t) in subset.iter().enumerate() {
            let mut req = Request::prompt(t.prompt());
            req.mode = mode;
            let c0 = tree_cpu();
            let t0 = Instant::now();
            let res = engine.run(req, None).await;
            let lat = t0.elapsed().as_secs_f64() * 1000.0;
            let cpu = tree_cpu() - c0;
            let row = row_of(t, &res, lat, cpu);
            if (i + 1) % 25 == 0 {
                eprintln!("  {mode_name}: {}/{}", i + 1, subset.len());
            }
            rows.push(row);
        }
        let s = summary(&rows);
        eprintln!("engine {mode_name}: {s}");
        // Same subset under the baselines, for an apples-to-apples Deep comparison.
        let subset_ids: Vec<&str> = subset.iter().map(|t| t.id.as_str()).collect();
        let mut vs = serde_json::Map::new();
        for (name, b) in &baselines {
            let rows_b: Vec<Row> = b["tasks"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|r| subset_ids.contains(&r["id"].as_str().unwrap_or("")))
                .map(|r| Row {
                    id: r["id"].as_str().unwrap_or("").into(),
                    class: serde_json::from_value(r["class"].clone()).unwrap(),
                    pass: r["pass"].as_bool().unwrap_or(false),
                    detail: String::new(),
                    latency_ms: r["latency_ms"].as_f64().unwrap_or(0.0),
                    cpu_s: r["cpu_s"].as_f64().unwrap_or(f64::NAN),
                    route: "b0".into(),
                    executor: "b0".into(),
                    model: None,
                    first_attempt: None,
                    escalations: 0,
                    replanned: false,
                    degraded: false,
                    completion_tokens: r["completion_tokens"].as_u64().unwrap_or(0) as u32,
                    error: None,
                })
                .collect();
            vs.insert(name.clone(), json!({"all": summary(&rows_b), "self_contained": contained(&rows_b)}));
        }
        report.insert(
            mode_name.clone(),
            json!({"summary": s, "summary_self_contained": contained(&rows), "baseline_same_tasks": vs,
                "by_class": by_class(&rows), "tasks": rows_json(&rows)}),
        );
        mode_rows.insert(mode_name.clone(), rows);
        save(&baselines, &report);
    }
    let engine_stats = engine.stats();
    engine.shutdown().await;
    let load_after = procfs::loadavg();
    let noisy = load_before.is_some_and(|l| l[0] >= 0.5) || load_after.is_some_and(|l| l[0] >= 0.5);

    let source_id = format!("engine-eval-{}", chrono_like_stamp());
    let fragment = table_fragment(&mode_rows, &source_id);
    let files: Vec<String> = out
        .iter()
        .map(|p| {
            let abs = std::fs::canonicalize(p).unwrap_or_else(|_| p.clone());
            let root = std::fs::canonicalize(&root).unwrap_or_else(|_| root.clone());
            abs.strip_prefix(&root).map_or_else(|_| p.display().to_string(), |r| r.display().to_string())
        })
        .collect();
    let mut full = meta.clone();
    full["complete"] = json!(true);
    full["loadavg_after"] = json!(load_after);
    full["noisy"] = json!(noisy);
    full["wall_s"] = json!(started.elapsed().as_secs_f64());
    full["baseline_b0_rerun"] = Value::Object(baselines);
    full["modes"] = Value::Object(report);
    full["engine_stats"] = serde_json::to_value(&engine_stats).unwrap();
    full["table_fragment"] = json!({
        "source": {
            "id": source_id, "kind": "engine-eval", "files": files, "profile": "C limits, 2 threads", "split": "dev",
            "noisy": noisy,
            "notes": format!(
                "nano-engine examples/engine_eval.rs on jafari-mix dev (Fast+Standard runs): options the B-0 smoke cannot \
                 measure; loadavg(1m) before={:.2} after={:.2}",
                load_before.map_or(f64::NAN, |l| l[0]), load_after.map_or(f64::NAN, |l| l[0])
            ),
        },
        "entries": fragment,
    });
    if let Some(p) = &table_out {
        std::fs::write(p, serde_json::to_string_pretty(&full["table_fragment"]).unwrap()).expect("write fragment");
    }
    let text = serde_json::to_string_pretty(&full).unwrap();
    match out {
        Some(p) => std::fs::write(&p, text).expect("write report"),
        None => println!("{text}"),
    }
    // Compact summary on stderr.
    for (m, v) in &full["modes"].as_object().cloned().unwrap_or_default() {
        eprintln!("SUMMARY {m}: {}", v["summary"]);
    }
}

/// `YYYYMMDDTHHMMSSZ` without a date library.
fn chrono_like_stamp() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}{m:02}{d:02}T{:02}{:02}{:02}Z", rem / 3600, rem % 3600 / 60, rem % 60)
}
