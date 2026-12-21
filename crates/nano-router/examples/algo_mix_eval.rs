//! Offline coverage of the Algorithmic Engine on Jafari Mix **dev** (no model, no daemon):
//! for every task of the selected classes, the router decision (Stage 1 + Stage 2, the
//! builtin classifier, default `RouterConfig`, no clock — as the daemon is wired) and, on
//! an ALGORITHMIC route, the `AlgoExecutor` answer graded by the benchmark checker. A
//! refusal re-plans to NEURAL, as in the engine.
//!
//! With `--b0 FILE` (a `nano-bench hypothesis` result with B-0 per-task records) the
//! neural tasks are costed with B-0's own CPU seconds and verdicts: a *proxy* of the Nano
//! arm (same model, so roughly the same cost); real numbers come from `ramguard measure`.
//!
//! ```text
//! cargo build -p nano-router --release --example algo_mix_eval
//! target/release/examples/algo_mix_eval [--classes date_time,arith] [--half even|odd]
//!     [--b0 FILE] [--dump FILE.jsonl]
//! ```
//!
//! Only the flat dev files are read; the frozen `test/` folder never is.

use nano_algo::AlgoExecutor;
use nano_bench::checker::{Answer, check};
use nano_bench::dataset::Task;
use nano_core::config::RouterConfig;
use nano_core::normalize::normalize;
use nano_core::profile::HardwareProfile;
use nano_core::{Request, RouteKind};
use nano_router::{Availability, NanoRouter, algorithmic_handler};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::path::PathBuf;

#[derive(Default)]
struct Acc {
    n: usize,
    algo_routed: usize,
    algo_answered: usize,
    algo_correct: usize,
    algo_wrong: usize,
    neural: usize,
    b0_cpu: f64,
    b0_correct: usize,
    nano_cpu: f64,
    nano_correct_proxy: usize,
}

fn main() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mix = root.join("../../datasets/quality/jafari-mix");
    let mut classes: Vec<String> =
        ["date_time", "unit_convert", "regex_extract", "json_ops", "text_transform", "arith"]
            .iter()
            .map(|s| s.to_string())
            .collect();
    let mut half: Option<String> = None;
    let mut b0: Option<PathBuf> = None;
    let mut dump: Option<PathBuf> = None;
    let mut prompts: Option<PathBuf> = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = || args.next().expect("value");
        match a.as_str() {
            "--classes" => classes = val().split(',').map(String::from).collect(),
            "--half" => half = Some(val()),
            "--b0" => b0 = Some(PathBuf::from(val())),
            "--dump" => dump = Some(PathBuf::from(val())),
            "--prompts" => prompts = Some(PathBuf::from(val())),
            _ => {
                eprintln!("usage: algo_mix_eval [--classes a,b] [--half even|odd] [--b0 FILE] [--dump FILE]");
                std::process::exit(2);
            }
        }
    }
    if let Some(p) = prompts {
        probe_prompts(&p);
        return;
    }
    let b0_tasks: HashMap<String, (bool, f64)> = match &b0 {
        Some(p) => {
            let v: Value = serde_json::from_str(&std::fs::read_to_string(p).expect("read b0")).expect("b0 json");
            v["tasks"]["b0"]
                .as_array()
                .expect("tasks.b0")
                .iter()
                .map(|t| {
                    (
                        t["id"].as_str().unwrap_or("").to_string(),
                        (t["pass"].as_bool().unwrap_or(false), t["cpu_s"].as_f64().unwrap_or(0.0)),
                    )
                })
                .collect()
        }
        None => HashMap::new(),
    };
    let avail = Availability { neural: true, retrieval: true, rerank: false, specialists: Default::default() };
    let cfg = RouterConfig::default();
    let router = NanoRouter::new(&cfg, avail).expect("router");
    let algo = AlgoExecutor::new();
    let limits = HardwareProfile::B.limits();
    let mut out = dump.map(|p| std::fs::File::create(p).expect("dump file"));
    let mut per: BTreeMap<String, Acc> = BTreeMap::new();
    for class in &classes {
        let raw = std::fs::read_to_string(mix.join(format!("{class}.jsonl"))).expect("class file");
        for line in raw.lines().filter(|l| !l.trim().is_empty()) {
            let task: Task = serde_json::from_str(line).expect("task");
            if task.split.as_str() != "dev" {
                continue;
            }
            let num: usize = task.id.rsplit('-').next().and_then(|s| s.parse().ok()).unwrap_or(0);
            match half.as_deref() {
                Some("even") if !num.is_multiple_of(2) => continue,
                Some("odd") if num.is_multiple_of(2) => continue,
                _ => {}
            }
            let text = task.prompt();
            let req = normalize(Request::prompt(text.clone()), &limits);
            let d = router.decide(&req);
            let acc = per.entry(class.clone()).or_default();
            acc.n += 1;
            let (b0_pass, b0_cpu) = b0_tasks.get(&task.id).copied().unwrap_or((false, f64::NAN));
            if b0_cpu.is_finite() {
                acc.b0_cpu += b0_cpu;
                acc.b0_correct += usize::from(b0_pass);
            }
            let mut status = "neural";
            let mut answer = String::new();
            let mut detail = String::new();
            let mut refusal = String::new();
            if d.route == RouteKind::Algorithmic {
                acc.algo_routed += 1;
                match algo.run(algorithmic_handler(&d), &req.text, req.language) {
                    Ok(a) => {
                        acc.algo_answered += 1;
                        let shown = match (&a.json, a.module) {
                            (Some(v), nano_algo::Module::Json | nano_algo::Module::Extract) => v.to_string(),
                            _ => a.text.clone(),
                        };
                        let v = check(&task, &Answer::Text(&shown));
                        detail = v.detail;
                        answer = shown;
                        if v.pass {
                            acc.algo_correct += 1;
                            acc.nano_correct_proxy += 1;
                            status = "algo_ok";
                        } else {
                            acc.algo_wrong += 1;
                            status = "algo_wrong";
                        }
                    }
                    Err(e) => refusal = e.to_string(),
                }
            }
            if status == "neural" {
                acc.neural += 1;
                if b0_cpu.is_finite() {
                    acc.nano_cpu += b0_cpu;
                    acc.nano_correct_proxy += usize::from(b0_pass);
                }
            }
            if let Some(f) = out.as_mut() {
                let rec = json!({
                    "id": task.id, "class": class, "status": status, "decided_by": d.decided_by,
                    "got_class": d.class, "conf": d.confidence, "route": d.route, "refusal": refusal,
                    "answer": answer, "expected": task.expected, "detail": detail, "b0_pass": b0_pass,
                    "input": task.input, "has_context": task.context.is_some(),
                });
                writeln!(f, "{rec}").expect("write dump");
            }
        }
    }
    println!(
        "{:<15} {:>4} {:>6} {:>6} {:>6} {:>6} {:>6} | {:>6} {:>5} {:>6} {:>5} {:>6}",
        "class", "n", "routed", "answ", "ok", "wrong", "neural", "b0cpu", "b0ok", "nanocpu", "nok~", "ratio~"
    );
    for (c, a) in &per {
        let ratio = if a.nano_cpu > 0.0 && a.b0_correct > 0 && a.nano_correct_proxy > 0 {
            (a.b0_cpu / a.b0_correct as f64) / (a.nano_cpu / a.nano_correct_proxy as f64)
        } else {
            f64::INFINITY
        };
        println!(
            "{:<15} {:>4} {:>6} {:>6} {:>6} {:>6} {:>6} | {:>6.1} {:>5} {:>7.1} {:>5} {:>6.2}",
            c,
            a.n,
            a.algo_routed,
            a.algo_answered,
            a.algo_correct,
            a.algo_wrong,
            a.neural,
            a.b0_cpu,
            a.b0_correct,
            a.nano_cpu,
            a.nano_correct_proxy,
            ratio
        );
    }
}

/// Routing of free-form prompts (one JSON object per line with `id` and `prompt`): the
/// current router and executor against the previous algorithmic detector (whole text, or
/// the text without one final format sentence), to show which prompts change route.
fn probe_prompts(path: &std::path::Path) {
    use nano_algo::common::split_instruction;
    use nano_algo::{Input, detect_input};
    let avail = Availability { neural: true, retrieval: true, rerank: false, specialists: Default::default() };
    let router = NanoRouter::new(&RouterConfig::default(), avail).expect("router");
    let algo = AlgoExecutor::new();
    let limits = HardwareProfile::B.limits();
    let raw = std::fs::read_to_string(path).expect("prompts file");
    for line in raw.lines().filter(|l| !l.trim().is_empty()) {
        let v: Value = serde_json::from_str(line).expect("json line");
        let text = v["prompt"].as_str().expect("prompt").to_string();
        let req = normalize(Request::prompt(text.clone()), &limits);
        let d = router.decide(&req);
        let old_detect = detect_input(&Input::with_language(&req.text, req.language)).is_some() || {
            let (core, instr) = split_instruction(&req.text);
            instr.is_some() && detect_input(&Input::with_language(core, req.language)).is_some()
        };
        let answer = if d.route == RouteKind::Algorithmic {
            match algo.run(algorithmic_handler(&d), &req.text, req.language) {
                Ok(a) => a.text,
                Err(e) => format!("(refused → neural: {e})"),
            }
        } else {
            String::new()
        };
        println!(
            "{}",
            json!({"id": v["id"], "route": d.route, "decided_by": d.decided_by, "old_detector_fired": old_detect,
                   "new_detector_fired": d.decided_by.starts_with("detector:") && d.route == RouteKind::Algorithmic,
                   "algo_answer": answer})
        );
    }
}
