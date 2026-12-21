//! Product-hypothesis harness (Phase 10, BENCHMARK_PLAN §2/§7): on the frozen test split,
//! run baseline **B-0** (one model via llama-server, no router/cache/retrieval, naive
//! insertion of the first N KB for collection questions) and the **Nano pipeline** through
//! its HTTP API (`POST /v1/chat/completions` of `jafari-nano serve`, `nano.mode` =
//! fast/standard/deep), on the same tasks, with the same checkers, and decide:
//!
//! > confirmed when CPU-seconds per correct answer are ≥ `target_ratio` (3×) lower than
//! > B-0 **and** accuracy is not worse (Δ accuracy, 95 % CI low ≥ −`margin`).
//!
//! The Nano arm must decode greedily like B-0: a spawned server (`--nano-cmd`) gets
//! `JAFARI_NANO_INFERENCE__SAMPLING=greedy`; a running one (`--nano-endpoint`) must be
//! started with `inference.sampling = "greedy"` (the default `chat` samples answers). A
//! spawned server also gets `JAFARI_NANO_API__RATE_LIMIT_PER_MINUTE=0`; a running one needs
//! `api.rate_limit_per_minute = 0`, otherwise fast answers hit HTTP 429 and count as wrong.
//!
//! Every request is measured the same way in both arms: CPU seconds of the server process
//! tree (procfs, before/after), the peak RSS of that tree during the request (a 50 ms
//! poller), and latency. Confidence intervals: Wilson per arm, paired bootstrap (same
//! tasks) for Δ accuracy and for the CPU ratio. A run on a loaded host is flagged noisy.
//!
//! Output: `jafari-nano.hypothesis.v1` JSON (its own schema; the per-request RAM does not
//! fit result schema v1).

use crate::checker::{self, Answer};
use crate::dataset::{self, Filter, Split, Task};
use crate::error::{BenchError, BenchResultT};
use crate::llama::Http;
use crate::quality::GenSettings;
use crate::scenarios::{CommonOpts, ServerOpts, Session};
use crate::stats::{SplitMix64, newcombe_diff, percentile_sorted, wilson};
use clap::Args;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub const SCHEMA: &str = "jafari-nano.hypothesis.v1";
/// Config override that makes a spawned Nano server decode greedily (B-0 settings).
pub const GREEDY_ENV: (&str, &str) = ("JAFARI_NANO_INFERENCE__SAMPLING", "greedy");
/// Config override that turns off the per-client rate limiter of a spawned Nano server. The
/// harness sends requests back to back, and algorithmic answers take microseconds, so the
/// default 120/min bucket refused 220 of 2207 test tasks with HTTP 429 (run 49398877989).
pub const NO_RATE_LIMIT_ENV: (&str, &str) = ("JAFARI_NANO_API__RATE_LIMIT_PER_MINUTE", "0");
const Z95: f64 = 1.959_963_985;
const ANSWER_KEEP: usize = 2000;

#[derive(Debug, Clone, Args)]
pub struct HypothesisOpts {
    #[command(flatten)]
    pub common: CommonOpts,
    /// B-0 server (spawned pinned llama-server, e.g. `--model Qwen3.5-2B-Q4_K_M.gguf`).
    #[command(flatten)]
    pub server: ServerOpts,
    #[arg(long = "dataset", default_value = "datasets/quality")]
    pub datasets: Vec<PathBuf>,
    /// Split to run (the hypothesis is decided on `test`).
    #[arg(long, default_value = "test")]
    pub split: String,
    /// At most N tasks per class (RU/EN round-robin), for smoke runs.
    #[arg(long)]
    pub limit_per_class: Option<usize>,
    /// Reuse a finished `nano-bench quality` result as the B-0 arm; its task ids define the
    /// task set of the Nano arm. Stored answers are re-graded with the current checker.
    #[arg(long)]
    pub b0_result: Option<PathBuf>,
    /// Do not run B-0 here (needs --b0-result for a verdict).
    #[arg(long)]
    pub skip_b0: bool,
    /// Running Nano API base URL (e.g. http://127.0.0.1:8690); start that server with
    /// `inference.sampling = "greedy"` so its answers are comparable with B-0.
    #[arg(long)]
    pub nano_endpoint: Option<String>,
    #[arg(long, env = "JN_NANO_API_KEY", hide_env_values = true)]
    pub nano_api_key: Option<String>,
    /// PID of the server behind --nano-endpoint (CPU/RAM are unknown without it).
    #[arg(long)]
    pub nano_pid: Option<u32>,
    /// Spawn the Nano server: a command line with `{port}` (run as `sh -c "exec …"`), with
    /// greedy sampling forced (`JAFARI_NANO_INFERENCE__SAMPLING=greedy`).
    #[arg(long, conflicts_with = "nano_endpoint")]
    pub nano_cmd: Option<String>,
    #[arg(long, default_value_t = 900)]
    pub nano_ready_timeout_s: u64,
    /// Nano modes to run (comma-separated: fast,standard,deep).
    #[arg(long, default_value = "fast,standard,deep")]
    pub modes: String,
    /// Mode whose comparison is the headline verdict.
    #[arg(long, default_value = "standard")]
    pub primary_mode: String,
    /// `model` field sent to Nano (`auto` = the router decides).
    #[arg(long, default_value = "auto")]
    pub nano_model: String,
    /// Knowledge collection on the Nano server that holds `datasets/<collection>` (ingest
    /// first: `jafari-nano knowledge add datasets/knowledge/corpus --collection corpus`).
    #[arg(long, default_value = "corpus")]
    pub nano_collection: String,
    /// Collection tasks without context: `reference` sends only the question plus
    /// `nano.collections`; `inline` sends the same naive context as B-0.
    #[arg(long, default_value = "reference")]
    pub collection_mode: String,
    #[arg(long)]
    pub skip_nano: bool,
    /// Required CPU-s/correct ratio B-0 ÷ Nano.
    #[arg(long, default_value_t = 3.0)]
    pub target_ratio: f64,
    /// Non-inferiority margin for accuracy (absolute).
    #[arg(long, default_value_t = 0.02)]
    pub margin: f64,
    #[arg(long, default_value_t = 2000)]
    pub bootstrap: usize,
    #[arg(long, default_value_t = 8)]
    pub naive_context_kb: usize,
    #[arg(long, default_value = "datasets")]
    pub collections_root: PathBuf,
    #[arg(long, default_value_t = 256)]
    pub max_tokens: u32,
    /// Report path (default `<out-dir>/hypothesis-<split>-<UTC>.json`).
    #[arg(long)]
    pub json: Option<PathBuf>,
}

// ------------------------------------------------------------------ per-request record

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArmTask {
    pub id: String,
    pub class: String,
    pub lang: String,
    pub pass: bool,
    pub detail: String,
    pub answer: String,
    pub latency_ms: f64,
    /// CPU seconds of the server process tree during the request (procfs).
    pub cpu_s: Option<f64>,
    /// Peak RSS of the server tree during the request.
    pub rss_peak_mib: Option<f64>,
    /// `nano.stats.cpu_ms` reported by the engine (Nano arm only), seconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub engine_cpu_s: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub route: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_layer: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

// ------------------------------------------------------------------ RSS poller

/// Polls the RSS of a process tree every `interval` on a thread.
struct RssPoller {
    stop: Arc<AtomicBool>,
    samples: Arc<Mutex<Vec<(Instant, u64)>>>,
    handle: Option<std::thread::JoinHandle<()>>,
    pid: u32,
}

impl RssPoller {
    fn start(pid: u32, interval: Duration) -> RssPoller {
        let stop = Arc::new(AtomicBool::new(false));
        let samples = Arc::new(Mutex::new(Vec::new()));
        let (s2, v2) = (stop.clone(), samples.clone());
        let handle = std::thread::spawn(move || {
            while !s2.load(Ordering::Relaxed) {
                let (r, _) = crate::sampler::read_tree(pid);
                if let Ok(mut v) = v2.lock() {
                    v.push((Instant::now(), r.rss_kib));
                }
                std::thread::sleep(interval);
            }
        });
        RssPoller { stop, samples, handle: Some(handle), pid }
    }

    /// Peak RSS (MiB) between two instants, including a reading taken now.
    fn peak_between(&self, a: Instant, b: Instant) -> Option<f64> {
        let now = crate::sampler::read_tree(self.pid).0.rss_kib;
        let v = self.samples.lock().ok()?;
        let peak = v.iter().filter(|(t, _)| *t >= a && *t <= b).map(|(_, k)| *k).chain([now]).max()?;
        (peak > 0).then(|| peak as f64 / 1024.0)
    }

    fn stop(mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

// ------------------------------------------------------------------ running an arm

/// What to send for one task.
enum Target<'a> {
    /// B-0: llama-server OpenAI endpoint with the B-0 generation settings.
    B0 { settings: &'a GenSettings },
    /// Nano API with `nano.mode`.
    Nano { mode: &'a str, o: &'a HypothesisOpts },
}

fn lang_of(t: &Task) -> String {
    serde_json::to_value(t.lang).ok().and_then(|v| v.as_str().map(str::to_string)).unwrap_or_default()
}

fn request_body(t: &Task, target: &Target<'_>, naive: &dataset::NaiveContexts) -> Value {
    match target {
        Target::B0 { settings } => settings.body(&t.prompt_with(naive)),
        Target::Nano { mode, o } => {
            let reference = t.needs_collection() && o.collection_mode == "reference";
            let prompt = if reference { t.input.clone() } else { t.prompt_with(naive) };
            let mut nano = json!({"mode": mode});
            if reference {
                nano["collections"] = json!([o.nano_collection]);
            }
            json!({
                "model": o.nano_model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": o.max_tokens,
                "temperature": 0.0,
                "seed": 42,
                "stream": false,
                "nano": nano,
            })
        }
    }
}

async fn run_arm(
    http: &Http,
    tasks: &[Task],
    target: &Target<'_>,
    naive: &dataset::NaiveContexts,
    pid: Option<u32>,
    label: &str,
) -> Vec<ArmTask> {
    let poller = pid.map(|p| RssPoller::start(p, Duration::from_millis(50)));
    let mut out = Vec::with_capacity(tasks.len());
    let t_start = Instant::now();
    for (i, t) in tasks.iter().enumerate() {
        let body = request_body(t, target, naive);
        let cpu0 = pid.and_then(crate::procfs::cpu_seconds_of);
        let a = Instant::now();
        let res = http.post_raw("/v1/chat/completions", &body).await;
        let b = Instant::now();
        let cpu1 = pid.and_then(crate::procfs::cpu_seconds_of);
        let cpu_s = match (cpu0, cpu1) {
            (Some(x), Some(y)) => Some((y - x).max(0.0)),
            _ => None,
        };
        let rss_peak_mib = poller.as_ref().and_then(|p| p.peak_between(a, b));
        let mut rec = ArmTask {
            id: t.id.clone(),
            class: t.class.as_str().into(),
            lang: lang_of(t),
            pass: false,
            detail: String::new(),
            answer: String::new(),
            latency_ms: (b - a).as_secs_f64() * 1000.0,
            cpu_s,
            rss_peak_mib,
            engine_cpu_s: None,
            route: None,
            cache_layer: None,
            model: None,
            error: None,
        };
        match res {
            Ok((status, _headers, v, _ms)) if (200..300).contains(&status) => {
                let text = v["choices"][0]["message"]["content"].as_str().unwrap_or_default().to_string();
                let verdict = checker::check(t, &Answer::Text(&text));
                rec.pass = verdict.pass;
                rec.detail = verdict.detail;
                rec.answer = text.chars().take(ANSWER_KEEP).collect();
                let prov = &v["nano"]["provenance"];
                rec.route = prov["route"].as_str().map(str::to_string);
                rec.cache_layer = prov["cache_layer"].as_str().map(str::to_string);
                rec.model = prov["model"].as_str().or_else(|| v["model"].as_str()).map(str::to_string);
                rec.engine_cpu_s = v["nano"]["stats"]["cpu_ms"].as_f64().map(|ms| ms / 1000.0);
            }
            Ok((status, _headers, v, _ms)) => {
                let code = v["error"]["code"].as_str().unwrap_or_default().to_string();
                if code == "not_applicable" {
                    // A declined task: correct only where declining is (traps).
                    let verdict = checker::check(t, &Answer::NotApplicable);
                    rec.pass = verdict.pass;
                    rec.detail = verdict.detail;
                    rec.route = Some("not_applicable".into());
                } else {
                    rec.error = Some(format!("HTTP {status} {code}: {}", v["error"]["message"].as_str().unwrap_or("")));
                    rec.detail = "request failed".into();
                }
            }
            Err(e) => {
                rec.error = Some(e.to_string());
                rec.detail = "request failed".into();
            }
        }
        if (i + 1) % 25 == 0 || i + 1 == tasks.len() {
            eprintln!("[hypothesis] {label} {}/{} ({:.0} s)", i + 1, tasks.len(), t_start.elapsed().as_secs_f64());
        }
        out.push(rec);
    }
    if let Some(p) = poller {
        p.stop();
    }
    out
}

/// The B-0 arm from a stored quality result (answers re-graded with the current checker
/// unless they were truncated when stored).
fn arm_from_result(path: &Path, by_id: &BTreeMap<&str, &Task>) -> Result<(Vec<ArmTask>, Value), String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    // A hypothesis report of its own (`--skip-nano`): its B-0 arm, re-graded the same way.
    if let Ok(report) = serde_json::from_str::<Value>(&text)
        && report.get("schema").and_then(Value::as_str) == Some(SCHEMA)
    {
        return arm_from_hypothesis_report(path, &report, by_id);
    }
    let r: crate::schema::BenchResult = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let q = r.quality.as_ref().ok_or("--b0-result has no quality section")?;
    let mut out = Vec::new();
    let mut regraded = 0usize;
    for o in &q.tasks {
        let Some(t) = by_id.get(o.id.as_str()) else { continue };
        let (mut pass, mut detail) = (o.pass, o.detail.clone());
        let n = o.answer.chars().count();
        if o.error.is_none() && n < crate::quality::ANSWER_CAP && n != crate::quality::ANSWER_CAP_OLD {
            let v = checker::check(t, &Answer::Text(&o.answer));
            regraded += usize::from(v.pass != pass);
            (pass, detail) = (v.pass, v.detail);
        }
        out.push(ArmTask {
            id: o.id.clone(),
            class: o.class.clone(),
            lang: o.lang.clone(),
            pass,
            detail,
            answer: o.answer.chars().take(ANSWER_KEEP).collect(),
            latency_ms: o.latency_ms,
            cpu_s: o.cpu_s,
            rss_peak_mib: None,
            engine_cpu_s: None,
            route: None,
            cache_layer: None,
            model: r.model.as_ref().map(|m| m.file.clone()),
            error: o.error.clone(),
        });
    }
    let meta = json!({
        "source": path.display().to_string(),
        "model": r.model.as_ref().map(|m| m.file.clone()),
        "profile": r.profile.id,
        "threads": r.profile.threads,
        "ctx": r.profile.ctx,
        "created_utc": r.created_utc,
        "dataset_sha256": q.dataset.sha256,
        "filter": q.dataset.filter,
        "process_peak_rss_mib": q.cost.vm_hwm_mib.or(q.cost.peak_rss_mib),
        "verdicts_changed_by_regrading": regraded,
        "noisy_host": r.noise.noisy_host,
        "loadavg": [r.noise.before.loadavg, r.noise.after.as_ref().map(|a| a.loadavg).unwrap_or([f64::NAN; 3])],
        "note": "per-request RSS is not stored in quality results; process peak RSS given instead",
    });
    Ok((out, meta))
}

/// B-0 arm of an earlier hypothesis report (`tasks.b0`), re-graded with the current
/// checker unless the stored answer was cut at the answer cap.
fn arm_from_hypothesis_report(
    path: &Path,
    report: &Value,
    by_id: &BTreeMap<&str, &Task>,
) -> Result<(Vec<ArmTask>, Value), String> {
    let stored = report.pointer("/tasks/b0").cloned().ok_or("--b0-result: the report has no B-0 arm")?;
    let stored: Vec<ArmTask> = serde_json::from_value(stored).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut out = Vec::new();
    let mut regraded = 0usize;
    for mut a in stored {
        let Some(t) = by_id.get(a.id.as_str()) else { continue };
        if a.error.is_none() && a.answer.chars().count() < ANSWER_KEEP {
            let v = checker::check(t, &Answer::Text(&a.answer));
            regraded += usize::from(v.pass != a.pass);
            (a.pass, a.detail) = (v.pass, v.detail);
        }
        out.push(a);
    }
    let mut meta = report.get("b0").and_then(|b| b.get("meta")).cloned().unwrap_or(json!({}));
    meta["source"] = json!(path.display().to_string());
    meta["created_utc"] = report.get("created_utc").cloned().unwrap_or(Value::Null);
    meta["noise"] = report.get("noise").cloned().unwrap_or(Value::Null);
    meta["verdicts_changed_by_regrading"] = json!(regraded);
    Ok((out, meta))
}

// ------------------------------------------------------------------ summaries

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArmSummary {
    pub n: usize,
    pub correct: usize,
    pub errors: usize,
    pub accuracy: f64,
    pub accuracy_ci95: [f64; 2],
    pub cpu_s_total: Option<f64>,
    pub cpu_s_per_correct: Option<f64>,
    /// Peak RSS per successful request: median / p95 / max (MiB).
    pub rss_peak_mib: Option<[f64; 3]>,
    pub latency_ms_p50: f64,
    pub latency_ms_p95: f64,
    pub by_class: BTreeMap<String, ClassSummary>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub routes: BTreeMap<String, usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassSummary {
    pub n: usize,
    pub correct: usize,
    pub accuracy: f64,
    pub accuracy_ci95: [f64; 2],
    pub cpu_s_per_correct: Option<f64>,
}

/// Percentile `p` in **percent** (0–100) of unsorted values; NaN when empty.
fn pctl(mut v: Vec<f64>, p: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    // `percentile_sorted` takes a fraction (and clamps): passing percent returned the max.
    percentile_sorted(&v, p / 100.0)
}

fn cpu_per_correct(tasks: &[&ArmTask]) -> (Option<f64>, Option<f64>) {
    let cpu: Option<f64> = tasks.iter().map(|t| t.cpu_s).sum();
    let correct = tasks.iter().filter(|t| t.pass).count();
    (cpu, cpu.filter(|_| correct > 0).map(|c| c / correct as f64))
}

pub fn summarize(tasks: &[ArmTask]) -> ArmSummary {
    let all: Vec<&ArmTask> = tasks.iter().collect();
    let n = all.len();
    let correct = all.iter().filter(|t| t.pass).count();
    let (lo, hi) = wilson(correct as u64, n as u64, Z95);
    let (cpu_total, cpc) = cpu_per_correct(&all);
    let ok: Vec<&ArmTask> = all.iter().copied().filter(|t| t.error.is_none()).collect();
    let rss: Vec<f64> = ok.iter().filter_map(|t| t.rss_peak_mib).collect();
    let rss_peak_mib = (!rss.is_empty()).then(|| {
        let max = rss.iter().copied().fold(f64::MIN, f64::max);
        [pctl(rss.clone(), 50.0), pctl(rss, 95.0), max]
    });
    let lat: Vec<f64> = ok.iter().map(|t| t.latency_ms).collect();
    let mut by: BTreeMap<String, Vec<&ArmTask>> = BTreeMap::new();
    for t in &all {
        by.entry(t.class.clone()).or_default().push(t);
    }
    let by_class = by
        .into_iter()
        .map(|(c, v)| {
            let k = v.iter().filter(|t| t.pass).count();
            let (l, h) = wilson(k as u64, v.len() as u64, Z95);
            let cs = ClassSummary {
                n: v.len(),
                correct: k,
                accuracy: k as f64 / v.len().max(1) as f64,
                accuracy_ci95: [l, h],
                cpu_s_per_correct: cpu_per_correct(&v).1,
            };
            (c, cs)
        })
        .collect();
    let mut routes = BTreeMap::new();
    for t in &all {
        if let Some(r) = &t.route {
            *routes.entry(r.clone()).or_default() += 1;
        }
    }
    ArmSummary {
        n,
        correct,
        errors: n - ok.len(),
        accuracy: correct as f64 / n.max(1) as f64,
        accuracy_ci95: [lo, hi],
        cpu_s_total: cpu_total,
        cpu_s_per_correct: cpc,
        rss_peak_mib,
        latency_ms_p50: pctl(lat.clone(), 50.0),
        latency_ms_p95: pctl(lat, 95.0),
        by_class,
        routes,
    }
}

// ------------------------------------------------------------------ comparison

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    Confirmed,
    Refuted,
    Inconclusive,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Comparison {
    pub mode: String,
    pub n_paired: usize,
    pub delta_accuracy: f64,
    /// Paired bootstrap 95 % CI of Nano − B-0 accuracy.
    pub delta_accuracy_ci95: [f64; 2],
    /// Newcombe 95 % CI (independent-samples approximation), for reference.
    pub delta_accuracy_newcombe95: [f64; 2],
    /// B-0 CPU-s/correct ÷ Nano CPU-s/correct (higher = Nano cheaper).
    pub cpu_ratio: Option<f64>,
    pub cpu_ratio_ci95: Option<[f64; 2]>,
    /// B-0 median per-request peak RSS ÷ Nano's.
    pub rss_ratio: Option<f64>,
    pub quality_not_worse: bool,
    pub cpu_target_met: bool,
    pub verdict: Verdict,
    pub reason: String,
    pub by_class: BTreeMap<String, Value>,
}

/// Paired comparison on the task ids present in both arms.
pub fn compare_arms(
    mode: &str,
    b0: &[ArmTask],
    nano: &[ArmTask],
    target_ratio: f64,
    margin: f64,
    iters: usize,
) -> Comparison {
    let nmap: BTreeMap<&str, &ArmTask> = nano.iter().map(|t| (t.id.as_str(), t)).collect();
    let pairs: Vec<(&ArmTask, &ArmTask)> = b0.iter().filter_map(|b| nmap.get(b.id.as_str()).map(|n| (b, *n))).collect();
    let n = pairs.len();
    let acc = |f: &dyn Fn(&(&ArmTask, &ArmTask)) -> bool, idx: &[usize]| {
        idx.iter().filter(|&&i| f(&pairs[i])).count() as f64 / idx.len().max(1) as f64
    };
    let all: Vec<usize> = (0..n).collect();
    let b_ok = |p: &(&ArmTask, &ArmTask)| p.0.pass;
    let n_ok = |p: &(&ArmTask, &ArmTask)| p.1.pass;
    let delta = acc(&n_ok, &all) - acc(&b_ok, &all);
    let cpu_known = pairs.iter().all(|(b, x)| b.cpu_s.is_some() && x.cpu_s.is_some()) && n > 0;
    let ratio_of = |idx: &[usize]| -> Option<f64> {
        if !cpu_known {
            return None;
        }
        let (mut cb, mut kb, mut cn, mut kn) = (0.0, 0usize, 0.0, 0usize);
        for &i in idx {
            let (b, x) = pairs[i];
            cb += b.cpu_s.unwrap_or(0.0);
            cn += x.cpu_s.unwrap_or(0.0);
            kb += usize::from(b.pass);
            kn += usize::from(x.pass);
        }
        (kb > 0 && kn > 0 && cn > 0.0).then(|| (cb / kb as f64) / (cn / kn as f64))
    };
    let ratio = ratio_of(&all);
    // Paired bootstrap over tasks.
    let mut rng = SplitMix64::new(0x4a4e_4859_5030);
    let (mut deltas, mut ratios) = (Vec::with_capacity(iters), Vec::with_capacity(iters));
    let mut idx = vec![0usize; n];
    for _ in 0..iters {
        if n == 0 {
            break;
        }
        for v in idx.iter_mut() {
            *v = rng.index(n);
        }
        deltas.push(acc(&n_ok, &idx) - acc(&b_ok, &idx));
        if let Some(r) = ratio_of(&idx) {
            ratios.push(r);
        }
    }
    let ci = |v: Vec<f64>| -> Option<[f64; 2]> {
        (v.len() >= iters / 2 && !v.is_empty()).then(|| [pctl(v.clone(), 2.5), pctl(v, 97.5)])
    };
    let dci = ci(deltas).unwrap_or([f64::NAN, f64::NAN]);
    let rci = ci(ratios);
    let kb = pairs.iter().filter(|p| p.0.pass).count() as u64;
    let kn = pairs.iter().filter(|p| p.1.pass).count() as u64;
    let (nl, nh) = newcombe_diff(kb, n as u64, kn, n as u64, Z95);
    let med = |f: &dyn Fn(&ArmTask) -> Option<f64>, side: usize| {
        let v: Vec<f64> = pairs.iter().filter_map(|p| f(if side == 0 { p.0 } else { p.1 })).collect();
        (!v.is_empty()).then(|| pctl(v, 50.0))
    };
    let rss_ratio = match (med(&|t| t.rss_peak_mib, 0), med(&|t| t.rss_peak_mib, 1)) {
        (Some(b), Some(x)) if x > 0.0 => Some(b / x),
        _ => None,
    };
    let quality_not_worse = dci[0] >= -margin;
    let cpu_target_met = rci.is_some_and(|c| c[0] >= target_ratio);
    let (verdict, reason) = if n == 0 {
        (Verdict::Inconclusive, "no paired tasks".to_string())
    } else if !cpu_known {
        (Verdict::Inconclusive, "CPU of an arm not measured (no server PID)".to_string())
    } else if let Some(c) = rci {
        if dci[1] < -margin {
            (Verdict::Refuted, format!("accuracy worse: Δ CI [{:.3}, {:.3}] below −{margin}", dci[0], dci[1]))
        } else if c[1] < target_ratio {
            (Verdict::Refuted, format!("CPU ratio CI [{:.2}, {:.2}] below {target_ratio}×", c[0], c[1]))
        } else if quality_not_worse && cpu_target_met {
            (
                Verdict::Confirmed,
                format!("ratio CI low {:.2} ≥ {target_ratio}, Δacc CI low {:.3} ≥ −{margin}", c[0], dci[0]),
            )
        } else {
            (
                Verdict::Inconclusive,
                format!("ratio CI [{:.2}, {:.2}], Δacc CI [{:.3}, {:.3}]", c[0], c[1], dci[0], dci[1]),
            )
        }
    } else {
        (Verdict::Inconclusive, "CPU ratio undefined (no correct answers in an arm)".to_string())
    };
    // Per class (informative; independent-samples Newcombe).
    let mut cls: BTreeMap<String, (u64, u64, u64)> = BTreeMap::new();
    for (b, x) in &pairs {
        let e = cls.entry(b.class.clone()).or_default();
        e.0 += 1;
        e.1 += u64::from(b.pass);
        e.2 += u64::from(x.pass);
    }
    let by_class = cls
        .into_iter()
        .map(|(c, (n, kb, kn))| {
            let (l, h) = newcombe_diff(kb, n, kn, n, Z95);
            (c, json!({"n": n, "b0": kb as f64 / n as f64, "nano": kn as f64 / n as f64, "delta_newcombe95": [l, h]}))
        })
        .collect();
    Comparison {
        mode: mode.into(),
        n_paired: n,
        delta_accuracy: delta,
        delta_accuracy_ci95: dci,
        delta_accuracy_newcombe95: [nl, nh],
        cpu_ratio: ratio,
        cpu_ratio_ci95: rci,
        rss_ratio,
        quality_not_worse,
        cpu_target_met,
        verdict,
        reason,
        by_class,
    }
}

// ------------------------------------------------------------------ Nano server process

struct NanoServer {
    child: std::process::Child,
    base: String,
}

impl NanoServer {
    fn spawn(cmd: &str, log: &Path) -> BenchResultT<NanoServer> {
        let port = crate::llama::free_port()?;
        let line = cmd.replace("{port}", &port.to_string());
        let logf = std::fs::File::create(log).map_err(|e| BenchError::Config(format!("{}: {e}", log.display())))?;
        let errf = logf.try_clone().map_err(|e| BenchError::Config(e.to_string()))?;
        let child = std::process::Command::new("sh")
            .arg("-c")
            .arg(format!("exec {line}"))
            // Comparable with B-0: the daemon's answers are greedy, not chat-sampled.
            .env(GREEDY_ENV.0, GREEDY_ENV.1)
            // One client, sequential requests: a rate limit only turns answers into errors.
            .env(NO_RATE_LIMIT_ENV.0, NO_RATE_LIMIT_ENV.1)
            .stdin(std::process::Stdio::null())
            .stdout(logf)
            .stderr(errf)
            .spawn()
            .map_err(|e| BenchError::Config(format!("spawn nano: {e}")))?;
        Ok(NanoServer { child, base: format!("http://127.0.0.1:{port}") })
    }

    fn pid(&self) -> u32 {
        self.child.id()
    }

    /// SIGTERM (graceful drain), then SIGKILL of the whole tree after 30 s.
    fn stop(mut self) {
        let pid = self.pid();
        let tree: Vec<u32> = crate::sampler::read_tree(pid).1.into_iter().map(|(p, _)| p).collect();
        let _ = std::process::Command::new("kill").arg("-TERM").arg(pid.to_string()).status();
        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_secs(30) {
            if matches!(self.child.try_wait(), Ok(Some(_))) {
                break;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
        for p in tree.into_iter().filter(|p| *p != pid) {
            if Path::new(&format!("/proc/{p}")).exists() {
                let _ = std::process::Command::new("kill").arg("-KILL").arg(p.to_string()).status();
            }
        }
    }
}

async fn wait_ready(http: &Http, timeout: Duration) -> BenchResultT<()> {
    let t0 = Instant::now();
    loop {
        match http.get_status("/ready").await {
            Ok(200) => return Ok(()),
            Ok(404) => {
                if let Ok(200) = http.get_status("/health").await {
                    return Ok(());
                }
            }
            _ => {}
        }
        if t0.elapsed() > timeout {
            return Err(BenchError::Config(format!("Nano server not ready after {} s", timeout.as_secs())));
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
}

/// Decide from the server's `/ready`, `/api/v1/system` and (for collection tasks)
/// `/api/v1/knowledge/collections` whether a Nano arm can measure anything: `model: auto`
/// needs the orchestrator (a daemon that fell back to pinned models answers `unsupported`),
/// and `reference` collection tasks need the collection ingested (else every such task
/// would fail for a setup reason, not a quality one). Returns what is recorded under
/// `nano.server`.
pub fn check_nano_server(
    ready: &Value,
    system: &Value,
    collections: Option<&Value>,
    nano_model: &str,
    collection: &str,
) -> Result<Value, String> {
    let engine = system["engine"].as_str().unwrap_or("unknown").to_string();
    let router = ready["capabilities"]["router"].as_bool().unwrap_or(false);
    if nano_model == "auto" && !router {
        let notes =
            ready["notes"].as_array().map(|n| n.iter().filter_map(Value::as_str).collect::<Vec<_>>().join("; "));
        return Err(format!(
            "the Nano server has no router (engine `{engine}`): `model: auto` would be unsupported{}",
            notes.filter(|n| !n.is_empty()).map(|n| format!(" ({n})")).unwrap_or_default()
        ));
    }
    let mut out = json!({"engine": engine, "router": router, "version": system["version"]});
    if let Some(c) = collections {
        let docs = c["collections"]
            .as_array()
            .and_then(|a| a.iter().find(|x| x["name"] == collection))
            .and_then(|x| x["documents"].as_u64())
            .unwrap_or(0);
        if docs == 0 {
            return Err(format!(
                "collection `{collection}` is empty or missing on the Nano server (ingest first: \
                 jafari-nano knowledge add datasets/knowledge/corpus --collection {collection})"
            ));
        }
        out["collection"] = json!({"name": collection, "documents": docs});
    }
    Ok(out)
}

async fn probe_nano_server(http: &Http, tasks: &[Task], o: &HypothesisOpts) -> Result<Value, String> {
    let get = |path: &'static str| async move {
        match http.get_raw(path).await {
            Ok((200, v)) => Ok(v),
            Ok((s, v)) => Err(format!("GET {path}: HTTP {s}: {}", v["error"]["message"].as_str().unwrap_or(""))),
            Err(e) => Err(format!("GET {path}: {e}")),
        }
    };
    let ready = get("/ready").await?;
    let system = get("/api/v1/system").await?;
    let collections = if o.collection_mode == "reference" && tasks.iter().any(Task::needs_collection) {
        Some(get("/api/v1/knowledge/collections").await?)
    } else {
        None
    };
    check_nano_server(&ready, &system, collections.as_ref(), &o.nano_model, &o.nano_collection)
}

// ------------------------------------------------------------------ main flow

pub async fn run(o: &HypothesisOpts) -> BenchResultT<Value> {
    let noise0 = crate::env::NoisePoint::capture();
    let env = crate::env::Environment::capture();
    let ds = dataset::load(&o.datasets).map_err(BenchError::Dataset)?;
    let split: Split = o.split.parse().map_err(BenchError::Config)?;
    let filter = Filter { splits: vec![split], limit_per_class: o.limit_per_class, ..Default::default() };
    let mut tasks = filter.apply(&ds.tasks);
    let by_id_all: BTreeMap<&str, &Task> = ds.tasks.iter().map(|t| (t.id.as_str(), t)).collect();
    std::fs::create_dir_all(&o.common.out_dir).map_err(|e| BenchError::Config(e.to_string()))?;
    let stamp: String = crate::env::utc_now().chars().filter(char::is_ascii_alphanumeric).collect();

    // ---- B-0
    let mut b0_meta = json!(null);
    let b0: Option<Vec<ArmTask>> = if let Some(p) = &o.b0_result {
        let (arm, meta) = arm_from_result(p, &by_id_all).map_err(BenchError::Config)?;
        // The stored run defines the task set (same split only).
        let ids: std::collections::BTreeSet<&str> = arm.iter().map(|t| t.id.as_str()).collect();
        tasks.retain(|t| ids.contains(t.id.as_str()));
        b0_meta = meta;
        Some(arm.into_iter().filter(|a| tasks.iter().any(|t| t.id == a.id)).collect())
    } else if o.skip_b0 {
        None
    } else {
        let settings = GenSettings {
            model_alias: "local".into(),
            temperature: 0.0,
            max_tokens: o.max_tokens,
            seed: 42,
            thinking: "off".into(),
            system_prompt: None,
            cache_prompt: false,
        };
        let naive = dataset::naive_contexts(&tasks, &o.collections_root, o.naive_context_kb * 1024)
            .map_err(BenchError::Dataset)?;
        let log = o.common.out_dir.join(format!("hypothesis-b0-{stamp}.server.log"));
        let mut sess = Session::start(&o.server, &o.common, &env, &log).await?;
        let _ = sess.http.chat(&settings.body("Hi")).await;
        let arm = run_arm(&sess.http, &tasks, &Target::B0 { settings: &settings }, &naive, sess.pid(), "B-0").await;
        b0_meta = json!({
            "source": "run", "model": sess.model.as_ref().map(|m| m.file.clone()), "profile": o.common.profile,
            "threads": sess.threads, "ctx": sess.ctx, "runtime": sess.runtime.build,
            "server_args": sess.cfg.as_ref().map(|c| c.recorded_args()),
        });
        sess.stop();
        Some(arm)
    };

    // ---- Nano
    let modes: Vec<String> = o.modes.split(',').map(|m| m.trim().to_string()).filter(|m| !m.is_empty()).collect();
    let mut nano_runs: BTreeMap<String, Vec<ArmTask>> = BTreeMap::new();
    let mut nano_status = "pending: no --nano-endpoint or --nano-cmd".to_string();
    let mut nano_server = Value::Null;
    if o.skip_nano {
        nano_status = "skipped (--skip-nano)".into();
    } else if o.nano_endpoint.is_some() || o.nano_cmd.is_some() {
        let naive = dataset::naive_contexts(&tasks, &o.collections_root, o.naive_context_kb * 1024)
            .map_err(BenchError::Dataset)?;
        let mut server = None;
        let (base, pid) = match (&o.nano_endpoint, &o.nano_cmd) {
            (Some(ep), _) => (ep.clone(), o.nano_pid),
            (None, Some(cmd)) => {
                let s = NanoServer::spawn(cmd, &o.common.out_dir.join(format!("hypothesis-nano-{stamp}.log")))?;
                let r = (s.base.clone(), Some(s.pid()));
                server = Some(s);
                r
            }
            _ => unreachable!(),
        };
        let http = Http::new(&base, o.nano_api_key.clone())?;
        let ready = match wait_ready(&http, Duration::from_secs(o.nano_ready_timeout_s)).await {
            Ok(()) => probe_nano_server(&http, &tasks, o).await,
            Err(e) => Err(e.to_string()),
        };
        match ready {
            Err(e) => nano_status = format!("error: {e}"),
            Ok(server) => {
                nano_server = server;
                for m in &modes {
                    let arm =
                        run_arm(&http, &tasks, &Target::Nano { mode: m, o }, &naive, pid, &format!("nano/{m}")).await;
                    nano_runs.insert(m.clone(), arm);
                }
                nano_status = "complete".into();
            }
        }
        if let Some(s) = server {
            s.stop();
        }
    }

    // ---- report
    let noise1 = crate::env::NoisePoint::capture();
    let noisy = noise0.loadavg[0].is_nan()
        || noise0.loadavg[0] >= o.common.max_quiet_load
        || noise1.loadavg[0] >= o.common.max_quiet_load
        || b0_meta["noisy_host"].as_bool().unwrap_or(false);
    let mut comparisons = BTreeMap::new();
    if let Some(b) = &b0 {
        for (m, arm) in &nano_runs {
            comparisons.insert(m.clone(), compare_arms(m, b, arm, o.target_ratio, o.margin, o.bootstrap));
        }
    }
    let primary = comparisons.get(&o.primary_mode);
    let mut by_class_n: BTreeMap<String, usize> = BTreeMap::new();
    for t in &tasks {
        *by_class_n.entry(t.class.as_str().to_string()).or_default() += 1;
    }
    let report = json!({
        "schema": SCHEMA,
        "created_utc": crate::env::utc_now(),
        "git_sha": crate::env::EngineInfo::capture().git_sha,
        "hypothesis": format!("Nano CPU-s/correct ≥ {}× lower than B-0 at accuracy not worse (Δ CI low ≥ −{})", o.target_ratio, o.margin),
        "dataset": {"files": ds.files.len(), "sha256": ds.sha256, "split": o.split, "n_tasks": tasks.len(),
            "by_class": by_class_n, "limit_per_class": o.limit_per_class,
            "naive_context_kb": o.naive_context_kb, "collection_mode": o.collection_mode},
        "env": env,
        "noise": {"before": noise0, "after": noise1, "max_quiet_load": o.common.max_quiet_load, "noisy": noisy},
        "b0": b0.as_ref().map(|a| json!({"meta": b0_meta, "summary": summarize(a)})),
        "nano": {"status": nano_status, "endpoint": o.nano_endpoint, "cmd": o.nano_cmd, "server": nano_server,
            "sampling": if o.nano_cmd.is_some() && o.nano_endpoint.is_none() {
                format!("greedy ({}={})", GREEDY_ENV.0, GREEDY_ENV.1)
            } else {
                "as configured on the running server (needs inference.sampling = greedy)".to_string()
            },
            "modes": nano_runs.iter().map(|(m, a)| (m.clone(), json!(summarize(a)))).collect::<serde_json::Map<_, _>>()},
        "comparisons": comparisons,
        "primary": match primary {
            Some(c) => json!({"mode": c.mode, "verdict": c.verdict, "reason": c.reason, "noisy": noisy,
                "quality_not_worse": c.quality_not_worse, "cpu_target_met": c.cpu_target_met,
                "cpu_ratio": c.cpu_ratio, "cpu_ratio_ci95": c.cpu_ratio_ci95,
                "delta_accuracy": c.delta_accuracy, "delta_accuracy_ci95": c.delta_accuracy_ci95}),
            None => json!({"mode": o.primary_mode, "verdict": "pending", "reason": "Nano arm not run", "noisy": noisy}),
        },
        "tasks": {"b0": b0, "nano": nano_runs},
    });
    let path = o.json.clone().unwrap_or_else(|| o.common.out_dir.join(format!("hypothesis-{}-{stamp}.json", o.split)));
    std::fs::write(&path, serde_json::to_string_pretty(&report).unwrap_or_default() + "\n")
        .map_err(|e| BenchError::Config(format!("{}: {e}", path.display())))?;
    eprintln!("{}", render(&report));
    eprintln!("[hypothesis] report → {}", path.display());
    Ok(report)
}

/// Human-readable summary of a hypothesis report.
pub fn render(r: &Value) -> String {
    let mut s = String::new();
    let f = |v: &Value| v.as_f64().map_or("n/a".to_string(), |x| format!("{x:.3}"));
    let mut arm = |name: &str, a: &Value| {
        s.push_str(&format!(
            "{name:14} n={:<5} acc={} [{}, {}]  cpu-s/correct={}  rss p50={} MiB  lat p50/p95={}/{} ms\n",
            a["n"],
            f(&a["accuracy"]),
            f(&a["accuracy_ci95"][0]),
            f(&a["accuracy_ci95"][1]),
            f(&a["cpu_s_per_correct"]),
            f(&a["rss_peak_mib"][0]),
            f(&a["latency_ms_p50"]),
            f(&a["latency_ms_p95"]),
        ));
    };
    if r["b0"].is_object() {
        arm("B-0", &r["b0"]["summary"]);
    }
    if let Some(m) = r["nano"]["modes"].as_object() {
        for (k, v) in m {
            arm(&format!("Nano/{k}"), v);
        }
    }
    s.push_str(&format!(
        "nano: {}; primary verdict: {} ({}) noisy={}\n",
        r["nano"]["status"].as_str().unwrap_or(""),
        r["primary"]["verdict"],
        r["primary"]["reason"].as_str().unwrap_or(""),
        r["primary"]["noisy"]
    ));
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(id: usize, pass: bool, cpu: f64) -> ArmTask {
        ArmTask {
            id: format!("t{id}"),
            class: if id.is_multiple_of(2) { "arith".into() } else { "translate".into() },
            lang: "ru".into(),
            pass,
            detail: String::new(),
            answer: String::new(),
            latency_ms: 10.0,
            cpu_s: Some(cpu),
            rss_peak_mib: Some(100.0),
            engine_cpu_s: None,
            route: None,
            cache_layer: None,
            model: None,
            error: None,
        }
    }

    #[test]
    fn confirmed_refuted_and_inconclusive() {
        let b0: Vec<ArmTask> = (0..400).map(|i| t(i, i % 10 < 7, 2.0)).collect();
        // Same accuracy, 5× less CPU → confirmed.
        let cheap: Vec<ArmTask> = (0..400).map(|i| t(i, i % 10 < 7, 0.4)).collect();
        let c = compare_arms("standard", &b0, &cheap, 3.0, 0.02, 500);
        assert_eq!(c.verdict, Verdict::Confirmed, "{c:?}");
        assert!((c.cpu_ratio.unwrap() - 5.0).abs() < 1e-9);
        // Much worse accuracy → refuted even though cheaper.
        let bad: Vec<ArmTask> = (0..400).map(|i| t(i, i % 10 < 4, 0.4)).collect();
        assert_eq!(compare_arms("fast", &b0, &bad, 3.0, 0.02, 500).verdict, Verdict::Refuted);
        // Only 1.5× cheaper → refuted on CPU.
        let meh: Vec<ArmTask> = (0..400).map(|i| t(i, i % 10 < 7, 1.333)).collect();
        assert_eq!(compare_arms("deep", &b0, &meh, 3.0, 0.02, 500).verdict, Verdict::Refuted);
        // No CPU measurement → inconclusive.
        let mut unknown = cheap.clone();
        unknown[0].cpu_s = None;
        assert_eq!(compare_arms("standard", &b0, &unknown, 3.0, 0.02, 500).verdict, Verdict::Inconclusive);
    }

    #[test]
    fn summary_counts_and_cost() {
        let mut v: Vec<ArmTask> = (0..10).map(|i| t(i, i < 5, 1.0)).collect();
        v[9].error = Some("x".into());
        let s = summarize(&v);
        assert_eq!((s.n, s.correct, s.errors), (10, 5, 1));
        assert!((s.cpu_s_per_correct.unwrap() - 2.0).abs() < 1e-9);
        assert_eq!(s.by_class.len(), 2);
    }

    #[test]
    fn percentiles_and_intervals_are_not_the_maximum() {
        let v: Vec<f64> = (1..=100).map(f64::from).collect();
        assert!((pctl(v.clone(), 50.0) - 50.5).abs() < 1e-9);
        assert!((pctl(v.clone(), 2.5) - 3.475).abs() < 1e-9);
        assert!((pctl(v, 97.5) - 97.525).abs() < 1e-9);
        // Nano better on 1 task of 4: the bootstrap CI of Δ must straddle the point estimate
        // and include 0 (resamples without that task), not collapse onto the maximum.
        let b0 = vec![t(0, true, 2.0), t(1, true, 2.0), t(2, false, 2.0), t(3, false, 2.0)];
        let nano = vec![t(0, true, 0.5), t(1, true, 0.5), t(2, true, 0.5), t(3, false, 0.5)];
        let c = compare_arms("standard", &b0, &nano, 3.0, 0.02, 2000);
        assert!((c.delta_accuracy - 0.25).abs() < 1e-9);
        let [lo, hi] = c.delta_accuracy_ci95;
        assert!(lo <= 0.0 && (0.25..=1.0).contains(&hi), "{lo} {hi}");
        // Latency p50 of an arm is its median, not its slowest request.
        let mut arm: Vec<ArmTask> = (0..5).map(|i| t(i, true, 1.0)).collect();
        for (i, a) in arm.iter_mut().enumerate() {
            a.latency_ms = 10.0 * (i + 1) as f64;
        }
        assert!((summarize(&arm).latency_ms_p50 - 30.0).abs() < 1e-9);
    }

    #[test]
    fn nano_body_reference_mode_sends_collection_only() {
        let task: Task = serde_json::from_value(json!({"id": "s1", "suite": "s", "split": "test", "class": "search",
            "lang": "ru", "input": "Вопрос?", "expected": "x", "check": {"type": "contains_any", "values": ["x"]},
            "collection": "knowledge/corpus"}))
        .unwrap();
        let o = HypothesisOpts {
            common: CommonOpts::default(),
            server: ServerOpts::default(),
            datasets: vec![],
            split: "test".into(),
            limit_per_class: None,
            b0_result: None,
            skip_b0: true,
            nano_endpoint: None,
            nano_api_key: None,
            nano_pid: None,
            nano_cmd: None,
            nano_ready_timeout_s: 1,
            modes: "fast".into(),
            primary_mode: "fast".into(),
            nano_model: "auto".into(),
            nano_collection: "corpus".into(),
            collection_mode: "reference".into(),
            skip_nano: false,
            target_ratio: 3.0,
            margin: 0.02,
            bootstrap: 10,
            naive_context_kb: 8,
            collections_root: PathBuf::from("datasets"),
            max_tokens: 256,
            json: None,
        };
        let mut naive = dataset::NaiveContexts::new();
        naive.insert("knowledge/corpus".into(), "DOCS".into());
        let b = request_body(&task, &Target::Nano { mode: "fast", o: &o }, &naive);
        assert_eq!(b["messages"][0]["content"], "Вопрос?");
        assert_eq!(b["nano"]["collections"][0], "corpus");
        assert_eq!(b["nano"]["mode"], "fast");
        let settings = GenSettings {
            model_alias: "local".into(),
            temperature: 0.0,
            max_tokens: 8,
            seed: 42,
            thinking: "off".into(),
            system_prompt: None,
            cache_prompt: false,
        };
        let b0 = request_body(&task, &Target::B0 { settings: &settings }, &naive);
        assert!(b0.to_string().contains("DOCS\\n\\nВопрос?"), "{b0}");
    }

    #[test]
    fn nano_server_preflight() {
        let ready = json!({"ready": true, "capabilities": {"chat": true, "router": true}, "notes": []});
        let system = json!({"engine": "nano-engine", "version": "0.1.0"});
        let cols = json!({"tenant": "local", "collections": [{"name": "corpus", "documents": 12}]});
        let ok = check_nano_server(&ready, &system, Some(&cols), "auto", "corpus").unwrap();
        assert_eq!(ok["engine"], "nano-engine");
        assert_eq!(ok["collection"]["documents"], 12);
        // No collection tasks: the collection list is not consulted.
        assert!(check_nano_server(&ready, &system, None, "auto", "corpus").unwrap()["collection"].is_null());
        // A missing or empty collection would fail every collection task for a setup reason.
        let e = check_nano_server(&ready, &system, Some(&cols), "auto", "kb").unwrap_err();
        assert!(e.contains("`kb`") && e.contains("knowledge add"), "{e}");
        let empty = json!({"collections": [{"name": "corpus", "documents": 0}]});
        assert!(check_nano_server(&ready, &system, Some(&empty), "auto", "corpus").is_err());
        // The pinned-model fallback cannot serve `auto`.
        let pinned = json!({"capabilities": {"chat": true, "router": false},
            "notes": ["the Nano engine could not be built: classifier file unreadable"]});
        let sys = json!({"engine": "pinned-model"});
        let e = check_nano_server(&pinned, &sys, None, "auto", "corpus").unwrap_err();
        assert!(e.contains("pinned-model") && e.contains("classifier file unreadable"), "{e}");
        // ...but a pinned model id is fine.
        assert!(check_nano_server(&pinned, &sys, None, "smol", "corpus").is_ok());
    }
}
