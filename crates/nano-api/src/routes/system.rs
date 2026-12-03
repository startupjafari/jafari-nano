//! `/api/v1/system`, `/api/v1/hardware`, `/api/v1/runtimes[/status]`, cache/memory stats,
//! benchmark results and runs.

use super::{blocking, caller_of};
use crate::auth::Caller;
use crate::error::{ApiJson, ApiQuery, ApiResult};
use crate::state::AppState;
use axum::Extension;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use nano_core::{NanoError, ProfileLimits};
use nano_infer::RuntimeInfo;
use nano_resources::{OsInfo, ProcessSample};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Serialize)]
pub struct System {
    pub name: &'static str,
    pub version: &'static str,
    pub pid: u32,
    pub started_at: i64,
    pub uptime_secs: u64,
    pub platform: OsInfo,
    pub hardware_profile: nano_core::HardwareProfile,
    pub resource_profile: nano_core::ResourceProfile,
    pub limits: ProfileLimits,
    pub api: ApiSummary,
    pub data_dir: PathBuf,
    pub process: Option<ProcessSample>,
    pub models_loaded: Vec<String>,
    pub inference_queue_depth: u32,
    pub engine_attached: bool,
    /// `nano-engine` (router) or `pinned-model` (no routing yet).
    pub engine: Option<String>,
    pub local_backend: Option<String>,
    pub runtime: Option<String>,
    pub runtime_note: Option<String>,
    pub jobs: JobCounts,
    pub requests_in_flight: usize,
    pub http_requests_total: u64,
}

#[derive(Debug, Serialize)]
pub struct ApiSummary {
    pub bind: String,
    pub port: u16,
    pub auth_required: bool,
    pub max_body_kb: u64,
    pub rate_limit_per_minute: u32,
    pub max_concurrent_requests: u32,
    pub request_timeout_secs: u64,
}

#[derive(Debug, Serialize)]
pub struct JobCounts {
    pub queued: usize,
    pub running: usize,
}

pub async fn system(State(s): State<AppState>) -> ApiResult<axum::Json<System>> {
    let svc = &s.services;
    let cfg = &svc.config;
    let report = blocking(|| Ok(nano_resources::detect_report())).await?;
    let (queued, running) = s.jobs.counts();
    Ok(axum::Json(System {
        name: "jafari-nano",
        version: nano_core::VERSION,
        pid: std::process::id(),
        started_at: s.started_at_unix(),
        uptime_secs: s.uptime_secs(),
        platform: report.os,
        hardware_profile: svc.hardware,
        resource_profile: cfg.engine.resource_profile,
        limits: svc.limits,
        api: ApiSummary {
            bind: cfg.api.bind.clone(),
            port: cfg.api.port,
            auth_required: cfg.api.require_auth,
            max_body_kb: cfg.api.max_body_kb,
            rate_limit_per_minute: cfg.api.rate_limit_per_minute,
            max_concurrent_requests: cfg.api.max_concurrent_requests,
            request_timeout_secs: cfg.api.request_timeout_secs,
        },
        data_dir: cfg.data_dir(),
        process: s.process.sample().ok(),
        models_loaded: svc.models.loaded().into_iter().map(|m| m.id.0).collect(),
        inference_queue_depth: svc.models.queue_depth(),
        engine_attached: svc.engine().is_some(),
        engine: svc.engine().map(|e| e.name().to_string()),
        local_backend: svc.local_backend.clone(),
        runtime: svc.llama.as_ref().map(|l| l.runtime().label()),
        runtime_note: svc.runtime_note.clone(),
        jobs: JobCounts { queued, running },
        requests_in_flight: s.requests.len(),
        http_requests_total: s.metrics.requests_total(),
    }))
}

#[derive(Debug, Serialize)]
pub struct Hardware {
    #[serde(flatten)]
    pub report: nano_resources::ResourceReport,
    pub usable_cores: f32,
    pub default_threads: u32,
    pub effective_ram_bytes: Option<u64>,
    pub hardware_profile: nano_core::HardwareProfile,
}

/// Same document as `jafari-nano hardware --json`.
pub async fn hardware() -> ApiResult<axum::Json<Hardware>> {
    let report = blocking(|| Ok(nano_resources::detect_report())).await?;
    Ok(axum::Json(Hardware {
        usable_cores: report.snapshot.usable_cores(),
        default_threads: report.snapshot.default_threads(),
        effective_ram_bytes: report.effective_ram_bytes(),
        hardware_profile: report.hardware_profile(),
        report,
    }))
}

#[derive(Debug, Serialize)]
pub struct Runtimes {
    pub runtime_dir: PathBuf,
    /// Id of the build the daemon uses (`None` = no usable runtime).
    pub active: Option<String>,
    pub runtimes: Vec<RuntimeInfo>,
}

/// Pinned llama.cpp builds under `inference.runtime_dir` (each is probed with `--version`).
pub async fn runtimes(State(s): State<AppState>) -> ApiResult<axum::Json<Runtimes>> {
    let dir = s.services.config.runtime_dir();
    let d = dir.clone();
    let runtimes = blocking(move || nano_infer::runtime::discover(&d)).await?;
    Ok(axum::Json(Runtimes {
        runtime_dir: dir,
        active: s.services.llama.as_ref().map(|l| l.runtime().id.clone()),
        runtimes,
    }))
}

#[derive(Debug, Serialize)]
pub struct RuntimeStatus {
    pub local_backend: Option<String>,
    pub runtime: Option<RuntimeInfo>,
    pub note: Option<String>,
    /// Supervisor counters (spawns, crashes, restarts, cancel kills) since daemon start.
    pub stats: Option<nano_infer::llama::BackendStats>,
    pub loaded: Vec<nano_infer::LoadedInfo>,
    pub inference_queue_depth: u32,
    pub max_parallel_inference: u32,
    pub queue_capacity: u32,
}

pub async fn runtime_status(State(s): State<AppState>) -> axum::Json<RuntimeStatus> {
    let svc = &s.services;
    axum::Json(RuntimeStatus {
        local_backend: svc.local_backend.clone(),
        runtime: svc.llama.as_ref().map(|l| l.runtime().clone()),
        note: svc.runtime_note.clone(),
        stats: svc.llama.as_ref().map(|l| l.stats()),
        loaded: svc.models.loaded(),
        inference_queue_depth: svc.models.queue_depth(),
        max_parallel_inference: svc.limits.max_parallel_inference,
        queue_capacity: svc.limits.queue_capacity,
    })
}

#[derive(Debug, Serialize)]
pub struct CacheStatsBody {
    /// `true` when these are the engine's caches (real traffic); `false` when no engine
    /// is attached and the counters only cover this process.
    pub engine: bool,
    #[serde(flatten)]
    pub stats: nano_memory::CacheStats,
}

pub async fn cache_stats(State(s): State<AppState>) -> ApiResult<axum::Json<CacheStatsBody>> {
    let (cache, engine) = s.services.cache().await?;
    Ok(axum::Json(CacheStatsBody { engine, stats: cache.stats() }))
}

pub async fn memory_stats(State(s): State<AppState>) -> ApiResult<axum::Json<nano_memory::memory::MemoryStats>> {
    let mem = s.services.memory().await?;
    Ok(axum::Json(blocking(move || mem.stats()).await?))
}

// ------------------------------------------------------------------ benchmark

#[derive(Debug, Deserialize)]
pub struct BenchListQuery {
    #[serde(default = "default_bench_limit")]
    pub limit: usize,
    /// Include the full result documents (schema v1), not only summaries.
    #[serde(default)]
    pub full: bool,
}

fn default_bench_limit() -> usize {
    50
}

#[derive(Debug, Serialize)]
pub struct BenchSummary {
    pub file: String,
    pub suite: String,
    pub name: String,
    pub created_utc: String,
    pub status: nano_bench::schema::Status,
    pub noisy: bool,
    pub metrics: Vec<String>,
    pub model: Option<String>,
    pub error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<nano_bench::schema::BenchResult>,
}

#[derive(Debug, Serialize)]
pub struct BenchList {
    pub results_dir: PathBuf,
    pub results: Vec<BenchSummary>,
    /// Files that are not valid schema-v1 results.
    pub skipped: Vec<String>,
}

/// Result files in `bench.results_dir` (default `<data_dir>/bench`), newest first.
pub async fn bench_list(
    State(s): State<AppState>,
    ApiQuery(q): ApiQuery<BenchListQuery>,
) -> ApiResult<axum::Json<BenchList>> {
    let dir = s.services.bench_dir();
    let d = dir.clone();
    let (results, skipped) = blocking(move || list_results(&d, q.limit.clamp(1, 1000), q.full)).await?;
    Ok(axum::Json(BenchList { results_dir: dir, results, skipped }))
}

/// Read and summarize result files (also used by `jafari-nano benchmark list`).
pub fn list_results(dir: &Path, limit: usize, full: bool) -> nano_core::NanoResult<(Vec<BenchSummary>, Vec<String>)> {
    let mut files: Vec<(std::time::SystemTime, PathBuf)> = match std::fs::read_dir(dir) {
        Ok(rd) => rd
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "json") && p.is_file())
            .map(|p| (p.metadata().and_then(|m| m.modified()).unwrap_or(std::time::UNIX_EPOCH), p))
            .collect(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
        Err(e) => return Err(e.into()),
    };
    files.sort_by_key(|f| std::cmp::Reverse(f.0));
    let mut out = Vec::new();
    let mut skipped = Vec::new();
    for (_, p) in files {
        if out.len() >= limit {
            break;
        }
        let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        // Result files are small; refuse anything absurd instead of reading it.
        if p.metadata().map(|m| m.len()).unwrap_or(0) > 64 * 1024 * 1024 {
            skipped.push(name);
            continue;
        }
        match nano_bench::schema::BenchResult::read(&p) {
            Ok(r) => out.push(BenchSummary {
                file: name,
                suite: r.suite.as_str().to_string(),
                name: r.name.clone(),
                created_utc: r.created_utc.clone(),
                status: r.status,
                noisy: r.noisy,
                metrics: r.metrics.keys().cloned().collect(),
                model: r.model.as_ref().map(|m| m.id.clone()),
                error: r.error.clone(),
                result: full.then_some(r),
            }),
            Err(_) => skipped.push(name),
        }
    }
    Ok((out, skipped))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BenchRunRequest {
    /// Only `micro` runs inside the daemon (see docs/api/README.md).
    #[serde(default = "default_suite")]
    pub suite: String,
    pub filter: Option<String>,
    pub rounds: Option<u32>,
    pub iters: Option<u32>,
    pub warmup_ms: Option<u64>,
    pub label: Option<String>,
}

fn default_suite() -> String {
    "micro".into()
}

/// Start a benchmark job. Only the in-process `micro` suite runs inside the daemon: the
/// runtime/service/quality suites start their own llama-server and would load a second
/// model copy next to the daemon's (TD-007), so they stay CLI tools.
pub async fn bench_run(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    ApiJson(req): ApiJson<BenchRunRequest>,
) -> ApiResult<Response> {
    if req.suite != "micro" {
        return Err(NanoError::Unsupported(format!(
            "suite `{}` cannot run inside the daemon (it would start a second llama-server); run `jafari-nano benchmark {}` instead",
            req.suite, req.suite
        ))
        .into());
    }
    if s.shutdown.is_cancelled() {
        return Err(NanoError::NotReady("shutting down".into()).into());
    }
    let out_dir = s.services.bench_dir();
    let mut opts = nano_bench::scenarios::micro::MicroOpts {
        common: nano_bench::scenarios::CommonOpts { out_dir, label: req.label.clone(), ..Default::default() },
        filter: req.filter.clone(),
        warmup_ms: req.warmup_ms.unwrap_or(200).min(10_000),
        rounds: req.rounds.unwrap_or(10).clamp(1, 100),
        iters: req.iters.unwrap_or(200).clamp(1, 100_000),
        list: false,
    };
    opts.common.profile = None;
    let job = s.jobs.spawn("benchmark_run", Some(caller_of(caller).tenant), move |ctx| async move {
        if ctx.is_cancelled() {
            return Err(NanoError::Cancelled);
        }
        ctx.progress(None, Some("running micro benchmarks".into()));
        let r = blocking(move || run_micro(&opts)).await?;
        Ok(r)
    })?;
    Ok((StatusCode::ACCEPTED, axum::Json(job)).into_response())
}

/// Run the micro suite and return a summary with the result file path.
pub fn run_micro(opts: &nano_bench::scenarios::micro::MicroOpts) -> nano_core::NanoResult<serde_json::Value> {
    std::fs::create_dir_all(&opts.common.out_dir)?;
    let mut opts = opts.clone();
    let path = nano_bench::scenarios::result_path(&opts.common, nano_bench::schema::Suite::Micro, None);
    opts.common.out = Some(path.clone());
    let r = nano_bench::scenarios::micro::run(&opts).map_err(|e| NanoError::Internal(format!("benchmark: {e}")))?;
    let file = path.display().to_string();
    Ok(serde_json::json!({
        "suite": r.suite.as_str(),
        "name": r.name,
        "status": r.status,
        "noisy": r.noisy,
        "noisy_reasons": r.noisy_reasons,
        "file": file,
        "metrics": r.metrics.iter().map(|(k, m)| (k.clone(), serde_json::json!({
            "unit": m.unit, "median": m.summary.median, "p95": m.summary.p95, "cv": m.summary.cv, "n": m.summary.n
        }))).collect::<serde_json::Map<_, _>>(),
    }))
}
