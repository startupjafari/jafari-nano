//! Scenario suites: `micro`, `runtime`, `service`, `cold-start`, `quality` (B-0).
//!
//! Option structs derive `clap::Args` so `jafari-nano benchmark ...` can embed them later.

pub mod cold_start;
pub mod micro;
pub mod quality;
pub mod runtime;
pub mod service;

use crate::env::{Environment, Noise};
use crate::error::{BenchError, BenchResultT};
use crate::llama::{self, Http, LlamaServer, ReadyTiming, Runtime, ServerConfig};
use crate::schema::{BenchResult, ModelInfo, ProfileInfo, RepeatPolicy, RuntimeInfo, Status, Suite};
use clap::Args;
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Hardware profile emulation table (BENCHMARK_PLAN §2, Phase 0 spike). `ctx` follows
/// `nano_core::HardwareProfile::limits().max_context_tokens`; `b0_model` is the best
/// model that fits the profile's RAM budget (RESEARCH §9.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProfileSpec {
    pub id: &'static str,
    /// Docker `--cpuset-cpus` on the 2C/4T reference host (vCPU 0,1 = core 0; 2,3 = core 1).
    pub cpuset: &'static str,
    /// Docker `--memory` = `--memory-swap`.
    pub mem: &'static str,
    pub mem_mib: u64,
    /// Physical cores in the cpuset (TD-014).
    pub threads: u32,
    pub ctx: u32,
    pub b0_model: &'static str,
}

pub const PROFILES: &[ProfileSpec] = &[
    ProfileSpec {
        id: "A1",
        cpuset: "0",
        mem: "2g",
        mem_mib: 2048,
        threads: 1,
        ctx: 2048,
        b0_model: "Qwen3.5-0.8B-Q4_K_M.gguf",
    },
    ProfileSpec {
        id: "A",
        cpuset: "0,2",
        mem: "2g",
        mem_mib: 2048,
        threads: 2,
        ctx: 2048,
        b0_model: "Qwen3.5-0.8B-Q4_K_M.gguf",
    },
    ProfileSpec {
        id: "B",
        cpuset: "0-3",
        mem: "4g",
        mem_mib: 4096,
        threads: 2,
        ctx: 4096,
        b0_model: "Qwen3.5-2B-Q4_K_M.gguf",
    },
];

pub fn profile_spec(id: &str) -> Option<&'static ProfileSpec> {
    PROFILES.iter().find(|p| p.id.eq_ignore_ascii_case(id))
}

/// Options shared by every scenario.
#[derive(Debug, Clone, Args)]
pub struct CommonOpts {
    /// Hardware profile label (A1|A|B). Sets thread/ctx defaults and is recorded; the
    /// cgroup limits themselves come from `scripts/profile-run.sh` (Docker).
    #[arg(long, env = "JN_PROFILE")]
    pub profile: Option<String>,
    /// Directory for result JSON and raw logs.
    #[arg(long, env = "JN_OUT_DIR", default_value = "target/nano-bench")]
    pub out_dir: PathBuf,
    /// Exact output file (overrides the generated name in --out-dir).
    #[arg(long)]
    pub out: Option<PathBuf>,
    /// Free-form label appended to the result name.
    #[arg(long)]
    pub label: Option<String>,
    /// loadavg(1m) at or above this marks the run as noisy (BENCHMARK_PLAN §5.2).
    #[arg(long, default_value_t = 0.5)]
    pub max_quiet_load: f64,
    /// CV above this marks a metric as noisy (and triggers extra repeats).
    #[arg(long, default_value_t = 0.05)]
    pub cv_threshold: f64,
    /// Maximum points of the RAM time series kept in the result file.
    #[arg(long, default_value_t = 600)]
    pub max_series: usize,
}

impl Default for CommonOpts {
    fn default() -> Self {
        CommonOpts {
            profile: None,
            out_dir: PathBuf::from("target/nano-bench"),
            out: None,
            label: None,
            max_quiet_load: 0.5,
            cv_threshold: 0.05,
            max_series: 600,
        }
    }
}

/// How to reach the system under test: spawn the pinned llama-server, or use an endpoint.
#[derive(Debug, Clone, Args, Default)]
pub struct ServerOpts {
    /// GGUF file (path or file name in --models-dir). The pinned llama-server is spawned.
    #[arg(long)]
    pub model: Option<String>,
    /// Use an already running OpenAI-compatible endpoint instead of spawning
    /// (CPU/RAM of the server are then unknown).
    #[arg(long, conflicts_with = "model")]
    pub endpoint: Option<String>,
    /// Bearer token for --endpoint.
    #[arg(long, env = "JN_API_KEY", hide_env_values = true)]
    pub api_key: Option<String>,
    #[arg(long, env = "JN_RUNTIME_DIR")]
    pub runtime_dir: Option<PathBuf>,
    #[arg(long, env = "JN_MODELS_DIR")]
    pub models_dir: Option<PathBuf>,
    /// Generation threads (default: physical cores in the affinity mask, TD-014).
    #[arg(long)]
    pub threads: Option<u32>,
    /// Prompt-processing threads (default: = --threads).
    #[arg(long)]
    pub threads_batch: Option<u32>,
    /// Context size (default: profile ctx, else 4096).
    #[arg(long)]
    pub ctx: Option<u32>,
    /// Enable weight repacking (default off: `--no-repack`, TD-015).
    #[arg(long)]
    pub repack: bool,
    /// llama-server `--cache-ram` MiB (benchmarks: 0).
    #[arg(long, default_value_t = 0)]
    pub cache_ram_mib: u64,
    /// llama-server `--reasoning` (on|off|auto).
    #[arg(long, default_value = "off")]
    pub reasoning: String,
    /// Extra llama-server argument (repeatable).
    #[arg(long = "server-arg", allow_hyphen_values = true)]
    pub server_args: Vec<String>,
    #[arg(long, default_value_t = 300)]
    pub ready_timeout_s: u64,
    /// Skip the model sha256 (faster; result loses reproducibility info).
    #[arg(long)]
    pub no_hash: bool,
}

/// A live system under test.
#[derive(Debug)]
pub struct Session {
    pub server: Option<LlamaServer>,
    pub http: Http,
    pub runtime: RuntimeInfo,
    pub model: Option<ModelInfo>,
    pub model_path: Option<PathBuf>,
    pub ready: Option<ReadyTiming>,
    pub threads: Option<u32>,
    pub ctx: Option<u32>,
    pub runtime_handle: Option<Runtime>,
    pub cfg: Option<ServerConfig>,
}

/// Resolved spawn parameters (shared by `Session::start` and `cold-start`).
#[derive(Debug, Clone)]
pub struct SpawnPlan {
    pub runtime: Runtime,
    pub cfg: ServerConfig,
    pub model: ModelInfo,
}

impl SpawnPlan {
    pub fn resolve(opts: &ServerOpts, common: &CommonOpts, env: &Environment) -> BenchResultT<SpawnPlan> {
        let model_arg = opts
            .model
            .clone()
            .or_else(|| common.profile.as_deref().and_then(profile_spec).map(|p| p.b0_model.to_string()));
        let Some(model_arg) = model_arg else {
            return Err(BenchError::Config("--model or --endpoint is required".into()));
        };
        let models_dir = opts.models_dir.clone().unwrap_or_else(llama::default_models_dir);
        let model_path = llama::resolve_model(&model_arg, &models_dir)?;
        let runtime = Runtime::new(opts.runtime_dir.clone().unwrap_or_else(llama::default_runtime_dir))?;
        let spec = common.profile.as_deref().and_then(profile_spec);
        let threads = opts.threads.or(spec.map(|p| p.threads)).unwrap_or_else(|| env.default_threads());
        let ctx = opts.ctx.or(spec.map(|p| p.ctx)).unwrap_or(4096);
        let cfg = ServerConfig {
            model: model_path.clone(),
            threads,
            threads_batch: opts.threads_batch.unwrap_or(threads),
            ctx,
            parallel: 1,
            cache_ram_mib: opts.cache_ram_mib,
            no_repack: !opts.repack,
            reasoning: opts.reasoning.clone(),
            port: llama::free_port()?,
            api_key: llama::random_token(),
            extra: opts.server_args.clone(),
        };
        let model = llama::model_info(&model_path, !opts.no_hash);
        Ok(SpawnPlan { runtime, cfg, model })
    }

    pub fn runtime_info(&self) -> RuntimeInfo {
        RuntimeInfo {
            backend: "llama-server".into(),
            build: self.runtime.build(),
            version: self.runtime.version(),
            binary: Some(self.runtime.server_bin().display().to_string()),
            args: self.cfg.recorded_args(),
            endpoint: Some(format!("http://127.0.0.1:{}", self.cfg.port)),
        }
    }
}

impl Session {
    /// Spawn the pinned server (or attach to `--endpoint`) and wait until ready.
    pub async fn start(opts: &ServerOpts, common: &CommonOpts, env: &Environment, log: &Path) -> BenchResultT<Session> {
        if let Some(ep) = &opts.endpoint {
            let http = Http::new(ep, opts.api_key.clone())?;
            return Ok(Session {
                server: None,
                http,
                runtime: RuntimeInfo { backend: "external".into(), endpoint: Some(ep.clone()), ..Default::default() },
                model: None,
                model_path: None,
                ready: None,
                threads: None,
                ctx: None,
                runtime_handle: None,
                cfg: None,
            });
        }
        let plan = SpawnPlan::resolve(opts, common, env)?;
        let mut server = LlamaServer::spawn(&plan.runtime, &plan.cfg, log)?;
        let http = server.client()?;
        let ready = server.wait_ready(&http, Duration::from_secs(opts.ready_timeout_s)).await?;
        Ok(Session {
            runtime: plan.runtime_info(),
            server: Some(server),
            http,
            model_path: Some(plan.cfg.model.clone()),
            model: Some(plan.model),
            ready: Some(ready),
            threads: Some(plan.cfg.threads),
            ctx: Some(plan.cfg.ctx),
            runtime_handle: Some(plan.runtime),
            cfg: Some(plan.cfg),
        })
    }

    pub fn pid(&self) -> Option<u32> {
        self.server.as_ref().map(|s| s.pid)
    }

    pub fn stop(&mut self) {
        if let Some(s) = self.server.as_mut() {
            s.kill();
        }
    }
}

/// Profile part of a result, from the label and what the process actually sees.
pub fn profile_info(common: &CommonOpts, env: &Environment, threads: Option<u32>, ctx: Option<u32>) -> ProfileInfo {
    ProfileInfo {
        id: common.profile.clone(),
        emulated: env.virtualized.contains("container") && env.mem_limit_mib().is_some(),
        cpuset: env.cgroup.as_ref().and_then(|c| c.cpuset_effective.clone()),
        mem_limit_mib: env.mem_limit_mib(),
        threads,
        ctx,
    }
}

/// `<out_dir>/<suite>-<profile|host>-<model>[-label]-<UTC stamp>.json` unless `--out`.
pub fn result_path(common: &CommonOpts, suite: Suite, model_id: Option<&str>) -> PathBuf {
    if let Some(p) = &common.out {
        return p.clone();
    }
    let stamp: String = crate::env::utc_now().chars().filter(|c| c.is_ascii_alphanumeric()).collect();
    let mut name = format!("{}-{}", suite.as_str(), common.profile.as_deref().unwrap_or("host"));
    if let Some(m) = model_id {
        name.push('-');
        name.push_str(m);
    }
    if let Some(l) = &common.label {
        name.push('-');
        name.push_str(l);
    }
    name.push('-');
    name.push_str(&stamp);
    let safe: String =
        name.chars().map(|c| if c.is_ascii_alphanumeric() || "-_.".contains(c) { c } else { '_' }).collect();
    common.out_dir.join(format!("{safe}.json"))
}

/// Model id for file names: `--model`, else the profile's B-0 model, else none (endpoint).
pub fn model_hint(server: &ServerOpts, common: &CommonOpts) -> Option<String> {
    if server.endpoint.is_some() {
        return None;
    }
    let arg = server
        .model
        .clone()
        .or_else(|| common.profile.as_deref().and_then(profile_spec).map(|p| p.b0_model.to_string()))?;
    let stem = Path::new(&arg).file_stem()?.to_string_lossy().to_string();
    Some(llama::model_info(Path::new(&format!("{stem}.gguf")), false).id)
}

/// Path of the raw server log next to a result.
pub fn log_path(result: &Path, suffix: &str) -> PathBuf {
    result.with_extension(format!("{suffix}.log"))
}

/// Start a result with noise + profile filled in.
pub fn new_result(suite: Suite, name: &str, common: &CommonOpts) -> BenchResult {
    let noise = Noise::begin(common.max_quiet_load);
    let mut r = BenchResult::new(suite, name, noise);
    r.repeats = RepeatPolicy { cv_threshold: common.cv_threshold, ..Default::default() };
    r.profile = profile_info(common, &r.env, None, None);
    r
}

/// Close noise, compute the noisy verdict, write, and print a one-line summary.
pub fn finish(mut r: BenchResult, path: &Path) -> BenchResultT<BenchResult> {
    r.noise.end();
    r.finalize_noise();
    if r.error.is_some() && r.status == Status::Ok {
        r.status = Status::Failed;
    }
    r.write(path)?;
    eprintln!(
        "[nano-bench] {} {} → {} (status {:?}, noisy {}{})",
        r.suite.as_str(),
        r.name,
        path.display(),
        r.status,
        r.noisy,
        if r.noisy { format!(": {}", r.noisy_reasons.join("; ")) } else { String::new() }
    );
    Ok(r)
}

/// Fixed texts (identical to the Phase 0 spike) for prompt workloads.
pub const RU_TEXT: &str = "Jafari Nano — это компактный интеллектуальный движок, который работает на обычном процессоре \
без видеокарты. Он сам решает, какой вычислительный путь выбрать: простые задачи вроде арифметики, \
дат и разбора JSON выполняются детерминированными алгоритмами, а нейросеть подключается только там, \
где без неё не обойтись. Такой подход экономит оперативную память, время процессора и электроэнергию, \
а ещё делает ответы предсказуемыми и проверяемыми.";
pub const EN_TEXT: &str = "Jafari Nano is a compact intelligent engine that runs on an ordinary processor without a graphics card. \
It decides which computational path to take on its own: simple tasks such as arithmetic, dates and JSON \
parsing are handled by deterministic algorithms, while the neural network is used only where it is truly \
needed. This approach saves memory, processor time and energy, and it also makes answers predictable \
and verifiable.";
pub const SHORT_PROMPT: &str =
    "Question: What are the main benefits of running language models locally on a CPU?\nAnswer:";

pub fn long_prompt() -> String {
    let ctx = [RU_TEXT, EN_TEXT].repeat(3).join("\n");
    format!("Context:\n{ctx}\n\nQuestion: Summarize the context in one sentence.\nAnswer:")
}

/// Repeat `f` until `min` samples are taken and the CV of every key series is under
/// `cv_threshold`, or `max` samples are reached (BENCHMARK_PLAN §5.3: repeat or flag).
pub fn needs_more(series: &[&[f64]], min: usize, max: usize, cv_threshold: f64) -> bool {
    let n = series.first().map_or(0, |s| s.len());
    if n < min {
        return true;
    }
    if n >= max {
        return false;
    }
    series.iter().any(|s| crate::stats::Summary::of(s).cv > cv_threshold)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nano_core::HardwareProfile;

    #[test]
    fn profile_ctx_matches_core_limits() {
        let core = |id: &str| match id {
            "A1" => HardwareProfile::A1,
            "A" => HardwareProfile::A,
            _ => HardwareProfile::B,
        };
        for p in PROFILES {
            assert_eq!(p.ctx, core(p.id).limits().max_context_tokens, "{}", p.id);
        }
        assert_eq!(profile_spec("b").unwrap().id, "B");
    }

    #[test]
    fn repeat_logic() {
        let stable = [10.0, 10.1, 9.9, 10.0, 10.05];
        let noisy = [10.0, 14.0, 7.0, 12.0, 9.0];
        assert!(needs_more(&[&stable[..3]], 5, 10, 0.05));
        assert!(!needs_more(&[&stable], 5, 10, 0.05));
        assert!(needs_more(&[&stable, &noisy], 5, 10, 0.05));
        assert!(!needs_more(&[&[1.0; 10], &[1.0, 9.0, 1.0, 9.0, 1.0, 9.0, 1.0, 9.0, 1.0, 9.0]], 5, 10, 0.05));
    }

    #[test]
    fn result_names() {
        let c = CommonOpts { profile: Some("B".into()), label: Some("smoke".into()), ..Default::default() };
        let p = result_path(&c, Suite::Quality, Some("Qwen3.5-0.8B"));
        let name = p.file_name().unwrap().to_str().unwrap().to_string();
        assert!(name.starts_with("quality-B-Qwen3.5-0.8B-smoke-"), "{name}");
        assert!(name.ends_with(".json"));
        assert_eq!(log_path(&p, "server").extension().unwrap(), "log");
    }
}
