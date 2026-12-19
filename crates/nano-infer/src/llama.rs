//! `LlamaServerBackend`: supervises child `llama-server` processes from a pinned build
//! (TD-002, TD-015, ARCHITECTURE §6.7, §9).
//!
//! - **Explicit flags.** Every runtime parameter comes from [`RuntimeLimits`] or this
//!   backend's config; nothing is left to llama-server defaults that matter for memory
//!   or CPU (`--cache-ram`, `-fit off`, `-np`, `-t/-tb`, `-c`, `-b/-ub`, `--no-webui`,
//!   repack, KV type, `-ngl/--device`).
//! - **Isolation.** The server binds 127.0.0.1 on a free port and requires a random
//!   per-instance API key, passed through a 0600 file (never on the command line). The
//!   child gets a cleared environment with a short allowlist, so provider API keys in the
//!   daemon's environment never reach it.
//! - **No orphans.** Children run in their own process group, are killed on unload and
//!   on drop, and — when `setpriv` is available — get `PR_SET_PDEATHSIG=SIGKILL`, so they
//!   die even if the daemon is SIGKILLed. Spawning happens on one long-lived thread
//!   because the parent-death signal is tied to the spawning *thread*.
//! - **Crash supervision.** A monitor task restarts a crashed server (bounded restarts per
//!   window); the error (exit status + stderr tail) is surfaced to callers. The daemon
//!   never dies with its child.
//! - **Cancellation frees the CPU.** Closing the HTTP stream makes llama-server cancel
//!   the slot during decode (measured: ~50–80 ms on a 0.6B model, ~280 ms on 4B), but it
//!   does **not** interrupt prompt processing (measured: CPU busy for 10.4 s after the
//!   disconnect). After a disconnect Nano therefore watches the child's CPU time; if it
//!   is still computing after a short grace period and no other request uses the
//!   instance, the process is killed and restarted in the background (`CancelPolicy`).

use crate::device::{self, DeviceChoice};
use crate::footprint::{self, EstimatorParams};
use crate::genstream::{self, ServerTimings, Wire};
use crate::http::StreamClock;
use crate::proc_stats;
use crate::runtime::{self, RuntimeInfo};
use async_trait::async_trait;
use nano_core::model::Confidence;
use nano_core::{
    BackendCapabilities, CancellationToken, Capability, CompatibilityReport, DevicePreference, Footprint, GenOutput,
    GenRequest, GpuInfo, GpuVendor, InferenceBackend, ModelFormat, ModelHandle, ModelId, ModelSource, ModelSpec,
    NanoError, NanoResult, ReasonDetail, ResourceSnapshot, RuntimeLimits, TokenSink,
};
use serde::Serialize;
use std::collections::{HashMap, VecDeque};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};
use tokio::sync::{Notify, watch};

pub const BACKEND_ID: &str = "llama-server";
const MIB: u64 = 1024 * 1024;
const STDERR_TAIL_LINES: usize = 40;
const KV_TYPES: [&str; 9] = ["f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1"];

/// What to do when a cancelled request leaves llama-server computing.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CancelPolicy {
    /// Lower bound of the grace period (also used during prompt processing, where a
    /// disconnect is not honoured until the whole batch is done).
    pub min_grace: Duration,
    /// Upper bound of the grace period during decode. Chosen so that
    /// grace + kill stays under the 100 ms exit criterion.
    pub max_grace: Duration,
    /// Kill and restart the server when it is still busy after the grace period and no
    /// other request is using the instance.
    pub escalate: bool,
}

impl Default for CancelPolicy {
    fn default() -> Self {
        CancelPolicy { min_grace: Duration::from_millis(20), max_grace: Duration::from_millis(60), escalate: true }
    }
}

/// Backend configuration (not per model: per-model values are in [`RuntimeLimits`]).
#[derive(Debug, Clone)]
pub struct LlamaServerConfig {
    /// A build directory containing `llama-server`, or a runtime directory with builds
    /// below it (the newest usable build is taken).
    pub runtime_dir: PathBuf,
    /// `resources.max_vram_mb`.
    pub max_vram_mb: Option<u64>,
    /// `-b` and `-ub` (logical / physical batch).
    pub batch_size: u32,
    pub ubatch_size: u32,
    pub health_poll: Duration,
    pub monitor_interval: Duration,
    /// Crash restarts allowed per `restart_window` before the instance is marked failed.
    pub max_restarts: u32,
    pub restart_window: Duration,
    pub cancel: CancelPolicy,
    /// Per generation request (`inference.request_timeout_secs`).
    pub request_timeout: Duration,
    /// Use `setpriv --pdeathsig KILL` when available.
    pub parent_death_signal: bool,
    /// Directory for the short-lived API key files; `None` = a private dir under TMPDIR.
    pub state_dir: Option<PathBuf>,
    pub estimator: EstimatorParams,
    /// `[vision] max_side_px`: caps `--image-max-tokens` of instances with a projector.
    pub vision_max_side_px: u32,
}

impl LlamaServerConfig {
    /// Settings from the config: runtime dir, VRAM cap, request timeout and the batch
    /// overrides (`inference.batch_size` / `ubatch_size`; ubatch is capped by batch, as
    /// llama-server does).
    pub fn from_config(cfg: &nano_core::NanoConfig) -> Self {
        let mut c = LlamaServerConfig::new(cfg.runtime_dir());
        c.max_vram_mb = cfg.resources.max_vram_mb;
        c.request_timeout = Duration::from_secs(cfg.inference.request_timeout_secs);
        if let Some(b) = cfg.inference.batch_size {
            c.batch_size = b;
        }
        if let Some(u) = cfg.inference.ubatch_size {
            c.ubatch_size = u;
        }
        c.ubatch_size = c.ubatch_size.min(c.batch_size);
        c.vision_max_side_px = cfg.vision.max_side_px;
        c.estimator.vision_max_side_px = cfg.vision.max_side_px;
        c
    }

    pub fn new(runtime_dir: impl Into<PathBuf>) -> Self {
        LlamaServerConfig {
            runtime_dir: runtime_dir.into(),
            max_vram_mb: None,
            batch_size: 2048,
            ubatch_size: 512,
            health_poll: Duration::from_millis(25),
            monitor_interval: Duration::from_millis(250),
            max_restarts: 3,
            restart_window: Duration::from_secs(300),
            cancel: CancelPolicy::default(),
            request_timeout: Duration::from_secs(300),
            parent_death_signal: true,
            state_dir: None,
            estimator: EstimatorParams::default(),
            vision_max_side_px: nano_core::config::VisionConfig::default().max_side_px,
        }
    }
}

/// Lifecycle phase of one server instance.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case", tag = "phase", content = "detail")]
pub enum InstancePhase {
    Starting,
    Ready,
    /// Being restarted after a crash or a cancel-kill.
    Restarting,
    /// Restart budget exhausted or restart failed; the error is the last crash.
    Failed(String),
    Stopped,
}

/// Counters for diagnostics and tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
pub struct BackendStats {
    pub spawns: u64,
    pub crashes: u64,
    pub restarts: u64,
    pub graceful_cancels: u64,
    pub cancel_kills: u64,
}

/// What happened after the last cancellation on an instance.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct CancelReport {
    /// Tokens had already been streamed (decode) vs. still in prompt processing.
    pub during_decode: bool,
    pub grace_ms: f64,
    /// Time from the disconnect until the child stopped computing: the end of the first
    /// idle sampling window (graceful), or the delivery of `SIGKILL` (after which no
    /// thread of the child runs user code). `NaN` when escalation was skipped.
    pub stopped_after_ms: f64,
    /// Killed only: time from the disconnect until the process had fully exited (threads
    /// gone, address space torn down by the kernel).
    pub exited_after_ms: Option<f64>,
    /// Time from the disconnect until Nano had confirmed the stop (`generate` returns
    /// `Cancelled` right after this).
    pub confirmed_after_ms: f64,
    pub killed: bool,
    /// Escalation was needed but skipped because other requests share the instance.
    pub skipped_shared: bool,
}

#[derive(Debug, Default)]
struct Counters {
    spawns: AtomicU64,
    crashes: AtomicU64,
    restarts: AtomicU64,
    graceful_cancels: AtomicU64,
    cancel_kills: AtomicU64,
}

#[derive(Debug)]
struct ChildProc {
    child: Child,
    pid: u32,
}

#[derive(Debug)]
struct Instance {
    key: String,
    model: ModelId,
    model_path: PathBuf,
    limits: RuntimeLimits,
    device_args: Vec<String>,
    embeddings: bool,
    /// Vision projector (`--mmproj`) and the image token cap; `None` = `--no-mmproj`.
    mmproj: Option<(PathBuf, u32)>,
    api_key: String,
    phase: watch::Sender<InstancePhase>,
    proc: Mutex<Option<ChildProc>>,
    port: AtomicU16,
    active: AtomicU32,
    crash_times: Mutex<VecDeque<Instant>>,
    last_error: Mutex<Option<String>>,
    /// Set before a deliberate kill (unload, cancel) so the monitor does not count a crash.
    expected_exit: AtomicBool,
    stopping: AtomicBool,
    wake: Arc<Notify>,
    stderr_tail: Arc<Mutex<VecDeque<String>>>,
    last_cancel: Mutex<Option<CancelReport>>,
    /// Serializes (re)starts of this instance.
    lifecycle: tokio::sync::Mutex<()>,
}

impl Instance {
    fn pid(&self) -> Option<u32> {
        self.proc.lock().ok()?.as_ref().map(|p| p.pid)
    }

    fn set_phase(&self, p: InstancePhase) {
        self.phase.send_replace(p);
    }

    fn phase(&self) -> InstancePhase {
        self.phase.borrow().clone()
    }

    /// Exit status if the child has exited (reaps it).
    fn try_exit(&self) -> Option<String> {
        let mut guard = self.proc.lock().ok()?;
        let p = guard.as_mut()?;
        match p.child.try_wait() {
            Ok(Some(status)) => Some(status.to_string()),
            Ok(None) => None,
            Err(e) => Some(format!("wait failed: {e}")),
        }
    }

    fn tail(&self) -> String {
        self.stderr_tail
            .lock()
            .map(|t| t.iter().rev().take(8).rev().cloned().collect::<Vec<_>>().join(" | "))
            .unwrap_or_default()
    }

    /// SIGKILL the process group and reap the child. Synchronous; safe in `Drop`.
    fn kill_now(&self) {
        let taken = self.proc.lock().ok().and_then(|mut g| g.take());
        if let Some(mut p) = taken {
            signal_group(p.pid, "KILL");
            let _ = p.child.kill();
            let _ = p.child.wait();
        }
    }
}

impl Drop for Instance {
    fn drop(&mut self) {
        self.stopping.store(true, Ordering::SeqCst);
        self.kill_now();
    }
}

/// Decrements the active-request counter on drop.
struct ActiveGuard<'a>(&'a AtomicU32);

impl<'a> ActiveGuard<'a> {
    fn new(c: &'a AtomicU32) -> Self {
        c.fetch_add(1, Ordering::SeqCst);
        ActiveGuard(c)
    }
}

impl Drop for ActiveGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// State shared with the monitor tasks (outlives the backend handle while they run).
#[derive(Debug)]
struct Shared {
    cfg: LlamaServerConfig,
    runtime: RuntimeInfo,
    /// Built on first use: a daemon that never loads a model does not need the HTTP
    /// client stack (reqwest, hyper, rustls) paged in (idle RSS, docs/phases/PHASE-11.md §5).
    client: OnceLock<reqwest::Client>,
    counters: Counters,
    key_dir: PathBuf,
}

impl Shared {
    fn client(&self) -> NanoResult<&reqwest::Client> {
        if let Some(c) = self.client.get() {
            return Ok(c);
        }
        let c = crate::http::client(true, Duration::from_secs(2))?;
        // Err = another thread built one first; both are equivalent.
        let _ = self.client.set(c);
        Ok(self.client.get().expect("client was just set"))
    }
}

/// Supervisor of child llama-server processes. One per daemon; cheap to share in an `Arc`.
#[derive(Debug)]
pub struct LlamaServerBackend {
    shared: Arc<Shared>,
    instances: Mutex<HashMap<String, Arc<Instance>>>,
    next_id: AtomicU64,
}

impl LlamaServerBackend {
    /// Probe the runtime and build the backend. Fails when no usable build is found.
    pub fn new(cfg: LlamaServerConfig) -> NanoResult<Self> {
        let runtime = if cfg.runtime_dir.join(runtime::SERVER_BIN).is_file() {
            runtime::probe(&cfg.runtime_dir)?
        } else {
            runtime::discover(&cfg.runtime_dir)?
                .into_iter()
                .find(RuntimeInfo::usable)
                .ok_or_else(|| NanoError::NotFound { kind: "runtime", id: cfg.runtime_dir.display().to_string() })?
        };
        if let Some(e) = &runtime.probe_error {
            return Err(NanoError::backend(BACKEND_ID, format!("runtime {} is not usable: {e}", runtime.id)));
        }
        let key_dir = match &cfg.state_dir {
            Some(d) => d.clone(),
            None => std::env::temp_dir().join(format!("jafari-nano-{}", std::process::id())),
        };
        Ok(LlamaServerBackend {
            shared: Arc::new(Shared { cfg, runtime, client: OnceLock::new(), counters: Counters::default(), key_dir }),
            instances: Mutex::new(HashMap::new()),
            next_id: AtomicU64::new(1),
        })
    }

    pub fn runtime(&self) -> &RuntimeInfo {
        &self.shared.runtime
    }

    /// A backend over a runtime description that was not probed (unit tests of reports).
    #[cfg(test)]
    pub(crate) fn unprobed(cfg: LlamaServerConfig, runtime: RuntimeInfo) -> Self {
        LlamaServerBackend {
            shared: Arc::new(Shared {
                cfg,
                runtime,
                client: OnceLock::new(),
                counters: Counters::default(),
                key_dir: std::env::temp_dir(),
            }),
            instances: Mutex::new(HashMap::new()),
            next_id: AtomicU64::new(1),
        }
    }

    pub fn config(&self) -> &LlamaServerConfig {
        &self.shared.cfg
    }

    pub fn stats(&self) -> BackendStats {
        let c = &self.shared.counters;
        BackendStats {
            spawns: c.spawns.load(Ordering::Relaxed),
            crashes: c.crashes.load(Ordering::Relaxed),
            restarts: c.restarts.load(Ordering::Relaxed),
            graceful_cancels: c.graceful_cancels.load(Ordering::Relaxed),
            cancel_kills: c.cancel_kills.load(Ordering::Relaxed),
        }
    }

    fn instance(&self, handle: &ModelHandle) -> NanoResult<Arc<Instance>> {
        if handle.backend != BACKEND_ID {
            return Err(NanoError::InvalidInput(format!("handle belongs to backend `{}`", handle.backend)));
        }
        self.instances
            .lock()
            .map_err(|_| NanoError::Internal("instance map poisoned".into()))?
            .get(&handle.instance)
            .cloned()
            .ok_or_else(|| NanoError::NotFound { kind: "model instance", id: handle.instance.clone() })
    }

    /// PID of the server process of a loaded instance.
    pub fn instance_pid(&self, handle: &ModelHandle) -> Option<u32> {
        self.instance(handle).ok()?.pid()
    }

    pub fn instance_port(&self, handle: &ModelHandle) -> Option<u16> {
        Some(self.instance(handle).ok()?.port.load(Ordering::SeqCst))
    }

    pub fn instance_phase(&self, handle: &ModelHandle) -> Option<InstancePhase> {
        Some(self.instance(handle).ok()?.phase())
    }

    /// Last crash / failure message of the instance, if any.
    pub fn last_error(&self, handle: &ModelHandle) -> Option<String> {
        self.instance(handle).ok()?.last_error.lock().ok()?.clone()
    }

    pub fn last_cancel(&self, handle: &ModelHandle) -> Option<CancelReport> {
        *self.instance(handle).ok()?.last_cancel.lock().ok()?
    }

    /// Like [`InferenceBackend::generate`] but also returns the server's own timings.
    pub async fn generate_detailed(
        &self,
        handle: &ModelHandle,
        req: GenRequest,
        sink: Option<TokenSink>,
        cancel: CancellationToken,
    ) -> NanoResult<(GenOutput, Option<ServerTimings>)> {
        genstream::validate(&req)?;
        let inst = self.instance(handle)?;
        if inst.embeddings {
            return Err(NanoError::Unsupported(format!("instance of `{}` runs in embeddings-only mode", inst.model)));
        }
        wait_ready(&inst, &cancel, self.shared.cfg.request_timeout).await?;
        let port = inst.port.load(Ordering::SeqCst);
        let (wire, path, body) = match &req.prompt {
            Some(_) => (Wire::LlamaCompletion, "/completion", genstream::llama_completion_body(&req)),
            None => {
                (Wire::Chat, "/v1/chat/completions", genstream::chat_body(&req, None, genstream::Dialect::LlamaServer))
            }
        };
        let rb =
            self.shared.client()?.post(format!("http://127.0.0.1:{port}{path}")).bearer_auth(&inst.api_key).json(&body);
        let guard = ActiveGuard::new(&inst.active);
        let streamed = genstream::run(BACKEND_ID, wire, rb, &sink, &cancel, self.shared.cfg.request_timeout).await;
        drop(guard);
        let streamed = match streamed {
            Ok(s) => s,
            Err(e) => return Err(self.explain(&inst, e)),
        };
        if streamed.stopped.is_some() {
            let others = inst.active.load(Ordering::SeqCst);
            ensure_stopped(&self.shared, &inst, &streamed.clock, others).await;
            return Err(NanoError::Cancelled);
        }
        let timings = streamed.timings;
        Ok((streamed.into_output(), timings))
    }

    /// Add crash context to a transport error.
    fn explain(&self, inst: &Instance, e: NanoError) -> NanoError {
        match e {
            NanoError::Backend { backend, message } => {
                let exit = inst.try_exit();
                let last = inst.last_error.lock().ok().and_then(|g| g.clone());
                let mut m = message;
                if let Some(status) = exit {
                    m.push_str(&format!("; llama-server exited ({status}); stderr: {}", inst.tail()));
                } else if let Some(l) = last {
                    m.push_str(&format!("; last runtime error: {l}"));
                }
                NanoError::Backend { backend, message: m }
            }
            other => other,
        }
    }

    /// Device selection for a load: explicit limits win; `Auto` with no layer count
    /// consults the devices the runtime enumerated.
    fn choose_device(
        &self,
        spec: &ModelSpec,
        limits: &RuntimeLimits,
        res: Option<&ResourceSnapshot>,
    ) -> NanoResult<DeviceChoice> {
        let fp = footprint::estimate(spec, limits, 0, &self.shared.cfg.estimator);
        let apis = self.shared.runtime.usable_gpu_apis();
        let fallback;
        let res = match res {
            Some(r) => r,
            None => {
                fallback = ResourceSnapshot { gpus: runtime_gpus(&self.shared.runtime), ..Default::default() };
                &fallback
            }
        };
        device::select(limits.device, limits.gpu_layers, &apis, res, self.shared.cfg.max_vram_mb, spec, &fp)
    }

    fn device_args(&self, choice: &DeviceChoice) -> NanoResult<Vec<String>> {
        if choice.gpu_layers == 0 {
            return Ok(vec!["-ngl".into(), "0".into(), "--device".into(), "none".into()]);
        }
        let (index, api) = choice.gpu.ok_or_else(|| NanoError::Internal("GPU choice without device".into()))?;
        let name = self
            .shared
            .runtime
            .devices
            .iter()
            .filter(|d| d.api == Some(api))
            .nth(index as usize)
            .map(|d| d.name.clone())
            .ok_or_else(|| NanoError::Unsupported(format!("runtime has no device for GPU {index} ({api:?})")))?;
        Ok(vec!["-ngl".into(), choice.gpu_layers.to_string(), "--device".into(), name])
    }
}

impl Drop for LlamaServerBackend {
    fn drop(&mut self) {
        if let Ok(mut map) = self.instances.lock() {
            for (_, inst) in map.drain() {
                inst.stopping.store(true, Ordering::SeqCst);
                inst.expected_exit.store(true, Ordering::SeqCst);
                inst.wake.notify_one();
                inst.kill_now();
            }
        }
        let _ = std::fs::remove_dir(&self.shared.key_dir);
    }
}

/// GPUs as seen by the runtime itself (used when no resource snapshot is at hand).
fn runtime_gpus(rt: &RuntimeInfo) -> Vec<GpuInfo> {
    let mut per_api: HashMap<String, u32> = HashMap::new();
    rt.devices
        .iter()
        .filter_map(|d| {
            let api = d.api?;
            let idx = per_api.entry(format!("{api:?}")).or_insert(0);
            let g = GpuInfo {
                index: *idx,
                vendor: GpuVendor::Other,
                name: d.description.clone(),
                vram_total_bytes: d.memory_total_bytes,
                vram_free_bytes: d.memory_free_bytes,
                apis: vec![api],
            };
            *idx += 1;
            Some(g)
        })
        .collect()
}

/// `compat.insufficient_ram`: the estimate does not fit into the RAM available now.
pub(crate) fn insufficient_ram(required: u64, available: u64) -> ReasonDetail {
    let (need, have) = (required / MIB, available / MIB);
    ReasonDetail::new("compat.insufficient_ram", format!("insufficient RAM: needs ~{need} MiB, {have} MiB available"))
        .with("needed_mib", need)
        .with("available_mib", have)
}

fn validate_limits(limits: &RuntimeLimits) -> NanoResult<()> {
    if limits.threads == 0 || limits.threads_batch == 0 {
        return Err(NanoError::InvalidInput("threads must be > 0".into()));
    }
    if limits.context_tokens < 64 {
        return Err(NanoError::InvalidInput("context_tokens must be >= 64".into()));
    }
    if limits.parallel_slots == 0 {
        return Err(NanoError::InvalidInput("parallel_slots must be > 0".into()));
    }
    if let Some(t) = &limits.kv_cache_type
        && !KV_TYPES.contains(&t.as_str())
    {
        return Err(NanoError::InvalidInput(format!("unsupported KV cache type `{t}`")));
    }
    Ok(())
}

/// Command-line arguments for one start (port and key file change per start).
fn server_args(cfg: &LlamaServerConfig, inst: &Instance, port: u16, key_file: &Path) -> Vec<String> {
    let l = &inst.limits;
    let mut a: Vec<String> = vec![
        "-m".into(),
        inst.model_path.display().to_string(),
        "-t".into(),
        l.threads.to_string(),
        "-tb".into(),
        l.threads_batch.to_string(),
        "-c".into(),
        l.context_tokens.to_string(),
        "-np".into(),
        l.parallel_slots.to_string(),
        "--cache-ram".into(),
        l.cache_ram_mb.to_string(),
        "-fit".into(),
        "off".into(),
        "-b".into(),
        cfg.batch_size.to_string(),
        "-ub".into(),
        cfg.ubatch_size.to_string(),
        "-fa".into(),
        "auto".into(),
        "--no-webui".into(),
        "--host".into(),
        "127.0.0.1".into(),
        "--port".into(),
        port.to_string(),
        "--api-key-file".into(),
        key_file.display().to_string(),
        "--threads-http".into(),
        (l.parallel_slots + 3).max(4).to_string(),
        "--log-colors".into(),
        "off".into(),
    ];
    a.extend(inst.device_args.iter().cloned());
    a.push(if l.no_repack { "--no-repack".into() } else { "--repack".into() });
    let kv = l.kv_cache_type.clone().unwrap_or_else(|| "f16".into());
    a.extend(["-ctk".into(), kv.clone(), "-ctv".into(), kv]);
    if inst.embeddings {
        a.push("--embeddings".into());
    }
    match &inst.mmproj {
        Some((path, max_tokens)) => a.extend([
            "--mmproj".into(),
            path.display().to_string(),
            // CPU like the model (the device args decide for the model only).
            "--no-mmproj-offload".into(),
            "--image-max-tokens".into(),
            max_tokens.to_string(),
        ]),
        // Explicit: never fetch or auto-load a projector.
        None => a.push("--no-mmproj".into()),
    }
    a
}

/// Image tokens a `max_side`-pixel image can take with `pixels_per_token` pixels per token
/// side (Qwen-VL: 16-px patches merged 2×2 → 32), one row/column of margin for rounding.
pub fn image_token_cap(max_side: u32, pixels_per_token: u32) -> u32 {
    let per_side = max_side.div_ceil(pixels_per_token.max(1)) + 1;
    per_side.saturating_mul(per_side)
}

/// Environment passed to runtime children: a short allowlist, nothing else (no API keys,
/// no `LLAMA_ARG_*` overrides of our explicit flags).
pub fn child_env_allowlist() -> Vec<(String, String)> {
    const KEEP: [&str; 10] = [
        "PATH",
        "HOME",
        "LANG",
        "LC_ALL",
        "TMPDIR",
        "LD_LIBRARY_PATH",
        "CUDA_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "GGML_VK_VISIBLE_DEVICES",
    ];
    KEEP.iter().filter_map(|k| std::env::var(k).ok().map(|v| (k.to_string(), v))).collect()
}

/// Whether `setpriv --pdeathsig` is available (util-linux), so children get
/// `--pdeathsig KILL`.
pub fn setpriv_available() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        cfg!(target_os = "linux")
            && Command::new("setpriv")
                .arg("--help")
                .stdin(Stdio::null())
                .stderr(Stdio::null())
                .output()
                .map(|o| String::from_utf8_lossy(&o.stdout).contains("--pdeathsig"))
                .unwrap_or(false)
    })
}

type SpawnRequest = (Command, tokio::sync::oneshot::Sender<std::io::Result<Child>>);

/// Spawn on a dedicated thread that lives as long as the process: `PR_SET_PDEATHSIG`
/// fires when the *spawning thread* exits, so spawning from tokio worker or blocking
/// threads could kill the child early.
async fn spawn_on_keeper(cmd: Command) -> NanoResult<Child> {
    static TX: OnceLock<std::sync::mpsc::Sender<SpawnRequest>> = OnceLock::new();
    let tx = TX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<SpawnRequest>();
        let _ = std::thread::Builder::new().name("nano-infer-spawner".into()).spawn(move || {
            for (mut cmd, reply) in rx {
                let _ = reply.send(cmd.spawn());
            }
        });
        tx
    });
    let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
    tx.send((cmd, reply_tx)).map_err(|_| NanoError::Internal("spawner thread is gone".into()))?;
    reply_rx.await.map_err(|_| NanoError::Internal("spawner thread dropped the request".into()))?.map_err(NanoError::Io)
}

/// Send a signal to a whole process group via `kill(1)` (no `unsafe` libc call).
fn signal_group(pgid: u32, sig: &str) {
    if cfg!(unix) {
        let _ = Command::new("kill")
            .args([format!("-{sig}"), "--".into(), format!("-{pgid}")])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
}

fn free_port() -> NanoResult<u16> {
    let l = std::net::TcpListener::bind(("127.0.0.1", 0))?;
    Ok(l.local_addr()?.port())
}

fn random_key() -> String {
    format!("{}{}", uuid::Uuid::new_v4().simple(), uuid::Uuid::new_v4().simple())
}

fn write_key_file(dir: &Path, name: &str, key: &str) -> NanoResult<PathBuf> {
    let mut builder = std::fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(dir)?;
    let safe: String = name.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
    let path = dir.join(format!("{safe}.key"));
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut f = opts.open(&path)?;
    f.write_all(key.as_bytes())?;
    f.write_all(b"\n")?;
    Ok(path)
}

fn spawn_stderr_reader(stderr: std::process::ChildStderr, tail: Arc<Mutex<VecDeque<String>>>, key: String) {
    let _ = std::thread::Builder::new().name("nano-infer-stderr".into()).spawn(move || {
        let reader = BufReader::new(stderr);
        for line in reader.split(b'\n') {
            let Ok(line) = line else { break };
            let text: String = String::from_utf8_lossy(&line).chars().take(400).collect();
            tracing::debug!(target: "nano_infer::llama_server", instance = %key, "{text}");
            if let Ok(mut t) = tail.lock() {
                if t.len() >= STDERR_TAIL_LINES {
                    t.pop_front();
                }
                t.push_back(text);
            }
        }
    });
}

/// Start (or restart) the server process of `inst` and wait until `/health` is OK.
async fn start_process(shared: &Shared, inst: &Instance, cancel: &CancellationToken) -> NanoResult<()> {
    let timeout = Duration::from_millis(inst.limits.load_timeout_ms.max(1000));
    let mut last_err = None;
    for attempt in 0..3 {
        let port = free_port()?;
        let key_file = write_key_file(&shared.key_dir, &inst.key, &inst.api_key)?;
        let args = server_args(&shared.cfg, inst, port, &key_file);
        let mut cmd = if shared.cfg.parent_death_signal && setpriv_available() {
            let mut c = Command::new("setpriv");
            c.args(["--pdeathsig", "KILL", "--"]).arg(&shared.runtime.server);
            c
        } else {
            Command::new(&shared.runtime.server)
        };
        cmd.args(&args)
            .current_dir(&shared.runtime.dir)
            .env_clear()
            .envs(child_env_allowlist())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }
        if let Ok(mut t) = inst.stderr_tail.lock() {
            t.clear();
        }
        let mut child = match spawn_on_keeper(cmd).await {
            Ok(c) => c,
            Err(e) => {
                let _ = std::fs::remove_file(&key_file);
                return Err(NanoError::backend(BACKEND_ID, format!("cannot start llama-server: {e}")));
            }
        };
        shared.counters.spawns.fetch_add(1, Ordering::Relaxed);
        let pid = child.id();
        if let Some(stderr) = child.stderr.take() {
            spawn_stderr_reader(stderr, inst.stderr_tail.clone(), inst.key.clone());
        }
        if let Ok(mut g) = inst.proc.lock() {
            *g = Some(ChildProc { child, pid });
        }
        inst.port.store(port, Ordering::SeqCst);
        tracing::info!(model = %inst.model, pid, port, "llama-server started");
        let res = wait_healthy(shared, inst, port, timeout, cancel).await;
        let _ = std::fs::remove_file(&key_file);
        match res {
            Ok(()) => {
                inst.expected_exit.store(false, Ordering::SeqCst);
                return Ok(());
            }
            Err(e) => {
                inst.expected_exit.store(true, Ordering::SeqCst);
                inst.kill_now();
                let tail = inst.tail().to_ascii_lowercase();
                let port_clash = tail.contains("bind") || tail.contains("address already in use");
                if port_clash && attempt < 2 && !matches!(e, NanoError::Cancelled) {
                    last_err = Some(e);
                    continue;
                }
                return Err(e);
            }
        }
    }
    Err(last_err.unwrap_or_else(|| NanoError::backend(BACKEND_ID, "could not start llama-server")))
}

async fn wait_healthy(
    shared: &Shared,
    inst: &Instance,
    port: u16,
    timeout: Duration,
    cancel: &CancellationToken,
) -> NanoResult<()> {
    let deadline = Instant::now() + timeout;
    let url = format!("http://127.0.0.1:{port}/health");
    loop {
        if cancel.is_cancelled() {
            return Err(NanoError::Cancelled);
        }
        if let Some(status) = inst.try_exit() {
            return Err(NanoError::backend(
                BACKEND_ID,
                format!("llama-server exited during load ({status}); stderr: {}", inst.tail()),
            ));
        }
        let probe = shared.client()?.get(&url).timeout(Duration::from_secs(1)).send();
        let ok = tokio::select! {
            _ = cancel.cancelled() => return Err(NanoError::Cancelled),
            r = probe => matches!(r, Ok(resp) if resp.status().is_success()),
        };
        if ok {
            return Ok(());
        }
        if Instant::now() >= deadline {
            return Err(NanoError::Timeout(timeout.as_millis() as u64));
        }
        tokio::select! {
            _ = cancel.cancelled() => return Err(NanoError::Cancelled),
            _ = tokio::time::sleep(shared.cfg.health_poll) => {}
        }
    }
}

/// Wait until the instance is ready (it may be restarting after a crash or a cancel-kill).
async fn wait_ready(inst: &Instance, cancel: &CancellationToken, timeout: Duration) -> NanoResult<()> {
    let mut rx = inst.phase.subscribe();
    let deadline = Instant::now() + timeout.max(Duration::from_millis(inst.limits.load_timeout_ms));
    loop {
        let phase = rx.borrow_and_update().clone();
        match phase {
            InstancePhase::Ready => return Ok(()),
            InstancePhase::Failed(m) => return Err(NanoError::backend(BACKEND_ID, format!("instance failed: {m}"))),
            InstancePhase::Stopped => return Err(NanoError::NotReady(format!("`{}` was unloaded", inst.model))),
            InstancePhase::Starting | InstancePhase::Restarting => {}
        }
        tokio::select! {
            _ = cancel.cancelled() => return Err(NanoError::Cancelled),
            _ = tokio::time::sleep_until(deadline.into()) => {
                return Err(NanoError::NotReady(format!("`{}` is still restarting", inst.model)));
            }
            r = rx.changed() => if r.is_err() { return Err(NanoError::NotReady("instance gone".into())) },
        }
    }
}

/// After a cancelled request: verify the server stopped computing; escalate if not.
async fn ensure_stopped(shared: &Shared, inst: &Instance, clock: &StreamClock, others: u32) {
    /// Sampling period of the child's CPU time.
    const SAMPLE: Duration = Duration::from_millis(5);
    /// Consecutive idle windows that confirm the stop.
    const IDLE_WINDOWS: u32 = 2;
    /// Upper bound for the exit of a killed child (teardown of its address space).
    const EXIT_WAIT: Duration = Duration::from_millis(500);

    let disconnect = Instant::now();
    let policy = &shared.cfg.cancel;
    let during_decode = clock.first_token.is_some();
    let grace = match clock.inter_token() {
        // llama-server notices the closed socket on the 2nd write after it: ~2 tokens.
        Some(it) if during_decode => (it * 5 / 2 + Duration::from_millis(15)).clamp(policy.min_grace, policy.max_grace),
        _ if during_decode => policy.max_grace,
        // Prompt processing is not interrupted by a disconnect.
        _ => policy.min_grace,
    };
    let ms = |d: Duration| d.as_secs_f64() * 1000.0;
    let mut report = CancelReport {
        during_decode,
        grace_ms: ms(grace),
        stopped_after_ms: 0.0,
        exited_after_ms: None,
        confirmed_after_ms: 0.0,
        killed: false,
        skipped_shared: false,
    };
    let Some(pid) = inst.pid() else { return };
    if !proc_stats::supported() {
        return;
    }
    // Idle = the child's threads used less than 20 % of one core during a window.
    let mut prev = (Instant::now(), proc_stats::cpu_ns(pid));
    let mut idle_windows = 0;
    let mut first_idle_end = None;
    let mut idle = false;
    while disconnect.elapsed() < grace {
        tokio::time::sleep(SAMPLE).await;
        let now = Instant::now();
        let Some(cur) = proc_stats::cpu_ns(pid) else {
            idle = true; // process gone
            first_idle_end.get_or_insert(now);
            break;
        };
        let window_ns = now.duration_since(prev.0).as_nanos() as u64;
        let used = cur.saturating_sub(prev.1.unwrap_or(cur));
        prev = (now, Some(cur));
        if used.saturating_mul(5) < window_ns {
            idle_windows += 1;
            first_idle_end.get_or_insert(now);
        } else {
            idle_windows = 0;
            first_idle_end = None;
        }
        if idle_windows >= IDLE_WINDOWS {
            idle = true;
            break;
        }
    }
    if idle {
        shared.counters.graceful_cancels.fetch_add(1, Ordering::Relaxed);
        report.stopped_after_ms = first_idle_end.map_or(0.0, |t| ms(t.duration_since(disconnect)));
    } else if others > 0 || !policy.escalate {
        report.skipped_shared = others > 0;
        report.stopped_after_ms = f64::NAN;
        tracing::warn!(model = %inst.model, others, "cancelled request still computing; not killing a shared instance");
    } else {
        inst.expected_exit.store(true, Ordering::SeqCst);
        inst.set_phase(InstancePhase::Restarting);
        if let Ok(mut g) = inst.proc.lock()
            && let Some(p) = g.as_mut()
        {
            let _ = p.child.kill();
        }
        let kill_at = Instant::now();
        report.killed = true;
        report.stopped_after_ms = ms(kill_at.duration_since(disconnect));
        shared.counters.cancel_kills.fetch_add(1, Ordering::Relaxed);
        // Wait until the process has really exited (threads gone, memory unmapped), so
        // the return of `generate` means "CPU and RAM are free".
        while !proc_stats::has_stopped(pid) && kill_at.elapsed() < EXIT_WAIT {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        report.exited_after_ms = Some(ms(disconnect.elapsed()));
        inst.wake.notify_one();
        tracing::info!(model = %inst.model, "llama-server killed to stop a cancelled computation; restarting");
    }
    report.confirmed_after_ms = ms(disconnect.elapsed());
    if let Ok(mut g) = inst.last_cancel.lock() {
        *g = Some(report);
    }
}

/// Per-instance supervisor: restarts after crashes (bounded) and after cancel-kills.
async fn monitor(shared: Arc<Shared>, weak: Weak<Instance>, wake: Arc<Notify>) {
    loop {
        tokio::select! {
            _ = tokio::time::sleep(shared.cfg.monitor_interval) => {}
            _ = wake.notified() => {}
        }
        let Some(inst) = weak.upgrade() else { return };
        if inst.stopping.load(Ordering::SeqCst) {
            return;
        }
        if matches!(inst.phase(), InstancePhase::Failed(_)) {
            continue;
        }
        let Some(status) = inst.try_exit() else { continue };
        let _lifecycle = inst.lifecycle.lock().await;
        if inst.stopping.load(Ordering::SeqCst) {
            return;
        }
        let expected = inst.expected_exit.swap(false, Ordering::SeqCst);
        if !expected {
            shared.counters.crashes.fetch_add(1, Ordering::Relaxed);
            let msg = format!("llama-server for `{}` crashed ({status}); stderr: {}", inst.model, inst.tail());
            tracing::error!("{msg}");
            if let Ok(mut g) = inst.last_error.lock() {
                *g = Some(msg.clone());
            }
            let allowed = {
                let mut times = inst.crash_times.lock().unwrap_or_else(|p| p.into_inner());
                let now = Instant::now();
                while times.front().is_some_and(|t| now.duration_since(*t) > shared.cfg.restart_window) {
                    times.pop_front();
                }
                times.push_back(now);
                times.len() as u32 <= shared.cfg.max_restarts
            };
            if !allowed {
                inst.set_phase(InstancePhase::Failed(msg));
                if let Ok(mut g) = inst.proc.lock() {
                    g.take();
                }
                continue;
            }
            // Short backoff before restarting a crashed runtime.
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
        inst.set_phase(InstancePhase::Restarting);
        if let Ok(mut g) = inst.proc.lock() {
            g.take();
        }
        shared.counters.restarts.fetch_add(1, Ordering::Relaxed);
        match start_process(&shared, &inst, &CancellationToken::new()).await {
            Ok(()) => inst.set_phase(InstancePhase::Ready),
            Err(e) => {
                let msg = format!("restart failed: {e}");
                tracing::error!(model = %inst.model, "{msg}");
                if let Ok(mut g) = inst.last_error.lock() {
                    *g = Some(msg.clone());
                }
                inst.set_phase(InstancePhase::Failed(msg));
            }
        }
    }
}

#[async_trait]
impl InferenceBackend for LlamaServerBackend {
    fn id(&self) -> &str {
        BACKEND_ID
    }

    fn capabilities(&self) -> BackendCapabilities {
        let gpu_apis = self.shared.runtime.usable_gpu_apis();
        let mut capabilities = vec![
            Capability::Chat,
            Capability::Completion,
            Capability::Embeddings,
            Capability::Tokenize,
            Capability::Streaming,
            Capability::Grammar,
            // For models with a linked projector (`--mmproj`).
            Capability::Vision,
        ];
        if !gpu_apis.is_empty() {
            capabilities.push(Capability::GpuOffload);
        }
        BackendCapabilities {
            capabilities,
            formats: vec![ModelFormat::Gguf],
            gpu_apis,
            local: true,
            runtime_version: Some(self.shared.runtime.label()),
        }
    }

    fn footprint(&self, spec: &ModelSpec, limits: &RuntimeLimits) -> Footprint {
        let layers = match limits.device {
            DevicePreference::Cpu => 0,
            _ => limits.gpu_layers.unwrap_or(0),
        };
        footprint::estimate(spec, limits, layers, &self.shared.cfg.estimator)
    }

    fn compatibility(&self, spec: &ModelSpec, limits: &RuntimeLimits, res: &ResourceSnapshot) -> CompatibilityReport {
        let mut blockers: Vec<ReasonDetail> = Vec::new();
        let mut warnings: Vec<ReasonDetail> = Vec::new();
        if spec.format != ModelFormat::Gguf {
            let format = format!("{:?}", spec.format);
            blockers.push(
                ReasonDetail::new(
                    "compat.format_unsupported",
                    format!("format {format} is not supported by llama-server (GGUF only)"),
                )
                .with("format", format),
            );
        }
        match &spec.source {
            ModelSource::Local { path } if !path.is_file() => blockers.push(
                ReasonDetail::new("compat.file_missing", format!("file {} is missing", path.display()))
                    .with("path", path.display()),
            ),
            ModelSource::Local { .. } => {}
            ModelSource::Endpoint { .. } => blockers.push(ReasonDetail::new(
                "compat.endpoint_needs_provider",
                "endpoint models are served by a provider backend",
            )),
        }
        if let Err(e) = validate_limits(limits) {
            blockers.push(ReasonDetail::from_error(&e));
        }
        if spec.architecture.is_none() {
            warnings.push(ReasonDetail::new(
                "compat.architecture_unknown",
                "architecture unknown (no GGUF metadata); runtime support not checked",
            ));
        }
        if let Some(train) = spec.context_length
            && limits.context_tokens > train
        {
            warnings.push(
                ReasonDetail::new(
                    "compat.context_exceeds_trained",
                    format!("context {} exceeds the trained context {train}", limits.context_tokens),
                )
                .with("context", limits.context_tokens)
                .with("trained", train),
            );
        }
        if res.physical_cores > 0 && limits.threads > res.physical_cores {
            warnings.push(
                ReasonDetail::new(
                    "compat.threads_exceed_cores",
                    format!(
                        "{} threads > {} physical cores (TD-014: slower on SMT siblings)",
                        limits.threads, res.physical_cores
                    ),
                )
                .with("threads", limits.threads)
                .with("cores", res.physical_cores),
            );
        }
        if limits.ram_limit_bytes.is_some() {
            warnings.push(ReasonDetail::new(
                "compat.ram_limit_not_enforced",
                "ram_limit_bytes is not enforced by this backend (use a cgroup/container limit)",
            ));
        }
        if let Some(l) = &spec.license
            && l.requires_acceptance
        {
            warnings.push(
                ReasonDetail::new(
                    "compat.license_needs_acceptance",
                    format!("license `{}` requires explicit acceptance (TD-004)", l.name),
                )
                .with("license", &l.name),
            );
        }
        if !spec.capabilities.is_empty() && !spec.has(Capability::Tokenize) {
            warnings.push(ReasonDetail::new("compat.no_tokenizer", "model metadata has no tokenizer"));
        }
        let (choice, cpu_fp) = match self.choose_device(spec, limits, Some(res)) {
            Ok(c) => {
                let fp = footprint::estimate(spec, limits, c.gpu_layers, &self.shared.cfg.estimator);
                (Some(c), fp)
            }
            Err(e) => {
                blockers.push(ReasonDetail::from_error(&e));
                (None, footprint::estimate(spec, limits, 0, &self.shared.cfg.estimator))
            }
        };
        if let Some(c) = &choice {
            warnings.extend(c.notes.iter().cloned());
        }
        let required_ram = cpu_fp.ram_bytes();
        if res.ram_available_bytes > 0 {
            if required_ram > res.ram_available_bytes {
                blockers.push(insufficient_ram(required_ram, res.ram_available_bytes));
            } else if required_ram > res.ram_available_bytes / 10 * 8 {
                warnings.push(ReasonDetail::new(
                    "compat.ram_over_80_percent",
                    "model would use more than 80% of available RAM",
                ));
            }
        }
        if cpu_fp.confidence == Some(Confidence::Estimated) {
            warnings.push(ReasonDetail::new(
                "compat.memory_estimated",
                "memory is an estimate from metadata; refined after the first load",
            ));
        }
        let mut rec = limits.clone();
        if let Some(train) = spec.context_length {
            rec.context_tokens = rec.context_tokens.min(train);
        }
        if res.physical_cores > 0 {
            rec.threads = res.default_threads();
            rec.threads_batch = rec.threads;
        }
        if let Some(c) = &choice {
            rec.gpu_layers = Some(c.gpu_layers);
        }
        let available_vram = choice.as_ref().map_or(0, |c| c.vram_budget_bytes);
        CompatibilityReport {
            model: spec.id.clone(),
            compatible: blockers.is_empty(),
            backend: Some(BACKEND_ID.into()),
            runtime: Some(self.shared.runtime.label()),
            device: choice.as_ref().map_or_else(|| "none".into(), |c| c.device.clone()),
            required_ram_bytes: required_ram,
            available_ram_bytes: res.ram_available_bytes,
            required_vram_bytes: cpu_fp.vram_bytes,
            available_vram_bytes: available_vram,
            footprint: cpu_fp,
            blockers: ReasonDetail::messages(&blockers),
            warnings: ReasonDetail::messages(&warnings),
            recommended: Some(rec),
            blocker_details: blockers,
            warning_details: warnings,
            runtime_plan: None,
        }
    }

    async fn load(
        &self,
        spec: &ModelSpec,
        limits: &RuntimeLimits,
        cancel: CancellationToken,
    ) -> NanoResult<ModelHandle> {
        if cancel.is_cancelled() {
            return Err(NanoError::Cancelled);
        }
        if spec.format != ModelFormat::Gguf {
            return Err(NanoError::Unsupported(format!("llama-server cannot run {:?} models", spec.format)));
        }
        let ModelSource::Local { path } = &spec.source else {
            return Err(NanoError::Unsupported("llama-server runs local GGUF files only".into()));
        };
        if !path.is_file() {
            return Err(NanoError::NotFound { kind: "model file", id: path.display().to_string() });
        }
        validate_limits(limits)?;
        let choice = self.choose_device(spec, limits, None)?;
        let device_args = self.device_args(&choice)?;
        let embeddings =
            spec.has(Capability::Embeddings) && !spec.has(Capability::Chat) && !spec.has(Capability::Completion);
        // Only a projector the Model Manager verified and left switched on.
        let mmproj = spec.projector.as_ref().filter(|_| spec.vision_ready()).map(|p| {
            // Unknown geometry: 14-px tokens (the smallest common patch) over-count, never under.
            (p.path.clone(), image_token_cap(self.shared.cfg.vision_max_side_px, p.pixels_per_token.unwrap_or(14)))
        });
        if let Some((p, _)) = &mmproj
            && !p.is_file()
        {
            return Err(NanoError::NotFound { kind: "vision projector", id: p.display().to_string() });
        }
        let n = self.next_id.fetch_add(1, Ordering::Relaxed);
        let key = format!("{}#{n}", spec.id);
        let mut resolved = limits.clone();
        resolved.gpu_layers = Some(choice.gpu_layers);
        let (phase, _) = watch::channel(InstancePhase::Starting);
        let inst = Arc::new(Instance {
            key: key.clone(),
            model: spec.id.clone(),
            model_path: path.clone(),
            limits: resolved.clone(),
            device_args,
            embeddings,
            mmproj,
            api_key: random_key(),
            phase,
            proc: Mutex::new(None),
            port: AtomicU16::new(0),
            active: AtomicU32::new(0),
            crash_times: Mutex::new(VecDeque::new()),
            last_error: Mutex::new(None),
            expected_exit: AtomicBool::new(false),
            stopping: AtomicBool::new(false),
            wake: Arc::new(Notify::new()),
            stderr_tail: Arc::new(Mutex::new(VecDeque::new())),
            last_cancel: Mutex::new(None),
            lifecycle: tokio::sync::Mutex::new(()),
        });
        {
            let _l = inst.lifecycle.lock().await;
            start_process(&self.shared, &inst, &cancel).await?;
            inst.set_phase(InstancePhase::Ready);
        }
        self.instances
            .lock()
            .map_err(|_| NanoError::Internal("instance map poisoned".into()))?
            .insert(key.clone(), inst.clone());
        tokio::spawn(monitor(self.shared.clone(), Arc::downgrade(&inst), inst.wake.clone()));
        Ok(ModelHandle { model: spec.id.clone(), backend: BACKEND_ID.into(), instance: key, limits: resolved })
    }

    async fn unload(&self, handle: &ModelHandle) -> NanoResult<()> {
        let inst = self
            .instances
            .lock()
            .map_err(|_| NanoError::Internal("instance map poisoned".into()))?
            .remove(&handle.instance)
            .ok_or_else(|| NanoError::NotFound { kind: "model instance", id: handle.instance.clone() })?;
        inst.stopping.store(true, Ordering::SeqCst);
        inst.expected_exit.store(true, Ordering::SeqCst);
        inst.set_phase(InstancePhase::Stopped);
        inst.wake.notify_one();
        let _l = inst.lifecycle.lock().await;
        // Graceful first (SIGTERM), then SIGKILL after a short wait.
        if let Some(pid) = inst.pid() {
            signal_group(pid, "TERM");
            let deadline = Instant::now() + Duration::from_millis(1500);
            while Instant::now() < deadline && inst.try_exit().is_none() {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        }
        inst.kill_now();
        tracing::info!(model = %inst.model, "llama-server stopped");
        Ok(())
    }

    async fn generate(
        &self,
        handle: &ModelHandle,
        req: GenRequest,
        sink: Option<TokenSink>,
        cancel: CancellationToken,
    ) -> NanoResult<GenOutput> {
        self.generate_detailed(handle, req, sink, cancel).await.map(|(o, _)| o)
    }

    async fn tokenize(&self, handle: &ModelHandle, text: &str) -> NanoResult<Vec<u32>> {
        let inst = self.instance(handle)?;
        wait_ready(&inst, &CancellationToken::new(), self.shared.cfg.request_timeout).await?;
        let port = inst.port.load(Ordering::SeqCst);
        let resp = self
            .shared
            .client()?
            .post(format!("http://127.0.0.1:{port}/tokenize"))
            .bearer_auth(&inst.api_key)
            .json(&serde_json::json!({"content": text, "add_special": false}))
            .timeout(Duration::from_secs(30))
            .send()
            .await
            .map_err(|e| self.explain(&inst, NanoError::backend(BACKEND_ID, format!("tokenize failed: {e}"))))?;
        let resp = crate::http::error_for_status(BACKEND_ID, resp).await?;
        let v: serde_json::Value =
            resp.json().await.map_err(|e| NanoError::backend(BACKEND_ID, format!("bad tokenize response: {e}")))?;
        v.get("tokens")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| NanoError::backend(BACKEND_ID, "tokenize response without `tokens`"))?
            .iter()
            .map(|t| {
                t.as_u64()
                    .or_else(|| t.get("id").and_then(serde_json::Value::as_u64))
                    .and_then(|x| u32::try_from(x).ok())
                    .ok_or_else(|| NanoError::backend(BACKEND_ID, "non-integer token id"))
            })
            .collect()
    }

    async fn embed(&self, handle: &ModelHandle, texts: &[String]) -> NanoResult<Vec<Vec<f32>>> {
        let inst = self.instance(handle)?;
        if !inst.embeddings {
            return Err(NanoError::Unsupported(format!(
                "`{}` was not loaded as an embedding model (capability not detected in its metadata)",
                inst.model
            )));
        }
        wait_ready(&inst, &CancellationToken::new(), self.shared.cfg.request_timeout).await?;
        let port = inst.port.load(Ordering::SeqCst);
        let resp = self
            .shared
            .client()?
            .post(format!("http://127.0.0.1:{port}/v1/embeddings"))
            .bearer_auth(&inst.api_key)
            .json(&serde_json::json!({"input": texts}))
            .timeout(self.shared.cfg.request_timeout)
            .send()
            .await
            .map_err(|e| self.explain(&inst, NanoError::backend(BACKEND_ID, format!("embeddings failed: {e}"))))?;
        let resp = crate::http::error_for_status(BACKEND_ID, resp).await?;
        crate::openai::parse_embeddings(BACKEND_ID, resp.json().await.ok(), texts.len())
    }

    async fn health(&self, handle: &ModelHandle) -> NanoResult<()> {
        let inst = self.instance(handle)?;
        match inst.phase() {
            InstancePhase::Ready => {}
            InstancePhase::Failed(m) => return Err(NanoError::backend(BACKEND_ID, m)),
            other => return Err(NanoError::NotReady(format!("instance is {other:?}"))),
        }
        if let Some(status) = inst.try_exit() {
            return Err(NanoError::backend(BACKEND_ID, format!("llama-server exited ({status})")));
        }
        let port = inst.port.load(Ordering::SeqCst);
        let resp = self
            .shared
            .client()?
            .get(format!("http://127.0.0.1:{port}/health"))
            .timeout(Duration::from_secs(2))
            .send()
            .await
            .map_err(|e| NanoError::backend(BACKEND_ID, format!("health check failed: {e}")))?;
        crate::http::error_for_status(BACKEND_ID, resp).await.map(|_| ())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inst(limits: RuntimeLimits) -> Instance {
        let (phase, _) = watch::channel(InstancePhase::Starting);
        Instance {
            key: "m#1".into(),
            model: ModelId::new("m"),
            model_path: "/models/m.gguf".into(),
            limits,
            device_args: vec!["-ngl".into(), "0".into(), "--device".into(), "none".into()],
            embeddings: false,
            mmproj: None,
            api_key: "k".into(),
            phase,
            proc: Mutex::new(None),
            port: AtomicU16::new(0),
            active: AtomicU32::new(0),
            crash_times: Mutex::new(VecDeque::new()),
            last_error: Mutex::new(None),
            expected_exit: AtomicBool::new(false),
            stopping: AtomicBool::new(false),
            wake: Arc::new(Notify::new()),
            stderr_tail: Arc::new(Mutex::new(VecDeque::new())),
            last_cancel: Mutex::new(None),
            lifecycle: tokio::sync::Mutex::new(()),
        }
    }

    fn limits() -> RuntimeLimits {
        RuntimeLimits {
            threads: 2,
            threads_batch: 3,
            context_tokens: 2048,
            parallel_slots: 1,
            cache_ram_mb: 0,
            device: DevicePreference::Cpu,
            gpu_layers: Some(0),
            no_repack: true,
            kv_cache_type: Some("q8_0".into()),
            ram_limit_bytes: None,
            load_timeout_ms: 1000,
        }
    }

    #[test]
    fn every_flag_is_explicit() {
        let cfg = LlamaServerConfig::new("/rt");
        let a = server_args(&cfg, &inst(limits()), 4321, Path::new("/k/key"));
        let joined = a.join(" ");
        for expected in [
            "-m /models/m.gguf",
            "-t 2",
            "-tb 3",
            "-c 2048",
            "-np 1",
            "--cache-ram 0",
            "-fit off",
            "-b 2048",
            "-ub 512",
            "--no-webui",
            "--host 127.0.0.1",
            "--port 4321",
            "--api-key-file /k/key",
            "-ngl 0",
            "--device none",
            "--no-repack",
            "-ctk q8_0",
            "-ctv q8_0",
        ] {
            assert!(joined.contains(expected), "missing `{expected}` in `{joined}`");
        }
        assert!(!joined.contains("--api-key k"), "key must not be on the command line");
        assert!(joined.contains("--no-mmproj") && !joined.contains("--mmproj "), "no projector unless linked");
        let mut v = inst(limits());
        v.mmproj = Some(("/models/m.mmproj.gguf".into(), image_token_cap(768, 32)));
        let joined = server_args(&cfg, &v, 1, Path::new("/k/key")).join(" ");
        assert!(
            joined.contains("--mmproj /models/m.mmproj.gguf --no-mmproj-offload --image-max-tokens 625"),
            "{joined}"
        );
        assert!(!joined.contains("--no-mmproj "));
        let mut l = limits();
        l.no_repack = false;
        l.kv_cache_type = None;
        let joined = server_args(&cfg, &inst(l), 1, Path::new("/k")).join(" ");
        assert!(joined.contains("--repack") && joined.contains("-ctk f16"));
    }

    #[test]
    fn config_batch_overrides_are_capped() {
        let mut cfg = nano_core::NanoConfig::default();
        assert_eq!(
            (LlamaServerConfig::from_config(&cfg).batch_size, LlamaServerConfig::from_config(&cfg).ubatch_size),
            (2048, 512)
        );
        cfg.inference.ubatch_size = Some(256);
        assert_eq!(LlamaServerConfig::from_config(&cfg).ubatch_size, 256);
        cfg.inference.batch_size = Some(128);
        let c = LlamaServerConfig::from_config(&cfg);
        assert_eq!((c.batch_size, c.ubatch_size), (128, 128));
    }

    #[test]
    fn limits_are_validated() {
        assert!(validate_limits(&limits()).is_ok());
        let mut l = limits();
        l.kv_cache_type = Some("q8_0 --evil".into());
        assert!(validate_limits(&l).is_err());
        let mut l = limits();
        l.threads = 0;
        assert!(validate_limits(&l).is_err());
        let mut l = limits();
        l.parallel_slots = 0;
        assert!(validate_limits(&l).is_err());
    }

    #[test]
    fn env_allowlist_drops_secrets() {
        let env = child_env_allowlist();
        assert!(env.iter().all(|(k, _)| !k.contains("KEY") && !k.starts_with("LLAMA_ARG")));
    }

    #[test]
    fn key_file_is_private() {
        let tmp = tempfile::tempdir().unwrap();
        let p = write_key_file(&tmp.path().join("keys"), "m#1", "secret").unwrap();
        assert_eq!(std::fs::read_to_string(&p).unwrap(), "secret\n");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(&p).unwrap().permissions().mode() & 0o777, 0o600);
            assert_eq!(std::fs::metadata(tmp.path().join("keys")).unwrap().permissions().mode() & 0o777, 0o700);
        }
    }

    #[test]
    fn runtime_gpus_are_indexed_per_api() {
        let rt = RuntimeInfo {
            id: "x".into(),
            dir: "/x".into(),
            server: "/x/s".into(),
            bench: None,
            version: None,
            build: None,
            commit: None,
            gpu_apis_built: vec![],
            devices: runtime::parse_devices(
                "Available devices:\n  CUDA0: A (100 MiB, 90 MiB free)\n  CUDA1: B (100 MiB, 90 MiB free)\n",
            ),
            cpu_variants: vec![],
            probe_error: None,
        };
        let g = runtime_gpus(&rt);
        assert_eq!(g.iter().map(|g| g.index).collect::<Vec<_>>(), vec![0, 1]);
    }
}
