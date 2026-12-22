//! `jafari-runtime` — the in-process [`InferenceBackend`] over the Jafari Neural Runtime
//! (`nano-runtime`, ТЗ-3 §13, §30 steps 6 and 13): safetensors directories run right after
//! download, `.jng` sets right after optimization, on the CPU, through the same Model
//! Manager, Chat, OpenAI-compatible API and CLI as llama.cpp models.
//!
//! - **What runs.** Dense `LlamaForCausalLM` / `Qwen2ForCausalLM` / `Qwen3ForCausalLM` with a
//!   `tokenizer.json` — exactly what `nano_runtime::ModelConfig` accepts. Everything else
//!   gets a compatibility report naming the reason ([`probe`]).
//! - **Memory.** Weights stay in their stored precision (`WeightMode::Auto`: bf16 → bf16,
//!   f32 → f32); the footprint is computed from tensor metadata in that representation, plus
//!   an f32 KV cache for the planned context, one prefill chunk of activations, the
//!   tokenizer and the load-time peak. A `.jng` set is opened by `nano_runtime::jng`:
//!   symmetric 4/8-bit `rtn` matrices are repacked bit-exactly into the int4/int8 kernel
//!   layouts and stay compressed in RAM; every other codec is decoded to bf16/f32. The
//!   footprint uses that plan, and loading is bounded by a memory limit
//!   (`RuntimeLimits::ram_limit_bytes`, at most the memory available now).
//! - **Threads.** `RuntimeLimits::threads` (the manager's default is the physical cores of
//!   the usable CPU set, TD-014). The runtime's rayon pool belongs to the loaded model:
//!   it starts on load and ends on unload; an idle daemon has no worker threads.
//! - **Load** runs on a blocking thread; cancellation (and the load timeout) interrupts it
//!   at the next tensor read, so CPU and memory are released within one row block.
//! - **Generation** runs on a dedicated OS thread per request: chunked prefill
//!   ([`probe::PREFILL_CHUNK`] tokens per forward call), then token-by-token decoding with
//!   the runtime's sampler. Cancellation, a dropped sink, a dropped request future and
//!   unload all stop the loop at the next chunk or token. The KV cache of the previous
//!   request is reused for the common prompt prefix when `cache_prompt` is set.
//! - **Chat template**: ChatML rendered in code ([`chat`]), no Jinja engine.

pub mod chat;
pub mod probe;
pub mod stop;

use crate::genstream;
use async_trait::async_trait;
use chat::ChatFormat;
use nano_core::{
    BackendCapabilities, CancellationToken, Capability, CompatibilityReport, DevicePreference, FinishReason, Footprint,
    GenOutput, GenRequest, GenStats, InferenceBackend, ModelFormat, ModelHandle, ModelSource, ModelSpec, NanoError,
    NanoResult, ReasonDetail, ResourceSnapshot, RuntimeLimits, TokenSink,
};
use nano_runtime::jng::{JngRunOptions, JngRunReport};
use nano_runtime::{KvCache, LoadOptions, Model, Sampler, SamplingParams, Tokenizer};
use nano_tensor::{TensorInfo, TensorSource};
use probe::{Container, PREFILL_CHUNK, Probe, TextConfig};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, TryLockError};
use std::time::{Duration, Instant};
use stop::StopStrings;

/// Backend id in handles, reports and the API.
pub const BACKEND_ID: &str = "jafari-runtime";
/// Probes kept for footprint/compatibility queries (keyed by path + SHA-256).
const PROBE_CACHE_ENTRIES: usize = 64;
const MIB: u64 = 1024 * 1024;

/// Runtime identification shown in compatibility reports.
pub fn runtime_version() -> String {
    format!("Jafari Neural Runtime {} ({})", env!("CARGO_PKG_VERSION"), nano_kernels::Isa::best().name())
}

/// Capabilities of a safetensors / `.jng` model on this runtime, or why it does not run.
/// Reads only headers and small JSON files (used when a model is registered).
pub fn model_capabilities(format: ModelFormat, path: &Path) -> Result<Vec<Capability>, String> {
    let c = Container::open(format, path).map_err(|e| e.to_string())?;
    Probe::run(&c).map(|p| p.capabilities()).map_err(|e| e.to_string())
}

/// Probe cache key: model path and SHA-256 (new weights under the same path re-probe).
type ProbeKey = (PathBuf, Option<String>);
/// A probe, or why the model does not run (an error string: `NanoError` is not `Clone`).
type ProbeResult = Result<Probe, String>;

/// The Jafari runtime backend. Cheap to create: nothing is probed or started until a
/// model is asked about or loaded.
#[derive(Debug, Default)]
pub struct NeuralRuntimeBackend {
    instances: Mutex<HashMap<String, Arc<Instance>>>,
    next: AtomicU64,
    probes: Mutex<HashMap<ProbeKey, Arc<ProbeResult>>>,
}

/// KV cache and the tokens it holds (exactly `cache.len()` of them).
#[derive(Debug, Default)]
struct Session {
    cache: Option<KvCache>,
    tokens: Vec<u32>,
}

/// One loaded model.
#[derive(Debug)]
struct Instance {
    model: Model,
    tokenizer: Tokenizer,
    chat: Result<Option<ChatFormat>, String>,
    stop_ids: Vec<u32>,
    context: usize,
    session: Mutex<Session>,
    /// Cancelled on unload: running generations stop.
    cancel: CancellationToken,
}

/// A tensor source whose reads fail with `Cancelled` once `stop` is set: cancelling a load
/// stops the runtime at the next tensor (row block) read instead of finishing the model.
struct Interruptible {
    inner: Arc<dyn TensorSource>,
    stop: Arc<AtomicBool>,
}

impl Interruptible {
    fn check(&self) -> NanoResult<()> {
        if self.stop.load(Ordering::Relaxed) { Err(NanoError::Cancelled) } else { Ok(()) }
    }
}

impl TensorSource for Interruptible {
    fn tensor_infos(&self) -> Vec<TensorInfo> {
        self.inner.tensor_infos()
    }
    fn info(&self, name: &str) -> NanoResult<TensorInfo> {
        self.inner.info(name)
    }
    fn read_f32(&self, name: &str) -> NanoResult<Vec<f32>> {
        self.check()?;
        self.inner.read_f32(name)
    }
    fn read_rows_f32(&self, name: &str, row_start: u64, rows: u64) -> NanoResult<Vec<f32>> {
        self.check()?;
        self.inner.read_rows_f32(name, row_start, rows)
    }
}

fn local_path(spec: &ModelSpec) -> NanoResult<&Path> {
    match &spec.source {
        ModelSource::Local { path } => Ok(path),
        ModelSource::Endpoint { .. } => Err(NanoError::Unsupported("the Jafari runtime runs local models only".into())),
    }
}

fn check_format(spec: &ModelSpec) -> NanoResult<()> {
    if matches!(spec.format, ModelFormat::Safetensors | ModelFormat::Jng) {
        Ok(())
    } else {
        Err(NanoError::Unsupported(format!(
            "the Jafari runtime runs safetensors and .jng models, not {}",
            spec.format.as_str()
        )))
    }
}

/// Build the runtime model from the container's weights.
///
/// safetensors: `Model::load` over the checkpoint (reads interrupted by `stop`). `.jng`:
/// `nano_runtime::jng::open_reader` — shapes bound by `config.json`, exact int4/int8
/// repack where the codec allows it, the planned peak weight memory checked against
/// `max_memory_bytes` before anything is decoded, `stop` checked before every tensor.
fn load_model(
    c: &Container,
    cfg: nano_runtime::ModelConfig,
    opts: &LoadOptions,
    stop: Arc<AtomicBool>,
    max_memory_bytes: Option<u64>,
) -> NanoResult<Model> {
    let model = match c {
        Container::Jng(reader) => {
            let jopts = JngRunOptions {
                threads: opts.threads,
                max_memory_bytes,
                cancel: Some(stop),
                ..JngRunOptions::default()
            };
            let (model, report) = nano_runtime::jng::open_reader(reader.clone(), &jopts)?;
            if model.config() != &cfg {
                return Err(NanoError::Integrity("the .jng config changed while loading".into()));
            }
            tracing::debug!(
                native = report.native_tensors,
                decoded = report.decoded_tensors,
                weights_mib = report.runtime_weight_bytes / MIB,
                "jafari runtime: .jng plan"
            );
            model
        }
        Container::Dir { .. } => {
            let source: Arc<dyn TensorSource> = Arc::new(Interruptible { inner: c.source()?, stop });
            Model::load(cfg, source, opts)?
        }
    };
    // Decode every layer now: the first request should not pay for it, and the
    // footprint is then what admission control accounted.
    model.preload()?;
    Ok(model)
}

/// Weight-memory limit for loading: the configured RAM ceiling, never above the memory
/// available now (`None` on both: the runtime uses the available memory itself).
fn load_memory_limit(ram_limit_bytes: Option<u64>) -> Option<u64> {
    let available = nano_runtime::jng::available_memory_bytes();
    match (ram_limit_bytes, available) {
        (Some(l), Some(a)) => Some(l.min(a)),
        (l, a) => l.or(a),
    }
}

fn load_instance(
    format: ModelFormat,
    path: &Path,
    threads: usize,
    context: usize,
    stop: Arc<AtomicBool>,
    max_memory_bytes: Option<u64>,
) -> NanoResult<Instance> {
    let c = Container::open(format, path)?;
    let probe = Probe::run(&c)?;
    let text = TextConfig::read(&c)?;
    let tok_bytes = c
        .file("tokenizer.json", probe::MAX_TOKENIZER_BYTES)?
        .ok_or_else(|| NanoError::Unsupported("the model has no tokenizer.json".into()))?;
    let tokenizer = Tokenizer::from_bytes(&tok_bytes)?;
    drop(tok_bytes);
    if tokenizer.vocab_size() > probe.cfg.vocab {
        return Err(NanoError::Integrity(format!(
            "tokenizer has {} tokens, the model's vocabulary is {}",
            tokenizer.vocab_size(),
            probe.cfg.vocab
        )));
    }
    let cfg = probe.cfg.clone();
    let context = context.clamp(1, cfg.max_positions);
    let opts = LoadOptions { threads, ..LoadOptions::default() };
    let model = load_model(&c, cfg.clone(), &opts, stop, max_memory_bytes)?;

    let mut chat = probe.chat.clone();
    if let Ok(Some(f)) = &chat
        && let Some(missing) = f.required_tokens().iter().find(|t| tokenizer.token_to_id(t).is_none())
    {
        chat = Err(format!("the chat template uses {missing}, which the tokenizer does not have"));
    }
    let mut stop_ids = cfg.eos.clone();
    stop_ids.extend(text.generation_eos());
    if let Some(id) = text.eos_token().and_then(|t| tokenizer.token_to_id(&t)) {
        stop_ids.push(id);
    }
    if let Ok(Some(f)) = &chat {
        stop_ids.extend(f.stop_tokens().iter().filter_map(|t| tokenizer.token_to_id(t)));
    }
    stop_ids.retain(|&id| (id as usize) < cfg.vocab);
    stop_ids.sort_unstable();
    stop_ids.dedup();
    Ok(Instance {
        model,
        tokenizer,
        chat,
        stop_ids,
        context,
        session: Mutex::new(Session::default()),
        cancel: CancellationToken::new(),
    })
}

/// How a `.jng` set is held at run time, for the compatibility report: native int4/int8
/// matrices by format, decoded ones with their codecs, and the weight RAM vs the file.
pub fn jng_notes(plan: &JngRunReport, decoded_codecs: &[String]) -> Vec<ReasonDetail> {
    let mut formats: std::collections::BTreeMap<&str, (usize, u64)> = Default::default();
    for t in plan.tensors.iter().filter(|t| t.native) {
        let e = formats.entry(t.runtime.as_str()).or_default();
        e.0 += 1;
        e.1 += t.runtime_bytes;
    }
    let decoded: Vec<&nano_runtime::jng::TensorPlan> =
        plan.tensors.iter().filter(|t| probe::is_decoded_matrix(t)).collect();
    let decoded_bytes: u64 = decoded.iter().map(|t| t.runtime_bytes).sum();
    let mut decoded_formats: Vec<&str> = decoded.iter().map(|t| t.runtime.as_str()).collect();
    decoded_formats.sort_unstable();
    decoded_formats.dedup();
    let mut notes = Vec::new();
    let (ram_mib, file_mib, bits) =
        (plan.runtime_weight_bytes / MIB, plan.file_bytes / MIB, format!("{:.2}", plan.file_effective_bits));
    let summary = format!(".jng weights in RAM ≈ {ram_mib} MiB (file {file_mib} MiB, {bits} bits/param)");
    let with_summary =
        |r: ReasonDetail| r.with("ram_mib", ram_mib).with("file_mib", file_mib).with("bits", bits.clone());
    let codecs = decoded_codecs.join(", ");
    if plan.native_tensors > 0 {
        let f: Vec<String> = formats.iter().map(|(name, (n, b))| format!("{name} ×{n} ({} MiB)", b / MIB)).collect();
        let f = f.join(", ");
        notes.push(with_summary(
            ReasonDetail::new(
                "jng.native_kernels",
                format!("{summary}: {} matrices run natively on the int4/int8 kernels ({f})", plan.native_tensors),
            )
            .with("count", plan.native_tensors)
            .with("formats", f),
        ));
        if !decoded.is_empty() {
            let (n, fmts, mib) = (decoded.len(), decoded_formats.join("/"), decoded_bytes / MIB);
            notes.push(
                ReasonDetail::new(
                    "jng.decoded_at_load",
                    format!("{n} matrices are decoded to {fmts} at load ({mib} MiB; codecs {codecs})"),
                )
                .with("count", n)
                .with("formats", fmts)
                .with("mib", mib)
                .with("codecs", &codecs),
            );
        }
    } else if decoded_codecs.iter().any(|c| c != probe::RAW_CODEC) {
        let fmts = decoded_formats.join("/");
        notes.push(with_summary(
            ReasonDetail::new(
                "jng.decoded_to_floats",
                format!(
                    "{summary}: codecs {codecs} are decoded to floats ({fmts}) at load — no memory saving over the source model"
                ),
            )
            .with("codecs", &codecs)
            .with("formats", fmts),
        ));
    } else {
        notes.push(with_summary(ReasonDetail::new(
            "jng.float_weights",
            format!("{summary}: weights are read as floats (bf16/f32), like the source model"),
        )));
    }
    notes
}

impl NeuralRuntimeBackend {
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of loaded instances.
    pub fn loaded(&self) -> usize {
        self.instances.lock().map(|m| m.len()).unwrap_or(0)
    }

    fn get(&self, handle: &ModelHandle) -> NanoResult<Arc<Instance>> {
        self.instances
            .lock()
            .map_err(|_| NanoError::Internal("instances poisoned".into()))?
            .get(&handle.instance)
            .cloned()
            .ok_or_else(|| NanoError::NotFound { kind: "model instance", id: handle.instance.clone() })
    }

    /// Probe with a small cache (footprint and compatibility are asked on every routing
    /// decision; the files do not change under the same SHA-256).
    fn probe(&self, spec: &ModelSpec) -> Arc<ProbeResult> {
        let run = || -> ProbeResult {
            check_format(spec).map_err(|e| e.to_string())?;
            let path = local_path(spec).map_err(|e| e.to_string())?;
            let c = Container::open(spec.format, path).map_err(|e| e.to_string())?;
            Probe::run(&c).map_err(|e| e.to_string())
        };
        let key = match local_path(spec) {
            Ok(p) => (p.to_path_buf(), spec.sha256.clone()),
            Err(_) => return Arc::new(run()),
        };
        if let Some(p) = self.probes.lock().ok().and_then(|m| m.get(&key).cloned()) {
            return p;
        }
        let p = Arc::new(run());
        if let Ok(mut m) = self.probes.lock() {
            if m.len() >= PROBE_CACHE_ENTRIES {
                m.clear();
            }
            m.insert(key, p.clone());
        }
        p
    }
}

#[async_trait]
impl InferenceBackend for NeuralRuntimeBackend {
    fn id(&self) -> &str {
        BACKEND_ID
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            capabilities: vec![Capability::Chat, Capability::Completion, Capability::Streaming, Capability::Tokenize],
            formats: vec![ModelFormat::Safetensors, ModelFormat::Jng],
            gpu_apis: Vec::new(),
            local: true,
            runtime_version: Some(runtime_version()),
        }
    }

    fn footprint(&self, spec: &ModelSpec, limits: &RuntimeLimits) -> Footprint {
        match self.probe(spec).as_ref() {
            Ok(p) => p.footprint(u64::from(limits.context_tokens)),
            Err(_) => Footprint {
                weights_bytes: spec.size_bytes.unwrap_or(0),
                confidence: Some(nano_core::model::Confidence::Estimated),
                ..Footprint::default()
            },
        }
    }

    fn compatibility(&self, spec: &ModelSpec, limits: &RuntimeLimits, res: &ResourceSnapshot) -> CompatibilityReport {
        let mut blockers: Vec<ReasonDetail> = Vec::new();
        let mut warnings: Vec<ReasonDetail> = Vec::new();
        let probe = self.probe(spec);
        let fp = match probe.as_ref() {
            Ok(p) => {
                let fp = p.footprint(u64::from(limits.context_tokens));
                if res.ram_available_bytes > 0 && fp.ram_bytes() > res.ram_available_bytes {
                    blockers.push(crate::llama::insufficient_ram(fp.ram_bytes(), res.ram_available_bytes));
                }
                match &p.chat {
                    Ok(Some(_)) => {}
                    Ok(None) => warnings.push(ReasonDetail::new(
                        "compat.no_chat_template",
                        "no chat template: completion only (send `prompt`)",
                    )),
                    Err(e) => warnings.push(
                        ReasonDetail::new(
                            "compat.chat_unavailable",
                            format!("chat unavailable: {e}; completion works"),
                        )
                        .with("error", e),
                    ),
                }
                if let Some(plan) = &p.jng {
                    warnings.extend(jng_notes(plan, &p.decoded_codecs));
                }
                if limits.context_tokens as usize > p.cfg.max_positions {
                    warnings.push(
                        ReasonDetail::new(
                            "compat.context_capped",
                            format!("context capped at the model's {} positions", p.cfg.max_positions),
                        )
                        .with("positions", p.cfg.max_positions),
                    );
                }
                fp
            }
            Err(e) => {
                blockers.push(
                    ReasonDetail::new("compat.not_runnable", format!("not runnable on the Jafari runtime: {e}"))
                        .with("error", e),
                );
                self.footprint(spec, limits)
            }
        };
        if matches!(limits.device, DevicePreference::Gpu(_)) {
            warnings.push(ReasonDetail::new(
                "compat.cpu_only_runtime",
                "the Jafari runtime is CPU-only; the GPU is not used",
            ));
        }
        let mut recommended = limits.clone();
        recommended.device = DevicePreference::Cpu;
        recommended.gpu_layers = Some(0);
        CompatibilityReport {
            model: spec.id.clone(),
            compatible: blockers.is_empty(),
            backend: Some(BACKEND_ID.into()),
            runtime: Some(runtime_version()),
            device: "cpu".into(),
            required_ram_bytes: fp.ram_bytes(),
            available_ram_bytes: res.ram_available_bytes,
            required_vram_bytes: 0,
            available_vram_bytes: 0,
            footprint: fp,
            blockers: ReasonDetail::messages(&blockers),
            warnings: ReasonDetail::messages(&warnings),
            recommended: Some(recommended),
            blocker_details: blockers,
            warning_details: warnings,
            runtime_plan: probe.as_ref().as_ref().ok().map(|p| p.runtime_plan()),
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
        check_format(spec)?;
        let path = local_path(spec)?.to_path_buf();
        let (format, threads, context) = (spec.format, limits.threads.max(1) as usize, limits.context_tokens as usize);
        let stop = Arc::new(AtomicBool::new(false));
        let stop2 = stop.clone();
        let max_memory = load_memory_limit(limits.ram_limit_bytes);
        let task =
            tokio::task::spawn_blocking(move || load_instance(format, &path, threads, context, stop2, max_memory));
        let timeout = Duration::from_millis(limits.load_timeout_ms.max(1));
        let inst = tokio::select! {
            r = task => r.map_err(|e| NanoError::Internal(format!("load task: {e}")))??,
            _ = cancel.cancelled() => {
                stop.store(true, Ordering::Relaxed);
                return Err(NanoError::Cancelled);
            }
            _ = tokio::time::sleep(timeout) => {
                stop.store(true, Ordering::Relaxed);
                return Err(NanoError::Timeout(timeout.as_millis() as u64));
            }
        };
        let n = self.next.fetch_add(1, Ordering::SeqCst);
        let key = format!("{}#{n}", spec.id);
        let mem = inst.model.mem_stats();
        tracing::info!(
            model = %spec.id,
            weights_mib = (mem.resident_bytes + mem.layer_bytes) / MIB,
            threads = inst.model.exec().threads(),
            isa = inst.model.exec().isa().name(),
            context = inst.context,
            "jafari runtime: model loaded"
        );
        self.instances
            .lock()
            .map_err(|_| NanoError::Internal("instances poisoned".into()))?
            .insert(key.clone(), Arc::new(inst));
        let mut limits = limits.clone();
        limits.device = DevicePreference::Cpu;
        limits.gpu_layers = Some(0);
        Ok(ModelHandle { model: spec.id.clone(), backend: BACKEND_ID.into(), instance: key, limits })
    }

    async fn unload(&self, handle: &ModelHandle) -> NanoResult<()> {
        let inst = self
            .instances
            .lock()
            .map_err(|_| NanoError::Internal("instances poisoned".into()))?
            .remove(&handle.instance)
            .ok_or_else(|| NanoError::NotFound { kind: "model instance", id: handle.instance.clone() })?;
        inst.cancel.cancel();
        // Generation threads hold the instance until they notice the cancellation (one
        // chunk or token); wait so that memory is really returned when unload returns.
        let deadline = Instant::now() + Duration::from_secs(10);
        while Arc::strong_count(&inst) > 1 && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        // Dropping the weights and joining nothing: the rayon pool ends with the model.
        tokio::task::spawn_blocking(move || drop(inst)).await.map_err(|e| NanoError::Internal(format!("unload: {e}")))
    }

    async fn generate(
        &self,
        handle: &ModelHandle,
        req: GenRequest,
        sink: Option<TokenSink>,
        cancel: CancellationToken,
    ) -> NanoResult<GenOutput> {
        genstream::validate(&req)?;
        if req.json_schema.is_some() {
            return Err(NanoError::Unsupported("constrained decoding (json_schema) on the Jafari runtime".into()));
        }
        let inst = self.get(handle)?;
        // The thread stops when this future is dropped (client gone) as well.
        let job = cancel.child_token();
        let _guard = job.clone().drop_guard();
        let (tx, rx) = tokio::sync::oneshot::channel();
        let thread_inst = inst.clone();
        std::thread::Builder::new()
            .name("jafari-rt-gen".into())
            .spawn(move || {
                let r = run_generation(&thread_inst, &req, sink, &job);
                let _ = tx.send(r);
            })
            .map_err(|e| NanoError::Internal(format!("generation thread: {e}")))?;
        tokio::select! {
            biased;
            r = rx => r.map_err(|_| NanoError::Internal("generation thread ended without a result".into()))?,
            _ = cancel.cancelled() => Err(NanoError::Cancelled),
            _ = inst.cancel.cancelled() => Err(NanoError::Cancelled),
        }
    }

    async fn tokenize(&self, handle: &ModelHandle, text: &str) -> NanoResult<Vec<u32>> {
        let inst = self.get(handle)?;
        let text = text.to_string();
        tokio::task::spawn_blocking(move || inst.tokenizer.encode(&text, false))
            .await
            .map_err(|e| NanoError::Internal(format!("tokenize: {e}")))?
    }

    async fn health(&self, handle: &ModelHandle) -> NanoResult<()> {
        self.get(handle).map(|_| ())
    }
}

/// Lock the instance's session, giving up when cancelled. A poisoned lock (a panic in a
/// previous generation) resets the cache: its contents are not trusted.
fn lock_session<'a>(inst: &'a Instance, cancelled: &dyn Fn() -> bool) -> NanoResult<MutexGuard<'a, Session>> {
    loop {
        match inst.session.try_lock() {
            Ok(g) => return Ok(g),
            Err(TryLockError::Poisoned(p)) => {
                let mut g = p.into_inner();
                *g = Session::default();
                inst.session.clear_poison();
                return Ok(g);
            }
            Err(TryLockError::WouldBlock) => {
                if cancelled() {
                    return Err(NanoError::Cancelled);
                }
                std::thread::sleep(Duration::from_millis(2));
            }
        }
    }
}

/// Incremental detokenization (the prefix/read offset scheme of HF text-generation-
/// inference): only a short window is decoded per token, and text is released only when
/// it does not end in an incomplete UTF-8 sequence.
#[derive(Debug, Default)]
struct Detok {
    ids: Vec<u32>,
    prefix: usize,
    read: usize,
}

impl Detok {
    fn push(&mut self, tok: &Tokenizer, id: u32) -> NanoResult<Option<String>> {
        self.ids.push(id);
        let before = tok.decode(&self.ids[self.prefix..self.read], true)?;
        let now = tok.decode(&self.ids[self.prefix..], true)?;
        if now.len() > before.len() && !now.ends_with('\u{fffd}') && now.is_char_boundary(before.len()) {
            let delta = now[before.len()..].to_string();
            self.prefix = self.read;
            self.read = self.ids.len();
            return Ok(Some(delta));
        }
        Ok(None)
    }

    /// Whatever is left (possibly an incomplete character) at the end of generation.
    fn finish(&mut self, tok: &Tokenizer) -> NanoResult<String> {
        let before = tok.decode(&self.ids[self.prefix..self.read], true)?;
        let now = tok.decode(&self.ids[self.prefix..], true)?;
        Ok(if now.len() > before.len() && now.is_char_boundary(before.len()) {
            now[before.len()..].to_string()
        } else {
            String::new()
        })
    }
}

fn seed_or_clock(seed: Option<u64>) -> u64 {
    seed.unwrap_or_else(|| {
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64)
    })
}

/// The generation loop. Runs on its own thread; every chunk/token checks `job` and the
/// instance's unload token.
fn run_generation(
    inst: &Instance,
    req: &GenRequest,
    sink: Option<TokenSink>,
    job: &CancellationToken,
) -> NanoResult<GenOutput> {
    let start = Instant::now();
    let cancelled = || job.is_cancelled() || inst.cancel.is_cancelled();
    let p = &req.params;
    let (text, special) = match (&req.prompt, &inst.chat) {
        (Some(prompt), _) => (prompt.clone(), true),
        (None, Ok(Some(f))) => (f.render(&req.messages, p.thinking), false),
        (None, Ok(None)) => {
            return Err(NanoError::Unsupported(
                "this model has no chat template; send a raw `prompt` (completion)".into(),
            ));
        }
        (None, Err(e)) => return Err(NanoError::Unsupported(e.clone())),
    };
    let prompt = inst.tokenizer.encode(&text, special)?;
    if prompt.is_empty() {
        return Err(NanoError::InvalidInput("the prompt has no tokens".into()));
    }
    if prompt.len() >= inst.context {
        return Err(NanoError::InvalidInput(format!(
            "the prompt is {} tokens; the context is {} tokens",
            prompt.len(),
            inst.context
        )));
    }
    let mut stops = StopStrings::new(&p.stop).map_err(NanoError::InvalidInput)?;
    let top_p = if p.top_p > 0.0 && p.top_p <= 1.0 { p.top_p } else { 1.0 };
    let mut sampler = Sampler::new(SamplingParams {
        temperature: p.temperature,
        top_k: p.top_k as usize,
        top_p,
        seed: seed_or_clock(p.seed),
    })?;

    let model = &inst.model;
    let mut sess = lock_session(inst, &cancelled)?;
    let sess = &mut *sess;
    if sess.cache.is_none() {
        sess.cache = Some(model.new_cache(inst.context)?);
        sess.tokens.clear();
    }
    let reuse = if req.cache_prompt {
        sess.tokens.iter().zip(&prompt).take_while(|(a, b)| a == b).count().min(prompt.len() - 1)
    } else {
        0
    };
    let Some(cache) = sess.cache.as_mut() else { return Err(NanoError::Internal("no KV cache".into())) };
    cache.truncate(reuse);
    sess.tokens.truncate(reuse);

    // Prefill in chunks: bounded activations and a cancellation check per chunk.
    let fresh = &prompt[reuse..];
    let t_prefill = Instant::now();
    let chunks: Vec<&[u32]> = fresh.chunks(PREFILL_CHUNK as usize).collect();
    let mut logits = Vec::new();
    for (i, chunk) in chunks.iter().enumerate() {
        if cancelled() {
            return Err(NanoError::Cancelled);
        }
        if i + 1 == chunks.len() {
            logits = model.next_logits(chunk, cache)?;
        } else {
            model.forward(chunk, cache, None)?;
        }
        sess.tokens.extend_from_slice(chunk);
    }
    let prefill_secs = t_prefill.elapsed().as_secs_f64();

    let send = |s: String| -> NanoResult<()> {
        if s.is_empty() {
            return Ok(());
        }
        match &sink {
            Some(tx) => tx.blocking_send(s).map_err(|_| NanoError::Cancelled),
            None => Ok(()),
        }
    };
    let mut out_text = String::new();
    let mut detok = Detok::default();
    let mut generated: Vec<u32> = Vec::new();
    let mut seen = vec![false; if p.presence_penalty != 0.0 { logits.len() } else { 0 }];
    let mut first_at = None;
    let mut last_at = Instant::now();
    let max = p.max_tokens as usize;
    let mut finish = FinishReason::Length;
    let mut stopped_by_text = false;
    while generated.len() < max {
        if cancelled() {
            return Err(NanoError::Cancelled);
        }
        if !seen.is_empty() {
            for (l, s) in logits.iter_mut().zip(&seen) {
                if *s {
                    *l -= p.presence_penalty;
                }
            }
        }
        let next = sampler.sample(&logits)?;
        if !p.ignore_eos && inst.stop_ids.binary_search(&next).is_ok() {
            finish = FinishReason::Stop;
            break;
        }
        let now = Instant::now();
        first_at.get_or_insert(now);
        last_at = now;
        generated.push(next);
        if let Some(s) = seen.get_mut(next as usize) {
            *s = true;
        }
        if let Some(delta) = detok.push(&inst.tokenizer, next)? {
            let fed = stops.feed(&delta);
            out_text.push_str(&fed.emit);
            send(fed.emit)?;
            if fed.stopped {
                finish = FinishReason::Stop;
                stopped_by_text = true;
                break;
            }
        }
        if generated.len() >= max || cache.len() >= cache.capacity() {
            break;
        }
        logits = model.next_logits(&[next], cache)?;
        sess.tokens.push(next);
    }
    if !stopped_by_text {
        let tail = detok.finish(&inst.tokenizer)?;
        let fed = stops.feed(&tail);
        let mut rest = fed.emit;
        if fed.stopped {
            finish = FinishReason::Stop;
        } else {
            rest.push_str(&stops.finish());
        }
        out_text.push_str(&rest);
        send(rest)?;
    }
    let total_ms = start.elapsed().as_secs_f64() * 1000.0;
    let n = generated.len() as u32;
    let decode_secs = first_at.map_or(0.0, |f| last_at.duration_since(f).as_secs_f64());
    Ok(GenOutput {
        text: out_text,
        finish_reason: finish,
        stats: GenStats {
            prompt_tokens: prompt.len() as u32,
            completion_tokens: n,
            cached_tokens: reuse as u32,
            ttft_ms: first_at.map_or(total_ms, |f| f.duration_since(start).as_secs_f64() * 1000.0),
            total_ms,
            decode_tokens_per_s: if n > 1 && decode_secs > 0.0 { f64::from(n - 1) / decode_secs } else { 0.0 },
            prefill_tokens_per_s: if prefill_secs > 0.0 { fresh.len() as f64 / prefill_secs } else { 0.0 },
            ..GenStats::default()
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{TinyFamily, tiny_runtime_model};

    #[test]
    fn raw_codec_name_matches_nano_genome() {
        assert_eq!(probe::RAW_CODEC, nano_genome::raw::CODEC);
    }

    #[test]
    fn footprint_weights_equal_what_the_runtime_holds() {
        let tmp = tempfile::tempdir().unwrap();
        for (i, fam) in [TinyFamily::Llama, TinyFamily::Qwen2, TinyFamily::Qwen3].into_iter().enumerate() {
            let dir = tiny_runtime_model(&tmp.path().join(format!("m{i}")), fam, 4);
            let c = Container::open(ModelFormat::Safetensors, &dir).unwrap();
            let p = Probe::run(&c).unwrap();
            let inst =
                load_instance(ModelFormat::Safetensors, &dir, 1, 64, Arc::new(AtomicBool::new(false)), None).unwrap();
            let m = inst.model.mem_stats();
            assert_eq!(p.weights_bytes, m.resident_bytes + m.layer_bytes, "{fam:?}");
            assert_eq!(m.layer_bytes, m.all_layers_bytes, "preloaded");
            assert_eq!(inst.stop_ids, vec![crate::testing::TINY_ENDOFTEXT, crate::testing::TINY_IM_END]);
        }
    }

    #[test]
    fn a_set_stop_flag_interrupts_loading_at_the_next_tensor_read() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tiny_runtime_model(&tmp.path().join("m"), TinyFamily::Llama, 4);
        let r = load_instance(ModelFormat::Safetensors, &dir, 1, 64, Arc::new(AtomicBool::new(true)), None);
        assert!(matches!(r, Err(NanoError::Cancelled)), "{r:?}");
    }

    #[test]
    fn detok_releases_whole_characters_only() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tiny_runtime_model(&tmp.path().join("m"), TinyFamily::Llama, 4);
        let tok = Tokenizer::from_path(&dir).unwrap();
        // "é" is two bytes = two byte-level tokens; the first alone is held back.
        let ids = tok.encode("aé b", false).unwrap();
        assert_eq!(ids.len(), 5);
        let mut d = Detok::default();
        let parts: Vec<Option<String>> = ids.iter().map(|&i| d.push(&tok, i).unwrap()).collect();
        assert_eq!(parts, vec![Some("a".into()), None, Some("é".into()), Some(" ".into()), Some("b".into())]);
        assert_eq!(d.finish(&tok).unwrap(), "");
        let mut d = Detok::default();
        assert_eq!(d.push(&tok, ids[1]).unwrap(), None);
        assert_eq!(d.finish(&tok).unwrap(), "\u{fffd}", "an unfinished character is flushed as U+FFFD");
    }
}
