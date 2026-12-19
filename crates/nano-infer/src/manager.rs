//! Model Manager: one per daemon process (ARCHITECTURE §2 p.4, TD-007). CLI, API and
//! Desktop are clients of the same manager, so a model is loaded once and shared.
//!
//! - **Lifecycle.** Persistent states come from the registry; runtime states
//!   (Loading → Loaded ⇄ Busy → Unloading) are tracked here.
//! - **Sharing.** [`ModelManager::acquire`] returns a [`ModelLease`]; concurrent requests
//!   share one instance (single-flight load under a lock); the lease count protects an
//!   instance from eviction while it is in use.
//! - **Bounded generation queue.** At most `max_parallel_inference` generations run at
//!   once; at most `queue_capacity` wait; beyond that requests are rejected with
//!   `ResourceExhausted` immediately.
//! - **Admission before start.** The footprint (estimate, or measured when available) is
//!   checked against the profile RAM budget and the available RAM of the
//!   [`ResourceSnapshot`] *before* any runtime process starts. LRU idle models are evicted
//!   when that makes the new one fit; otherwise the load is rejected. The policy is behind
//!   the [`Admission`] trait so the Resource Manager can take it over later.
//! - **Measurement.** After a load the RSS of the runtime process tree is recorded in the
//!   registry (per limits key) and refines later estimates; the peak (`VmHWM`) is recorded
//!   at unload.
//! - **Idle unload** after `resources.unload_idle_secs` via [`ModelManager::spawn_idle_reaper`].

use crate::device;
use crate::footprint::{self, EstimatorParams, MeasuredFootprint};
use crate::proc_stats;
use crate::registry::{InstallMode, ModelRecord, ModelRegistry, VerifyPolicy};
use nano_core::{
    CancellationToken, CompatibilityReport, DevicePreference, Footprint, GenOutput, GenRequest, InferenceBackend,
    ModelHandle, ModelId, ModelSource, ModelSpec, ModelState, NanoConfig, NanoError, NanoResult, ProfileLimits,
    ReasonDetail, ResourceSnapshot, RuntimeLimits, TokenSink,
};
use serde::Serialize;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};
use tokio::sync::Semaphore;

const MIB: u64 = 1024 * 1024;

/// Source of resource snapshots (implemented by `nano-resources` in the daemon).
pub trait SnapshotSource: Send + Sync + std::fmt::Debug {
    fn snapshot(&self) -> ResourceSnapshot;
}

/// A fixed snapshot (tests, one-shot tools).
#[derive(Debug, Clone, Default)]
pub struct FixedSnapshot(pub ResourceSnapshot);

impl SnapshotSource for FixedSnapshot {
    fn snapshot(&self) -> ResourceSnapshot {
        self.0.clone()
    }
}

/// Access to the OS process behind a loaded instance (for RSS measurement).
pub trait ProcessIntrospect: Send + Sync + std::fmt::Debug {
    fn pid(&self, handle: &ModelHandle) -> Option<u32>;
}

impl ProcessIntrospect for crate::llama::LlamaServerBackend {
    fn pid(&self, handle: &ModelHandle) -> Option<u32> {
        self.instance_pid(handle)
    }
}

/// Everything an admission policy needs to decide.
#[derive(Debug, Clone)]
pub struct AdmissionRequest<'a> {
    pub model: &'a ModelId,
    pub footprint: Footprint,
    /// The backend runs on this machine (its RAM counts).
    pub local: bool,
    /// Accounted RAM of already loaded local models.
    pub in_use_bytes: u64,
    pub loaded_models: u32,
    pub snapshot: &'a ResourceSnapshot,
    pub limits: &'a ProfileLimits,
    pub min_free_ram_bytes: u64,
}

/// Admission policy: `Err(ResourceExhausted)` rejects a load before it starts.
pub trait Admission: Send + Sync + std::fmt::Debug {
    fn admit(&self, req: &AdmissionRequest<'_>) -> NanoResult<()>;
}

/// Default policy: model count, profile RAM budget, available RAM minus the reserve.
/// `ram_available_bytes == 0` in the snapshot means "unknown" and skips that check.
#[derive(Debug, Clone, Copy, Default)]
pub struct BudgetAdmission;

impl Admission for BudgetAdmission {
    fn admit(&self, r: &AdmissionRequest<'_>) -> NanoResult<()> {
        if r.loaded_models >= r.limits.max_loaded_models {
            return Err(NanoError::ResourceExhausted(format!(
                "{} model(s) loaded, profile allows {}",
                r.loaded_models, r.limits.max_loaded_models
            )));
        }
        if !r.local {
            return Ok(());
        }
        let need = r.footprint.ram_bytes();
        let budget = r.limits.ram_budget_mb.saturating_mul(MIB);
        if r.in_use_bytes.saturating_add(need) > budget {
            return Err(NanoError::ResourceExhausted(format!(
                "`{}` needs ~{} MiB; RAM budget {} MiB with {} MiB already in use",
                r.model,
                need / MIB,
                budget / MIB,
                r.in_use_bytes / MIB
            )));
        }
        if r.snapshot.ram_available_bytes > 0 {
            let usable = r.snapshot.ram_available_bytes.saturating_sub(r.min_free_ram_bytes);
            if need > usable {
                return Err(NanoError::ResourceExhausted(format!(
                    "`{}` needs ~{} MiB; {} MiB available ({} MiB reserved)",
                    r.model,
                    need / MIB,
                    r.snapshot.ram_available_bytes / MIB,
                    r.min_free_ram_bytes / MIB
                )));
            }
        }
        Ok(())
    }
}

/// Manager settings (derived from `NanoConfig` + effective profile limits).
#[derive(Debug, Clone)]
pub struct ManagerConfig {
    pub limits: ProfileLimits,
    pub min_free_ram_mb: u64,
    pub unload_idle: Option<Duration>,
    pub device: DevicePreference,
    pub threads: Option<u32>,
    /// `-tb`; `None` = same as `threads`.
    pub threads_batch: Option<u32>,
    /// Context override (capped by the profile); `None` = profile max / model max.
    pub context_tokens: Option<u32>,
    /// `--cache-ram` override; `None` = profile `runtime_cache_ram_mb`.
    pub cache_ram_mb: Option<u64>,
    pub max_vram_mb: Option<u64>,
    pub no_repack: bool,
    pub kv_cache_type: String,
    /// Parallel slots per instance (`-np`); 1 on A/B (ARCHITECTURE §9).
    pub parallel_slots: u32,
    pub load_timeout: Duration,
    pub verify: VerifyPolicy,
    pub allow_remote: bool,
    pub estimator: EstimatorParams,
    /// How long `unload` waits for in-flight generations after cancelling them.
    pub unload_drain: Duration,
    /// Load linked vision projectors (`[vision] enabled`, automatic by RAM budget).
    pub vision: bool,
}

impl ManagerConfig {
    pub fn new(limits: ProfileLimits) -> Self {
        ManagerConfig {
            limits,
            min_free_ram_mb: 128,
            unload_idle: Some(Duration::from_secs(600)),
            device: DevicePreference::Auto,
            threads: None,
            threads_batch: None,
            context_tokens: None,
            cache_ram_mb: None,
            max_vram_mb: None,
            no_repack: true,
            kv_cache_type: "f16".into(),
            parallel_slots: 1,
            load_timeout: Duration::from_secs(120),
            verify: VerifyPolicy::Stat,
            allow_remote: false,
            estimator: EstimatorParams::default(),
            unload_drain: Duration::from_secs(5),
            vision: true,
        }
    }

    pub fn from_config(cfg: &NanoConfig, limits: ProfileLimits) -> Self {
        let r = &cfg.resources;
        let i = &cfg.inference;
        ManagerConfig {
            min_free_ram_mb: r.min_free_ram_mb,
            unload_idle: (r.unload_idle_secs > 0).then(|| Duration::from_secs(r.unload_idle_secs)),
            device: r.device,
            threads: r.threads,
            threads_batch: r.threads_batch,
            context_tokens: i.context_tokens,
            cache_ram_mb: i.cache_ram_mb,
            parallel_slots: i.parallel_slots.unwrap_or(1).min(limits.max_parallel_inference.max(1)),
            max_vram_mb: r.max_vram_mb,
            no_repack: i.no_repack,
            kv_cache_type: i.kv_cache_type.clone(),
            load_timeout: Duration::from_secs(i.load_timeout_secs),
            allow_remote: i.allow_remote,
            vision: cfg.vision.enabled_for_budget(limits.ram_budget_mb),
            estimator: EstimatorParams { vision_max_side_px: cfg.vision.max_side_px, ..EstimatorParams::default() },
            ..ManagerConfig::new(limits)
        }
    }
}

/// A backend plus optional process access.
#[derive(Debug, Clone)]
pub struct BackendEntry {
    pub backend: Arc<dyn InferenceBackend>,
    pub introspect: Option<Arc<dyn ProcessIntrospect>>,
}

impl BackendEntry {
    pub fn new(backend: Arc<dyn InferenceBackend>) -> Self {
        BackendEntry { backend, introspect: None }
    }

    pub fn llama(backend: Arc<crate::llama::LlamaServerBackend>) -> Self {
        BackendEntry { introspect: Some(backend.clone()), backend }
    }
}

#[derive(Debug)]
struct Slot {
    id: ModelId,
    handle: ModelHandle,
    entry: BackendEntry,
    footprint: Mutex<Footprint>,
    limits_key: String,
    local: bool,
    active: AtomicU32,
    leases: AtomicU32,
    unloading: AtomicBool,
    failed: Mutex<Option<String>>,
    last_used: Mutex<Instant>,
    loaded_at: Instant,
    load_ms: u64,
    /// Cancels in-flight generations on a forced unload.
    cancel: CancellationToken,
    /// Loaded with its vision projector (image input works on this instance).
    vision: bool,
}

impl Slot {
    fn touch(&self) {
        if let Ok(mut t) = self.last_used.lock() {
            *t = Instant::now();
        }
    }
    fn idle_for(&self) -> Duration {
        self.last_used.lock().map(|t| t.elapsed()).unwrap_or_default()
    }
    fn is_idle(&self) -> bool {
        self.active.load(Ordering::SeqCst) == 0 && self.leases.load(Ordering::SeqCst) == 0
    }
    fn state(&self) -> ModelState {
        if let Some(e) = self.failed.lock().ok().and_then(|g| g.clone()) {
            return ModelState::Error(e);
        }
        if self.unloading.load(Ordering::SeqCst) {
            ModelState::Unloading
        } else if self.active.load(Ordering::SeqCst) > 0 {
            ModelState::Busy
        } else {
            ModelState::Loaded
        }
    }
    fn pid(&self) -> Option<u32> {
        self.entry.introspect.as_ref()?.pid(&self.handle)
    }
}

/// Public view of a loaded model.
#[derive(Debug, Clone, Serialize)]
pub struct LoadedInfo {
    pub id: ModelId,
    pub backend: String,
    pub state: ModelState,
    pub footprint: Footprint,
    pub limits: RuntimeLimits,
    pub limits_key: String,
    pub load_ms: u64,
    pub loaded_secs: u64,
    pub idle_secs: u64,
    pub active_generations: u32,
    pub leases: u32,
    pub pid: Option<u32>,
    /// Loaded with its vision projector.
    pub vision: bool,
}

/// Registry record + live state.
#[derive(Debug, Clone, Serialize)]
pub struct ModelStatus {
    pub record: ModelRecord,
    pub state: ModelState,
    pub loaded: Option<LoadedInfo>,
    /// What the model can do right now (effective, after global switches).
    pub capabilities: StatusCapabilities,
    /// Vision projector of the model; `None` when none is linked.
    pub vision: Option<VisionStatus>,
}

/// Effective capabilities of a registered model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
pub struct StatusCapabilities {
    /// Image input is accepted: loaded with its projector, or (not loaded) it would be.
    pub vision: bool,
}

/// The linked projector and why image input is (not) available.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct VisionStatus {
    pub projector: String,
    pub projector_bytes: u64,
    /// The per-model switch.
    pub enabled: bool,
    /// `[vision] enabled` resolved for this machine (automatic by RAM budget).
    pub globally_enabled: bool,
    /// The loaded instance differs from the switches: unload/load to apply them.
    pub reload_required: bool,
    /// Why image input is off (`disabled` for the model, `disabled_globally`,
    /// `not_loaded_with_projector`), `None` when it is on.
    pub reason: Option<&'static str>,
}

#[derive(Debug)]
struct Inner {
    cfg: ManagerConfig,
    registry: Arc<ModelRegistry>,
    local: Option<BackendEntry>,
    /// Backend for safetensors / `.jng` models (the Jafari runtime).
    neural: Option<BackendEntry>,
    providers: HashMap<String, BackendEntry>,
    admission: Arc<dyn Admission>,
    snapshots: Arc<dyn SnapshotSource>,
    slots: Mutex<HashMap<ModelId, Arc<Slot>>>,
    /// Model currently being loaded (state `Loading`).
    loading: Mutex<Option<ModelId>>,
    /// Serializes loads, evictions and unloads (admission must see a stable picture).
    load_lock: tokio::sync::Mutex<()>,
    gen_permits: Arc<Semaphore>,
    queued: AtomicU32,
}

/// The Model Manager. Cheap to clone (shared state).
#[derive(Debug, Clone)]
pub struct ModelManager {
    inner: Arc<Inner>,
}

/// Builder for [`ModelManager`].
#[derive(Debug)]
pub struct ModelManagerBuilder {
    cfg: ManagerConfig,
    registry: Arc<ModelRegistry>,
    local: Option<BackendEntry>,
    neural: Option<BackendEntry>,
    providers: HashMap<String, BackendEntry>,
    admission: Arc<dyn Admission>,
    snapshots: Arc<dyn SnapshotSource>,
}

impl ModelManagerBuilder {
    /// Backend for local GGUF models (normally `LlamaServerBackend`).
    pub fn local_backend(mut self, entry: BackendEntry) -> Self {
        self.local = Some(entry);
        self
    }

    /// Backend for safetensors / `.jng` models. The builder starts with the in-process
    /// Jafari runtime ([`crate::neural::NeuralRuntimeBackend`], nothing runs until a model
    /// loads); `None` leaves these formats unloadable.
    pub fn neural_backend(mut self, entry: Option<BackendEntry>) -> Self {
        self.neural = entry;
        self
    }

    /// Backend for endpoint models of provider `name`.
    pub fn provider(mut self, name: impl Into<String>, entry: BackendEntry) -> Self {
        self.providers.insert(name.into(), entry);
        self
    }

    pub fn admission(mut self, a: Arc<dyn Admission>) -> Self {
        self.admission = a;
        self
    }

    pub fn snapshots(mut self, s: Arc<dyn SnapshotSource>) -> Self {
        self.snapshots = s;
        self
    }

    pub fn build(self) -> ModelManager {
        let permits = self.cfg.limits.max_parallel_inference.max(1) as usize;
        ModelManager {
            inner: Arc::new(Inner {
                cfg: self.cfg,
                registry: self.registry,
                local: self.local,
                neural: self.neural,
                providers: self.providers,
                admission: self.admission,
                snapshots: self.snapshots,
                slots: Mutex::new(HashMap::new()),
                loading: Mutex::new(None),
                load_lock: tokio::sync::Mutex::new(()),
                gen_permits: Arc::new(Semaphore::new(permits)),
                queued: AtomicU32::new(0),
            }),
        }
    }
}

/// A shared reference to a loaded model. Holding it prevents eviction; dropping it
/// marks the model as recently used.
#[derive(Debug)]
pub struct ModelLease {
    inner: Arc<Inner>,
    slot: Arc<Slot>,
}

impl Drop for ModelLease {
    fn drop(&mut self) {
        self.slot.touch();
        self.slot.leases.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Runs a future when dropped (decrement counters on every exit path).
struct OnDrop<F: FnMut()>(F);

impl<F: FnMut()> Drop for OnDrop<F> {
    fn drop(&mut self) {
        (self.0)();
    }
}

impl ModelLease {
    pub fn model(&self) -> &ModelId {
        &self.slot.id
    }

    pub fn handle(&self) -> &ModelHandle {
        &self.slot.handle
    }

    /// Generate through the engine-wide bounded queue. The model is `Busy` meanwhile.
    pub async fn generate(
        &self,
        req: GenRequest,
        sink: Option<TokenSink>,
        cancel: CancellationToken,
    ) -> NanoResult<GenOutput> {
        let inner = &self.inner;
        let cap = inner.cfg.limits.queue_capacity.max(1);
        if inner.queued.fetch_add(1, Ordering::SeqCst) >= cap {
            inner.queued.fetch_sub(1, Ordering::SeqCst);
            return Err(NanoError::ResourceExhausted(format!("inference queue is full ({cap} waiting)")));
        }
        let permit = {
            let _dequeue = OnDrop(|| {
                inner.queued.fetch_sub(1, Ordering::SeqCst);
            });
            tokio::select! {
                biased;
                _ = cancel.cancelled() => return Err(NanoError::Cancelled),
                _ = self.slot.cancel.cancelled() => return Err(NanoError::NotReady(format!("`{}` is unloading", self.slot.id))),
                p = inner.gen_permits.clone().acquire_owned() => p.map_err(|_| NanoError::Internal("queue closed".into()))?,
            }
        };
        if let Some(e) = self.slot.failed.lock().ok().and_then(|g| g.clone()) {
            return Err(NanoError::backend(self.slot.handle.backend.clone(), e));
        }
        // Cancel when either the caller or a forced unload asks for it.
        let merged = self.slot.cancel.child_token();
        let link = {
            let (m, c) = (merged.clone(), cancel.clone());
            tokio::spawn(async move {
                tokio::select! {
                    _ = c.cancelled() => m.cancel(),
                    _ = m.cancelled() => {}
                }
            })
        };
        self.slot.active.fetch_add(1, Ordering::SeqCst);
        let res = {
            let _active = OnDrop(|| {
                self.slot.active.fetch_sub(1, Ordering::SeqCst);
                self.slot.touch();
            });
            self.slot.entry.backend.generate(&self.slot.handle, req, sink, merged).await
        };
        link.abort();
        drop(permit);
        if let Err(NanoError::Backend { message, .. }) = &res {
            // A runtime failure: if the instance is unhealthy, surface it as the model state.
            if self.slot.entry.backend.health(&self.slot.handle).await.is_err() {
                if let Ok(mut f) = self.slot.failed.lock() {
                    *f = Some(message.clone());
                }
                let _ = inner.registry.set_last_error(&self.slot.id, Some(message));
            }
        }
        res
    }

    pub async fn tokenize(&self, text: &str) -> NanoResult<Vec<u32>> {
        self.slot.touch();
        self.slot.entry.backend.tokenize(&self.slot.handle, text).await
    }

    pub async fn embed(&self, texts: &[String]) -> NanoResult<Vec<Vec<f32>>> {
        self.slot.touch();
        self.slot.entry.backend.embed(&self.slot.handle, texts).await
    }
}

impl ModelManager {
    pub fn builder(cfg: ManagerConfig, registry: Arc<ModelRegistry>) -> ModelManagerBuilder {
        ModelManagerBuilder {
            cfg,
            registry,
            local: None,
            neural: Some(BackendEntry::new(Arc::new(crate::neural::NeuralRuntimeBackend::new()))),
            providers: HashMap::new(),
            admission: Arc::new(BudgetAdmission),
            snapshots: Arc::new(FixedSnapshot::default()),
        }
    }

    pub fn registry(&self) -> &Arc<ModelRegistry> {
        &self.inner.registry
    }

    pub fn config(&self) -> &ManagerConfig {
        &self.inner.cfg
    }

    /// Requests waiting for a generation slot.
    pub fn queue_depth(&self) -> u32 {
        self.inner.queued.load(Ordering::SeqCst)
    }

    fn slot(&self, id: &ModelId) -> Option<Arc<Slot>> {
        self.inner.slots.lock().ok()?.get(id).cloned()
    }

    fn slots(&self) -> Vec<Arc<Slot>> {
        self.inner.slots.lock().map(|m| m.values().cloned().collect()).unwrap_or_default()
    }

    /// Try to lease an existing slot (lock-free fast path; see the eviction handshake).
    fn try_lease(&self, id: &ModelId) -> Option<ModelLease> {
        let slot = self.slot(id)?;
        if slot.failed.lock().ok()?.is_some() {
            return None;
        }
        slot.leases.fetch_add(1, Ordering::SeqCst);
        if slot.unloading.load(Ordering::SeqCst) {
            slot.leases.fetch_sub(1, Ordering::SeqCst);
            return None;
        }
        slot.touch();
        Some(ModelLease { inner: self.inner.clone(), slot })
    }

    fn entry_for(&self, spec: &ModelSpec) -> NanoResult<BackendEntry> {
        match &spec.source {
            ModelSource::Local { .. } if spec.format.runtime_pending() => self.inner.neural.clone().ok_or_else(|| {
                NanoError::Unsupported(format!(
                    "no backend for {} models is configured (the Jafari runtime is disabled)",
                    spec.format.as_str()
                ))
            }),
            ModelSource::Local { .. } => self
                .inner
                .local
                .clone()
                .ok_or_else(|| NanoError::Unsupported("no local inference backend configured".into())),
            ModelSource::Endpoint { provider, .. } => self
                .inner
                .providers
                .get(provider)
                .cloned()
                .ok_or_else(|| NanoError::NotFound { kind: "provider", id: provider.clone() }),
        }
    }

    /// Explicit runtime limits for `spec` (TD-015): threads, context, slots, prompt cache,
    /// repack, KV type and the resolved device / GPU layers.
    pub fn plan_limits(
        &self,
        spec: &ModelSpec,
        entry: &BackendEntry,
        snap: &ResourceSnapshot,
    ) -> NanoResult<RuntimeLimits> {
        let cfg = &self.inner.cfg;
        let threads = cfg.threads.unwrap_or_else(|| snap.default_threads()).max(1);
        // Config overrides (Phase 9 overlay) never exceed the profile caps.
        let max_ctx = cfg.limits.max_context_tokens.max(256);
        let max_ctx = cfg.context_tokens.map_or(max_ctx, |c| c.clamp(256, max_ctx));
        let ctx = spec.context_length.map_or(max_ctx, |c| c.min(max_ctx)).max(256);
        let mut limits = RuntimeLimits {
            threads,
            threads_batch: cfg.threads_batch.unwrap_or(threads).max(1),
            context_tokens: ctx,
            parallel_slots: cfg.parallel_slots.max(1),
            cache_ram_mb: cfg.cache_ram_mb.unwrap_or(cfg.limits.runtime_cache_ram_mb),
            device: cfg.device,
            gpu_layers: None,
            no_repack: cfg.no_repack,
            kv_cache_type: Some(cfg.kv_cache_type.clone()),
            ram_limit_bytes: None,
            load_timeout_ms: cfg.load_timeout.as_millis() as u64,
        };
        if !matches!(spec.source, ModelSource::Local { .. }) {
            limits.device = DevicePreference::Cpu;
            limits.gpu_layers = Some(0);
            return Ok(limits);
        }
        let cpu_fp = footprint::estimate(spec, &limits, 0, &cfg.estimator);
        let apis = entry.backend.capabilities().gpu_apis;
        let choice = device::select(cfg.device, None, &apis, snap, cfg.max_vram_mb, spec, &cpu_fp)?;
        limits.gpu_layers = Some(choice.gpu_layers);
        limits.device = match choice.gpu {
            Some((i, _)) => DevicePreference::Gpu(i),
            None => DevicePreference::Cpu,
        };
        Ok(limits)
    }

    /// Resolved spec of a registry record (local path re-validated). The projector is
    /// switched off in the copy when vision is disabled globally.
    fn resolved_spec(&self, rec: &ModelRecord) -> NanoResult<ModelSpec> {
        let mut spec = rec.spec.clone();
        if rec.install != InstallMode::Endpoint {
            let path = self.inner.registry.resolve_local_path(rec)?;
            spec.source = ModelSource::Local { path };
        }
        if !self.inner.cfg.vision
            && let Some(p) = spec.projector.as_mut()
        {
            p.enabled = false;
        }
        Ok(spec)
    }

    /// Image input of a record right now (see [`StatusCapabilities::vision`]).
    fn vision_status(
        &self,
        rec: &ModelRecord,
        loaded: Option<&LoadedInfo>,
    ) -> (StatusCapabilities, Option<VisionStatus>) {
        let Some(p) = rec.spec.projector.as_ref() else { return (StatusCapabilities::default(), None) };
        let wanted = rec.spec.vision_ready() && self.inner.cfg.vision;
        let now = match loaded {
            Some(l) => l.vision,
            None => wanted,
        };
        let reason = if now {
            None
        } else if !p.enabled {
            Some("disabled")
        } else if !self.inner.cfg.vision {
            Some("disabled_globally")
        } else {
            Some("not_loaded_with_projector")
        };
        let status = VisionStatus {
            projector: p.file.clone(),
            projector_bytes: p.size_bytes,
            enabled: p.enabled,
            globally_enabled: self.inner.cfg.vision,
            reload_required: loaded.is_some_and(|l| l.vision != wanted),
            reason,
        };
        (StatusCapabilities { vision: now }, Some(status))
    }

    /// Whether `id` accepts images now (loaded with its projector, or would be loaded so).
    pub fn accepts_images(&self, id: &ModelId) -> NanoResult<bool> {
        let rec = self.inner.registry.get(id)?;
        let loaded = self.slot(id).map(|s| self.info(&s));
        Ok(self.vision_status(&rec, loaded.as_ref()).0.vision)
    }

    fn footprint_for(&self, spec: &ModelSpec, entry: &BackendEntry, limits: &RuntimeLimits) -> NanoResult<Footprint> {
        let est = entry.backend.footprint(spec, limits);
        let measured = self.inner.registry.measured_footprint(&spec.id, &footprint::footprint_key(spec, limits))?;
        Ok(footprint::refine(est, measured.as_ref(), limits, &self.inner.cfg.estimator))
    }

    /// Compatibility report for a registered model with the limits the manager would use.
    pub fn compatibility(&self, id: &ModelId) -> NanoResult<CompatibilityReport> {
        let rec = self.inner.registry.get(id)?;
        let spec = self.resolved_spec(&rec)?;
        if spec.format.runtime_pending() && self.inner.neural.is_none() {
            return Ok(self.pending_runtime_report(&rec, &spec));
        }
        let entry = self.entry_for(&spec)?;
        let snap = self.inner.snapshots.snapshot();
        let limits = match self.plan_limits(&spec, &entry, &snap) {
            Ok(l) => l,
            Err(e) => {
                let mut r = entry.backend.compatibility(&spec, &self.fallback_limits(&spec, &snap), &snap);
                r.push_blocker(ReasonDetail::from_error(&e));
                return Ok(r);
            }
        };
        let mut report = entry.backend.compatibility(&spec, &limits, &snap);
        let fp = self.footprint_for(&spec, &entry, &limits)?;
        report.footprint = fp;
        if entry.backend.capabilities().local {
            report.required_ram_bytes = fp.ram_bytes();
            let budget = self.inner.cfg.limits.ram_budget_mb * MIB;
            if fp.ram_bytes() > budget {
                let (need, have) = (fp.ram_bytes() / MIB, budget / MIB);
                report.push_blocker(
                    ReasonDetail::new(
                        "compat.exceeds_ram_budget",
                        format!("exceeds the profile RAM budget: needs ~{need} MiB, budget {have} MiB"),
                    )
                    .with("needed_mib", need)
                    .with("budget_mib", have),
                );
            }
        }
        if let Some(r) = license_blocker(&rec) {
            report.push_blocker(r);
        }
        if !entry.backend.capabilities().local && !self.inner.cfg.allow_remote {
            report.push_blocker(crate::openai::remote_disabled());
        }
        report.compatible = report.blockers.is_empty();
        Ok(report)
    }

    /// Safetensors and `.jng` models when the manager was built without the Jafari
    /// runtime: stored, inspected, merged and converted, never executed. The report says so
    /// instead of guessing a footprint for a runtime that is not there.
    fn pending_runtime_report(&self, rec: &ModelRecord, spec: &ModelSpec) -> CompatibilityReport {
        let snap = self.inner.snapshots.snapshot();
        let mut blockers = vec![
            ReasonDetail::new(
                "compat.runtime_disabled",
                format!(
                    "{} models run on the Jafari runtime, which is disabled here; llama-server needs GGUF",
                    spec.format.as_str()
                ),
            )
            .with("format", spec.format.as_str()),
        ];
        if let Some(r) = license_blocker(rec) {
            blockers.push(r);
        }
        let warnings = vec![ReasonDetail::new(
            "compat.estimate_weights_only",
            "memory estimate is the size of the stored weights only",
        )];
        let weights = spec.size_bytes.unwrap_or(0);
        CompatibilityReport {
            model: spec.id.clone(),
            compatible: false,
            backend: None,
            runtime: Some("nano-runtime (disabled)".into()),
            device: "cpu".into(),
            required_ram_bytes: weights,
            available_ram_bytes: snap.ram_available_bytes,
            required_vram_bytes: 0,
            available_vram_bytes: 0,
            footprint: Footprint { weights_bytes: weights, ..Footprint::default() },
            blockers: ReasonDetail::messages(&blockers),
            warnings: ReasonDetail::messages(&warnings),
            recommended: None,
            blocker_details: blockers,
            warning_details: warnings,
            runtime_plan: None,
        }
    }

    fn fallback_limits(&self, spec: &ModelSpec, snap: &ResourceSnapshot) -> RuntimeLimits {
        let cfg = &self.inner.cfg;
        RuntimeLimits {
            threads: cfg.threads.unwrap_or_else(|| snap.default_threads()).max(1),
            threads_batch: cfg.threads.unwrap_or_else(|| snap.default_threads()).max(1),
            context_tokens: spec
                .context_length
                .map_or(cfg.limits.max_context_tokens, |c| c.min(cfg.limits.max_context_tokens)),
            parallel_slots: 1,
            cache_ram_mb: cfg.limits.runtime_cache_ram_mb,
            device: DevicePreference::Cpu,
            gpu_layers: Some(0),
            no_repack: cfg.no_repack,
            kv_cache_type: Some(cfg.kv_cache_type.clone()),
            ram_limit_bytes: None,
            load_timeout_ms: cfg.load_timeout.as_millis() as u64,
        }
    }

    /// Lease `id`, loading it first if needed. Concurrent callers share one load.
    pub async fn acquire(&self, id: &ModelId, cancel: &CancellationToken) -> NanoResult<ModelLease> {
        if let Some(l) = self.try_lease(id) {
            return Ok(l);
        }
        let _g = tokio::select! {
            _ = cancel.cancelled() => return Err(NanoError::Cancelled),
            g = self.inner.load_lock.lock() => g,
        };
        if let Some(l) = self.try_lease(id) {
            return Ok(l);
        }
        let slot = self.load_locked(id, cancel).await?;
        slot.leases.fetch_add(1, Ordering::SeqCst);
        Ok(ModelLease { inner: self.inner.clone(), slot })
    }

    /// Load `id` (no-op when loaded). Returns its info.
    pub async fn load(&self, id: &ModelId) -> NanoResult<LoadedInfo> {
        let lease = self.acquire(id, &CancellationToken::new()).await?;
        Ok(self.info(&lease.slot))
    }

    /// Acquire + generate in one call.
    pub async fn generate(
        &self,
        id: &ModelId,
        req: GenRequest,
        sink: Option<TokenSink>,
        cancel: CancellationToken,
    ) -> NanoResult<GenOutput> {
        let lease = self.acquire(id, &cancel).await?;
        lease.generate(req, sink, cancel).await
    }

    pub async fn tokenize(&self, id: &ModelId, text: &str) -> NanoResult<Vec<u32>> {
        self.acquire(id, &CancellationToken::new()).await?.tokenize(text).await
    }

    /// The slow path. Caller holds `load_lock`.
    async fn load_locked(&self, id: &ModelId, cancel: &CancellationToken) -> NanoResult<Arc<Slot>> {
        let inner = &self.inner;
        // A failed slot is cleaned up before reloading.
        if let Some(old) = self.slot(id) {
            self.unload_slot(&old).await?;
        }
        let rec = inner.registry.get(id)?;
        match &rec.state {
            ModelState::Ready | ModelState::Error(_) => {}
            ModelState::NotInstalled => {
                return Err(NanoError::NotFound { kind: "installed model", id: id.to_string() });
            }
            other => return Err(NanoError::NotReady(format!("`{id}` is {other:?}"))),
        }
        rec.check_license()?;
        let mut spec = self.resolved_spec(&rec)?;
        if spec.runtime_pending() {
            // Not runnable on the Jafari runtime (decided at registration): say why, and
            // do not mark the model as failed — nothing is wrong with its files.
            let why = match &spec.source {
                ModelSource::Local { path } => crate::neural::model_capabilities(spec.format, path)
                    .err()
                    .unwrap_or_else(|| "its capabilities were not detected; re-register it".into()),
                ModelSource::Endpoint { .. } => "it has no local files".into(),
            };
            return Err(NanoError::Unsupported(format!(
                "`{id}` is a {} model the Jafari runtime does not run: {why}; llama-server needs GGUF",
                spec.format.as_str()
            )));
        }
        let entry = self.entry_for(&spec)?;
        let caps = entry.backend.capabilities();
        if !caps.local && !inner.cfg.allow_remote {
            return Err(NanoError::PermissionDenied(
                "remote providers are disabled (inference.allow_remote = false)".into(),
            ));
        }
        // Integrity before anything else touches the file.
        if rec.install != InstallMode::Endpoint {
            let reg = inner.registry.clone();
            let mid = id.clone();
            let policy = inner.cfg.verify;
            tokio::task::spawn_blocking(move || reg.verify(&mid, policy))
                .await
                .map_err(|e| NanoError::Internal(format!("verify task: {e}")))??;
        }
        // The projector too; a missing or changed one loads the model without vision
        // (text still works) and says why.
        if spec.vision_ready() {
            let reg = inner.registry.clone();
            let r = rec.clone();
            let checked = tokio::task::spawn_blocking(move || reg.verified_projector(&r))
                .await
                .map_err(|e| NanoError::Internal(format!("verify task: {e}")))?;
            match checked {
                Ok(Some(path)) => {
                    if let Some(p) = spec.projector.as_mut() {
                        p.path = path;
                    }
                }
                Ok(None) => {}
                Err(e) => {
                    tracing::warn!(model = %id, "loading without vision: {e}");
                    let _ = inner.registry.set_last_error(id, Some(&format!("vision projector: {e}")));
                    if let Some(p) = spec.projector.as_mut() {
                        p.enabled = false;
                    }
                }
            }
        }
        let mut snap = inner.snapshots.snapshot();
        let limits = self.plan_limits(&spec, &entry, &snap)?;
        let fp = self.footprint_for(&spec, &entry, &limits)?;

        // Admission control *before* starting a process; evict LRU idle models if needed.
        loop {
            let (in_use, loaded) = self.accounted();
            let req = AdmissionRequest {
                model: id,
                footprint: fp,
                local: caps.local,
                in_use_bytes: in_use,
                loaded_models: loaded,
                snapshot: &snap,
                limits: &inner.cfg.limits,
                min_free_ram_bytes: inner.cfg.min_free_ram_mb * MIB,
            };
            match inner.admission.admit(&req) {
                Ok(()) => break,
                Err(NanoError::ResourceExhausted(msg)) => match self.lru_idle_victim(id) {
                    Some(victim) => {
                        tracing::info!(evict = %victim.id, for_model = %id, "evicting idle model to make room");
                        self.unload_slot(&victim).await?;
                        snap = inner.snapshots.snapshot();
                    }
                    None => return Err(NanoError::ResourceExhausted(msg)),
                },
                Err(e) => return Err(e),
            }
        }

        if let Ok(mut l) = inner.loading.lock() {
            *l = Some(id.clone());
        }
        let _clear = OnDrop(|| {
            if let Ok(mut l) = inner.loading.lock() {
                *l = None;
            }
        });
        let started = Instant::now();
        let handle = match entry.backend.load(&spec, &limits, cancel.clone()).await {
            Ok(h) => h,
            Err(e) => {
                if !matches!(e, NanoError::Cancelled | NanoError::ResourceExhausted(_) | NanoError::Timeout(_)) {
                    let _ = inner.registry.set_state(id, &ModelState::Error(e.to_string()));
                }
                return Err(e);
            }
        };
        let load_ms = started.elapsed().as_millis() as u64;
        if matches!(rec.state, ModelState::Error(_)) {
            let _ = inner.registry.set_state(id, &ModelState::Ready);
        }
        if !(rec.spec.vision_ready() && inner.cfg.vision) || spec.vision_ready() {
            let _ = inner.registry.set_last_error(id, None);
        }
        let key = footprint::footprint_key(&spec, &handle.limits);
        let mut slot_fp = fp;
        if let Some(pid) = entry.introspect.as_ref().and_then(|i| i.pid(&handle))
            && let Some(m) = proc_stats::tree_mem(pid)
        {
            let measured = MeasuredFootprint {
                rss_after_load_bytes: m.rss_bytes,
                peak_rss_bytes: m.hwm_bytes,
                anon_after_load_bytes: m.rss_anon_bytes,
                load_ms,
                samples: 1,
            };
            let _ = inner.registry.record_footprint(id, &key, measured);
            tracing::info!(model = %id, rss_mib = m.rss_bytes / MIB, anon_mib = m.rss_anon_bytes / MIB, load_ms, "model loaded");
            let est = entry.backend.footprint(&spec, &handle.limits);
            let stored = inner.registry.measured_footprint(id, &key).ok().flatten();
            slot_fp = footprint::refine(est, stored.as_ref(), &handle.limits, &inner.cfg.estimator);
        }
        let slot = Arc::new(Slot {
            id: id.clone(),
            handle,
            entry,
            footprint: Mutex::new(slot_fp),
            limits_key: key,
            local: caps.local,
            active: AtomicU32::new(0),
            leases: AtomicU32::new(0),
            unloading: AtomicBool::new(false),
            failed: Mutex::new(None),
            last_used: Mutex::new(Instant::now()),
            loaded_at: Instant::now(),
            load_ms,
            cancel: CancellationToken::new(),
            vision: spec.vision_ready(),
        });
        inner.slots.lock().map_err(|_| NanoError::Internal("slots poisoned".into()))?.insert(id.clone(), slot.clone());
        Ok(slot)
    }

    /// RAM accounted to loaded local models, and the number of loaded models.
    fn accounted(&self) -> (u64, u32) {
        let slots = self.slots();
        let bytes =
            slots.iter().filter(|s| s.local).map(|s| s.footprint.lock().map(|f| f.ram_bytes()).unwrap_or(0)).sum();
        (bytes, slots.len() as u32)
    }

    /// Least recently used idle slot (not `exclude`), claimed for unloading.
    fn lru_idle_victim(&self, exclude: &ModelId) -> Option<Arc<Slot>> {
        let mut candidates: Vec<Arc<Slot>> =
            self.slots().into_iter().filter(|s| &s.id != exclude && s.is_idle()).collect();
        candidates.sort_by_key(|s| std::cmp::Reverse(s.idle_for()));
        candidates.into_iter().find(|s| self.claim_for_unload(s))
    }

    /// Eviction handshake with `try_lease`: set `unloading`, then re-check leases.
    fn claim_for_unload(&self, slot: &Slot) -> bool {
        slot.unloading.store(true, Ordering::SeqCst);
        if slot.leases.load(Ordering::SeqCst) > 0 || slot.active.load(Ordering::SeqCst) > 0 {
            slot.unloading.store(false, Ordering::SeqCst);
            return false;
        }
        true
    }

    /// Unload a slot: cancel in-flight work, drain, record peak RSS, stop the runtime.
    async fn unload_slot(&self, slot: &Arc<Slot>) -> NanoResult<()> {
        slot.unloading.store(true, Ordering::SeqCst);
        slot.cancel.cancel();
        let deadline = Instant::now() + self.inner.cfg.unload_drain;
        while slot.active.load(Ordering::SeqCst) > 0 && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        if let Some(pid) = slot.pid()
            && let Some(m) = proc_stats::tree_mem(pid)
        {
            let peak = MeasuredFootprint { peak_rss_bytes: m.hwm_bytes, samples: 0, ..Default::default() };
            let _ = self.inner.registry.record_footprint(&slot.id, &slot.limits_key, peak);
        }
        let res = slot.entry.backend.unload(&slot.handle).await;
        if let Ok(mut m) = self.inner.slots.lock()
            && m.get(&slot.id).is_some_and(|s| Arc::ptr_eq(s, slot))
        {
            m.remove(&slot.id);
        }
        match res {
            Ok(()) | Err(NanoError::NotFound { .. }) => Ok(()),
            Err(e) => Err(e),
        }
    }

    /// Unload `id`, cancelling its in-flight generations.
    pub async fn unload(&self, id: &ModelId) -> NanoResult<()> {
        let _g = self.inner.load_lock.lock().await;
        let slot = self.slot(id).ok_or_else(|| NanoError::NotFound { kind: "loaded model", id: id.to_string() })?;
        self.unload_slot(&slot).await
    }

    /// Unload every other model, then load `to`.
    pub async fn switch(&self, to: &ModelId) -> NanoResult<LoadedInfo> {
        {
            let _g = self.inner.load_lock.lock().await;
            for s in self.slots().into_iter().filter(|s| &s.id != to) {
                self.unload_slot(&s).await?;
            }
        }
        self.load(to).await
    }

    /// Unload models idle for at least `unload_idle`. Returns the unloaded ids.
    pub async fn unload_idle(&self) -> Vec<ModelId> {
        let Some(limit) = self.inner.cfg.unload_idle else { return Vec::new() };
        let _g = self.inner.load_lock.lock().await;
        let mut out = Vec::new();
        for s in self.slots() {
            if s.is_idle() && s.idle_for() >= limit && self.claim_for_unload(&s) && self.unload_slot(&s).await.is_ok() {
                tracing::info!(model = %s.id, idle_secs = s.idle_for().as_secs(), "unloaded idle model");
                out.push(s.id.clone());
            }
        }
        out
    }

    /// Background task unloading idle models. `None` when idle unload is off.
    pub fn spawn_idle_reaper(&self) -> Option<tokio::task::JoinHandle<()>> {
        let limit = self.inner.cfg.unload_idle?;
        let weak: Weak<Inner> = Arc::downgrade(&self.inner);
        let period = (limit / 4).clamp(Duration::from_millis(50), Duration::from_secs(30));
        Some(tokio::spawn(async move {
            loop {
                tokio::time::sleep(period).await;
                let Some(inner) = weak.upgrade() else { return };
                ModelManager { inner }.unload_idle().await;
            }
        }))
    }

    /// Unload everything (daemon shutdown).
    pub async fn shutdown(&self) {
        let _g = self.inner.load_lock.lock().await;
        for s in self.slots() {
            if let Err(e) = self.unload_slot(&s).await {
                tracing::warn!(model = %s.id, "unload at shutdown failed: {e}");
            }
        }
    }

    fn info(&self, s: &Slot) -> LoadedInfo {
        LoadedInfo {
            id: s.id.clone(),
            backend: s.handle.backend.clone(),
            state: s.state(),
            footprint: s.footprint.lock().map(|f| *f).unwrap_or_default(),
            limits: s.handle.limits.clone(),
            limits_key: s.limits_key.clone(),
            load_ms: s.load_ms,
            loaded_secs: s.loaded_at.elapsed().as_secs(),
            idle_secs: s.idle_for().as_secs(),
            active_generations: s.active.load(Ordering::SeqCst),
            leases: s.leases.load(Ordering::SeqCst),
            pid: s.pid(),
            vision: s.vision,
        }
    }

    /// Registry + live state of one model.
    pub fn status(&self, id: &ModelId) -> NanoResult<ModelStatus> {
        let record = self.inner.registry.get(id)?;
        let state = self.state(id)?;
        let loaded = self.slot(id).map(|s| self.info(&s));
        let (capabilities, vision) = self.vision_status(&record, loaded.as_ref());
        Ok(ModelStatus { record, state, loaded, capabilities, vision })
    }

    /// Live state: runtime state when loaded/loading, else the registry state.
    pub fn state(&self, id: &ModelId) -> NanoResult<ModelState> {
        if self.inner.loading.lock().ok().and_then(|l| l.clone()).as_ref() == Some(id) {
            return Ok(ModelState::Loading);
        }
        if let Some(s) = self.slot(id) {
            return Ok(s.state());
        }
        Ok(self.inner.registry.get(id)?.state)
    }

    pub fn loaded(&self) -> Vec<LoadedInfo> {
        let mut v: Vec<LoadedInfo> = self.slots().iter().map(|s| self.info(s)).collect();
        v.sort_by(|a, b| a.id.cmp(&b.id));
        v
    }

    /// Registry + live state of every model.
    pub fn list(&self) -> NanoResult<Vec<ModelStatus>> {
        self.inner
            .registry
            .list()?
            .into_iter()
            .map(|record| {
                let state = self.state(&record.spec.id)?;
                let loaded = self.slot(&record.spec.id).map(|s| self.info(&s));
                let (capabilities, vision) = self.vision_status(&record, loaded.as_ref());
                Ok(ModelStatus { record, state, loaded, capabilities, vision })
            })
            .collect()
    }
}

/// `compat.license_not_accepted` when the model's license needs an acceptance that is not
/// recorded (the text is the `check_license` error).
fn license_blocker(rec: &ModelRecord) -> Option<ReasonDetail> {
    let e = rec.check_license().err()?;
    let license = rec.spec.license.as_ref().map_or_else(String::new, |l| l.name.clone());
    Some(ReasonDetail {
        code: "compat.license_not_accepted".into(),
        message: e.to_string(),
        params: [("model".to_string(), rec.spec.id.to_string()), ("license".to_string(), license)].into(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mock::{MockBackend, MockConfig};
    use crate::registry::ImportOptions;
    use crate::testing::write_synthetic_model;
    use nano_core::{GenParams, Message, NeuralTier};

    fn limits(budget_mb: u64, models: u32, parallel: u32, queue: u32) -> ProfileLimits {
        ProfileLimits {
            ram_budget_mb: budget_mb,
            max_loaded_models: models,
            max_parallel_inference: parallel,
            max_context_tokens: 2048,
            queue_capacity: queue,
            max_neural_tier: NeuralTier::Deep,
            runtime_cache_ram_mb: 0,
        }
    }

    fn snapshot(avail_mb: u64) -> ResourceSnapshot {
        ResourceSnapshot {
            host_ram_total_bytes: 8192 * MIB,
            ram_available_bytes: avail_mb * MIB,
            logical_cores: 4,
            physical_cores: 2,
            affinity_cores: 4,
            ..Default::default()
        }
    }

    struct Fixture {
        _tmp: tempfile::TempDir,
        mgr: ModelManager,
        mock: Arc<MockBackend>,
        ids: Vec<ModelId>,
    }

    fn fixture(pl: ProfileLimits, avail_mb: u64, mock_cfg: MockConfig, n_models: usize) -> Fixture {
        let tmp = tempfile::tempdir().unwrap();
        let reg = Arc::new(ModelRegistry::open_in_memory(&tmp.path().join("models"), &[]).unwrap());
        let mut ids = Vec::new();
        for i in 0..n_models {
            let src = write_synthetic_model(tmp.path(), &format!("m{i}.gguf"));
            ids.push(reg.add_local(&src, &ImportOptions::default()).unwrap().spec.id);
        }
        let mock = Arc::new(MockBackend::new(mock_cfg));
        let mut cfg = ManagerConfig::new(pl);
        cfg.unload_idle = Some(Duration::from_millis(200));
        cfg.min_free_ram_mb = 0;
        let mgr = ModelManager::builder(cfg, reg)
            .local_backend(BackendEntry::new(mock.clone()))
            .snapshots(Arc::new(FixedSnapshot(snapshot(avail_mb))))
            .build();
        Fixture { _tmp: tmp, mgr, mock, ids }
    }

    fn req(text: &str) -> GenRequest {
        GenRequest {
            messages: vec![Message::user(text)],
            prompt: None,
            params: GenParams::default(),
            json_schema: None,
            cache_prompt: false,
        }
    }

    #[test]
    fn config_overrides_reach_runtime_limits_within_caps() {
        let mut nc = NanoConfig::default();
        nc.resources.threads_batch = Some(3);
        nc.inference.context_tokens = Some(100_000); // above the profile cap → clamped
        nc.inference.cache_ram_mb = Some(64);
        nc.inference.parallel_slots = Some(8); // above max_parallel_inference → clamped
        let cfg = ManagerConfig::from_config(&nc, limits(4000, 1, 2, 8));
        assert_eq!(cfg.parallel_slots, 2);
        let tmp = tempfile::tempdir().unwrap();
        let reg = Arc::new(ModelRegistry::open_in_memory(&tmp.path().join("models"), &[]).unwrap());
        let src = write_synthetic_model(tmp.path(), "m.gguf");
        let rec = reg.add_local(&src, &ImportOptions::default()).unwrap();
        let entry = BackendEntry::new(Arc::new(MockBackend::new(MockConfig::default())));
        let mgr = ModelManager::builder(cfg, reg)
            .local_backend(entry.clone())
            .snapshots(Arc::new(FixedSnapshot(snapshot(8000))))
            .build();
        let spec = mgr.resolved_spec(&rec).unwrap();
        let l = mgr.plan_limits(&spec, &entry, &snapshot(8000)).unwrap();
        assert_eq!(l.threads_batch, 3);
        assert_eq!(l.cache_ram_mb, 64);
        assert_eq!(l.parallel_slots, 2);
        assert!(l.context_tokens <= 2048, "context override must not exceed the profile cap");
    }

    #[tokio::test]
    async fn concurrent_requests_share_one_instance() {
        let f = fixture(limits(4000, 1, 2, 8), 8000, MockConfig::default(), 1);
        let id = f.ids[0].clone();
        let mut tasks = Vec::new();
        for _ in 0..4 {
            let (m, id) = (f.mgr.clone(), id.clone());
            tasks.push(tokio::spawn(async move { m.generate(&id, req("hi"), None, CancellationToken::new()).await }));
        }
        for t in tasks {
            t.await.unwrap().unwrap();
        }
        assert_eq!(f.mock.counters.loads.load(Ordering::SeqCst), 1, "one load for all requests");
        assert_eq!(f.mock.counters.generations.load(Ordering::SeqCst), 4);
        assert!(f.mock.counters.max_active.load(Ordering::SeqCst) <= 2, "bounded by max_parallel_inference");
        assert_eq!(f.mgr.state(&id).unwrap(), ModelState::Loaded);
    }

    #[tokio::test]
    async fn busy_state_during_generation() {
        let cfg = MockConfig { token_delay: Duration::from_millis(30), ..Default::default() };
        let f = fixture(limits(4000, 1, 1, 8), 8000, cfg, 1);
        let id = f.ids[0].clone();
        let lease = f.mgr.acquire(&id, &CancellationToken::new()).await.unwrap();
        let m = f.mgr.clone();
        let id2 = id.clone();
        let gen_task = tokio::spawn(async move { lease.generate(req("hi"), None, CancellationToken::new()).await });
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(m.state(&id2).unwrap(), ModelState::Busy);
        gen_task.await.unwrap().unwrap();
        assert_eq!(m.state(&id2).unwrap(), ModelState::Loaded);
    }

    #[tokio::test]
    async fn over_budget_is_rejected_before_start() {
        // Mock footprint is 140 MiB; budget 100 MiB.
        let f = fixture(limits(100, 1, 1, 8), 8000, MockConfig::default(), 1);
        let e = f.mgr.load(&f.ids[0]).await.unwrap_err();
        assert!(matches!(e, NanoError::ResourceExhausted(_)), "{e}");
        assert_eq!(f.mock.counters.loads.load(Ordering::SeqCst), 0, "no load attempted");
        // Available RAM too small (budget fine).
        let f = fixture(limits(4000, 1, 1, 8), 100, MockConfig::default(), 1);
        assert!(matches!(f.mgr.load(&f.ids[0]).await, Err(NanoError::ResourceExhausted(_))));
        assert_eq!(f.mock.counters.loads.load(Ordering::SeqCst), 0);
        let report = f.mgr.compatibility(&f.ids[0]).unwrap();
        assert!(!report.compatible);
        crate::reasons::assert_report(&report);
        assert!(report.blocker_details.iter().any(|d| d.code == "compat.mock_insufficient_ram"), "{report:?}");
    }

    #[tokio::test]
    async fn lru_eviction_within_max_loaded_models() {
        let f = fixture(limits(4000, 2, 1, 8), 8000, MockConfig::default(), 3);
        f.mgr.load(&f.ids[0]).await.unwrap();
        tokio::time::sleep(Duration::from_millis(5)).await;
        f.mgr.load(&f.ids[1]).await.unwrap();
        // Touch model 0 so model 1 is the LRU.
        f.mgr.generate(&f.ids[0], req("x"), None, CancellationToken::new()).await.unwrap();
        f.mgr.load(&f.ids[2]).await.unwrap();
        let loaded: Vec<ModelId> = f.mgr.loaded().into_iter().map(|i| i.id).collect();
        assert_eq!(loaded.len(), 2);
        assert!(loaded.contains(&f.ids[0]) && loaded.contains(&f.ids[2]), "{loaded:?}");
        assert_eq!(f.mock.counters.unloads.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn leased_model_is_not_evicted() {
        let f = fixture(limits(4000, 1, 1, 8), 8000, MockConfig::default(), 2);
        let lease = f.mgr.acquire(&f.ids[0], &CancellationToken::new()).await.unwrap();
        let e = f.mgr.load(&f.ids[1]).await.unwrap_err();
        assert!(matches!(e, NanoError::ResourceExhausted(_)), "{e}");
        drop(lease);
        f.mgr.load(&f.ids[1]).await.unwrap();
        assert_eq!(f.mgr.loaded().len(), 1);
    }

    #[tokio::test]
    async fn queue_capacity_rejects_excess() {
        let cfg = MockConfig { token_delay: Duration::from_millis(20), ..Default::default() };
        let f = fixture(limits(4000, 1, 1, 1), 8000, cfg, 1);
        let id = f.ids[0].clone();
        f.mgr.load(&id).await.unwrap();
        let mut tasks = Vec::new();
        for _ in 0..3 {
            let (m, id) = (f.mgr.clone(), id.clone());
            tasks.push(tokio::spawn(async move { m.generate(&id, req("hi"), None, CancellationToken::new()).await }));
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let results: Vec<_> = futures_util::future::join_all(tasks).await.into_iter().map(|r| r.unwrap()).collect();
        let rejected = results.iter().filter(|r| matches!(r, Err(NanoError::ResourceExhausted(_)))).count();
        assert!(rejected >= 1, "{results:?}");
        assert!(results.iter().any(|r| r.is_ok()));
    }

    #[tokio::test]
    async fn idle_unload_and_switch() {
        let f = fixture(limits(4000, 2, 1, 8), 8000, MockConfig::default(), 2);
        f.mgr.load(&f.ids[0]).await.unwrap();
        let reaper = f.mgr.spawn_idle_reaper().unwrap();
        tokio::time::sleep(Duration::from_millis(500)).await;
        assert!(f.mgr.loaded().is_empty(), "idle model unloaded");
        reaper.abort();
        f.mgr.load(&f.ids[0]).await.unwrap();
        f.mgr.switch(&f.ids[1]).await.unwrap();
        let loaded: Vec<ModelId> = f.mgr.loaded().into_iter().map(|i| i.id).collect();
        assert_eq!(loaded, vec![f.ids[1].clone()]);
        f.mgr.shutdown().await;
        assert!(f.mgr.loaded().is_empty());
        assert_eq!(f.mgr.state(&f.ids[1]).unwrap(), ModelState::Ready);
    }

    #[tokio::test]
    async fn unload_cancels_in_flight_generation() {
        let cfg = MockConfig { token_delay: Duration::from_millis(50), ..Default::default() };
        let f = fixture(limits(4000, 1, 1, 8), 8000, cfg, 1);
        let id = f.ids[0].clone();
        let (m, id2) = (f.mgr.clone(), id.clone());
        let t = tokio::spawn(async move { m.generate(&id2, req("hi"), None, CancellationToken::new()).await });
        tokio::time::sleep(Duration::from_millis(80)).await;
        f.mgr.unload(&id).await.unwrap();
        assert!(matches!(t.await.unwrap(), Err(NanoError::Cancelled)));
        assert!(matches!(f.mgr.unload(&id).await, Err(NanoError::NotFound { .. })));
    }

    #[tokio::test]
    async fn license_and_integrity_gate_loading() {
        let f = fixture(limits(4000, 1, 1, 8), 8000, MockConfig::default(), 1);
        let id = f.ids[0].clone();
        // Tamper with the file: a full verify refuses to load.
        let rec = f.mgr.registry().get(&id).unwrap();
        let path = rec.path.unwrap();
        let mut bytes = std::fs::read(&path).unwrap();
        bytes.push(0);
        std::fs::write(&path, bytes).unwrap();
        assert!(matches!(f.mgr.load(&id).await, Err(NanoError::Integrity(_))));
        assert_eq!(f.mock.counters.loads.load(Ordering::SeqCst), 0);

        let f = fixture(limits(4000, 1, 1, 8), 8000, MockConfig::default(), 0);
        let src = write_synthetic_model(f._tmp.path(), "gemma-like.gguf");
        let opts = ImportOptions {
            license: Some(nano_core::License {
                spdx: None,
                name: "Gemma Terms of Use".into(),
                requires_acceptance: true,
            }),
            ..Default::default()
        };
        let id = f.mgr.registry().add_local(&src, &opts).unwrap().spec.id;
        assert!(matches!(f.mgr.load(&id).await, Err(NanoError::PermissionDenied(_))));
        f.mgr.registry().accept_license(&id, true).unwrap();
        f.mgr.load(&id).await.unwrap();
    }

    #[tokio::test]
    async fn crashed_runtime_surfaces_error_and_reloads() {
        let f = fixture(limits(4000, 1, 1, 8), 8000, MockConfig::default(), 1);
        let id = f.ids[0].clone();
        let lease = f.mgr.acquire(&id, &CancellationToken::new()).await.unwrap();
        f.mock.crash(lease.handle());
        let e = lease.generate(req("x"), None, CancellationToken::new()).await.unwrap_err();
        assert!(matches!(e, NanoError::Backend { .. }));
        assert!(matches!(f.mgr.state(&id).unwrap(), ModelState::Error(_)));
        assert!(f.mgr.registry().get(&id).unwrap().last_error.is_some());
        drop(lease);
        // Next acquire replaces the failed instance.
        f.mgr.generate(&id, req("x"), None, CancellationToken::new()).await.unwrap();
        assert_eq!(f.mock.counters.loads.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn budget_admission_rules() {
        let snap = snapshot(1000);
        let pl = limits(1000, 1, 1, 1);
        let id = ModelId::new("m");
        let fp = Footprint { weights_bytes: 600 * MIB, ..Default::default() };
        let mk = |in_use: u64, loaded: u32, local: bool| AdmissionRequest {
            model: &id,
            footprint: fp,
            local,
            in_use_bytes: in_use,
            loaded_models: loaded,
            snapshot: &snap,
            limits: &pl,
            min_free_ram_bytes: 128 * MIB,
        };
        assert!(BudgetAdmission.admit(&mk(0, 0, true)).is_ok());
        assert!(BudgetAdmission.admit(&mk(500 * MIB, 0, true)).is_err());
        assert!(BudgetAdmission.admit(&mk(0, 1, true)).is_err());
        assert!(BudgetAdmission.admit(&mk(900 * MIB, 0, false)).is_ok(), "remote RAM is not ours");
    }
}
