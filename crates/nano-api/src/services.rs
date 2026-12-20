//! Everything the API serves from, built once per daemon (TD-007: one process, one model
//! instance; CLI and Desktop are clients).
//!
//! Cheap parts open at start: config, resource profile, the model registry and manager,
//! the llama.cpp backend (probing the runtime, no model loaded). Expensive parts open on
//! first use so an idle daemon stays small: the static embedder (~64 MB table), the
//! knowledge store, the memory store and the cache engine. When an [`Engine`] is attached,
//! its cache and memory are the ones reported (they see the real traffic).

use crate::engine::Engine;
use nano_core::{HardwareProfile, NanoConfig, NanoError, NanoResult, ProfileLimits, ResourceSnapshot};
use nano_infer::{
    BackendEntry, LlamaServerBackend, LlamaServerConfig, ManagerConfig, ModelManager, ModelRegistry,
    OpenAiCompatBackend, OpenAiCompatConfig, SnapshotSource,
};
use nano_knowledge::{KnowledgeStore, PdfExtractor, StoreOptions};
use nano_memory::{CacheEngine, MemoryStore, Storage, SystemClock};
use nano_specialist::StaticEmbedder;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};
use std::time::Duration;
use tokio::sync::OnceCell;

/// Live resource snapshots for admission control (re-detected per model load).
#[derive(Debug, Clone, Copy, Default)]
pub struct LiveSnapshots;

impl SnapshotSource for LiveSnapshots {
    fn snapshot(&self) -> ResourceSnapshot {
        nano_resources::detect()
    }
}

/// Wiring that does not come from `config.toml`.
#[derive(Default)]
pub struct ServicesOptions {
    /// PDF extraction for knowledge ingestion. `None` = from `knowledge.*` config with the
    /// default worker next to the executable. The CLI passes `jafari-nano __pdf-worker`.
    pub pdf: Option<PdfExtractor>,
    /// Replace the local backend (tests: `MockBackend`). `None` = probe llama.cpp in
    /// `inference.runtime_dir`.
    pub local_backend: Option<BackendEntry>,
    /// Resource snapshots for admission. `None` = [`LiveSnapshots`].
    pub snapshots: Option<Arc<dyn SnapshotSource>>,
    /// Use an in-memory registry instead of `nano.db` (tests).
    pub in_memory_registry: bool,
    /// Config file and value sources for `GET /api/v1/config` (the CLI passes its
    /// `LoadedConfig`; empty otherwise).
    pub config_origin: Option<crate::admin::ConfigOrigin>,
}

impl std::fmt::Debug for ServicesOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ServicesOptions")
            .field("pdf", &self.pdf)
            .field("local_backend", &self.local_backend.as_ref().map(|b| b.backend.id().to_string()))
            .field("in_memory_registry", &self.in_memory_registry)
            .field("config_origin", &self.config_origin.as_ref().map(|o| &o.file))
            .finish()
    }
}

/// Shared services of one daemon (or one in-process CLI run).
#[derive(Debug)]
pub struct Services {
    pub config: Arc<NanoConfig>,
    /// Device class (configured or detected) and effective limits.
    pub hardware: HardwareProfile,
    pub limits: ProfileLimits,
    pub models: ModelManager,
    /// The llama.cpp backend when a usable runtime was found.
    pub llama: Option<Arc<LlamaServerBackend>>,
    /// Id of the local backend (`llama-server`, `mock`) or `None`.
    pub local_backend: Option<String>,
    /// Why there is no local backend (shown by `/ready`, `runtimes status`, `doctor`).
    pub runtime_note: Option<String>,
    /// Hub, downloads, license decisions, genome/fusion operations (ТЗ-3).
    pub platform: Arc<crate::platform::Platform>,
    engine: OnceLock<Arc<dyn Engine>>,
    /// Snapshot source passed in [`ServicesOptions::snapshots`] (tests); the orchestrator
    /// uses it too so routing sees the same resources as admission.
    custom_snapshots: Option<Arc<dyn SnapshotSource>>,
    config_origin: crate::admin::ConfigOrigin,
    pdf: PdfExtractor,
    embedder: OnceCell<Option<Arc<StaticEmbedder>>>,
    knowledge: OnceCell<Arc<KnowledgeStore>>,
    memory: OnceCell<Arc<MemoryStore>>,
    cache: OnceCell<Arc<CacheEngine>>,
}

impl Services {
    /// Open the cheap parts. Does not load any model or the embedder.
    pub fn open(config: NanoConfig, opts: ServicesOptions) -> NanoResult<Services> {
        ensure_tls_provider();
        let data_dir = config.data_dir();
        std::fs::create_dir_all(&data_dir)?;
        let custom_snapshots = opts.snapshots.clone();
        let snapshots: Arc<dyn SnapshotSource> = opts.snapshots.unwrap_or_else(|| Arc::new(LiveSnapshots));
        let snap = snapshots.snapshot();
        let (hardware, limits) = config.effective_limits(snap.hardware_profile());

        let allowed = library_dirs(&config);
        let registry = Arc::new(if opts.in_memory_registry {
            ModelRegistry::open_in_memory(&config.models_dir(), &allowed)?
        } else {
            ModelRegistry::open(&config.db_path(), &config.models_dir(), &allowed)?
        });

        let mut runtime_note = None;
        let mut llama = None;
        let local = match opts.local_backend {
            Some(entry) => Some(entry),
            None => {
                let mut lc = LlamaServerConfig::from_config(&config);
                lc.state_dir = Some(data_dir.join("run"));
                match LlamaServerBackend::new(lc) {
                    Ok(b) => {
                        let b = Arc::new(b);
                        llama = Some(b.clone());
                        Some(BackendEntry::llama(b))
                    }
                    Err(e) => {
                        runtime_note = Some(format!(
                            "no usable llama.cpp runtime: {e} (GGUF models cannot load; safetensors and .jng \
                             models of supported architectures run on the Jafari runtime)"
                        ));
                        tracing::warn!("{}", runtime_note.as_deref().unwrap_or_default());
                        None
                    }
                }
            }
        };
        let local_backend = local.as_ref().map(|e| e.backend.id().to_string());

        let mut builder =
            ModelManager::builder(ManagerConfig::from_config(&config, limits), registry.clone()).snapshots(snapshots);
        if let Some(entry) = local {
            builder = builder.local_backend(entry);
        }
        for p in &config.inference.providers {
            match OpenAiCompatBackend::new(OpenAiCompatConfig::new(p.clone(), config.inference.allow_remote)) {
                Ok(b) => {
                    builder = builder.provider(p.name.clone(), BackendEntry::new(Arc::new(b)));
                    for m in &p.models {
                        let id = nano_core::ModelId::new(format!("{}/{m}", p.name));
                        if registry.get(&id).is_err()
                            && let Err(e) = registry.register_endpoint(p, m)
                        {
                            tracing::warn!(provider = %p.name, model = %m, "cannot register provider model: {e}");
                        }
                    }
                }
                Err(e) => tracing::warn!(provider = %p.name, "provider disabled: {e}"),
            }
        }
        let models = builder.build();
        let config = Arc::new(config);
        let platform = Arc::new(crate::platform::Platform::new(config.clone(), registry.clone())?);

        let pdf = opts.pdf.unwrap_or_else(|| pdf_from_config(&config, None));
        Ok(Services {
            config,
            platform,
            hardware,
            limits,
            models,
            llama,
            local_backend,
            runtime_note,
            engine: OnceLock::new(),
            custom_snapshots,
            config_origin: opts.config_origin.unwrap_or_default(),
            pdf,
            embedder: OnceCell::new(),
            knowledge: OnceCell::new(),
            memory: OnceCell::new(),
            cache: OnceCell::new(),
        })
    }

    /// Attach the orchestrator (once). Must happen before the router is built for the
    /// engine routes to be mounted.
    pub fn set_engine(&self, engine: Arc<dyn Engine>) -> NanoResult<()> {
        self.engine.set(engine).map_err(|_| NanoError::Internal("engine already attached".into()))
    }

    pub fn engine(&self) -> Option<&Arc<dyn Engine>> {
        self.engine.get()
    }

    /// Where the configuration came from (file, per-key sources, CLI flags).
    pub fn config_origin(&self) -> &crate::admin::ConfigOrigin {
        &self.config_origin
    }

    pub(crate) fn custom_snapshots(&self) -> Option<Arc<dyn SnapshotSource>> {
        self.custom_snapshots.clone()
    }

    pub fn data_dir(&self) -> PathBuf {
        self.config.data_dir()
    }

    pub fn bench_dir(&self) -> PathBuf {
        self.config.bench.results_dir.clone().unwrap_or_else(|| self.data_dir().join("bench"))
    }

    /// The static embedder, loaded on first use. `Ok(None)` when none is installed or the
    /// configured embedder is not the built-in static one.
    pub async fn embedder(&self) -> NanoResult<Option<Arc<StaticEmbedder>>> {
        let cfg = self.config.clone();
        self.embedder
            .get_or_try_init(|| async move {
                tokio::task::spawn_blocking(move || load_embedder(&cfg))
                    .await
                    .map_err(|e| NanoError::Internal(format!("embedder loader panicked: {e}")))?
            })
            .await
            .cloned()
    }

    /// [`embedder`](Self::embedder) for synchronous wiring (the orchestrator's semantic
    /// cache). Loads on the calling thread when not loaded yet.
    pub fn embedder_blocking(&self) -> NanoResult<Option<Arc<StaticEmbedder>>> {
        if let Some(e) = self.embedder.get() {
            return Ok(e.clone());
        }
        let e = load_embedder(&self.config)?;
        // Err = loaded concurrently by `embedder()`; either value is the same embedder.
        let _ = self.embedder.set(e.clone());
        Ok(self.embedder.get().cloned().unwrap_or(e))
    }

    /// `static:<dir>` id of the installed embedder without loading it.
    pub fn embedder_id_hint(&self) -> Option<String> {
        if self.config.knowledge.embedder != "static" {
            return None;
        }
        let dir = StaticEmbedder::resolve_dir(self.config.knowledge.embedder_path.as_deref(), Some(&self.data_dir()))?;
        if !dir.join("model.safetensors").is_file() {
            return None;
        }
        Some(format!("static:{}", dir.file_name()?.to_string_lossy()))
    }

    /// The knowledge store (opens the embedder first, if any).
    pub async fn knowledge(&self) -> NanoResult<Arc<KnowledgeStore>> {
        let embedder = self.embedder().await?;
        let cfg = self.config.clone();
        let pdf = self.pdf.clone();
        self.knowledge
            .get_or_try_init(|| async move {
                tokio::task::spawn_blocking(move || {
                    let emb = embedder.map(|e| e as Arc<dyn nano_core::Embedder>);
                    let opts = StoreOptions { pdf, ..StoreOptions::default() };
                    KnowledgeStore::open(&cfg.db_path(), cfg.knowledge.clone(), emb, opts).map(Arc::new)
                })
                .await
                .map_err(|e| NanoError::Internal(format!("knowledge store opener panicked: {e}")))?
            })
            .await
            .cloned()
    }

    /// The knowledge store if something already opened it (periodic cleanup must not open
    /// the store and load the embedder just to find nothing to delete).
    pub fn knowledge_if_open(&self) -> Option<Arc<KnowledgeStore>> {
        self.knowledge.get().cloned()
    }

    /// The memory store (the engine's when attached).
    pub async fn memory(&self) -> NanoResult<Arc<MemoryStore>> {
        if let Some(m) = self.engine().and_then(|e| e.memory()) {
            return Ok(m);
        }
        let cfg = self.config.clone();
        self.memory
            .get_or_try_init(|| async move {
                tokio::task::spawn_blocking(move || {
                    let storage = Storage::open(&cfg.db_path())?;
                    Ok(Arc::new(MemoryStore::new(&cfg.memory, storage, Arc::new(SystemClock))))
                })
                .await
                .map_err(|e| NanoError::Internal(format!("memory opener panicked: {e}")))?
            })
            .await
            .cloned()
    }

    /// The cache engine (the engine's when attached). Without an engine the counters only
    /// cover this process, which does not serve from the cache.
    pub async fn cache(&self) -> NanoResult<(Arc<CacheEngine>, bool)> {
        if let Some(c) = self.engine().and_then(|e| e.cache()) {
            return Ok((c, true));
        }
        let cfg = self.config.clone();
        let c = self
            .cache
            .get_or_try_init(|| async move {
                tokio::task::spawn_blocking(move || {
                    let storage = Storage::open(&cfg.db_path())?;
                    CacheEngine::new(&cfg.cache, Some(storage), Arc::new(SystemClock)).map(Arc::new)
                })
                .await
                .map_err(|e| NanoError::Internal(format!("cache opener panicked: {e}")))?
            })
            .await
            .cloned()?;
        Ok((c, false))
    }

    /// Already-open cache engine without opening one (for `/metrics`).
    pub fn cache_if_open(&self) -> Option<Arc<CacheEngine>> {
        self.engine().and_then(|e| e.cache()).or_else(|| self.cache.get().cloned())
    }

    /// Stop the engine (cancels what is in flight), then unload every model (daemon shutdown).
    pub async fn shutdown(&self) {
        if let Some(e) = self.engine() {
            e.shutdown().await;
        }
        self.platform.shutdown().await;
        self.models.shutdown().await;
    }
}

/// `inference.allowed_dirs` plus the download directory (created when configured), the
/// directories the library may use besides the models directory.
pub fn library_dirs(config: &NanoConfig) -> Vec<PathBuf> {
    let mut dirs = config.inference.allowed_dirs.clone();
    if let Some(d) = &config.downloads.dir {
        if let Err(e) = std::fs::create_dir_all(d) {
            tracing::warn!("cannot create downloads.dir {}: {e}", d.display());
        }
        dirs.push(d.clone());
    }
    dirs
}

fn load_embedder(cfg: &NanoConfig) -> NanoResult<Option<Arc<StaticEmbedder>>> {
    if cfg.knowledge.embedder != "static" {
        tracing::warn!(embedder = %cfg.knowledge.embedder, "only the built-in static embedder is supported");
        return Ok(None);
    }
    let Some(dir) = StaticEmbedder::resolve_dir(cfg.knowledge.embedder_path.as_deref(), Some(&cfg.data_dir())) else {
        tracing::info!("no static embedder installed: embeddings unavailable, knowledge search is BM25-only");
        return Ok(None);
    };
    let t0 = std::time::Instant::now();
    let e = StaticEmbedder::load(&dir)?;
    tracing::info!(id = %nano_core::Embedder::id(&e), ms = t0.elapsed().as_millis() as u64, "static embedder loaded");
    Ok(Some(Arc::new(e)))
}

/// PDF extraction settings from `knowledge.*`. `worker` = program + args of the PDF worker
/// (the CLI passes its own executable with `__pdf-worker`); `None` = `nano-pdf-worker`
/// next to the current executable.
/// Install the ring rustls provider once (no-op when one is installed). Called by
/// [`Services::open`]; embedders that create reqwest clients before it can call it too.
pub fn ensure_tls_provider() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if rustls::crypto::CryptoProvider::get_default().is_none() {
            // Err = another thread installed one first; a provider exists either way.
            let _ = rustls::crypto::ring::default_provider().install_default();
        }
    });
}

pub fn pdf_from_config(cfg: &NanoConfig, worker: Option<(PathBuf, Vec<String>)>) -> PdfExtractor {
    let k = &cfg.knowledge;
    let mut p = if k.pdf_subprocess {
        match worker {
            Some((program, args)) => PdfExtractor::subprocess(program, args),
            None => PdfExtractor::default(),
        }
    } else {
        PdfExtractor::in_process()
    };
    p.timeout = Duration::from_secs(k.pdf_timeout_secs);
    p.max_cpu_secs = k.pdf_timeout_secs;
    p.max_address_space_mb = k.pdf_max_memory_mb;
    p
}
