//! `EngineBuilder`: wires the engine from `NanoConfig` (production) or from injected parts
//! (tests: a `ModelManager` over `MockBackend`, fake executors, a fixed snapshot).

use crate::catalog::ManagerCatalog;
use crate::engine::{Engine, Parts, host_snapshot_source};
use crate::neural::{NeuralExecutor, Sampling};
use nano_algo::AlgoExecutor;
use nano_core::{
    Embedder, Executor, HardwareProfile, NanoConfig, NanoError, NanoResult, Planner, ProfileLimits, Validator,
};
use nano_infer::{
    BackendEntry, LlamaServerBackend, LlamaServerConfig, ManagerConfig, ModelManager, ModelRegistry, SnapshotSource,
};
use nano_memory::{CacheEngine, MemoryStore, Storage, SystemClock};
use nano_router::policy::AdaptivePlanner;
use nano_router::{
    Availability, Classifier, ModelCatalog, NanoRouter, PlannerSettings, QualityCostTable, StaticCatalog,
};
use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

const MIB: u64 = 1024 * 1024;

/// Builder for [`Engine`]. Everything not set is derived from the config.
pub struct EngineBuilder {
    cfg: NanoConfig,
    limits: Option<(HardwareProfile, ProfileLimits)>,
    snapshots: Option<Arc<dyn SnapshotSource>>,
    manager: Option<ModelManager>,
    neural: Option<Arc<dyn Executor>>,
    retrieval: Option<(Arc<dyn Executor>, bool)>,
    specialists: Vec<(String, Arc<dyn Executor>)>,
    planner: Option<Arc<dyn Planner>>,
    catalog: Option<Arc<dyn ModelCatalog>>,
    table: Option<Arc<QualityCostTable>>,
    classifier: Option<Arc<Classifier>>,
    clock: Option<Arc<dyn nano_algo::Clock>>,
    storage: Option<Storage>,
    cache: Option<Arc<CacheEngine>>,
    memory: Option<Arc<MemoryStore>>,
    embedder: Option<Arc<dyn Embedder>>,
    validators: Option<Vec<Arc<dyn Validator>>>,
    sampling: Option<Sampling>,
}

impl std::fmt::Debug for EngineBuilder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EngineBuilder").field("limits", &self.limits).finish_non_exhaustive()
    }
}

impl EngineBuilder {
    /// A builder with nothing wired but the config: ALGORITHMIC works, NEURAL needs a
    /// [`model_manager`](Self::model_manager) or a [`neural_executor`](Self::neural_executor).
    pub fn new(cfg: NanoConfig) -> Self {
        EngineBuilder {
            cfg,
            limits: None,
            snapshots: None,
            manager: None,
            neural: None,
            retrieval: None,
            specialists: Vec::new(),
            planner: None,
            catalog: None,
            table: None,
            classifier: None,
            clock: None,
            storage: None,
            cache: None,
            memory: None,
            embedder: None,
            validators: None,
            sampling: None,
        }
    }

    /// Production wiring: Model Registry in `nano.db`, the pinned llama.cpp runtime, the
    /// Model Manager with effective profile limits, memory/cache persisted in `nano.db`.
    /// A missing runtime leaves NEURAL unavailable (logged), it does not fail the build.
    pub fn from_config(cfg: NanoConfig) -> NanoResult<Self> {
        cfg.validate()?;
        let snapshots: Arc<dyn SnapshotSource> = host_snapshot_source();
        let snap = snapshots.snapshot();
        let (profile, limits) = cfg.effective_limits(snap.hardware_profile());
        std::fs::create_dir_all(cfg.data_dir())?;
        std::fs::create_dir_all(cfg.models_dir())?;
        let registry = Arc::new(ModelRegistry::open(&cfg.db_path(), &cfg.models_dir(), &[])?);
        let mut mb =
            ModelManager::builder(ManagerConfig::from_config(&cfg, limits), registry).snapshots(snapshots.clone());
        let llama = LlamaServerConfig::from_config(&cfg);
        match LlamaServerBackend::new(llama) {
            Ok(b) => mb = mb.local_backend(BackendEntry::llama(Arc::new(b))),
            Err(e) => tracing::warn!(error = %e, "no llama.cpp runtime: NEURAL steps are unavailable"),
        }
        let storage = Storage::open(&cfg.db_path())?;
        Ok(EngineBuilder::new(cfg)
            .limits(profile, limits)
            .snapshots(snapshots)
            .model_manager(mb.build())
            .storage(storage))
    }

    /// Effective profile and limits (default: detected from the host snapshot).
    pub fn limits(mut self, profile: HardwareProfile, limits: ProfileLimits) -> Self {
        self.limits = Some((profile, limits));
        self
    }

    pub fn snapshots(mut self, s: Arc<dyn SnapshotSource>) -> Self {
        self.snapshots = Some(s);
        self
    }

    /// The Model Manager for NEURAL steps (also the model catalog unless one is set).
    pub fn model_manager(mut self, m: ModelManager) -> Self {
        self.manager = Some(m);
        self
    }

    /// Replace the NEURAL executor (tests, remote-only setups).
    pub fn neural_executor(mut self, e: Arc<dyn Executor>) -> Self {
        self.neural = Some(e);
        self
    }

    /// The RETRIEVAL executor (Knowledge Engine), and whether it can rerank.
    pub fn retrieval_executor(mut self, e: Arc<dyn Executor>, rerank: bool) -> Self {
        self.retrieval = Some((e, rerank));
        self
    }

    /// A SPECIALIST executor for a class (`classify`, `extract_structured`, `similarity`).
    pub fn specialist(mut self, class: impl Into<String>, e: Arc<dyn Executor>) -> Self {
        self.specialists.push((class.into(), e));
        self
    }

    pub fn planner(mut self, p: Arc<dyn Planner>) -> Self {
        self.planner = Some(p);
        self
    }

    pub fn catalog(mut self, c: Arc<dyn ModelCatalog>) -> Self {
        self.catalog = Some(c);
        self
    }

    pub fn quality_table(mut self, t: Arc<QualityCostTable>) -> Self {
        self.table = Some(t);
        self
    }

    pub fn classifier(mut self, c: Arc<Classifier>) -> Self {
        self.classifier = Some(c);
        self
    }

    /// Clock for relative dates ("завтра") in the Algorithmic Engine and the detector.
    pub fn clock(mut self, c: Arc<dyn nano_algo::Clock>) -> Self {
        self.clock = Some(c);
        self
    }

    /// Persistence for memory and cache (default: in-memory storage).
    pub fn storage(mut self, s: Storage) -> Self {
        self.storage = Some(s);
        self
    }

    pub fn cache(mut self, c: Arc<CacheEngine>) -> Self {
        self.cache = Some(c);
        self
    }

    pub fn memory(mut self, m: Arc<MemoryStore>) -> Self {
        self.memory = Some(m);
        self
    }

    /// Embedder for the semantic cache (and memory compression); without one the semantic
    /// layer is skipped even when enabled.
    pub fn embedder(mut self, e: Arc<dyn Embedder>) -> Self {
        self.embedder = Some(e);
        self
    }

    pub fn validators(mut self, v: Vec<Arc<dyn Validator>>) -> Self {
        self.validators = Some(v);
        self
    }

    /// Sampling of answer steps (default: `inference.sampling` of the config). Benchmarks,
    /// evals and quality gates pass [`Sampling::Greedy`] so results stay comparable with B-0.
    pub fn sampling(mut self, s: Sampling) -> Self {
        self.sampling = Some(s);
        self
    }

    pub fn build(self) -> NanoResult<Engine> {
        let cfg = self.cfg;
        let snapshots = self.snapshots.unwrap_or_else(host_snapshot_source);
        let (profile, limits) = match self.limits {
            Some(l) => l,
            None => cfg.effective_limits(snapshots.snapshot().hardware_profile()),
        };
        let sampling = match self.sampling {
            Some(s) => s,
            None => Sampling::from_config(&cfg.inference)?,
        };
        let manager = self.manager;
        let manager_catalog = manager.as_ref().map(|m| ManagerCatalog::new(m.clone(), cfg.inference.clone()));
        let neural: Option<Arc<dyn Executor>> = self.neural.or_else(|| {
            manager.as_ref().map(|m| {
                Arc::new(
                    NeuralExecutor::new(m.clone(), manager_catalog.clone())
                        .with_prompt_cache(cfg.cache.prompt_cache)
                        .with_sampling(sampling),
                ) as Arc<dyn Executor>
            })
        });
        let (retrieval, rerank) = match self.retrieval {
            Some((e, r)) => (Some(e), r),
            None => (None, false),
        };
        let specialists: HashMap<String, Arc<dyn Executor>> = self.specialists.into_iter().collect();
        let availability = Availability {
            neural: neural.is_some(),
            retrieval: retrieval.is_some(),
            rerank,
            specialists: specialists.keys().cloned().collect::<BTreeSet<_>>(),
        };
        let classifier = match self.classifier {
            Some(c) => c,
            None => Arc::new(match &cfg.router.classifier_path {
                Some(p) => Classifier::load(p)?,
                None => Classifier::builtin()?,
            }),
        };
        let mut router = NanoRouter::with_classifier(classifier.clone(), &cfg.router, availability.clone());
        if let Some(c) = &self.clock {
            router = router.with_clock(c.clone());
        }
        let table = match self.table {
            Some(t) => t,
            None => Arc::new(QualityCostTable::builtin()?),
        };
        let catalog: Arc<dyn ModelCatalog> = match (self.catalog, manager_catalog) {
            (Some(c), _) => c,
            (None, Some(m)) => Arc::new(m),
            (None, None) => Arc::new(StaticCatalog::default()),
        };
        let planner = self.planner.unwrap_or_else(|| {
            Arc::new(AdaptivePlanner::new(
                table.clone(),
                catalog,
                PlannerSettings {
                    availability,
                    min_free_ram_bytes: cfg.resources.min_free_ram_mb * MIB,
                    // A cascade needs both tiers loaded at once, or every escalation swaps models.
                    cascade: limits.max_loaded_models >= 2,
                    ..PlannerSettings::default()
                },
            ))
        });
        let algo: Arc<dyn Executor> = Arc::new(match &self.clock {
            Some(c) => AlgoExecutor::with_clock(c.clone()),
            None => AlgoExecutor::new(),
        });
        let validators = self
            .validators
            .unwrap_or_else(nano_algo::validate::all)
            .into_iter()
            .map(|v| (v.name().to_string(), v))
            .collect();
        let storage = match self.storage {
            Some(s) => s,
            None => Storage::in_memory()?,
        };
        let clock = Arc::new(SystemClock);
        let cache = match self.cache {
            Some(c) => Some(c),
            None => {
                let c = &cfg.cache;
                (c.exact.enabled || c.semantic.enabled)
                    .then(|| CacheEngine::new(c, Some(storage.clone()), clock.clone()))
                    .transpose()?
                    .map(Arc::new)
            }
        };
        let memory = match self.memory {
            Some(m) => Some(m),
            None => cfg.memory.enabled.then(|| Arc::new(MemoryStore::new(&cfg.memory, storage, clock))),
        };
        if limits.max_parallel_inference == 0 {
            return Err(NanoError::Config {
                field: "resources.custom.max_parallel_inference".into(),
                message: "must be at least 1".into(),
            });
        }
        let fingerprint = nano_memory::cache::hash_text(&format!(
            "nano-engine {} | prompts {} | classifier {} | table v{} {} entries",
            env!("CARGO_PKG_VERSION"),
            crate::prompt::PROMPTS_VERSION,
            classifier.id(),
            table.version,
            table.entries.len()
        ));
        Ok(Engine::from_parts(Parts {
            cfg,
            profile,
            limits,
            router: Arc::new(router),
            planner,
            algo,
            neural,
            retrieval,
            specialists,
            validators,
            manager,
            cache,
            memory,
            embedder: self.embedder,
            snapshots,
            fingerprint,
            sampling,
        }))
    }
}
