//! The Phase 6 orchestrator (`nano-engine`) behind the API's [`Engine`] trait.
//!
//! [`attach_orchestrator`] builds a `nano_engine::Engine` over the daemon's **own** parts —
//! the same Model Manager (one model instance, one admission queue for API load/unload and
//! inference), the same knowledge store (opened lazily on the first retrieval step, so an
//! idle daemon does not load the embedder) and `nano.db` for cache and memory — and attaches
//! it to [`Services`]. `model: "auto"`, `nano.force_route`, `nano.collections`, the router
//! statistics and `--explain` decisions then come from the real router and planner.

use crate::engine::Engine;
use crate::services::Services;
use async_trait::async_trait;
use nano_core::{
    CancellationToken, ExecCtx, Executor, NanoError, NanoResult, Request, Response, RouteKind, Step, StepOutput,
    TokenSink,
};
use nano_engine::{CachedSnapshot, EngineBuilder};
use nano_infer::SnapshotSource;
use nano_knowledge::RetrievalExecutor;
use nano_memory::Storage;
use std::sync::{Arc, Weak};
use std::time::Duration;

/// How long a cancelled request may take to unwind inside the engine before the API stops
/// waiting for it (the engine keeps cleaning up on its own).
const CANCEL_GRACE: Duration = Duration::from_secs(30);

/// Resource snapshots for routing/planning are cached this long (the planner reads one per
/// request; model admission in the Model Manager keeps using live snapshots).
const SNAPSHOT_TTL: Duration = Duration::from_secs(1);

/// RETRIEVAL executor that opens the daemon's knowledge store on first use.
#[derive(Debug)]
struct LazyRetrieval {
    services: Weak<Services>,
}

#[async_trait]
impl Executor for LazyRetrieval {
    fn route(&self) -> RouteKind {
        RouteKind::Retrieval
    }

    async fn execute(&self, step: &Step, ctx: &ExecCtx) -> NanoResult<StepOutput> {
        let services =
            self.services.upgrade().ok_or_else(|| NanoError::NotReady("the daemon is shutting down".into()))?;
        let store = services.knowledge().await?;
        RetrievalExecutor::new(store).execute(step, ctx).await
    }
}

/// [`Engine`] over `nano_engine::Engine`.
#[derive(Debug, Clone)]
pub struct OrchestratorEngine {
    inner: Arc<nano_engine::Engine>,
}

impl OrchestratorEngine {
    pub fn new(inner: Arc<nano_engine::Engine>) -> Self {
        OrchestratorEngine { inner }
    }

    pub fn inner(&self) -> &Arc<nano_engine::Engine> {
        &self.inner
    }
}

#[async_trait]
impl Engine for OrchestratorEngine {
    async fn execute(&self, req: Request, sink: Option<TokenSink>, cancel: CancellationToken) -> NanoResult<Response> {
        let id = req.id.clone();
        let run = self.inner.run(req, sink);
        let mut run = std::pin::pin!(run);
        // `biased`: the run future is polled first, and its first poll registers the request
        // id synchronously, so a cancel that is already pending reaches the engine.
        tokio::select! {
            biased;
            r = &mut run => r,
            _ = cancel.cancelled() => {
                // `false` = no longer in flight (finished or refused at admission): the run
                // future resolves right away either way.
                self.inner.cancel(&id);
                match tokio::time::timeout(CANCEL_GRACE, &mut run).await {
                    Ok(r) => r,
                    Err(_) => {
                        tracing::warn!(request_id = %id, "engine did not finish a cancelled request in time");
                        Err(NanoError::Cancelled)
                    }
                }
            }
        }
    }

    fn router_stats(&self, recent: usize, tenant: Option<&str>) -> NanoResult<serde_json::Value> {
        let router = self.inner.router();
        Ok(serde_json::json!({ "router": router.stats(), "recent": router.history(recent, tenant) }))
    }

    fn stats(&self) -> NanoResult<serde_json::Value> {
        serde_json::to_value(self.inner.stats()).map_err(|e| NanoError::Internal(format!("engine stats: {e}")))
    }

    fn name(&self) -> &str {
        "nano-engine"
    }

    fn routing(&self) -> bool {
        true
    }

    fn cache(&self) -> Option<Arc<nano_memory::CacheEngine>> {
        self.inner.cache().cloned()
    }

    fn memory(&self) -> Option<Arc<nano_memory::MemoryStore>> {
        self.inner.memory().cloned()
    }

    async fn shutdown(&self) {
        self.inner.shutdown().await;
    }
}

/// Build the orchestrator over `services` and attach it. Loads no model; loads the static
/// embedder only when the semantic cache is enabled (it needs embeddings at request time).
pub fn attach_orchestrator(services: &Arc<Services>) -> NanoResult<()> {
    let cfg = (*services.config).clone();
    let snapshots: Arc<dyn SnapshotSource> =
        services.custom_snapshots().unwrap_or_else(|| Arc::new(CachedSnapshot::new(SNAPSHOT_TTL)));
    let mut builder = EngineBuilder::new(cfg.clone())
        .limits(services.hardware, services.limits)
        .snapshots(snapshots)
        .model_manager(services.models.clone())
        .storage(Storage::open(&cfg.db_path())?)
        // No reranker model ships (nano-knowledge): retrieval without rerank.
        .retrieval_executor(Arc::new(LazyRetrieval { services: Arc::downgrade(services) }), false);
    if cfg.cache.semantic.enabled {
        match services.embedder_blocking()? {
            Some(e) => builder = builder.embedder(e as Arc<dyn nano_core::Embedder>),
            None => tracing::warn!("cache.semantic.enabled but no embedder is installed: semantic cache stays off"),
        }
    }
    // "What does this Python code print?" runs the code in a sandbox (Linux with bubblewrap);
    // the executor declines everything else and when no sandbox is available (TD-056).
    if cfg.engine.code_exec {
        builder = builder.specialist("code", Arc::new(nano_engine::coderun::CodeRunExecutor));
    }
    let engine = builder.build()?;
    services.set_engine(Arc::new(OrchestratorEngine::new(Arc::new(engine))))
}
