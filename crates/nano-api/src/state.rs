//! Shared server state.

use crate::auth::KeyStore;
use crate::jobs::Jobs;
use crate::limits::RateLimiter;
use crate::metrics::Metrics;
use crate::services::Services;
use nano_core::{CancellationToken, NanoError, NanoResult, TenantId};
use nano_resources::ProcessMonitor;
use serde::Serialize;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};
use tokio::sync::Semaphore;

/// Server tunables that are not in `ApiConfig` (defaults are sane; tests shrink them).
#[derive(Debug, Clone)]
pub struct ServerOptions {
    /// Jobs running at once (benchmark, ingestion, model add/load).
    pub max_running_jobs: usize,
    /// Jobs queued or running before new ones are refused.
    pub max_pending_jobs: usize,
    /// Finished jobs kept for `GET /api/v1/jobs`.
    pub keep_finished_jobs: usize,
    /// On shutdown: how long in-flight requests may finish before they are cancelled.
    pub drain_timeout: Duration,
    /// SSE keep-alive comment interval.
    pub sse_keep_alive: Duration,
    /// Override `api.request_timeout_secs` (tests).
    pub request_timeout: Option<Duration>,
}

impl Default for ServerOptions {
    fn default() -> Self {
        ServerOptions {
            max_running_jobs: 1,
            max_pending_jobs: 32,
            keep_finished_jobs: 100,
            drain_timeout: Duration::from_secs(10),
            sse_keep_alive: Duration::from_secs(15),
            request_timeout: None,
        }
    }
}

#[derive(Debug)]
struct InFlightEntry {
    cancel: CancellationToken,
    tenant: TenantId,
    started: Instant,
    kind: &'static str,
}

/// Requests that can be cancelled by id (`POST /api/v1/requests/{id}/cancel`).
#[derive(Debug, Default)]
pub struct InFlight {
    map: Mutex<HashMap<String, InFlightEntry>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct InFlightInfo {
    pub id: String,
    pub kind: &'static str,
    pub elapsed_ms: u64,
}

impl InFlight {
    /// Register a request. The guard unregisters it when dropped.
    pub fn register(
        self: &Arc<Self>,
        id: &str,
        tenant: TenantId,
        kind: &'static str,
        cancel: CancellationToken,
    ) -> NanoResult<InFlightGuard> {
        let mut m = self.map.lock().unwrap_or_else(|e| e.into_inner());
        if m.contains_key(id) {
            return Err(NanoError::InvalidInput(format!("request id `{id}` is already in flight")));
        }
        m.insert(id.to_string(), InFlightEntry { cancel: cancel.clone(), tenant, started: Instant::now(), kind });
        Ok(InFlightGuard { id: id.to_string(), registry: self.clone(), cancel })
    }

    /// Cancel a request of `tenant`. `false` when no such request is in flight.
    pub fn cancel(&self, id: &str, tenant: &TenantId) -> bool {
        let m = self.map.lock().unwrap_or_else(|e| e.into_inner());
        match m.get(id) {
            Some(e) if &e.tenant == tenant => {
                e.cancel.cancel();
                true
            }
            _ => false,
        }
    }

    pub fn cancel_all(&self) {
        for e in self.map.lock().unwrap_or_else(|e| e.into_inner()).values() {
            e.cancel.cancel();
        }
    }

    pub fn len(&self) -> usize {
        self.map.lock().map(|m| m.len()).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn list(&self) -> Vec<InFlightInfo> {
        let m = self.map.lock().unwrap_or_else(|e| e.into_inner());
        m.iter()
            .map(|(id, e)| InFlightInfo {
                id: id.clone(),
                kind: e.kind,
                elapsed_ms: e.started.elapsed().as_millis() as u64,
            })
            .collect()
    }
}

/// Unregisters a request and cancels its work when dropped (client gone, handler done or
/// timed out): nothing keeps computing for a response nobody will read.
#[derive(Debug)]
pub struct InFlightGuard {
    id: String,
    registry: Arc<InFlight>,
    cancel: CancellationToken,
}

impl InFlightGuard {
    pub fn token(&self) -> &CancellationToken {
        &self.cancel
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.cancel.cancel();
        self.registry.map.lock().unwrap_or_else(|e| e.into_inner()).remove(&self.id);
    }
}

#[derive(Debug)]
pub struct StateInner {
    pub services: Arc<Services>,
    pub keys: KeyStore,
    pub require_auth: bool,
    pub limiter: RateLimiter,
    pub concurrency: Arc<Semaphore>,
    pub max_concurrent: usize,
    /// Open event streams (SSE), capped apart from `concurrency` ([`crate::streams`]).
    pub streams: Arc<crate::streams::EventStreams>,
    pub metrics: Metrics,
    pub jobs: Jobs,
    pub requests: Arc<InFlight>,
    /// Fired when shutdown starts (`/ready` turns 503, new jobs are refused).
    pub shutdown: CancellationToken,
    pub started_at: SystemTime,
    pub started: Instant,
    pub request_timeout: Duration,
    /// `api.max_body_kb` in bytes.
    pub body_limit: usize,
    /// Upload limit of `POST /api/v1/knowledge/documents` (`knowledge.max_file_mb`).
    pub upload_limit: usize,
    /// Job lane of `knowledge_digest`: one whole-document reading at a time, apart from the
    /// shared job slots (a digest runs for minutes and must not hold up ingestion).
    pub digest_lane: Arc<Semaphore>,
    pub process: ProcessMonitor,
    pub options: ServerOptions,
    /// Web interface build served at `/` (`api.web_ui = true` and a build was found).
    pub web_dir: Option<std::path::PathBuf>,
    /// Agents, their runs, tool formats and MCP sessions (ТЗ-3 §23).
    pub agents: Arc<crate::agents::AgentsHub>,
}

/// Cheap-to-clone handle passed to every handler.
#[derive(Debug, Clone)]
pub struct AppState(pub Arc<StateInner>);

impl std::ops::Deref for AppState {
    type Target = StateInner;
    fn deref(&self) -> &StateInner {
        &self.0
    }
}

impl AppState {
    pub fn new(services: Arc<Services>, options: ServerOptions) -> AppState {
        let cfg = services.config.clone();
        let api = &cfg.api;
        let max_concurrent = api.max_concurrent_requests.max(1) as usize;
        AppState(Arc::new(StateInner {
            keys: KeyStore::for_config(&cfg),
            require_auth: api.require_auth,
            limiter: RateLimiter::new(api.rate_limit_per_minute),
            concurrency: Arc::new(Semaphore::new(max_concurrent)),
            max_concurrent,
            streams: crate::streams::EventStreams::new(
                api.max_event_streams as usize,
                api.max_event_streams_per_client as usize,
            ),
            metrics: Metrics::new(),
            jobs: Jobs::new(options.max_running_jobs, options.max_pending_jobs, options.keep_finished_jobs),
            requests: Arc::new(InFlight::default()),
            shutdown: CancellationToken::new(),
            started_at: SystemTime::now(),
            started: Instant::now(),
            request_timeout: options.request_timeout.unwrap_or(Duration::from_secs(api.request_timeout_secs)),
            body_limit: (api.max_body_kb as usize).saturating_mul(1024),
            upload_limit: (cfg.knowledge.max_file_mb as usize).saturating_mul(1024 * 1024),
            digest_lane: Arc::new(Semaphore::new(1)),
            process: ProcessMonitor::new(),
            options,
            web_dir: if api.web_ui { crate::routes::web::web_dir(&cfg) } else { None },
            agents: Arc::default(),
            services,
        }))
    }

    pub fn uptime_secs(&self) -> u64 {
        self.started.elapsed().as_secs()
    }

    pub fn started_at_unix(&self) -> i64 {
        self.started_at.duration_since(SystemTime::UNIX_EPOCH).map_or(0, |d| d.as_secs() as i64)
    }
}
