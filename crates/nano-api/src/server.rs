//! Router assembly, binding and graceful shutdown.

use crate::middleware;
use crate::routes::{
    RouteTable, admin, agents, chat, chat_attachments, genome, health, hub, jobs, knowledge, library, memory, models,
    openai, system, web,
};
use crate::services::Services;
use crate::state::{AppState, ServerOptions};
use axum::Router;
use axum::extract::DefaultBodyLimit;
use axum::http::{HeaderName, HeaderValue, Method, header};
use axum::routing::{delete, get, post, put};
use nano_core::config::is_loopback;
use nano_core::{NanoConfig, NanoError, NanoResult};
use std::future::Future;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tower_http::cors::{AllowOrigin, CorsLayer};

/// All routes except the engine ones (mounted only with an engine).
fn base_routes(upload_body_limit: usize) -> RouteTable {
    let uploads = RouteTable::default()
        .add("POST", "/api/v1/knowledge/documents", post(knowledge::add_documents))
        .add("POST", "/api/v1/chat/attachments", post(chat_attachments::upload))
        .map(|r| r.layer(DefaultBodyLimit::max(upload_body_limit)));
    RouteTable::default()
        .add("GET", "/health", get(health::health))
        .add("GET", "/ready", get(health::ready))
        .add("GET", "/metrics", get(health::metrics))
        .add("GET", "/openapi.json", get(health::openapi))
        .add("GET", "/v1/models", get(openai::models))
        .add("POST", "/v1/embeddings", post(openai::embeddings))
        .add("GET", "/api/v1/system", get(system::system))
        .add("GET", "/api/v1/hardware", get(system::hardware))
        .add("GET", "/api/v1/models", get(models::list))
        .add("POST", "/api/v1/models", post(models::add))
        .add("GET", "/api/v1/models/{id}", get(models::get))
        .add("DELETE", "/api/v1/models/{id}", delete(models::remove))
        .add("POST", "/api/v1/models/{id}/load", post(models::load))
        .add("POST", "/api/v1/models/{id}/unload", post(models::unload))
        .add("POST", "/api/v1/models/{id}/vision", post(models::vision))
        .add("GET", "/api/v1/models/{id}/files", get(library::files))
        .add("GET", "/api/v1/models/{id}/provenance", get(library::provenance))
        .add("POST", "/api/v1/models/{id}/rename", post(library::rename))
        .add("POST", "/api/v1/models/{id}/clone", post(library::clone))
        .add("POST", "/api/v1/models/{id}/move", post(library::move_model))
        .add("POST", "/api/v1/models/{id}/export", post(library::export))
        .add("GET", "/api/v1/hub/sources", get(hub::sources))
        .add("GET", "/api/v1/hub/search", get(hub::search))
        .add("GET", "/api/v1/hub/models/{source}/{id}", get(hub::model))
        .add("POST", "/api/v1/hub/plan", post(hub::plan))
        .add("GET", "/api/v1/downloads", get(hub::list))
        .add("POST", "/api/v1/downloads", post(hub::enqueue))
        .add("GET", "/api/v1/downloads/events", get(hub::events))
        .add("GET", "/api/v1/downloads/settings", get(hub::settings))
        .add("POST", "/api/v1/downloads/settings", post(hub::set_settings))
        .add("GET", "/api/v1/downloads/{id}", get(hub::get))
        .add("DELETE", "/api/v1/downloads/{id}", delete(hub::remove))
        .add("POST", "/api/v1/downloads/{id}/pause", post(hub::pause))
        .add("POST", "/api/v1/downloads/{id}/resume", post(hub::resume))
        .add("POST", "/api/v1/license/evaluate", post(library::evaluate))
        .add("POST", "/api/v1/license/accept", post(library::accept))
        .add("GET", "/api/v1/license/acceptances", get(library::acceptances))
        .add("GET", "/api/v1/hardware/report", get(library::hardware_report))
        .add("GET", "/api/v1/hardware/recommend", get(library::hardware_recommend))
        .add("GET", "/api/v1/storage/dirs", get(library::storage_dirs))
        .add("GET", "/api/v1/genome/inspect/{model}", get(genome::inspect))
        .add("POST", "/api/v1/genome/verify/{model}", post(genome::verify))
        .add("POST", "/api/v1/genome/convert", post(genome::convert))
        .add("POST", "/api/v1/genome/optimize", post(genome::optimize))
        .add("POST", "/api/v1/fusion/analyze", post(genome::analyze))
        .add("POST", "/api/v1/fusion/merge", post(genome::merge))
        .add("GET", "/api/v1/runtimes", get(system::runtimes))
        .add("GET", "/api/v1/runtimes/status", get(system::runtime_status))
        .add("GET", "/api/v1/benchmark", get(system::bench_list))
        .add("POST", "/api/v1/benchmark/run", post(system::bench_run))
        .add("GET", "/api/v1/knowledge", get(knowledge::overview))
        .add("GET", "/api/v1/knowledge/search", get(knowledge::search))
        .add("DELETE", "/api/v1/knowledge/documents/{id}", delete(knowledge::delete_document))
        .add("POST", "/api/v1/knowledge/documents/{id}/digest", post(knowledge::digest_document))
        .add("GET", "/api/v1/knowledge/collections", get(knowledge::collections))
        .add("DELETE", "/api/v1/knowledge/collections/{name}", delete(knowledge::delete_collection))
        .add("DELETE", "/api/v1/chat/attachments/{id}", delete(chat_attachments::delete))
        .add("GET", "/api/v1/cache/stats", get(system::cache_stats))
        .add("GET", "/api/v1/memory/stats", get(system::memory_stats))
        .add("GET", "/api/v1/memory/sessions", get(memory::sessions))
        .add("GET", "/api/v1/memory/sessions/{id}", get(memory::session))
        .add("DELETE", "/api/v1/memory/sessions/{id}", delete(memory::delete_session))
        .add("GET", "/api/v1/memory/facts", get(memory::facts))
        .add("DELETE", "/api/v1/memory/facts/{id}", delete(memory::delete_fact))
        .add("POST", "/api/v1/memory/clear", post(memory::clear))
        .add("GET", "/api/v1/keys", get(admin::keys_list))
        .add("POST", "/api/v1/keys", post(admin::keys_create))
        .add("DELETE", "/api/v1/keys/{id}", delete(admin::keys_revoke))
        .add("GET", "/api/v1/logs", get(admin::logs))
        .add("GET", "/api/v1/config", get(admin::config))
        .add("GET", "/api/v1/optimize/recommendations", get(admin::optimize_recommendations))
        .add("GET", "/api/v1/jobs", get(jobs::list))
        .add("GET", "/api/v1/jobs/events", get(jobs::all_events))
        .add("GET", "/api/v1/jobs/{id}", get(jobs::get))
        .add("GET", "/api/v1/jobs/{id}/events", get(jobs::job_events))
        .add("POST", "/api/v1/jobs/{id}/cancel", post(jobs::cancel))
        .add("POST", "/api/v1/requests/{id}/cancel", post(jobs::cancel_request))
        .add("GET", "/api/v1/tools", get(agents::tools_list))
        .add("GET", "/api/v1/agents", get(agents::agents_list))
        .add("POST", "/api/v1/agents", post(agents::agents_create))
        .add("GET", "/api/v1/agents/{id}", get(agents::agents_get))
        .add("PUT", "/api/v1/agents/{id}", put(agents::agents_update))
        .add("DELETE", "/api/v1/agents/{id}", delete(agents::agents_delete))
        .add("POST", "/api/v1/agents/{id}/runs", post(agents::runs_create))
        .add("GET", "/api/v1/agents/{id}/runs", get(agents::runs_list))
        .add("GET", "/api/v1/agents/{id}/runs/{run}", get(agents::run_get))
        .add("POST", "/api/v1/agents/{id}/runs/{run}/cancel", post(agents::run_cancel))
        .add("GET", "/api/v1/mcp", get(agents::mcp_info))
        .add("POST", "/mcp", post(agents::mcp_post))
        .add("GET", "/mcp", get(agents::mcp_get))
        .add("DELETE", "/mcp", delete(agents::mcp_delete))
        .merge(uploads)
}

/// Handlers without middleware, for in-process calls of agent and MCP tools: the caller
/// was authenticated, rate-limited and admitted by the request that runs the tool.
pub(crate) fn internal_router(state: &AppState) -> Router {
    let mut table = base_routes(state.upload_limit);
    if state.services.engine().is_some() {
        table = table.merge(engine_routes(chat_body_limit(state)));
    }
    table.into_parts().0.with_state(state.clone())
}

/// Chat requests may carry `[vision] max_images` images as base64 `data:` URLs on top of
/// the usual text body (`api.max_body_kb`).
fn chat_body_limit(state: &AppState) -> usize {
    state.services.config.vision.request_body_limit(state.body_limit)
}

fn engine_routes(chat_body_limit: usize) -> RouteTable {
    let chat = RouteTable::default()
        .add("POST", "/v1/chat/completions", post(chat::chat_completions))
        .map(|r| r.layer(DefaultBodyLimit::max(chat_body_limit)));
    RouteTable::default()
        .merge(chat)
        .add("POST", "/v1/completions", post(chat::completions))
        .add("GET", "/api/v1/router/stats", get(chat::router_stats))
        .add("GET", "/api/v1/stats", get(chat::engine_stats))
}

/// Every route the full API can mount (used by the OpenAPI contract test).
pub fn all_routes() -> Vec<(&'static str, &'static str)> {
    let mut v = base_routes(1).routes().to_vec();
    v.extend_from_slice(engine_routes(1).routes());
    v
}

fn cors(origins: &[String]) -> Option<CorsLayer> {
    if origins.is_empty() {
        return None;
    }
    let allow = if origins.iter().any(|o| o == "*") {
        AllowOrigin::any()
    } else {
        AllowOrigin::list(origins.iter().filter_map(|o| HeaderValue::from_str(o).ok()))
    };
    Some(
        CorsLayer::new()
            .allow_origin(allow)
            .allow_methods([Method::GET, Method::POST, Method::PUT, Method::DELETE])
            .allow_headers([
                header::AUTHORIZATION,
                header::CONTENT_TYPE,
                HeaderName::from_static("x-request-id"),
                HeaderName::from_static(crate::agents::mcp::SESSION_HEADER),
                HeaderName::from_static(crate::agents::mcp::VERSION_HEADER),
                // Resuming a job event stream (`/api/v1/jobs/{id}/events`).
                HeaderName::from_static("last-event-id"),
            ])
            .expose_headers([
                HeaderName::from_static("x-request-id"),
                header::RETRY_AFTER,
                HeaderName::from_static(chat::IGNORED_HEADER),
                HeaderName::from_static(agents::RUN_ID_HEADER),
                HeaderName::from_static(crate::agents::mcp::SESSION_HEADER),
            ])
            .max_age(Duration::from_secs(600)),
    )
}

/// The API server: state + router.
#[derive(Debug, Clone)]
pub struct ApiServer {
    state: AppState,
    router: Router,
    routes: Vec<(&'static str, &'static str)>,
}

/// What happened during shutdown.
#[derive(Debug, Clone, serde::Serialize)]
pub struct ShutdownReport {
    /// Requests still running when the drain timeout expired (then cancelled).
    pub cancelled_requests: usize,
    pub drain_ms: u64,
    pub unload_ms: u64,
}

impl ApiServer {
    pub fn new(services: Arc<Services>, options: ServerOptions) -> ApiServer {
        let state = AppState::new(services, options);
        // JSON-encoded uploads are ~4/3 of the file size.
        let upload_body = state.upload_limit.saturating_mul(4) / 3 + 64 * 1024;
        let mut table = base_routes(upload_body);
        if state.services.engine().is_some() {
            table = table.merge(engine_routes(chat_body_limit(&state)));
        }
        let (router, routes) = table.into_parts();
        let st = state.clone();
        let mut router = router
            .fallback(web::fallback)
            .layer(axum::middleware::from_fn_with_state(st.clone(), middleware::timeout))
            .layer(axum::middleware::from_fn_with_state(st.clone(), middleware::concurrency))
            .layer(axum::middleware::from_fn_with_state(st.clone(), middleware::auth_and_rate))
            .layer(axum::middleware::from_fn_with_state(st.clone(), middleware::metrics))
            .layer(axum::middleware::from_fn_with_state(st.clone(), middleware::browser_guard))
            .layer(axum::middleware::from_fn(middleware::request_id))
            .layer(DefaultBodyLimit::max(state.body_limit));
        let api = &state.services.config.api;
        if !api.require_auth && api.cors_origins.iter().any(|o| o == "*") {
            tracing::warn!(
                "api.cors_origins contains \"*\" while api.require_auth = false: browser requests from \
                 unlisted origins are refused (any web site would otherwise act as admin)"
            );
        }
        if let Some(c) = cors(&api.cors_origins) {
            router = router.layer(c);
        }
        let router = router.with_state(st);
        ApiServer { state, router, routes }
    }

    pub fn state(&self) -> &AppState {
        &self.state
    }

    pub fn router(&self) -> Router {
        self.router.clone()
    }

    /// Routes mounted on this instance.
    pub fn routes(&self) -> &[(&'static str, &'static str)] {
        &self.routes
    }

    /// Bind `api.bind:api.port`. Refuses a non-loopback address unless
    /// `api.allow_external = true` (and then auth must be on: `NanoConfig::validate`).
    pub async fn bind(cfg: &NanoConfig) -> NanoResult<tokio::net::TcpListener> {
        check_bind(cfg)?;
        let host = cfg.api.bind.trim_start_matches('[').trim_end_matches(']').to_string();
        tokio::net::TcpListener::bind((host.as_str(), cfg.api.port)).await.map_err(|e| {
            if e.kind() == std::io::ErrorKind::AddrInUse {
                NanoError::ResourceExhausted(format!(
                    "{}:{} is already in use (another daemon or program?)",
                    cfg.api.bind, cfg.api.port
                ))
            } else {
                NanoError::Io(e)
            }
        })
    }

    /// Serve until `shutdown` resolves, then: stop accepting, cancel jobs, let in-flight
    /// requests finish for `drain_timeout`, cancel the rest, unload every model.
    pub async fn serve(
        self,
        listener: tokio::net::TcpListener,
        shutdown: impl Future<Output = ()> + Send + 'static,
    ) -> NanoResult<ShutdownReport> {
        let state = self.state.clone();
        let token = state.shutdown.clone();
        let reaper = state.services.models.spawn_idle_reaper();
        let attachment_cleanup = crate::attachments::spawn_cleanup(state.services.clone(), token.clone());
        // Interrupted downloads continue (restart recovery) without waiting for a client.
        state.services.platform.start_downloads().await;
        tokio::spawn({
            let token = token.clone();
            async move {
                tokio::select! {
                    _ = shutdown => token.cancel(),
                    _ = token.cancelled() => {}
                }
            }
        });
        let app = self.router.into_make_service_with_connect_info::<SocketAddr>();
        let server = axum::serve(listener, app).with_graceful_shutdown(token.clone().cancelled_owned());
        let mut server = std::pin::pin!(server.into_future());

        // Phase 1: serve until shutdown starts.
        let mut done = false;
        tokio::select! {
            r = &mut server => {
                r.map_err(NanoError::Io)?;
                done = true;
            }
            _ = token.cancelled() => {}
        }
        tracing::info!("shutdown: no longer accepting connections");
        token.cancel();
        state.jobs.cancel_all();
        let t0 = Instant::now();
        let drain = state.options.drain_timeout;
        let mut cancelled_requests = 0;
        if !done {
            // Phase 2: drain in-flight requests (graceful) up to the timeout.
            match tokio::time::timeout(drain, &mut server).await {
                Ok(r) => r.map_err(NanoError::Io)?,
                Err(_) => {
                    cancelled_requests = state.requests.len();
                    tracing::warn!(cancelled_requests, "shutdown: drain timeout, cancelling in-flight requests");
                    state.requests.cancel_all();
                    // Phase 3: cancelled streams end quickly; do not wait forever for stuck peers.
                    let _ = tokio::time::timeout(Duration::from_secs(5), &mut server).await;
                }
            }
        }
        let drain_ms = t0.elapsed().as_millis() as u64;
        if let Some(r) = reaper {
            r.abort();
        }
        attachment_cleanup.abort();
        let t1 = Instant::now();
        state.services.shutdown().await;
        let unload_ms = t1.elapsed().as_millis() as u64;
        tracing::info!(drain_ms, unload_ms, "shutdown complete");
        Ok(ShutdownReport { cancelled_requests, drain_ms, unload_ms })
    }
}

/// Bind-address policy (also enforced by `NanoConfig::validate`; repeated here so a
/// programmatic config that skipped validation cannot expose the API).
pub fn check_bind(cfg: &NanoConfig) -> NanoResult<()> {
    let api = &cfg.api;
    if !is_loopback(&api.bind) {
        if !api.allow_external {
            return Err(NanoError::PermissionDenied(format!(
                "refusing to listen on non-loopback address `{}` (set api.allow_external = true and api.require_auth = true)",
                api.bind
            )));
        }
        if !api.require_auth {
            return Err(NanoError::PermissionDenied(format!(
                "refusing to listen on `{}` without authentication (api.require_auth = true)",
                api.bind
            )));
        }
    }
    Ok(())
}

/// Resolves on SIGINT (Ctrl-C) or SIGTERM.
pub async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let term = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut s) => {
                s.recv().await;
            }
            Err(_) => std::future::pending::<()>().await,
        }
    };
    #[cfg(not(unix))]
    let term = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => tracing::info!("received SIGINT"),
        _ = term => tracing::info!("received SIGTERM"),
    }
}
