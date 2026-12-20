//! `/health`, `/ready`, `/metrics`, `/openapi.json`.

use crate::metrics::Exposition;
use crate::state::AppState;
use axum::extract::State;
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde::Serialize;

/// The OpenAPI document, embedded at build time (the same file the contract test reads).
pub const OPENAPI_JSON: &str = include_str!("../../../../docs/api/openapi.json");

#[derive(Debug, Serialize)]
pub struct Health {
    pub status: &'static str,
    pub version: &'static str,
    pub uptime_secs: u64,
}

/// Liveness: the process answers. Never needs auth.
pub async fn health(State(s): State<AppState>) -> axum::Json<Health> {
    axum::Json(Health { status: "ok", version: nano_core::VERSION, uptime_secs: s.uptime_secs() })
}

#[derive(Debug, Serialize)]
pub struct Ready {
    pub ready: bool,
    pub status: &'static str,
    /// What this daemon can serve right now.
    pub capabilities: Capabilities,
    pub notes: Vec<String>,
}

#[derive(Debug, Serialize)]
pub struct Capabilities {
    /// `/v1/chat/completions`, `/v1/completions` are mounted (an engine is attached).
    pub chat: bool,
    /// `model: "auto"` is served by the Nano Router (otherwise only pinned models).
    pub router: bool,
    /// A local inference backend exists (`llama-server` found).
    pub local_inference: bool,
    /// `/v1/embeddings` (needs an installed static embedder).
    pub embeddings: bool,
    /// `POST /api/v1/knowledge/documents/{id}/digest` ("read the whole document" with a
    /// local model) is mounted and a local backend exists.
    pub knowledge_digest: bool,
    pub auth_required: bool,
}

/// Readiness: 200 when requests are accepted, 503 while shutting down or when the model
/// registry is unreadable.
pub async fn ready(State(s): State<AppState>) -> Response {
    let mut notes = Vec::new();
    let registry_ok = match s.services.models.registry().list() {
        Ok(_) => true,
        Err(e) => {
            notes.push(format!("model registry: {e}"));
            false
        }
    };
    let shutting_down = s.shutdown.is_cancelled();
    if shutting_down {
        notes.push("shutting down".into());
    }
    let chat = s.services.engine().is_some();
    let router = s.services.engine().is_some_and(|e| e.routing());
    if !chat {
        notes.push("engine not attached: chat/completion endpoints are not mounted".into());
    } else if !router {
        notes.push(
            "Nano Router not attached: chat/completions serve pinned models only (`model: auto` is unsupported)".into(),
        );
        if let Some(why) = s.services.engine().and_then(|e| e.fallback_reason()) {
            notes.push(format!("the Nano engine could not be built: {why}"));
        }
    }
    if let Some(n) = &s.services.runtime_note {
        notes.push(n.clone());
    }
    let embeddings = s.services.embedder_id_hint().is_some();
    if s.require_auth && s.keys.active_count() == 0 {
        notes.push("api.require_auth = true but no active API key exists (jafari-nano api-keys create)".into());
    }
    let ready = registry_ok && !shutting_down;
    let body = Ready {
        ready,
        status: if shutting_down {
            "shutting_down"
        } else if ready {
            "ready"
        } else {
            "not_ready"
        },
        capabilities: Capabilities {
            chat,
            router,
            local_inference: s.services.local_backend.is_some(),
            embeddings,
            knowledge_digest: s.services.local_backend.is_some(),
            auth_required: s.require_auth,
        },
        notes,
    };
    let status = if ready { StatusCode::OK } else { StatusCode::SERVICE_UNAVAILABLE };
    (status, axum::Json(body)).into_response()
}

/// Prometheus text format 0.0.4.
pub async fn metrics(State(s): State<AppState>) -> Response {
    let mut e = Exposition::new();
    s.metrics.render_http(&mut e);
    e.gauge("nano_uptime_seconds", "Seconds since the daemon started.", s.uptime_secs() as f64);
    if let Ok(p) = s.process.sample() {
        if let Some(rss) = p.rss_bytes {
            e.gauge("nano_process_resident_memory_bytes", "Resident set size of the daemon process.", rss as f64);
        }
        if let Some(peak) = p.rss_peak_bytes {
            e.gauge("nano_process_resident_memory_peak_bytes", "Peak RSS of the daemon (VmHWM).", peak as f64);
        }
        if let Some(cpu) = p.cpu_time_us {
            e.header("nano_process_cpu_seconds_total", "counter", "CPU time of the daemon process.");
            e.sample("nano_process_cpu_seconds_total", &[], cpu as f64 / 1e6);
        }
    }
    let loaded = s.services.models.loaded();
    e.gauge("nano_models_loaded", "Models currently loaded.", loaded.len() as f64);
    e.header("nano_model_resident_memory_bytes", "gauge", "Estimated or measured RAM of each loaded model.");
    for m in &loaded {
        e.sample("nano_model_resident_memory_bytes", &[("model", m.id.as_str())], m.footprint.ram_bytes() as f64);
    }
    e.gauge(
        "nano_inference_queue_depth",
        "Generations waiting for an inference slot.",
        s.services.models.queue_depth() as f64,
    );
    e.gauge("nano_requests_in_flight", "Cancellable requests in progress.", s.requests.len() as f64);
    let (queued, running) = s.jobs.counts();
    e.header("nano_jobs", "gauge", "Background jobs by state.");
    e.sample("nano_jobs", &[("state", "queued")], queued as f64);
    e.sample("nano_jobs", &[("state", "running")], running as f64);
    if let Some(cache) = s.services.cache_if_open() {
        let st = cache.stats();
        e.header("nano_cache_hits_total", "counter", "Cache hits by layer.");
        for l in &st.layers {
            e.sample("nano_cache_hits_total", &[("layer", l.layer)], l.hits as f64);
        }
        e.header("nano_cache_misses_total", "counter", "Cache misses by layer.");
        for l in &st.layers {
            e.sample("nano_cache_misses_total", &[("layer", l.layer)], l.misses as f64);
        }
        e.header("nano_cache_entries", "gauge", "Cache entries by layer.");
        for l in &st.layers {
            e.sample("nano_cache_entries", &[("layer", l.layer)], l.entries as f64);
        }
    }
    ([(header::CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8")], e.finish()).into_response()
}

pub async fn openapi() -> Response {
    ([(header::CONTENT_TYPE, "application/json")], OPENAPI_JSON).into_response()
}
