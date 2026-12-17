//! Middleware stack (outermost first): CORS → request id → metrics → auth → rate limit →
//! concurrency limit → timeout → handler. Body size limits are enforced by the extractors
//! (`DefaultBodyLimit`, see `server.rs`).
//!
//! `/health` and `/ready` bypass auth, rate limit and the concurrency limit so probes keep
//! working under load; `/metrics` needs auth (when required) but bypasses the other guards.

use crate::auth::Caller;
use crate::error::{ApiError, RequestIdExt, fill_request_id};
use crate::state::AppState;
use axum::extract::{ConnectInfo, MatchedPath, Request, State};
use axum::http::{HeaderValue, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use nano_core::{NanoError, RequestId};
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tokio::sync::OwnedSemaphorePermit;

pub const REQUEST_ID_HEADER: &str = "x-request-id";

fn is_probe(path: &str) -> bool {
    matches!(path, "/health" | "/ready")
}

fn is_unguarded(path: &str) -> bool {
    is_probe(path) || path == "/metrics"
}

/// Client-supplied ids are accepted when short and URL-safe; otherwise a UUID is used.
fn valid_request_id(v: &str) -> bool {
    !v.is_empty() && v.len() <= 64 && v.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

pub async fn request_id(mut req: Request, next: Next) -> Response {
    let id = req
        .headers()
        .get(REQUEST_ID_HEADER)
        .and_then(|v| v.to_str().ok())
        .filter(|v| valid_request_id(v))
        .map(str::to_string)
        .unwrap_or_else(|| RequestId::random().0);
    req.extensions_mut().insert(RequestIdExt(id.clone()));
    let resp = next.run(req).await;
    let mut resp = fill_request_id(resp, &id);
    if let Ok(v) = HeaderValue::from_str(&id) {
        resp.headers_mut().insert(REQUEST_ID_HEADER, v);
    }
    resp
}

pub async fn metrics(State(state): State<AppState>, req: Request, next: Next) -> Response {
    let route = req
        .extensions()
        .get::<MatchedPath>()
        .map(|m| m.as_str().to_string())
        .unwrap_or_else(|| "unmatched".to_string());
    let method = req.method().as_str().to_string();
    let t0 = Instant::now();
    state.metrics.start();
    let resp = next.run(req).await;
    state.metrics.finish(&route, &method, resp.status().as_u16(), t0.elapsed().as_secs_f64());
    resp
}

fn client_ip(req: &Request) -> String {
    req.extensions()
        .get::<ConnectInfo<SocketAddr>>()
        .map(|c| c.0.ip().to_string())
        .unwrap_or_else(|| "unknown".to_string())
}

fn bearer(req: &Request) -> Result<Option<&str>, ()> {
    match req.headers().get(header::AUTHORIZATION) {
        None => Ok(None),
        Some(v) => {
            let s = v.to_str().map_err(|_| ())?;
            let (scheme, token) = s.split_once(' ').ok_or(())?;
            if scheme.eq_ignore_ascii_case("bearer") { Ok(Some(token.trim())) } else { Err(()) }
        }
    }
}

/// Authentication + rate limiting. Failed authentication also spends a token from the
/// client IP's bucket, so key guessing is throttled like any other traffic.
pub async fn auth_and_rate(State(state): State<AppState>, mut req: Request, next: Next) -> Response {
    let path = req.uri().path().to_string();
    if is_probe(&path) {
        req.extensions_mut().insert(Caller::local());
        return next.run(req).await;
    }
    // Files of the web interface (TD-050) are public; no route handler sees this
    // request (only the static fallback serves non-API paths).
    if state.web_dir.is_some() && !crate::routes::web::is_api_path(&path) {
        return next.run(req).await;
    }
    let ip = client_ip(&req);
    let caller = match bearer(&req) {
        Ok(Some(token)) => match state.keys.verify(token) {
            Ok(c) => Ok(c),
            Err(NanoError::PermissionDenied(m)) => Err(ApiError::unauthorized(m)),
            Err(e) => Err(ApiError::new(e)),
        },
        Ok(None) if state.require_auth => Err(ApiError::unauthorized("missing API key (Authorization: Bearer <key>)")),
        Ok(None) => Ok(Caller::local()),
        Err(()) => Err(ApiError::unauthorized("malformed Authorization header; expected `Bearer <key>`")),
    };
    let caller = match caller {
        Ok(c) => c,
        Err(e) => {
            state.metrics.reject("auth");
            if let Err(wait) = state.limiter.check(&format!("ip:{ip}")) {
                state.metrics.reject("rate_limit");
                return ApiError::new(NanoError::RateLimited { retry_after_ms: wait.as_millis() as u64 })
                    .into_response();
            }
            return e.into_response();
        }
    };
    if path != "/metrics" {
        let key = match &caller.key_id {
            Some(id) => format!("key:{id}"),
            None => format!("ip:{ip}"),
        };
        if let Err(wait) = state.limiter.check(&key) {
            state.metrics.reject("rate_limit");
            return ApiError::new(NanoError::RateLimited { retry_after_ms: wait.as_millis().max(1) as u64 })
                .into_response();
        }
    }
    req.extensions_mut().insert(caller);
    next.run(req).await
}

/// A concurrency permit that a streaming handler can take over so the slot stays
/// occupied until the stream ends (not just until the headers are sent).
#[derive(Debug, Clone, Default)]
pub struct PermitSlot(pub Arc<Mutex<Option<OwnedSemaphorePermit>>>);

impl PermitSlot {
    pub fn take(&self) -> Option<OwnedSemaphorePermit> {
        self.0.lock().ok()?.take()
    }
}

/// Load shedding: beyond `api.max_concurrent_requests` requests are refused with 503
/// instead of queueing without bound.
pub async fn concurrency(State(state): State<AppState>, mut req: Request, next: Next) -> Response {
    if is_unguarded(req.uri().path()) {
        return next.run(req).await;
    }
    let permit = match state.concurrency.clone().try_acquire_owned() {
        Ok(p) => p,
        Err(_) => {
            state.metrics.reject("concurrency");
            return ApiError::new(NanoError::ResourceExhausted(format!(
                "{} requests are already in progress (api.max_concurrent_requests)",
                state.max_concurrent
            )))
            .with_retry_after(1)
            .into_response();
        }
    };
    let slot = PermitSlot(Arc::new(Mutex::new(Some(permit))));
    req.extensions_mut().insert(slot.clone());
    let resp = next.run(req).await;
    drop(slot);
    resp
}

/// `api.request_timeout_secs` for the handler. Streaming handlers return their response
/// immediately and enforce the deadline inside the stream.
pub async fn timeout(State(state): State<AppState>, req: Request, next: Next) -> Response {
    if is_unguarded(req.uri().path()) {
        return next.run(req).await;
    }
    match tokio::time::timeout(state.request_timeout, next.run(req)).await {
        Ok(r) => r,
        Err(_) => {
            state.metrics.reject("timeout");
            ApiError::new(NanoError::Timeout(state.request_timeout.as_millis() as u64)).into_response()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_id_validation() {
        assert!(valid_request_id("abc-123_x.y"));
        assert!(!valid_request_id(""));
        assert!(!valid_request_id("a b"));
        assert!(!valid_request_id(&"x".repeat(65)));
        assert!(!valid_request_id("ünicode"));
    }
}
