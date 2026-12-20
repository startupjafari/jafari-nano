//! Route table and handlers. Every route is registered through [`RouteTable::add`], which
//! records `(method, path)`; the contract test compares that list with
//! `docs/api/openapi.json` in both directions.

pub mod admin;
pub mod agents;
pub mod chat;
pub mod chat_attachments;
pub mod chat_tools;
pub mod genome;
pub mod health;
pub mod hub;
pub mod jobs;
pub mod knowledge;
pub mod library;
pub mod memory;
pub mod models;
pub mod openai;
pub mod sse;
pub mod system;
pub mod web;

use crate::auth::Caller;
use crate::state::AppState;
use axum::Router;
use axum::routing::MethodRouter;
use nano_core::{NanoError, NanoResult};

/// Router builder that remembers every `(METHOD, path)` it mounts.
#[derive(Debug)]
pub struct RouteTable {
    router: Router<AppState>,
    routes: Vec<(&'static str, &'static str)>,
}

impl Default for RouteTable {
    fn default() -> Self {
        RouteTable { router: Router::new(), routes: Vec::new() }
    }
}

impl RouteTable {
    pub fn add(mut self, method: &'static str, path: &'static str, handler: MethodRouter<AppState>) -> Self {
        self.routes.push((method, path));
        self.router = self.router.route(path, handler);
        self
    }

    /// Apply `f` to the router built so far (route-specific layers).
    pub fn map(mut self, f: impl FnOnce(Router<AppState>) -> Router<AppState>) -> Self {
        self.router = f(self.router);
        self
    }

    pub fn merge(mut self, other: RouteTable) -> Self {
        self.routes.extend(other.routes);
        self.router = self.router.merge(other.router);
        self
    }

    pub fn routes(&self) -> &[(&'static str, &'static str)] {
        &self.routes
    }

    pub fn into_parts(self) -> (Router<AppState>, Vec<(&'static str, &'static str)>) {
        (self.router, self.routes)
    }
}

/// Run blocking work (SQLite, hashing, extraction, embedding) off the async workers.
pub async fn blocking<T: Send + 'static>(f: impl FnOnce() -> NanoResult<T> + Send + 'static) -> NanoResult<T> {
    tokio::task::spawn_blocking(f).await.map_err(|e| NanoError::Internal(format!("blocking task panicked: {e}")))?
}

/// The authenticated caller (local when the auth middleware is not installed).
pub fn caller_of(ext: Option<axum::Extension<Caller>>) -> Caller {
    ext.map(|e| e.0).unwrap_or_else(Caller::local)
}

pub fn unix_now() -> i64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs() as i64)
}

/// `409 license_confirmation_required` (the user must confirm the license terms and
/// repeat the request with `accept_license: true`) or `403 permission_denied` (the
/// license forbids the operation). The body is the usual error envelope plus `license`:
/// the combined verdict, per-model verdicts, reasons and conditions.
pub fn license_block_response(
    block: &crate::platform::ops::LicenseBlock,
    request_id: Option<axum::Extension<crate::error::RequestIdExt>>,
) -> axum::response::Response {
    use axum::http::StatusCode;
    use axum::response::IntoResponse;
    let (status, code, kind) = if block.forbidden {
        (StatusCode::FORBIDDEN, "permission_denied", "permission_error")
    } else {
        (StatusCode::CONFLICT, LICENSE_CONFIRMATION_REQUIRED, "invalid_request_error")
    };
    let body = serde_json::json!({
        "error": {
            "code": code,
            "message": block.message(),
            "retryable": false,
            "type": kind,
            "request_id": request_id.map(|r| r.0.0),
        },
        "license": block.combined,
    });
    (status, axum::Json(body)).into_response()
}

/// Error code of a license confirmation that the request did not carry.
pub const LICENSE_CONFIRMATION_REQUIRED: &str = "license_confirmation_required";
