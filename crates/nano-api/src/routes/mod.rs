//! Route table and handlers. Every route is registered through [`RouteTable::add`], which
//! records `(method, path)`; the contract test compares that list with
//! `docs/api/openapi.json` in both directions.

pub mod admin;
pub mod chat;
pub mod health;
pub mod jobs;
pub mod knowledge;
pub mod memory;
pub mod models;
pub mod openai;
pub mod sse;
pub mod system;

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
