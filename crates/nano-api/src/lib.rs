//! # nano-api
//!
//! HTTP API v1 of Jafari Nano (Phase 11, TD-008/TD-026), served by `jafari-nano serve`:
//!
//! - service: `GET /health`, `GET /ready`, `GET /metrics` (Prometheus text), `GET /openapi.json`;
//! - OpenAI-compatible: `GET /v1/models`, `POST /v1/embeddings`, and — with an engine —
//!   `POST /v1/chat/completions`, `POST /v1/completions` (SSE streaming);
//! - native `/api/v1/*`: system, hardware, models, runtimes, router stats, benchmark,
//!   knowledge, chat attachments, cache, memory, jobs, request cancellation.
//!
//! Security defaults: loopback bind (a non-loopback bind is refused unless explicitly
//! allowed *and* authenticated), hashed API keys ([`auth`]), per-client token buckets
//! ([`limits`]), body size limits, request timeouts, a concurrency limit, structured errors
//! ([`error`]), graceful shutdown ([`server::ApiServer::serve`]).
//!
//! The spec is `docs/api/openapi.json`; a contract test keeps it equal to the route table.

pub mod admin;
pub mod agents;
pub mod attachments;
pub mod auth;
pub mod b64;
pub mod digest;
pub mod engine;
pub mod error;
pub mod jobs;
pub mod limits;
pub mod metrics;
pub mod middleware;
pub mod orchestrator;
pub mod platform;
pub mod routes;
pub mod server;
pub mod services;
pub mod state;
pub mod streams;
pub mod vision;

pub use auth::{Caller, KeyStore};
pub use engine::{Engine, PinnedModelEngine};
pub use error::{ApiError, status_for};
pub use jobs::{JobInfo, JobStage, JobState, Jobs};
pub use orchestrator::{OrchestratorEngine, attach_orchestrator};
pub use server::{ApiServer, ShutdownReport, all_routes, check_bind, shutdown_signal};
pub use services::{LiveSnapshots, Services, ServicesOptions, ensure_tls_provider, pdf_from_config};
pub use state::{AppState, ServerOptions};
