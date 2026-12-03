//! The single error type shared by every Nano component.
//!
//! Every variant has a stable machine-readable [`NanoError::code`]. The HTTP API maps
//! codes to statuses, the CLI maps them to exit codes. Messages are for humans and may
//! change; codes may not.

use serde::{Deserialize, Serialize};

/// Result alias used across the workspace.
pub type NanoResult<T> = Result<T, NanoError>;

#[derive(Debug, thiserror::Error)]
pub enum NanoError {
    /// Configuration is invalid. `field` is the dotted path, e.g. `resources.ram_budget_mb`.
    #[error("invalid configuration at `{field}`: {message}")]
    Config { field: String, message: String },

    /// The caller sent something malformed or out of range.
    #[error("invalid input: {0}")]
    InvalidInput(String),

    /// A deterministic handler cannot answer this request with certainty.
    /// Not a failure of the engine: the planner moves on to the next route.
    #[error("not applicable: {reason}")]
    NotApplicable { reason: String },

    /// A named entity (model, document, session, job, ...) does not exist.
    #[error("{kind} `{id}` not found")]
    NotFound { kind: &'static str, id: String },

    /// The operation would exceed a resource limit (RAM, VRAM, queue, context, budget).
    /// Raised *before* the work starts whenever possible.
    #[error("resource limit: {0}")]
    ResourceExhausted(String),

    /// The backend/model/runtime does not support the requested capability.
    #[error("unsupported: {0}")]
    Unsupported(String),

    /// An inference runtime or provider failed (crashed, refused, returned garbage).
    #[error("backend `{backend}` failed: {message}")]
    Backend { backend: String, message: String },

    /// A deadline elapsed.
    #[error("timed out after {0} ms")]
    Timeout(u64),

    /// The request was cancelled by the client or by shutdown.
    #[error("cancelled")]
    Cancelled,

    /// A checksum, signature or format check failed.
    #[error("integrity check failed: {0}")]
    Integrity(String),

    /// Authentication or authorization failure, or a blocked unsafe operation
    /// (path traversal, disallowed bind address, ...).
    #[error("permission denied: {0}")]
    PermissionDenied(String),

    /// Too many requests from one client.
    #[error("rate limited: retry after {retry_after_ms} ms")]
    RateLimited { retry_after_ms: u64 },

    /// The component is not ready yet (model loading, index building, daemon starting).
    #[error("not ready: {0}")]
    NotReady(String),

    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),

    /// A bug or an invariant violation. Never used for expected conditions.
    #[error("internal error: {0}")]
    Internal(String),
}

impl NanoError {
    /// Stable machine-readable code (snake_case).
    pub fn code(&self) -> &'static str {
        match self {
            NanoError::Config { .. } => "config_invalid",
            NanoError::InvalidInput(_) => "invalid_input",
            NanoError::NotApplicable { .. } => "not_applicable",
            NanoError::NotFound { .. } => "not_found",
            NanoError::ResourceExhausted(_) => "resource_exhausted",
            NanoError::Unsupported(_) => "unsupported",
            NanoError::Backend { .. } => "backend_error",
            NanoError::Timeout(_) => "timeout",
            NanoError::Cancelled => "cancelled",
            NanoError::Integrity(_) => "integrity_failed",
            NanoError::PermissionDenied(_) => "permission_denied",
            NanoError::RateLimited { .. } => "rate_limited",
            NanoError::NotReady(_) => "not_ready",
            NanoError::Io(_) => "io_error",
            NanoError::Internal(_) => "internal",
        }
    }

    /// Process exit code for the CLI. 0 is success; 1 is reserved for "generic failure".
    pub fn exit_code(&self) -> i32 {
        match self {
            NanoError::InvalidInput(_) | NanoError::NotApplicable { .. } => 2,
            NanoError::Config { .. } => 3,
            NanoError::NotFound { .. } => 4,
            NanoError::ResourceExhausted(_) | NanoError::RateLimited { .. } => 5,
            NanoError::Unsupported(_) => 6,
            NanoError::Backend { .. } | NanoError::NotReady(_) => 7,
            NanoError::Timeout(_) => 8,
            NanoError::Cancelled => 130,
            NanoError::Integrity(_) | NanoError::PermissionDenied(_) => 9,
            NanoError::Io(_) | NanoError::Internal(_) => 1,
        }
    }

    /// Whether retrying the same request later can succeed.
    pub fn is_retryable(&self) -> bool {
        matches!(
            self,
            NanoError::ResourceExhausted(_)
                | NanoError::Timeout(_)
                | NanoError::RateLimited { .. }
                | NanoError::NotReady(_)
                | NanoError::Backend { .. }
        )
    }

    pub fn config(field: impl Into<String>, message: impl Into<String>) -> Self {
        NanoError::Config { field: field.into(), message: message.into() }
    }

    pub fn not_applicable(reason: impl Into<String>) -> Self {
        NanoError::NotApplicable { reason: reason.into() }
    }

    pub fn backend(backend: impl Into<String>, message: impl Into<String>) -> Self {
        NanoError::Backend { backend: backend.into(), message: message.into() }
    }

    /// Serializable body for APIs and `--json` CLI output.
    pub fn to_body(&self) -> ErrorBody {
        ErrorBody { code: self.code().to_string(), message: self.to_string(), retryable: self.is_retryable() }
    }
}

/// Structured error as sent over the wire.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ErrorBody {
    pub code: String,
    pub message: String,
    pub retryable: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_are_stable_and_distinct() {
        let all = [
            NanoError::config("a.b", "x"),
            NanoError::InvalidInput("x".into()),
            NanoError::not_applicable("x"),
            NanoError::NotFound { kind: "model", id: "m".into() },
            NanoError::ResourceExhausted("x".into()),
            NanoError::Unsupported("x".into()),
            NanoError::backend("llama", "x"),
            NanoError::Timeout(5),
            NanoError::Cancelled,
            NanoError::Integrity("x".into()),
            NanoError::PermissionDenied("x".into()),
            NanoError::RateLimited { retry_after_ms: 1 },
            NanoError::NotReady("x".into()),
            NanoError::Io(std::io::Error::other("x")),
            NanoError::Internal("x".into()),
        ];
        let mut codes: Vec<_> = all.iter().map(|e| e.code()).collect();
        codes.sort_unstable();
        codes.dedup();
        assert_eq!(codes.len(), all.len());
        assert!(all.iter().all(|e| e.exit_code() != 0));
    }

    #[test]
    fn config_error_names_field() {
        let e = NanoError::config("resources.ram_budget_mb", "must be > 0");
        assert!(e.to_string().contains("resources.ram_budget_mb"));
        assert_eq!(e.to_body().code, "config_invalid");
    }
}
