//! Admin endpoints: `/api/v1/keys`, `/api/v1/logs`, `/api/v1/config`,
//! `/api/v1/optimize/recommendations`.
//!
//! All of them need an admin caller (an admin API key, or unauthenticated local access
//! when `api.require_auth = false`; see [`crate::auth`]). Output is redacted
//! ([`crate::admin`]); key secrets are shown exactly once, in the create response.

use super::{blocking, caller_of};
use crate::admin::{self, ConfigView};
use crate::auth::{Caller, CreatedKey, KeyInfo};
use crate::error::{ApiError, ApiJson, ApiQuery, ApiResult};
use crate::state::AppState;
use axum::Extension;
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use nano_core::NanoError;
use serde::{Deserialize, Serialize};

pub(crate) fn require_admin(caller: Option<Extension<Caller>>) -> ApiResult<Caller> {
    let c = caller_of(caller);
    if c.admin {
        Ok(c)
    } else {
        Err(ApiError::new(NanoError::PermissionDenied(
            "this endpoint needs an admin API key (jafari-nano api-keys create <name> --admin)".into(),
        )))
    }
}

// ------------------------------------------------------------------ keys

#[derive(Debug, Serialize)]
pub struct KeyList {
    pub require_auth: bool,
    pub keys: Vec<KeyInfo>,
}

pub async fn keys_list(State(s): State<AppState>, caller: Option<Extension<Caller>>) -> ApiResult<axum::Json<KeyList>> {
    require_admin(caller)?;
    let st = s.clone();
    let keys = blocking(move || st.keys.list()).await?;
    Ok(axum::Json(KeyList { require_auth: s.require_auth, keys }))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CreateKey {
    pub name: String,
    pub tenant: Option<String>,
    #[serde(default)]
    pub admin: bool,
}

pub async fn keys_create(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    ApiJson(body): ApiJson<CreateKey>,
) -> ApiResult<Response> {
    require_admin(caller)?;
    let created: CreatedKey =
        blocking(move || s.keys.create_with(&body.name, body.tenant.as_deref(), body.admin)).await?;
    Ok((StatusCode::CREATED, axum::Json(created)).into_response())
}

pub async fn keys_revoke(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    Path(id): Path<String>,
) -> ApiResult<axum::Json<KeyInfo>> {
    require_admin(caller)?;
    Ok(axum::Json(blocking(move || s.keys.revoke(&id)).await?))
}

// ------------------------------------------------------------------ logs

#[derive(Debug, Deserialize)]
pub struct LogsQuery {
    #[serde(default = "default_tail")]
    pub tail: usize,
}

fn default_tail() -> usize {
    200
}

/// Most lines one request returns.
pub const MAX_TAIL: usize = 5000;

#[derive(Debug, Serialize)]
pub struct Logs {
    pub file: String,
    /// Size of the log file in bytes.
    pub file_bytes: u64,
    pub lines: Vec<String>,
    pub redaction: &'static str,
}

pub async fn logs(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    ApiQuery(q): ApiQuery<LogsQuery>,
) -> ApiResult<axum::Json<Logs>> {
    require_admin(caller)?;
    if q.tail == 0 || q.tail > MAX_TAIL {
        return Err(ApiError::invalid(format!("`tail` must be 1-{MAX_TAIL}")));
    }
    let cfg = s.services.config.clone();
    let path = admin::log_path(&cfg);
    let home = admin::home_dir();
    if !path.exists() {
        return Err(ApiError::new(NanoError::Unsupported(if cfg.logging.to_file {
            "no log file yet (logging.to_file = true; it appears with the first log line)".into()
        } else {
            "file logging is off (set logging.to_file = true); the daemon logs to stderr / the service journal".into()
        })));
    }
    let (lines, file_bytes) = blocking(move || admin::tail(&path, q.tail)).await?;
    let lines = lines.iter().map(|l| admin::redact_str(l, home.as_deref())).collect();
    let file = admin::redact_str(&admin::log_path(&cfg).display().to_string(), admin::home_dir().as_deref());
    Ok(axum::Json(Logs { file, file_bytes, lines, redaction: admin::REDACTION }))
}

// ------------------------------------------------------------------ config

pub async fn config(State(s): State<AppState>, caller: Option<Extension<Caller>>) -> ApiResult<axum::Json<ConfigView>> {
    require_admin(caller)?;
    Ok(axum::Json(admin::config_view(&s.services.config, s.services.config_origin())?))
}

// ------------------------------------------------------------------ optimize

#[derive(Debug, Deserialize)]
pub struct RecommendQuery {
    /// GGUF file name in the models dir (default: `inference.default_model`).
    pub model: Option<String>,
    #[serde(default)]
    pub workload: nano_optimize::Workload,
}

/// `nano-optimize` recommendations for this machine (read-only; applying them stays a CLI
/// action: `jafari-nano optimize apply`). Hashes the model file for the autotune lookup,
/// so the first call for a large model takes seconds.
pub async fn optimize_recommendations(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    ApiQuery(q): ApiQuery<RecommendQuery>,
) -> ApiResult<axum::Json<serde_json::Value>> {
    require_admin(caller)?;
    if let Some(m) = &q.model
        && (m.is_empty() || m.contains(['/', '\\']) || m.contains("..") || m.len() > 255)
    {
        return Err(ApiError::invalid("`model` must be a file name in the models dir (no path)"));
    }
    let cfg = (*s.services.config).clone();
    let origin = s.services.config_origin().clone();
    let report = blocking(move || {
        let ctx = nano_optimize::RunContext { config: cfg.clone(), sources: origin.sources, json: true };
        let input = nano_optimize::cli::InputArgs {
            model: q.model,
            models_dir: Some(cfg.models_dir()),
            runtime_dir: Some(cfg.runtime_dir()),
            bench: Vec::new(),
            workload: q.workload,
            data_dir: None,
            tolerance: nano_optimize::GatePolicy::default().tolerance,
        };
        let (report, _) = nano_optimize::cli::build_report(&input, &ctx)?;
        serde_json::to_value(report).map_err(|e| NanoError::Internal(format!("report: {e}")))
    })
    .await?;
    let mut report = report;
    admin::redact(&mut report, admin::home_dir().as_deref());
    Ok(axum::Json(report))
}
