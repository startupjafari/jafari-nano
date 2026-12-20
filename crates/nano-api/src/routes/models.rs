//! Native model management: `/api/v1/models[...]`.
//!
//! The daemon's single `ModelManager` owns every loaded instance (TD-007): loading through
//! the API, the CLI client mode or the engine shares one llama-server per model.

use super::{blocking, caller_of};
use crate::auth::Caller;
use crate::error::{ApiError, ApiJson, ApiQuery, ApiResult};
use crate::state::AppState;
use axum::Extension;
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use nano_core::{CompatibilityReport, ModelId, NanoError, NeuralTier};
use nano_infer::{ImportMode, ImportOptions, ModelStatus};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Serialize)]
pub struct ModelList {
    pub models: Vec<ModelStatus>,
}

pub async fn list(State(s): State<AppState>) -> ApiResult<axum::Json<ModelList>> {
    let mgr = s.services.models.clone();
    Ok(axum::Json(ModelList { models: blocking(move || mgr.list()).await? }))
}

#[derive(Debug, Serialize)]
pub struct ModelDetail {
    #[serde(flatten)]
    pub status: ModelStatus,
    /// What loading it would need and whether it fits (estimate until measured).
    pub compatibility: Option<CompatibilityReport>,
    pub compatibility_error: Option<nano_core::ErrorBody>,
}

pub async fn get(State(s): State<AppState>, Path(id): Path<String>) -> ApiResult<axum::Json<ModelDetail>> {
    let mgr = s.services.models.clone();
    let id = ModelId::new(id);
    let detail = blocking(move || {
        let status = mgr.status(&id)?;
        let (compatibility, compatibility_error) = match mgr.compatibility(&id) {
            Ok(r) => (Some(r), None),
            Err(e) => (None, Some(e.to_body())),
        };
        Ok(ModelDetail { status, compatibility, compatibility_error })
    })
    .await?;
    Ok(axum::Json(detail))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AddModel {
    /// Path of a GGUF file on the daemon host, inside `inference.models_dir`.
    pub path: PathBuf,
    pub id: Option<String>,
    #[serde(default)]
    pub mode: Option<ImportMode>,
    pub sha256: Option<String>,
    pub display_name: Option<String>,
    pub tier: Option<NeuralTier>,
    /// Vision projector (`mmproj-*.gguf`) to link, inside the models directory or an
    /// allowed directory like `path`. A directory import links the one it holds.
    #[serde(default)]
    pub projector: Option<PathBuf>,
    /// Accept a projector license that differs from the model's.
    #[serde(default)]
    pub accept_projector_license: bool,
}

/// Register a local GGUF (hashing takes seconds on GB files → a job). API callers may
/// only import files already inside the models directory (`restrict_sources`); the CLI
/// imports other paths itself, as the user who owns them. An admin key is needed: the
/// import copies, moves or links files on the server (TD-042, like clone/move/export).
pub async fn add(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    ApiJson(req): ApiJson<AddModel>,
) -> ApiResult<Response> {
    let caller = super::admin::require_admin(caller)?;
    if let Some(id) = &req.id {
        nano_infer::registry::validate_id(id, false)?;
    }
    let mgr = s.services.models.clone();
    let job = s.jobs.spawn("model_add", Some(caller.tenant), move |ctx| async move {
        if ctx.is_cancelled() {
            return Err(NanoError::Cancelled);
        }
        ctx.progress(None, Some(format!("hashing {}", req.path.display())));
        let opts = ImportOptions {
            id: req.id.map(ModelId::new),
            mode: req.mode.unwrap_or(ImportMode::InPlace),
            expected_sha256: req.sha256,
            display_name: req.display_name,
            license: None,
            tier: req.tier,
            restrict_sources: true,
            projector: req.projector,
            accept_projector_license: req.accept_projector_license,
            ..ImportOptions::default()
        };
        let rec = blocking(move || mgr.registry().add_local(&req.path, &opts)).await?;
        serde_json::to_value(rec).map_err(|e| NanoError::Internal(e.to_string()))
    })?;
    Ok((StatusCode::ACCEPTED, axum::Json(job)).into_response())
}

#[derive(Debug, Deserialize)]
pub struct RemoveQuery {
    /// Also delete the weights file when Nano owns it (copied/moved/hard-linked).
    #[serde(default)]
    pub delete_file: bool,
}

#[derive(Debug, Serialize)]
pub struct Removed {
    pub removed: ModelId,
    pub was_loaded: bool,
}

/// Unload (if loaded) and remove from the registry. An admin key is needed: the library
/// is shared by every tenant, and `delete_file` deletes downloaded weights from disk.
pub async fn remove(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    Path(id): Path<String>,
    ApiQuery(q): ApiQuery<RemoveQuery>,
) -> ApiResult<axum::Json<Removed>> {
    super::admin::require_admin(caller)?;
    let id = ModelId::new(id);
    let mgr = s.services.models.clone();
    mgr.registry().get(&id)?;
    let was_loaded = mgr.loaded().iter().any(|l| l.id == id);
    if was_loaded {
        mgr.unload(&id).await?;
    }
    let rid = id.clone();
    blocking(move || mgr.registry().remove(&rid, q.delete_file)).await?;
    Ok(axum::Json(Removed { removed: id, was_loaded }))
}

/// Load a model (a job: loading a 2 GB model takes seconds; admission runs first and
/// rejects a model that does not fit the RAM budget before any process starts).
pub async fn load(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    Path(id): Path<String>,
) -> ApiResult<Response> {
    let id = ModelId::new(id);
    let mgr = s.services.models.clone();
    // Fail fast on unknown ids instead of creating a job that fails.
    mgr.registry().get(&id)?;
    if s.shutdown.is_cancelled() {
        return Err(NanoError::NotReady("shutting down".into()).into());
    }
    let job = s.jobs.spawn("model_load", Some(caller_of(caller).tenant), move |ctx| async move {
        ctx.progress(None, Some(format!("loading {id}")));
        let lease = mgr.acquire(&id, &ctx.cancel).await?;
        drop(lease);
        let info = mgr
            .loaded()
            .into_iter()
            .find(|l| l.id == id)
            .ok_or_else(|| NanoError::Internal(format!("`{id}` was unloaded right after loading")))?;
        serde_json::to_value(info).map_err(|e| NanoError::Internal(e.to_string()))
    })?;
    Ok((StatusCode::ACCEPTED, axum::Json(job)).into_response())
}

#[derive(Debug, Serialize)]
pub struct Unloaded {
    pub unloaded: ModelId,
}

/// Unload now (in-flight generations of the model are cancelled).
pub async fn unload(State(s): State<AppState>, Path(id): Path<String>) -> ApiResult<axum::Json<Unloaded>> {
    let id = ModelId::new(id);
    let mgr = s.services.models.clone();
    match mgr.unload(&id).await {
        Ok(()) => Ok(axum::Json(Unloaded { unloaded: id })),
        Err(NanoError::NotFound { .. }) if mgr.registry().get(&id).is_ok() => {
            Err(ApiError::new(NanoError::NotFound { kind: "loaded model", id: id.to_string() }))
        }
        Err(e) => Err(e.into()),
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VisionChange {
    /// Switch image input on/off (the projector stays linked).
    pub enabled: Option<bool>,
    /// Link this projector (path on the daemon host, inside the models directory or an
    /// allowed directory), replacing the current link.
    pub projector: Option<PathBuf>,
    /// How to place a newly linked projector (default: in place).
    #[serde(default)]
    pub mode: Option<ImportMode>,
    #[serde(default)]
    pub accept_license: bool,
    /// Forget the projector (with `delete_file`: also delete it when Nano owns it).
    #[serde(default)]
    pub unlink: bool,
    #[serde(default)]
    pub delete_file: bool,
}

#[derive(Debug, Serialize)]
pub struct VisionChanged {
    #[serde(flatten)]
    pub status: ModelStatus,
    /// The model was loaded with the old setting and has been unloaded: the next request
    /// loads it with (or without) its projector.
    pub unloaded: bool,
}

/// `POST /api/v1/models/{id}/vision`: link, unlink or switch the vision projector of a GGUF
/// model. Admin only (files on the server, a shared model). A loaded model whose instance
/// no longer matches is unloaded (in-flight generations of it are cancelled).
pub async fn vision(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    Path(id): Path<String>,
    ApiJson(req): ApiJson<VisionChange>,
) -> ApiResult<axum::Json<VisionChanged>> {
    super::admin::require_admin(caller)?;
    let id = ModelId::new(id);
    let mgr = s.services.models.clone();
    mgr.registry().get(&id)?;
    if req.unlink && (req.projector.is_some() || req.enabled.is_some()) {
        return Err(ApiError::invalid("`unlink` cannot be combined with `projector` or `enabled`"));
    }
    if req.projector.is_none() && req.enabled.is_none() && !req.unlink {
        return Err(ApiError::invalid("nothing to change: set `enabled`, `projector` or `unlink`"));
    }
    let (m2, id2) = (mgr.clone(), id.clone());
    blocking(move || {
        let reg = m2.registry();
        if req.unlink {
            reg.unlink_projector(&id2, req.delete_file)?;
        }
        if let Some(p) = &req.projector {
            let opts = nano_infer::projector::LinkOptions {
                mode: req.mode.unwrap_or(ImportMode::InPlace),
                restrict_sources: true,
                accept_license: req.accept_license,
                ..Default::default()
            };
            reg.link_projector(&id2, p, &opts)?;
        }
        if let Some(on) = req.enabled {
            reg.set_vision_enabled(&id2, on)?;
        }
        Ok(())
    })
    .await?;
    let reload = mgr.status(&id)?.vision.is_some_and(|v| v.reload_required)
        || (req.unlink && mgr.loaded().iter().any(|l| l.id == id && l.vision));
    if reload {
        mgr.unload(&id).await?;
    }
    Ok(axum::Json(VisionChanged { status: mgr.status(&id)?, unloaded: reload }))
}
