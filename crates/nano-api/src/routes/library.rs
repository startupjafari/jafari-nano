//! Model library operations, license decisions and hardware analysis:
//! `/api/v1/models/{id}/{files,provenance,rename,clone,move,export}`,
//! `/api/v1/license/*`, `/api/v1/hardware/{report,recommend}` (ТЗ-3 §5, §8, §19–§20).
//!
//! Reading is open to any authenticated caller; whatever writes to disk (clone, move,
//! export, license decisions, disk/bandwidth measurements) needs an admin key (TD-042).
//! Destinations are server paths inside the models directory or `inference.allowed_dirs`.

use super::admin::require_admin;
use super::blocking;
use crate::auth::Caller;
use crate::error::{ApiJson, ApiQuery, ApiResult};
use crate::platform::{ops, paths};
use crate::state::AppState;
use axum::Extension;
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use nano_core::{ModelId, NanoError};
use nano_license::UseContext;
use serde::Deserialize;
use std::path::PathBuf;

fn by(c: &Caller) -> String {
    c.key_id.clone().unwrap_or_else(|| "local".into())
}

pub async fn files(State(s): State<AppState>, Path(id): Path<String>) -> ApiResult<axum::Json<serde_json::Value>> {
    let reg = s.services.models.registry().clone();
    let id = ModelId::new(id);
    let v = blocking(move || {
        let rec = reg.get(&id)?;
        let files = reg.files(&id)?;
        Ok(serde_json::json!({
            "model": id, "format": rec.spec.format, "path": rec.path, "install": rec.install,
            "total_bytes": files.iter().map(|f| f.size).sum::<u64>(), "files": files,
        }))
    })
    .await?;
    Ok(axum::Json(v))
}

/// Provenance (origin, files, original license text, parents, operations) and the full
/// license identification recorded at import.
pub async fn provenance(State(s): State<AppState>, Path(id): Path<String>) -> ApiResult<axum::Json<serde_json::Value>> {
    let reg = s.services.models.registry().clone();
    let id = ModelId::new(id);
    let v = blocking(move || {
        let rec = reg.get(&id)?;
        let extra = reg.extra(&id)?.unwrap_or_default();
        Ok(serde_json::json!({
            "model": id,
            "license": rec.spec.license,
            "license_key": reg.license_key(&rec)?,
            "identification": reg.identified(&rec)?,
            "license_file": extra.license_file,
            "provenance": extra.provenance,
        }))
    })
    .await?;
    Ok(axum::Json(v))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RenameBody {
    pub display_name: String,
}

pub async fn rename(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    Path(id): Path<String>,
    ApiJson(b): ApiJson<RenameBody>,
) -> ApiResult<axum::Json<nano_infer::ModelRecord>> {
    require_admin(caller)?;
    let reg = s.services.models.registry().clone();
    let id = ModelId::new(id);
    Ok(axum::Json(blocking(move || reg.rename(&id, &b.display_name)).await?))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CloneBody {
    pub new_id: String,
    #[serde(default)]
    pub display_name: Option<String>,
}

/// Copy the weights to a new model (a job: copying GBs takes a while).
pub async fn clone(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    Path(id): Path<String>,
    ApiJson(b): ApiJson<CloneBody>,
) -> ApiResult<Response> {
    let c = require_admin(caller)?;
    nano_infer::registry::validate_id(&b.new_id, false)?;
    let reg = s.services.models.registry().clone();
    let id = ModelId::new(id);
    reg.get(&id)?;
    let job = s.jobs.spawn("model_clone", Some(c.tenant), move |ctx| async move {
        ctx.progress(None, Some(format!("copying {id} to {}", b.new_id)));
        let rec = blocking(move || reg.clone_model(&id, &ModelId::new(b.new_id), b.display_name.as_deref())).await?;
        serde_json::to_value(rec).map_err(|e| NanoError::Internal(e.to_string()))
    })?;
    Ok((StatusCode::ACCEPTED, axum::Json(job)).into_response())
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MoveBody {
    /// Server directory inside the models directory or `inference.allowed_dirs`.
    pub destination: PathBuf,
}

/// Move the weights to another directory or drive (a job; the model is unloaded first).
pub async fn move_model(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    Path(id): Path<String>,
    ApiJson(b): ApiJson<MoveBody>,
) -> ApiResult<Response> {
    let c = require_admin(caller)?;
    let mgr = s.services.models.clone();
    let reg = mgr.registry().clone();
    let id = ModelId::new(id);
    reg.get(&id)?;
    let dest = paths::allowed_path(&reg, &b.destination)?;
    let job = s.jobs.spawn("model_move", Some(c.tenant), move |ctx| async move {
        if mgr.loaded().iter().any(|l| l.id == id) {
            mgr.unload(&id).await?;
        }
        ctx.progress(None, Some(format!("moving {id} to {}", dest.display())));
        let rec = blocking(move || reg.move_model(&id, &dest)).await?;
        serde_json::to_value(rec).map_err(|e| NanoError::Internal(e.to_string()))
    })?;
    Ok((StatusCode::ACCEPTED, axum::Json(job)).into_response())
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExportBody {
    pub destination: PathBuf,
    /// `original` (default: the files as stored) or `safetensors` (decode a `.jng`).
    #[serde(default)]
    pub format: Option<String>,
}

/// Copy a model out to `<destination>/<id>/` (a job).
pub async fn export(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    Path(id): Path<String>,
    ApiJson(b): ApiJson<ExportBody>,
) -> ApiResult<Response> {
    let c = require_admin(caller)?;
    let reg = s.services.models.registry().clone();
    let id = ModelId::new(id);
    reg.get(&id)?;
    let as_st = match b.format.as_deref() {
        None | Some("original") => false,
        Some("safetensors") => true,
        Some(o) => return Err(crate::error::ApiError::invalid(format!("unknown export format `{o}`"))),
    };
    let dest = paths::allowed_path(&reg, &b.destination)?;
    let job = s.jobs.spawn("model_export", Some(c.tenant), move |ctx| async move {
        ctx.progress(None, Some(format!("exporting {id} to {}", dest.display())));
        let files = blocking(move || {
            std::fs::create_dir_all(&dest)?;
            reg.export_model(&id, &dest, as_st)
        })
        .await?;
        Ok(serde_json::json!({ "files": files }))
    })?;
    Ok((StatusCode::ACCEPTED, axum::Json(job)).into_response())
}

// ------------------------------------------------------------------ license

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LicenseBody {
    pub models: Vec<String>,
    /// `local_use`, `commercial_use`, `modify_weights`, `quantize`, `merge`,
    /// `create_derivative`, `distill`, `redistribute`, `redistribute_derivative`.
    pub operation: String,
    #[serde(default)]
    pub commercial: bool,
    #[serde(default)]
    pub will_distribute: bool,
}

pub async fn evaluate(
    State(s): State<AppState>,
    ApiJson(b): ApiJson<LicenseBody>,
) -> ApiResult<axum::Json<serde_json::Value>> {
    let op = ops::parse_operation(&b.operation)?;
    let ctx = UseContext { commercial: b.commercial, will_distribute: b.will_distribute };
    let reg = s.services.models.registry().clone();
    Ok(axum::Json(blocking(move || ops::evaluate_license(&reg, &b.models, op, ctx)).await?))
}

/// Record the user's confirmation for each model (`LocalUse` also unlocks loading).
pub async fn accept(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    ApiJson(b): ApiJson<LicenseBody>,
) -> ApiResult<axum::Json<serde_json::Value>> {
    let c = require_admin(caller)?;
    let op = ops::parse_operation(&b.operation)?;
    let ctx = UseContext { commercial: b.commercial, will_distribute: b.will_distribute };
    let reg = s.services.models.registry().clone();
    let who = by(&c);
    let accepted = blocking(move || ops::accept_license(&reg, &b.models, op, ctx, &who)).await?;
    Ok(axum::Json(serde_json::json!({ "accepted": accepted })))
}

pub async fn acceptances(State(s): State<AppState>) -> ApiResult<axum::Json<serde_json::Value>> {
    let reg = s.services.models.registry().clone();
    let all = blocking(move || reg.acceptances()).await?;
    Ok(axum::Json(serde_json::json!({ "acceptances": all })))
}

// ------------------------------------------------------------------ hardware

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReportParams {
    /// Run the memory bandwidth test (~1 s).
    #[serde(default)]
    pub bandwidth: bool,
    /// Measure sequential read speed in this server directory (writes a 256 MiB file).
    #[serde(default)]
    pub disk: Option<PathBuf>,
}

pub async fn hardware_report(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    ApiQuery(q): ApiQuery<ReportParams>,
) -> ApiResult<axum::Json<nano_resources::HardwareReport>> {
    if q.bandwidth || q.disk.is_some() {
        // Measurements load the machine and write to disk.
        require_admin(caller)?;
    }
    let disk = match &q.disk {
        Some(d) => Some(paths::allowed_path(s.services.models.registry(), d)?),
        None => None,
    };
    let bandwidth = q.bandwidth;
    Ok(axum::Json(blocking(move || Ok(ops::hardware_report(bandwidth, disk))).await?))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecommendParams {
    pub model: String,
    #[serde(default)]
    pub context: Option<u32>,
}

pub async fn hardware_recommend(
    State(s): State<AppState>,
    ApiQuery(q): ApiQuery<RecommendParams>,
) -> ApiResult<axum::Json<serde_json::Value>> {
    let reg = s.services.models.registry().clone();
    let id = ModelId::new(q.model);
    let side = s.services.config.vision.max_side_px;
    Ok(axum::Json(blocking(move || ops::recommend_for(&reg, &id, q.context, side)).await?))
}

/// `GET /api/v1/storage/dirs` (admin): the server directories inside which server paths
/// (import, move, export, disk test, download destination) are accepted — the models
/// directory, `downloads.dir` and `inference.allowed_dirs` — with free and total space of
/// their volume (`null` when it cannot be read). A directory that does not exist yet is
/// listed with `exists: false` (space then comes from its nearest existing ancestor).
pub async fn storage_dirs(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
) -> ApiResult<axum::Json<serde_json::Value>> {
    require_admin(caller)?;
    let reg = s.services.platform.registry().clone();
    let downloads = s.services.config.downloads.dir.clone();
    let dirs = blocking(move || {
        let mut list: Vec<(PathBuf, &'static str)> = vec![(reg.models_dir().to_path_buf(), "models")];
        if let Some(d) = downloads {
            list.push((d, "downloads"));
        }
        list.extend(reg.allowed_dirs().iter().cloned().map(|d| (d, "allowed")));
        let mut seen = std::collections::HashSet::new();
        let out: Vec<serde_json::Value> = list
            .into_iter()
            .filter(|(p, _)| seen.insert(p.clone()))
            .map(|(p, kind)| {
                let existing = p.ancestors().find(|a| a.exists()).map(std::path::Path::to_path_buf);
                let (free, total) = match &existing {
                    Some(e) => (fs4::available_space(e).ok(), fs4::total_space(e).ok()),
                    None => (None, None),
                };
                serde_json::json!({
                    "path": p, "kind": kind, "exists": p.is_dir(), "free_bytes": free, "total_bytes": total,
                })
            })
            .collect();
        Ok(out)
    })
    .await?;
    Ok(axum::Json(serde_json::json!({ "dirs": dirs })))
}
