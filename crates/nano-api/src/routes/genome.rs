//! Jafari Neural Genome and Fusion: `/api/v1/genome/*`, `/api/v1/fusion/*` (ТЗ-3 §9–§12).
//!
//! `convert` is a format conversion with one fixed codec policy; `optimize` runs the
//! Jafari Nano Optimization pipeline (per-tensor precision search under a profile, Quality
//! Guard, report — [`crate::platform::optimize`]). Long operations are daemon
//! jobs (`GET /api/v1/jobs/{id}` for progress, `POST /api/v1/jobs/{id}/cancel`); their
//! outputs are new registered models with provenance, the inputs are never modified.

use super::admin::require_admin;
use super::{blocking, license_block_response};
use crate::auth::Caller;
use crate::error::{ApiJson, ApiResult, RequestIdExt};
use crate::platform::{ops, optimize};
use crate::state::AppState;
use axum::Extension;
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use nano_core::{ModelId, NanoError};
use serde::Deserialize;
use std::sync::Arc;

fn by(c: &Caller) -> String {
    c.key_id.clone().unwrap_or_else(|| "local".into())
}

pub async fn inspect(State(s): State<AppState>, Path(id): Path<String>) -> ApiResult<axum::Json<serde_json::Value>> {
    let reg = s.services.models.registry().clone();
    let id = ModelId::new(id);
    Ok(axum::Json(blocking(move || ops::inspect_jng(&reg, &id)).await?))
}

/// Full integrity pass (reads every byte): a job.
pub async fn verify(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    Path(id): Path<String>,
) -> ApiResult<Response> {
    let c = super::caller_of(caller);
    let reg = s.services.models.registry().clone();
    let id = ModelId::new(id);
    reg.get(&id)?;
    let job = s.jobs.spawn("genome_verify", Some(c.tenant), move |ctx| async move {
        ctx.progress(None, Some(format!("verifying {id}")));
        blocking(move || ops::verify_model(&reg, &id)).await
    })?;
    Ok((StatusCode::ACCEPTED, axum::Json(job)).into_response())
}

/// safetensors → `.jng` with one codec policy, registered as a new model (a job).
pub async fn convert(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    rid: Option<Extension<RequestIdExt>>,
    ApiJson(req): ApiJson<ops::ConvertRequest>,
) -> ApiResult<Response> {
    let c = require_admin(caller)?;
    let reg = s.services.models.registry().clone();
    let (r2, req2, who) = (reg.clone(), req.clone(), by(&c));
    let pre = blocking(move || ops::convert_preflight(&r2, &req2, &who)).await?;
    let (rec, op) = match pre {
        Ok(v) => v,
        Err(block) => return Ok(license_block_response(&block, rid)),
    };
    let job = s.jobs.spawn("genome_convert", Some(c.tenant), move |ctx| async move {
        let cancel = ctx.cancel.clone();
        let pctx = ctx.clone();
        let progress: Arc<dyn Fn(f32, String) + Send + Sync> = Arc::new(move |f, m| pctx.progress(Some(f), Some(m)));
        let rec = blocking(move || ops::convert_to_jng(&reg, &req, &rec, op, &cancel, progress)).await?;
        serde_json::to_value(rec).map_err(|e| NanoError::Internal(e.to_string()))
    })?;
    Ok((StatusCode::ACCEPTED, axum::Json(job)).into_response())
}

/// The optimization pipeline as a job (admin). Progress: `stage` (11 pipeline stages),
/// `progress` = overall fraction, `message` = the stage's status line. Cancel stops at the
/// next unit of work; the work directory in the data dir stays and a new request resumes
/// it. The result (`optimize::OptimizeResult`) embeds the full report; a model is
/// registered only when the Quality Guard passed.
pub async fn optimize(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    rid: Option<Extension<RequestIdExt>>,
    ApiJson(req): ApiJson<optimize::OptimizeRequest>,
) -> ApiResult<Response> {
    let c = require_admin(caller)?;
    let reg = s.services.models.registry().clone();
    let data_dir = s.services.data_dir();
    let (r2, req2, who) = (reg.clone(), req.clone(), by(&c));
    let pre = blocking(move || optimize::optimize_preflight(&r2, &data_dir, &req2, &who)).await?;
    let plan = match pre {
        Ok(p) => p,
        Err(block) => return Ok(license_block_response(&block, rid)),
    };
    let job = s.jobs.spawn("genome_optimize", Some(c.tenant), move |ctx| async move {
        let token = nano_pipeline::CancelToken::new();
        let (t2, job_cancel) = (token.clone(), ctx.cancel.clone());
        let watcher = tokio::spawn(async move {
            job_cancel.cancelled().await;
            t2.cancel();
        });
        let count = nano_pipeline::Stage::ALL.len();
        let pctx = ctx.clone();
        let res = blocking(move || {
            let sink = move |e: &nano_pipeline::ProgressEvent| {
                let index = nano_pipeline::Stage::ALL.iter().position(|s| *s == e.stage).unwrap_or(0);
                pctx.stage(e.stage.name(), index, count, e.fraction as f32, Some(e.message.clone()));
            };
            optimize::run_optimize(&reg, &req, &plan, &token, &sink)
        })
        .await;
        watcher.abort();
        serde_json::to_value(res?).map_err(|e| NanoError::Internal(e.to_string()))
    })?;
    Ok((StatusCode::ACCEPTED, axum::Json(job)).into_response())
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AnalyzeBody {
    pub models: Vec<String>,
    #[serde(default)]
    pub base: Option<String>,
    /// Weight similarity (reads a bounded sample of every tensor). Default true.
    #[serde(default)]
    pub similarity: Option<bool>,
}

pub async fn analyze(
    State(s): State<AppState>,
    ApiJson(b): ApiJson<AnalyzeBody>,
) -> ApiResult<axum::Json<nano_fusion::CompatibilityReport>> {
    let reg = s.services.models.registry().clone();
    let sim = b.similarity.unwrap_or(true);
    Ok(axum::Json(blocking(move || ops::fusion_analyze(&reg, &b.models, b.base.as_deref(), sim)).await?))
}

/// Merge registered safetensors models into a new model (a job). License check first:
/// `merge` and `create_derivative` over all inputs.
pub async fn merge(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    rid: Option<Extension<RequestIdExt>>,
    ApiJson(req): ApiJson<ops::MergeRequest>,
) -> ApiResult<Response> {
    let c = require_admin(caller)?;
    let reg = s.services.models.registry().clone();
    let (r2, req2, who) = (reg.clone(), req.clone(), by(&c));
    let pre = blocking(move || ops::merge_preflight(&r2, &req2, &who)).await?;
    let plan = match pre {
        Ok(p) => p,
        Err(block) => return Ok(license_block_response(&block, rid)),
    };
    let job = s.jobs.spawn("fusion_merge", Some(c.tenant), move |ctx| async move {
        ctx.progress(Some(0.0), Some(format!("merging {} models", req.models.len())));
        let cancel = ctx.cancel.clone();
        let (rec, summary) = blocking(move || ops::merge_models(&reg, &req, &plan, &cancel)).await?;
        ctx.progress(Some(1.0), Some("registered".into()));
        Ok(serde_json::json!({ "model": rec, "merge": summary }))
    })?;
    Ok((StatusCode::ACCEPTED, axum::Json(job)).into_response())
}
