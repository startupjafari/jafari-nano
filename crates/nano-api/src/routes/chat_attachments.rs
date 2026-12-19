//! `POST /api/v1/chat/attachments`, `DELETE /api/v1/chat/attachments/{id}`: files attached
//! to chat messages (see [`crate::attachments`]). Scoped to the caller's tenant.

use super::caller_of;
use crate::attachments::{self, AttachmentInfo};
use crate::auth::Caller;
use crate::error::{ApiBytes, ApiError, ApiQuery, ApiResult};
use crate::state::AppState;
use axum::Extension;
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use nano_core::{Mode, NanoError};
use serde::{Deserialize, Serialize};

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UploadQuery {
    /// File name with its extension (`report.docx`); path components are stripped.
    pub name: String,
    /// Mode the inline/indexed kind is reported for (default `engine.default_mode`).
    pub mode: Option<Mode>,
}

/// The raw file is the body (any content type), as for `POST /api/v1/knowledge/documents`.
/// `201` with [`AttachmentInfo`]; extraction and indexing finish before the response.
pub async fn upload(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    ApiQuery(q): ApiQuery<UploadQuery>,
    ApiBytes(body): ApiBytes,
) -> ApiResult<Response> {
    if q.name.trim().is_empty() || q.name.len() > 255 {
        return Err(ApiError::invalid("`name` must be 1-255 bytes"));
    }
    if body.len() > s.upload_limit {
        return Err(ApiError::too_large(format!(
            "the file is {} bytes; knowledge.max_file_mb allows {}",
            body.len(),
            s.upload_limit
        )));
    }
    if s.shutdown.is_cancelled() {
        return Err(NanoError::NotReady("shutting down".into()).into());
    }
    let tenant = caller_of(caller).tenant;
    let mode = q.mode.unwrap_or(s.services.config.engine.default_mode);
    let info: AttachmentInfo = attachments::upload(&s.services, &tenant, &q.name, body, mode).await?;
    Ok((StatusCode::CREATED, axum::Json(info)).into_response())
}

#[derive(Debug, Serialize)]
pub struct Deleted {
    pub id: String,
    pub name: String,
    pub deleted: bool,
}

pub async fn delete(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    Path(id): Path<String>,
) -> ApiResult<axum::Json<Deleted>> {
    let tenant = caller_of(caller).tenant;
    let info = attachments::delete(&s.services, &tenant, &id).await?;
    Ok(axum::Json(Deleted { id: info.id, name: info.source, deleted: true }))
}
