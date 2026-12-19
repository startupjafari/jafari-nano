//! Knowledge: `/api/v1/knowledge`, `/api/v1/knowledge/documents`, `/api/v1/knowledge/search`.
//!
//! Service collections (`_chat`: chat attachments) are left out of the lists and of searches
//! without a named collection; naming one (`?collection=_chat`) shows it.
//!
//! Every operation is scoped to the caller's tenant (API key → tenant; local access →
//! `local`). Documents are untrusted data (ARCHITECTURE §10): the store extracts them with
//! size and decompression limits, PDFs in a child process.

use super::{blocking, caller_of};
use crate::auth::Caller;
use crate::b64;
use crate::error::{ApiBytes, ApiError, ApiQuery, ApiResult};
use crate::state::AppState;
use axum::Extension;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use nano_core::{NanoError, TenantId};
use nano_knowledge::store::is_service_collection;
use nano_knowledge::{AddRequest, DocumentInfo, KnowledgeStats, PathPolicy, SearchMode, SearchOptions, SearchResults};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

pub const DEFAULT_COLLECTION: &str = "default";

#[derive(Debug, Deserialize)]
pub struct ListQuery {
    pub collection: Option<String>,
    #[serde(default = "default_list_limit")]
    pub limit: usize,
}

fn default_list_limit() -> usize {
    200
}

#[derive(Debug, Serialize)]
pub struct KnowledgeOverview {
    pub tenant: String,
    pub stats: KnowledgeStats,
    pub documents: Vec<DocumentInfo>,
    /// Total documents matching the filter (the list may be truncated by `limit`).
    pub total_documents: usize,
}

pub async fn overview(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    ApiQuery(q): ApiQuery<ListQuery>,
) -> ApiResult<axum::Json<KnowledgeOverview>> {
    let tenant = caller_of(caller).tenant;
    let store = s.services.knowledge().await?;
    let t = tenant.clone();
    let explicit = q.collection.is_some();
    let (mut stats, mut documents) =
        blocking(move || Ok((store.stats(Some(&t))?, store.list(&t, q.collection.as_deref())?))).await?;
    if !explicit {
        // Service collections (chat attachments) are listed only when asked for by name;
        // the totals still count them (disk use is real).
        documents.retain(|d| !is_service_collection(&d.collection));
        stats.collections.retain(|(c, _)| !is_service_collection(c));
    }
    let total_documents = documents.len();
    documents.truncate(q.limit.clamp(1, 10_000));
    Ok(axum::Json(KnowledgeOverview { tenant: tenant.0, stats, documents, total_documents }))
}

#[derive(Debug, Deserialize)]
pub struct SearchQuery {
    pub q: String,
    #[serde(default = "default_k")]
    pub k: usize,
    pub collection: Option<String>,
    pub mode: Option<SearchMode>,
}

fn default_k() -> usize {
    5
}

pub async fn search(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    ApiQuery(q): ApiQuery<SearchQuery>,
) -> ApiResult<axum::Json<SearchResults>> {
    if q.q.trim().is_empty() {
        return Err(ApiError::invalid("`q` must not be empty"));
    }
    if q.q.len() > 4096 {
        return Err(ApiError::invalid("`q` is longer than 4096 bytes"));
    }
    let tenant = caller_of(caller).tenant;
    let store = s.services.knowledge().await?;
    let cfg = &s.services.config.knowledge;
    let opts = SearchOptions {
        k: q.k.clamp(1, 50),
        collections: q.collection.into_iter().collect(),
        mode: q.mode.unwrap_or_default(),
        bm25_weight: cfg.bm25_weight,
        min_dense_score: cfg.dense_floor,
        ..SearchOptions::default()
    };
    let text = q.q;
    Ok(axum::Json(blocking(move || store.search(&tenant, &text, &opts)).await?))
}

/// JSON form of an upload.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AddDocument {
    #[serde(default)]
    pub collection: Option<String>,
    /// File name / title (path components are stripped).
    pub source: Option<String>,
    /// UTF-8 text (txt, md, html).
    pub content: Option<String>,
    /// Any supported format (docx, pdf, ...), base64.
    pub content_base64: Option<String>,
    /// File or directory on the daemon host, inside `knowledge.ingest_roots`.
    pub path: Option<PathBuf>,
    /// Replace a document with the same source name (default true).
    pub replace: Option<bool>,
}

#[derive(Debug, Deserialize)]
pub struct UploadQuery {
    pub collection: Option<String>,
    pub source: Option<String>,
    pub replace: Option<bool>,
}

enum Payload {
    Bytes { source: String, bytes: Vec<u8> },
    Path(PathBuf),
}

/// Add documents as a job. Three forms:
/// - `application/json` with `content` (text) or `content_base64` (any format) + `source`;
/// - `application/json` with `path` (file or directory inside `knowledge.ingest_roots`);
/// - any other content type: the raw file, with `?source=name.ext[&collection=..]`.
pub async fn add_documents(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    headers: HeaderMap,
    ApiQuery(q): ApiQuery<UploadQuery>,
    ApiBytes(body): ApiBytes,
) -> ApiResult<Response> {
    let tenant = caller_of(caller).tenant;
    let is_json = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.split(';').next().unwrap_or("").trim().eq_ignore_ascii_case("application/json"));
    let limit = s.upload_limit;
    let (collection, payload, replace) = if is_json {
        let d: AddDocument =
            serde_json::from_slice(&body).map_err(|e| ApiError::invalid(format!("invalid JSON: {e}")))?;
        let collection = d.collection.or(q.collection).unwrap_or_else(|| DEFAULT_COLLECTION.to_string());
        let replace = d.replace.unwrap_or(true);
        let payload = match (d.content, d.content_base64, d.path) {
            (Some(text), None, None) => {
                Payload::Bytes { source: d.source.unwrap_or_else(|| "document.txt".into()), bytes: text.into_bytes() }
            }
            (None, Some(b), None) => Payload::Bytes {
                source: d
                    .source
                    .ok_or_else(|| ApiError::invalid("`source` (file name) is required with `content_base64`"))?,
                bytes: b64::decode(&b).ok_or_else(|| ApiError::invalid("`content_base64` is not valid base64"))?,
            },
            (None, None, Some(p)) => Payload::Path(p),
            _ => return Err(ApiError::invalid("give exactly one of `content`, `content_base64` or `path`")),
        };
        (collection, payload, replace)
    } else {
        let source = q.source.clone().ok_or_else(|| ApiError::invalid("raw uploads need `?source=<file name>`"))?;
        (
            q.collection.clone().unwrap_or_else(|| DEFAULT_COLLECTION.to_string()),
            Payload::Bytes { source, bytes: body.to_vec() },
            q.replace.unwrap_or(true),
        )
    };
    if let Payload::Bytes { bytes, .. } = &payload {
        if bytes.len() > limit {
            return Err(ApiError::too_large(format!(
                "document is {} bytes; knowledge.max_file_mb allows {limit}",
                bytes.len()
            )));
        }
        if bytes.is_empty() {
            return Err(ApiError::invalid("document is empty"));
        }
    }
    nano_knowledge::store::validate_collection(&collection)?;
    if s.shutdown.is_cancelled() {
        return Err(NanoError::NotReady("shutting down".into()).into());
    }
    let svc = s.services.clone();
    let roots = svc.config.knowledge.ingest_roots.clone();
    let job = s.jobs.spawn("knowledge_ingest", Some(tenant.clone()), move |ctx| async move {
        if ctx.is_cancelled() {
            return Err(NanoError::Cancelled);
        }
        ctx.progress(Some(0.0), Some("opening knowledge store".into()));
        let store = svc.knowledge().await?;
        let cancel = ctx.cancel.clone();
        let c2 = ctx.clone();
        blocking(move || ingest(&store, &tenant, &collection, payload, replace, &roots, &cancel, &c2)).await
    })?;
    Ok((StatusCode::ACCEPTED, axum::Json(job)).into_response())
}

#[allow(clippy::too_many_arguments)]
fn ingest(
    store: &nano_knowledge::KnowledgeStore,
    tenant: &TenantId,
    collection: &str,
    payload: Payload,
    replace: bool,
    roots: &[PathBuf],
    cancel: &nano_core::CancellationToken,
    ctx: &crate::jobs::JobCtx,
) -> nano_core::NanoResult<serde_json::Value> {
    let mut added = Vec::new();
    let mut errors = Vec::new();
    match payload {
        Payload::Bytes { source, bytes } => {
            ctx.progress(Some(0.1), Some(format!("extracting {source}")));
            let out = store.add_bytes(&AddRequest {
                tenant,
                collection,
                source: &source,
                bytes: &bytes,
                replace_same_source: replace,
            })?;
            added.push(out);
        }
        Payload::Path(p) => {
            let policy = PathPolicy::new(roots.to_vec());
            let resolved = nano_knowledge::paths::resolve(&p, &policy)?;
            if resolved.canonical.is_dir() {
                // One store call walks and ingests the directory (per-file results); a
                // cancel requested meanwhile is reported in `note`, not applied mid-walk.
                let results = store.add_dir(tenant, collection, &p, &policy)?;
                let n = results.len().max(1);
                for (i, (source, r)) in results.into_iter().enumerate() {
                    ctx.progress(Some((i + 1) as f32 / n as f32), Some(source.clone()));
                    match r {
                        Ok(o) => added.push(o),
                        Err(e) => errors.push(serde_json::json!({ "source": source, "error": e.to_body() })),
                    }
                }
            } else {
                added.push(store.add_file(tenant, collection, &p, &policy)?);
            }
        }
    }
    let note = cancel
        .is_cancelled()
        .then_some("cancel was requested after ingestion had started; the documents below were stored");
    Ok(serde_json::json!({ "collection": collection, "documents": added, "errors": errors, "note": note }))
}

// ------------------------------------------------------------------ deletion, collections

/// `DELETE /api/v1/knowledge/documents/{id}`: removes the document, its chunks and vectors.
pub async fn delete_document(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    axum::extract::Path(id): axum::extract::Path<String>,
) -> ApiResult<axum::Json<DocumentInfo>> {
    let tenant = caller_of(caller).tenant;
    let store = s.services.knowledge().await?;
    let info = blocking(move || {
        let info = store.get(&tenant, &id)?;
        store.delete(&tenant, &id)?;
        Ok(info)
    })
    .await?;
    Ok(axum::Json(info))
}

#[derive(Debug, Serialize)]
pub struct Collection {
    pub name: String,
    pub documents: u64,
}

#[derive(Debug, Serialize)]
pub struct Collections {
    pub tenant: String,
    pub collections: Vec<Collection>,
}

pub async fn collections(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
) -> ApiResult<axum::Json<Collections>> {
    let tenant = caller_of(caller).tenant;
    let store = s.services.knowledge().await?;
    let t = tenant.clone();
    let stats = blocking(move || store.stats(Some(&t))).await?;
    let collections = stats
        .collections
        .into_iter()
        .filter(|(name, _)| !is_service_collection(name))
        .map(|(name, documents)| Collection { name, documents })
        .collect();
    Ok(axum::Json(Collections { tenant: tenant.0, collections }))
}

#[derive(Debug, Serialize)]
pub struct CollectionDeleted {
    pub collection: String,
    pub deleted_documents: u64,
}

/// `DELETE /api/v1/knowledge/collections/{name}`: every document of the caller's tenant in it.
pub async fn delete_collection(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    axum::extract::Path(name): axum::extract::Path<String>,
) -> ApiResult<axum::Json<CollectionDeleted>> {
    let tenant = caller_of(caller).tenant;
    let store = s.services.knowledge().await?;
    let n = name.clone();
    let deleted_documents = blocking(move || store.delete_collection(&tenant, &n)).await?;
    if deleted_documents == 0 {
        return Err(ApiError::new(NanoError::NotFound { kind: "collection", id: name }));
    }
    Ok(axum::Json(CollectionDeleted { collection: name, deleted_documents }))
}
