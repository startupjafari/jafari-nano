//! Model Hub and Download Manager: `/api/v1/hub/*`, `/api/v1/downloads/*` (ТЗ-3 §4, §6).
//!
//! Catalog reads are open to any authenticated caller, except the `url` source (the
//! daemon would fetch any address the caller names — SSRF); enqueueing, pausing,
//! resuming, cancelling and changing download settings write to the server's disks and
//! need an admin key (TD-042). Tokens never appear in responses: URLs are redacted and only the
//! names of sources with a configured token are listed.

use super::admin::require_admin;
use super::{blocking, license_block_response};
use crate::auth::Caller;
use crate::error::{ApiError, ApiJson, ApiQuery, ApiResult, RequestIdExt};
use crate::platform::ops::{LicenseInput, license_gate};
use crate::platform::{DownloadRef, MODEL_REF_KIND, Platform, available_space, paths};
use crate::state::AppState;
use axum::Extension;
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use futures_util::StreamExt;
use nano_core::{JobId, ModelId, NanoError, NanoResult};
use nano_download::{DownloadRequest, FileRequest, JobRecord};
use nano_hub::{Components, PlanRequest, SearchQuery, SortBy, SourceKind, StorageFormat};
use nano_license::{Operation, UseContext};
use serde::Deserialize;
use std::path::PathBuf;
use std::sync::Arc;

/// Free space kept on a download volume beyond the plan's size.
pub const FREE_SPACE_MARGIN: u64 = 512 << 20;

pub fn parse_source(s: &str) -> NanoResult<SourceKind> {
    match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "huggingface" | "hugging_face" | "hf" => Ok(SourceKind::HuggingFace),
        "modelscope" | "model_scope" | "ms" => Ok(SourceKind::ModelScope),
        "github" | "git_hub" | "gh" => Ok(SourceKind::GitHub),
        "url" => Ok(SourceKind::Url),
        "bucket" => Ok(SourceKind::Bucket),
        "local" => Ok(SourceKind::Local),
        other => Err(NanoError::InvalidInput(format!(
            "unknown source `{other}`; one of huggingface, modelscope, github, url, local"
        ))),
    }
}

/// The direct-URL source makes the daemon send requests to any host a caller names
/// (internal services, cloud metadata endpoints, other loopback daemons) and returns
/// what it learns (status, size, the first bytes of an error body). That is a
/// server-side request on the caller's behalf: only admins may do it, like downloads.
fn check_source_access(kind: SourceKind, caller: Option<Extension<Caller>>) -> ApiResult<()> {
    if kind == SourceKind::Url {
        require_admin(caller).map_err(|_| {
            ApiError::new(NanoError::PermissionDenied(
                "the `url` source fetches arbitrary addresses from the server: it needs an admin API key".into(),
            ))
        })?;
    }
    Ok(())
}

fn platform(s: &AppState) -> Arc<Platform> {
    s.services.platform.clone()
}

// ------------------------------------------------------------------ catalog

pub async fn sources(State(s): State<AppState>) -> ApiResult<axum::Json<serde_json::Value>> {
    let p = platform(&s);
    let tokens = p.token_sources();
    let sources: Vec<serde_json::Value> = p
        .hub()
        .kinds()
        .into_iter()
        .map(|k| serde_json::json!({ "source": k.as_str(), "token_configured": tokens.contains(&k.as_str()) }))
        .collect();
    Ok(axum::Json(serde_json::json!({ "sources": sources, "note": p.hub_note() })))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SearchParams {
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default)]
    pub q: Option<String>,
    #[serde(default)]
    pub author: Option<String>,
    #[serde(default)]
    pub task: Option<String>,
    #[serde(default)]
    pub format: Option<StorageFormat>,
    #[serde(default)]
    pub sort: Option<SortBy>,
    #[serde(default)]
    pub limit: Option<u32>,
    #[serde(default)]
    pub cursor: Option<String>,
}

impl SearchParams {
    /// The source and the nano-hub query (also used by the CLI without a daemon).
    pub fn into_query(self) -> NanoResult<(SourceKind, SearchQuery)> {
        let kind = parse_source(self.source.as_deref().unwrap_or("huggingface"))?;
        let query = SearchQuery {
            text: self.q.filter(|t| !t.trim().is_empty()),
            author: self.author,
            task: self.task,
            tags: Vec::new(),
            format: self.format,
            sort: self.sort.unwrap_or_default(),
            limit: self.limit.unwrap_or(0),
            cursor: self.cursor,
        };
        Ok((kind, query))
    }
}

pub async fn search(
    State(s): State<AppState>,
    ApiQuery(q): ApiQuery<SearchParams>,
) -> ApiResult<axum::Json<nano_hub::types::SearchPage>> {
    let (kind, query) = q.into_query()?;
    Ok(axum::Json(platform(&s).hub().search(kind, &query).await?))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RevisionParam {
    #[serde(default)]
    pub revision: Option<String>,
}

fn redacted_details(d: &nano_hub::types::ModelDetails) -> nano_hub::types::ModelDetails {
    let mut d = d.clone();
    for f in &mut d.files {
        if let Some(u) = &f.download_url {
            f.download_url = Some(nano_hub::secret::redact_url(u));
        }
    }
    d
}

/// Card, files and variants of one repository; `id` is URL-encoded (`owner%2Fname`).
pub async fn model(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    Path((source, id)): Path<(String, String)>,
    ApiQuery(q): ApiQuery<RevisionParam>,
) -> ApiResult<axum::Json<serde_json::Value>> {
    let kind = parse_source(&source)?;
    check_source_access(kind, caller)?;
    let p = platform(&s);
    let d = p.hub().details(kind, &id, q.revision.as_deref()).await?;
    let card = nano_hub::ModelCard::from_details(&d);
    let identified = nano_infer::license::identify(d.license.as_deref(), None, None, None);
    let verdict = nano_license::evaluate(&identified, Operation::LocalUse, UseContext::PERSONAL);
    Ok(axum::Json(serde_json::json!({
        "details": redacted_details(&d),
        "card": card,
        "license": {
            "name": identified.display_name(),
            "identification": identified,
            "local_use": verdict,
        },
    })))
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanBody {
    pub source: String,
    pub id: String,
    #[serde(default)]
    pub revision: Option<String>,
    #[serde(default)]
    pub variant: Option<String>,
    #[serde(default)]
    pub components: Option<Components>,
    #[serde(default)]
    pub include: Vec<String>,
    #[serde(default)]
    pub exclude: Vec<String>,
}

impl PlanBody {
    fn request(&self) -> PlanRequest {
        PlanRequest {
            variant: self.variant.clone(),
            components: self.components.unwrap_or_default(),
            include: self.include.clone(),
            exclude: self.exclude.clone(),
        }
    }
}

/// Files and total size of a variant, the license verdict for local use and whether the
/// default destination has room.
pub async fn plan(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    ApiJson(b): ApiJson<PlanBody>,
) -> ApiResult<axum::Json<serde_json::Value>> {
    let kind = parse_source(&b.source)?;
    check_source_access(kind, caller)?;
    let p = platform(&s);
    let plan = p.hub().plan(kind, &b.id, b.revision.as_deref(), &b.request()).await?;
    let d = p.hub().details(kind, &b.id, b.revision.as_deref()).await?;
    let identified = nano_infer::license::identify(d.license.as_deref(), None, None, None);
    let verdict = nano_license::evaluate(&identified, Operation::LocalUse, UseContext::PERSONAL);
    let dest = p.config().downloads_dir();
    let free = available_space(&dest).ok();
    Ok(axum::Json(serde_json::json!({
        "plan": plan,
        "license": { "name": identified.display_name(), "local_use": verdict },
        "destination": dest,
        "free_bytes": free,
        "enough_space": free.map(|f| f >= plan.total_bytes.saturating_add(FREE_SPACE_MARGIN)),
    })))
}

// ------------------------------------------------------------------ downloads

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EnqueueBody {
    pub source: String,
    pub id: String,
    #[serde(default)]
    pub revision: Option<String>,
    #[serde(default)]
    pub variant: Option<String>,
    #[serde(default)]
    pub components: Option<Components>,
    #[serde(default)]
    pub include: Vec<String>,
    #[serde(default)]
    pub exclude: Vec<String>,
    /// Registry id of the model (default: the repository name, lower-cased).
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub display_name: Option<String>,
    /// Server directory (inside the allowed dirs) to create `<name>/` in; default
    /// `downloads.dir` or the models directory.
    #[serde(default)]
    pub destination: Option<PathBuf>,
    #[serde(default)]
    pub accept_license: bool,
    #[serde(default)]
    pub commercial: bool,
    #[serde(default)]
    pub priority: i32,
}

/// Registry id from a repository id: `HuggingFaceTB/SmolLM2-135M` → `smollm2-135m`.
pub fn default_model_name(repo: &str) -> String {
    let last = repo.trim_end_matches('/').rsplit('/').next().unwrap_or(repo);
    nano_infer::registry::id_from_file_name(std::path::Path::new(&format!("{last}.x")))
}

fn by(c: &Caller) -> String {
    c.key_id.clone().unwrap_or_else(|| "local".into())
}

/// The JSON view of a download: the record with URLs redacted, plus the registry id and
/// the registration outcome.
pub fn download_view(p: &Platform, rec: &JobRecord) -> serde_json::Value {
    let mut v = serde_json::to_value(rec).unwrap_or_default();
    if let Some(files) = v.get_mut("files").and_then(|f| f.as_array_mut()) {
        for f in files {
            if let Some(u) = f.get("url").and_then(|u| u.as_str()).map(nano_hub::secret::redact_url) {
                f["url"] = serde_json::Value::String(u);
            }
        }
    }
    let r = DownloadRef::from_value(&rec.model_ref);
    v["model_id"] = serde_json::json!(r.as_ref().map(|r| r.model_id.clone()));
    v["bytes_done"] = serde_json::json!(rec.bytes_done());
    v["total_bytes"] = serde_json::json!(rec.total_bytes());
    // The completion hook registers the model while the job is still `verifying`; the
    // outcome is shown with the final state only, so a client never sees "registered"
    // on an unfinished download.
    let registration = (rec.state == nano_download::JobState::Completed).then(|| p.registration(rec)).flatten();
    v["registration"] = serde_json::json!(registration);
    v
}

pub async fn enqueue(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    rid: Option<Extension<RequestIdExt>>,
    ApiJson(b): ApiJson<EnqueueBody>,
) -> ApiResult<Response> {
    let caller = require_admin(caller)?;
    let kind = parse_source(&b.source)?;
    if kind == SourceKind::Local {
        return Err(ApiError::invalid("local models are imported, not downloaded: POST /api/v1/models"));
    }
    let p = platform(&s);
    let name = b.name.clone().unwrap_or_else(|| default_model_name(&b.id));
    paths::plain_name(&name)?;
    nano_infer::registry::validate_id(&name, false)?;
    let reg = p.registry().clone();
    if reg.get(&ModelId::new(name.clone())).is_ok() {
        return Err(ApiError::invalid(format!("model `{name}` is already registered")));
    }
    let mgr = p.downloads().await?;
    let busy = mgr.list().into_iter().any(|j| {
        !matches!(j.state, nano_download::JobState::Completed | nano_download::JobState::Cancelled)
            && DownloadRef::from_value(&j.model_ref).is_some_and(|r| r.model_id == name)
    });
    if busy {
        return Err(ApiError::invalid(format!("a download for `{name}` already exists")));
    }
    let root = match &b.destination {
        Some(d) => paths::allowed_path(&reg, d)?,
        None => {
            let d = p.config().downloads_dir();
            std::fs::create_dir_all(&d).map_err(NanoError::from)?;
            d.canonicalize().map_err(NanoError::from)?
        }
    };
    let dest = root.join(&name);
    if dest.exists() && std::fs::read_dir(&dest).map_err(NanoError::from)?.next().is_some() {
        return Err(ApiError::invalid(format!("{} already exists and is not empty", dest.display())));
    }

    let plan_req = PlanRequest {
        variant: b.variant.clone(),
        components: b.components.unwrap_or_default(),
        include: b.include.clone(),
        exclude: b.exclude.clone(),
    };
    let plan = p.hub().plan(kind, &b.id, b.revision.as_deref(), &plan_req).await?;
    if !plan.files.iter().any(|f| matches!(f.kind, nano_hub::FileKind::Weights(_))) {
        return Err(ApiError::invalid("the plan selects no weights: choose a variant (see /api/v1/hub/plan)"));
    }
    let d = p.hub().details(kind, &b.id, b.revision.as_deref()).await?;

    // License before anything touches the disk.
    let identified = nano_infer::license::identify(d.license.as_deref(), None, None, None);
    let accepted_license = identified.license();
    let key = identified.license_hash().unwrap_or_else(|| {
        format!("hub:{}:{}@{}", kind.as_str(), d.id, d.sha.clone().unwrap_or_else(|| d.revision.clone()))
    });
    let input = LicenseInput { label: d.id.clone(), identified, key, model: None };
    let ctx = UseContext { commercial: b.commercial, will_distribute: false };
    let who = by(&caller);
    let (r2, who2) = (reg.clone(), who.clone());
    let accept = b.accept_license;
    let gate = blocking(move || license_gate(&r2, &[input], Operation::LocalUse, ctx, accept, &who2)).await?;
    if let Err(block) = gate {
        return Ok(license_block_response(&block, rid));
    }

    let free = available_space(&root)?;
    let need = plan.total_bytes.saturating_add(FREE_SPACE_MARGIN);
    if free < need {
        return Err(ApiError::new(NanoError::ResourceExhausted(format!(
            "not enough free space in {}: the model needs {} bytes (+512 MiB margin), {free} available",
            root.display(),
            plan.total_bytes
        ))));
    }

    let mut files = Vec::with_capacity(plan.files.len());
    for f in &plan.files {
        let rf = p.hub().resolve_file(kind, &b.id, b.revision.as_deref(), &f.path).await?;
        if !(rf.url.starts_with("https://") || rf.url.starts_with("http://")) {
            return Err(ApiError::invalid(format!("{}: only http(s) files can be downloaded", f.path)));
        }
        if !rf.headers.is_empty() {
            return Err(ApiError::new(NanoError::Unsupported(format!(
                "{}: this source needs extra request headers (private GitHub assets), not supported by downloads yet",
                f.path
            ))));
        }
        let mut fr = FileRequest::new(rf.url.clone(), f.path.clone());
        if let Some(sz) = f.size.or(rf.size) {
            fr = fr.size(sz);
        }
        if let Some(h) = f.sha256.clone().or(rf.sha256.clone()) {
            fr = fr.sha256(h);
        }
        if rf.requires_auth {
            let token = p.token_for(&rf.url).ok_or_else(|| {
                NanoError::PermissionDenied(format!(
                    "{} is gated or private: set the source's token variable ([hub] *_token_env) for the daemon",
                    d.id
                ))
            })?;
            fr = fr.bearer(token);
        }
        files.push(fr);
    }
    let model_ref = DownloadRef {
        kind: MODEL_REF_KIND.into(),
        source: kind.as_str().into(),
        repo: d.id.clone(),
        revision: Some(plan.revision.clone()),
        sha: plan.sha.clone(),
        variant: plan.variant.clone(),
        model_id: name.clone(),
        display_name: b.display_name.clone(),
        license_tag: d.license.clone(),
        license_accepted: accept,
        accepted_by: Some(who),
        commercial: b.commercial,
        accepted_license,
    };
    let req = DownloadRequest {
        name: b.display_name.clone().unwrap_or_else(|| name.clone()),
        model_ref: serde_json::to_value(&model_ref).map_err(|e| NanoError::Internal(e.to_string()))?,
        dest_dir: dest,
        files,
        priority: b.priority.clamp(-100, 100),
    };
    let id = mgr.enqueue(req)?;
    let rec = mgr.get(&id)?;
    Ok((StatusCode::ACCEPTED, axum::Json(download_view(&p, &rec))).into_response())
}

pub async fn list(State(s): State<AppState>) -> ApiResult<axum::Json<serde_json::Value>> {
    let p = platform(&s);
    let mgr = p.downloads().await?;
    Ok(axum::Json(downloads_snapshot(&p, mgr)))
}

pub async fn get(State(s): State<AppState>, Path(id): Path<String>) -> ApiResult<axum::Json<serde_json::Value>> {
    let p = platform(&s);
    let rec = p.downloads().await?.get(&JobId::new(id))?;
    Ok(axum::Json(download_view(&p, &rec)))
}

/// Cancel (if not finished) and forget a download. Files already in the destination
/// stay; temporary files are deleted.
pub async fn remove(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    Path(id): Path<String>,
) -> ApiResult<axum::Json<serde_json::Value>> {
    require_admin(caller)?;
    let p = platform(&s);
    let mgr = p.downloads().await?;
    let jid = JobId::new(id);
    let rec = mgr.get(&jid)?;
    let was = rec.state;
    if !matches!(rec.state, nano_download::JobState::Completed | nano_download::JobState::Cancelled) {
        mgr.cancel(&jid).await?;
    }
    mgr.remove(&jid).await?;
    Ok(axum::Json(serde_json::json!({ "removed": jid, "was": was })))
}

pub async fn pause(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    Path(id): Path<String>,
) -> ApiResult<axum::Json<serde_json::Value>> {
    require_admin(caller)?;
    let p = platform(&s);
    let mgr = p.downloads().await?;
    let jid = JobId::new(id);
    mgr.pause(&jid).await?;
    Ok(axum::Json(download_view(&p, &mgr.get(&jid)?)))
}

/// Resume a paused or failed download (tokens are supplied again from the daemon's
/// configuration when a file needs one).
pub async fn resume(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    Path(id): Path<String>,
) -> ApiResult<axum::Json<serde_json::Value>> {
    require_admin(caller)?;
    let p = platform(&s);
    let mgr = p.downloads().await?;
    let jid = JobId::new(id);
    let rec = mgr.get(&jid)?;
    let mut tokens = std::collections::HashMap::new();
    for f in rec.files.iter().filter(|f| f.needs_auth) {
        if let Some(t) = p.token_for(&f.url) {
            tokens.insert(f.rel_path.clone(), t);
        }
    }
    if !tokens.is_empty() {
        mgr.set_tokens(&jid, tokens)?;
    }
    mgr.resume(&jid)?;
    Ok(axum::Json(download_view(&p, &mgr.get(&jid)?)))
}

pub async fn settings(State(s): State<AppState>) -> ApiResult<axum::Json<serde_json::Value>> {
    let mgr = s.services.platform.downloads().await?;
    let (files, per_job) = mgr.concurrency();
    Ok(axum::Json(serde_json::json!({
        "max_concurrent_files": files,
        "max_files_per_download": per_job,
        "rate_limit_bps": mgr.rate_limit(),
    })))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SettingsBody {
    #[serde(default)]
    pub max_concurrent_files: Option<usize>,
    #[serde(default)]
    pub max_files_per_download: Option<usize>,
    /// Bytes per second; `0` = unlimited. Absent = unchanged.
    #[serde(default)]
    pub rate_limit_bps: Option<u64>,
}

/// Change throughput and concurrency for this daemon run (config keeps the defaults).
pub async fn set_settings(
    State(s): State<AppState>,
    caller: Option<Extension<Caller>>,
    ApiJson(b): ApiJson<SettingsBody>,
) -> ApiResult<axum::Json<serde_json::Value>> {
    require_admin(caller)?;
    let mgr = s.services.platform.downloads().await?;
    let (files, per_job) = mgr.concurrency();
    if b.max_concurrent_files.is_some() || b.max_files_per_download.is_some() {
        mgr.set_concurrency(b.max_concurrent_files.unwrap_or(files), b.max_files_per_download.unwrap_or(per_job))?;
    }
    if let Some(r) = b.rate_limit_bps {
        mgr.set_rate_limit((r > 0).then_some(r))?;
    }
    settings(State(s)).await
}

/// The `GET /api/v1/downloads` body: every download and the current settings.
fn downloads_snapshot(p: &Platform, mgr: &nano_download::DownloadManager) -> serde_json::Value {
    let items: Vec<serde_json::Value> = mgr.list().iter().map(|r| download_view(p, r)).collect();
    let (files, per_job) = mgr.concurrency();
    serde_json::json!({
        "downloads": items,
        "settings": { "max_concurrent_files": files, "max_files_per_download": per_job, "rate_limit_bps": mgr.rate_limit() },
    })
}

/// Download events as Server-Sent Events: first a `snapshot` (the `GET /api/v1/downloads`
/// body with `"type": "snapshot"`), then `state`, `file_state`, `progress`, `removed`
/// (nano-download `DownloadEvent`, JSON with a `type` tag). A slow client misses events: it
/// gets `lagged` followed by a fresh `snapshot`. Counted against the event-stream caps.
pub async fn events(
    State(s): State<AppState>,
    client: Option<Extension<crate::streams::ClientKey>>,
) -> ApiResult<Response> {
    let p = platform(&s);
    let mgr = p.downloads().await?;
    let key = client.map(|c| c.0.0).unwrap_or_else(|| "local".to_string());
    let permit = s.streams.acquire(&key)?;
    // Subscribe first: an event published while the snapshot is built is sent after it
    // (applying it twice is harmless: events carry absolute values).
    let rx = mgr.subscribe();
    let first = snapshot_frame(&p, mgr);
    let shutdown = s.shutdown.clone();
    let stream = download_stream(p, rx, first, permit).take_until(async move { shutdown.cancelled().await });
    let keep = KeepAlive::new().interval(s.options.sse_keep_alive);
    Ok(Sse::new(stream).keep_alive(keep).into_response())
}

fn snapshot_frame(p: &Platform, mgr: &nano_download::DownloadManager) -> Event {
    let mut v = downloads_snapshot(p, mgr);
    v["type"] = "snapshot".into();
    Event::default().data(v.to_string())
}

fn download_stream(
    p: Arc<Platform>,
    rx: tokio::sync::broadcast::Receiver<nano_download::DownloadEvent>,
    first: Event,
    permit: crate::streams::StreamPermit,
) -> impl futures_util::Stream<Item = Result<Event, std::convert::Infallible>> {
    let pending: std::collections::VecDeque<Event> = [first].into();
    futures_util::stream::unfold((rx, pending, permit), move |(mut rx, mut pending, permit)| {
        let p = p.clone();
        async move {
            if let Some(ev) = pending.pop_front() {
                return Some((Ok(ev), (rx, pending, permit)));
            }
            let data = match rx.recv().await {
                Ok(ev) => serde_json::to_string(&ev).unwrap_or_default(),
                Err(tokio::sync::broadcast::error::RecvError::Lagged(n)) => {
                    if let Some(mgr) = p.downloads_if_open() {
                        pending.push_back(snapshot_frame(&p, mgr));
                    }
                    serde_json::json!({ "type": "lagged", "missed": n }).to_string()
                }
                Err(tokio::sync::broadcast::error::RecvError::Closed) => return None,
            };
            Some((Ok(Event::default().data(data)), (rx, pending, permit)))
        }
    })
}
