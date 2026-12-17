//! ModelScope (modelscope.cn): public API v1.
//!
//! - details: `GET /api/v1/models/{owner}/{name}?Revision=` (card fields, README) and
//!   `GET /api/v1/models/{owner}/{name}/repo/files?Revision=&Recursive=true` (paths,
//!   sizes, sha256);
//! - files: `GET /api/v1/models/{owner}/{name}/repo?Revision=&FilePath=` (the URL the
//!   official SDK downloads from);
//! - search: `PUT /api/v1/dolphin/models` — the endpoint the modelscope.cn website uses.
//!   It is not part of the documented SDK API and may change; author / task / tag /
//!   format filters are applied to the returned page.
//!
//! Every response is wrapped as `{"Code": 200, "Data": …, "Message": …, "Success": …}`.

use super::{ModelSource, iso8601_utc, missing_file};
use crate::http::{Http, HttpOptions, join_segments, parse_base, read_prefix, split_repo};
use crate::readme;
use crate::secret::{Token, host_key};
use crate::types::{
    Gate, ModelDetails, ModelSummary, RemoteFile, RepoFile, SearchPage, SearchQuery, SortBy, SourceKind, StorageFormat,
    file_name,
};
use async_trait::async_trait;
use nano_core::{NanoError, NanoResult};
use nano_tensor::HfConfig;
use reqwest::{Method, Url};
use serde::Deserialize;
use serde::de::DeserializeOwned;

const MAX_CONFIG_BYTES: usize = 4 << 20;

#[derive(Debug, Clone)]
pub struct ModelScopeConfig {
    pub base_url: String,
    /// SDK access token (sent as bearer only to the host of `base_url`).
    pub token: Option<Token>,
    pub http: HttpOptions,
    pub fetch_config: bool,
}

impl Default for ModelScopeConfig {
    fn default() -> Self {
        Self { base_url: "https://modelscope.cn".into(), token: None, http: HttpOptions::default(), fetch_config: true }
    }
}

#[derive(Debug)]
pub struct ModelScope {
    base: Url,
    http: Http,
    fetch_config: bool,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "PascalCase")]
struct Envelope<T> {
    // Missing `Option` fields deserialize as `None` (no `default` attribute: it would
    // force a `T: Default` bound).
    code: Option<i64>,
    data: Option<T>,
    message: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "PascalCase", default)]
struct MsModel {
    name: String,
    path: String,
    revision: Option<String>,
    downloads: Option<u64>,
    stars: Option<u64>,
    tasks: Vec<MsTask>,
    tags: Vec<String>,
    license: Option<String>,
    language: Vec<String>,
    libraries: Vec<String>,
    base_model: Vec<String>,
    description: Option<String>,
    read_me_content: Option<String>,
    last_updated_time: Option<i64>,
    is_accessible: Option<i64>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "PascalCase", default)]
struct MsTask {
    name: String,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "PascalCase", default)]
struct MsFiles {
    files: Vec<MsFile>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "PascalCase", default)]
struct MsFile {
    path: String,
    size: Option<u64>,
    sha256: Option<String>,
    #[serde(rename = "IsLFS")]
    is_lfs: bool,
    r#type: String,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "PascalCase", default)]
struct MsSearchData {
    model: MsSearchModels,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "PascalCase", default)]
struct MsSearchModels {
    models: Vec<MsModel>,
    total_count: u64,
}

fn formats_of(libraries: &[String], tags: &[String]) -> Vec<StorageFormat> {
    let has = |n: &str| libraries.iter().chain(tags).any(|l| l.eq_ignore_ascii_case(n));
    let mut f = Vec::new();
    if has("gguf") {
        f.push(StorageFormat::Gguf);
    }
    if has("safetensors") {
        f.push(StorageFormat::Safetensors);
    }
    f
}

impl ModelScope {
    pub fn new(cfg: ModelScopeConfig) -> NanoResult<Self> {
        let base = parse_base("hub.modelscope.base_url", &cfg.base_url)?;
        let http = Http::new("modelscope", &base, cfg.token, &cfg.http)?;
        Ok(Self { base, http, fetch_config: cfg.fetch_config })
    }

    fn unwrap<T>(&self, env: Envelope<T>, what: &str) -> NanoResult<T> {
        match (env.code, env.data) {
            (Some(200) | None, Some(d)) => Ok(d),
            (code, _) => {
                let msg: String = env.message.unwrap_or_default().chars().take(200).collect();
                Err(NanoError::backend("modelscope", format!("{what}: code {code:?}: {msg}")))
            }
        }
    }

    async fn get<T: DeserializeOwned>(&self, url: Url, what: &str) -> NanoResult<T> {
        let (env, _): (Envelope<T>, _) = self.http.get_json(url, what).await?;
        self.unwrap(env, what)
    }

    fn file_url(&self, id: &str, rev: &str, path: &str) -> NanoResult<Url> {
        let (owner, name) = split_repo(id)?;
        crate::http::path_segments(path)?;
        let mut url = join_segments(&self.base, ["api", "v1", "models", owner, name, "repo"])?;
        url.query_pairs_mut().append_pair("Revision", rev).append_pair("FilePath", path);
        Ok(url)
    }

    fn summary(m: MsModel) -> ModelSummary {
        ModelSummary {
            source: SourceKind::ModelScope,
            id: format!("{}/{}", m.path, m.name),
            author: Some(m.path.clone()),
            name: m.name.clone(),
            task: m.tasks.first().map(|t| t.name.clone()),
            formats: formats_of(&m.libraries, &m.tags),
            downloads: m.downloads,
            likes: m.stars,
            updated: m.last_updated_time.map(iso8601_utc),
            license: m.license.filter(|l| !l.is_empty()),
            gate: None,
            private: m.is_accessible == Some(0),
            tags: m.tags,
        }
    }
}

#[async_trait]
impl ModelSource for ModelScope {
    fn kind(&self) -> SourceKind {
        SourceKind::ModelScope
    }

    async fn search(&self, q: &SearchQuery) -> NanoResult<SearchPage> {
        let page: u64 = match &q.cursor {
            Some(c) => c
                .parse()
                .ok()
                .filter(|p| *p >= 1 && *p <= 10_000)
                .ok_or_else(|| NanoError::InvalidInput("modelscope: invalid cursor".into()))?,
            None => 1,
        };
        let size = u64::from(q.effective_limit());
        let sort = match q.sort {
            SortBy::Downloads => "DownloadsCount",
            SortBy::Likes => "StarsCount",
            SortBy::Updated => "GmtModified",
        };
        let body = serde_json::json!({
            "PageSize": size,
            "PageNumber": page,
            "SortBy": sort,
            "Target": "",
            "SingleCriterion": [],
            "Name": q.text.as_deref().unwrap_or("").trim(),
        });
        let url = join_segments(&self.base, ["api", "v1", "dolphin", "models"])?;
        let rb = self.http.request(Method::PUT, url.clone()).json(&body);
        let (env, _): (Envelope<MsSearchData>, _) = self.http.json(rb, &url, "search").await?;
        let data = self.unwrap(env, "search")?;
        let total = data.model.total_count;
        let items = data
            .model
            .models
            .into_iter()
            .take(size as usize)
            .map(Self::summary)
            .filter(|s| {
                q.author
                    .as_deref()
                    .is_none_or(|a| s.author.as_deref().is_some_and(|x| x.eq_ignore_ascii_case(a.trim())))
            })
            .filter(|s| q.task.as_deref().is_none_or(|t| s.task.as_deref() == Some(t.trim())))
            .filter(|s| q.tags.iter().all(|t| s.tags.iter().any(|x| x.eq_ignore_ascii_case(t))))
            .filter(|s| q.format.is_none_or(|f| s.formats.contains(&f)))
            .collect();
        let next_cursor = (page.saturating_mul(size) < total).then(|| (page + 1).to_string());
        Ok(SearchPage { items, next_cursor })
    }

    async fn details(&self, repo: &str, revision: Option<&str>) -> NanoResult<ModelDetails> {
        let (owner, name) = split_repo(repo)?;
        let rev = revision.unwrap_or("master");
        let mut info_url = join_segments(&self.base, ["api", "v1", "models", owner, name])?;
        info_url.query_pairs_mut().append_pair("Revision", rev);
        let m: MsModel = self.get(info_url, repo).await?;
        let mut files_url = join_segments(&self.base, ["api", "v1", "models", owner, name, "repo", "files"])?;
        files_url.query_pairs_mut().append_pair("Revision", rev).append_pair("Recursive", "true");
        let listing: MsFiles = self.get(files_url, repo).await?;

        let id = if m.path.is_empty() { repo.to_string() } else { format!("{}/{}", m.path, m.name) };
        let mut d = ModelDetails::new(SourceKind::ModelScope, id, m.revision.clone().unwrap_or_else(|| rev.into()));
        if revision.is_some() {
            d.revision = rev.to_string();
        }
        d.author = Some(owner.to_string());
        d.gate = Gate::Open;
        d.private = m.is_accessible == Some(0);
        d.license = m.license.clone().filter(|l| !l.is_empty());
        d.languages = m.language.clone();
        d.tags = m.tags.clone();
        d.task = m.tasks.first().map(|t| t.name.clone());
        d.base_models = m.base_model.clone();
        d.downloads = m.downloads;
        d.likes = m.stars;
        d.updated = m.last_updated_time.map(iso8601_utc);
        d.web_url = join_segments(&self.base, ["models", owner, name]).ok().map(|u| u.to_string());
        d.description = m
            .read_me_content
            .as_deref()
            .and_then(readme::first_paragraph)
            .or_else(|| m.description.clone().filter(|s| !s.trim().is_empty()));
        d.files = listing
            .files
            .into_iter()
            .filter(|f| f.r#type == "blob" && !f.path.is_empty())
            .map(|f| RepoFile {
                sha256: f.sha256.map(|s| s.to_ascii_lowercase()).filter(|s| s.len() == 64),
                path: f.path,
                size: f.size,
                lfs: f.is_lfs,
                download_url: None,
                accept_ranges: None,
            })
            .collect();
        if self.fetch_config && d.file("config.json").is_some() {
            let url = self.file_url(&d.id, &d.revision, "config.json")?;
            match self.http.send(self.http.request(Method::GET, url.clone()), &url, repo).await {
                Ok(resp) => {
                    if let Ok(bytes) = read_prefix(resp, MAX_CONFIG_BYTES).await {
                        d.config = HfConfig::from_json(&String::from_utf8_lossy(&bytes)).ok();
                    }
                }
                Err(e) => {
                    tracing::debug!(source = "modelscope", repo = repo, code = e.code(), "config.json not readable")
                }
            }
        }
        Ok(d)
    }

    fn remote_file(&self, d: &ModelDetails, path: &str) -> NanoResult<RemoteFile> {
        let f = d.file(path).ok_or_else(|| missing_file(d, path))?;
        let url = self.file_url(&d.id, &d.revision, path)?;
        let requires_auth = d.requires_auth();
        Ok(RemoteFile {
            url: url.to_string(),
            filename: file_name(path).to_string(),
            size: f.size,
            sha256: f.sha256.clone(),
            requires_auth,
            auth_host: requires_auth.then(|| host_key(&self.base)).flatten(),
            accept_ranges: None,
            headers: Vec::new(),
        })
    }
}
