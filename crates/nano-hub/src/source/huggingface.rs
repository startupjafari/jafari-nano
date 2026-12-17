//! Hugging Face Hub: `GET /api/models` (search, `Link` cursor pagination) and
//! `GET /api/models/{id}/revision/{rev}?blobs=true` (files with sizes and LFS sha256,
//! gate, card data, `safetensors.total`, `gguf`). Files resolve to
//! `{base}/{id}/resolve/{commit}/{path}`.

use super::{ModelSource, missing_file};
use crate::http::{Http, HttpOptions, join_segments, link_next, parse_base, path_segments, read_prefix, split_repo};
use crate::readme;
use crate::secret::Token;
use crate::types::{
    Gate, GgufFacts, ModelDetails, ModelSummary, ParamCount, ParamSource, RemoteFile, RepoFile, SearchPage,
    SearchQuery, SortBy, SourceKind, StorageFormat, file_name,
};
use async_trait::async_trait;
use nano_core::NanoResult;
use nano_tensor::HfConfig;
use reqwest::{Method, Url};
use serde::Deserialize;
use std::collections::BTreeMap;

/// `config.json` files larger than this are not fetched (real ones are a few KiB).
const MAX_CONFIG_BYTES: u64 = 4 << 20;

#[derive(Debug, Clone)]
pub struct HuggingFaceConfig {
    /// Hub or mirror root (`https://huggingface.co`, `https://hf-mirror.com`, a test server).
    pub base_url: String,
    /// User access token; sent only to the host of `base_url`.
    pub token: Option<Token>,
    pub http: HttpOptions,
    /// Fetch `config.json` for architecture / context / parameter math (one more request).
    pub fetch_config: bool,
    /// Fetch the README head for the description (one more request).
    pub fetch_readme: bool,
}

impl Default for HuggingFaceConfig {
    fn default() -> Self {
        Self {
            base_url: "https://huggingface.co".into(),
            token: None,
            http: HttpOptions::default(),
            fetch_config: true,
            fetch_readme: true,
        }
    }
}

#[derive(Debug)]
pub struct HuggingFace {
    base: Url,
    http: Http,
    fetch_config: bool,
    fetch_readme: bool,
}

impl HuggingFace {
    pub fn new(cfg: HuggingFaceConfig) -> NanoResult<Self> {
        let base = parse_base("hub.huggingface.base_url", &cfg.base_url)?;
        let http = Http::new("huggingface", &base, cfg.token, &cfg.http)?;
        Ok(Self { base, http, fetch_config: cfg.fetch_config, fetch_readme: cfg.fetch_readme })
    }

    fn resolve_url(&self, id: &str, rev: &str, path: &str) -> NanoResult<Url> {
        let (owner, name) = split_repo(id)?;
        let mut segs = vec![owner, name, "resolve", rev];
        segs.extend(path_segments(path)?);
        join_segments(&self.base, segs)
    }

    /// GET a small repository file; `None` when it is missing or not accessible.
    async fn small_file(&self, id: &str, rev: &str, path: &str, max: usize) -> Option<Vec<u8>> {
        let url = self.resolve_url(id, rev, path).ok()?;
        let resp = self.http.send(self.http.request(Method::GET, url.clone()), &url, id).await;
        match resp {
            Ok(r) => read_prefix(r, max).await.ok(),
            Err(e) => {
                // Gated repos answer 401/403 for files: expected, not an error of details().
                tracing::debug!(source = "huggingface", repo = id, file = path, code = e.code(), "file not readable");
                None
            }
        }
    }
}

#[derive(Debug, Deserialize)]
struct HfModel {
    id: String,
    #[serde(default)]
    author: Option<String>,
    #[serde(default)]
    sha: Option<String>,
    #[serde(default)]
    private: bool,
    #[serde(default)]
    gated: Option<serde_json::Value>,
    #[serde(default)]
    pipeline_tag: Option<String>,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default)]
    downloads: Option<u64>,
    #[serde(default)]
    likes: Option<u64>,
    #[serde(default, rename = "lastModified")]
    last_modified: Option<String>,
    #[serde(default, rename = "createdAt")]
    created_at: Option<String>,
    #[serde(default)]
    siblings: Vec<HfSibling>,
    #[serde(default, rename = "cardData")]
    card_data: Option<serde_json::Value>,
    #[serde(default)]
    config: Option<serde_json::Value>,
    #[serde(default)]
    safetensors: Option<HfSafetensors>,
    #[serde(default)]
    gguf: Option<HfGguf>,
}

#[derive(Debug, Deserialize)]
struct HfSibling {
    rfilename: String,
    #[serde(default)]
    size: Option<u64>,
    #[serde(default)]
    lfs: Option<HfLfs>,
}

#[derive(Debug, Deserialize)]
struct HfLfs {
    #[serde(default)]
    sha256: Option<String>,
    #[serde(default)]
    size: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct HfSafetensors {
    #[serde(default)]
    parameters: BTreeMap<String, u64>,
    #[serde(default)]
    total: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct HfGguf {
    #[serde(default)]
    total: Option<u64>,
    #[serde(default)]
    architecture: Option<String>,
    #[serde(default)]
    context_length: Option<u64>,
}

fn gate_of(v: &Option<serde_json::Value>) -> Option<Gate> {
    match v.as_ref()? {
        serde_json::Value::Bool(false) => Some(Gate::Open),
        serde_json::Value::Bool(true) => Some(Gate::Auto),
        serde_json::Value::String(s) if s == "manual" => Some(Gate::Manual),
        serde_json::Value::String(_) => Some(Gate::Auto),
        _ => None,
    }
}

fn license_from_tags(tags: &[String]) -> Option<String> {
    tags.iter().find_map(|t| t.strip_prefix("license:")).map(str::to_string)
}

fn formats_from_tags(tags: &[String]) -> Vec<StorageFormat> {
    let mut f = Vec::new();
    if tags.iter().any(|t| t == "gguf") {
        f.push(StorageFormat::Gguf);
    }
    if tags.iter().any(|t| t == "safetensors") {
        f.push(StorageFormat::Safetensors);
    }
    f
}

/// A string or a list of strings from card data.
fn str_list(v: Option<&serde_json::Value>) -> Vec<String> {
    match v {
        Some(serde_json::Value::String(s)) => vec![s.clone()],
        Some(serde_json::Value::Array(a)) => a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect(),
        _ => Vec::new(),
    }
}

fn hex_sha256(s: &str) -> Option<String> {
    let s = s.trim().to_ascii_lowercase();
    (s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())).then_some(s)
}

#[async_trait]
impl ModelSource for HuggingFace {
    fn kind(&self) -> SourceKind {
        SourceKind::HuggingFace
    }

    async fn search(&self, q: &SearchQuery) -> NanoResult<SearchPage> {
        let mut url = join_segments(&self.base, ["api", "models"])?;
        {
            let mut qp = url.query_pairs_mut();
            if let Some(t) = q.text.as_deref().filter(|t| !t.trim().is_empty()) {
                qp.append_pair("search", t.trim());
            }
            if let Some(a) = q.author.as_deref().filter(|t| !t.trim().is_empty()) {
                qp.append_pair("author", a.trim());
            }
            if let Some(t) = q.task.as_deref().filter(|t| !t.trim().is_empty()) {
                qp.append_pair("pipeline_tag", t.trim());
            }
            for tag in &q.tags {
                qp.append_pair("filter", tag);
            }
            match q.format {
                Some(StorageFormat::Gguf) => {
                    qp.append_pair("filter", "gguf");
                }
                Some(StorageFormat::Safetensors) => {
                    qp.append_pair("filter", "safetensors");
                }
                Some(StorageFormat::Other) | None => {}
            }
            let sort = match q.sort {
                SortBy::Downloads => "downloads",
                SortBy::Likes => "likes",
                SortBy::Updated => "lastModified",
            };
            qp.append_pair("sort", sort);
            qp.append_pair("direction", "-1");
            qp.append_pair("limit", &q.effective_limit().to_string());
            if let Some(c) = &q.cursor {
                qp.append_pair("cursor", c);
            }
        }
        let (models, headers): (Vec<HfModel>, _) = self.http.get_json(url, "search").await?;
        // Keep only the cursor from the `Link` target, then rebuild the URL from our base
        // next time (the link names huggingface.co even behind a mirror).
        let next_cursor = link_next(&headers)
            .and_then(|l| Url::parse(&l).ok())
            .and_then(|u| u.query_pairs().find(|(k, _)| k == "cursor").map(|(_, v)| v.into_owned()));
        let items = models
            .into_iter()
            .take(q.effective_limit() as usize)
            .map(|m| {
                let (owner, name) = m.id.split_once('/').map_or((None, m.id.as_str()), |(o, n)| (Some(o), n));
                ModelSummary {
                    source: SourceKind::HuggingFace,
                    author: m.author.clone().or_else(|| owner.map(str::to_string)),
                    name: name.to_string(),
                    task: m.pipeline_tag.clone(),
                    formats: formats_from_tags(&m.tags),
                    license: license_from_tags(&m.tags),
                    downloads: m.downloads,
                    likes: m.likes,
                    updated: m.last_modified.clone().or(m.created_at.clone()),
                    gate: gate_of(&m.gated),
                    private: m.private,
                    tags: m.tags,
                    id: m.id,
                }
            })
            .collect();
        Ok(SearchPage { items, next_cursor })
    }

    async fn details(&self, repo: &str, revision: Option<&str>) -> NanoResult<ModelDetails> {
        let (owner, name) = split_repo(repo)?;
        let rev = revision.unwrap_or("main");
        let mut url = join_segments(&self.base, ["api", "models", owner, name, "revision", rev])?;
        url.query_pairs_mut().append_pair("blobs", "true");
        let (m, _): (HfModel, _) = self.http.get_json(url, repo).await?;

        let mut d = ModelDetails::new(SourceKind::HuggingFace, m.id.clone(), rev);
        d.sha = m.sha.clone();
        d.author = m.author.clone().or_else(|| Some(owner.to_string()));
        d.gate = gate_of(&m.gated).unwrap_or(Gate::Open);
        d.private = m.private;
        let card = m.card_data.as_ref();
        d.license = card
            .and_then(|c| c.get("license"))
            .and_then(|l| str_list(Some(l)).into_iter().next())
            .or_else(|| license_from_tags(&m.tags));
        d.languages = str_list(card.and_then(|c| c.get("language")));
        d.base_models = str_list(card.and_then(|c| c.get("base_model")));
        d.task = m.pipeline_tag.clone();
        d.tags = m.tags.clone();
        d.downloads = m.downloads;
        d.likes = m.likes;
        d.updated = m.last_modified.clone();
        d.web_url = join_segments(&self.base, [owner, name]).ok().map(|u| u.to_string());
        d.files = m
            .siblings
            .iter()
            .map(|s| RepoFile {
                path: s.rfilename.clone(),
                size: s.size.or_else(|| s.lfs.as_ref().and_then(|l| l.size)),
                sha256: s.lfs.as_ref().and_then(|l| l.sha256.as_deref()).and_then(hex_sha256),
                lfs: s.lfs.is_some(),
                download_url: None,
                accept_ranges: None,
            })
            .collect();
        if let Some(st) = &m.safetensors {
            d.param_dtypes = st.parameters.clone();
            let total = st.total.or_else(|| (!st.parameters.is_empty()).then(|| st.parameters.values().sum()));
            if let Some(t) = total {
                d.params = ParamCount::new(t, ParamSource::Reported);
            }
        }
        if let Some(g) = &m.gguf {
            d.gguf = Some(GgufFacts {
                architecture: g.architecture.clone(),
                context_length: g.context_length,
                params: g.total,
                ..Default::default()
            });
        }
        // Minimal config from the API (architectures, model_type) — readable even when the
        // repository is gated; replaced by the full config.json when that is readable.
        d.config = m.config.as_ref().and_then(|c| HfConfig::from_json(&c.to_string()).ok());

        let file_rev = d.sha.clone().unwrap_or_else(|| rev.to_string());
        if self.fetch_config
            && let Some(f) = d.file("config.json")
            && f.size.is_none_or(|s| s <= MAX_CONFIG_BYTES)
            && let Some(bytes) = self.small_file(&d.id, &file_rev, "config.json", MAX_CONFIG_BYTES as usize).await
        {
            match HfConfig::from_json(&String::from_utf8_lossy(&bytes)) {
                Ok(c) => d.config = Some(c),
                Err(e) => {
                    tracing::debug!(source = "huggingface", repo = repo, code = e.code(), "config.json unparsable")
                }
            }
        }
        if self.fetch_readme
            && d.file("README.md").is_some()
            && let Some(bytes) = self.small_file(&d.id, &file_rev, "README.md", readme::README_PREFIX_BYTES).await
        {
            d.description = readme::first_paragraph(&String::from_utf8_lossy(&bytes));
        }
        Ok(d)
    }

    fn remote_file(&self, d: &ModelDetails, path: &str) -> NanoResult<RemoteFile> {
        let f = d.file(path).ok_or_else(|| missing_file(d, path))?;
        // Pin the commit so every file of one download comes from the same revision.
        let rev = d.sha.as_deref().unwrap_or(&d.revision);
        let url = self.resolve_url(&d.id, rev, path)?;
        let requires_auth = d.requires_auth();
        Ok(RemoteFile {
            url: url.to_string(),
            filename: file_name(path).to_string(),
            size: f.size,
            sha256: f.sha256.clone(),
            requires_auth,
            auth_host: requires_auth.then(|| crate::secret::host_key(&self.base)).flatten(),
            accept_ranges: None,
            headers: Vec::new(),
        })
    }
}
