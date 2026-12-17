//! GitHub releases as a model source: the assets of one release (`.gguf`,
//! `.safetensors` and companion files), the repository license from
//! `GET /repos/{o}/{r}/license` and the description from `GET /repos/{o}/{r}`.
//!
//! A repository is `owner/name`; the revision is a release tag (`None` → latest
//! release). There is no model search on GitHub: [`ModelSource::search`] is
//! `Unsupported`. Public assets download from `browser_download_url`; assets of private
//! repositories through the API asset URL with `Accept: application/octet-stream` and the
//! caller's token for the API host.

use super::{ModelSource, missing_file};
use crate::http::{Http, HttpOptions, join_segments, parse_base, split_repo};
use crate::secret::{Token, host_key};
use crate::types::{ModelDetails, RemoteFile, RepoFile, SearchPage, SearchQuery, SourceKind, file_name};
use async_trait::async_trait;
use nano_core::{NanoError, NanoResult};
use reqwest::Url;
use serde::Deserialize;

#[derive(Debug, Clone)]
pub struct GitHubConfig {
    /// REST API root (`https://api.github.com`, or GitHub Enterprise `https://host/api/v3`).
    pub api_url: String,
    pub token: Option<Token>,
    pub http: HttpOptions,
}

impl Default for GitHubConfig {
    fn default() -> Self {
        Self { api_url: "https://api.github.com".into(), token: None, http: HttpOptions::default() }
    }
}

#[derive(Debug)]
pub struct GitHub {
    base: Url,
    http: Http,
}

#[derive(Debug, Deserialize)]
struct GhRepo {
    #[serde(default)]
    full_name: Option<String>,
    #[serde(default)]
    private: bool,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    html_url: Option<String>,
    #[serde(default)]
    stargazers_count: Option<u64>,
    #[serde(default)]
    topics: Vec<String>,
    #[serde(default)]
    owner: Option<GhOwner>,
}

#[derive(Debug, Deserialize)]
struct GhOwner {
    login: String,
}

#[derive(Debug, Deserialize)]
struct GhRelease {
    tag_name: String,
    #[serde(default)]
    published_at: Option<String>,
    #[serde(default)]
    assets: Vec<GhAsset>,
}

#[derive(Debug, Deserialize)]
struct GhAsset {
    /// API URL of the asset (downloads with `Accept: application/octet-stream`).
    url: String,
    name: String,
    #[serde(default)]
    size: Option<u64>,
    #[serde(default)]
    digest: Option<String>,
    #[serde(default)]
    browser_download_url: Option<String>,
    #[serde(default)]
    download_count: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct GhLicense {
    #[serde(default)]
    license: Option<GhLicenseId>,
}

#[derive(Debug, Deserialize)]
struct GhLicenseId {
    #[serde(default)]
    key: Option<String>,
    #[serde(default)]
    spdx_id: Option<String>,
}

impl GitHub {
    pub fn new(cfg: GitHubConfig) -> NanoResult<Self> {
        let base = parse_base("hub.github.api_url", &cfg.api_url)?;
        let http = Http::new("github", &base, cfg.token, &cfg.http)?;
        Ok(Self { base, http })
    }
}

/// `sha256:<hex>` asset digest → hex.
fn digest_sha256(d: Option<&str>) -> Option<String> {
    let hex = d?.strip_prefix("sha256:")?.to_ascii_lowercase();
    (hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit())).then_some(hex)
}

#[async_trait]
impl ModelSource for GitHub {
    fn kind(&self) -> SourceKind {
        SourceKind::GitHub
    }

    async fn search(&self, _q: &SearchQuery) -> NanoResult<SearchPage> {
        Err(NanoError::Unsupported("github: no model search; open a repository by owner/name".into()))
    }

    async fn details(&self, repo: &str, revision: Option<&str>) -> NanoResult<ModelDetails> {
        let (owner, name) = split_repo(repo)?;
        let repo_url = join_segments(&self.base, ["repos", owner, name])?;
        let (r, _): (GhRepo, _) = self.http.get_json(repo_url, repo).await?;
        let rel_url = match revision {
            Some(tag) => join_segments(&self.base, ["repos", owner, name, "releases", "tags", tag])?,
            None => join_segments(&self.base, ["repos", owner, name, "releases", "latest"])?,
        };
        let (rel, _): (GhRelease, _) = self.http.get_json(rel_url, repo).await?;
        let lic_url = join_segments(&self.base, ["repos", owner, name, "license"])?;
        let license = match self.http.get_json::<GhLicense>(lic_url, repo).await {
            Ok((l, _)) => l.license.and_then(|l| {
                // `NOASSERTION` means GitHub found a license file it could not classify.
                l.spdx_id.filter(|s| s != "NOASSERTION").or(l.key.filter(|k| k != "other"))
            }),
            Err(NanoError::NotFound { .. }) => None,
            Err(e) => return Err(e),
        };

        let id = r.full_name.clone().unwrap_or_else(|| repo.to_string());
        let mut d = ModelDetails::new(SourceKind::GitHub, id, rel.tag_name.clone());
        d.sha = Some(rel.tag_name.clone());
        d.author = r.owner.as_ref().map(|o| o.login.clone()).or_else(|| Some(owner.to_string()));
        d.description = r.description.clone().filter(|s| !s.trim().is_empty());
        d.private = r.private;
        d.license = license;
        d.tags = r.topics.clone();
        d.likes = r.stargazers_count;
        d.updated = rel.published_at.clone();
        d.web_url = r.html_url.clone();
        d.downloads = Some(rel.assets.iter().filter_map(|a| a.download_count).sum());
        d.files = rel
            .assets
            .iter()
            .map(|a| RepoFile {
                path: a.name.clone(),
                size: a.size,
                sha256: digest_sha256(a.digest.as_deref()),
                lfs: false,
                // Private assets only download through the API URL (with the token).
                download_url: Some(if r.private {
                    a.url.clone()
                } else {
                    a.browser_download_url.clone().unwrap_or_else(|| a.url.clone())
                }),
                accept_ranges: None,
            })
            .collect();
        Ok(d)
    }

    fn remote_file(&self, d: &ModelDetails, path: &str) -> NanoResult<RemoteFile> {
        let f = d.file(path).ok_or_else(|| missing_file(d, path))?;
        let url = f.download_url.clone().ok_or_else(|| missing_file(d, path))?;
        let requires_auth = d.private;
        Ok(RemoteFile {
            url,
            filename: file_name(path).to_string(),
            size: f.size,
            sha256: f.sha256.clone(),
            requires_auth,
            auth_host: requires_auth.then(|| host_key(&self.base)).flatten(),
            accept_ranges: None,
            headers: if requires_auth {
                vec![("Accept".into(), "application/octet-stream".into())]
            } else {
                Vec::new()
            },
        })
    }
}
