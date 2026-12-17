//! Source-neutral catalog types: queries, search results, repository details, files.
//!
//! Every source maps its own API shape into these types, so the Download Manager, the
//! License Engine and the UI see one model of "a repository with files" regardless of
//! where it lives.

use nano_tensor::HfConfig;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Where a model comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceKind {
    HuggingFace,
    ModelScope,
    GitHub,
    /// One file behind a direct (possibly presigned) HTTP(S) URL.
    Url,
    /// An HTTP(S) bucket that answers S3 `ListObjectsV2` (anonymous or bearer token).
    Bucket,
    /// A local directory or file, including mounted network / corporate shares.
    Local,
}

impl SourceKind {
    pub fn as_str(self) -> &'static str {
        match self {
            SourceKind::HuggingFace => "huggingface",
            SourceKind::ModelScope => "modelscope",
            SourceKind::GitHub => "github",
            SourceKind::Url => "url",
            SourceKind::Bucket => "bucket",
            SourceKind::Local => "local",
        }
    }
}

/// How weights are stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StorageFormat {
    Gguf,
    Safetensors,
    /// `.bin`, `.pt`, `.onnx`, … — listed, never planned as runnable weights.
    Other,
}

/// Search ordering. All are descending.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SortBy {
    #[default]
    Downloads,
    Likes,
    Updated,
}

/// Default and maximum page size.
pub const DEFAULT_LIMIT: u32 = 20;
pub const MAX_LIMIT: u32 = 100;

/// A catalog search. Filters a source cannot apply server-side are applied to the page it
/// returned (documented per source), so a page may hold fewer than `limit` items.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SearchQuery {
    /// Free text (model name).
    pub text: Option<String>,
    /// Owner / organization.
    pub author: Option<String>,
    /// Task, e.g. `text-generation` (HF `pipeline_tag`).
    pub task: Option<String>,
    /// Extra tags every result must carry.
    pub tags: Vec<String>,
    pub format: Option<StorageFormat>,
    pub sort: SortBy,
    /// Page size; 0 means [`DEFAULT_LIMIT`]; clamped to [`MAX_LIMIT`].
    pub limit: u32,
    /// Opaque cursor from a previous [`SearchPage::next_cursor`].
    pub cursor: Option<String>,
}

impl SearchQuery {
    pub fn effective_limit(&self) -> u32 {
        match self.limit {
            0 => DEFAULT_LIMIT,
            n => n.min(MAX_LIMIT),
        }
    }
}

/// Access gate of a repository.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Gate {
    /// Public, no agreement needed.
    #[default]
    Open,
    /// The user must accept terms on the hub; access is granted automatically.
    Auto,
    /// The user must request access; the owner approves manually.
    Manual,
}

impl Gate {
    pub fn is_gated(self) -> bool {
        self != Gate::Open
    }
}

/// One search hit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelSummary {
    pub source: SourceKind,
    /// Repository id (`owner/name`) or path/URL for local and direct sources.
    pub id: String,
    pub author: Option<String>,
    pub name: String,
    pub task: Option<String>,
    pub tags: Vec<String>,
    /// Formats derived from tags / libraries (empty when the source does not say).
    pub formats: Vec<StorageFormat>,
    pub downloads: Option<u64>,
    pub likes: Option<u64>,
    /// ISO-8601 timestamp of the last change, when known.
    pub updated: Option<String>,
    /// License id as the source spells it (raw; `nano-license` interprets it).
    pub license: Option<String>,
    /// `None` when the search API does not report the gate (HF search does not).
    pub gate: Option<Gate>,
    pub private: bool,
}

/// One page of search results.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct SearchPage {
    pub items: Vec<ModelSummary>,
    pub next_cursor: Option<String>,
}

/// One file of a repository as the source lists it. `Debug` redacts `download_url`.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepoFile {
    /// Path inside the repository (`/`-separated), or the asset name for GitHub.
    pub path: String,
    pub size: Option<u64>,
    /// Lower-case hex SHA-256 when the source publishes one (HF LFS, ModelScope, GitHub
    /// asset digest). Git blob ids (sha1) are never put here.
    pub sha256: Option<String>,
    /// Stored through Git LFS (large file).
    pub lfs: bool,
    /// Download URL when it is not derivable from the repository id (GitHub assets,
    /// buckets, local files). Never carries credentials except presigned URLs the caller
    /// supplied; see [`RemoteFile`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub download_url: Option<String>,
    /// `Accept-Ranges: bytes` seen when the source probed the file (direct URLs).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub accept_ranges: Option<bool>,
}

impl RepoFile {
    /// A listed file with no download URL of its own.
    pub fn new(path: impl Into<String>, size: Option<u64>, sha256: Option<String>) -> Self {
        Self { path: path.into(), size, sha256, lfs: false, download_url: None, accept_ranges: None }
    }
}

impl std::fmt::Debug for RepoFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RepoFile")
            .field("path", &self.path)
            .field("size", &self.size)
            .field("sha256", &self.sha256)
            .field("lfs", &self.lfs)
            .field("download_url", &self.download_url.as_deref().map(crate::secret::redact_url))
            .field("accept_ranges", &self.accept_ranges)
            .finish()
    }
}

/// Where a parameter count comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParamSource {
    /// Published by the hub (HF `safetensors.total`, `gguf.total`).
    Reported,
    /// Counted from local file headers (safetensors / GGUF tensor shapes).
    Counted,
    /// Computed from `config.json` for a known dense architecture.
    Computed,
    /// An approximation (MoE active parameters).
    Estimate,
    Unknown,
}

/// A parameter count and its provenance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParamCount {
    pub value: Option<u64>,
    pub source: ParamSource,
}

impl ParamCount {
    pub const UNKNOWN: ParamCount = ParamCount { value: None, source: ParamSource::Unknown };

    pub fn new(value: u64, source: ParamSource) -> Self {
        Self { value: Some(value), source }
    }
}

/// GGUF facts reported by a hub or read from a local file header.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct GgufFacts {
    pub architecture: Option<String>,
    pub context_length: Option<u64>,
    pub params: Option<u64>,
    /// Quantization from `general.file_type` (local files only).
    pub quantization: Option<String>,
    pub name: Option<String>,
    pub license: Option<String>,
}

/// Everything a source knows about one repository at one revision.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelDetails {
    pub source: SourceKind,
    pub id: String,
    /// The revision that was asked for (branch, tag, commit; `main` / `master` / latest).
    pub revision: String,
    /// The immutable commit / object version it resolved to, when the source says.
    pub sha: Option<String>,
    pub name: String,
    pub author: Option<String>,
    /// First paragraph of the README (front matter, headings and badges removed).
    pub description: Option<String>,
    pub gate: Gate,
    pub private: bool,
    /// Raw license id (`apache-2.0`, `llama3.2`, `other`, SPDX for GitHub).
    pub license: Option<String>,
    pub languages: Vec<String>,
    pub tags: Vec<String>,
    pub task: Option<String>,
    pub base_models: Vec<String>,
    pub downloads: Option<u64>,
    pub likes: Option<u64>,
    pub updated: Option<String>,
    pub files: Vec<RepoFile>,
    /// Parsed `config.json`, when the repository has one and it was readable.
    pub config: Option<HfConfig>,
    /// Parameter count reported by the hub or counted from local headers.
    pub params: ParamCount,
    /// Parameters per dtype (`BF16` → n), when reported.
    pub param_dtypes: BTreeMap<String, u64>,
    pub gguf: Option<GgufFacts>,
    /// Web page of the repository, for "open on hub".
    pub web_url: Option<String>,
}

impl ModelDetails {
    /// A details record with only identity fields set; sources fill the rest.
    pub fn new(source: SourceKind, id: impl Into<String>, revision: impl Into<String>) -> Self {
        let id = id.into();
        let name = id.rsplit('/').next().unwrap_or(&id).to_string();
        Self {
            source,
            id,
            revision: revision.into(),
            sha: None,
            name,
            author: None,
            description: None,
            gate: Gate::Open,
            private: false,
            license: None,
            languages: Vec::new(),
            tags: Vec::new(),
            task: None,
            base_models: Vec::new(),
            downloads: None,
            likes: None,
            updated: None,
            files: Vec::new(),
            config: None,
            params: ParamCount::UNKNOWN,
            param_dtypes: BTreeMap::new(),
            gguf: None,
            web_url: None,
        }
    }

    pub fn file(&self, path: &str) -> Option<&RepoFile> {
        self.files.iter().find(|f| f.path == path)
    }

    /// Whether downloading needs credentials (gated or private).
    pub fn requires_auth(&self) -> bool {
        self.private || self.gate.is_gated()
    }
}

/// A file ready for the Download Manager.
///
/// `url` may be a presigned URL whose query string is a credential, so `Debug` prints it
/// without the query; `Serialize` keeps it whole because the downloader needs it.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteFile {
    pub url: String,
    /// File name to save as (last path segment).
    pub filename: String,
    pub size: Option<u64>,
    pub sha256: Option<String>,
    /// The download needs the caller's token for [`RemoteFile::auth_host`].
    pub requires_auth: bool,
    /// `host[:port]` the token belongs to. The downloader must send the token only to
    /// this host (redirects to CDNs must go without it — reqwest strips `Authorization`
    /// on cross-host redirects).
    pub auth_host: Option<String>,
    /// Server advertised `Accept-Ranges: bytes` (resumable), when probed.
    pub accept_ranges: Option<bool>,
    /// Non-secret request headers the download needs (e.g. GitHub's
    /// `Accept: application/octet-stream` for private release assets).
    pub headers: Vec<(String, String)>,
}

impl std::fmt::Debug for RemoteFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RemoteFile")
            .field("url", &crate::secret::redact_url(&self.url))
            .field("filename", &self.filename)
            .field("size", &self.size)
            .field("sha256", &self.sha256)
            .field("requires_auth", &self.requires_auth)
            .field("auth_host", &self.auth_host)
            .field("accept_ranges", &self.accept_ranges)
            .field("headers", &self.headers)
            .finish()
    }
}

/// Last segment of a `/`-separated path.
pub(crate) fn file_name(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}
