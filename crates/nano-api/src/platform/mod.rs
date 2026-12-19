//! Platform services of the daemon (ТЗ-3 wave B): the model catalog (nano-hub), the
//! Download Manager (nano-download) with automatic registration in the library, license
//! decisions (nano-license) and the blocking operations behind `/api/v1/genome/*`,
//! `/api/v1/fusion/*` and `/api/v1/hardware/*`, shared by the HTTP routes and the CLI's
//! in-process mode ([`ops`]).
//!
//! Secrets: hub tokens and the S3 credentials of `[hub.bucket]` come from environment
//! variables named in `[hub]`; they live in memory only, are sent only to the host they
//! belong to, and are never serialized. Downloads from an S3 bucket store the unsigned
//! object URL; each HTTP request gets a fresh presigned URL ([`HubUrlSigner`]).

pub mod ops;
pub mod optimize;
pub mod paths;

use nano_core::config::NanoConfig;
use nano_core::{ModelId, NanoError, NanoResult};
use nano_download::{DownloadConfig, DownloadManager, JobRecord, OnComplete, Secret};
use nano_hub::{
    Addressing, Bucket, BucketConfig, CacheOptions, GitHub, GitHubConfig, HttpOptions, Hub, HuggingFace,
    HuggingFaceConfig, LocalConfig, LocalSource, ModelScope, ModelScopeConfig, S3Auth, S3Credentials, S3Signer, Token,
    UrlSource, UrlSourceConfig,
};
use nano_infer::{ImportMode, ImportOptions, InstallMode, ModelRegistry};
use nano_license::{Acceptance, LicenseRecord, Operation, Provenance, Source, UseContext};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Marker of downloads enqueued by the platform (others are left alone by the hook).
pub const MODEL_REF_KIND: &str = "nano-hub";

/// What a download carries for its registration (stored as the job's `model_ref`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DownloadRef {
    pub kind: String,
    pub source: String,
    pub repo: String,
    pub revision: Option<String>,
    pub sha: Option<String>,
    pub variant: Option<String>,
    /// Registry id the model gets.
    pub model_id: String,
    pub display_name: Option<String>,
    /// License id as the hub reported it.
    pub license_tag: Option<String>,
    /// The user accepted the license (LocalUse) when enqueueing.
    #[serde(default)]
    pub license_accepted: bool,
    #[serde(default)]
    pub accepted_by: Option<String>,
    #[serde(default)]
    pub commercial: bool,
    /// The license the user saw when accepting (`None`: unidentified). The acceptance is
    /// carried over to the registered model only when the downloaded files identify the
    /// same license: a LICENSE file naming another license must be confirmed on its own
    /// (an acceptance is keyed by license and applies to every model under it).
    #[serde(default)]
    pub accepted_license: Option<nano_license::LicenseId>,
}

impl DownloadRef {
    pub fn from_value(v: &serde_json::Value) -> Option<DownloadRef> {
        serde_json::from_value::<DownloadRef>(v.clone()).ok().filter(|r| r.kind == MODEL_REF_KIND)
    }
}

/// Outcome of the registration of a finished download.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum Registration {
    Registered { model_id: String },
    Failed { error: String },
}

/// Daemon-wide platform state.
pub struct Platform {
    cfg: Arc<NanoConfig>,
    registry: Arc<ModelRegistry>,
    /// Built on first use: every remote source owns an HTTP client with TLS roots, which
    /// a daemon that never touches the catalog should not pay for (idle RSS, PHASE-11 §5).
    hub: std::sync::OnceLock<(Hub, Option<String>)>,
    /// Token per remote source (`huggingface`, `modelscope`, `github`), memory only.
    source_tokens: [Option<String>; 3],
    /// `host[:port]` → token (memory only).
    tokens: BTreeMap<String, String>,
    /// Sources with a configured token (names only, for `GET /api/v1/hub/sources`).
    token_sources: Vec<&'static str>,
    /// `[hub.bucket]` credentials from the environment (memory only).
    bucket_auth: BucketAuth,
    /// SigV4 signer of the bucket source (set when the catalog is built).
    s3_signer: std::sync::OnceLock<Option<Arc<S3Signer>>>,
    downloads: tokio::sync::OnceCell<DownloadManager>,
    registrations: Arc<Mutex<HashMap<String, Registration>>>,
}

impl std::fmt::Debug for Platform {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Platform")
            .field("hub_built", &self.hub.get().is_some())
            .field("token_sources", &self.token_sources)
            .field("downloads_open", &self.downloads.initialized())
            .finish_non_exhaustive()
    }
}

fn env_token(name: &Option<String>) -> Option<String> {
    let n = name.as_deref()?.trim();
    if n.is_empty() {
        return None;
    }
    std::env::var(n).ok().map(|v| v.trim().to_string()).filter(|v| !v.is_empty())
}

/// Credentials of `[hub.bucket]` read from the environment.
#[derive(Clone, Default)]
enum BucketAuth {
    #[default]
    Anonymous,
    Bearer(String),
    SigV4(S3Credentials),
}

impl std::fmt::Debug for BucketAuth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            BucketAuth::Anonymous => "Anonymous",
            BucketAuth::Bearer(_) => "Bearer(***)",
            BucketAuth::SigV4(_) => "SigV4(***)",
        })
    }
}

fn bucket_auth(b: &nano_core::config::BucketSourceConfig) -> BucketAuth {
    match (env_token(&b.access_key_env), env_token(&b.secret_key_env)) {
        (Some(id), Some(secret)) => BucketAuth::SigV4(S3Credentials {
            access_key_id: id,
            secret_access_key: Token::new(secret),
            session_token: env_token(&b.session_token_env).map(Token::new),
        }),
        _ => env_token(&b.token_env).map_or(BucketAuth::Anonymous, BucketAuth::Bearer),
    }
}

/// Presigns download requests to the bucket endpoint (nano-download's [`UrlSigner`]).
#[derive(Debug)]
pub struct HubUrlSigner(pub Arc<S3Signer>);

impl nano_download::UrlSigner for HubUrlSigner {
    fn sign(&self, url: &reqwest::Url) -> Option<reqwest::Url> {
        self.0.presign_get(url)
    }
}

fn host_of(url: &str) -> Option<String> {
    reqwest::Url::parse(url).ok().and_then(|u| nano_hub::secret::host_key(&u))
}

impl Platform {
    /// Remember tokens; the catalog is built on first use and the Download Manager opens
    /// on first use or at daemon start ([`Platform::start_downloads`]). No network traffic.
    pub fn new(cfg: Arc<NanoConfig>, registry: Arc<ModelRegistry>) -> NanoResult<Platform> {
        let h = &cfg.hub;
        let source_tokens =
            [env_token(&h.huggingface_token_env), env_token(&h.modelscope_token_env), env_token(&h.github_token_env)];
        let mut tokens = BTreeMap::new();
        let mut token_sources = Vec::new();
        for ((name, base), tok) in
            [("huggingface", &h.huggingface_url), ("modelscope", &h.modelscope_url), ("github", &h.github_api_url)]
                .into_iter()
                .zip(&source_tokens)
        {
            if let Some(t) = tok {
                token_sources.push(name);
                if let Some(host) = host_of(base) {
                    tokens.insert(host, t.clone());
                }
            }
        }
        let bucket_auth = h.bucket.as_ref().map(bucket_auth).unwrap_or_default();
        if let Some(b) = &h.bucket
            && !matches!(bucket_auth, BucketAuth::Anonymous)
        {
            token_sources.push("bucket");
            if let (BucketAuth::Bearer(t), Some(host)) = (&bucket_auth, host_of(&b.endpoint)) {
                tokens.insert(host, t.clone());
            }
        }
        Ok(Platform {
            cfg,
            registry,
            hub: std::sync::OnceLock::new(),
            source_tokens,
            tokens,
            token_sources,
            bucket_auth,
            s3_signer: std::sync::OnceLock::new(),
            downloads: tokio::sync::OnceCell::new(),
            registrations: Arc::new(Mutex::new(HashMap::new())),
        })
    }

    fn build_hub(&self) -> (Hub, Option<String>) {
        let h = &self.cfg.hub;
        let http = HttpOptions { timeout: Duration::from_secs(h.timeout_secs.max(1)), ..HttpOptions::default() };
        let [hf_token, ms_token, gh_token] = self.source_tokens.clone();
        let url_tokens: Vec<nano_hub::HostToken> = [&h.huggingface_url, &h.modelscope_url, &h.github_api_url]
            .into_iter()
            .zip(&self.source_tokens)
            .filter_map(|(base, t)| {
                t.as_ref().map(|t| nano_hub::HostToken { base_url: base.clone(), token: Token::new(t.clone()) })
            })
            .collect();
        // A source whose HTTP client cannot be built (e.g. no usable TLS roots in a
        // minimal container) is left out with a note; the rest keeps working.
        let mut hub = Hub::new(CacheOptions::default());
        let mut notes = Vec::new();
        type Src = Arc<dyn nano_hub::ModelSource>;
        let remote: [(&str, NanoResult<Src>); 4] = [
            (
                "huggingface",
                HuggingFace::new(HuggingFaceConfig {
                    base_url: h.huggingface_url.clone(),
                    token: hf_token.map(Token::new),
                    http: http.clone(),
                    ..HuggingFaceConfig::default()
                })
                .map(|s| Arc::new(s) as Src),
            ),
            (
                "modelscope",
                ModelScope::new(ModelScopeConfig {
                    base_url: h.modelscope_url.clone(),
                    token: ms_token.map(Token::new),
                    http: http.clone(),
                    ..ModelScopeConfig::default()
                })
                .map(|s| Arc::new(s) as Src),
            ),
            (
                "github",
                GitHub::new(GitHubConfig {
                    api_url: h.github_api_url.clone(),
                    token: gh_token.map(Token::new),
                    http: http.clone(),
                })
                .map(|s| Arc::new(s) as Src),
            ),
            (
                "url",
                UrlSource::new(UrlSourceConfig { tokens: url_tokens, http: http.clone() }).map(|s| Arc::new(s) as Src),
            ),
        ];
        let mut remote: Vec<(&str, NanoResult<Src>)> = remote.into();
        if let Some(b) = &h.bucket {
            let (token, s3) = match &self.bucket_auth {
                BucketAuth::Anonymous => (None, None),
                BucketAuth::Bearer(t) => (Some(Token::new(t.clone())), None),
                BucketAuth::SigV4(c) => (
                    None,
                    Some(S3Auth {
                        credentials: c.clone(),
                        region: b.region.clone(),
                        presign_expiry: Duration::from_secs(b.presign_expiry_secs),
                    }),
                ),
            };
            let cfg = BucketConfig {
                endpoint: b.endpoint.clone(),
                token,
                s3,
                addressing: if b.addressing == "virtual" { Addressing::VirtualHosted } else { Addressing::Path },
                allow_plain_http: b.allow_plain_http,
                http: http.clone(),
            };
            let built = Bucket::new(cfg);
            let _ = self.s3_signer.set(built.as_ref().ok().and_then(Bucket::signer));
            remote.push(("bucket", built.map(|s| Arc::new(s) as Src)));
        }
        let _ = self.s3_signer.set(None);
        for (name, src) in remote {
            match src {
                Ok(s) => hub = hub.with_source(s),
                Err(e) => {
                    tracing::warn!(source = name, error = %e, "model source disabled");
                    notes.push(format!("{name} source disabled: {e}"));
                }
            }
        }
        // Local folders: the models directory and the allowed directories (TD-050: the
        // server never browses anything else).
        let mut roots = vec![self.registry.models_dir().to_path_buf()];
        roots.extend(self.registry.allowed_dirs().iter().cloned());
        match LocalSource::new(LocalConfig { roots, ..LocalConfig::default() }) {
            Ok(l) => hub = hub.with_source(Arc::new(l)),
            Err(e) => notes.push(format!("local source disabled: {e}")),
        }
        (hub, (!notes.is_empty()).then(|| notes.join("; ")))
    }

    /// The catalog (built on first call).
    pub fn hub(&self) -> &Hub {
        &self.hub.get_or_init(|| self.build_hub()).0
    }

    pub fn registry(&self) -> &Arc<ModelRegistry> {
        &self.registry
    }

    pub fn config(&self) -> &NanoConfig {
        &self.cfg
    }

    /// Source names with a token configured (never the token).
    pub fn token_sources(&self) -> &[&'static str] {
        &self.token_sources
    }

    /// Sources left out of the catalog and why.
    pub fn hub_note(&self) -> Option<&str> {
        self.hub.get_or_init(|| self.build_hub()).1.as_deref()
    }

    /// The token for `url`'s host, if one is configured.
    pub fn token_for(&self, url: &str) -> Option<Secret> {
        host_of(url).and_then(|h| self.tokens.get(&h)).map(|t| Secret::new(t.clone()))
    }

    /// `downloads.db` in the data directory.
    pub fn downloads_db(&self) -> PathBuf {
        self.cfg.data_dir().join("downloads.db")
    }

    /// Open the Download Manager (once): restart recovery, the registration hook, and
    /// tokens re-supplied to downloads that were waiting for one.
    pub async fn downloads(&self) -> NanoResult<&DownloadManager> {
        self.downloads
            .get_or_try_init(|| async {
                let d = &self.cfg.downloads;
                let cfg = DownloadConfig {
                    max_concurrent_files: d.max_concurrent_files as usize,
                    max_files_per_job: d.max_files_per_download as usize,
                    rate_limit: d.rate_limit_kib.map(|k| k.saturating_mul(1024)),
                    auto_resume: d.auto_resume,
                    ..DownloadConfig::default()
                };
                std::fs::create_dir_all(self.cfg.data_dir())?;
                let mgr = DownloadManager::open(&self.downloads_db(), cfg)?;
                mgr.set_on_complete(Arc::new(RegisterHook {
                    registry: self.registry.clone(),
                    registrations: self.registrations.clone(),
                }));
                // S3 downloads are presigned per request: the signer comes from the bucket
                // source (built with the catalog).
                if matches!(self.bucket_auth, BucketAuth::SigV4(_)) {
                    let _ = self.hub();
                    if let Some(Some(s)) = self.s3_signer.get() {
                        mgr.set_url_signer(Some(Arc::new(HubUrlSigner(s.clone()))));
                    }
                }
                self.resupply_tokens(&mgr);
                Ok::<_, NanoError>(mgr)
            })
            .await
    }

    /// The Download Manager if it is already open (never opens it).
    pub fn downloads_if_open(&self) -> Option<&DownloadManager> {
        self.downloads.get()
    }

    /// Open the Download Manager at daemon start so interrupted downloads continue (only
    /// when a download database exists: otherwise it opens on first use).
    pub async fn start_downloads(&self) {
        if !self.downloads_db().exists() {
            return;
        }
        if let Err(e) = self.downloads().await {
            tracing::warn!("download manager unavailable: {e}");
        }
    }

    /// Downloads paused after a restart because their token was not persisted get it
    /// again from the daemon's configuration and are resumed (when `auto_resume`).
    fn resupply_tokens(&self, mgr: &DownloadManager) {
        for job in mgr.list() {
            if job.state != nano_download::JobState::Paused
                || !job.error.as_deref().is_some_and(|e| e.starts_with("token required"))
            {
                continue;
            }
            let mut tokens = HashMap::new();
            for f in job.files.iter().filter(|f| f.needs_auth) {
                if let Some(t) = self.token_for(&f.url) {
                    tokens.insert(f.rel_path.clone(), t);
                }
            }
            if tokens.is_empty() {
                continue;
            }
            let ok = mgr.set_tokens(&job.id, tokens).is_ok();
            if ok && self.cfg.downloads.auto_resume {
                let _ = mgr.resume(&job.id);
            }
        }
    }

    /// Registration result of a finished download (memory only; a registered model is
    /// also visible in the registry itself).
    pub fn registration(&self, job: &JobRecord) -> Option<Registration> {
        if let Some(r) = self.registrations.lock().unwrap_or_else(|e| e.into_inner()).get(job.id.as_str()) {
            return Some(r.clone());
        }
        let r = DownloadRef::from_value(&job.model_ref)?;
        let id = ModelId::new(r.model_id);
        self.registry.get(&id).ok().map(|_| Registration::Registered { model_id: id.to_string() })
    }

    /// Close the Download Manager (running files checkpoint and stop).
    pub async fn shutdown(&self) {
        if let Some(m) = self.downloads.get() {
            m.shutdown().await;
        }
    }
}

/// Registers a completed download in the library.
struct RegisterHook {
    registry: Arc<ModelRegistry>,
    registrations: Arc<Mutex<HashMap<String, Registration>>>,
}

impl OnComplete for RegisterHook {
    fn completed(&self, job: &JobRecord) {
        let Some(r) = DownloadRef::from_value(&job.model_ref) else { return };
        let outcome = match register_download(&self.registry, job, &r) {
            Ok(id) => Registration::Registered { model_id: id },
            Err(e) => {
                tracing::warn!(job = %job.id, "downloaded model not registered: {e}");
                Registration::Failed { error: e.to_string() }
            }
        };
        self.registrations.lock().unwrap_or_else(|e| e.into_inner()).insert(job.id.0.clone(), outcome);
    }
}

/// Add a finished download to the registry: detect the format in the destination,
/// reuse the hashes the downloader verified, keep LICENSE text and provenance.
pub fn register_download(registry: &ModelRegistry, job: &JobRecord, r: &DownloadRef) -> NanoResult<String> {
    let id = ModelId::new(r.model_id.clone());
    if registry.get(&id).is_ok() {
        return Ok(id.to_string());
    }
    let dest = job.dest_dir.canonicalize()?;
    let set = nano_infer::ModelSet::detect(&dest, None)?;
    let known: BTreeMap<String, String> = job
        .files
        .iter()
        .filter_map(|f| f.sha256.clone().map(|s| (f.rel_path.clone(), s)))
        // Set-relative names: the destination root for directories, the file's own
        // directory for a GGUF / `.jng` (both are `dest` when the files sit at the top).
        .filter(|(rel, _)| !rel.contains('/'))
        .collect();
    let files: Vec<nano_license::FileRecord> = job
        .files
        .iter()
        .filter_map(|f| {
            Some(nano_license::FileRecord {
                path: f.rel_path.clone(),
                sha256: f.sha256.clone()?,
                size: f.known_size().unwrap_or(f.bytes_done),
            })
        })
        .collect();
    let text = nano_infer::license::read_license_file(&set.root()).map(|(_, t)| t);
    let identified = nano_infer::license::identify(r.license_tag.as_deref(), None, None, text.as_deref());
    let source = if r.source == "url" {
        Source::Url { url: job.files.first().map(|f| nano_hub::secret::redact_url(&f.url)).unwrap_or_default() }
    } else {
        Source::Hub { hub: r.source.clone() }
    };
    let provenance = Provenance {
        source,
        repo: Some(r.repo.clone()),
        revision: r.sha.clone().or_else(|| r.revision.clone()),
        files,
        license: LicenseRecord::from_identified(&identified, text),
        parents: Vec::new(),
        operations: Vec::new(),
    };
    let opts = ImportOptions {
        id: Some(id.clone()),
        mode: ImportMode::InPlace,
        display_name: r.display_name.clone(),
        adopt_as: Some(InstallMode::Downloaded),
        format: Some(set.format),
        license_tag: r.license_tag.clone(),
        provenance: Some(provenance),
        known_hashes: known,
        ..ImportOptions::default()
    };
    let rec = registry.add_local(&set.main, &opts)?;
    // A GGUF download with its vision projector (`components.projector`): link it. A failed
    // link keeps the model (text works) and is logged.
    if set.format == nano_core::ModelFormat::Gguf
        && let Some(p) = nano_infer::projector::find_in_dir(&set.root(), &set.main)
    {
        let rel = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let link = nano_infer::projector::LinkOptions {
            mode: ImportMode::InPlace,
            restrict_sources: false,
            known_sha256: job.files.iter().find(|f| f.rel_path == rel).and_then(|f| f.sha256.clone()),
            // The projector comes from the same repository as the weights, under the
            // license the user accepted for the download (checked again by its metadata).
            accept_license: r.license_accepted,
            adopt: true,
        };
        if let Err(e) = registry.link_projector(&rec.spec.id, &p, &link) {
            tracing::warn!(model = %rec.spec.id, "downloaded vision projector not linked: {e}");
        }
    }
    let same_license = registry.identified(&rec)?.license() == r.accepted_license;
    if r.license_accepted && !same_license {
        tracing::warn!(
            model = %rec.spec.id,
            "the downloaded files name another license than the one accepted; it must be confirmed before loading"
        );
    }
    if r.license_accepted && same_license {
        let a = Acceptance {
            license_hash: registry.license_key(&rec)?,
            operation: Operation::LocalUse,
            context: UseContext { commercial: r.commercial, will_distribute: false },
            accepted_at: ops::unix_now(),
            by: r.accepted_by.clone().unwrap_or_else(|| "local".into()),
        };
        registry.add_acceptance(Some(&rec.spec.id), &a)?;
    }
    Ok(rec.spec.id.to_string())
}

/// Free bytes on the volume holding `dir` (or its nearest existing ancestor).
pub fn available_space(dir: &Path) -> NanoResult<u64> {
    let mut p = dir;
    loop {
        if p.exists() {
            return Ok(fs4::available_space(p)?);
        }
        p = p.parent().ok_or_else(|| NanoError::InvalidInput(format!("{} has no existing ancestor", dir.display())))?;
    }
}
