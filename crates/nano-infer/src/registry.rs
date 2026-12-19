//! Model Registry: SQLite tables `infer_*` in the shared `nano.db` (ARCHITECTURE §6.7, §9).
//!
//! Stores each model's [`ModelSpec`] (JSON), persistent lifecycle state, SHA-256, file
//! stat at verification time, install mode, license acceptance, the last error and the
//! measured footprints per limits key. Runtime states (Loading/Loaded/Busy/Unloading)
//! live in the Model Manager only: after a crash of the daemon nothing stale remains.
//!
//! Formats (ТЗ-3 §19): a GGUF file, a Hugging Face safetensors directory (`config.json` +
//! shards + tokenizer) or a `.jng` set. Per-model extras — provenance JSON with the
//! original license text, the license identification and the per-file SHA-256 list — live
//! in `infer_model_extra`; license decisions in `infer_license_acceptances` (see
//! [`crate::library`]).
//!
//! Safety of local imports:
//! - the source is canonicalized (symlinks resolved) and must be a GGUF file, a `.jng`
//!   set or a model directory with valid headers; with `restrict_sources` it (and every
//!   file of a directory) must lie inside an allowed directory;
//! - copies/hardlinks/moves land in `models_dir` under a sanitized name (a file, or a
//!   directory `<id>` for multi-file models), never overwrite anything, and are staged
//!   in a temp file/directory + rename;
//! - in-place registration is accepted only inside `models_dir` or an allowed dir, and
//!   the containment is re-checked on every resolve (a swapped symlink is caught);
//! - SHA-256 is computed streaming (1 MiB buffer); loading is refused on mismatch. A
//!   multi-file model's `sha256` is the SHA-256 of its manifest (`<sha256>  <file>\n` per
//!   file, sorted by name); a single file's is the file's own hash.
//! - Nothing here writes into original weights: imports copy, link, move or reference.

use crate::footprint::MeasuredFootprint;
use crate::gguf;
use crate::library::{self, ModelSet};
use crate::license;
use nano_core::config::ProviderConfig;
use nano_core::{
    Capability, License, ModelFormat, ModelId, ModelSource, ModelSpec, ModelState, NanoError, NanoResult, NeuralTier,
};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

const SCHEMA_VERSION: i64 = 1;
const HASH_BUF: usize = 1 << 20;

/// How a local file enters the registry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ImportMode {
    /// Copy into `models_dir` (default; the original stays untouched).
    #[default]
    Copy,
    /// Hard link into `models_dir` (same filesystem, no extra space).
    Hardlink,
    /// Move into `models_dir`.
    Move,
    /// Register where it is; only inside `models_dir` or an allowed directory.
    InPlace,
}

/// Where the registered weights live and who owns them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InstallMode {
    Copied,
    Hardlinked,
    Moved,
    InPlace,
    Endpoint,
    /// Fetched by the Download Manager into its destination (Nano owns the files).
    Downloaded,
    /// Produced by Nano (merge, JNG conversion); Nano owns the files.
    Derived,
}

impl InstallMode {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            InstallMode::Copied => "copied",
            InstallMode::Hardlinked => "hardlinked",
            InstallMode::Moved => "moved",
            InstallMode::InPlace => "in_place",
            InstallMode::Endpoint => "endpoint",
            InstallMode::Downloaded => "downloaded",
            InstallMode::Derived => "derived",
        }
    }
    pub(crate) fn parse(s: &str) -> InstallMode {
        match s {
            "copied" => InstallMode::Copied,
            "hardlinked" => InstallMode::Hardlinked,
            "moved" => InstallMode::Moved,
            "endpoint" => InstallMode::Endpoint,
            "downloaded" => InstallMode::Downloaded,
            "derived" => InstallMode::Derived,
            // Unknown values (a newer version wrote them) are treated as user-owned: Nano
            // never deletes files it is not sure it created.
            _ => InstallMode::InPlace,
        }
    }
    /// Nano owns the file (it may delete it on `remove`).
    pub fn owns_file(self) -> bool {
        matches!(
            self,
            InstallMode::Copied
                | InstallMode::Hardlinked
                | InstallMode::Moved
                | InstallMode::Downloaded
                | InstallMode::Derived
        )
    }
}

/// How thoroughly to check a local file before loading.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum VerifyPolicy {
    /// Re-hash only when size/mtime/inode changed since the last full hash.
    #[default]
    Stat,
    /// Always re-hash the whole file.
    Full,
}

/// Options for [`ModelRegistry::add_local`].
#[derive(Debug, Clone, Default)]
pub struct ImportOptions {
    /// Registry id; default: derived from the file name.
    pub id: Option<ModelId>,
    pub mode: ImportMode,
    /// Expected SHA-256 (manifest/user). Import fails on mismatch.
    pub expected_sha256: Option<String>,
    pub display_name: Option<String>,
    /// Override the detected license (e.g. from a manifest).
    pub license: Option<License>,
    pub tier: Option<NeuralTier>,
    /// Require the *source* to be inside `models_dir` or an allowed dir (API callers).
    pub restrict_sources: bool,
    /// Expected format; `None` = detect (GGUF file, `.jng` set, safetensors directory).
    pub format: Option<ModelFormat>,
    /// With [`ImportMode::InPlace`]: record the files as Nano-owned with this mode
    /// (`Downloaded`, `Derived`). Not reachable from API requests.
    pub adopt_as: Option<InstallMode>,
    /// Extra license signal (the hub's `license` tag of a downloaded model).
    pub license_tag: Option<String>,
    /// Provenance to store; `None` = "imported from this local path".
    pub provenance: Option<nano_license::Provenance>,
    /// SHA-256 already verified for these files (relative path → hex), e.g. by the
    /// Download Manager a moment ago: they are not read a second time.
    pub known_hashes: std::collections::BTreeMap<String, String>,
    /// Vision projector (`mmproj`) to link to a GGUF model, placed with the same mode.
    /// `None`: a directory import links the projector it holds, if one fits; a single
    /// file import links none.
    pub projector: Option<PathBuf>,
    /// Accept a projector license that differs from the model's (see [`crate::projector`]).
    pub accept_projector_license: bool,
}

/// File identity captured when the hash was computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct FileStat {
    pub size: u64,
    pub mtime_ns: i128,
    pub inode: u64,
}

impl FileStat {
    pub(crate) fn of(path: &Path) -> NanoResult<FileStat> {
        let md = std::fs::metadata(path)?;
        let mtime_ns =
            md.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map_or(0, |d| d.as_nanos() as i128);
        #[cfg(unix)]
        let inode = {
            use std::os::unix::fs::MetadataExt;
            md.ino()
        };
        #[cfg(not(unix))]
        let inode = 0;
        Ok(FileStat { size: md.len(), mtime_ns, inode })
    }

    /// Aggregate identity of a file set: total size, newest mtime, combined inodes. Any
    /// replaced, resized or touched file changes it.
    pub(crate) fn of_set(files: &[PathBuf]) -> NanoResult<FileStat> {
        let mut agg = FileStat::default();
        for f in files {
            let s = FileStat::of(f)?;
            agg.size = agg.size.saturating_add(s.size);
            agg.mtime_ns = agg.mtime_ns.max(s.mtime_ns);
            agg.inode = agg.inode.rotate_left(7) ^ s.inode;
        }
        Ok(agg)
    }
}

/// One registry row.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelRecord {
    pub spec: ModelSpec,
    pub state: ModelState,
    /// Resolved absolute path of local weights.
    pub path: Option<PathBuf>,
    pub install: InstallMode,
    pub license_accepted: bool,
    pub last_error: Option<String>,
    pub file_stat: Option<FileStat>,
    pub added_at: i64,
    pub updated_at: i64,
    /// Measured footprints by limits key.
    pub footprints: Vec<(String, MeasuredFootprint)>,
}

impl ModelRecord {
    /// License gate (TD-004): `Err(PermissionDenied)` until accepted.
    pub fn check_license(&self) -> NanoResult<()> {
        match &self.spec.license {
            Some(l) if l.requires_acceptance && !self.license_accepted => Err(NanoError::PermissionDenied(format!(
                "model `{}` is under `{}`, which requires explicit acceptance (jafari-nano models accept-license {})",
                self.spec.id, l.name, self.spec.id
            ))),
            _ => Ok(()),
        }
    }
}

/// The registry. Methods are synchronous; hashing (`add_local`, `verify`) can take
/// seconds on GB files, so async callers should use `spawn_blocking`.
#[derive(Debug)]
pub struct ModelRegistry {
    pub(crate) conn: Mutex<Connection>,
    pub(crate) models_dir: PathBuf,
    pub(crate) allowed_dirs: Vec<PathBuf>,
}

pub(crate) fn now_secs() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs() as i64)
}

pub(crate) fn db_err(e: rusqlite::Error) -> NanoError {
    NanoError::Internal(format!("registry database: {e}"))
}

pub(crate) fn json_err(e: serde_json::Error) -> NanoError {
    NanoError::Internal(format!("registry json: {e}"))
}

/// Lowercase hex SHA-256 of a file, streaming.
pub fn sha256_file(path: &Path) -> NanoResult<String> {
    let mut f = File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; HASH_BUF];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(hex(&h.finalize()))
}

pub(crate) fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    bytes.iter().fold(String::with_capacity(bytes.len() * 2), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    })
}

pub(crate) fn normalize_sha(s: &str) -> NanoResult<String> {
    let s = s.trim().to_ascii_lowercase();
    if s.len() != 64 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(NanoError::InvalidInput("sha256 must be 64 hex characters".into()));
    }
    Ok(s)
}

/// Copy `src` to `dst` while hashing (single pass), fsync, return the hash.
pub(crate) fn copy_hashing(src: &Path, dst: &Path) -> NanoResult<String> {
    let mut input = File::open(src)?;
    let mut out = std::fs::OpenOptions::new().write(true).create_new(true).open(dst)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; HASH_BUF];
    loop {
        let n = input.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
        out.write_all(&buf[..n])?;
    }
    out.sync_all()?;
    Ok(hex(&h.finalize()))
}

/// Model ids: 1..=128 chars of `[A-Za-z0-9._-]`; endpoint ids may also contain `/` and `:`.
pub fn validate_id(id: &str, endpoint: bool) -> NanoResult<()> {
    let ok_char =
        |c: char| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') || (endpoint && matches!(c, '/' | ':'));
    if id.is_empty()
        || id.len() > 128
        || !id.chars().all(ok_char)
        || id.starts_with(['.', '/', '-'])
        || id.contains("..")
    {
        return Err(NanoError::InvalidInput(format!("invalid model id `{id}`")));
    }
    Ok(())
}

/// Id derived from a file name: lowercase, `[a-z0-9._-]`, no extension.
pub fn id_from_file_name(path: &Path) -> String {
    let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let mut id: String = stem
        .to_ascii_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') { c } else { '-' })
        .collect();
    while id.contains("--") {
        id = id.replace("--", "-");
    }
    let id = id.trim_matches(|c| c == '-' || c == '.').to_string();
    let id: String = id.chars().take(128).collect();
    if id.is_empty() { "model".into() } else { id }
}

/// Tier from the parameter count (ARCHITECTURE §6.6 thresholds).
pub fn tier_for(parameters: u64) -> Option<NeuralTier> {
    match parameters {
        0 => None,
        p if p <= 850_000_000 => Some(NeuralTier::Small),
        p if p <= 2_200_000_000 => Some(NeuralTier::Standard),
        _ => Some(NeuralTier::Deep),
    }
}

/// Build a [`ModelSpec`] from GGUF metadata (model-agnostic: nothing is keyed on a family).
pub fn spec_from_gguf(id: ModelId, path: &Path, size: u64, sha256: String, s: &gguf::GgufSummary) -> ModelSpec {
    let mut caps = vec![Capability::Streaming];
    if s.is_embedding_model() {
        caps.push(Capability::Embeddings);
    } else {
        caps.push(Capability::Completion);
        caps.push(Capability::Grammar);
        if s.has_chat_template {
            caps.push(Capability::Chat);
        }
    }
    if s.has_tokenizer() {
        caps.push(Capability::Tokenize);
    }
    caps.sort();
    ModelSpec {
        display_name: s.name.clone().unwrap_or_else(|| id.to_string()),
        id,
        format: ModelFormat::Gguf,
        source: ModelSource::Local { path: path.to_path_buf() },
        sha256: Some(sha256),
        size_bytes: Some(size),
        architecture: s.architecture.clone(),
        quantization: s.quantization.clone(),
        parameters: (s.parameters > 0).then_some(s.parameters),
        context_length: s.context_length,
        n_layers: s.block_count,
        kv_bytes_per_token: s.kv_bytes_per_token,
        tier: tier_for(s.parameters),
        capabilities: caps,
        license: Some(license::classify(s.license.as_deref(), s.license_name.as_deref(), s.license_link.as_deref())),
        projector: None,
    }
}

impl ModelRegistry {
    /// Open (or create) the registry in `db_path` (the shared `nano.db`).
    pub fn open(db_path: &Path, models_dir: &Path, allowed_dirs: &[PathBuf]) -> NanoResult<Self> {
        if let Some(parent) = db_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(db_path).map_err(db_err)?;
        Self::init(conn, models_dir, allowed_dirs)
    }

    /// In-memory registry (tests, one-shot CLI runs).
    pub fn open_in_memory(models_dir: &Path, allowed_dirs: &[PathBuf]) -> NanoResult<Self> {
        Self::init(Connection::open_in_memory().map_err(db_err)?, models_dir, allowed_dirs)
    }

    fn init(conn: Connection, models_dir: &Path, allowed_dirs: &[PathBuf]) -> NanoResult<Self> {
        std::fs::create_dir_all(models_dir)?;
        let models_dir = models_dir.canonicalize()?;
        let allowed_dirs = allowed_dirs.iter().filter_map(|d| d.canonicalize().ok()).collect();
        conn.busy_timeout(std::time::Duration::from_secs(5)).map_err(db_err)?;
        // WAL is the database-wide mode of nano.db (ARCHITECTURE §9); in-memory DBs ignore it.
        let _: Option<String> =
            conn.query_row("PRAGMA journal_mode=WAL", [], |r| r.get(0)).optional().map_err(db_err)?;
        conn.execute_batch(
            "PRAGMA foreign_keys = ON;
             CREATE TABLE IF NOT EXISTS infer_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
             CREATE TABLE IF NOT EXISTS infer_models (
                 id TEXT PRIMARY KEY,
                 spec_json TEXT NOT NULL,
                 state_json TEXT NOT NULL,
                 sha256 TEXT,
                 path TEXT,
                 install TEXT NOT NULL,
                 file_stat_json TEXT,
                 license_accepted INTEGER NOT NULL DEFAULT 0,
                 last_error TEXT,
                 added_at INTEGER NOT NULL,
                 updated_at INTEGER NOT NULL
             );
             CREATE TABLE IF NOT EXISTS infer_footprints (
                 model_id TEXT NOT NULL REFERENCES infer_models(id) ON DELETE CASCADE,
                 limits_key TEXT NOT NULL,
                 measured_json TEXT NOT NULL,
                 measured_at INTEGER NOT NULL,
                 PRIMARY KEY (model_id, limits_key)
             );
             CREATE TABLE IF NOT EXISTS infer_model_extra (
                 model_id TEXT PRIMARY KEY REFERENCES infer_models(id) ON DELETE CASCADE,
                 extra_json TEXT NOT NULL,
                 updated_at INTEGER NOT NULL
             );
             CREATE TABLE IF NOT EXISTS infer_license_acceptances (
                 license_hash TEXT NOT NULL,
                 operation TEXT NOT NULL,
                 context_json TEXT NOT NULL,
                 model_id TEXT,
                 accepted_at INTEGER NOT NULL,
                 accepted_by TEXT NOT NULL,
                 PRIMARY KEY (license_hash, operation, context_json)
             );",
        )
        .map_err(db_err)?;
        let version: Option<String> = conn
            .query_row("SELECT value FROM infer_meta WHERE key = 'schema_version'", [], |r| r.get(0))
            .optional()
            .map_err(db_err)?;
        match version.as_deref().map(str::parse::<i64>) {
            None => {
                conn.execute(
                    "INSERT INTO infer_meta (key, value) VALUES ('schema_version', ?1)",
                    params![SCHEMA_VERSION.to_string()],
                )
                .map_err(db_err)?;
            }
            Some(Ok(v)) if v == SCHEMA_VERSION => {}
            Some(v) => {
                return Err(NanoError::Internal(format!(
                    "registry schema version {v:?} is not supported (expected {SCHEMA_VERSION})"
                )));
            }
        }
        let reg = ModelRegistry { conn: Mutex::new(conn), models_dir, allowed_dirs };
        reg.refresh_runtime_capabilities();
        Ok(reg)
    }

    pub fn models_dir(&self) -> &Path {
        &self.models_dir
    }

    pub fn allowed_dirs(&self) -> &[PathBuf] {
        &self.allowed_dirs
    }

    pub(crate) fn conn(&self) -> NanoResult<std::sync::MutexGuard<'_, Connection>> {
        self.conn.lock().map_err(|_| NanoError::Internal("registry lock poisoned".into()))
    }

    /// Whether a canonical path lies inside `models_dir` or an allowed directory.
    pub fn inside_allowed(&self, canonical: &Path) -> bool {
        canonical.starts_with(&self.models_dir) || self.allowed_dirs.iter().any(|d| canonical.starts_with(d))
    }

    /// Register a local model: a GGUF file, a `.jng` set or a safetensors directory.
    /// Hashes every file (seconds on GB files) unless `known_hashes` covers it.
    pub fn add_local(&self, src: &Path, opts: &ImportOptions) -> NanoResult<ModelRecord> {
        let canonical = src
            .canonicalize()
            .map_err(|e| NanoError::InvalidInput(format!("cannot resolve {}: {e}", src.display())))?;
        let restricted = opts.restrict_sources || opts.mode == ImportMode::InPlace;
        if restricted && !self.inside_allowed(&canonical) {
            return Err(NanoError::PermissionDenied(format!(
                "{} is outside the models directory and the allowed directories",
                canonical.display()
            )));
        }
        if opts.adopt_as.is_some() && opts.mode != ImportMode::InPlace {
            return Err(NanoError::Internal("adopt_as needs ImportMode::InPlace".into()));
        }
        // Validate the format (headers) before copying anything.
        let set = ModelSet::detect(&canonical, opts.format)?;
        if set.format == ModelFormat::Gguf && crate::projector::is_projector_file(&set.main) {
            return Err(NanoError::InvalidInput(format!(
                "{} is a vision projector (mmproj), not a model: link it to its model (--mmproj)",
                set.main.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
            )));
        }
        // The projector to link: checked (format, pairing, license) before anything is placed.
        let projector = match &opts.projector {
            Some(p) if set.format != ModelFormat::Gguf => {
                return Err(NanoError::Unsupported(format!(
                    "{}: vision projectors are for GGUF models only",
                    p.display()
                )));
            }
            Some(p) => {
                let c = p
                    .canonicalize()
                    .map_err(|e| NanoError::InvalidInput(format!("cannot resolve {}: {e}", p.display())))?;
                if restricted && !self.inside_allowed(&c) {
                    return Err(NanoError::PermissionDenied(format!(
                        "{} is outside the models directory and the allowed directories",
                        c.display()
                    )));
                }
                let meta = crate::projector::read_meta(&c)?;
                crate::projector::check_pair(&meta, crate::projector::model_embedding_length(&set.main), &c)?;
                Some((c, true))
            }
            None if set.format == ModelFormat::Gguf && canonical.is_dir() => {
                crate::projector::find_in_dir(&canonical, &set.main).map(|p| (p, false))
            }
            None => None,
        };
        if restricted {
            for (_, f) in &set.files {
                let c = f.canonicalize()?;
                if !self.inside_allowed(&c) {
                    return Err(NanoError::PermissionDenied(format!(
                        "{} resolves outside the allowed directories",
                        f.display()
                    )));
                }
            }
        }
        let id = match &opts.id {
            Some(id) => id.clone(),
            None => ModelId::new(id_from_file_name(&set.main)),
        };
        validate_id(id.as_str(), false)?;
        if self.get_opt(&id)?.is_some() {
            return Err(NanoError::InvalidInput(format!("model `{id}` is already registered")));
        }
        let expected = opts.expected_sha256.as_deref().map(normalize_sha).transpose()?;

        let (placed, mut hashes, install) = match opts.mode {
            ImportMode::InPlace => (set.clone(), Default::default(), opts.adopt_as.unwrap_or(InstallMode::InPlace)),
            mode => self.place(&set, &id, mode)?,
        };
        for (rel, path) in &placed.files {
            if hashes.contains_key(rel) {
                continue;
            }
            let sha = match opts.known_hashes.get(rel) {
                Some(h) => normalize_sha(h)?,
                None => sha256_file(path)?,
            };
            hashes.insert(rel.clone(), sha);
        }
        let sha = library::combined_sha(&hashes);
        if let Some(exp) = &expected
            && *exp != sha
        {
            if install.owns_file() && install != InstallMode::Moved && opts.mode != ImportMode::InPlace {
                library::delete_set(self, &placed);
            }
            return Err(NanoError::Integrity(format!(
                "sha256 mismatch for {}: expected {exp}, got {sha}",
                src.display()
            )));
        }
        let built = library::build_spec(&id, &placed, sha.clone(), opts.license_tag.as_deref())?;
        let mut spec = built.spec;
        if let Some(n) = &opts.display_name {
            spec.display_name = n.clone();
        }
        if let Some(l) = &opts.license {
            spec.license = Some(l.clone());
        }
        if opts.tier.is_some() {
            spec.tier = opts.tier;
        }
        let file_paths: Vec<PathBuf> = placed.files.iter().map(|(_, p)| p.clone()).collect();
        let stat = if placed.format == ModelFormat::Gguf {
            FileStat::of(&placed.main)?
        } else {
            FileStat::of_set(&file_paths)?
        };
        let files = library::file_list(&placed, &hashes)?;
        let provenance = match &opts.provenance {
            Some(p) => p.clone(),
            None => library::local_provenance(&canonical, &files, &built.identified, built.license_text.clone()),
        };
        let extra = library::ModelExtra {
            provenance: Some(provenance),
            license: Some(built.identified),
            license_file: built.license_file,
            files,
        };
        let ts = now_secs();
        {
            let conn = self.conn()?;
            conn.execute(
                "INSERT INTO infer_models (id, spec_json, state_json, sha256, path, install, file_stat_json,
                     license_accepted, last_error, added_at, updated_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, 0, NULL, ?8, ?8)",
                params![
                    id.as_str(),
                    serde_json::to_string(&spec).map_err(json_err)?,
                    serde_json::to_string(&ModelState::Ready).map_err(json_err)?,
                    sha,
                    placed.main.display().to_string(),
                    install.as_str(),
                    serde_json::to_string(&stat).map_err(json_err)?,
                    ts
                ],
            )
            .map_err(db_err)?;
            library::write_extra(&conn, &id, &extra)?;
        }
        if let Some((p, explicit)) = projector {
            let rel = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            let link = crate::projector::LinkOptions {
                mode: opts.mode,
                restrict_sources: restricted,
                known_sha256: opts.known_hashes.get(&rel).cloned(),
                accept_license: opts.accept_projector_license,
                adopt: opts.adopt_as.is_some_and(InstallMode::owns_file),
            };
            if let Err(e) = self.link_projector(&id, &p, &link) {
                if explicit {
                    // The model stays registered (its files are placed); the caller learns
                    // why vision is missing and may link again.
                    return Err(NanoError::InvalidInput(format!(
                        "model `{id}` was registered, but its projector was not linked: {e}"
                    )));
                }
                tracing::warn!(model = %id, "projector found next to the model was not linked: {e}");
            }
        }
        self.get(&id)
    }

    /// `models_dir/<sanitized name>.gguf`, guaranteed to be a direct child of `models_dir`.
    pub(crate) fn target_path(&self, src: &Path, id: &ModelId) -> NanoResult<PathBuf> {
        let base = src.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let mut name: String = base
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') { c } else { '_' })
            .collect();
        name = name.trim_start_matches('.').to_string();
        if name.is_empty() || !name.to_ascii_lowercase().ends_with(".gguf") {
            name = format!("{}.gguf", id_from_file_name(Path::new(id.as_str())));
        }
        let target = self.models_dir.join(&name);
        if target.parent() != Some(self.models_dir.as_path()) {
            return Err(NanoError::PermissionDenied(format!("target `{name}` escapes the models directory")));
        }
        Ok(target)
    }

    pub(crate) fn install(&self, src: &Path, target: &Path, mode: ImportMode) -> NanoResult<(String, InstallMode)> {
        let tmp = self.models_dir.join(format!(".partial-{}", uuid::Uuid::new_v4().simple()));
        let cleanup = |e: NanoError| {
            let _ = std::fs::remove_file(&tmp);
            e
        };
        match mode {
            ImportMode::Copy => {
                let sha = copy_hashing(src, &tmp).map_err(cleanup)?;
                std::fs::rename(&tmp, target).map_err(|e| cleanup(e.into()))?;
                Ok((sha, InstallMode::Copied))
            }
            ImportMode::Hardlink => {
                std::fs::hard_link(src, target)
                    .map_err(|e| NanoError::InvalidInput(format!("cannot hard-link (different filesystem?): {e}")))?;
                Ok((sha256_file(target)?, InstallMode::Hardlinked))
            }
            ImportMode::Move => match std::fs::rename(src, target) {
                Ok(()) => Ok((sha256_file(target)?, InstallMode::Moved)),
                Err(_) => {
                    // Cross-device: copy + hash, then remove the source.
                    let sha = copy_hashing(src, &tmp).map_err(cleanup)?;
                    std::fs::rename(&tmp, target).map_err(|e| cleanup(e.into()))?;
                    std::fs::remove_file(src)?;
                    Ok((sha, InstallMode::Moved))
                }
            },
            ImportMode::InPlace => Err(NanoError::Internal("in-place is not an install".into())),
        }
    }

    /// Register a model behind a configured provider: id `<provider>/<remote_model>`.
    pub fn register_endpoint(&self, provider: &ProviderConfig, remote_model: &str) -> NanoResult<ModelRecord> {
        let id = ModelId::new(format!("{}/{remote_model}", provider.name));
        validate_id(id.as_str(), true)?;
        if self.get_opt(&id)?.is_some() {
            return Err(NanoError::InvalidInput(format!("model `{id}` is already registered")));
        }
        let spec = ModelSpec {
            id: id.clone(),
            display_name: remote_model.to_string(),
            format: ModelFormat::Remote,
            source: ModelSource::Endpoint {
                url: provider.base_url.clone(),
                provider: provider.name.clone(),
                remote_model: remote_model.to_string(),
            },
            sha256: None,
            size_bytes: None,
            architecture: None,
            quantization: None,
            parameters: None,
            context_length: None,
            n_layers: None,
            kv_bytes_per_token: None,
            tier: None,
            capabilities: vec![Capability::Chat, Capability::Completion, Capability::Streaming],
            // Terms of a provider are the user's responsibility; not a model license.
            license: None,
            projector: None,
        };
        let ts = now_secs();
        self.conn()?
            .execute(
                "INSERT INTO infer_models (id, spec_json, state_json, sha256, path, install, file_stat_json,
                     license_accepted, last_error, added_at, updated_at)
                 VALUES (?1, ?2, ?3, NULL, NULL, 'endpoint', NULL, 1, NULL, ?4, ?4)",
                params![
                    id.as_str(),
                    serde_json::to_string(&spec).map_err(json_err)?,
                    serde_json::to_string(&ModelState::Ready).map_err(json_err)?,
                    ts
                ],
            )
            .map_err(db_err)?;
        self.get(&id)
    }

    pub(crate) fn get_opt(&self, id: &ModelId) -> NanoResult<Option<ModelRecord>> {
        let conn = self.conn()?;
        let row = conn
            .query_row(
                "SELECT spec_json, state_json, path, install, file_stat_json, license_accepted, last_error,
                        added_at, updated_at FROM infer_models WHERE id = ?1",
                params![id.as_str()],
                |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, Option<String>>(2)?,
                        r.get::<_, String>(3)?,
                        r.get::<_, Option<String>>(4)?,
                        r.get::<_, i64>(5)?,
                        r.get::<_, Option<String>>(6)?,
                        r.get::<_, i64>(7)?,
                        r.get::<_, i64>(8)?,
                    ))
                },
            )
            .optional()
            .map_err(db_err)?;
        let Some((spec, state, path, install, stat, accepted, last_error, added_at, updated_at)) = row else {
            return Ok(None);
        };
        let mut stmt = conn
            .prepare("SELECT limits_key, measured_json FROM infer_footprints WHERE model_id = ?1 ORDER BY limits_key")
            .map_err(db_err)?;
        let footprints = stmt
            .query_map(params![id.as_str()], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))
            .map_err(db_err)?
            .filter_map(|r| r.ok())
            .filter_map(|(k, j)| serde_json::from_str(&j).ok().map(|m| (k, m)))
            .collect();
        Ok(Some(ModelRecord {
            spec: serde_json::from_str(&spec).map_err(json_err)?,
            state: serde_json::from_str(&state).map_err(json_err)?,
            path: path.map(PathBuf::from),
            install: InstallMode::parse(&install),
            license_accepted: accepted != 0,
            last_error,
            file_stat: stat.and_then(|s| serde_json::from_str(&s).ok()),
            added_at,
            updated_at,
            footprints,
        }))
    }

    /// Inspect one model.
    pub fn get(&self, id: &ModelId) -> NanoResult<ModelRecord> {
        self.get_opt(id)?.ok_or_else(|| NanoError::NotFound { kind: "model", id: id.to_string() })
    }

    pub fn list(&self) -> NanoResult<Vec<ModelRecord>> {
        let ids: Vec<String> = {
            let conn = self.conn()?;
            let mut stmt = conn.prepare("SELECT id FROM infer_models ORDER BY id").map_err(db_err)?;
            stmt.query_map([], |r| r.get(0)).map_err(db_err)?.filter_map(|r| r.ok()).collect()
        };
        ids.into_iter().filter_map(|id| self.get_opt(&ModelId::new(id)).transpose()).collect()
    }

    /// Remove a model. Deletes the files only when Nano installed them and `delete_file`
    /// (a file, a model directory or the volumes of a `.jng` set — never anything outside
    /// the models directory and the allowed directories).
    pub fn remove(&self, id: &ModelId, delete_file: bool) -> NanoResult<()> {
        let rec = self.get(id)?;
        if delete_file && let Some(p) = &rec.spec.projector {
            self.delete_projector_file(id, p);
        }
        if delete_file
            && rec.install.owns_file()
            && let Some(p) = &rec.path
            && let Ok(c) = p.canonicalize()
            && self.inside_allowed(&c)
        {
            let set = ModelSet::scan(&c, rec.spec.format)?;
            library::delete_set_checked(self, &set)?;
        }
        self.conn()?.execute("DELETE FROM infer_models WHERE id = ?1", params![id.as_str()]).map_err(db_err)?;
        Ok(())
    }

    /// Persist a lifecycle state, enforcing the transition table.
    pub fn set_state(&self, id: &ModelId, to: &ModelState) -> NanoResult<()> {
        let rec = self.get(id)?;
        if !crate::lifecycle::can_transition(&rec.state, to) {
            return Err(NanoError::Internal(format!(
                "illegal state transition {:?} -> {:?} for `{id}`",
                rec.state, to
            )));
        }
        let err = match to {
            ModelState::Error(m) => Some(m.clone()),
            _ => rec.last_error,
        };
        self.conn()?
            .execute(
                "UPDATE infer_models SET state_json = ?2, last_error = ?3, updated_at = ?4 WHERE id = ?1",
                params![id.as_str(), serde_json::to_string(to).map_err(json_err)?, err, now_secs()],
            )
            .map_err(db_err)?;
        Ok(())
    }

    /// Record the last error without changing the state (e.g. a runtime crash).
    pub fn set_last_error(&self, id: &ModelId, msg: Option<&str>) -> NanoResult<()> {
        self.conn()?
            .execute(
                "UPDATE infer_models SET last_error = ?2, updated_at = ?3 WHERE id = ?1",
                params![id.as_str(), msg, now_secs()],
            )
            .map_err(db_err)?;
        Ok(())
    }

    pub fn accept_license(&self, id: &ModelId, accepted: bool) -> NanoResult<()> {
        let n = self
            .conn()?
            .execute(
                "UPDATE infer_models SET license_accepted = ?2, updated_at = ?3 WHERE id = ?1",
                params![id.as_str(), i64::from(accepted), now_secs()],
            )
            .map_err(db_err)?;
        if n == 0 {
            return Err(NanoError::NotFound { kind: "model", id: id.to_string() });
        }
        Ok(())
    }

    /// Merge a measurement into the stored footprint for `limits_key`.
    pub fn record_footprint(&self, id: &ModelId, limits_key: &str, m: MeasuredFootprint) -> NanoResult<()> {
        let merged = match self.measured_footprint(id, limits_key)? {
            Some(old) => old.merge(m),
            None => MeasuredFootprint { samples: m.samples.max(1), ..m },
        };
        self.conn()?
            .execute(
                "INSERT INTO infer_footprints (model_id, limits_key, measured_json, measured_at) VALUES (?1, ?2, ?3, ?4)
                 ON CONFLICT(model_id, limits_key) DO UPDATE SET measured_json = ?3, measured_at = ?4",
                params![id.as_str(), limits_key, serde_json::to_string(&merged).map_err(json_err)?, now_secs()],
            )
            .map_err(db_err)?;
        Ok(())
    }

    pub fn measured_footprint(&self, id: &ModelId, limits_key: &str) -> NanoResult<Option<MeasuredFootprint>> {
        let j: Option<String> = self
            .conn()?
            .query_row(
                "SELECT measured_json FROM infer_footprints WHERE model_id = ?1 AND limits_key = ?2",
                params![id.as_str(), limits_key],
                |r| r.get(0),
            )
            .optional()
            .map_err(db_err)?;
        Ok(j.and_then(|j| serde_json::from_str(&j).ok()))
    }

    /// Path of a local model, with containment re-checked (symlink swaps are caught).
    pub fn resolve_local_path(&self, rec: &ModelRecord) -> NanoResult<PathBuf> {
        let p =
            rec.path.as_ref().ok_or_else(|| NanoError::Unsupported(format!("`{}` has no local file", rec.spec.id)))?;
        let c = p
            .canonicalize()
            .map_err(|e| NanoError::NotFound { kind: "model file", id: format!("{}: {e}", p.display()) })?;
        if &c != p && !self.inside_allowed(&c) {
            return Err(NanoError::PermissionDenied(format!(
                "{} now resolves to {}, outside the allowed directories",
                p.display(),
                c.display()
            )));
        }
        if rec.install.owns_file() && !self.inside_allowed(&c) {
            return Err(NanoError::PermissionDenied(format!(
                "{} left the models directory and the allowed directories",
                c.display()
            )));
        }
        if rec.install == InstallMode::InPlace && !self.inside_allowed(&c) {
            return Err(NanoError::PermissionDenied(format!("{} is outside the allowed directories", c.display())));
        }
        Ok(c)
    }

    /// Check the weights against the stored SHA-256. On mismatch the model goes to
    /// `Error` and `Integrity` is returned; loading must then be refused.
    pub fn verify(&self, id: &ModelId, policy: VerifyPolicy) -> NanoResult<()> {
        let rec = self.get(id)?;
        if rec.install == InstallMode::Endpoint {
            return Ok(());
        }
        let expected = rec.spec.sha256.clone().ok_or_else(|| NanoError::Integrity(format!("`{id}` has no sha256")))?;
        let path = self.resolve_local_path(&rec)?;
        let (stat, set) = if !rec.spec.format.runtime_pending() {
            (FileStat::of(&path)?, None)
        } else {
            let set = ModelSet::scan(&path, rec.spec.format)?;
            let files: Vec<PathBuf> = set.files.iter().map(|(_, p)| p.clone()).collect();
            (FileStat::of_set(&files)?, Some(set))
        };
        if policy == VerifyPolicy::Stat && rec.file_stat == Some(stat) {
            return Ok(());
        }
        let actual = match &set {
            None => sha256_file(&path)?,
            Some(set) => {
                let mut hashes = std::collections::BTreeMap::new();
                for (rel, p) in &set.files {
                    hashes.insert(rel.clone(), sha256_file(p)?);
                }
                library::combined_sha(&hashes)
            }
        };
        if actual != expected {
            let msg = format!("sha256 mismatch for `{id}`: expected {expected}, got {actual}");
            let _ = self.force_state(id, &ModelState::Error(msg.clone()));
            return Err(NanoError::Integrity(msg));
        }
        self.conn()?
            .execute(
                "UPDATE infer_models SET file_stat_json = ?2, updated_at = ?3 WHERE id = ?1",
                params![id.as_str(), serde_json::to_string(&stat).map_err(json_err)?, now_secs()],
            )
            .map_err(db_err)?;
        Ok(())
    }

    /// Set a state without the transition check (integrity failures, admin reset).
    pub fn force_state(&self, id: &ModelId, to: &ModelState) -> NanoResult<()> {
        let err = match to {
            ModelState::Error(m) => Some(m.clone()),
            _ => None,
        };
        self.conn()?
            .execute(
                "UPDATE infer_models SET state_json = ?2, last_error = COALESCE(?3, last_error), updated_at = ?4 WHERE id = ?1",
                params![id.as_str(), serde_json::to_string(to).map_err(json_err)?, err, now_secs()],
            )
            .map_err(db_err)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::llama_like_gguf as llama_like;

    fn setup() -> (tempfile::TempDir, ModelRegistry, PathBuf) {
        let tmp = tempfile::tempdir().unwrap();
        let models = tmp.path().join("models");
        let outside = tmp.path().join("downloads");
        std::fs::create_dir_all(&outside).unwrap();
        let src = outside.join("Tiny Llama Q4_K_M.gguf");
        std::fs::write(&src, llama_like()).unwrap();
        let reg = ModelRegistry::open(&tmp.path().join("nano.db"), &models, &[]).unwrap();
        (tmp, reg, src)
    }

    #[test]
    fn copy_import_hashes_and_builds_spec() {
        let (_tmp, reg, src) = setup();
        let rec = reg.add_local(&src, &ImportOptions::default()).unwrap();
        assert_eq!(rec.spec.id.as_str(), "tiny-llama-q4_k_m");
        assert_eq!(rec.install, InstallMode::Copied);
        assert_eq!(rec.state, ModelState::Ready);
        assert_eq!(rec.spec.sha256.as_deref(), Some(sha256_file(&src).unwrap().as_str()));
        assert_eq!(rec.spec.architecture.as_deref(), Some("llama"));
        assert_eq!(rec.spec.quantization.as_deref(), Some("Q4_K_M"));
        assert!(rec.spec.has(Capability::Chat) && rec.spec.has(Capability::Tokenize));
        assert_eq!(rec.spec.license.as_ref().unwrap().spdx.as_deref(), Some("Apache-2.0"));
        let p = rec.path.unwrap();
        assert!(p.starts_with(reg.models_dir()));
        assert_eq!(p.file_name().unwrap(), "Tiny_Llama_Q4_K_M.gguf");
        assert!(src.exists(), "copy keeps the original");
        assert_eq!(reg.list().unwrap().len(), 1);
        // Duplicate id refused.
        assert!(reg.add_local(&src, &ImportOptions::default()).is_err());
    }

    #[test]
    fn expected_sha_mismatch_is_integrity_error() {
        let (_tmp, reg, src) = setup();
        let opts = ImportOptions { expected_sha256: Some("0".repeat(64)), ..Default::default() };
        assert!(matches!(reg.add_local(&src, &opts), Err(NanoError::Integrity(_))));
        assert!(reg.list().unwrap().is_empty());
        assert_eq!(std::fs::read_dir(reg.models_dir()).unwrap().count(), 0, "no partial file left");
    }

    #[test]
    fn in_place_only_inside_allowed_dirs() {
        let (tmp, reg, src) = setup();
        let opts = ImportOptions { mode: ImportMode::InPlace, ..Default::default() };
        assert!(matches!(reg.add_local(&src, &opts), Err(NanoError::PermissionDenied(_))));
        let reg2 = ModelRegistry::open_in_memory(&tmp.path().join("models"), &[tmp.path().join("downloads")]).unwrap();
        let rec = reg2.add_local(&src, &opts).unwrap();
        assert_eq!(rec.install, InstallMode::InPlace);
        assert_eq!(rec.path.as_deref(), Some(src.canonicalize().unwrap().as_path()));
        // Restricted sources also apply to copies.
        let restricted = ImportOptions { restrict_sources: true, id: Some("x".into()), ..Default::default() };
        assert!(matches!(reg.add_local(&src, &restricted), Err(NanoError::PermissionDenied(_))));
    }

    #[cfg(unix)]
    #[test]
    fn symlink_escape_is_caught() {
        let (tmp, reg, src) = setup();
        // A symlink inside models_dir pointing outside: canonicalized → outside → refused in place.
        let link = reg.models_dir().join("evil.gguf");
        std::os::unix::fs::symlink(&src, &link).unwrap();
        let opts = ImportOptions { mode: ImportMode::InPlace, ..Default::default() };
        assert!(matches!(reg.add_local(&link, &opts), Err(NanoError::PermissionDenied(_))));
        // Registered in place, then swapped for a symlink to outside: resolve refuses.
        let inside = reg.models_dir().join("ok.gguf");
        std::fs::copy(&src, &inside).unwrap();
        let rec = reg.add_local(&inside, &ImportOptions { mode: ImportMode::InPlace, ..Default::default() }).unwrap();
        std::fs::remove_file(&inside).unwrap();
        std::os::unix::fs::symlink(&src, &inside).unwrap();
        assert!(matches!(reg.resolve_local_path(&rec), Err(NanoError::PermissionDenied(_))));
        drop(tmp);
    }

    #[test]
    fn non_gguf_is_rejected() {
        let (tmp, reg, _src) = setup();
        let bad = tmp.path().join("downloads").join("x.gguf");
        std::fs::write(&bad, b"definitely not gguf").unwrap();
        assert!(matches!(reg.add_local(&bad, &ImportOptions::default()), Err(NanoError::InvalidInput(_))));
        assert!(reg.add_local(tmp.path(), &ImportOptions::default()).is_err());
    }

    #[test]
    fn verify_detects_tampering() {
        let (_tmp, reg, src) = setup();
        let rec = reg.add_local(&src, &ImportOptions::default()).unwrap();
        let id = rec.spec.id.clone();
        reg.verify(&id, VerifyPolicy::Stat).unwrap();
        reg.verify(&id, VerifyPolicy::Full).unwrap();
        let path = rec.path.unwrap();
        let mut bytes = std::fs::read(&path).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0xff;
        std::fs::write(&path, bytes).unwrap();
        assert!(matches!(reg.verify(&id, VerifyPolicy::Full), Err(NanoError::Integrity(_))));
        assert!(matches!(reg.get(&id).unwrap().state, ModelState::Error(_)));
    }

    #[test]
    fn license_gate_and_footprints() {
        let (_tmp, reg, src) = setup();
        let opts = ImportOptions {
            license: Some(License { spdx: None, name: "Gemma Terms of Use".into(), requires_acceptance: true }),
            ..Default::default()
        };
        let rec = reg.add_local(&src, &opts).unwrap();
        assert!(matches!(rec.check_license(), Err(NanoError::PermissionDenied(_))));
        reg.accept_license(&rec.spec.id, true).unwrap();
        assert!(reg.get(&rec.spec.id).unwrap().check_license().is_ok());

        let m = MeasuredFootprint { rss_after_load_bytes: 10, peak_rss_bytes: 20, samples: 1, ..Default::default() };
        reg.record_footprint(&rec.spec.id, "k", m).unwrap();
        reg.record_footprint(&rec.spec.id, "k", MeasuredFootprint { peak_rss_bytes: 30, samples: 1, ..m }).unwrap();
        let got = reg.measured_footprint(&rec.spec.id, "k").unwrap().unwrap();
        assert_eq!((got.peak_rss_bytes, got.samples), (30, 2));
        assert_eq!(reg.get(&rec.spec.id).unwrap().footprints.len(), 1);
        reg.remove(&rec.spec.id, true).unwrap();
        assert!(matches!(reg.get(&rec.spec.id), Err(NanoError::NotFound { .. })));
        assert!(!rec.path.unwrap().exists(), "owned copy deleted");
    }

    #[test]
    fn endpoint_models_and_state_transitions() {
        let (_tmp, reg, _src) = setup();
        let p = ProviderConfig {
            name: "ollama".into(),
            base_url: "http://127.0.0.1:11434/v1".into(),
            api_key_env: None,
            models: vec![],
        };
        let rec = reg.register_endpoint(&p, "qwen3:0.6b").unwrap();
        assert_eq!(rec.spec.id.as_str(), "ollama/qwen3:0.6b");
        assert_eq!(rec.install, InstallMode::Endpoint);
        assert!(reg.register_endpoint(&p, "../etc").is_err());
        let id = rec.spec.id;
        reg.set_state(&id, &ModelState::Error("boom".into())).unwrap();
        assert_eq!(reg.get(&id).unwrap().last_error.as_deref(), Some("boom"));
        // Ready → Busy is not a legal persisted transition.
        reg.set_state(&id, &ModelState::Ready).unwrap();
        assert!(reg.set_state(&id, &ModelState::Busy).is_err());
    }

    #[test]
    fn ids_are_validated() {
        assert!(validate_id("qwen3-0.6b-q4_k_m", false).is_ok());
        for bad in ["", "../x", "a/b", ".hidden", "a b", &"x".repeat(129)] {
            assert!(validate_id(bad, false).is_err(), "{bad}");
        }
        assert!(validate_id("p/m:tag", true).is_ok());
        assert!(validate_id("p/../m", true).is_err());
        assert_eq!(id_from_file_name(Path::new("/x/Qwen3.5 0.8B--Q4_K_M.gguf")), "qwen3.5-0.8b-q4_k_m");
    }
}
