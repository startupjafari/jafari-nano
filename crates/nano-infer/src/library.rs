//! Model library (ТЗ-3 §19–§20): multi-format file sets, per-model extras (provenance,
//! license identification, file hashes), license decisions and library operations —
//! rename, clone, move, export, list files — on top of [`ModelRegistry`].
//!
//! Original weights are never modified: every operation reads them, copies them, or moves
//! them as a whole (rename, or copy + verify + delete when crossing filesystems).

use crate::registry::{
    FileStat, ImportMode, InstallMode, ModelRecord, ModelRegistry, db_err, hex, json_err, now_secs, validate_id,
};
use crate::{gguf, license};
use nano_core::{Capability, License, ModelFormat, ModelId, ModelSource, ModelSpec, NanoError, NanoResult};
use nano_license::{Acceptance, Identified, LicenseRecord, Operation, Provenance, Source, UseContext};
use nano_tensor::{HfConfig, SafetensorsModel};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Files of one directory model, at most.
pub const MAX_SET_FILES: usize = 4096;
/// Directory entries looked at while scanning a model directory, at most.
const MAX_SCAN_ENTRIES: usize = 20_000;
/// `config.json` larger than this is not a model config.
const MAX_CONFIG_BYTES: u64 = 4 << 20;
const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const JNG_MAGIC: &[u8; 8] = b"\x89JNG\r\n\x1a\n";

/// The files that make up one model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelSet {
    pub format: ModelFormat,
    /// What the registry records as the model path: the GGUF file, the model directory
    /// (safetensors) or the first `.jng` volume.
    pub main: PathBuf,
    /// `(relative name, absolute path)`, sorted by name. Relative to the directory of the
    /// model (safetensors) or of the file (GGUF, `.jng`).
    pub files: Vec<(String, PathBuf)>,
}

fn magic(path: &Path, n: usize) -> Vec<u8> {
    use std::io::Read;
    let mut buf = vec![0u8; n];
    match std::fs::File::open(path).and_then(|mut f| f.read_exact(&mut buf)) {
        Ok(()) => buf,
        Err(_) => Vec::new(),
    }
}

fn file_name(p: &Path) -> String {
    p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

fn ext_is(p: &Path, ext: &str) -> bool {
    p.extension().is_some_and(|e| e.eq_ignore_ascii_case(ext))
}

/// Plain, non-hidden regular files directly in `dir` (symlinks followed), sorted.
fn dir_files(dir: &Path) -> NanoResult<Vec<(String, PathBuf)>> {
    let mut out = Vec::new();
    for (seen, e) in std::fs::read_dir(dir)?.enumerate() {
        if seen >= MAX_SCAN_ENTRIES {
            return Err(NanoError::ResourceExhausted(format!(
                "{} has more than {MAX_SCAN_ENTRIES} entries",
                dir.display()
            )));
        }
        let e = e?;
        let name = e.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') {
            continue;
        }
        let p = e.path();
        if std::fs::metadata(&p).is_ok_and(|m| m.is_file()) {
            out.push((name, p));
        }
    }
    if out.len() > MAX_SET_FILES {
        return Err(NanoError::ResourceExhausted(format!("{} has more than {MAX_SET_FILES} files", dir.display())));
    }
    out.sort();
    Ok(out)
}

fn jng_volumes(first: &Path) -> NanoResult<Vec<(String, PathBuf)>> {
    let reader = nano_jng::JngReader::open(first)?;
    Ok(reader.volume_paths().into_iter().map(|p| (file_name(p), p.to_path_buf())).collect())
}

impl ModelSet {
    /// Detect the format of `path` (a canonical path) and validate its headers.
    pub fn detect(path: &Path, want: Option<ModelFormat>) -> NanoResult<ModelSet> {
        let md = std::fs::metadata(path)?;
        let format = if md.is_dir() {
            let files = dir_files(path)?;
            let has = |ext: &str| files.iter().any(|(n, _)| ext_is(Path::new(n), ext));
            let ggufs: Vec<&PathBuf> = files
                .iter()
                .filter(|(n, _)| ext_is(Path::new(n), "gguf") && !n.to_ascii_lowercase().contains("mmproj"))
                .map(|(_, p)| p)
                // Projectors are recognised by content too (any file name).
                .filter(|p| !crate::projector::is_projector_file(p))
                .collect();
            if files.iter().any(|(n, _)| n == "config.json") && has("safetensors") {
                ModelFormat::Safetensors
            } else if has("jng") {
                let firsts: Vec<&PathBuf> =
                    files.iter().filter(|(n, _)| ext_is(Path::new(n), "jng")).map(|(_, p)| p).collect();
                if firsts.len() != 1 {
                    return Err(NanoError::InvalidInput(format!(
                        "{} holds {} .jng sets; import one file",
                        path.display(),
                        firsts.len()
                    )));
                }
                return Self::scan(firsts[0], ModelFormat::Jng).and_then(|s| s.check(want));
            } else if ggufs.len() == 1 {
                return Self::scan(ggufs[0], ModelFormat::Gguf).and_then(|s| s.check(want));
            } else {
                return Err(NanoError::InvalidInput(format!(
                    "{} is not a model directory: expected config.json + *.safetensors, one .jng set or one .gguf file",
                    path.display()
                )));
            }
        } else if md.is_file() {
            let head = magic(path, 8);
            if head.starts_with(GGUF_MAGIC) || ext_is(path, "gguf") {
                ModelFormat::Gguf
            } else if head == JNG_MAGIC || ext_is(path, "jng") {
                ModelFormat::Jng
            } else if ext_is(path, "safetensors") {
                return Err(NanoError::InvalidInput(format!(
                    "{}: import the model directory (config.json + safetensors + tokenizer), not a single shard",
                    path.display()
                )));
            } else {
                return Err(NanoError::InvalidInput(format!(
                    "{} is neither a GGUF file, a .jng set nor a model directory",
                    path.display()
                )));
            }
        } else {
            return Err(NanoError::InvalidInput(format!("{} is not a regular file or directory", path.display())));
        };
        Self::scan(path, format)?.check(want)
    }

    fn check(self, want: Option<ModelFormat>) -> NanoResult<ModelSet> {
        match want {
            Some(w) if w != self.format => Err(NanoError::InvalidInput(format!(
                "{} is {}, not {}",
                self.main.display(),
                self.format.as_str(),
                w.as_str()
            ))),
            _ => Ok(self),
        }
    }

    /// The file set of a model of a known format at `main`.
    pub fn scan(main: &Path, format: ModelFormat) -> NanoResult<ModelSet> {
        let files = match format {
            ModelFormat::Safetensors => {
                if !main.is_dir() {
                    return Err(NanoError::InvalidInput(format!("{} is not a directory", main.display())));
                }
                dir_files(main)?
            }
            ModelFormat::Jng => jng_volumes(main)?,
            _ => {
                if !main.is_file() {
                    return Err(NanoError::InvalidInput(format!("{} is not a regular file", main.display())));
                }
                vec![(file_name(main), main.to_path_buf())]
            }
        };
        Ok(ModelSet { format, main: main.to_path_buf(), files })
    }

    /// Directory holding the files.
    pub fn root(&self) -> PathBuf {
        if self.format == ModelFormat::Safetensors {
            self.main.clone()
        } else {
            self.main.parent().map(Path::to_path_buf).unwrap_or_default()
        }
    }

    pub fn total_bytes(&self) -> u64 {
        self.files.iter().filter_map(|(_, p)| std::fs::metadata(p).ok()).map(|m| m.len()).sum()
    }
}

/// SHA-256 of a model: the file's own hash for one file, otherwise the SHA-256 of the
/// manifest `<sha256>  <name>\n` over all files sorted by name.
pub fn combined_sha(hashes: &BTreeMap<String, String>) -> String {
    if hashes.len() == 1 {
        return hashes.values().next().cloned().unwrap_or_default();
    }
    let mut h = Sha256::new();
    for (name, sha) in hashes {
        h.update(format!("{sha}  {name}\n").as_bytes());
    }
    hex(&h.finalize())
}

/// One file of a model, as listed by `models files`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelFile {
    pub path: String,
    pub size: u64,
    /// SHA-256 recorded when the model was registered (verified then).
    pub sha256: Option<String>,
}

/// Per-model data beside the spec (table `infer_model_extra`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct ModelExtra {
    /// Origin, files, original license text, parents and operations (nano-license).
    #[serde(default)]
    pub provenance: Option<Provenance>,
    /// Full license identification (signals, confidence, text hash).
    #[serde(default)]
    pub license: Option<Identified>,
    /// Name of the license file found next to the weights.
    #[serde(default)]
    pub license_file: Option<String>,
    #[serde(default)]
    pub files: Vec<ModelFile>,
}

pub(crate) fn write_extra(conn: &Connection, id: &ModelId, extra: &ModelExtra) -> NanoResult<()> {
    conn.execute(
        "INSERT INTO infer_model_extra (model_id, extra_json, updated_at) VALUES (?1, ?2, ?3)
         ON CONFLICT(model_id) DO UPDATE SET extra_json = ?2, updated_at = ?3",
        params![id.as_str(), serde_json::to_string(extra).map_err(json_err)?, now_secs()],
    )
    .map_err(db_err)?;
    Ok(())
}

pub(crate) fn file_list(set: &ModelSet, hashes: &BTreeMap<String, String>) -> NanoResult<Vec<ModelFile>> {
    set.files
        .iter()
        .map(|(rel, p)| {
            Ok(ModelFile { path: rel.clone(), size: std::fs::metadata(p)?.len(), sha256: hashes.get(rel).cloned() })
        })
        .collect()
}

pub(crate) fn local_provenance(
    src: &Path,
    files: &[ModelFile],
    identified: &Identified,
    license_text: Option<String>,
) -> Provenance {
    Provenance {
        source: Source::Local { path: src.display().to_string() },
        repo: None,
        revision: None,
        files: provenance_files(files),
        license: LicenseRecord::from_identified(identified, license_text),
        parents: Vec::new(),
        operations: Vec::new(),
    }
}

/// Files with a known hash, in the provenance shape.
pub fn provenance_files(files: &[ModelFile]) -> Vec<nano_license::FileRecord> {
    files
        .iter()
        .filter_map(|f| {
            f.sha256.as_ref().map(|s| nano_license::FileRecord {
                path: f.path.clone(),
                sha256: s.clone(),
                size: f.size,
            })
        })
        .collect()
}

/// Result of reading a model's metadata.
#[derive(Debug, Clone)]
pub(crate) struct BuiltSpec {
    pub spec: ModelSpec,
    pub identified: Identified,
    pub license_text: Option<String>,
    pub license_file: Option<String>,
}

fn read_config(path: &Path) -> Option<HfConfig> {
    let md = std::fs::metadata(path).ok()?;
    if md.len() > MAX_CONFIG_BYTES {
        return None;
    }
    HfConfig::from_file(path).ok()
}

fn config_facts(spec: &mut ModelSpec, cfg: &HfConfig) {
    spec.architecture = cfg.model_type.clone().or_else(|| cfg.architecture.clone());
    spec.context_length = cfg.max_position_embeddings.map(|c| c.min(u64::from(u32::MAX)) as u32);
    spec.n_layers = cfg.num_hidden_layers.map(|c| c.min(u64::from(u32::MAX)) as u32);
    // f16 KV cache, the default of every runtime here.
    spec.kv_bytes_per_token = cfg.kv_bytes_per_token(2);
}

fn base_spec(id: &ModelId, format: ModelFormat, main: &Path, sha: String, size: u64) -> ModelSpec {
    ModelSpec {
        id: id.clone(),
        display_name: id.to_string(),
        format,
        source: ModelSource::Local { path: main.to_path_buf() },
        sha256: Some(sha),
        size_bytes: Some(size),
        architecture: None,
        quantization: None,
        parameters: None,
        context_length: None,
        n_layers: None,
        kv_bytes_per_token: None,
        tier: None,
        // Capabilities are advertised only for what a backend really executes; for
        // safetensors / `.jng` the Jafari runtime decides in `build_spec`.
        capabilities: Vec::new(),
        license: None,
        projector: None,
    }
}

/// Spec + license of a placed model set.
pub(crate) fn build_spec(
    id: &ModelId,
    set: &ModelSet,
    sha: String,
    license_tag: Option<&str>,
) -> NanoResult<BuiltSpec> {
    let size = set.total_bytes();
    match set.format {
        ModelFormat::Gguf => {
            let meta = gguf::read_file(&set.main)?;
            let s = meta.summary();
            let spec = crate::registry::spec_from_gguf(id.clone(), &set.main, size, sha, &s);
            // A LICENSE file beside a GGUF is only trusted inside a model directory of
            // its own; here the GGUF metadata (+ the hub tag) decides, as before.
            let identified = license::identify(
                s.license.as_deref().or(license_tag),
                s.license_name.as_deref(),
                s.license_link.as_deref(),
                None,
            );
            let mut spec = spec;
            spec.license = Some(nano_license::to_core_license(&identified));
            Ok(BuiltSpec { spec, identified, license_text: None, license_file: None })
        }
        ModelFormat::Safetensors => {
            let dir = &set.main;
            let model = SafetensorsModel::open(dir)?;
            let mut spec = base_spec(id, ModelFormat::Safetensors, dir, sha, size);
            spec.display_name = file_name(dir);
            let mut by_dtype: BTreeMap<String, u64> = BTreeMap::new();
            for t in model.tensors() {
                *by_dtype.entry(t.dtype.safetensors_name().to_string()).or_default() += t.numel();
            }
            let params: u64 = by_dtype.values().sum();
            spec.parameters = (params > 0).then_some(params);
            spec.quantization = by_dtype.iter().max_by_key(|(_, n)| **n).map(|(d, _)| d.clone());
            if let Some(cfg) = read_config(&dir.join("config.json")) {
                config_facts(&mut spec, &cfg);
            }
            spec.capabilities = runtime_capabilities(ModelFormat::Safetensors, dir);
            let (license_file, text) = match license::read_license_file(dir) {
                Some((n, t)) => (Some(n), Some(t)),
                None => (None, None),
            };
            let tag = license_tag.map(str::to_string).or_else(|| license::card_license_tag(dir));
            let identified = license::identify(tag.as_deref(), None, None, text.as_deref());
            spec.license = Some(nano_license::to_core_license(&identified));
            Ok(BuiltSpec { spec, identified, license_text: text, license_file })
        }
        ModelFormat::Jng => {
            let reader = nano_jng::JngReader::open(&set.main)?;
            let mut spec = base_spec(id, ModelFormat::Jng, &set.main, sha, size);
            spec.display_name = set.main.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
            let params = reader.logical_params();
            spec.parameters = (params > 0).then_some(params);
            let mut codecs: BTreeMap<String, u64> = BTreeMap::new();
            for t in reader.tensors() {
                *codecs.entry(t.codec).or_default() += t.shape.iter().product::<u64>();
            }
            let main_codec = codecs.iter().max_by_key(|(_, n)| **n).map(|(c, _)| c.clone()).unwrap_or_default();
            spec.quantization = Some(format!("jng {main_codec} {:.2} bpw", reader.effective_bits_per_param()));
            if let Some(cfg) = reader
                .read_section(nano_jng::SectionKind::ARCHITECTURE, Some("config.json"))?
                .and_then(|b| String::from_utf8(b).ok())
                .and_then(|t| HfConfig::from_json(&t).ok())
            {
                config_facts(&mut spec, &cfg);
            }
            spec.capabilities = runtime_capabilities(ModelFormat::Jng, &set.main);
            let mut text = None;
            let mut license_file = None;
            for s in reader.sections() {
                if s.kind == nano_jng::SectionKind::LICENSE_TEXT
                    && s.bytes <= license::MAX_LICENSE_TEXT_BYTES
                    && let Some(b) = reader.read_section(s.kind, s.name.as_deref())?
                {
                    license_file = s.name.clone();
                    text = Some(String::from_utf8_lossy(&b).into_owned());
                    break;
                }
            }
            let manifest_tag = reader
                .read_section_json(nano_jng::SectionKind::LICENSE_MANIFEST, None)?
                .and_then(|v| v.get("license").and_then(|l| l.as_str()).map(str::to_string));
            let tag = license_tag.map(str::to_string).or(manifest_tag);
            let identified = license::identify(tag.as_deref(), None, None, text.as_deref());
            spec.license = Some(nano_license::to_core_license(&identified));
            Ok(BuiltSpec { spec, identified, license_text: text, license_file })
        }
        other => Err(NanoError::Unsupported(format!("local import of {} models", other.as_str()))),
    }
}

/// Best-effort removal of a placed set (used on a failed import).
pub(crate) fn delete_set(reg: &ModelRegistry, set: &ModelSet) {
    if let Err(e) = delete_set_checked(reg, set) {
        tracing::warn!("cannot clean up {}: {e}", set.main.display());
    }
}

/// Delete the files of an owned model set. Refuses anything outside the models directory
/// and the allowed directories, and never deletes such a directory itself.
pub(crate) fn delete_set_checked(reg: &ModelRegistry, set: &ModelSet) -> NanoResult<()> {
    let guard = |p: &Path| -> NanoResult<PathBuf> {
        let c = p.canonicalize()?;
        let is_root = c == reg.models_dir || reg.allowed_dirs.contains(&c);
        if !reg.inside_allowed(&c) || is_root {
            return Err(NanoError::PermissionDenied(format!("refusing to delete {}", c.display())));
        }
        Ok(c)
    };
    match set.format {
        ModelFormat::Safetensors => {
            let dir = guard(&set.main)?;
            std::fs::remove_dir_all(dir)?;
        }
        _ => {
            for (_, p) in &set.files {
                let c = guard(p)?;
                std::fs::remove_file(c)?;
            }
            // A per-model directory Nano created (`<models>/<id>/`) goes when it is empty.
            if let Some(parent) = set.main.parent()
                && let Ok(c) = guard(parent)
            {
                let _ = std::fs::remove_dir(c);
            }
        }
    }
    Ok(())
}

/// Sanitized directory name for a model id.
fn dir_name(id: &ModelId) -> String {
    crate::registry::id_from_file_name(Path::new(&format!("{}.x", id.as_str())))
}

/// Move or copy `files` into `staging` (created). Returns the hashes computed while
/// copying and whether the sources still exist (copy) or were renamed (move).
fn stage_files(
    files: &[(String, PathBuf)],
    staging: &Path,
    mode: ImportMode,
) -> NanoResult<(BTreeMap<String, String>, bool)> {
    std::fs::create_dir_all(staging)?;
    let mut hashes = BTreeMap::new();
    if mode == ImportMode::Move {
        let mut moved: Vec<(PathBuf, PathBuf)> = Vec::new();
        let mut ok = true;
        for (rel, src) in files {
            let dst = staging.join(rel);
            if std::fs::rename(src, &dst).is_err() {
                ok = false;
                break;
            }
            moved.push((src.clone(), dst));
        }
        if ok {
            return Ok((hashes, true));
        }
        // Different filesystem (or a failure midway): put back what moved, then copy.
        for (src, dst) in moved.into_iter().rev() {
            std::fs::rename(&dst, &src)?;
        }
    }
    for (rel, src) in files {
        let dst = staging.join(rel);
        match mode {
            ImportMode::Hardlink => {
                std::fs::hard_link(src, &dst)
                    .map_err(|e| NanoError::InvalidInput(format!("cannot hard-link (different filesystem?): {e}")))?;
            }
            _ => {
                hashes.insert(rel.clone(), crate::registry::copy_hashing(src, &dst)?);
            }
        }
    }
    Ok((hashes, false))
}

impl ModelRegistry {
    /// Copy / link / move a set into the models directory (`mode` is not `InPlace`).
    pub(crate) fn place(
        &self,
        set: &ModelSet,
        id: &ModelId,
        mode: ImportMode,
    ) -> NanoResult<(ModelSet, BTreeMap<String, String>, InstallMode)> {
        if set.format == ModelFormat::Gguf {
            // Single file: the original layout `<models>/<sanitized name>.gguf`.
            let target = self.target_path(&set.main, id)?;
            if target.exists() {
                let existing = target.canonicalize()?;
                if existing == set.main {
                    return Ok((set.clone(), BTreeMap::new(), InstallMode::InPlace));
                }
                return Err(NanoError::InvalidInput(format!(
                    "{} already exists in the models directory",
                    target.display()
                )));
            }
            let (sha, install) = self.install(&set.main, &target, mode)?;
            let placed = ModelSet::scan(&target, ModelFormat::Gguf)?;
            let mut h = BTreeMap::new();
            h.insert(file_name(&target), sha);
            return Ok((placed, h, install));
        }
        let target_dir = self.models_dir.join(dir_name(id));
        if set.root() == target_dir {
            return Ok((set.clone(), BTreeMap::new(), InstallMode::InPlace));
        }
        let (placed, hashes) = self.place_set_in(set, &target_dir, mode)?;
        let install = match mode {
            ImportMode::Copy => InstallMode::Copied,
            ImportMode::Hardlink => InstallMode::Hardlinked,
            _ => InstallMode::Moved,
        };
        Ok((placed, hashes, install))
    }

    /// Stage `set` in `<parent of target_dir>/.partial-<uuid>` and rename it to
    /// `target_dir` (atomic on one filesystem). Removes the sources of a cross-device move
    /// only after the copy is in place.
    pub(crate) fn place_set_in(
        &self,
        set: &ModelSet,
        target_dir: &Path,
        mode: ImportMode,
    ) -> NanoResult<(ModelSet, BTreeMap<String, String>)> {
        if target_dir.exists() {
            return Err(NanoError::InvalidInput(format!("{} already exists", target_dir.display())));
        }
        let parent = target_dir
            .parent()
            .ok_or_else(|| NanoError::InvalidInput(format!("{} has no parent", target_dir.display())))?;
        std::fs::create_dir_all(parent)?;
        // Whole-directory rename first: the cheapest move, and the source disappears at once.
        if mode == ImportMode::Move
            && set.format == ModelFormat::Safetensors
            && std::fs::rename(&set.main, target_dir).is_ok()
        {
            return Ok((ModelSet::scan(target_dir, set.format)?, BTreeMap::new()));
        }
        let staging = parent.join(format!(".partial-{}", uuid::Uuid::new_v4().simple()));
        let staged = stage_files(&set.files, &staging, mode);
        let (hashes, renamed) = match staged {
            Ok(v) => v,
            Err(e) => {
                let _ = std::fs::remove_dir_all(&staging);
                return Err(e);
            }
        };
        if let Err(e) = std::fs::rename(&staging, target_dir) {
            if renamed {
                // Put the moved files back where they were.
                for (rel, src) in &set.files {
                    let _ = std::fs::rename(staging.join(rel), src);
                }
            }
            let _ = std::fs::remove_dir_all(&staging);
            return Err(e.into());
        }
        if mode == ImportMode::Move && !renamed {
            for (_, src) in &set.files {
                std::fs::remove_file(src)?;
            }
        }
        if mode == ImportMode::Move && set.format == ModelFormat::Safetensors {
            // Empty after the move (non-model files, if any, stay with the user).
            let _ = std::fs::remove_dir(&set.main);
        }
        let main = match set.format {
            ModelFormat::Safetensors => target_dir.to_path_buf(),
            _ => target_dir.join(file_name(&set.main)),
        };
        Ok((ModelSet::scan(&main, set.format)?, hashes))
    }

    /// Per-model extras, if recorded (models registered before the platform have none).
    pub fn extra(&self, id: &ModelId) -> NanoResult<Option<ModelExtra>> {
        let j: Option<String> = self
            .conn()?
            .query_row("SELECT extra_json FROM infer_model_extra WHERE model_id = ?1", params![id.as_str()], |r| {
                r.get(0)
            })
            .optional()
            .map_err(db_err)?;
        Ok(j.and_then(|j| serde_json::from_str(&j).ok()))
    }

    pub fn set_extra(&self, id: &ModelId, extra: &ModelExtra) -> NanoResult<()> {
        self.get(id)?;
        let conn = self.conn()?;
        write_extra(&conn, id, extra)
    }

    /// License identification of a model: recorded at import, else re-derived from the
    /// coarse registry license (models registered before the platform).
    pub fn identified(&self, rec: &ModelRecord) -> NanoResult<Identified> {
        if let Some(i) = self.extra(&rec.spec.id)?.and_then(|e| e.license) {
            return Ok(i);
        }
        let l = rec.spec.license.as_ref();
        Ok(license::identify(l.and_then(|l| l.spdx.as_deref()), l.map(|l| l.name.as_str()), None, None))
    }

    /// Key of stored license decisions for this model: the license text hash or the
    /// license id hash; for an unknown/ambiguous license without a text, the model's own
    /// SHA-256 (so one "yes" never covers every unknown license).
    pub fn license_key(&self, rec: &ModelRecord) -> NanoResult<String> {
        let identified = self.identified(rec)?;
        Ok(identified.license_hash().unwrap_or_else(|| {
            format!("model-sha256:{}", rec.spec.sha256.clone().unwrap_or_else(|| rec.spec.id.to_string()))
        }))
    }

    /// Store a license decision. A `LocalUse` decision for a model also lifts its load
    /// gate (`license_accepted`, TD-004).
    pub fn add_acceptance(&self, model: Option<&ModelId>, a: &Acceptance) -> NanoResult<()> {
        if a.license_hash.is_empty() || a.license_hash.len() > 200 {
            return Err(NanoError::InvalidInput("license key must be 1..=200 characters".into()));
        }
        self.conn()?
            .execute(
                "INSERT INTO infer_license_acceptances
                     (license_hash, operation, context_json, model_id, accepted_at, accepted_by)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)
                 ON CONFLICT(license_hash, operation, context_json)
                 DO UPDATE SET model_id = ?4, accepted_at = ?5, accepted_by = ?6",
                params![
                    a.license_hash,
                    a.operation.key(),
                    serde_json::to_string(&a.context).map_err(json_err)?,
                    model.map(ModelId::as_str),
                    a.accepted_at as i64,
                    a.by
                ],
            )
            .map_err(db_err)?;
        if a.operation == Operation::LocalUse
            && let Some(id) = model
        {
            self.accept_license(id, true)?;
        }
        Ok(())
    }

    /// Every stored decision.
    pub fn acceptances(&self) -> NanoResult<Vec<Acceptance>> {
        let conn = self.conn()?;
        let mut stmt = conn
            .prepare(
                "SELECT license_hash, operation, context_json, accepted_at, accepted_by
                 FROM infer_license_acceptances ORDER BY accepted_at",
            )
            .map_err(db_err)?;
        let rows = stmt
            .query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, i64>(3)?,
                    r.get::<_, String>(4)?,
                ))
            })
            .map_err(db_err)?;
        let mut out = Vec::new();
        for row in rows {
            let (license_hash, op, ctx, at, by) = row.map_err(db_err)?;
            let Some(operation) = Operation::ALL.into_iter().find(|o| o.key() == op) else { continue };
            let context: UseContext = serde_json::from_str(&ctx).unwrap_or_default();
            out.push(Acceptance { license_hash, operation, context, accepted_at: at.max(0) as u64, by });
        }
        Ok(out)
    }

    /// Change the display name (the id and the files stay).
    pub fn rename(&self, id: &ModelId, display_name: &str) -> NanoResult<ModelRecord> {
        let name = display_name.trim();
        if name.is_empty() || name.chars().count() > 200 || name.chars().any(char::is_control) {
            return Err(NanoError::InvalidInput("display name must be 1..=200 printable characters".into()));
        }
        let mut rec = self.get(id)?;
        rec.spec.display_name = name.to_string();
        self.update_spec(id, &rec.spec)?;
        self.get(id)
    }

    pub(crate) fn update_spec(&self, id: &ModelId, spec: &ModelSpec) -> NanoResult<()> {
        self.conn()?
            .execute(
                "UPDATE infer_models SET spec_json = ?2, updated_at = ?3 WHERE id = ?1",
                params![id.as_str(), serde_json::to_string(spec).map_err(json_err)?, now_secs()],
            )
            .map_err(db_err)?;
        Ok(())
    }

    fn local_set(&self, rec: &ModelRecord) -> NanoResult<ModelSet> {
        let path = self.resolve_local_path(rec)?;
        ModelSet::scan(&path, rec.spec.format)
    }

    /// Files of a local model with their current size and the hash recorded at import.
    pub fn files(&self, id: &ModelId) -> NanoResult<Vec<ModelFile>> {
        let rec = self.get(id)?;
        let set = self.local_set(&rec)?;
        let recorded: BTreeMap<String, String> = self
            .extra(id)?
            .map(|e| e.files.into_iter().filter_map(|f| f.sha256.map(|s| (f.path, s))).collect())
            .unwrap_or_default();
        file_list(&set, &recorded)
    }

    /// Copy the weights to a new model `new_id` in the models directory. The copy is
    /// hashed while written and must equal the original.
    pub fn clone_model(&self, id: &ModelId, new_id: &ModelId, display_name: Option<&str>) -> NanoResult<ModelRecord> {
        validate_id(new_id.as_str(), false)?;
        if self.get_opt(new_id)?.is_some() {
            return Err(NanoError::InvalidInput(format!("model `{new_id}` is already registered")));
        }
        let rec = self.get(id)?;
        if rec.install == InstallMode::Endpoint {
            return Err(NanoError::Unsupported(format!("`{id}` has no local files to clone")));
        }
        let set = self.local_set(&rec)?;
        let (placed, hashes) = if set.format == ModelFormat::Gguf {
            let target = self.models_dir.join(format!("{}.gguf", dir_name(new_id)));
            if target.exists() {
                return Err(NanoError::InvalidInput(format!("{} already exists", target.display())));
            }
            let (sha, _) = self.install(&set.main, &target, ImportMode::Copy)?;
            let mut h = BTreeMap::new();
            h.insert(file_name(&target), sha);
            (ModelSet::scan(&target, ModelFormat::Gguf)?, h)
        } else {
            self.place_set_in(&set, &self.models_dir.join(dir_name(new_id)), ImportMode::Copy)?
        };
        let sha = combined_sha(&hashes);
        // A multi-file copy keeps its names, so the manifest hash must match exactly.
        if set.format != ModelFormat::Gguf && rec.spec.sha256.as_deref() != Some(sha.as_str()) {
            delete_set(self, &placed);
            return Err(NanoError::Integrity(format!(
                "copy of `{id}` differs from the registered hash (expected {:?}, got {sha})",
                rec.spec.sha256
            )));
        }
        let mut spec = rec.spec.clone();
        spec.id = new_id.clone();
        spec.display_name =
            display_name.map(str::to_string).unwrap_or_else(|| format!("{} (copy)", rec.spec.display_name));
        spec.source = ModelSource::Local { path: placed.main.clone() };
        spec.sha256 = Some(sha.clone());
        let files: Vec<PathBuf> = placed.files.iter().map(|(_, p)| p.clone()).collect();
        let stat =
            if placed.format == ModelFormat::Gguf { FileStat::of(&placed.main)? } else { FileStat::of_set(&files)? };
        let mut extra = self.extra(id)?.unwrap_or_default();
        extra.files = file_list(&placed, &hashes)?;
        let ts = now_secs();
        let conn = self.conn()?;
        conn.execute(
            "INSERT INTO infer_models (id, spec_json, state_json, sha256, path, install, file_stat_json,
                 license_accepted, last_error, added_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, NULL, ?9, ?9)",
            params![
                new_id.as_str(),
                serde_json::to_string(&spec).map_err(json_err)?,
                serde_json::to_string(&nano_core::ModelState::Ready).map_err(json_err)?,
                sha,
                placed.main.display().to_string(),
                InstallMode::Copied.as_str(),
                serde_json::to_string(&stat).map_err(json_err)?,
                i64::from(rec.license_accepted),
                ts
            ],
        )
        .map_err(db_err)?;
        write_extra(&conn, new_id, &extra)?;
        drop(conn);
        self.get(new_id)
    }

    /// Move a model's files into `dest_dir` (another directory or drive). `dest_dir` must
    /// lie inside the models directory or an allowed directory. Same filesystem: one
    /// rename; otherwise copy (hashed) + compare + delete the old files. The registry is
    /// updated only after the new copy is complete.
    pub fn move_model(&self, id: &ModelId, dest_dir: &Path) -> NanoResult<ModelRecord> {
        let rec = self.get(id)?;
        if rec.install == InstallMode::Endpoint {
            return Err(NanoError::Unsupported(format!("`{id}` has no local files to move")));
        }
        // Checked before anything is created: a refused move leaves no directory behind.
        let planned = resolve_new_dir(dest_dir)?;
        if !self.inside_allowed(&planned) {
            return Err(NanoError::PermissionDenied(format!(
                "{} is outside the models directory and the allowed directories (inference.allowed_dirs)",
                planned.display()
            )));
        }
        std::fs::create_dir_all(dest_dir)?;
        let dest = dest_dir.canonicalize()?;
        if !self.inside_allowed(&dest) {
            return Err(NanoError::PermissionDenied(format!(
                "{} is outside the models directory and the allowed directories (inference.allowed_dirs)",
                dest.display()
            )));
        }
        let set = self.local_set(&rec)?;
        let (placed, _hashes) = match set.format {
            ModelFormat::Safetensors => self.place_set_in(&set, &dest.join(file_name(&set.main)), ImportMode::Move)?,
            ModelFormat::Gguf => {
                let target = dest.join(file_name(&set.main));
                if target.exists() {
                    return Err(NanoError::InvalidInput(format!("{} already exists", target.display())));
                }
                if std::fs::rename(&set.main, &target).is_err() {
                    let tmp = dest.join(format!(".partial-{}", uuid::Uuid::new_v4().simple()));
                    let sha = crate::registry::copy_hashing(&set.main, &tmp).inspect_err(|_| {
                        let _ = std::fs::remove_file(&tmp);
                    })?;
                    if rec.spec.sha256.as_deref() != Some(sha.as_str()) {
                        let _ = std::fs::remove_file(&tmp);
                        return Err(NanoError::Integrity(format!("`{id}` does not match its registered hash")));
                    }
                    std::fs::rename(&tmp, &target)?;
                    std::fs::remove_file(&set.main)?;
                }
                (ModelSet::scan(&target, ModelFormat::Gguf)?, BTreeMap::new())
            }
            _ => {
                // `.jng` volumes go together into `<dest>/<model dir>/` when Nano made the
                // directory, else next to each other in `dest`.
                let old_parent = set.root();
                let owned_dir = rec.install.owns_file() && old_parent.parent() == Some(self.models_dir.as_path());
                let target_dir = if owned_dir { dest.join(file_name(&old_parent)) } else { dest.clone() };
                if owned_dir {
                    self.place_set_in(&set, &target_dir, ImportMode::Move)?
                } else {
                    for (rel, src) in &set.files {
                        let t = target_dir.join(rel);
                        if t.exists() {
                            return Err(NanoError::InvalidInput(format!("{} already exists", t.display())));
                        }
                        if std::fs::rename(src, &t).is_err() {
                            crate::registry::copy_hashing(src, &t)?;
                            std::fs::remove_file(src)?;
                        }
                    }
                    (ModelSet::scan(&target_dir.join(file_name(&set.main)), ModelFormat::Jng)?, BTreeMap::new())
                }
            }
        };
        if set.format == ModelFormat::Jng
            && let Some(p) = set.main.parent()
            && p.parent() == Some(self.models_dir.as_path())
        {
            let _ = std::fs::remove_dir(p);
        }
        let mut spec = rec.spec.clone();
        spec.source = ModelSource::Local { path: placed.main.clone() };
        let files: Vec<PathBuf> = placed.files.iter().map(|(_, p)| p.clone()).collect();
        let stat =
            if placed.format == ModelFormat::Gguf { FileStat::of(&placed.main)? } else { FileStat::of_set(&files)? };
        self.conn()?
            .execute(
                "UPDATE infer_models SET spec_json = ?2, path = ?3, file_stat_json = ?4, updated_at = ?5 WHERE id = ?1",
                params![
                    id.as_str(),
                    serde_json::to_string(&spec).map_err(json_err)?,
                    placed.main.display().to_string(),
                    serde_json::to_string(&stat).map_err(json_err)?,
                    now_secs()
                ],
            )
            .map_err(db_err)?;
        self.get(id)
    }

    /// Copy a model out to `dest_dir/<id>/` (never overwriting). With `as_safetensors`, a
    /// `.jng` model is decoded to one `model.safetensors` (dtypes of the source) plus its
    /// config, tokenizer, license and card files. Returns the files written.
    pub fn export_model(&self, id: &ModelId, dest_dir: &Path, as_safetensors: bool) -> NanoResult<Vec<PathBuf>> {
        let rec = self.get(id)?;
        if rec.install == InstallMode::Endpoint {
            return Err(NanoError::Unsupported(format!("`{id}` has no local files to export")));
        }
        let set = self.local_set(&rec)?;
        let out = dest_dir.join(dir_name(id));
        if out.exists() {
            return Err(NanoError::InvalidInput(format!("{} already exists", out.display())));
        }
        let staging = dest_dir.join(format!(".partial-{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&staging)?;
        let result = (|| -> NanoResult<()> {
            if as_safetensors {
                if set.format != ModelFormat::Jng {
                    return Err(NanoError::InvalidInput(format!(
                        "`{id}` is {}, only .jng models are exported as safetensors",
                        set.format.as_str()
                    )));
                }
                let reader = nano_jng::JngReader::open(&set.main)?;
                nano_jng::jng_to_safetensors(
                    &reader,
                    &staging.join("model.safetensors"),
                    nano_jng::OutputDType::Source,
                )?;
                nano_jng::export_model_files(&reader, &staging)?;
            } else {
                for (rel, src) in &set.files {
                    crate::registry::copy_hashing(src, &staging.join(rel))?;
                }
            }
            Ok(())
        })();
        if let Err(e) = result {
            let _ = std::fs::remove_dir_all(&staging);
            return Err(e);
        }
        std::fs::rename(&staging, &out)?;
        let mut written: Vec<PathBuf> = std::fs::read_dir(&out)?.filter_map(|e| e.ok()).map(|e| e.path()).collect();
        written.sort();
        Ok(written)
    }

    /// Register a model built from others (merge, conversion) that is already in its
    /// final place.
    pub fn add_derived(
        &self,
        main: &Path,
        id: &ModelId,
        display_name: Option<String>,
        provenance: Provenance,
        license: Option<License>,
    ) -> NanoResult<ModelRecord> {
        let opts = crate::registry::ImportOptions {
            id: Some(id.clone()),
            mode: ImportMode::InPlace,
            display_name,
            license,
            adopt_as: Some(InstallMode::Derived),
            provenance: Some(provenance),
            ..Default::default()
        };
        self.add_local(main, &opts)
    }
}

/// Capability list helper for callers that show what a model can do today.
pub fn runnable_capabilities(spec: &ModelSpec) -> &[Capability] {
    if spec.runtime_pending() { &[] } else { &spec.capabilities }
}

/// What the Jafari runtime can do with a safetensors directory / `.jng` set; empty when it
/// does not run it (the reason is logged and shown by the compatibility report).
fn runtime_capabilities(format: ModelFormat, path: &Path) -> Vec<Capability> {
    match crate::neural::model_capabilities(format, path) {
        Ok(caps) => caps,
        Err(why) => {
            tracing::debug!(path = %path.display(), %why, "not runnable on the Jafari runtime");
            Vec::new()
        }
    }
}

impl ModelRegistry {
    /// Safetensors / `.jng` records without capabilities — registered by a build without the
    /// Jafari runtime, or refused by it — are probed again: the runtime may run them now.
    /// Reads headers and small JSON files only. Returns how many became runnable.
    pub(crate) fn refresh_runtime_capabilities(&self) -> usize {
        let Ok(list) = self.list() else { return 0 };
        let mut upgraded = 0;
        for mut rec in list.into_iter().filter(|r| r.spec.runtime_pending()) {
            let Some(path) = rec.path.clone() else { continue };
            let caps = runtime_capabilities(rec.spec.format, &path);
            if !caps.is_empty() {
                rec.spec.capabilities = caps;
                if self.update_spec(&rec.spec.id, &rec.spec).is_ok() {
                    upgraded += 1;
                }
            }
        }
        upgraded
    }
}

/// Where a directory that may not exist yet will be: the canonical nearest existing
/// ancestor joined with the rest. Relative paths and `..` are refused.
fn resolve_new_dir(p: &Path) -> NanoResult<PathBuf> {
    if !p.is_absolute() || p.components().any(|c| matches!(c, std::path::Component::ParentDir)) {
        return Err(NanoError::InvalidInput(format!("{}: give an absolute path without `..`", p.display())));
    }
    let mut existing = p;
    let mut rest = Vec::new();
    while !existing.exists() {
        match (existing.parent(), existing.file_name()) {
            (Some(parent), Some(name)) => {
                rest.push(name.to_os_string());
                existing = parent;
            }
            _ => break,
        }
    }
    let mut out = existing.canonicalize()?;
    for name in rest.into_iter().rev() {
        out.push(name);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::registry::ImportOptions;
    use nano_tensor::{DType, SafetensorsWriter};

    /// A tiny Llama-shaped safetensors directory (hidden 4, 1 layer, vocab 8).
    pub(crate) fn tiny_safetensors(dir: &Path) {
        std::fs::create_dir_all(dir).unwrap();
        let cfg = serde_json::json!({
            "architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_size": 4,
            "intermediate_size": 6, "num_hidden_layers": 1, "num_attention_heads": 2,
            "num_key_value_heads": 1, "vocab_size": 8, "max_position_embeddings": 128,
            "tie_word_embeddings": true, "torch_dtype": "bfloat16"
        });
        std::fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
        std::fs::write(dir.join("tokenizer.json"), r#"{"model":{"type":"BPE","vocab":{"a":0}}}"#).unwrap();
        std::fs::write(dir.join("LICENSE"), APACHE_HEAD).unwrap();
        let tensors: Vec<(String, Vec<u64>)> = vec![
            ("model.embed_tokens.weight".into(), vec![8, 4]),
            ("model.layers.0.self_attn.q_proj.weight".into(), vec![4, 4]),
            ("model.norm.weight".into(), vec![4]),
        ];
        let decl: Vec<(String, DType, Vec<u64>)> =
            tensors.iter().map(|(n, s)| (n.clone(), DType::BF16, s.clone())).collect();
        let mut w = SafetensorsWriter::create(&dir.join("model.safetensors"), &decl, &BTreeMap::new()).unwrap();
        for (n, s) in &tensors {
            let len = s.iter().product::<u64>() as usize;
            let v: Vec<f32> = (0..len).map(|i| (i as f32 * 0.37).sin()).collect();
            w.write_f32(n, &v).unwrap();
        }
        w.finish().unwrap();
    }

    pub(crate) const APACHE_HEAD: &str = "\n                                 Apache License\n                           Version 2.0, January 2004\n                        http://www.apache.org/licenses/\n\n   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION\n\n   1. Definitions.\n\n      \"License\" shall mean the terms and conditions for use, reproduction,\n      and distribution as defined by Sections 1 through 9 of this document.\n\n   2. Grant of Copyright License. Subject to the terms and conditions of\n      this License, each Contributor hereby grants to You a perpetual,\n      worldwide, non-exclusive, no-charge, royalty-free, irrevocable\n      copyright license to reproduce, prepare Derivative Works of,\n\n   3. Grant of Patent License.\n\n   4. Redistribution. You may reproduce and distribute copies of the\n";

    fn registry(tmp: &Path, allowed: &[PathBuf]) -> ModelRegistry {
        ModelRegistry::open(&tmp.join("nano.db"), &tmp.join("models"), allowed).unwrap()
    }

    #[test]
    fn safetensors_directory_imports_with_license_and_provenance() {
        let tmp = tempfile::tempdir().unwrap();
        let src = tmp.path().join("downloads").join("Tiny-Llama");
        tiny_safetensors(&src);
        let reg = registry(tmp.path(), &[]);
        let rec = reg.add_local(&src, &ImportOptions::default()).unwrap();
        assert_eq!(rec.spec.format, ModelFormat::Safetensors);
        assert_eq!(rec.spec.id.as_str(), "tiny-llama");
        assert_eq!(rec.install, InstallMode::Copied);
        assert_eq!(rec.spec.parameters, Some(8 * 4 + 16 + 4));
        assert_eq!(rec.spec.architecture.as_deref(), Some("llama"));
        assert_eq!(rec.spec.quantization.as_deref(), Some("BF16"));
        assert_eq!(rec.spec.context_length, Some(128));
        assert!(rec.spec.capabilities.is_empty(), "incomplete tensors: not runnable");
        let lic = rec.spec.license.clone().unwrap();
        assert_eq!(lic.spdx.as_deref(), Some("Apache-2.0"));
        assert!(!lic.requires_acceptance);
        let path = rec.path.clone().unwrap();
        assert!(path.starts_with(reg.models_dir()) && path.is_dir());
        assert!(src.join("model.safetensors").exists(), "copy keeps the original");
        let extra = reg.extra(&rec.spec.id).unwrap().unwrap();
        assert_eq!(extra.license_file.as_deref(), Some("LICENSE"));
        let prov = extra.provenance.unwrap();
        assert_eq!(prov.license.text.as_deref(), Some(APACHE_HEAD), "original text kept");
        assert_eq!(prov.files.len(), 4);
        // Manifest hash: verify passes, tampering is caught.
        reg.verify(&rec.spec.id, crate::VerifyPolicy::Full).unwrap();
        let files = reg.files(&rec.spec.id).unwrap();
        assert_eq!(
            files.iter().map(|f| f.path.as_str()).collect::<Vec<_>>(),
            ["LICENSE", "config.json", "model.safetensors", "tokenizer.json"]
        );
        std::fs::write(path.join("tokenizer.json"), "{}").unwrap();
        assert!(matches!(reg.verify(&rec.spec.id, crate::VerifyPolicy::Full), Err(NanoError::Integrity(_))));
    }

    #[test]
    fn jng_set_imports_and_exports_back_to_safetensors() {
        let tmp = tempfile::tempdir().unwrap();
        let src = tmp.path().join("src");
        tiny_safetensors(&src);
        let model = SafetensorsModel::open(&src).unwrap();
        let jng = tmp.path().join("jng").join("tiny.jng");
        std::fs::create_dir_all(jng.parent().unwrap()).unwrap();
        let raw = |info: &nano_tensor::TensorInfo| -> Box<dyn nano_genome::TensorCodec> {
            Box::new(nano_genome::raw::Raw { dtype: info.dtype })
        };
        nano_jng::safetensors_to_jng(&model, &raw, &jng, &nano_jng::ConvertOptions::default()).unwrap();
        let reg = registry(tmp.path(), &[tmp.path().join("jng")]);
        let rec = reg.add_local(&jng, &ImportOptions { mode: ImportMode::InPlace, ..Default::default() }).unwrap();
        assert_eq!(rec.spec.format, ModelFormat::Jng);
        assert_eq!(rec.install, InstallMode::InPlace);
        assert_eq!(rec.spec.parameters, Some(52));
        assert!(rec.spec.quantization.as_deref().unwrap().starts_with("jng raw"));
        assert_eq!(rec.spec.license.as_ref().unwrap().spdx.as_deref(), Some("Apache-2.0"));
        let out = tmp.path().join("export");
        let written = reg.export_model(&rec.spec.id, &out, true).unwrap();
        let names: Vec<String> = written.iter().map(|p| file_name(p)).collect();
        assert!(names.contains(&"model.safetensors".to_string()) && names.contains(&"config.json".to_string()));
        let back = SafetensorsModel::open(&out.join("tiny")).unwrap();
        for t in model.tensors() {
            assert_eq!(back.read_bytes(&t.name).unwrap(), model.read_bytes(&t.name).unwrap(), "bit-exact raw");
        }
        // Original weights untouched; export refuses to overwrite.
        assert!(reg.export_model(&rec.spec.id, &out, true).is_err());
        assert!(jng.exists());
    }

    #[test]
    fn rename_clone_move_and_remove() {
        let tmp = tempfile::tempdir().unwrap();
        let src = tmp.path().join("in").join("m");
        tiny_safetensors(&src);
        let other = tmp.path().join("drive2");
        std::fs::create_dir_all(&other).unwrap();
        let reg = registry(tmp.path(), std::slice::from_ref(&other));
        let rec = reg.add_local(&src, &ImportOptions::default()).unwrap();
        let id = rec.spec.id.clone();
        assert_eq!(reg.rename(&id, "My model").unwrap().spec.display_name, "My model");
        assert!(reg.rename(&id, " ").is_err());

        let c = reg.clone_model(&id, &ModelId::new("m2"), None).unwrap();
        assert_eq!(c.spec.sha256, rec.spec.sha256, "identical weights");
        assert_ne!(c.path, rec.path);
        assert_eq!(c.install, InstallMode::Copied);
        assert!(reg.clone_model(&id, &ModelId::new("m2"), None).is_err(), "duplicate id");

        // Move outside the allowed dirs is refused; inside works and keeps the hash.
        assert!(matches!(reg.move_model(&id, &tmp.path().join("nope")), Err(NanoError::PermissionDenied(_))));
        let moved = reg.move_model(&id, &other).unwrap();
        let p = moved.path.clone().unwrap();
        assert!(p.starts_with(other.canonicalize().unwrap()));
        assert!(!rec.path.clone().unwrap().exists());
        reg.verify(&id, crate::VerifyPolicy::Full).unwrap();
        assert_eq!(reg.resolve_local_path(&moved).unwrap(), p);

        reg.remove(&id, true).unwrap();
        assert!(!p.exists(), "owned directory deleted");
        assert!(other.exists(), "allowed root itself kept");
        reg.remove(&ModelId::new("m2"), false).unwrap();
        assert!(c.path.unwrap().exists(), "kept without delete_file");
    }

    #[test]
    fn acceptances_are_stored_and_lift_the_load_gate() {
        let tmp = tempfile::tempdir().unwrap();
        let src = tmp.path().join("m");
        tiny_safetensors(&src);
        std::fs::remove_file(src.join("LICENSE")).unwrap();
        let reg = registry(tmp.path(), &[]);
        let rec = reg.add_local(&src, &ImportOptions::default()).unwrap();
        assert!(rec.check_license().is_err(), "no license → acceptance required");
        let key = reg.license_key(&rec).unwrap();
        assert!(key.starts_with("model-sha256:"), "unknown license keyed by the weights: {key}");
        let a = Acceptance {
            license_hash: key.clone(),
            operation: Operation::LocalUse,
            context: UseContext::PERSONAL,
            accepted_at: 1,
            by: "local".into(),
        };
        reg.add_acceptance(Some(&rec.spec.id), &a).unwrap();
        reg.add_acceptance(Some(&rec.spec.id), &a).unwrap();
        assert_eq!(reg.acceptances().unwrap(), vec![a]);
        assert!(reg.get(&rec.spec.id).unwrap().check_license().is_ok());
    }

    #[test]
    fn detection_errors_are_clear() {
        let tmp = tempfile::tempdir().unwrap();
        let shard = tmp.path().join("model.safetensors");
        std::fs::write(&shard, b"xx").unwrap();
        let e = ModelSet::detect(&shard, None).unwrap_err();
        assert!(e.to_string().contains("model directory"), "{e}");
        let e = ModelSet::detect(tmp.path(), None).unwrap_err();
        assert!(e.to_string().contains("not a model directory"), "{e}");
        let mut h = BTreeMap::new();
        h.insert("a".to_string(), "1".repeat(64));
        assert_eq!(combined_sha(&h), "1".repeat(64));
        h.insert("b".to_string(), "2".repeat(64));
        assert_eq!(combined_sha(&h).len(), 64);
    }
}
