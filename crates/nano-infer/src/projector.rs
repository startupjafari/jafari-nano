//! Vision projectors (`mmproj-*.gguf`): detection, validation, linking to a GGUF model,
//! integrity checks and the on/off switch (docs/platform/vision.md).
//!
//! A projector is the vision encoder + merger of a multimodal model, shipped as a separate
//! GGUF (`general.type = mmproj`, `general.architecture = clip`). llama-server loads it
//! with `--mmproj`. Nano records it in the model's [`ProjectorSpec`]:
//! - recognised **by content** (GGUF metadata), never by file name;
//! - paired only when its output width (`clip.vision.projection_dim`) equals the language
//!   model's `embedding_length` — a projector of another model size is refused;
//! - placed like the weights (copy / hard link / move into the models directory, or
//!   registered in place inside an allowed directory), hashed, and re-verified (stat, then
//!   SHA-256) before every load with vision;
//! - its own license is identified by the License Engine from its metadata; a projector
//!   whose license is not plainly permissive and differs from the model's is refused
//!   unless the caller accepts it explicitly.

use crate::gguf::{self, GgufFile, GgufValue};
use crate::license;
use crate::registry::{
    FileStat, ImportMode, ModelRecord, ModelRegistry, copy_hashing, db_err, json_err, now_secs, sha256_file,
};
use nano_core::{License, ModelFormat, ModelId, ModelSource, NanoError, NanoResult, ProjectorSpec};
use rusqlite::params;
use std::path::{Path, PathBuf};

/// What the projector's GGUF metadata says.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectorMeta {
    pub name: Option<String>,
    pub projector_type: Option<String>,
    pub image_size: Option<u32>,
    pub pixels_per_token: Option<u32>,
    /// Width of the embeddings the projector produces (must equal the LM's width).
    pub projection_dim: Option<u64>,
    pub license: License,
}

fn u32_of(f: &GgufFile, key: &str) -> Option<u32> {
    f.metadata.get(key).and_then(GgufValue::as_u64).and_then(|v| u32::try_from(v).ok())
}

fn str_of(f: &GgufFile, key: &str) -> Option<String> {
    f.metadata.get(key).and_then(GgufValue::as_str).map(str::to_string)
}

/// A parsed GGUF header is a vision projector.
pub fn is_projector(f: &GgufFile) -> bool {
    str_of(f, "general.type").as_deref() == Some("mmproj")
        || str_of(f, "general.architecture").as_deref() == Some("clip")
}

/// The file at `path` is a GGUF vision projector (reads only the header).
pub fn is_projector_file(path: &Path) -> bool {
    gguf::read_file(path).is_ok_and(|f| is_projector(&f))
}

/// Metadata of a projector file. `InvalidInput` when the file is not a GGUF projector or
/// has no vision encoder (audio-only projectors exist).
pub fn read_meta(path: &Path) -> NanoResult<ProjectorMeta> {
    let f = gguf::read_file(path)
        .map_err(|e| NanoError::InvalidInput(format!("{} is not a readable GGUF file: {e}", display_name(path))))?;
    if !is_projector(&f) {
        return Err(NanoError::InvalidInput(format!(
            "{} is not a vision projector (GGUF general.type must be `mmproj`)",
            display_name(path)
        )));
    }
    if f.metadata.get("clip.has_vision_encoder").and_then(GgufValue::as_bool) == Some(false) {
        return Err(NanoError::Unsupported(format!(
            "{} has no vision encoder (audio-only projector)",
            display_name(path)
        )));
    }
    let patch = u32_of(&f, "clip.vision.patch_size");
    let merge = u32_of(&f, "clip.vision.spatial_merge_size").unwrap_or(1).max(1);
    Ok(ProjectorMeta {
        name: str_of(&f, "general.basename").or_else(|| str_of(&f, "general.name")),
        projector_type: str_of(&f, "clip.projector_type"),
        image_size: u32_of(&f, "clip.vision.image_size"),
        pixels_per_token: patch.map(|p| p.saturating_mul(merge)),
        projection_dim: f.metadata.get("clip.vision.projection_dim").and_then(GgufValue::as_u64),
        license: license::classify(
            str_of(&f, "general.license").as_deref(),
            str_of(&f, "general.license.name").as_deref(),
            str_of(&f, "general.license.link").as_deref(),
        ),
    })
}

/// The projector fits the language model: its output width equals the model's
/// `embedding_length` (when both are known; otherwise llama-server decides at load).
pub fn check_pair(meta: &ProjectorMeta, model_embedding: Option<u64>, path: &Path) -> NanoResult<()> {
    match (meta.projection_dim, model_embedding) {
        (Some(p), Some(e)) if p != e => Err(NanoError::InvalidInput(format!(
            "{} produces {p}-wide embeddings, the model expects {e}: it belongs to another model",
            display_name(path)
        ))),
        _ => Ok(()),
    }
}

/// Embedding width of a GGUF language model (reads its header).
pub fn model_embedding_length(model: &Path) -> Option<u64> {
    gguf::read_file(model).ok().and_then(|f| f.summary().embedding_length)
}

/// A projector for the GGUF model `model` among the `.gguf` files of `dir` (a download or
/// model directory): recognised by content and paired by width. Several candidates (F16,
/// BF16 and F32 of the same projector) → the smallest file. `None` when nothing fits.
pub fn find_in_dir(dir: &Path, model: &Path) -> Option<PathBuf> {
    let embedding = model_embedding_length(model);
    let model_c = model.canonicalize().ok();
    let mut found: Vec<(u64, PathBuf)> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("gguf")))
        .filter(|p| !p.file_name().is_some_and(|n| n.to_string_lossy().starts_with('.')))
        .filter(|p| p.canonicalize().ok() != model_c)
        .filter_map(|p| {
            let meta = read_meta(&p).ok()?;
            check_pair(&meta, embedding, &p).ok()?;
            Some((std::fs::metadata(&p).ok()?.len(), p))
        })
        .collect();
    found.sort();
    found.into_iter().next().map(|(_, p)| p)
}

fn display_name(p: &Path) -> String {
    p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "projector".into())
}

/// How to link a projector.
#[derive(Debug, Clone, Default)]
pub struct LinkOptions {
    pub mode: ImportMode,
    /// The source must lie inside the models directory or an allowed directory (API).
    pub restrict_sources: bool,
    /// SHA-256 already verified (downloads), so the file is not read again.
    pub known_sha256: Option<String>,
    /// Accept a projector license that would otherwise need confirmation.
    pub accept_license: bool,
    /// Nano owns the file even in place (a download into Nano's destination).
    pub adopt: bool,
}

/// The projector license may be used with this model without asking: plainly permissive
/// (no acceptance needed), or the very license the model itself is under (its own
/// acceptance gate covers it).
fn license_ok(projector: &License, model: Option<&License>) -> bool {
    if !projector.requires_acceptance {
        return true;
    }
    match (model, &projector.spdx) {
        (Some(m), Some(p)) => m.spdx.as_deref() == Some(p.as_str()),
        (Some(m), None) => m.name == projector.name && !projector.name.is_empty(),
        _ => false,
    }
}

impl ModelRegistry {
    fn write_spec(&self, rec: &ModelRecord) -> NanoResult<()> {
        self.conn()?
            .execute(
                "UPDATE infer_models SET spec_json = ?2, updated_at = ?3 WHERE id = ?1",
                params![rec.spec.id.as_str(), serde_json::to_string(&rec.spec).map_err(json_err)?, now_secs()],
            )
            .map_err(db_err)?;
        Ok(())
    }

    /// `models_dir/<id>.mmproj.gguf` (sanitized), a direct child of the models directory.
    fn projector_target(&self, id: &ModelId) -> NanoResult<PathBuf> {
        let stem: String = id
            .as_str()
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') { c } else { '_' })
            .collect();
        let name = format!("{}.mmproj.gguf", stem.trim_start_matches('.'));
        let target = self.models_dir.join(name);
        if target.parent() != Some(self.models_dir.as_path()) {
            return Err(NanoError::PermissionDenied("projector target escapes the models directory".into()));
        }
        Ok(target)
    }

    /// Link the projector at `src` to the GGUF model `id` (replacing a previous link, whose
    /// file is kept). Validates the file, the pairing and the license before placing it.
    pub fn link_projector(&self, id: &ModelId, src: &Path, opts: &LinkOptions) -> NanoResult<ModelRecord> {
        let mut rec = self.get(id)?;
        if rec.spec.format != ModelFormat::Gguf {
            return Err(NanoError::Unsupported(format!(
                "vision projectors are for GGUF models (llama-server); `{id}` is {}",
                rec.spec.format.as_str()
            )));
        }
        let canonical = src
            .canonicalize()
            .map_err(|e| NanoError::InvalidInput(format!("cannot resolve {}: {e}", src.display())))?;
        if !canonical.is_file() {
            return Err(NanoError::InvalidInput(format!("{} is not a regular file", display_name(&canonical))));
        }
        let restricted = opts.restrict_sources || opts.mode == ImportMode::InPlace;
        if restricted && !self.inside_allowed(&canonical) {
            return Err(NanoError::PermissionDenied(format!(
                "{} is outside the models directory and the allowed directories",
                canonical.display()
            )));
        }
        let meta = read_meta(&canonical)?;
        let model_path = self.resolve_local_path(&rec)?;
        check_pair(&meta, model_embedding_length(&model_path), &canonical)?;
        if !opts.accept_license && !license_ok(&meta.license, rec.spec.license.as_ref()) {
            return Err(NanoError::PermissionDenied(format!(
                "the projector is under `{}`, which differs from the model's license and requires explicit \
                 acceptance (repeat with accept_license)",
                meta.license.name
            )));
        }
        let (path, sha, owned) = match opts.mode {
            ImportMode::InPlace => {
                let sha = match &opts.known_sha256 {
                    Some(h) => crate::registry::normalize_sha(h)?,
                    None => sha256_file(&canonical)?,
                };
                (canonical.clone(), sha, opts.adopt)
            }
            mode => {
                let target = self.projector_target(id)?;
                if target.exists() {
                    let existing = target.canonicalize()?;
                    if existing != canonical {
                        return Err(NanoError::InvalidInput(format!("{} already exists", target.display())));
                    }
                    (existing, sha256_file(&target)?, true)
                } else {
                    let sha = self.install_projector(&canonical, &target, mode)?;
                    (target.canonicalize()?, sha, true)
                }
            }
        };
        let stat = FileStat::of(&path)?;
        rec.spec.projector = Some(ProjectorSpec {
            file: display_name(&path),
            path,
            sha256: sha,
            size_bytes: stat.size,
            name: meta.name,
            projector_type: meta.projector_type,
            image_size: meta.image_size,
            pixels_per_token: meta.pixels_per_token,
            license: Some(meta.license),
            enabled: true,
            mtime_ns: stat.mtime_ns,
            inode: stat.inode,
            owned,
        });
        self.write_spec(&rec)?;
        self.get(id)
    }

    fn install_projector(&self, src: &Path, target: &Path, mode: ImportMode) -> NanoResult<String> {
        let tmp = self.models_dir.join(format!(".partial-{}", uuid::Uuid::new_v4().simple()));
        match mode {
            ImportMode::Hardlink => {
                std::fs::hard_link(src, target)
                    .map_err(|e| NanoError::InvalidInput(format!("cannot hard-link (different filesystem?): {e}")))?;
                sha256_file(target)
            }
            ImportMode::Move if std::fs::rename(src, target).is_ok() => sha256_file(target),
            ImportMode::Copy | ImportMode::Move => {
                let sha = copy_hashing(src, &tmp).inspect_err(|_| {
                    let _ = std::fs::remove_file(&tmp);
                })?;
                std::fs::rename(&tmp, target).inspect_err(|_| {
                    let _ = std::fs::remove_file(&tmp);
                })?;
                if mode == ImportMode::Move {
                    std::fs::remove_file(src)?;
                }
                Ok(sha)
            }
            ImportMode::InPlace => Err(NanoError::Internal("in-place is not an install".into())),
        }
    }

    /// Switch image input of `id` on or off (the projector stays linked). Takes effect at
    /// the next load.
    pub fn set_vision_enabled(&self, id: &ModelId, enabled: bool) -> NanoResult<ModelRecord> {
        let mut rec = self.get(id)?;
        let Some(p) = rec.spec.projector.as_mut() else {
            return Err(NanoError::InvalidInput(format!("`{id}` has no vision projector linked")));
        };
        p.enabled = enabled;
        self.write_spec(&rec)?;
        self.get(id)
    }

    /// Forget the projector of `id`; with `delete_file` also delete it when Nano owns it
    /// and no other registered model uses the same file.
    pub fn unlink_projector(&self, id: &ModelId, delete_file: bool) -> NanoResult<ModelRecord> {
        let mut rec = self.get(id)?;
        let Some(p) = rec.spec.projector.take() else {
            return Err(NanoError::InvalidInput(format!("`{id}` has no vision projector linked")));
        };
        self.write_spec(&rec)?;
        if delete_file {
            self.delete_projector_file(id, &p);
        }
        self.get(id)
    }

    /// Delete an owned projector file unless another model still links it. Never outside
    /// the models directory and the allowed directories.
    pub(crate) fn delete_projector_file(&self, except: &ModelId, p: &ProjectorSpec) {
        if !p.owned {
            return;
        }
        let shared = self
            .list()
            .unwrap_or_default()
            .iter()
            .any(|r| &r.spec.id != except && r.spec.projector.as_ref().is_some_and(|q| q.path == p.path));
        if shared {
            return;
        }
        match p.path.canonicalize() {
            Ok(c) if self.inside_allowed(&c) && c.parent().is_some() => {
                if let Err(e) = std::fs::remove_file(&c) {
                    tracing::warn!("cannot delete projector {}: {e}", c.display());
                }
            }
            _ => {}
        }
    }

    /// The projector of a record, checked for loading: inside the allowed directories,
    /// unchanged since registration (stat; a changed stat re-hashes the file). `Ok(None)`
    /// when no projector is linked or it is switched off.
    pub fn verified_projector(&self, rec: &ModelRecord) -> NanoResult<Option<PathBuf>> {
        let Some(p) = rec.spec.projector.as_ref().filter(|p| p.enabled) else { return Ok(None) };
        let c =
            p.path.canonicalize().map_err(|_| NanoError::NotFound { kind: "vision projector", id: p.file.clone() })?;
        if !self.inside_allowed(&c) {
            return Err(NanoError::PermissionDenied(format!("projector {} left the allowed directories", p.file)));
        }
        let stat = FileStat::of(&c)?;
        if stat.size == p.size_bytes && stat.mtime_ns == p.mtime_ns && stat.inode == p.inode {
            return Ok(Some(c));
        }
        let actual = sha256_file(&c)?;
        if actual != p.sha256 {
            return Err(NanoError::Integrity(format!(
                "projector {} of `{}` changed: expected sha256 {}, got {actual}",
                p.file, rec.spec.id, p.sha256
            )));
        }
        // Same content, new stat (touched, copied back): remember the new stat.
        let mut r = rec.clone();
        if let Some(q) = r.spec.projector.as_mut() {
            q.mtime_ns = stat.mtime_ns;
            q.inode = stat.inode;
        }
        self.write_spec(&r)?;
        Ok(Some(c))
    }
}

/// The local GGUF path of a spec (for pairing checks of specs not yet in the registry).
pub fn local_path(spec: &nano_core::ModelSpec) -> Option<&Path> {
    match &spec.source {
        ModelSource::Local { path } => Some(path),
        ModelSource::Endpoint { .. } => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::registry::ImportOptions;
    use crate::testing::{llama_like_gguf, projector_gguf};

    fn setup() -> (tempfile::TempDir, ModelRegistry, PathBuf) {
        let tmp = tempfile::tempdir().unwrap();
        let dl = tmp.path().join("downloads");
        std::fs::create_dir_all(&dl).unwrap();
        let model = dl.join("tiny.gguf");
        std::fs::write(&model, llama_like_gguf()).unwrap();
        let reg = ModelRegistry::open(&tmp.path().join("nano.db"), &tmp.path().join("models"), &[dl]).unwrap();
        (tmp, reg, model)
    }

    #[test]
    fn projector_is_recognised_by_content_not_name() {
        let (tmp, _reg, model) = setup();
        let p = tmp.path().join("downloads").join("vision-encoder.gguf");
        std::fs::write(&p, projector_gguf(128, "apache-2.0")).unwrap();
        assert!(is_projector_file(&p));
        assert!(!is_projector_file(&model));
        let fake = tmp.path().join("downloads").join("mmproj-fake.gguf");
        std::fs::write(&fake, llama_like_gguf()).unwrap();
        assert!(!is_projector_file(&fake), "the name alone does not make a projector");
        let m = read_meta(&p).unwrap();
        assert_eq!(m.pixels_per_token, Some(32));
        assert_eq!(m.projection_dim, Some(128));
        assert!(!m.license.requires_acceptance);
    }

    #[test]
    fn find_in_dir_pairs_by_width_and_prefers_the_smallest() {
        let (tmp, _reg, model) = setup();
        let dl = tmp.path().join("downloads");
        std::fs::write(dl.join("mmproj-other.gguf"), projector_gguf(2048, "apache-2.0")).unwrap();
        assert_eq!(find_in_dir(&dl, &model), None, "a projector of another width is not paired");
        let mut big = projector_gguf(128, "apache-2.0");
        big.extend(vec![0u8; 4096]);
        std::fs::write(dl.join("mmproj-F32.gguf"), big).unwrap();
        std::fs::write(dl.join("mmproj-F16.gguf"), projector_gguf(128, "apache-2.0")).unwrap();
        assert_eq!(find_in_dir(&dl, &model).unwrap().file_name().unwrap(), "mmproj-F16.gguf");
    }

    #[test]
    fn link_in_place_toggle_verify_and_unlink() {
        let (tmp, reg, model) = setup();
        let rec = reg.add_local(&model, &ImportOptions { mode: ImportMode::InPlace, ..Default::default() }).unwrap();
        let id = rec.spec.id.clone();
        assert!(!rec.spec.vision_ready());
        let p = tmp.path().join("downloads").join("mmproj-F16.gguf");
        std::fs::write(&p, projector_gguf(128, "apache-2.0")).unwrap();
        let opts = LinkOptions { mode: ImportMode::InPlace, ..Default::default() };
        let rec = reg.link_projector(&id, &p, &opts).unwrap();
        let proj = rec.spec.projector.clone().unwrap();
        assert!(rec.spec.vision_ready());
        assert_eq!(proj.file, "mmproj-F16.gguf");
        assert!(!proj.owned, "a user file registered in place is not Nano's");
        assert_eq!(reg.verified_projector(&rec).unwrap().unwrap(), p.canonicalize().unwrap());

        let off = reg.set_vision_enabled(&id, false).unwrap();
        assert!(!off.spec.vision_ready());
        assert_eq!(reg.verified_projector(&off).unwrap(), None);
        let on = reg.set_vision_enabled(&id, true).unwrap();

        // Tampering is caught before a load with vision.
        let mut bytes = std::fs::read(&p).unwrap();
        bytes.push(1);
        std::fs::write(&p, bytes).unwrap();
        assert!(matches!(reg.verified_projector(&on), Err(NanoError::Integrity(_))));

        let rec = reg.unlink_projector(&id, true).unwrap();
        assert!(rec.spec.projector.is_none());
        assert!(p.exists(), "an in-place user file is never deleted");
    }

    #[test]
    fn copy_link_places_and_remove_deletes_the_owned_copy() {
        let (tmp, reg, model) = setup();
        let rec = reg.add_local(&model, &ImportOptions::default()).unwrap();
        let id = rec.spec.id.clone();
        let p = tmp.path().join("downloads").join("mmproj-F16.gguf");
        std::fs::write(&p, projector_gguf(128, "apache-2.0")).unwrap();
        let rec = reg.link_projector(&id, &p, &LinkOptions::default()).unwrap();
        let proj = rec.spec.projector.unwrap();
        assert!(proj.owned);
        assert!(proj.path.starts_with(reg.models_dir()));
        assert_eq!(proj.file, "tiny.mmproj.gguf");
        assert!(p.exists(), "copy keeps the source");
        reg.remove(&id, true).unwrap();
        assert!(!proj.path.exists(), "the owned copy goes with the model");
    }

    #[test]
    fn wrong_pair_wrong_file_and_license_are_refused() {
        let (tmp, reg, model) = setup();
        let rec = reg.add_local(&model, &ImportOptions { mode: ImportMode::InPlace, ..Default::default() }).unwrap();
        let id = rec.spec.id.clone();
        let dl = tmp.path().join("downloads");
        let opts = LinkOptions { mode: ImportMode::InPlace, ..Default::default() };
        let other = dl.join("mmproj-2b.gguf");
        std::fs::write(&other, projector_gguf(2048, "apache-2.0")).unwrap();
        assert!(matches!(reg.link_projector(&id, &other, &opts), Err(NanoError::InvalidInput(_))));
        assert!(matches!(reg.link_projector(&id, &model, &opts), Err(NanoError::InvalidInput(_))));
        let nc = dl.join("mmproj-nc.gguf");
        std::fs::write(&nc, projector_gguf(128, "cc-by-nc-4.0")).unwrap();
        assert!(matches!(reg.link_projector(&id, &nc, &opts), Err(NanoError::PermissionDenied(_))));
        let accepted = LinkOptions { accept_license: true, ..opts.clone() };
        assert!(reg.link_projector(&id, &nc, &accepted).unwrap().spec.projector.is_some());
        // Outside the allowed directories in place: refused.
        let outside = tmp.path().join("mmproj-out.gguf");
        std::fs::write(&outside, projector_gguf(128, "apache-2.0")).unwrap();
        assert!(matches!(reg.link_projector(&id, &outside, &opts), Err(NanoError::PermissionDenied(_))));
    }

    #[test]
    fn a_projector_is_not_importable_as_a_model() {
        let (tmp, reg, _model) = setup();
        let p = tmp.path().join("downloads").join("vision.gguf");
        std::fs::write(&p, projector_gguf(128, "apache-2.0")).unwrap();
        let err = reg.add_local(&p, &ImportOptions::default()).unwrap_err();
        assert!(matches!(err, NanoError::InvalidInput(_)), "{err}");
    }

    #[test]
    fn directory_import_links_the_projector_it_holds() {
        let (tmp, reg, _model) = setup();
        let dir = tmp.path().join("downloads").join("tiny-vl");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("Tiny-Q4_K_M.gguf"), llama_like_gguf()).unwrap();
        std::fs::write(dir.join("mmproj-F16.gguf"), projector_gguf(128, "apache-2.0")).unwrap();
        let opts = ImportOptions { mode: ImportMode::InPlace, id: Some("tiny-vl".into()), ..Default::default() };
        let rec = reg.add_local(&dir, &opts).unwrap();
        let p = rec.spec.projector.clone().expect("linked on import");
        assert_eq!(p.file, "mmproj-F16.gguf");
        assert!(rec.spec.vision_ready());
    }
}
