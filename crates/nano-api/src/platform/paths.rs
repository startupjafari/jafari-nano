//! Server-side path policy (TD-050): every path an API client sends is a path on the
//! daemon host and must lie inside the models directory or `inference.allowed_dirs`.

use nano_core::{NanoError, NanoResult};
use nano_infer::ModelRegistry;
use std::path::{Component, Path, PathBuf};

/// Resolve `path` (which may not exist yet) and require it inside an allowed directory.
/// The nearest existing ancestor is canonicalized (symlinks resolved); the rest must be
/// plain names (no `..`).
pub fn allowed_path(registry: &ModelRegistry, path: &Path) -> NanoResult<PathBuf> {
    if !path.is_absolute() {
        return Err(NanoError::InvalidInput(format!("{} must be an absolute path on the server", path.display())));
    }
    let mut existing = path.to_path_buf();
    let mut rest: Vec<std::ffi::OsString> = Vec::new();
    // `symlink_metadata`, not `exists()`: a dangling symlink "does not exist" for
    // `exists()`, would be kept as a plain name and a later create/write would follow it
    // out of the allowed directories. Here it is canonicalized and fails instead.
    while std::fs::symlink_metadata(&existing).is_err() {
        let name = existing
            .file_name()
            .ok_or_else(|| NanoError::InvalidInput(format!("{} has no existing ancestor", path.display())))?
            .to_os_string();
        rest.push(name);
        existing = existing
            .parent()
            .ok_or_else(|| NanoError::InvalidInput(format!("{} has no existing ancestor", path.display())))?
            .to_path_buf();
    }
    for c in path.components() {
        if matches!(c, Component::ParentDir) {
            return Err(NanoError::InvalidInput(format!("{}: `..` is not allowed", path.display())));
        }
    }
    let mut resolved = existing.canonicalize()?;
    for n in rest.into_iter().rev() {
        resolved.push(n);
    }
    if !registry.inside_allowed(&resolved) {
        return Err(NanoError::PermissionDenied(format!(
            "{} is outside the models directory and the allowed directories (inference.allowed_dirs)",
            path.display()
        )));
    }
    Ok(resolved)
}

/// A file/directory name a client chooses (model ids become directory names).
pub fn plain_name(name: &str) -> NanoResult<&str> {
    let ok = !name.is_empty()
        && name.len() <= 128
        && name != "."
        && name != ".."
        && !name.starts_with('.')
        && !name.contains(['/', '\\', ':', '\0']);
    if ok { Ok(name) } else { Err(NanoError::InvalidInput(format!("`{name}` is not a plain file name"))) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paths_must_stay_inside_allowed_dirs() {
        let tmp = tempfile::tempdir().unwrap();
        let models = tmp.path().join("models");
        let reg = ModelRegistry::open_in_memory(&models, &[]).unwrap();
        let ok = allowed_path(&reg, &models.join("new").join("deeper")).unwrap();
        assert!(ok.starts_with(models.canonicalize().unwrap()));
        assert!(matches!(allowed_path(&reg, tmp.path()), Err(NanoError::PermissionDenied(_))));
        assert!(allowed_path(&reg, Path::new("relative")).is_err());
        assert!(allowed_path(&reg, &models.join("..").join("x")).is_err());
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(tmp.path(), models.join("escape")).unwrap();
            assert!(matches!(
                allowed_path(&reg, &models.join("escape").join("y")),
                Err(NanoError::PermissionDenied(_))
            ));
            // A dangling link is not a "new name": writing through it would escape.
            std::os::unix::fs::symlink(tmp.path().join("outside-new"), models.join("dangling")).unwrap();
            assert!(allowed_path(&reg, &models.join("dangling")).is_err());
            assert!(allowed_path(&reg, &models.join("dangling").join("x")).is_err());
            assert!(!tmp.path().join("outside-new").exists());
        }
        assert!(plain_name("a.b-c").is_ok());
        assert!(plain_name("../x").is_err() && plain_name(".hidden").is_err() && plain_name("").is_err());
    }
}
