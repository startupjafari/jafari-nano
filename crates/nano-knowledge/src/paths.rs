//! Path validation for file/directory ingestion (ARCHITECTURE §10: no path traversal,
//! no symlink escape).
//!
//! Rules: a path is resolved against the first allowed root when relative, then
//! canonicalized (symlinks resolved) and must stay inside one canonical allowed root.
//! Only regular files are read; size is checked on the opened handle before reading,
//! and reading itself is capped (a file may grow between check and read). On Linux the
//! opened descriptor is re-resolved through `/proc/self/fd` to close the
//! check-then-open race.

use nano_core::{NanoError, NanoResult};
use std::fs::File;
use std::io::Read;
use std::path::{Component, Path, PathBuf};

/// Where ingestion may read from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PathPolicy {
    pub allowed_roots: Vec<PathBuf>,
    /// Max files visited by one directory ingestion.
    pub max_files: usize,
    /// Max directory depth below the starting directory.
    pub max_depth: usize,
}

impl PathPolicy {
    pub fn new(roots: impl IntoIterator<Item = impl Into<PathBuf>>) -> Self {
        PathPolicy { allowed_roots: roots.into_iter().map(Into::into).collect(), max_files: 10_000, max_depth: 16 }
    }
}

/// A validated path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedPath {
    pub canonical: PathBuf,
    /// Path relative to its root with `/` separators (stored as the source name; the
    /// absolute path is never stored or shown).
    pub display: String,
    pub root: PathBuf,
}

fn denied(msg: impl Into<String>) -> NanoError {
    NanoError::PermissionDenied(msg.into())
}

/// Resolve and check a path against the policy. Does not require a regular file.
pub fn resolve(input: &Path, policy: &PathPolicy) -> NanoResult<ResolvedPath> {
    let raw = input.as_os_str();
    if raw.is_empty() {
        return Err(NanoError::InvalidInput("empty path".into()));
    }
    if raw.to_string_lossy().contains('\0') {
        return Err(NanoError::InvalidInput("path contains NUL".into()));
    }
    if policy.allowed_roots.is_empty() {
        return Err(denied("no ingestion roots are configured"));
    }
    let roots: Vec<PathBuf> = policy.allowed_roots.iter().filter_map(|r| r.canonicalize().ok()).collect();
    if roots.is_empty() {
        return Err(denied("none of the ingestion roots exist"));
    }
    let joined = if input.is_absolute() {
        input.to_path_buf()
    } else {
        // Relative paths are relative to the first root, never to the daemon's cwd.
        if input.components().any(|c| matches!(c, Component::ParentDir)) {
            return Err(denied(format!("`{}`: `..` is not allowed", input.display())));
        }
        roots[0].join(input)
    };
    let canonical = joined.canonicalize().map_err(|e| match e.kind() {
        std::io::ErrorKind::NotFound => NanoError::NotFound { kind: "file", id: input.display().to_string() },
        _ => NanoError::Io(e),
    })?;
    let root = roots
        .iter()
        .find(|r| canonical.starts_with(r))
        .ok_or_else(|| denied(format!("`{}` is outside the allowed ingestion roots", input.display())))?;
    let display = canonical
        .strip_prefix(root)
        .ok()
        .map(|rel| rel.components().map(|c| c.as_os_str().to_string_lossy()).collect::<Vec<_>>().join("/"))
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| canonical.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default());
    Ok(ResolvedPath { canonical, display, root: root.clone() })
}

/// Read a validated regular file, refusing files over `max_bytes` without reading them.
pub fn read_limited(path: &ResolvedPath, max_bytes: u64) -> NanoResult<Vec<u8>> {
    let file = File::open(&path.canonical)?;
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(NanoError::InvalidInput(format!("`{}` is not a regular file", path.display)));
    }
    if meta.len() > max_bytes {
        return Err(NanoError::ResourceExhausted(format!(
            "`{}` is {} bytes, limit {} (knowledge.max_file_mb)",
            path.display,
            meta.len(),
            max_bytes
        )));
    }
    verify_open_target(&file, &path.root)?;
    let mut buf = Vec::with_capacity(meta.len() as usize);
    file.take(max_bytes + 1).read_to_end(&mut buf)?;
    if buf.len() as u64 > max_bytes {
        return Err(NanoError::ResourceExhausted(format!("`{}` grew beyond {max_bytes} bytes", path.display)));
    }
    Ok(buf)
}

#[cfg(target_os = "linux")]
fn verify_open_target(file: &File, root: &Path) -> NanoResult<()> {
    use std::os::fd::AsRawFd;
    let link = PathBuf::from(format!("/proc/self/fd/{}", file.as_raw_fd()));
    match std::fs::read_link(&link) {
        Ok(target) if !target.starts_with(root) => Err(denied("file was replaced by a link outside the root")),
        // /proc may be unavailable (sandboxes): the canonical check already passed.
        _ => Ok(()),
    }
}

#[cfg(not(target_os = "linux"))]
fn verify_open_target(_file: &File, _root: &Path) -> NanoResult<()> {
    Ok(())
}

/// Files under a directory (depth-first, sorted), validated individually. Symlinked
/// directories are not followed; symlinked files are kept only if they resolve inside
/// an allowed root.
pub fn walk(dir: &Path, policy: &PathPolicy, accept: impl Fn(&Path) -> bool) -> NanoResult<Vec<ResolvedPath>> {
    let start = resolve(dir, policy)?;
    if !start.canonical.is_dir() {
        return Err(NanoError::InvalidInput(format!("`{}` is not a directory", dir.display())));
    }
    let mut out: Vec<ResolvedPath> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut stack = vec![(start.canonical.clone(), 0usize)];
    while let Some((d, depth)) = stack.pop() {
        let mut entries: Vec<_> = std::fs::read_dir(&d)?.filter_map(Result::ok).collect();
        entries.sort_by_key(|e| std::cmp::Reverse(e.file_name()));
        for e in entries {
            let ft = match e.file_type() {
                Ok(t) => t,
                Err(_) => continue,
            };
            let p = e.path();
            if ft.is_dir() {
                if depth < policy.max_depth {
                    stack.push((p, depth + 1));
                }
                continue;
            }
            if !(ft.is_file() || ft.is_symlink()) || !accept(&p) {
                continue;
            }
            if let Ok(r) = resolve(&p, policy)
                && r.canonical.is_file()
                && seen.insert(r.canonical.clone())
            {
                out.push(r);
                if out.len() >= policy.max_files {
                    return Ok(out);
                }
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn traversal_and_escape_are_denied() {
        let root = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("ok.txt"), "hi").unwrap();
        std::fs::write(outside.path().join("secret.txt"), "secret").unwrap();
        let policy = PathPolicy::new([root.path()]);

        let ok = resolve(Path::new("ok.txt"), &policy).unwrap();
        assert_eq!(ok.display, "ok.txt");
        assert_eq!(read_limited(&ok, 100).unwrap(), b"hi");
        assert!(matches!(read_limited(&ok, 1), Err(NanoError::ResourceExhausted(_))));

        let rel_escape = Path::new("../x/secret.txt");
        assert!(matches!(resolve(rel_escape, &policy), Err(NanoError::PermissionDenied(_))));
        let abs_escape = root.path().join("..").join(outside.path().file_name().unwrap()).join("secret.txt");
        assert!(matches!(resolve(&abs_escape, &policy), Err(NanoError::PermissionDenied(_))));
        assert!(matches!(resolve(&outside.path().join("secret.txt"), &policy), Err(NanoError::PermissionDenied(_))));
        assert!(matches!(resolve(Path::new("missing.txt"), &policy), Err(NanoError::NotFound { .. })));
        assert!(resolve(Path::new(""), &policy).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn symlink_escape_is_denied_and_inner_links_allowed() {
        let root = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        std::fs::write(outside.path().join("secret.txt"), "secret").unwrap();
        std::fs::write(root.path().join("real.txt"), "real").unwrap();
        std::os::unix::fs::symlink(outside.path().join("secret.txt"), root.path().join("link.txt")).unwrap();
        std::os::unix::fs::symlink(outside.path(), root.path().join("dirlink")).unwrap();
        std::os::unix::fs::symlink(root.path().join("real.txt"), root.path().join("inner.txt")).unwrap();
        let policy = PathPolicy::new([root.path()]);
        assert!(matches!(resolve(Path::new("link.txt"), &policy), Err(NanoError::PermissionDenied(_))));
        assert!(matches!(resolve(Path::new("dirlink/secret.txt"), &policy), Err(NanoError::PermissionDenied(_))));
        assert!(resolve(Path::new("inner.txt"), &policy).is_ok());
        let files = walk(root.path(), &policy, |_| true).unwrap();
        let names: Vec<_> = files.iter().map(|f| f.display.as_str()).collect();
        assert_eq!(names, vec!["real.txt"]);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn special_files_are_rejected() {
        let policy = PathPolicy::new(["/dev"]);
        let r = resolve(Path::new("/dev/zero"), &policy).unwrap();
        assert!(matches!(read_limited(&r, 1024), Err(NanoError::InvalidInput(_))));
    }
}
