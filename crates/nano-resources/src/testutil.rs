//! Test helpers: build a fake `/` from a fixture manifest.
//!
//! Manifest format (`tests/fixtures/sysfs_*.txt`):
//! - `# ...` lines before the first entry are comments;
//! - `@@ /abs/path` starts a file, the following lines (up to the next `@@`) are its content;
//! - `@@> /abs/link -> /abs/target` creates a symlink to `target` inside the same root
//!   (sysfs uses symlinks for `/sys/dev/block/MAJ:MIN` and `/sys/class/*`).

use std::path::Path;

pub(crate) fn put(root: &Path, abs: &str, content: &str) {
    let p = root.join(abs.trim_start_matches('/'));
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(p, content).unwrap();
}

pub(crate) fn tree(manifest: &str) -> tempfile::TempDir {
    let t = tempfile::tempdir().unwrap();
    let mut current: Option<(String, String)> = None;
    let flush = |cur: &mut Option<(String, String)>| {
        if let Some((path, content)) = cur.take() {
            put(t.path(), &path, &content);
        }
    };
    for line in manifest.lines() {
        if let Some(link) = line.strip_prefix("@@> ") {
            flush(&mut current);
            let (from, to) = link.split_once(" -> ").expect("symlink line");
            let from = t.path().join(from.trim().trim_start_matches('/'));
            let to = t.path().join(to.trim().trim_start_matches('/'));
            std::fs::create_dir_all(from.parent().unwrap()).unwrap();
            std::fs::create_dir_all(&to).unwrap();
            #[cfg(unix)]
            std::os::unix::fs::symlink(&to, &from).unwrap();
        } else if let Some(path) = line.strip_prefix("@@ ") {
            flush(&mut current);
            current = Some((path.trim().to_string(), String::new()));
        } else if let Some((_, content)) = current.as_mut() {
            content.push_str(line);
            content.push('\n');
        }
    }
    flush(&mut current);
    t
}
