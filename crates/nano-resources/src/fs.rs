//! Reading `/proc` and `/sys` through a replaceable root, so the whole Linux detector can
//! run against a fixture tree in tests.

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

/// Upper bound for any single pseudo-file we read. `mountinfo` on a busy Docker host is
/// the largest (hundreds of KiB); nothing legitimate comes close to this.
const MAX_READ_BYTES: u64 = 4 * 1024 * 1024;

#[derive(Debug, Clone)]
pub(crate) struct SysRoot {
    root: PathBuf,
}

impl SysRoot {
    pub(crate) fn host() -> Self {
        SysRoot { root: PathBuf::from("/") }
    }

    #[cfg(test)]
    pub(crate) fn at(root: &Path) -> Self {
        SysRoot { root: root.to_path_buf() }
    }

    /// Map an absolute path of the live system into this root.
    pub(crate) fn path(&self, abs: &str) -> PathBuf {
        self.root.join(abs.trim_start_matches('/'))
    }

    pub(crate) fn read(&self, abs: &str) -> Option<String> {
        read_capped(&self.path(abs))
    }

    pub(crate) fn exists(&self, abs: &str) -> bool {
        self.path(abs).exists()
    }
}

/// Read a small text file; `None` if it is missing, unreadable or not UTF-8.
pub(crate) fn read_capped(path: &Path) -> Option<String> {
    let file = File::open(path).ok()?;
    let mut s = String::new();
    file.take(MAX_READ_BYTES).read_to_string(&mut s).ok()?;
    Some(s)
}
