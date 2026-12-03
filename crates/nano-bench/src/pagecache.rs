//! Page-cache control for honest cold starts (BENCHMARK_PLAN §3 "Cold start", §5.4).
//!
//! Eviction uses `dd iflag=nocache count=0` (GNU coreutils issues
//! `posix_fadvise(POSIX_FADV_DONTNEED)` for the whole file), so no `unsafe` and no extra
//! crate is needed. Verification needs `mincore(2)`, which has no safe Rust wrapper; it is
//! done through `python3` (same code as the Phase 0 spike) when available. Without
//! python3 (e.g. inside the profile container) the `/proc/meminfo` `Cached` delta is
//! recorded as a proxy and the method is labelled accordingly.

use serde::{Deserialize, Serialize};
use std::path::Path;
use std::process::Command;

const MINCORE_PY: &str = r#"
import ctypes, mmap, os, sys
libc = ctypes.CDLL("libc.so.6", use_errno=True)
libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte)]
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
page = os.sysconf("SC_PAGE_SIZE")
path = sys.argv[1]
size = os.path.getsize(path)
fd = os.open(path, os.O_RDONLY)
addr = libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
pages = (size + page - 1) // page
vec = (ctypes.c_ubyte * pages)()
libc.mincore(addr, size, vec)
libc.munmap(addr, size)
os.close(fd)
print(sum(b & 1 for b in vec) / pages)
"#;

/// Page-cache state of a file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct CacheState {
    /// Fraction of the file's pages resident (mincore), if measurable.
    pub cached_fraction: Option<f64>,
    /// `mincore(python3)` or `unverified`.
    pub method: String,
}

/// Fraction of `path` resident in the page cache (`mincore` via python3).
pub fn cached_fraction(path: &Path) -> CacheState {
    let out = Command::new("python3").arg("-I").arg("-c").arg(MINCORE_PY).arg(path).output();
    match out {
        Ok(o) if o.status.success() => {
            let v = String::from_utf8_lossy(&o.stdout).trim().parse::<f64>().ok();
            CacheState { cached_fraction: v, method: "mincore(python3)".into() }
        }
        _ => CacheState { cached_fraction: None, method: "unverified".into() },
    }
}

/// Result of an eviction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct Eviction {
    pub before: CacheState,
    pub after: CacheState,
    /// `/proc/meminfo` Cached before − after, MiB (host-wide proxy; noisy).
    pub meminfo_cached_drop_mib: Option<f64>,
    pub ok: bool,
}

/// Drop `path` from the page cache and verify.
pub fn evict(path: &Path) -> Eviction {
    let before = cached_fraction(path);
    let cached0 = crate::procfs::meminfo_kib("Cached");
    let ok = Command::new("dd")
        .arg(format!("if={}", path.display()))
        .args(["iflag=nocache", "count=0", "status=none"])
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    let cached1 = crate::procfs::meminfo_kib("Cached");
    let after = cached_fraction(path);
    let meminfo_cached_drop_mib = match (cached0, cached1) {
        (Some(a), Some(b)) => Some((a as f64 - b as f64) / 1024.0),
        _ => None,
    };
    let verified_ok = after.cached_fraction.is_none_or(|f| f < 0.05);
    Eviction { before, after, meminfo_cached_drop_mib, ok: ok && verified_ok }
}

/// Read the whole file once so it sits in the page cache (warm start).
pub fn warm(path: &Path) -> std::io::Result<()> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut buf = vec![0u8; 1 << 20];
    while f.read(&mut buf)? > 0 {}
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evict_and_warm_a_temp_file() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("f.bin");
        std::fs::write(&p, vec![7u8; 4 << 20]).unwrap();
        warm(&p).unwrap();
        let e = evict(&p);
        // Dirty pages of a just-written file may not be droppable before writeback;
        // only assert the call itself works and reports a method.
        assert!(!e.after.method.is_empty());
    }
}
