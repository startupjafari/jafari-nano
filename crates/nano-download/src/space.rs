//! Free-space check on the destination volume, done before a job starts and again when
//! a server announces a size the caller did not know.

use nano_core::{NanoError, NanoResult};
use std::path::Path;

/// Fail with `ResourceExhausted` unless `dir`'s volume has `needed + margin` bytes
/// available to this user.
pub(crate) fn ensure_free(dir: &Path, needed: u64, margin: u64) -> NanoResult<()> {
    let available = fs4::available_space(dir)?;
    let want = needed.saturating_add(margin);
    if want > available {
        return Err(NanoError::ResourceExhausted(format!(
            "not enough free space in {}: need {} (remaining {} + margin {}), available {}",
            dir.display(),
            human(want),
            human(needed),
            human(margin),
            human(available)
        )));
    }
    Ok(())
}

pub(crate) fn human(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut v = bytes as f64;
    let mut u = 0;
    while v >= 1024.0 && u + 1 < UNITS.len() {
        v /= 1024.0;
        u += 1;
    }
    if u == 0 { format!("{bytes} B") } else { format!("{v:.1} {}", UNITS[u]) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_need_fits_and_huge_need_does_not() {
        let dir = tempfile::tempdir().unwrap();
        ensure_free(dir.path(), 1, 0).unwrap();
        let err = ensure_free(dir.path(), u64::MAX / 2, 0).unwrap_err();
        assert_eq!(err.code(), "resource_exhausted");
        assert!(err.to_string().contains("free space"));
    }

    #[test]
    fn human_sizes() {
        assert_eq!(human(10), "10 B");
        assert_eq!(human(1536), "1.5 KiB");
        assert_eq!(human(3 << 30), "3.0 GiB");
    }
}
