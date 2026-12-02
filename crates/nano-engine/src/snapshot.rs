//! Resource snapshots for routing, planning and the Model Manager, cached briefly:
//! `nano_resources::detect()` reads several pseudo-files (and may probe GPUs), which is
//! too slow to repeat for every request.

use nano_core::ResourceSnapshot;
use nano_infer::SnapshotSource;
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// A snapshot source that re-detects at most once per `ttl`.
#[derive(Debug)]
pub struct CachedSnapshot {
    ttl: Duration,
    cell: Mutex<Option<(Instant, ResourceSnapshot)>>,
}

impl CachedSnapshot {
    pub fn new(ttl: Duration) -> Self {
        CachedSnapshot { ttl, cell: Mutex::new(None) }
    }
}

impl SnapshotSource for CachedSnapshot {
    fn snapshot(&self) -> ResourceSnapshot {
        let mut cell = self.cell.lock().unwrap_or_else(|p| p.into_inner());
        match &*cell {
            Some((at, snap)) if at.elapsed() < self.ttl => snap.clone(),
            _ => {
                let snap = nano_resources::detect();
                *cell = Some((Instant::now(), snap.clone()));
                snap
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn caches_within_ttl() {
        let s = CachedSnapshot::new(Duration::from_secs(60));
        let a = s.snapshot();
        let b = s.snapshot();
        assert_eq!(a, b);
        assert!(a.logical_cores >= 1);
    }
}
