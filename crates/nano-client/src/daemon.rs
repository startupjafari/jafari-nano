//! `<data_dir>/daemon.json`: written by `jafari-nano serve`, read by clients to find it.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// File name inside the data directory.
pub const DAEMON_FILE: &str = "daemon.json";

/// What a running daemon publishes about itself.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DaemonInfo {
    pub pid: u32,
    /// Base URL, e.g. `http://127.0.0.1:8690`.
    pub address: String,
    pub bind: String,
    pub port: u16,
    /// Unix seconds.
    pub started_at: i64,
    pub version: String,
    /// Whether requests need an API key.
    #[serde(default)]
    pub auth_required: bool,
}

impl DaemonInfo {
    pub fn path(data_dir: &Path) -> PathBuf {
        data_dir.join(DAEMON_FILE)
    }

    /// Read `<data_dir>/daemon.json`. `Ok(None)` when absent; a stale file (daemon died)
    /// is returned as-is — callers confirm with `/health` and the daemon lock.
    pub fn read(data_dir: &Path) -> std::io::Result<Option<DaemonInfo>> {
        match std::fs::read(Self::path(data_dir)) {
            Ok(bytes) => serde_json::from_slice(&bytes)
                .map(Some)
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e),
        }
    }
}
