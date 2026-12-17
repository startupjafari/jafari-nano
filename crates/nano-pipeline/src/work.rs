//! The resumable work directory.
//!
//! Every stage records `{fingerprint, seconds, cpu_seconds, output}` in `state.json` when it
//! finishes. A stage whose stored fingerprint equals the new one (same inputs and options)
//! is skipped on the next run and its recorded output reused; long stages (calibration,
//! candidates, sensitivity) also checkpoint per layer / per tensor, so a cancelled or
//! crashed run resumes where it stopped. Files are written to a temporary name and
//! renamed, so a crash never leaves a half-written file that looks complete.

use crate::progress::Stage;
use nano_core::{NanoError, NanoResult};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

/// Bound on JSON state files read back from the work directory.
const MAX_STATE_BYTES: u64 = 256 * 1024 * 1024;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StageRecord {
    pub fingerprint: String,
    pub seconds: f64,
    pub cpu_seconds: Option<f64>,
    pub output: serde_json::Value,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct State {
    pub stages: BTreeMap<String, StageRecord>,
}

/// Paths of one run's work directory.
#[derive(Debug, Clone)]
pub struct WorkDir {
    pub root: PathBuf,
}

impl WorkDir {
    pub fn open(root: &Path) -> NanoResult<Self> {
        std::fs::create_dir_all(root)?;
        for sub in ["calib", "menu", "out"] {
            std::fs::create_dir_all(root.join(sub))?;
        }
        Ok(Self { root: root.to_path_buf() })
    }

    pub fn path(&self, rel: &str) -> PathBuf {
        self.root.join(rel)
    }

    pub fn state(&self) -> NanoResult<State> {
        let p = self.path("state.json");
        if !p.exists() {
            return Ok(State::default());
        }
        read_json(&p)
    }

    /// The recorded output of `stage` if its fingerprint matches.
    pub fn done(&self, stage: Stage, fingerprint: &str) -> NanoResult<Option<StageRecord>> {
        Ok(self.state()?.stages.get(stage.name()).filter(|r| r.fingerprint == fingerprint).cloned())
    }

    pub fn record(&self, stage: Stage, rec: StageRecord) -> NanoResult<()> {
        let mut st = self.state()?;
        st.stages.insert(stage.name().to_string(), rec);
        write_json(&self.path("state.json"), &st)
    }

    /// Forget a stage (and so everything that depends on it is recomputed).
    pub fn invalidate(&self, stage: Stage) -> NanoResult<()> {
        let mut st = self.state()?;
        st.stages.remove(stage.name());
        write_json(&self.path("state.json"), &st)
    }
}

/// Write `bytes` to `path` atomically (temporary file + rename).
pub fn write_atomic(path: &Path, bytes: &[u8]) -> NanoResult<()> {
    let tmp = tmp_path(path);
    {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// `path` with a `.tmp` suffix (same directory, so the rename is atomic).
pub fn tmp_path(path: &Path) -> PathBuf {
    let mut s = path.as_os_str().to_owned();
    s.push(".tmp");
    PathBuf::from(s)
}

pub fn write_json<T: Serialize>(path: &Path, value: &T) -> NanoResult<()> {
    let bytes = serde_json::to_vec_pretty(value).map_err(|e| NanoError::Internal(format!("json: {e}")))?;
    write_atomic(path, &bytes)
}

pub fn read_json<T: DeserializeOwned>(path: &Path) -> NanoResult<T> {
    let len = std::fs::metadata(path)?.len();
    if len > MAX_STATE_BYTES {
        return Err(NanoError::ResourceExhausted(format!("{}: {len} bytes", path.display())));
    }
    let bytes = std::fs::read(path)?;
    serde_json::from_slice(&bytes).map_err(|e| NanoError::Integrity(format!("{}: {e}", path.display())))
}

/// f32 vectors as raw little-endian files (residual checkpoints, reference hidden states).
pub fn write_f32(path: &Path, v: &[f32]) -> NanoResult<()> {
    let mut bytes = Vec::with_capacity(v.len() * 4);
    for x in v {
        bytes.extend_from_slice(&x.to_le_bytes());
    }
    write_atomic(path, &bytes)
}

pub fn read_f32(path: &Path, expect_len: usize) -> NanoResult<Vec<f32>> {
    let len = std::fs::metadata(path)?.len();
    if len != expect_len as u64 * 4 {
        return Err(NanoError::Integrity(format!("{}: {len} bytes, expected {}", path.display(), expect_len * 4)));
    }
    let bytes = std::fs::read(path)?;
    Ok(bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
}

/// Lowercase hex SHA-256 of a file (streamed).
pub fn sha256_file(path: &Path) -> NanoResult<String> {
    let mut f = std::fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(hex(&h.finalize()))
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// Stable fingerprint of any serializable value.
pub fn fingerprint<T: Serialize>(v: &T) -> String {
    sha256_hex(&serde_json::to_vec(v).unwrap_or_default())[..16].to_string()
}
