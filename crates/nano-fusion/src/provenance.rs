//! `jafari_fusion.json`: where a merged model came from.
//!
//! Every output carries the exact inputs (sha256 of each file), the method with all its
//! parameters, the seed, the tool version and the time — enough to reproduce the merge
//! bit for bit and to let the License Engine trace origin.

use crate::tokenizer::hex;
use nano_core::NanoResult;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::{Path, PathBuf};

pub const PROVENANCE_FILE: &str = "jafari_fusion.json";
pub const PROVENANCE_FORMAT: u32 = 1;
pub const TOOL: &str = "jafari-nano/nano-fusion";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileHash {
    pub name: String,
    pub bytes: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InputRecord {
    /// `base` or `input`.
    pub role: String,
    pub name: String,
    pub path: PathBuf,
    pub architecture: Option<String>,
    pub license: Option<String>,
    pub declared_base_model: Vec<String>,
    pub files: Vec<FileHash>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Provenance {
    pub format: u32,
    pub tool: String,
    pub tool_version: String,
    pub created_at: String,
    pub experimental: bool,
    /// The merge method with every parameter, as given.
    pub method: serde_json::Value,
    pub seed: u64,
    pub tokenizer_donor: String,
    pub inputs: Vec<InputRecord>,
    pub outputs: Vec<FileHash>,
    pub compatibility: serde_json::Value,
    pub validation: serde_json::Value,
    pub stats: serde_json::Value,
    /// Extra records (e.g. the Adaptive Fusion candidate this output is).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra: Option<serde_json::Value>,
}

/// Streaming sha256 of a file (1 MiB buffer).
pub fn sha256_file(path: &Path) -> NanoResult<FileHash> {
    let mut f = std::fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    let mut bytes = 0u64;
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
        bytes += n as u64;
    }
    Ok(FileHash {
        name: path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
        bytes,
        sha256: hex(&h.finalize()),
    })
}

/// Files of a model directory that define it: weights, index, config, tokenizer files.
pub fn model_files(dir: &Path) -> NanoResult<Vec<PathBuf>> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file())
        .filter(|p| {
            let n = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            n.ends_with(".safetensors")
                || n == "model.safetensors.index.json"
                || n == "config.json"
                || crate::merge::TOKENIZER_FILES.contains(&n.as_str())
        })
        .collect();
    v.sort();
    Ok(v)
}

pub fn hash_model_files(dir: &Path) -> NanoResult<Vec<FileHash>> {
    model_files(dir)?.iter().map(|p| sha256_file(p)).collect()
}

/// Current UTC time as RFC 3339 (`2026-12-17T10:00:00Z`), without a date-time dependency.
pub fn utc_now() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    format_utc(secs)
}

pub fn format_utc(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    // Howard Hinnant's civil_from_days.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let mut y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    if m <= 2 {
        y += 1;
    }
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", rem / 3600, (rem % 3600) / 60, rem % 60)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utc_formatting() {
        assert_eq!(format_utc(0), "1970-01-01T00:00:00Z");
        assert_eq!(format_utc(951_782_400), "2000-02-29T00:00:00Z");
        assert_eq!(format_utc(1_797_465_600 + 3_723), "2026-12-17T01:02:03Z");
    }

    #[test]
    fn file_hash_known_value() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("x");
        std::fs::write(&p, b"abc").unwrap();
        let h = sha256_file(&p).unwrap();
        assert_eq!(h.sha256, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(h.bytes, 3);
    }
}
