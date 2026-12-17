//! Local files and directories, including mounted network and corporate shares (SMB/NFS
//! mounts are plain paths to us; their latency only makes scans slower).
//!
//! A repository is a path: a directory (scanned to a bounded depth for safetensors
//! shards, GGUF files, config, tokenizer, LICENSE, README) or a single weight file.
//! Parameter counts are **counted** from safetensors / GGUF headers (positioned reads of
//! the headers only, never the weights). When `roots` is non-empty, every path must lie
//! under one of them after canonicalization (symlinks resolved), so an API caller cannot
//! read headers of arbitrary files.

use super::{ModelSource, matches_text, missing_file};
use crate::files::{self, FileKind};
use crate::gguf;
use crate::readme;
use crate::types::{
    ModelDetails, ModelSummary, ParamCount, ParamSource, RemoteFile, RepoFile, SearchPage, SearchQuery, SortBy,
    SourceKind, StorageFormat,
};
use async_trait::async_trait;
use nano_core::{NanoError, NanoResult};
use nano_tensor::{HfConfig, SafetensorsModel};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

const MAX_CONFIG_BYTES: u64 = 4 << 20;

#[derive(Debug, Clone)]
pub struct LocalConfig {
    /// Allowed roots (model library, mounted shares). Empty: any path (CLI use).
    pub roots: Vec<PathBuf>,
    /// Directory depth scanned below a repository (0 = only its own files).
    pub max_depth: usize,
    /// Directory entries visited per scan, at most.
    pub max_entries: usize,
}

impl Default for LocalConfig {
    fn default() -> Self {
        Self { roots: Vec::new(), max_depth: 2, max_entries: 20_000 }
    }
}

#[derive(Debug)]
pub struct LocalSource {
    roots: Vec<PathBuf>,
    max_depth: usize,
    max_entries: usize,
}

impl LocalSource {
    pub fn new(cfg: LocalConfig) -> NanoResult<Self> {
        let mut roots = Vec::with_capacity(cfg.roots.len());
        for r in cfg.roots {
            roots.push(
                r.canonicalize().map_err(|e| NanoError::config("hub.local.roots", format!("{}: {e}", r.display())))?,
            );
        }
        Ok(Self { roots, max_depth: cfg.max_depth, max_entries: cfg.max_entries.max(1) })
    }

    /// Canonical path, checked against the roots.
    fn check(&self, path: &Path) -> NanoResult<PathBuf> {
        let canon = path.canonicalize().map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => NanoError::NotFound { kind: "model", id: path.display().to_string() },
            _ => NanoError::Io(e),
        })?;
        if !self.roots.is_empty() && !self.roots.iter().any(|r| canon.starts_with(r)) {
            return Err(NanoError::PermissionDenied(format!("{} is outside the allowed model roots", path.display())));
        }
        Ok(canon)
    }

    fn details_blocking(&self, path: &Path) -> NanoResult<ModelDetails> {
        let canon = self.check(path)?;
        let display = canon.to_string_lossy().into_owned();
        let mut d = ModelDetails::new(SourceKind::Local, display, "local");
        let (dir, entries) = if canon.is_dir() {
            (canon.clone(), self.scan(&canon)?)
        } else {
            let kind = files::classify(&canon.to_string_lossy());
            if !matches!(kind, FileKind::Weights(_)) {
                return Err(NanoError::InvalidInput(format!("{} is not a model file or directory", canon.display())));
            }
            let parent = canon.parent().map(Path::to_path_buf).unwrap_or_default();
            let name = canon.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            let size = std::fs::metadata(&canon)?.len();
            (parent, vec![(name, size)])
        };
        if canon.is_dir() {
            // The id is an OS path; `ModelDetails::new` splits on '/', which on Windows
            // (`\\?\C:\…\model`) would leave the whole path as the name.
            if let Some(n) = canon.file_name() {
                d.name = n.to_string_lossy().into_owned();
            }
        } else {
            d.name = entries[0].0.clone();
        }
        let mut newest: Option<SystemTime> = None;
        for (rel, size) in &entries {
            let mut f = RepoFile::new(rel.clone(), Some(*size), None);
            let abs = dir.join(rel);
            if let Ok(m) = std::fs::metadata(&abs)
                && let Ok(t) = m.modified()
            {
                newest = newest.max(Some(t));
            }
            f.download_url = reqwest::Url::from_file_path(&abs).ok().map(|u| u.to_string());
            d.files.push(f);
        }
        d.updated = newest
            .and_then(|t| t.duration_since(SystemTime::UNIX_EPOCH).ok())
            .map(|dur| super::iso8601_utc(dur.as_secs() as i64));

        // config.json and README at the repository root.
        if canon.is_dir() {
            let cfg = dir.join("config.json");
            if cfg.is_file() && std::fs::metadata(&cfg)?.len() <= MAX_CONFIG_BYTES {
                d.config = HfConfig::from_file(&cfg).ok();
            }
            if let Some(text) = read_head(&dir.join("README.md"), readme::README_PREFIX_BYTES) {
                d.description = readme::first_paragraph(&text);
                d.license = front_matter_value(&text, "license");
            }
        }
        // Counted parameters: the root safetensors set (index or all shards).
        let st: Vec<PathBuf> = d
            .files
            .iter()
            .filter(|f| {
                !f.path.contains('/') && files::classify(&f.path) == FileKind::Weights(StorageFormat::Safetensors)
            })
            .map(|f| dir.join(&f.path))
            .collect();
        if !st.is_empty() {
            let model = if canon.is_dir() { SafetensorsModel::open(&dir) } else { SafetensorsModel::open_files(&st) };
            // A corrupt or incomplete set is an error of the card, not a silent "unknown".
            let m = model?;
            let mut by_dtype: BTreeMap<String, u64> = BTreeMap::new();
            for t in m.tensors() {
                *by_dtype.entry(t.dtype.safetensors_name().to_string()).or_default() += t.numel();
            }
            d.params = ParamCount::new(by_dtype.values().sum(), ParamSource::Counted);
            d.param_dtypes = by_dtype;
        }
        // GGUF facts from the first (name order) non-projector GGUF.
        if let Some(g) = d.files.iter().find(|f| files::classify(&f.path) == FileKind::Weights(StorageFormat::Gguf)) {
            let facts = gguf::read_facts(&dir.join(&g.path))?;
            if d.license.is_none() {
                d.license = facts.license.clone();
            }
            if !canon.is_dir()
                && let Some(n) = &facts.name
            {
                d.name = n.clone();
            }
            d.gguf = Some(facts);
        }
        Ok(d)
    }

    /// Relevant files under `dir` (relative `/`-paths, sizes), bounded by depth and count.
    fn scan(&self, dir: &Path) -> NanoResult<Vec<(String, u64)>> {
        let mut out = Vec::new();
        let mut visited = 0usize;
        let mut stack = vec![(dir.to_path_buf(), String::new(), 0usize)];
        while let Some((abs, rel, depth)) = stack.pop() {
            let rd = match std::fs::read_dir(&abs) {
                Ok(rd) => rd,
                Err(e) if depth > 0 => {
                    tracing::debug!(error = %e, "skipping unreadable directory");
                    continue;
                }
                Err(e) => return Err(e.into()),
            };
            for entry in rd {
                visited += 1;
                if visited > self.max_entries {
                    return Err(NanoError::ResourceExhausted(format!(
                        "{}: more than {} directory entries",
                        dir.display(),
                        self.max_entries
                    )));
                }
                let entry = entry?;
                let name = entry.file_name().to_string_lossy().into_owned();
                if name.starts_with('.') {
                    continue; // .git, .cache, hidden files
                }
                let child_rel = if rel.is_empty() { name.clone() } else { format!("{rel}/{name}") };
                // `metadata` follows symlinks: shares often link model folders.
                let Ok(meta) = std::fs::metadata(entry.path()) else { continue };
                if meta.is_dir() {
                    if depth < self.max_depth {
                        stack.push((entry.path(), child_rel, depth + 1));
                    }
                } else if meta.is_file() && files::classify(&name) != FileKind::Other {
                    out.push((child_rel, meta.len()));
                }
            }
        }
        out.sort();
        Ok(out)
    }

    fn search_blocking(&self, q: &SearchQuery) -> NanoResult<SearchPage> {
        if self.roots.is_empty() {
            return Err(NanoError::Unsupported("local: no roots configured to search".into()));
        }
        let mut hits: Vec<(SystemTime, ModelSummary)> = Vec::new();
        let mut visited = 0usize;
        for root in &self.roots {
            for entry in std::fs::read_dir(root)? {
                visited += 1;
                if visited > self.max_entries {
                    break;
                }
                let entry = entry?;
                let name = entry.file_name().to_string_lossy().into_owned();
                if name.starts_with('.') || !matches_text(&name, q.text.as_deref()) {
                    continue;
                }
                let Ok(meta) = std::fs::metadata(entry.path()) else { continue };
                let formats = if meta.is_dir() {
                    dir_formats(&entry.path())
                } else {
                    match files::classify(&name) {
                        FileKind::Weights(f) => vec![f],
                        _ => continue,
                    }
                };
                if formats.is_empty() || q.format.is_some_and(|f| !formats.contains(&f)) {
                    continue;
                }
                hits.push((
                    meta.modified().unwrap_or(SystemTime::UNIX_EPOCH),
                    ModelSummary {
                        source: SourceKind::Local,
                        id: entry.path().to_string_lossy().into_owned(),
                        author: None,
                        name,
                        task: None,
                        tags: Vec::new(),
                        formats,
                        downloads: None,
                        likes: None,
                        updated: meta
                            .modified()
                            .ok()
                            .and_then(|t| t.duration_since(SystemTime::UNIX_EPOCH).ok())
                            .map(|d| super::iso8601_utc(d.as_secs() as i64)),
                        license: None,
                        gate: None,
                        private: false,
                    },
                ));
            }
        }
        match q.sort {
            SortBy::Updated => hits.sort_by_key(|h| std::cmp::Reverse(h.0)),
            _ => hits.sort_by_key(|h| h.1.name.to_lowercase()),
        }
        let offset: usize = match &q.cursor {
            Some(c) => c.parse().map_err(|_| NanoError::InvalidInput("local: invalid cursor".into()))?,
            None => 0,
        };
        let limit = q.effective_limit() as usize;
        let total = hits.len();
        let items: Vec<ModelSummary> = hits.into_iter().skip(offset).take(limit).map(|(_, s)| s).collect();
        let next_cursor = (offset + limit < total).then(|| (offset + limit).to_string());
        Ok(SearchPage { items, next_cursor })
    }
}

/// Weight formats directly inside a directory (one level, cheap).
fn dir_formats(dir: &Path) -> Vec<StorageFormat> {
    let mut f = Vec::new();
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten().take(1000) {
            if let FileKind::Weights(fmt) = files::classify(&e.file_name().to_string_lossy())
                && fmt != StorageFormat::Other
                && !f.contains(&fmt)
            {
                f.push(fmt);
            }
        }
    }
    f.sort();
    f
}

fn read_head(path: &Path, max: usize) -> Option<String> {
    use std::io::Read;
    let file = std::fs::File::open(path).ok()?;
    let mut buf = Vec::with_capacity(max.min(64 * 1024));
    file.take(max as u64).read_to_end(&mut buf).ok()?;
    Some(String::from_utf8_lossy(&buf).into_owned())
}

/// A top-level scalar from YAML front matter (`license: apache-2.0`).
fn front_matter_value(text: &str, key: &str) -> Option<String> {
    let body = text.trim_start_matches('\u{feff}').strip_prefix("---")?;
    for line in body.lines().skip(1) {
        if line.trim_end() == "---" {
            break;
        }
        if let Some(v) = line.strip_prefix(key).and_then(|r| r.strip_prefix(':')) {
            let v = v.trim().trim_matches(['"', '\'']);
            return (!v.is_empty()).then(|| v.to_string());
        }
    }
    None
}

#[async_trait]
impl ModelSource for LocalSource {
    fn kind(&self) -> SourceKind {
        SourceKind::Local
    }

    async fn search(&self, q: &SearchQuery) -> NanoResult<SearchPage> {
        let me = self.clone_cfg();
        let q = q.clone();
        tokio::task::spawn_blocking(move || me.search_blocking(&q))
            .await
            .map_err(|e| NanoError::Internal(format!("local search task: {e}")))?
    }

    async fn details(&self, repo: &str, _revision: Option<&str>) -> NanoResult<ModelDetails> {
        let me = self.clone_cfg();
        let path = PathBuf::from(repo);
        tokio::task::spawn_blocking(move || me.details_blocking(&path))
            .await
            .map_err(|e| NanoError::Internal(format!("local scan task: {e}")))?
    }

    fn remote_file(&self, d: &ModelDetails, path: &str) -> NanoResult<RemoteFile> {
        let f = d.file(path).ok_or_else(|| missing_file(d, path))?;
        let url = f.download_url.clone().ok_or_else(|| missing_file(d, path))?;
        Ok(RemoteFile {
            url,
            filename: crate::types::file_name(path).to_string(),
            size: f.size,
            sha256: None,
            requires_auth: false,
            auth_host: None,
            accept_ranges: Some(true),
            headers: Vec::new(),
        })
    }
}

impl LocalSource {
    fn clone_cfg(&self) -> LocalSource {
        LocalSource { roots: self.roots.clone(), max_depth: self.max_depth, max_entries: self.max_entries }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn front_matter_license() {
        assert_eq!(front_matter_value("---\nlicense: apache-2.0\n---\n# x", "license").as_deref(), Some("apache-2.0"));
        assert_eq!(front_matter_value("# no front matter\nlicense: x", "license"), None);
    }
}
