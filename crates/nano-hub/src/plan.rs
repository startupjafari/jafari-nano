//! Download planning: which files to fetch for a chosen variant and components, and how
//! many bytes that is — so the Download Manager can show the size before starting.
//! Downloading itself is `nano-download`'s job.

use crate::card::{ModelCard, Variant};
use crate::files::{self, FileKind};
use crate::types::{ModelDetails, SourceKind, StorageFormat};
use nano_core::{NanoError, NanoResult};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Non-weight files to include (each only if the repository has it).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Components {
    pub config: bool,
    pub generation_config: bool,
    pub tokenizer: bool,
    pub license: bool,
    pub readme: bool,
    /// GGUF multimodal projector(s) (`mmproj-*.gguf`).
    pub projector: bool,
}

impl Default for Components {
    /// What a runtime needs: config, generation config, tokenizer, license.
    fn default() -> Self {
        Self { config: true, generation_config: true, tokenizer: true, license: true, readme: false, projector: false }
    }
}

impl Components {
    pub const NONE: Components = Components {
        config: false,
        generation_config: false,
        tokenizer: false,
        license: false,
        readme: false,
        projector: false,
    };

    fn wants(&self, kind: FileKind) -> bool {
        match kind {
            FileKind::Config => self.config,
            FileKind::GenerationConfig => self.generation_config,
            FileKind::Tokenizer => self.tokenizer,
            FileKind::License => self.license,
            FileKind::Readme => self.readme,
            FileKind::Projector => self.projector,
            _ => false,
        }
    }
}

/// What to download.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct PlanRequest {
    /// Variant id from [`ModelCard::variants`]. `None`: the only runnable variant
    /// (GGUF or safetensors) if there is exactly one, else no weights unless `include`
    /// selects them.
    pub variant: Option<String>,
    pub components: Components,
    /// Extra glob patterns (`*`, `**`, `?`) of paths to include.
    pub include: Vec<String>,
    /// Glob patterns removed from the result (applied last).
    pub exclude: Vec<String>,
}

/// One file of a plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlannedFile {
    pub path: String,
    pub size: Option<u64>,
    pub sha256: Option<String>,
    pub kind: FileKind,
}

/// The files to fetch and their total size.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DownloadPlan {
    pub source: SourceKind,
    pub id: String,
    pub revision: String,
    pub sha: Option<String>,
    pub variant: Option<String>,
    pub files: Vec<PlannedFile>,
    /// Sum of the known sizes.
    pub total_bytes: u64,
    /// Files whose size the source did not report (total is then a lower bound).
    pub unknown_sizes: usize,
    pub requires_auth: bool,
}

/// Build a plan from details (and the card derived from them).
pub fn plan_download(details: &ModelDetails, card: &ModelCard, req: &PlanRequest) -> NanoResult<DownloadPlan> {
    let variant: Option<&Variant> = match &req.variant {
        Some(id) => Some(card.variant(id).ok_or_else(|| {
            NanoError::InvalidInput(format!("unknown variant {id}; available: {}", variant_ids(card)))
        })?),
        None => {
            let runnable: Vec<&Variant> = card.variants.iter().filter(|v| v.format != StorageFormat::Other).collect();
            match runnable.as_slice() {
                [one] => Some(*one),
                [] => None,
                _ if !req.include.is_empty() => None,
                _ => {
                    return Err(NanoError::InvalidInput(format!("choose a variant: {}", variant_ids(card))));
                }
            }
        }
    };
    if let Some(v) = variant
        && !v.complete
    {
        return Err(NanoError::Integrity(format!("variant {} is missing shards in the repository listing", v.id)));
    }

    let mut chosen: BTreeSet<&str> = BTreeSet::new();
    if let Some(v) = variant {
        chosen.extend(v.files.iter().map(String::as_str));
    }
    let var_dir = variant.map_or("", |v| v.dir.as_str());
    for kind in [FileKind::Config, FileKind::GenerationConfig, FileKind::Tokenizer] {
        if !req.components.wants(kind) {
            continue;
        }
        // Prefer the variant's directory; fall back to the repository root.
        let in_dir: Vec<&str> = details
            .files
            .iter()
            .filter(|f| files::classify(&f.path) == kind && parent(&f.path) == var_dir)
            .map(|f| f.path.as_str())
            .collect();
        if in_dir.is_empty() && !var_dir.is_empty() {
            chosen.extend(
                details
                    .files
                    .iter()
                    .filter(|f| files::classify(&f.path) == kind && parent(&f.path).is_empty())
                    .map(|f| f.path.as_str()),
            );
        } else {
            chosen.extend(in_dir);
        }
    }
    for kind in [FileKind::License, FileKind::Readme] {
        if req.components.wants(kind) {
            chosen.extend(
                details
                    .files
                    .iter()
                    .filter(|f| files::classify(&f.path) == kind && parent(&f.path).is_empty())
                    .map(|f| f.path.as_str()),
            );
        }
    }
    if req.components.projector {
        chosen.extend(
            details
                .files
                .iter()
                .filter(|f| files::classify(&f.path) == FileKind::Projector && parent(&f.path) == var_dir)
                .map(|f| f.path.as_str()),
        );
    }
    for pat in &req.include {
        chosen.extend(details.files.iter().filter(|f| files::glob_match(pat, &f.path)).map(|f| f.path.as_str()));
    }
    let files: Vec<PlannedFile> = details
        .files
        .iter()
        .filter(|f| chosen.contains(f.path.as_str()))
        .filter(|f| !req.exclude.iter().any(|p| files::glob_match(p, &f.path)))
        .map(|f| PlannedFile {
            path: f.path.clone(),
            size: f.size,
            sha256: f.sha256.clone(),
            kind: files::classify(&f.path),
        })
        .collect();
    if files.is_empty() {
        return Err(NanoError::InvalidInput("the plan selects no files".into()));
    }
    Ok(DownloadPlan {
        source: details.source,
        id: details.id.clone(),
        revision: details.revision.clone(),
        sha: details.sha.clone(),
        variant: variant.map(|v| v.id.clone()),
        total_bytes: files.iter().filter_map(|f| f.size).fold(0u64, u64::saturating_add),
        unknown_sizes: files.iter().filter(|f| f.size.is_none()).count(),
        files,
        requires_auth: details.requires_auth(),
    })
}

fn parent(path: &str) -> &str {
    path.rsplit_once('/').map_or("", |(d, _)| d)
}

fn variant_ids(card: &ModelCard) -> String {
    if card.variants.is_empty() {
        return "(no weight files)".into();
    }
    card.variants.iter().map(|v| v.id.as_str()).collect::<Vec<_>>().join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::RepoFile;

    fn f(path: &str, size: Option<u64>) -> RepoFile {
        RepoFile { path: path.into(), size, sha256: None, lfs: false, download_url: None, accept_ranges: None }
    }

    fn repo() -> ModelDetails {
        let mut d = ModelDetails::new(SourceKind::HuggingFace, "o/m", "main");
        d.files = vec![
            f("README.md", Some(10)),
            f("LICENSE", Some(20)),
            f("config.json", Some(1)),
            f("generation_config.json", Some(1)),
            f("tokenizer.json", Some(100)),
            f("tokenizer_config.json", Some(5)),
            f("model-00001-of-00002.safetensors", Some(1000)),
            f("model-00002-of-00002.safetensors", Some(500)),
            f("model.safetensors.index.json", Some(3)),
            f("original/consolidated.00.pth", Some(1500)),
            f("original/tokenizer.model", Some(50)),
            f("m-Q4_K_M.gguf", None),
        ];
        d
    }

    #[test]
    fn safetensors_plan_with_components() {
        let d = repo();
        let c = ModelCard::from_details(&d);
        // Two runnable variants (safetensors + GGUF): a choice is required.
        assert!(plan_download(&d, &c, &PlanRequest::default()).is_err());
        let req = PlanRequest { variant: Some("safetensors:default".into()), ..Default::default() };
        let p = plan_download(&d, &c, &req).unwrap();
        let paths: Vec<&str> = p.files.iter().map(|f| f.path.as_str()).collect();
        assert_eq!(
            paths,
            [
                "LICENSE",
                "config.json",
                "generation_config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "model-00001-of-00002.safetensors",
                "model-00002-of-00002.safetensors",
                "model.safetensors.index.json"
            ]
        );
        assert_eq!(p.total_bytes, 20 + 1 + 1 + 100 + 5 + 1000 + 500 + 3);
        assert_eq!(p.unknown_sizes, 0);
    }

    #[test]
    fn gguf_only_and_globs() {
        let d = repo();
        let c = ModelCard::from_details(&d);
        let req =
            PlanRequest { variant: Some("gguf:Q4_K_M".into()), components: Components::NONE, ..Default::default() };
        let p = plan_download(&d, &c, &req).unwrap();
        assert_eq!(p.files.len(), 1);
        assert_eq!((p.total_bytes, p.unknown_sizes), (0, 1));
        let req = PlanRequest {
            components: Components::NONE,
            include: vec!["original/**".into()],
            exclude: vec!["*.model".into(), "**.model".into()],
            ..Default::default()
        };
        let p = plan_download(&d, &c, &req).unwrap();
        assert_eq!(p.files.iter().map(|f| f.path.as_str()).collect::<Vec<_>>(), ["original/consolidated.00.pth"]);
        let bad = PlanRequest { variant: Some("gguf:Q2_K".into()), ..Default::default() };
        assert!(plan_download(&d, &c, &bad).unwrap_err().to_string().contains("gguf:Q4_K_M"));
    }
}
