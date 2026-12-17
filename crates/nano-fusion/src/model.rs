//! An input model: a Hugging Face–style directory with safetensors weights, `config.json`,
//! tokenizer files and (optionally) a README model card.

use crate::tokenizer::TokenizerFingerprint;
use nano_core::{NanoError, NanoResult};
use nano_tensor::{HfConfig, SafetensorsModel};
use serde::{Deserialize, Serialize};
use std::io::Read;
use std::path::{Path, PathBuf};

/// `config.json` above this size is refused (real ones are a few KiB).
pub const MAX_CONFIG_BYTES: u64 = 4 * 1024 * 1024;
/// Only the beginning of a README is read: the YAML front matter lives there.
pub const MAX_CARD_BYTES: u64 = 256 * 1024;

/// What the model card and config declare about lineage and licence.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelCard {
    /// README front matter `base_model` (string or list).
    pub base_model: Vec<String>,
    /// README front matter `license`.
    pub license: Option<String>,
    /// `config.json` `_name_or_path`.
    pub name_or_path: Option<String>,
}

/// An opened input model. Weights are not loaded: tensors are read on demand.
#[derive(Debug)]
pub struct FusionModel {
    pub dir: PathBuf,
    /// Directory name, used in reports.
    pub name: String,
    pub weights: SafetensorsModel,
    pub config: HfConfig,
    pub tokenizer: TokenizerFingerprint,
    pub card: ModelCard,
}

impl FusionModel {
    pub fn open(dir: &Path) -> NanoResult<Self> {
        if !dir.is_dir() {
            return Err(NanoError::NotFound { kind: "model directory", id: dir.display().to_string() });
        }
        let cfg_path = dir.join("config.json");
        let meta = std::fs::metadata(&cfg_path)
            .map_err(|_| NanoError::NotFound { kind: "config.json", id: dir.display().to_string() })?;
        if meta.len() > MAX_CONFIG_BYTES {
            return Err(NanoError::Integrity(format!("{}: config.json is {} bytes", dir.display(), meta.len())));
        }
        let config = HfConfig::from_file(&cfg_path)?;
        let weights = SafetensorsModel::open(dir)?;
        let tokenizer = TokenizerFingerprint::from_dir(dir)?;
        let mut card = read_card(dir)?;
        card.name_or_path = config.raw.get("_name_or_path").and_then(|v| v.as_str()).map(str::to_string);
        let name =
            dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| dir.display().to_string());
        Ok(Self { dir: dir.to_path_buf(), name, weights, config, tokenizer, card })
    }

    /// Number of transformer blocks: `num_hidden_layers`, else counted from tensor names.
    pub fn num_layers(&self) -> u64 {
        self.config.num_hidden_layers.unwrap_or_else(|| {
            self.weights.tensors().iter().filter_map(|t| crate::names::layer_index(&t.name)).max().map_or(0, |m| m + 1)
        })
    }

    /// Identifiers other models may use to name this one as their base: the directory name
    /// and `_name_or_path` (both compared by their last path segment).
    pub fn identities(&self) -> Vec<String> {
        let mut ids = vec![last_segment(&self.name)];
        if let Some(n) = &self.card.name_or_path {
            ids.push(last_segment(n));
        }
        ids.retain(|s| !s.is_empty());
        ids.dedup();
        ids
    }
}

/// Last `/`-separated segment, lower-cased (`HuggingFaceTB/SmolLM2-135M` → `smollm2-135m`).
pub fn last_segment(s: &str) -> String {
    s.trim_end_matches('/').rsplit('/').next().unwrap_or("").trim().to_ascii_lowercase()
}

fn read_card(dir: &Path) -> NanoResult<ModelCard> {
    let path = dir.join("README.md");
    if !path.is_file() {
        return Ok(ModelCard::default());
    }
    let mut buf = Vec::new();
    std::fs::File::open(&path)?.take(MAX_CARD_BYTES).read_to_end(&mut buf)?;
    Ok(parse_front_matter(&String::from_utf8_lossy(&buf)))
}

/// Minimal YAML front-matter reader for the two keys we need (`base_model`, `license`):
/// inline scalars, inline `[a, b]` lists and block `- item` lists.
pub fn parse_front_matter(text: &str) -> ModelCard {
    let mut card = ModelCard::default();
    let mut lines = text.lines();
    if lines.next().map(str::trim) != Some("---") {
        return card;
    }
    let mut current: Option<&str> = None;
    let clean = |s: &str| s.trim().trim_matches(|c| c == '"' || c == '\'').trim().to_string();
    for line in lines {
        if line.trim() == "---" {
            break;
        }
        let trimmed = line.trim_start();
        if let Some(item) = trimmed.strip_prefix("- ") {
            if current == Some("base_model") {
                let v = clean(item);
                if !v.is_empty() {
                    card.base_model.push(v);
                }
            }
            continue;
        }
        if line.starts_with(' ') || line.starts_with('\t') {
            continue;
        }
        let Some((key, value)) = line.split_once(':') else {
            current = None;
            continue;
        };
        let key = key.trim();
        current = Some(match key {
            "base_model" => "base_model",
            "license" => "license",
            _ => "",
        });
        let value = value.trim();
        if value.is_empty() {
            continue;
        }
        match key {
            "base_model" => {
                let inner = value.trim_start_matches('[').trim_end_matches(']');
                card.base_model.extend(inner.split(',').map(clean).filter(|s| !s.is_empty()));
            }
            "license" => card.license = Some(clean(value)),
            _ => {}
        }
    }
    card
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn front_matter_forms() {
        let c = parse_front_matter(
            "---\nlibrary_name: transformers\nlicense: apache-2.0\nbase_model:\n- HuggingFaceTB/SmolLM2-135M\ntags:\n- x\n---\n# t",
        );
        assert_eq!(c.base_model, vec!["HuggingFaceTB/SmolLM2-135M"]);
        assert_eq!(c.license.as_deref(), Some("apache-2.0"));
        let c = parse_front_matter("---\nbase_model: \"org/a\"\n---");
        assert_eq!(c.base_model, vec!["org/a"]);
        let c = parse_front_matter("---\nbase_model: [org/a, 'org/b']\n---");
        assert_eq!(c.base_model, vec!["org/a", "org/b"]);
        assert_eq!(parse_front_matter("# no front matter\nbase_model: x"), ModelCard::default());
        assert_eq!(last_segment("HuggingFaceTB/SmolLM2-135M/"), "smollm2-135m");
    }
}
