//! Metadata enrichment: [`ModelDetails`] → [`ModelCard`], the catalog view of a model
//! (ТЗ-3 §4). Every derived number says where it came from; nothing is invented when the
//! source does not tell (fields stay `None` / `Unknown`).

use crate::files::{self, FileKind};
use crate::params;
use crate::types::{Gate, ModelDetails, ParamCount, ParamSource, RepoFile, SourceKind, StorageFormat};
use nano_core::{NanoError, NanoResult};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Architectures the Jafari Neural Runtime (`nano-runtime`, backend `jafari-runtime`) runs.
/// `tests/runtime_architectures.rs` checks this list against the runtime's adapters.
pub const NANO_RUNTIME_ARCHITECTURES: &[&str] = &["LlamaForCausalLM", "Qwen2ForCausalLM", "Qwen3ForCausalLM"];

/// Fixed part of the runtime overhead in [`Requirements`] (compute buffers, scratch,
/// runtime itself). A heuristic, not a measurement.
pub const OVERHEAD_FIXED_BYTES: u64 = 256 << 20;
/// Proportional part of the overhead, in percent of the weights.
pub const OVERHEAD_PERCENT: u64 = 5;
/// Context used by [`ModelCard::requirements`] when the caller gives none and the model
/// declares a larger one (KV for 128K tokens would dwarf the weights).
pub const DEFAULT_CONTEXT: u64 = 4096;

/// Who can run a variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Runner {
    /// llama.cpp (`llama-server`) — any GGUF.
    LlamaCpp,
    /// Jafari Neural Runtime — float safetensors of an allow-listed architecture.
    NanoRuntime,
}

/// What a model does, derived from the hub's task and tags.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Capability {
    TextGeneration,
    Chat,
    Embeddings,
    Reranking,
    Vision,
    Speech,
    ImageGeneration,
    Classification,
    Tools,
    Code,
    Reasoning,
}

/// One downloadable set of weights: a GGUF quant (possibly split), a safetensors set,
/// or another weight format.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Variant {
    /// Stable id inside the repository, e.g. `gguf:Q4_K_M`, `safetensors:BF16`.
    pub id: String,
    pub format: StorageFormat,
    /// GGUF tag, safetensors dtype, or the `quantization_config` method (`gptq-4bit`).
    pub quantization: Option<String>,
    /// The number in the quantization name (Q4_K_M → 4). Not the real bits per weight.
    pub nominal_bits: Option<f32>,
    /// Measured: weight bytes × 8 / parameters, when both are known.
    pub bits_per_weight: Option<f64>,
    /// Directory inside the repository (`""` for the root).
    pub dir: String,
    /// Weight files (and the safetensors index), in shard order.
    pub files: Vec<String>,
    /// Sum of the file sizes; `None` when a size is unknown.
    pub total_bytes: Option<u64>,
    /// All shards `1..=N` are present.
    pub complete: bool,
    /// Float weights a codec can re-encode (`nano-genome`).
    pub float_weights: bool,
}

/// Memory estimate for running one variant at one context length.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Requirements {
    pub variant: String,
    pub context: u64,
    /// Weights in RAM on `runner` (the Jafari runtime holds f16 weights as f32).
    pub weights_bytes: u64,
    /// KV cache for `context` tokens in the runner's element type; `None` when the config
    /// is unknown.
    pub kv_cache_bytes: Option<u64>,
    /// Runtime the estimate is for: `llama_cpp` for GGUF, `nano_runtime` for float
    /// safetensors of a supported architecture, `None` when neither runs the variant as is
    /// (a GGUF conversion for llama.cpp is then assumed).
    #[serde(default)]
    pub runner: Option<Runner>,
    /// KV element size: 4 on the Jafari runtime (f32 KV cache), 2 on llama.cpp (f16).
    #[serde(default)]
    pub kv_bytes_per_element: u64,
    /// Heuristic: [`OVERHEAD_FIXED_BYTES`] + [`OVERHEAD_PERCENT`] % of the weights.
    pub overhead_bytes: u64,
    /// weights + KV (0 if unknown) + overhead.
    pub ram_bytes: u64,
    pub disk_bytes: u64,
    /// `estimate` always; KV is exact for the formula, overhead is a heuristic.
    pub method: String,
}

/// The catalog card of a model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelCard {
    pub source: SourceKind,
    pub id: String,
    pub name: String,
    pub author: Option<String>,
    pub description: Option<String>,
    pub revision: String,
    pub sha: Option<String>,
    pub web_url: Option<String>,
    pub architecture: Option<String>,
    pub model_type: Option<String>,
    pub params: ParamCount,
    /// For MoE: parameters active per token (estimate).
    pub active_params: Option<ParamCount>,
    pub formats: Vec<StorageFormat>,
    pub variants: Vec<Variant>,
    /// Sum of all listed file sizes (`None` if any is unknown).
    pub repo_bytes: Option<u64>,
    pub license: Option<String>,
    pub languages: Vec<String>,
    pub tags: Vec<String>,
    pub task: Option<String>,
    pub base_models: Vec<String>,
    pub context_length: Option<u64>,
    pub capabilities: Vec<Capability>,
    pub gate: Gate,
    pub private: bool,
    pub requires_auth: bool,
    pub runnable_by: Vec<Runner>,
    pub optimizable: bool,
    /// Models with equal families have tensor-compatible shapes (merge candidates for
    /// `nano-fusion`): `architecture:h<hidden>:l<layers>:v<vocab>`.
    pub merge_family: Option<String>,
    pub kv_bytes_per_token_f16: Option<u64>,
    pub has_tokenizer: bool,
    pub has_config: bool,
    pub downloads: Option<u64>,
    pub likes: Option<u64>,
    pub updated: Option<String>,
}

impl ModelCard {
    pub fn from_details(d: &ModelDetails) -> Self {
        let cfg = d.config.as_ref();
        let architecture = cfg.and_then(|c| c.architecture.clone()).or_else(|| d.gguf.as_ref()?.architecture.clone());
        let model_type = cfg.and_then(|c| c.model_type.clone());

        let params = if d.params.value.is_some() {
            d.params
        } else if let Some(n) = d.gguf.as_ref().and_then(|g| g.params) {
            ParamCount::new(n, if d.source == SourceKind::Local { ParamSource::Counted } else { ParamSource::Reported })
        } else if let Some(n) = cfg.and_then(params::dense_params) {
            ParamCount::new(n, ParamSource::Computed)
        } else {
            ParamCount::UNKNOWN
        };
        let active_params = match (cfg, params.value) {
            (Some(c), Some(total)) if c.moe.is_some() => Some(
                params::moe_active_estimate(c, total)
                    .map_or(ParamCount::UNKNOWN, |n| ParamCount::new(n, ParamSource::Estimate)),
            ),
            _ => None,
        };

        let variants = build_variants(d, params.value);
        let mut formats: Vec<StorageFormat> = variants.iter().map(|v| v.format).collect();
        formats.sort();
        formats.dedup();

        let context_length = cfg
            .and_then(|c| {
                c.max_position_embeddings.or_else(|| {
                    ["max_sequence_length", "seq_length", "n_positions"]
                        .iter()
                        .find_map(|k| c.raw.get(*k).and_then(serde_json::Value::as_u64))
                })
            })
            .or_else(|| d.gguf.as_ref()?.context_length);

        let has_projector = d.files.iter().any(|f| files::classify(&f.path) == FileKind::Projector);
        let capabilities = capabilities(d.task.as_deref(), &d.tags, has_projector);

        let float_st = variants.iter().any(|v| v.format == StorageFormat::Safetensors && v.float_weights);
        let mut runnable_by = Vec::new();
        if variants.iter().any(|v| v.format == StorageFormat::Gguf) {
            runnable_by.push(Runner::LlamaCpp);
        }
        if float_st && architecture.as_deref().is_some_and(|a| NANO_RUNTIME_ARCHITECTURES.contains(&a)) {
            runnable_by.push(Runner::NanoRuntime);
        }
        let merge_family = cfg.and_then(|c| {
            Some(format!(
                "{}:h{}:l{}:v{}",
                c.architecture.as_ref()?,
                c.hidden_size?,
                c.num_hidden_layers?,
                c.vocab_size?
            ))
        });
        let repo_bytes = d.files.iter().try_fold(0u64, |acc, f| f.size.map(|s| acc.saturating_add(s)));

        let kinds: Vec<FileKind> = d.files.iter().map(|f| files::classify(&f.path)).collect();
        ModelCard {
            source: d.source,
            id: d.id.clone(),
            name: d.name.clone(),
            author: d.author.clone(),
            description: d.description.clone(),
            revision: d.revision.clone(),
            sha: d.sha.clone(),
            web_url: d.web_url.clone(),
            architecture,
            model_type,
            params,
            active_params,
            formats,
            variants,
            repo_bytes,
            license: d.license.clone().or_else(|| d.gguf.as_ref()?.license.clone()),
            languages: d.languages.clone(),
            tags: d.tags.clone(),
            task: d.task.clone(),
            base_models: d.base_models.clone(),
            context_length,
            capabilities,
            gate: d.gate,
            private: d.private,
            requires_auth: d.requires_auth(),
            runnable_by,
            optimizable: float_st,
            merge_family,
            kv_bytes_per_token_f16: cfg.and_then(|c| c.kv_bytes_per_token(2)),
            has_tokenizer: kinds.contains(&FileKind::Tokenizer),
            has_config: kinds.contains(&FileKind::Config),
            downloads: d.downloads,
            likes: d.likes,
            updated: d.updated.clone(),
        }
    }

    pub fn variant(&self, id: &str) -> Option<&Variant> {
        self.variants.iter().find(|v| v.id == id)
    }

    /// Estimate memory for `variant` at `context` tokens (default: the model's context
    /// capped at [`DEFAULT_CONTEXT`]).
    pub fn requirements(&self, variant: &str, context: Option<u64>) -> NanoResult<Requirements> {
        let v =
            self.variant(variant).ok_or_else(|| NanoError::NotFound { kind: "variant", id: variant.to_string() })?;
        let weights = v
            .total_bytes
            .ok_or_else(|| NanoError::NotApplicable { reason: format!("size of variant {variant} is unknown") })?;
        let context =
            context.unwrap_or_else(|| self.context_length.map_or(DEFAULT_CONTEXT, |c| c.min(DEFAULT_CONTEXT)));
        let runner = self.runner_for(v);
        // KV element: the Jafari runtime keeps K/V in f32, llama-server in f16 (its default
        // cache type).
        let kv_elem: u64 = if runner == Some(Runner::NanoRuntime) { 4 } else { 2 };
        let kv = self.kv_bytes_per_token_f16.map(|b| (b / 2).saturating_mul(kv_elem).saturating_mul(context));
        // The Jafari runtime keeps bf16 matrices as bf16 and widens other floats (f16) to f32.
        let ram_weights = match (runner, v.quantization.as_deref()) {
            (Some(Runner::NanoRuntime), Some(q)) if q.eq_ignore_ascii_case("f16") => weights.saturating_mul(2),
            _ => weights,
        };
        let overhead = OVERHEAD_FIXED_BYTES.saturating_add(ram_weights / 100 * OVERHEAD_PERCENT);
        Ok(Requirements {
            variant: v.id.clone(),
            context,
            weights_bytes: ram_weights,
            kv_cache_bytes: kv,
            runner,
            kv_bytes_per_element: kv_elem,
            overhead_bytes: overhead,
            ram_bytes: ram_weights.saturating_add(kv.unwrap_or(0)).saturating_add(overhead),
            disk_bytes: weights,
            method: "estimate".into(),
        })
    }

    /// The runtime that would run `v` as downloaded.
    pub fn runner_for(&self, v: &Variant) -> Option<Runner> {
        match v.format {
            StorageFormat::Gguf => Some(Runner::LlamaCpp),
            StorageFormat::Safetensors if v.float_weights && self.runnable_by.contains(&Runner::NanoRuntime) => {
                Some(Runner::NanoRuntime)
            }
            _ => None,
        }
    }
}

/// Map hub task + tags to capabilities.
pub fn capabilities(task: Option<&str>, tags: &[String], has_projector: bool) -> Vec<Capability> {
    use Capability::*;
    let mut out = Vec::new();
    let mut add = |c| {
        if !out.contains(&c) {
            out.push(c);
        }
    };
    let task_caps = |t: &str| -> &'static [Capability] {
        match t {
            "text-generation" | "text2text-generation" => &[TextGeneration],
            "chat" | "conversational" => &[TextGeneration, Chat],
            "feature-extraction" | "sentence-similarity" | "sentence-embedding" => &[Embeddings],
            "text-ranking" => &[Reranking],
            "image-text-to-text"
            | "visual-question-answering"
            | "video-text-to-text"
            | "any-to-any"
            | "multimodal-dialogue" => &[Vision, TextGeneration],
            "image-to-text" => &[Vision],
            "automatic-speech-recognition"
            | "text-to-speech"
            | "audio-text-to-text"
            | "text-to-audio"
            | "audio-to-audio" => &[Speech],
            "text-to-image" | "image-to-image" | "text-to-video" => &[ImageGeneration],
            "text-classification" | "token-classification" | "zero-shot-classification" | "image-classification" => {
                &[Classification]
            }
            _ => &[],
        }
    };
    if let Some(t) = task {
        task_caps(t).iter().for_each(|c| add(*c));
    }
    for tag in tags {
        let t = tag.to_ascii_lowercase();
        task_caps(&t).iter().for_each(|c| add(*c));
        match t.as_str() {
            "function-calling" | "tool-use" | "tools" | "function_calling" => add(Tools),
            "code" | "coder" | "coding" => add(Code),
            "reasoning" | "thinking" => add(Reasoning),
            "sentence-transformers" | "embeddings" => add(Embeddings),
            "reranker" => add(Reranking),
            "vision" | "multimodal" => add(Vision),
            _ => {}
        }
    }
    if has_projector {
        add(Vision);
    }
    out.sort();
    out
}

/// Group weight files into variants.
pub fn build_variants(d: &ModelDetails, params: Option<u64>) -> Vec<Variant> {
    // key → (format, dir, files)
    let mut groups: BTreeMap<(StorageFormat, String, String), Vec<&RepoFile>> = BTreeMap::new();
    for f in &d.files {
        let kind = files::classify(&f.path);
        let (dir, name) = match f.path.rsplit_once('/') {
            Some((d, n)) => (d.to_string(), n),
            None => (String::new(), f.path.as_str()),
        };
        let key = match kind {
            FileKind::Weights(StorageFormat::Gguf) => {
                let base = files::shard_info(name).map_or_else(|| name.to_string(), |(_, _, b)| b);
                (StorageFormat::Gguf, dir, base)
            }
            FileKind::Weights(StorageFormat::Safetensors) | FileKind::WeightIndex => {
                (StorageFormat::Safetensors, dir, String::new())
            }
            FileKind::Weights(StorageFormat::Other) => {
                let ext = name.rsplit_once('.').map_or("", |(_, e)| e).to_ascii_lowercase();
                (StorageFormat::Other, dir, ext)
            }
            _ => continue,
        };
        groups.entry(key).or_default().push(f);
    }
    let cfg = d.config.as_ref();
    let st_quant = safetensors_quant(d);
    // Local GGUF facts describe one file: use its file type only when it is the only GGUF.
    let single_gguf = groups.keys().filter(|k| k.0 == StorageFormat::Gguf).count() == 1;
    let mut out: Vec<Variant> = Vec::new();
    for ((format, dir, base), mut group) in groups {
        // A lone index without shards is not a variant.
        if group.iter().all(|f| files::classify(&f.path) == FileKind::WeightIndex) {
            continue;
        }
        group.sort_by(|a, b| a.path.cmp(&b.path));
        let names: Vec<&str> = group.iter().map(|f| crate::types::file_name(&f.path)).collect();
        let complete = shards_complete(&names);
        let (quantization, float_weights) = match format {
            StorageFormat::Gguf => {
                let tag = files::quant_tag(&base)
                    .or_else(|| d.gguf.as_ref().filter(|_| single_gguf).and_then(|g| g.quantization.clone()));
                let float = tag.as_deref().is_some_and(|t| matches!(t, "F16" | "BF16" | "F32"));
                (tag, float)
            }
            StorageFormat::Safetensors => st_quant.clone(),
            StorageFormat::Other => (cfg.and_then(|c| c.torch_dtype.as_deref()).map(files::normalize_dtype), false),
        };
        let nominal_bits = quantization.as_deref().and_then(|q| {
            files::nominal_bits(q).or_else(|| files::dtype_bits(q)).or_else(|| {
                // `gptq-4bit` style
                q.rsplit('-').next()?.strip_suffix("bit")?.parse().ok()
            })
        });
        let total_bytes = group.iter().try_fold(0u64, |acc, f| f.size.map(|s| acc.saturating_add(s)));
        let weight_bytes = group
            .iter()
            .filter(|f| files::classify(&f.path) != FileKind::WeightIndex)
            .try_fold(0u64, |acc, f| f.size.map(|s| acc.saturating_add(s)));
        let bits_per_weight = match (weight_bytes, params) {
            (Some(b), Some(p)) if p > 0 && format != StorageFormat::Other => Some(b as f64 * 8.0 / p as f64),
            _ => None,
        };
        let label = match format {
            StorageFormat::Gguf => "gguf",
            StorageFormat::Safetensors => "safetensors",
            StorageFormat::Other => "other",
        };
        let qual = match format {
            StorageFormat::Other => base.clone(),
            _ => quantization.clone().unwrap_or_else(|| "default".into()),
        };
        out.push(Variant {
            id: format!("{label}:{qual}"),
            format,
            quantization,
            nominal_bits,
            bits_per_weight,
            dir: dir.clone(),
            files: group.iter().map(|f| f.path.clone()).collect(),
            total_bytes,
            complete,
            float_weights,
        });
        // Disambiguate ids that collide (same quant in two directories / two GGUF bases).
        let last = out.len() - 1;
        if out[..last].iter().any(|v| v.id == out[last].id) {
            let suffix = if dir.is_empty() { base.clone() } else { dir };
            out[last].id = format!("{}@{}", out[last].id, suffix);
        }
    }
    out
}

/// Quantization label and float-ness of the safetensors weights.
fn safetensors_quant(d: &ModelDetails) -> (Option<String>, bool) {
    if let Some(q) = d.config.as_ref().and_then(|c| c.raw.get("quantization_config")) {
        let method = q.get("quant_method").and_then(|m| m.as_str()).unwrap_or("quantized");
        let bits = q.get("bits").and_then(serde_json::Value::as_u64);
        let label = match bits {
            Some(b) => format!("{method}-{b}bit"),
            None => method.to_string(),
        };
        return (Some(label), false);
    }
    // Dtype with the most parameters; float only if every weight dtype is float.
    if !d.param_dtypes.is_empty() {
        let main = d.param_dtypes.iter().max_by_key(|(_, n)| **n).map(|(k, _)| files::normalize_dtype(k));
        let float = d.param_dtypes.keys().all(|k| files::is_float_dtype(k));
        return (main, float);
    }
    match d.config.as_ref().and_then(|c| c.torch_dtype.as_deref()) {
        Some(t) => (Some(files::normalize_dtype(t)), files::is_float_dtype(t)),
        // Unknown dtype: plain safetensors without a quantization config are float in
        // practice, but we do not claim it.
        None => (None, false),
    }
}

/// Every `-0000i-of-0000N` shard present (or no shard markers at all).
fn shards_complete(names: &[&str]) -> bool {
    let mut count = None;
    let mut seen = std::collections::BTreeSet::new();
    for n in names {
        if let Some((i, c, _)) = files::shard_info(n) {
            if *count.get_or_insert(c) != c {
                return false;
            }
            seen.insert(i);
        }
    }
    match count {
        None => true,
        Some(c) => (1..=c).all(|i| seen.contains(&i)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(path: &str, size: u64) -> RepoFile {
        RepoFile {
            path: path.into(),
            size: Some(size),
            sha256: None,
            lfs: false,
            download_url: None,
            accept_ranges: None,
        }
    }

    #[test]
    fn gguf_variants_split_and_bits() {
        let mut d = ModelDetails::new(SourceKind::HuggingFace, "o/m-GGUF", "main");
        d.files = vec![
            file("m-Q4_K_M.gguf", 500),
            file("m-Q8_0-00001-of-00002.gguf", 500),
            file("m-Q8_0-00002-of-00002.gguf", 500),
            file("m-F16-00001-of-00002.gguf", 1000),
            file("mmproj-m-f16.gguf", 10),
            file("README.md", 1),
        ];
        d.gguf = Some(crate::types::GgufFacts { params: Some(1000), context_length: Some(8192), ..Default::default() });
        d.task = Some("text-generation".into());
        let c = ModelCard::from_details(&d);
        let ids: Vec<&str> = c.variants.iter().map(|v| v.id.as_str()).collect();
        assert_eq!(ids, ["gguf:F16", "gguf:Q4_K_M", "gguf:Q8_0"]);
        let q8 = c.variant("gguf:Q8_0").unwrap();
        assert!(q8.complete && q8.files.len() == 2 && q8.total_bytes == Some(1000));
        assert_eq!(q8.bits_per_weight, Some(8.0));
        assert!(!c.variant("gguf:F16").unwrap().complete);
        assert_eq!(c.params, ParamCount::new(1000, ParamSource::Reported));
        assert_eq!(c.runnable_by, vec![Runner::LlamaCpp]);
        assert!(!c.optimizable);
        assert_eq!(c.capabilities, vec![Capability::TextGeneration, Capability::Vision]);
        assert_eq!(c.context_length, Some(8192));
    }

    #[test]
    fn kv_estimate_follows_the_runner() {
        let mut d = ModelDetails::new(SourceKind::Local, "/m", "local");
        d.files = vec![
            file("model.safetensors", 400),
            file("m-Q4_K_M.gguf", 100),
            file("config.json", 1),
            file("tokenizer.json", 1),
        ];
        d.config =
            Some(nano_tensor::HfConfig::from_json(include_str!("../tests/fixtures/hf_config_smollm2.json")).unwrap());
        let c = ModelCard::from_details(&d);
        let kv_f16 = c.kv_bytes_per_token_f16.unwrap();
        let g = c.requirements("gguf:Q4_K_M", Some(1000)).unwrap();
        assert_eq!(
            (g.runner, g.kv_bytes_per_element, g.kv_cache_bytes),
            (Some(Runner::LlamaCpp), 2, Some(kv_f16 * 1000))
        );
        let st = c.variants.iter().find(|v| v.format == StorageFormat::Safetensors).unwrap().id.clone();
        let n = c.requirements(&st, Some(1000)).unwrap();
        assert_eq!((n.runner, n.kv_bytes_per_element), (Some(Runner::NanoRuntime), 4));
        assert_eq!(n.kv_cache_bytes, Some(kv_f16 * 2 * 1000), "f32 KV is twice llama.cpp's f16");
    }

    #[test]
    fn safetensors_card_from_config() {
        let mut d = ModelDetails::new(SourceKind::Local, "/m", "local");
        d.files = vec![
            file("model-00001-of-00002.safetensors", 100),
            file("model-00002-of-00002.safetensors", 100),
            file("model.safetensors.index.json", 1),
            file("config.json", 1),
            file("tokenizer.json", 1),
        ];
        d.config =
            Some(nano_tensor::HfConfig::from_json(include_str!("../tests/fixtures/hf_config_smollm2.json")).unwrap());
        let c = ModelCard::from_details(&d);
        assert_eq!(c.params, ParamCount::new(134_515_008, ParamSource::Computed));
        assert_eq!(c.variants.len(), 1);
        let v = &c.variants[0];
        assert_eq!(v.id, "safetensors:BF16");
        assert!(v.complete && v.float_weights && v.files.len() == 3);
        assert_eq!(c.runnable_by, vec![Runner::NanoRuntime]);
        assert!(c.optimizable && c.has_tokenizer && c.has_config);
        assert_eq!(c.merge_family.as_deref(), Some("LlamaForCausalLM:h576:l30:v49152"));
        let r = c.requirements("safetensors:BF16", Some(2048)).unwrap();
        // The Jafari runtime runs it and keeps the KV cache in f32: 2 · layers · kv_dim · 4.
        assert_eq!((r.runner, r.kv_bytes_per_element), (Some(Runner::NanoRuntime), 4));
        assert_eq!(r.kv_cache_bytes, Some(2 * 30 * 3 * 64 * 4 * 2048));
        assert_eq!(r.ram_bytes, 201 + r.kv_cache_bytes.unwrap() + OVERHEAD_FIXED_BYTES + 201 / 100 * 5);
        assert!(c.requirements("nope", None).is_err());
    }

    #[test]
    fn quantized_safetensors_are_not_optimizable() {
        let mut d = ModelDetails::new(SourceKind::HuggingFace, "o/m-GPTQ", "main");
        d.files = vec![file("model.safetensors", 10)];
        d.config = Some(
            nano_tensor::HfConfig::from_json(
                r#"{"architectures":["LlamaForCausalLM"],"quantization_config":{"quant_method":"gptq","bits":4}}"#,
            )
            .unwrap(),
        );
        let c = ModelCard::from_details(&d);
        assert_eq!(c.variants[0].quantization.as_deref(), Some("gptq-4bit"));
        assert_eq!(c.variants[0].nominal_bits, Some(4.0));
        assert!(!c.optimizable && c.runnable_by.is_empty());
    }
}
