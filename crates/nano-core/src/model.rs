//! Model metadata, lifecycle states and compatibility reports (ТЗ §2.3, §5).
//!
//! Terminology (ТЗ §2.3), kept strictly apart in code:
//! - **Model** — weights + metadata ([`ModelSpec`]); lives in the Model Registry.
//! - **Runtime** — the program that executes a model (llama-server build, Ollama, ...).
//! - **Backend** — Nano's adapter to a runtime ([`crate::inference::InferenceBackend`]).
//! - **Provider** — a remote endpoint (OpenAI-compatible API) reached through a backend.
//! - **Router** — decides *how* a request is solved; never loads models itself.

use crate::ids::ModelId;
use crate::inference::RuntimeLimits;
use crate::reason::ReasonDetail;
use crate::task::NeuralTier;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelFormat {
    Gguf,
    /// Static embedder (int8 table + tokenizer), executed in-process.
    Model2Vec,
    Onnx,
    /// No local weights: the model lives behind a provider endpoint.
    Remote,
    /// Hugging Face directory: `config.json` + `*.safetensors` shards (+ tokenizer files).
    /// Stored, inspected, merged and converted; runs on Jafari Neural Runtime (wave C),
    /// not on llama-server.
    Safetensors,
    /// A `.jng` set (Jafari Neural Genome container, TD-048); `path` is its first volume.
    Jng,
}

impl ModelFormat {
    /// Formats that llama-server cannot execute: they run on the Jafari Neural Runtime
    /// (`nano-runtime`, backend `jafari-runtime`) when their architecture is supported.
    /// Whether one *model* of such a format is runnable is [`ModelSpec::runtime_pending`].
    pub fn runtime_pending(self) -> bool {
        matches!(self, ModelFormat::Safetensors | ModelFormat::Jng)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            ModelFormat::Gguf => "gguf",
            ModelFormat::Model2Vec => "model2vec",
            ModelFormat::Onnx => "onnx",
            ModelFormat::Remote => "remote",
            ModelFormat::Safetensors => "safetensors",
            ModelFormat::Jng => "jng",
        }
    }
}

/// What a model/backend pair can do. A capability is advertised only when the backend
/// really implements it for that model (capability detection), never by assumption.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Capability {
    Chat,
    Completion,
    Embeddings,
    Rerank,
    Multimodal,
    Tokenize,
    Streaming,
    /// Constrained decoding (GBNF / JSON schema).
    Grammar,
    GpuOffload,
    /// Image input: the model has a linked multimodal projector (`mmproj`) that is enabled
    /// and the backend loads it. Effective, not static: see [`ModelSpec::vision_ready`].
    Vision,
}

/// Lifecycle of a model in the registry (ТЗ §5).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "state", content = "detail")]
pub enum ModelState {
    NotInstalled,
    Downloading { done_bytes: u64, total_bytes: Option<u64> },
    Verifying,
    Ready,
    Loading,
    Loaded,
    Busy,
    Unloading,
    Error(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum ModelSource {
    /// A file inside the managed models directory (paths are validated against it).
    Local { path: PathBuf },
    /// An external server or remote API speaking a supported protocol.
    Endpoint { url: String, provider: String, remote_model: String },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct License {
    /// SPDX id when known (`Apache-2.0`, `MIT`), otherwise `None`.
    pub spdx: Option<String>,
    /// Human-readable name as found in metadata or manifest.
    pub name: String,
    /// True for licenses that need explicit user acceptance (Gemma ToU, LFM, ...). TD-004.
    pub requires_acceptance: bool,
}

/// Everything known about a model before it is loaded.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelSpec {
    pub id: ModelId,
    pub display_name: String,
    pub format: ModelFormat,
    pub source: ModelSource,
    /// Lowercase hex SHA-256 of the weights file. Required for local models: loading is
    /// refused when the file does not match.
    pub sha256: Option<String>,
    pub size_bytes: Option<u64>,
    /// `general.architecture` from GGUF, e.g. `qwen35`, `llama`.
    pub architecture: Option<String>,
    /// e.g. `Q4_K_M`, `Q8_0`.
    pub quantization: Option<String>,
    pub parameters: Option<u64>,
    /// Trained context length from metadata.
    pub context_length: Option<u32>,
    pub n_layers: Option<u32>,
    /// KV cache bytes per token at f16, computed from GGUF metadata.
    pub kv_bytes_per_token: Option<u64>,
    pub tier: Option<NeuralTier>,
    pub capabilities: Vec<Capability>,
    pub license: Option<License>,
    /// Multimodal projector (`mmproj-*.gguf`) linked to a GGUF model: image input.
    /// Absent in specs written before vision support.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub projector: Option<ProjectorSpec>,
}

/// A GGUF multimodal projector (vision encoder + merger) linked to a language model.
/// llama-server loads it with `--mmproj`; it costs RAM (its weights plus the image
/// compute buffer), so it can be switched off per model without unlinking it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProjectorSpec {
    /// File name as shown to users (no directories).
    pub file: String,
    /// Resolved absolute path (inside the models directory or an allowed directory).
    pub path: PathBuf,
    /// Lowercase hex SHA-256; loading with vision re-checks it (stat first, like weights).
    pub sha256: String,
    pub size_bytes: u64,
    /// `general.basename`/`general.name` of the projector, when present.
    pub name: Option<String>,
    /// `clip.projector_type`, e.g. `qwen3vl_merger`.
    pub projector_type: Option<String>,
    /// `clip.vision.image_size` (the encoder's native side in pixels).
    pub image_size: Option<u32>,
    /// `clip.vision.patch_size` × `clip.vision.spatial_merge_size`: pixels per side of one
    /// image token after merging (Qwen-VL: 16 × 2 = 32), when known.
    pub pixels_per_token: Option<u32>,
    /// License of the projector file itself (License Engine, from its GGUF metadata).
    pub license: Option<License>,
    /// Load the projector with the model. `false` keeps it linked but saves its RAM.
    pub enabled: bool,
    /// Modification time (ns since the epoch) and inode when `sha256` was computed.
    #[serde(default)]
    pub mtime_ns: i128,
    #[serde(default)]
    pub inode: u64,
    /// Nano placed the file (copy, link, move, download) and may delete it with the model.
    #[serde(default)]
    pub owned: bool,
}

impl ModelSpec {
    pub fn has(&self, c: Capability) -> bool {
        self.capabilities.contains(&c)
    }

    /// The model accepts images: a linked projector that is switched on. Global switches
    /// (config, hardware profile) are applied by the Model Manager on top of this.
    pub fn vision_ready(&self) -> bool {
        self.format == ModelFormat::Gguf && self.projector.as_ref().is_some_and(|p| p.enabled)
    }

    /// A safetensors / `.jng` model that no backend executes: the Jafari runtime refused its
    /// architecture or files when the model was registered (capabilities are advertised
    /// only for what really runs, so an empty list on these formats means "not runnable").
    /// Such models are stored, inspected, converted and merged, never loaded or routed to.
    pub fn runtime_pending(&self) -> bool {
        self.format.runtime_pending() && self.capabilities.is_empty()
    }
}

/// Whether a number was estimated from metadata or measured on a real load.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Confidence {
    Estimated,
    Measured,
}

/// Memory needed to run a model with given limits. Estimates are refined from
/// measured loads (ТЗ §5: "не гарантируй точность оценок памяти").
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct Footprint {
    pub weights_bytes: u64,
    pub kv_bytes: u64,
    pub compute_bytes: u64,
    /// Runtime process overhead + safety margin.
    pub overhead_bytes: u64,
    /// Portion placed in VRAM when offloading.
    pub vram_bytes: u64,
    pub confidence: Option<Confidence>,
}

impl Footprint {
    pub fn ram_bytes(&self) -> u64 {
        (self.weights_bytes + self.kv_bytes + self.compute_bytes + self.overhead_bytes).saturating_sub(self.vram_bytes)
    }
}

/// Model Compatibility Report (ТЗ §5).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompatibilityReport {
    pub model: ModelId,
    pub compatible: bool,
    /// Backend that would run it (`llama-server`, `openai-compatible`, ...).
    pub backend: Option<String>,
    /// Runtime build/version, e.g. `llama.cpp b12859`.
    pub runtime: Option<String>,
    /// `cpu`, `cuda:0`, ...
    pub device: String,
    pub required_ram_bytes: u64,
    pub available_ram_bytes: u64,
    pub required_vram_bytes: u64,
    pub available_vram_bytes: u64,
    pub footprint: Footprint,
    /// Hard blockers (why `compatible == false`).
    pub blockers: Vec<String>,
    /// Soft risks and limitations (reduced context, license needs acceptance, ...).
    pub warnings: Vec<String>,
    pub recommended: Option<RuntimeLimits>,
    /// `blockers` as localizable reasons (`code` + `params`), same order and length; the
    /// `message` of each equals the string in `blockers`. Absent in reports written by
    /// older builds.
    #[serde(default)]
    pub blocker_details: Vec<ReasonDetail>,
    /// `warnings` as localizable reasons, same order and length as `warnings`.
    #[serde(default)]
    pub warning_details: Vec<ReasonDetail>,
    /// How the runtime holds the weights (Jafari runtime only; `None` for backends that do
    /// not report it). Absent from older daemons' reports.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runtime_plan: Option<RuntimePlanSummary>,
}

impl CompatibilityReport {
    /// Append a blocker to both lists and mark the report incompatible.
    pub fn push_blocker(&mut self, reason: ReasonDetail) {
        self.blockers.push(reason.message.clone());
        self.blocker_details.push(reason);
        self.compatible = false;
    }

    /// Append a warning to both lists.
    pub fn push_warning(&mut self, reason: ReasonDetail) {
        self.warnings.push(reason.message.clone());
        self.warning_details.push(reason);
    }
}

/// Tensors and bytes of one run-time representation (`q4g32`, `q8g32`, `bf16`, `f32`,
/// `f32-vector`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeFormatUsage {
    pub format: String,
    pub tensors: u64,
    pub bytes: u64,
}

/// Summary of the runtime's representation of a model's weights (ТЗ-3 §8): which matrices
/// stay compressed in RAM (`native`, kernel formats) and which are decoded to floats.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimePlanSummary {
    /// Weight bytes in RAM at run time.
    pub weights_bytes: u64,
    /// Matrices executed in a compressed kernel format.
    pub native_tensors: u64,
    /// Matrices decoded to `bf16`/`f32` at load.
    pub decoded_tensors: u64,
    /// Codecs of the decoded matrices (`.jng`; empty for float checkpoints).
    pub decoded_codecs: Vec<String>,
    /// Per run-time format, sorted by name.
    pub formats: Vec<RuntimeFormatUsage>,
    /// Peak weight memory while loading, when planned (`.jng`).
    pub peak_load_bytes: Option<u64>,
    /// KV-cache bytes per token (all layers, keys and values) in `kv_dtype`.
    pub kv_bytes_per_token: u64,
    /// Element type of the KV cache (`f32` on the Jafari runtime).
    pub kv_dtype: String,
}
