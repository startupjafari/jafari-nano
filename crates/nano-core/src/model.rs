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
    /// Formats that llama-server cannot execute and whose own runtime (`nano-runtime`)
    /// is not wired in yet. Such models are storable and optimizable, never loadable.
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
}

impl ModelSpec {
    pub fn has(&self, c: Capability) -> bool {
        self.capabilities.contains(&c)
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
}
