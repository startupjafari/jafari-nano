//! Inference backend contract (ARCHITECTURE §6.7, §7; ТЗ §2.3).
//!
//! The core never talks to a runtime directly. Every runtime (llama-server child
//! process, external llama-server/Ollama, OpenAI-compatible remote API, mock) sits
//! behind [`InferenceBackend`]. New backends plug in without touching the core.

use crate::error::{NanoError, NanoResult};
use crate::ids::ModelId;
use crate::model::{Capability, CompatibilityReport, Footprint, ModelFormat, ModelSpec};
use crate::request::Message;
use crate::resources::{DevicePreference, GpuApi, ResourceSnapshot};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;

/// Streaming output: text deltas in order. Bounded channel → natural backpressure.
/// Dropping the receiver must make the backend stop generating.
pub type TokenSink = tokio::sync::mpsc::Sender<String>;

/// What a backend can do in general (per-model capabilities are in [`ModelSpec`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackendCapabilities {
    pub capabilities: Vec<Capability>,
    pub formats: Vec<ModelFormat>,
    /// GPU APIs this backend build can use. Empty = CPU only.
    pub gpu_apis: Vec<GpuApi>,
    /// True if the backend runs on this machine (affects RAM accounting).
    pub local: bool,
    /// Runtime identification, e.g. `llama.cpp b12859`.
    pub runtime_version: Option<String>,
}

/// Explicit runtime parameters derived from the budget (TD-015: no runtime defaults).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeLimits {
    pub threads: u32,
    pub threads_batch: u32,
    pub context_tokens: u32,
    pub parallel_slots: u32,
    /// llama-server `--cache-ram` in MiB (0 = off).
    pub cache_ram_mb: u64,
    pub device: DevicePreference,
    /// Layers offloaded to GPU; `None` = backend decides within the VRAM limit, `Some(0)` = CPU.
    pub gpu_layers: Option<u32>,
    /// Keep a single copy of weights (llama.cpp `--no-repack`, Phase 0 finding).
    pub no_repack: bool,
    /// KV cache element type (`f16`, `q8_0`); `None` = f16.
    pub kv_cache_type: Option<String>,
    /// Hard RAM ceiling for the runtime process. Applied only where the platform can
    /// enforce it (cgroup/rlimit); elsewhere it is advisory and admission control is the
    /// only guard.
    pub ram_limit_bytes: Option<u64>,
    pub load_timeout_ms: u64,
}

/// A loaded model instance. Opaque to everyone but the backend that created it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelHandle {
    pub model: ModelId,
    pub backend: String,
    /// Backend-private instance key (port, pid, remote model name...).
    pub instance: String,
    pub limits: RuntimeLimits,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenParams {
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    /// OpenAI-style presence penalty (llama.cpp `presence_penalty`); 0 = off.
    #[serde(default)]
    pub presence_penalty: f32,
    pub seed: Option<u64>,
    pub stop: Vec<String>,
    /// Allow the model's reasoning/"thinking" mode when it has one.
    pub thinking: bool,
    /// Keep generating past end-of-sequence up to `max_tokens` (fixed-length benchmarks only).
    #[serde(default)]
    pub ignore_eos: bool,
    /// Ask the runtime for the log-probability of every generated token (the answer's
    /// confidence, [`GenStats::logprob_min`]). Off by default: it costs a softmax per token.
    #[serde(default)]
    pub logprobs: bool,
}

impl Default for GenParams {
    fn default() -> Self {
        GenParams {
            max_tokens: 512,
            temperature: 0.2,
            top_p: 0.95,
            top_k: 40,
            presence_penalty: 0.0,
            seed: None,
            stop: Vec::new(),
            thinking: false,
            ignore_eos: false,
            logprobs: false,
        }
    }
}

/// One generation call. Exactly one of `messages` (chat) or `prompt` (raw completion).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenRequest {
    pub messages: Vec<Message>,
    pub prompt: Option<String>,
    pub params: GenParams,
    /// JSON schema for constrained output, if the backend has `Capability::Grammar`.
    pub json_schema: Option<serde_json::Value>,
    /// Reuse the runtime's prompt/KV prefix cache when available.
    pub cache_prompt: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Stop,
    Length,
    Cancelled,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub struct GenStats {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    /// Prompt tokens served from the runtime's prefix cache.
    pub cached_tokens: u32,
    /// Time to first token, measured by Nano (not reported by the runtime).
    pub ttft_ms: f64,
    pub total_ms: f64,
    pub decode_tokens_per_s: f64,
    pub prefill_tokens_per_s: f64,
    /// Lowest log-probability of a generated token, when [`GenParams::logprobs`] was set and
    /// the runtime reported them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logprob_min: Option<f32>,
    /// Mean log-probability of the generated tokens (same condition).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logprob_mean: Option<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenOutput {
    pub text: String,
    pub finish_reason: FinishReason,
    pub stats: GenStats,
}

#[async_trait]
pub trait InferenceBackend: Send + Sync + std::fmt::Debug {
    /// Stable backend id, e.g. `llama-server`, `openai-compatible`, `mock`.
    fn id(&self) -> &str;

    fn capabilities(&self) -> BackendCapabilities;

    /// Estimate memory before loading. Must not touch the runtime.
    fn footprint(&self, spec: &ModelSpec, limits: &RuntimeLimits) -> Footprint;

    /// Format/architecture/hardware check without loading (ТЗ §5 Compatibility Report).
    fn compatibility(&self, spec: &ModelSpec, limits: &RuntimeLimits, res: &ResourceSnapshot) -> CompatibilityReport;

    async fn load(
        &self,
        spec: &ModelSpec,
        limits: &RuntimeLimits,
        cancel: CancellationToken,
    ) -> NanoResult<ModelHandle>;

    /// Releases all resources of the instance (process exits, memory returned).
    async fn unload(&self, handle: &ModelHandle) -> NanoResult<()>;

    /// Generate with streaming and cancellation. On cancel the backend must stop the
    /// runtime's work (free the CPU), not only stop reading, and return
    /// `Err(NanoError::Cancelled)` or an output with `FinishReason::Cancelled`.
    async fn generate(
        &self,
        handle: &ModelHandle,
        req: GenRequest,
        sink: Option<TokenSink>,
        cancel: CancellationToken,
    ) -> NanoResult<GenOutput>;

    async fn tokenize(&self, handle: &ModelHandle, text: &str) -> NanoResult<Vec<u32>>;

    async fn embed(&self, _handle: &ModelHandle, _texts: &[String]) -> NanoResult<Vec<Vec<f32>>> {
        Err(NanoError::Unsupported(format!("backend `{}` has no embeddings", self.id())))
    }

    /// Liveness of a loaded instance.
    async fn health(&self, handle: &ModelHandle) -> NanoResult<()>;
}
