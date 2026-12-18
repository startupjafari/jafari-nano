//! # nano-runtime — Jafari Neural Runtime (ТЗ-3 §13, §15, §18)
//!
//! A CPU inference runtime for dense decoder-only transformers of the Llama family —
//! `LlamaForCausalLM` (SmolLM2, Llama), `Qwen2ForCausalLM`, `Qwen3ForCausalLM` — whose main
//! job on the platform is to *measure* models: the Quality Guard compares a compressed
//! model against its source by perplexity, logits KL divergence, top-k agreement and
//! per-layer hidden-state error, and calibration capture feeds activation-aware codecs.
//!
//! - Weights come from any [`nano_tensor::TensorSource`] by Hugging Face tensor name and are
//!   decoded into the kernels' layouts ([`weights`]): bf16 kept as bf16 by default, f32 for
//!   f32 sources, optional int8/int4 runtime quantization.
//! - Decoder layers load lazily and can live under a byte budget with LRU eviction — the
//!   first version of Virtual Tensor Memory (ТЗ-3 §15).
//! - Activations, the KV cache and all reductions are f32 (log-probabilities in f64).
//! - Unsupported configurations (MoE, multimodal, RoPE scaling, sliding window, …) are
//!   refused with `NanoError::Unsupported`, never run approximately ([`config`]).

pub mod config;
pub mod eval;
pub mod generate;
pub mod jng;
pub mod jng_vq;
pub mod mem;
pub mod model;
pub mod tokenizer;
pub mod vtm;
pub mod weights;

pub use config::{Arch, ModelConfig};
pub use generate::{GenOutput, GenParams, Sampler, SamplingParams, Session, StopReason};
pub use model::{KvCache, LayerPatch, Model, Observer};
pub use tokenizer::{TextStream, Tokenizer};
pub use vtm::LayerPolicy;
pub use weights::{LoadOptions, MemStats, NativeWeights, WeightMode};
