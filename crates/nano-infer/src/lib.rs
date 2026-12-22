//! # nano-infer
//!
//! Inference Engine of Jafari Nano (Phase 5, ARCHITECTURE §6.7). The four notions of
//! ТЗ §2.3 are kept apart:
//!
//! - **Model** — weights + metadata: [`registry::ModelRegistry`] (SQLite `infer_*`
//!   tables), [`gguf`] metadata reader, [`license`] policy, [`footprint`] estimation.
//! - **Runtime** — the program executing a model: pinned llama.cpp builds,
//!   [`runtime::discover`].
//! - **Backend** — Nano's adapter to a runtime, implementing
//!   [`nano_core::InferenceBackend`]: [`llama::LlamaServerBackend`] (child llama-server),
//!   [`neural::NeuralRuntimeBackend`] (in-process Jafari Neural Runtime for safetensors
//!   and `.jng` models),
//!   [`openai::OpenAiCompatBackend`] (external OpenAI-compatible server), and
//!   `mock::MockBackend` (feature `test-util`).
//! - **Provider** — a remote endpoint reached through `OpenAiCompatBackend`
//!   (`nano_core::config::ProviderConfig`).
//!
//! [`manager::ModelManager`] (one per daemon) owns the lifecycle, sharing, the bounded
//! generation queue, admission control before start, LRU/idle unloading and the
//! measured-footprint feedback loop. [`device`] holds the CPU-first GPU strategy.

pub mod device;
pub mod footprint;
pub mod gbnf;
pub mod gguf;
pub mod library;
pub mod license;
pub mod lifecycle;
pub mod llama;
pub mod manager;
pub mod neural;
pub mod openai;
pub mod proc_stats;
pub mod projector;
pub mod reasons;
pub mod registry;
pub mod runtime;
pub mod toolcall;

mod genstream;
mod http;

pub use genstream::ServerTimings;

#[cfg(any(test, feature = "test-util"))]
pub mod contract;
#[cfg(any(test, feature = "test-util"))]
pub mod mock;
#[cfg(any(test, feature = "test-util"))]
pub mod testing;

pub use footprint::{EstimatorParams, MeasuredFootprint};
pub use library::{ModelExtra, ModelFile, ModelSet};
pub use llama::{CancelPolicy, LlamaServerBackend, LlamaServerConfig};
pub use manager::{
    Admission, AdmissionRequest, BackendEntry, BudgetAdmission, FixedSnapshot, LoadedInfo, ManagerConfig, ModelLease,
    ModelManager, ModelStatus, ProcessIntrospect, SnapshotSource, StatusCapabilities, VisionStatus,
};
pub use neural::NeuralRuntimeBackend;
pub use openai::{OpenAiCompatBackend, OpenAiCompatConfig};
pub use registry::{ImportMode, ImportOptions, InstallMode, ModelRecord, ModelRegistry, VerifyPolicy};
pub use runtime::RuntimeInfo;
