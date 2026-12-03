//! # nano-optimize
//!
//! Optimization Engine of Jafari Nano (Phase 9, ARCHITECTURE §6.10, PERFORMANCE_STRATEGY §6).
//!
//! - [`recommend`]: rules that turn a [`nano_core::ResourceSnapshot`], the model spec (GGUF
//!   metadata), benchmark results (`nano-bench` schema v1) and an on-site autotune record
//!   into [`recommend::Recommendation`]s. Every recommendation carries its expected effect,
//!   the evidence (which measurement), a confidence, a risk and a status: `verified` only
//!   when an A/B measurement on *this* machine and model backs it ([`evidence`]).
//! - [`autotune`]: short measured A/B for (machine, model): threads ∈ {phys, phys+1, all
//!   logical} for decode and prefill separately (TD-014), KV f16 vs q8_0 on a short and a
//!   long prompt, repack on/off, cold/warm start and unload, optional quality A/B. Results
//!   are stored per machine fingerprint + model sha256.
//! - [`apply`] + [`store`]: safe auto-apply (off unless asked for): accepted recommendations
//!   go to the config overlay `<data_dir>/optimize/overrides.toml`
//!   ([`nano_core::config::overlay_path_for`]), every change is journaled in a hash-chained
//!   `journal.jsonl`, and `rollback` restores the previous overlay in one command.
//!   Quality-relevant changes (model, quantization, KV type, context) need a passing
//!   quality A/B ([`quality_gate`]); otherwise they are never applied automatically.
//! - [`overlay`]: the pure `apply_overlay(config, overlay) -> config` used for validation.
//! - [`energy`]: RAPL probe; energy is reported only from a reliable source, else
//!   "not measured".
//!
//! The logic lives here; `cli` exposes [`cli::OptimizeCommand`] for `jafari-nano optimize`.

pub mod apply;
pub mod autotune;
pub mod cli;
pub mod energy;
pub mod evidence;
pub mod machine;
pub mod model;
pub mod overlay;
pub mod quality_gate;
pub mod recommend;
pub mod runner;
pub mod store;

pub use apply::{ApplyPlan, ApplyPolicy, Rejection};
pub use autotune::{AutotuneRecord, ThreadsTune};
pub use cli::{OptimizeCommand, RunContext};
pub use evidence::{Evidence, EvidenceKind};
pub use machine::MachineId;
pub use model::ModelProfile;
pub use overlay::{Overlay, apply_overlay};
pub use quality_gate::{GatePolicy, QualityGateRecord};
pub use recommend::{Level, Param, Recommendation, Report, Status, Workload};
pub use store::{JournalEntry, Store};

/// Engine version (workspace version).
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Schema id of autotune records.
pub const AUTOTUNE_SCHEMA: &str = "jafari-nano.optimize.autotune.v1";

pub(crate) fn utc_now() -> String {
    nano_bench::env::utc_now()
}

pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}
