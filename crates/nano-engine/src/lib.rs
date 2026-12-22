//! # nano-engine — the orchestrator (Phase 6, ARCHITECTURE §4)
//!
//! One [`Engine`] (shared as `Arc<Engine>`) runs every request through the same pipeline:
//!
//! 1. **normalize** the request and derive its [`Budget`](nano_core::Budget) from the mode;
//! 2. **exact cache** lookup (and the semantic cache after routing, only when enabled and
//!    an embedder is wired);
//! 3. **route** with the Nano Router (or the client's `force_route`);
//! 4. **plan** with the Adaptive Compute planner (route × mode × quality/cost table ×
//!    resources);
//! 5. **execute** the steps with a cancellation token, the request deadline and per-step
//!    timeouts; `NotApplicable` re-plans to the next route;
//! 6. **validate** with the deterministic validators and **escalate** within the budget;
//! 7. **post**: cache put (only when admissible), memory append (`use_memory`), stats.
//!
//! Executors are composed through `nano_core::Executor`: the Algorithmic Engine, the
//! [`NeuralExecutor`] over `nano_infer::ModelManager`, and optional RETRIEVAL/SPECIALIST
//! executors injected by the caller (the engine does not depend on their crates).

pub mod builder;
pub mod catalog;
pub mod coderun;
mod cpu;
pub mod engine;
pub mod neural;
pub mod prompt;
pub mod snapshot;
pub mod stats;

pub use builder::EngineBuilder;
pub use catalog::ManagerCatalog;
pub use engine::{Engine, Explanation};
pub use neural::{NeuralExecutor, Sampling};
pub use snapshot::CachedSnapshot;
pub use stats::EngineStats;
