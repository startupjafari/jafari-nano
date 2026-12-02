//! # nano-bench
//!
//! Benchmark engine of Jafari Nano (Phase 2, ARCHITECTURE §6.3, BENCHMARK_PLAN):
//! - [`sampler`]: 10 Hz RSS/CPU/cgroup sampler for an external process tree;
//! - [`scenarios`]: `micro`, `runtime` (+ B-runtime), `service`, `cold-start`, `quality` (B-0);
//! - [`schema`]: result format v1 (`docs/bench/schema-v1.json`);
//! - [`compare`]: before/after with CV-based noise bands and bootstrap CIs;
//! - [`dataset`] + [`checker`]: the shared task format and programmatic checks;
//! - [`quality`]: accuracy with Wilson CIs, CPU-seconds per correct answer, peak RAM;
//! - [`sandbox`]: bubblewrap runner of the `code_tests` check;
//! - [`gate`]: regression gates of `datasets/gates.toml` (Phase 10);
//! - [`hypothesis`]: B-0 vs the Nano pipeline on the frozen test split (Phase 10);
//! - [`judge`]: calibrated LLM judge for open-ended classes (Phase 10).
//!
//! The logic lives here; the `nano-bench` binary is a thin wrapper around [`cli::run`].

pub mod checker;
pub mod cli;
pub mod compare;
pub mod dataset;
pub mod env;
pub mod error;
pub mod gate;
pub mod hypothesis;
pub mod judge;
pub mod llama;
pub mod micro;
pub mod pagecache;
pub mod procfs;
pub mod quality;
pub mod sampler;
pub mod sandbox;
pub mod scenarios;
pub mod schema;
pub mod stats;

pub use error::{BenchError, BenchResultT};

/// Engine version (workspace version).
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
