//! # nano-algo — Algorithmic Engine (Phase 3)
//!
//! Exact, deterministic handlers for formal tasks (ARCHITECTURE §6.4):
//! [`arith`], [`datetime`], [`units`], [`json`], [`text`], [`extract`]; Stage 1 detectors for
//! the Router ([`detect()`]); the [`AlgoExecutor`]; deterministic [`validate`]ors.
//!
//! Contract: every handler returns an exact answer or `NotApplicable` with a reason.
//! There is no "approximately"; uncertain parsing is `NotApplicable`, never a guess.

pub mod arith;
pub mod common;
pub mod datetime;
pub mod detect;
pub mod executor;
pub mod extract;
pub mod json;
mod json_data;
pub mod num;
mod pattern;
pub mod present;
pub mod text;
pub mod units;
pub mod validate;
mod words;

pub use common::{AlgoResult, Answer, Clock, FixedClock, Input, Lang, Module, NotApplicable, SystemClock};
pub use detect::{Detection, detect, detect_input, detect_text, detect_with_clock, solve_auto};
pub use executor::AlgoExecutor;
