//! Stages, progress events and cancellation.

use nano_core::{NanoError, NanoResult};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Pipeline stages in execution order (ТЗ-3 §9).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    License,
    Analyze,
    Statistics,
    Baseline,
    Calibrate,
    Candidates,
    Sensitivity,
    Allocate,
    Encode,
    QualityGuard,
    Report,
}

impl Stage {
    pub const ALL: [Stage; 11] = [
        Stage::License,
        Stage::Analyze,
        Stage::Statistics,
        Stage::Baseline,
        Stage::Calibrate,
        Stage::Candidates,
        Stage::Sensitivity,
        Stage::Allocate,
        Stage::Encode,
        Stage::QualityGuard,
        Stage::Report,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Stage::License => "license",
            Stage::Analyze => "analyze",
            Stage::Statistics => "statistics",
            Stage::Baseline => "baseline",
            Stage::Calibrate => "calibrate",
            Stage::Candidates => "candidates",
            Stage::Sensitivity => "sensitivity",
            Stage::Allocate => "allocate",
            Stage::Encode => "encode",
            Stage::QualityGuard => "quality_guard",
            Stage::Report => "report",
        }
    }
}

/// One progress notification: `fraction` is the progress *within* `stage`, 0..=1.
#[derive(Debug, Clone, Serialize)]
pub struct ProgressEvent {
    pub stage: Stage,
    pub fraction: f64,
    pub message: String,
}

/// Cooperative cancellation: long loops call [`CancelToken::check`] between units of work
/// (a tensor, a window), so a cancelled run stops within one unit and leaves the work
/// directory resumable.
#[derive(Debug, Clone, Default)]
pub struct CancelToken(Arc<AtomicBool>);

impl CancelToken {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.0.store(true, Ordering::SeqCst);
    }

    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::SeqCst)
    }

    pub fn check(&self) -> NanoResult<()> {
        if self.is_cancelled() { Err(NanoError::Cancelled) } else { Ok(()) }
    }
}

/// Progress sink + cancellation, passed to every stage.
pub struct Reporter<'a> {
    sink: &'a (dyn Fn(&ProgressEvent) + Sync),
    pub cancel: CancelToken,
}

impl std::fmt::Debug for Reporter<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Reporter").field("cancelled", &self.cancel.is_cancelled()).finish()
    }
}

impl<'a> Reporter<'a> {
    pub fn new(sink: &'a (dyn Fn(&ProgressEvent) + Sync), cancel: CancelToken) -> Self {
        Self { sink, cancel }
    }

    pub fn emit(&self, stage: Stage, fraction: f64, message: impl Into<String>) {
        (self.sink)(&ProgressEvent { stage, fraction: fraction.clamp(0.0, 1.0), message: message.into() });
    }

    /// Emit, then fail with `Cancelled` if cancellation was requested.
    pub fn step(&self, stage: Stage, fraction: f64, message: impl Into<String>) -> NanoResult<()> {
        self.emit(stage, fraction, message);
        self.cancel.check()
    }
}
