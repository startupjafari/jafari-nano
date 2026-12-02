//! `NeuralExecutor`: runs `StepKind::Neural` steps on `nano_infer::ModelManager`.
//!
//! - The model is the one the planner put on the step (chosen by class/tier from the
//!   config and the registry, see [`crate::catalog`]); a step without a model uses the
//!   client's pinned model, then the tier mapping.
//! - Sampling: greedy (`temperature 0`, fixed seed) like the B-0 baseline. Self-consistency
//!   samples after the first (the engine repeats a program-aided pair) use temperature 0.7
//!   with seed `seed + i`; `i` = the number of earlier model outputs in `ExecCtx.previous`.
//! - Streaming goes to `ExecCtx.sink` (the engine passes a sink only to the final step of
//!   a plan that cannot escalate any more). Formalize steps never stream.

use crate::catalog::ManagerCatalog;
use crate::prompt;
use async_trait::async_trait;
use nano_core::{
    ExecCtx, Executor, GenParams, GenRequest, NanoError, NanoResult, Output, RouteKind, Step, StepKind, StepOutput,
};
use nano_infer::ModelManager;
use std::time::Instant;

/// Seed of greedy decoding (same as B-0).
pub const DEFAULT_SEED: u64 = 42;
/// Temperature of self-consistency samples after the first.
pub const SAMPLE_TEMPERATURE: f32 = 0.7;

#[derive(Debug, Clone)]
pub struct NeuralExecutor {
    manager: ModelManager,
    catalog: Option<ManagerCatalog>,
    seed: u64,
    cache_prompt: bool,
}

impl NeuralExecutor {
    pub fn new(manager: ModelManager, catalog: Option<ManagerCatalog>) -> Self {
        NeuralExecutor { manager, catalog, seed: DEFAULT_SEED, cache_prompt: false }
    }

    /// Reuse the runtime's prompt/KV prefix cache (`cache.prompt_cache`).
    pub fn with_prompt_cache(mut self, on: bool) -> Self {
        self.cache_prompt = on;
        self
    }

    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    pub fn manager(&self) -> &ModelManager {
        &self.manager
    }
}

/// Index of this sample among the model outputs already produced by the same plan.
pub fn sample_index(previous: &[StepOutput]) -> u64 {
    previous.iter().filter(|p| !p.executor.starts_with("algo.") && !matches!(p.output, Output::Chunks(_))).count()
        as u64
}

#[async_trait]
impl Executor for NeuralExecutor {
    fn route(&self) -> RouteKind {
        RouteKind::Neural
    }

    async fn execute(&self, step: &Step, ctx: &ExecCtx) -> NanoResult<StepOutput> {
        let StepKind::Neural { tier, model, max_tokens, thinking, formalize, .. } = &step.kind else {
            return Err(NanoError::InvalidInput("NeuralExecutor received a non-neural step".into()));
        };
        let model = model
            .clone()
            .or_else(|| ctx.request.request.model.clone())
            .or_else(|| self.catalog.as_ref().and_then(|c| c.model_for_tier(*tier)))
            .ok_or_else(|| NanoError::NotFound { kind: "installed model", id: format!("tier {tier:?}") })?;
        if ctx.cancel.is_cancelled() {
            return Err(NanoError::Cancelled);
        }
        let start = Instant::now();
        let i = sample_index(&ctx.previous);
        let params = GenParams {
            max_tokens: *max_tokens,
            temperature: if i == 0 { 0.0 } else { SAMPLE_TEMPERATURE },
            seed: Some(self.seed + i),
            thinking: *thinking,
            ..GenParams::default()
        };
        let req = GenRequest {
            messages: prompt::messages(&ctx.request, &ctx.previous, *formalize),
            prompt: None,
            params,
            json_schema: None,
            cache_prompt: self.cache_prompt,
        };
        let lease = self.manager.acquire(&model, &ctx.cancel).await?;
        let sink = if *formalize { None } else { ctx.sink.clone() };
        let out = lease.generate(req, sink, ctx.cancel.clone()).await?;
        let text = if *formalize {
            // Re-attach the answer-format instruction as its own line (the Algorithmic Engine
            // splits off the last sentence) so the exact value is presented as asked.
            let (_, instr) = prompt::split_task(&ctx.request.text);
            let expr = prompt::extract_expression(&out.text);
            if instr.is_empty() { expr } else { format!("{expr}\n{instr}") }
        } else {
            prompt::strip_think(&out.text)
        };
        Ok(StepOutput {
            output: Output::Text(text),
            executor: format!("{}:{}", lease.handle().backend, model),
            // No calibrated score from the runtime: 0 means "unknown" here.
            confidence: 0.0,
            model: Some(model),
            gen_stats: Some(out.stats),
            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        })
    }
}
