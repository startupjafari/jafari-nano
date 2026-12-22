//! `NeuralExecutor`: runs `StepKind::Neural` steps on `nano_infer::ModelManager`.
//!
//! - The model is the one the planner put on the step (chosen by class/tier from the
//!   config and the registry, see [`crate::catalog`]); a step without a model uses the
//!   client's pinned model, then the tier mapping.
//! - Sampling of answer steps (direct, RAG, compose) follows [`Sampling`]: `Greedy`
//!   (`temperature 0`, fixed seed, like the B-0 baseline; benchmarks, evals and gates) or
//!   `Chat` (`inference.temperature/top_p/top_k/presence_penalty` with the fixed seed; the
//!   default for interactive use, it avoids greedy loops in small models). A request that
//!   explicitly asks for a short answer ([`nano_core::AnswerStyle::Short`]: "only a number",
//!   "one word") is answered greedily under `Chat` too: there is nothing to loop on, and a
//!   sampled token would only add noise to an exact answer.
//! - Formalize steps are always greedy: an expression must be deterministic. Self-consistency
//!   samples after the first (the engine repeats a program-aided pair) use temperature 0.7
//!   with seed `seed + i`; `i` = the number of earlier model outputs in `ExecCtx.previous`.
//! - Streaming goes to `ExecCtx.sink` (the engine passes a sink only to the final step of
//!   a live plan). Formalize steps never stream.
//! - When the engine stops a streaming step (its cancel token: the request deadline or a
//!   cancel) after text already reached the client, the step returns that partial text
//!   instead of an error; the engine decides whether to use it (deadline) or to report the
//!   cancellation. A closed sink (client gone) without a cancel stays an error.

use crate::catalog::ManagerCatalog;
use crate::prompt;
use async_trait::async_trait;
use nano_core::answer_style;
use nano_core::config::InferenceConfig;
use nano_core::{
    AnswerStyle, ExecCtx, Executor, FinishReason, GenParams, GenRequest, GenStats, NanoError, NanoResult, Output,
    RouteKind, Step, StepKind, StepOutput, TokenSink,
};
use nano_infer::{ModelLease, ModelManager};
use std::time::Instant;

/// Seed of greedy decoding (same as B-0) and of chat sampling.
pub const DEFAULT_SEED: u64 = 42;
/// Temperature of self-consistency samples after the first.
pub const SAMPLE_TEMPERATURE: f32 = 0.7;
/// Buffer between the backend and the client sink (tokens are forwarded as they arrive).
const TEE_CAPACITY: usize = 64;

/// How answer steps sample (`inference.sampling`). Formalize steps are greedy either way.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Sampling {
    /// Temperature 0 and a fixed seed: reproducible. Benchmarks, evals and quality gates
    /// always use it so that results stay comparable with B-0.
    Greedy,
    /// Interactive answers: nucleus/top-k sampling with a presence penalty, fixed seed.
    Chat { temperature: f32, top_p: f32, top_k: u32, presence_penalty: f32 },
}

impl Sampling {
    /// The setting configured in `inference` (`sampling = "chat" | "greedy"`).
    pub fn from_config(inf: &InferenceConfig) -> NanoResult<Sampling> {
        match inf.sampling.as_str() {
            "greedy" => Ok(Sampling::Greedy),
            "chat" => Ok(Sampling::Chat {
                temperature: inf.temperature,
                top_p: inf.top_p,
                top_k: inf.top_k,
                presence_penalty: inf.presence_penalty,
            }),
            other => {
                Err(NanoError::config("inference.sampling", format!("must be \"chat\" or \"greedy\", got `{other}`")))
            }
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Sampling::Greedy => "greedy",
            Sampling::Chat { .. } => "chat",
        }
    }

    /// Generation parameters of an answer step.
    pub fn params(&self, max_tokens: u32, seed: u64, thinking: bool) -> GenParams {
        let base = GenParams { max_tokens, seed: Some(seed), thinking, ..GenParams::default() };
        match *self {
            Sampling::Greedy => GenParams { temperature: 0.0, ..base },
            Sampling::Chat { temperature, top_p, top_k, presence_penalty } => {
                GenParams { temperature, top_p, top_k, presence_penalty, ..base }
            }
        }
    }

    /// The sampling part of answer cache keys (`AnswerContext::sampling`): answers produced
    /// under different settings never share a cache partition. `max_tokens` and `thinking`
    /// vary per step and are not part of it.
    pub fn cache_params(&self) -> GenParams {
        self.params(0, DEFAULT_SEED, false)
    }

    /// The setting for a request with task text `text`: greedy when the user asked for a
    /// short answer ([`AnswerStyle::Short`]), this setting otherwise.
    pub fn for_request(self, text: &str) -> Sampling {
        if answer_style(text) == AnswerStyle::Short { Sampling::Greedy } else { self }
    }
}

#[derive(Debug, Clone)]
pub struct NeuralExecutor {
    manager: ModelManager,
    catalog: Option<ManagerCatalog>,
    seed: u64,
    cache_prompt: bool,
    sampling: Sampling,
}

impl NeuralExecutor {
    /// Greedy by default (reproducible); [`crate::EngineBuilder`] applies `inference.sampling`.
    pub fn new(manager: ModelManager, catalog: Option<ManagerCatalog>) -> Self {
        NeuralExecutor { manager, catalog, seed: DEFAULT_SEED, cache_prompt: false, sampling: Sampling::Greedy }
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

    /// Sampling of answer steps (see [`Sampling`]).
    pub fn with_sampling(mut self, sampling: Sampling) -> Self {
        self.sampling = sampling;
        self
    }

    pub fn sampling(&self) -> Sampling {
        self.sampling
    }

    pub fn manager(&self) -> &ModelManager {
        &self.manager
    }
}

/// Output cap of a formalize step: one expression is a few dozen tokens; anything longer
/// is a model explaining instead of formalizing, and every decoded token costs CPU.
pub const FORMALIZE_TOKENS: u32 = 96;
/// A formalize answer is one line, and a `= result` after the expression is not read (the
/// Algorithmic Engine computes it): stop there instead of decoding it.
pub const FORMALIZE_STOP: &[&str] = &["\n", "="];

/// Generation parameters of a neural step: formalize steps are greedy (self-consistency
/// samples after the first use [`SAMPLE_TEMPERATURE`] and seed `seed + i`); answer steps
/// (direct, RAG, compose) follow `sampling`.
pub fn step_params(sampling: Sampling, seed: u64, step: &StepKind, previous: &[StepOutput]) -> NanoResult<GenParams> {
    let StepKind::Neural { max_tokens, thinking, formalize, logprobs, .. } = step else {
        return Err(NanoError::InvalidInput("NeuralExecutor received a non-neural step".into()));
    };
    if *formalize {
        let i = sample_index(previous);
        return Ok(GenParams {
            max_tokens: (*max_tokens).min(FORMALIZE_TOKENS),
            temperature: if i == 0 { 0.0 } else { SAMPLE_TEMPERATURE },
            seed: Some(seed + i),
            thinking: *thinking,
            stop: FORMALIZE_STOP.iter().map(|s| s.to_string()).collect(),
            ..GenParams::default()
        });
    }
    Ok(GenParams { logprobs: *logprobs, ..sampling.params(*max_tokens, seed, *thinking) })
}

/// Index of this sample among the model outputs already produced by the same plan.
pub fn sample_index(previous: &[StepOutput]) -> u64 {
    previous.iter().filter(|p| !p.executor.starts_with("algo.") && !matches!(p.output, Output::Chunks(_))).count()
        as u64
}

/// What reached the client while a step was streaming.
#[derive(Debug, Default)]
struct Forwarded {
    text: String,
    chunks: u32,
    first: Option<Instant>,
    last: Option<Instant>,
}

/// Generate with the backend writing into a local channel whose tokens are forwarded to
/// `sink` and recorded, so the text already sent is known if the step is stopped.
async fn generate_forwarding(
    lease: &ModelLease,
    req: GenRequest,
    sink: &TokenSink,
    cancel: &nano_core::CancellationToken,
) -> (NanoResult<nano_core::GenOutput>, Forwarded) {
    let (tx, mut rx) = tokio::sync::mpsc::channel::<String>(TEE_CAPACITY);
    let mut fwd = Forwarded::default();
    let mut open = true;
    let gen_fut = lease.generate(req, Some(tx), cancel.clone());
    tokio::pin!(gen_fut);
    let res = loop {
        tokio::select! {
            biased;
            t = rx.recv(), if open => match t {
                Some(t) => forward(sink, cancel, &mut rx, &mut open, &mut fwd, t).await,
                None => open = false,
            },
            r = &mut gen_fut => break r,
        }
    };
    // The backend has returned: deliver what it sent before returning.
    while open && let Ok(t) = rx.try_recv() {
        forward(sink, cancel, &mut rx, &mut open, &mut fwd, t).await;
    }
    (res, fwd)
}

async fn forward(
    sink: &TokenSink,
    cancel: &nano_core::CancellationToken,
    rx: &mut tokio::sync::mpsc::Receiver<String>,
    open: &mut bool,
    fwd: &mut Forwarded,
    t: String,
) {
    let delivered = tokio::select! {
        biased;
        _ = cancel.cancelled() => false,
        r = sink.send(t.clone()) => r.is_ok(),
    };
    if !delivered {
        // Client gone or step stopped: the backend's next send fails and it stops.
        rx.close();
        *open = false;
        return;
    }
    let now = Instant::now();
    fwd.first.get_or_insert(now);
    fwd.last = Some(now);
    fwd.chunks += 1;
    fwd.text.push_str(&t);
}

/// A Jafari-runtime model without a chat template (a base model such as SmolLM2-135M)
/// completes raw text: its backend refuses chat messages it cannot render. llama-server
/// models keep messages (llama-server applies its own template fallback).
fn completion_only(manager: &ModelManager, model: &nano_core::ModelId) -> bool {
    use nano_core::{Capability, ModelFormat};
    manager.registry().get(model).is_ok_and(|r| {
        matches!(r.spec.format, ModelFormat::Safetensors | ModelFormat::Jng)
            && r.spec.has(Capability::Completion)
            && !r.spec.has(Capability::Chat)
    })
}

/// The model's runtime can constrain the output to a JSON schema (llama-server grammars).
fn supports_grammar(manager: &ModelManager, model: &nano_core::ModelId) -> bool {
    manager.registry().get(model).is_ok_and(|r| r.spec.has(nano_core::Capability::Grammar))
}

/// The conversation as plain text for a completion-only model: message contents in order,
/// separated by blank lines (a single user message — `/v1/completions` — is the prompt
/// itself).
fn plain_prompt(messages: &[nano_core::Message]) -> String {
    messages.iter().map(|m| m.content.trim_end()).filter(|c| !c.is_empty()).collect::<Vec<_>>().join("\n\n")
}

#[async_trait]
impl Executor for NeuralExecutor {
    fn route(&self) -> RouteKind {
        RouteKind::Neural
    }

    async fn execute(&self, step: &Step, ctx: &ExecCtx) -> NanoResult<StepOutput> {
        let StepKind::Neural { tier, model, formalize, compose, json_schema, .. } = &step.kind else {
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
        let messages = prompt::messages(&ctx.request, &ctx.previous, *formalize, *compose);
        let (messages, raw) = if completion_only(&self.manager, &model) {
            (Vec::new(), Some(plain_prompt(&messages)))
        } else {
            (messages, None)
        };
        let req = GenRequest {
            messages,
            prompt: raw,
            params: step_params(self.sampling.for_request(&ctx.request.text), self.seed, &step.kind, &ctx.previous)?,
            // Constrained output only where the runtime has a grammar engine.
            json_schema: json_schema.clone().filter(|_| supports_grammar(&self.manager, &model)),
            // A formalize prompt is a fixed instruction with examples and a short task: reusing
            // the instruction's KV prefix leaves only the task to prefill. Greedy output does
            // not depend on it.
            cache_prompt: self.cache_prompt || *formalize,
        };
        let lease = self.manager.acquire(&model, &ctx.cancel).await?;
        let executor = format!("{}:{}", lease.handle().backend, model);
        let sink = if *formalize { None } else { ctx.sink.clone() };
        let gen_start = Instant::now();
        let (res, forwarded) = match &sink {
            None => (lease.generate(req, None, ctx.cancel.clone()).await, None),
            Some(sink) => {
                let (res, fwd) = generate_forwarding(&lease, req, sink, &ctx.cancel).await;
                (res, Some(fwd))
            }
        };
        // A backend may report a stop as an output with `FinishReason::Cancelled`.
        let res = match res {
            Ok(out) if out.finish_reason == FinishReason::Cancelled => Err(NanoError::Cancelled),
            r => r,
        };
        let out = match (res, forwarded) {
            (Ok(out), _) => out,
            // Stopped by the engine after text reached the client: return that text (the
            // engine uses it when the deadline stopped the step, and drops it on a cancel).
            (Err(NanoError::Cancelled), Some(fwd)) if ctx.cancel.is_cancelled() && !fwd.text.trim().is_empty() => {
                return Ok(partial_output(fwd, gen_start, executor, model, start));
            }
            (Err(e), _) => return Err(e),
        };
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
            executor,
            // The probability of the least likely generated token when the step asked for
            // log-probabilities; 0 means "unknown" (no calibrated score from the runtime).
            confidence: out.stats.logprob_min.map_or(0.0, f32::exp),
            model: Some(model),
            gen_stats: Some(out.stats),
            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

/// The output of a streaming step stopped after `fwd` reached the client. Stats are what
/// was observed here: streamed chunks (one token each from llama-server) and their timing;
/// the prompt size is unknown (0) because the runtime's final usage chunk never came.
fn partial_output(
    fwd: Forwarded,
    gen_start: Instant,
    executor: String,
    model: nano_core::ModelId,
    start: Instant,
) -> StepOutput {
    let ttft_ms = fwd.first.map_or(0.0, |f| f.duration_since(gen_start).as_secs_f64() * 1000.0);
    let decode_s = match (fwd.first, fwd.last) {
        (Some(f), Some(l)) => l.duration_since(f).as_secs_f64(),
        _ => 0.0,
    };
    StepOutput {
        output: Output::Text(prompt::strip_think(&fwd.text)),
        executor,
        confidence: 0.0,
        model: Some(model),
        gen_stats: Some(GenStats {
            prompt_tokens: 0,
            completion_tokens: fwd.chunks,
            cached_tokens: 0,
            ttft_ms,
            total_ms: gen_start.elapsed().as_secs_f64() * 1000.0,
            decode_tokens_per_s: if fwd.chunks > 1 && decode_s > 0.0 {
                f64::from(fwd.chunks - 1) / decode_s
            } else {
                0.0
            },
            prefill_tokens_per_s: 0.0,
            ..GenStats::default()
        }),
        elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nano_core::{ModelId, NeuralTier};

    fn neural(formalize: bool, compose: bool) -> StepKind {
        StepKind::Neural {
            tier: NeuralTier::Standard,
            model: Some(ModelId::new("m")),
            max_tokens: 300,
            context_tokens: 4096,
            thinking: false,
            formalize,
            compose,
            json_schema: None,
            logprobs: false,
        }
    }

    fn out(executor: &str, text: &str) -> StepOutput {
        StepOutput {
            output: Output::Text(text.into()),
            executor: executor.into(),
            confidence: 0.0,
            model: None,
            gen_stats: None,
            elapsed_ms: 0.0,
        }
    }

    fn chat() -> Sampling {
        Sampling::from_config(&InferenceConfig::default()).unwrap()
    }

    #[test]
    fn sampling_from_config() {
        let mut inf = InferenceConfig::default();
        assert_eq!(
            Sampling::from_config(&inf).unwrap(),
            Sampling::Chat { temperature: 0.7, top_p: 0.8, top_k: 20, presence_penalty: 1.0 }
        );
        inf.sampling = "greedy".into();
        assert_eq!(Sampling::from_config(&inf).unwrap(), Sampling::Greedy);
        inf.sampling = "creative".into();
        assert!(matches!(Sampling::from_config(&inf), Err(NanoError::Config { .. })));
    }

    #[test]
    fn greedy_params_are_the_b0_settings() {
        let p = Sampling::Greedy.params(256, DEFAULT_SEED, false);
        assert_eq!(p.temperature, 0.0);
        assert_eq!(p.seed, Some(42));
        assert_eq!(p.presence_penalty, 0.0);
        assert_eq!(p.max_tokens, 256);
        let d = GenParams::default();
        assert_eq!((p.top_p, p.top_k), (d.top_p, d.top_k));
    }

    #[test]
    fn chat_params_carry_the_config() {
        let p = chat().params(512, 7, true);
        assert_eq!((p.temperature, p.top_p, p.top_k, p.presence_penalty), (0.7, 0.8, 20, 1.0));
        assert_eq!(p.seed, Some(7));
        assert!(p.thinking);
        assert_ne!(chat().cache_params(), Sampling::Greedy.cache_params());
    }

    #[test]
    fn formalize_is_always_greedy_and_answers_follow_the_setting() {
        let algo = out("algo.arith", "600");
        let formal = out("llama-server:m", "3200*15/100+120");
        // First formalize sample: greedy even under chat sampling.
        let p = step_params(chat(), 42, &neural(true, false), &[]).unwrap();
        assert_eq!((p.temperature, p.seed, p.presence_penalty), (0.0, Some(42), 0.0));
        // One expression: a small cap and a stop at the first blank line.
        assert_eq!(p.max_tokens, FORMALIZE_TOKENS);
        assert_eq!(p.stop, vec!["\n".to_string(), "=".to_string()]);
        // Later self-consistency samples keep their temperature and seed offset.
        let p = step_params(chat(), 42, &neural(true, false), &[formal.clone(), algo.clone()]).unwrap();
        assert_eq!((p.temperature, p.seed), (SAMPLE_TEMPERATURE, Some(43)));
        // The compose step after a formalize pair is an answer step, not a second sample.
        let p = step_params(chat(), 42, &neural(false, true), &[formal.clone(), algo.clone()]).unwrap();
        assert_eq!((p.temperature, p.top_k, p.presence_penalty, p.seed), (0.7, 20, 1.0, Some(42)));
        assert_eq!(p.max_tokens, 300, "the compose step uses the step's full output budget");
        let p = step_params(Sampling::Greedy, 42, &neural(false, true), &[formal, algo]).unwrap();
        assert_eq!((p.temperature, p.seed), (0.0, Some(42)));
        // Direct answers.
        let p = step_params(Sampling::Greedy, 42, &neural(false, false), &[]).unwrap();
        assert_eq!(p, Sampling::Greedy.params(300, 42, false));
        let p = step_params(chat(), 42, &neural(false, false), &[]).unwrap();
        assert_eq!(p, chat().params(300, 42, false));
        assert!(step_params(chat(), 42, &StepKind::Algorithmic { handler: "auto".into() }, &[]).is_err());
    }

    #[test]
    fn short_answers_are_greedy_under_chat_sampling() {
        let short = "Сколько будет 19 * 13? Ответь только числом.";
        assert_eq!(chat().for_request(short), Sampling::Greedy);
        assert_eq!(chat().for_request("What is 2+2? Answer with a number only."), Sampling::Greedy);
        let prose = "Посчитай 15% от 3200 и прибавь 120. Покажи вычисления.";
        assert_eq!(chat().for_request(prose), chat());
        assert_eq!(chat().for_request("Напиши стихотворение про осень"), chat());
        assert_eq!(Sampling::Greedy.for_request(prose), Sampling::Greedy);
    }
}
