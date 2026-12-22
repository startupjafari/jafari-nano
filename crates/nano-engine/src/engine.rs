//! The orchestrator (ARCHITECTURE §4). See the crate docs for the pipeline.

use crate::cpu::{CpuMeter, CpuSample};
use crate::neural::Sampling;
use crate::prompt;
use crate::stats::{EngineStats, StatsCollector};
use nano_core::request::Escalation;
use nano_core::{CancellationToken, normalize::normalize};
use nano_core::{
    Embedder, ExecCtx, ExecStats, ExecutionPlan, Executor, FinishReason, GenStats, HardwareProfile, NanoConfig,
    NanoError, NanoResult, NormalizedRequest, Output, Planner, ProfileLimits, Provenance, Request, RequestId, Response,
    Role, RouteDecision, RouteKind, Router, Step, StepKind, StepOutput, TaskClass, TokenSink, Validator, Verdict,
};
use nano_infer::{ModelManager, SnapshotSource};
use nano_memory::cache::{AnswerContext, CacheScope, ExactKey, SemanticOutcome, SemanticQuery};
use nano_memory::{Admission, CacheEngine, MemoryContext, MemoryStore};
use nano_router::policy::V_COPIED;
use nano_router::policy::constraint::values_missing_from_text;
use nano_router::{NanoRouter, REPLAN_PREFIX};
use serde::Serialize;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::Semaphore;

/// Re-plans after `NotApplicable` per request (each one moves to a more general route).
pub const MAX_REPLANS: u32 = 3;
/// How long `shutdown` waits for cancelled requests to finish.
pub const SHUTDOWN_DRAIN: Duration = Duration::from_secs(10);
/// After a cancel or a timeout, how long a step's executor may take to observe its
/// cancelled token and confirm the stop (nano-infer: ≤ ~0.7 s incl. killing a runtime
/// stuck in prompt processing) before the engine gives up waiting.
pub const CANCEL_GRACE: Duration = Duration::from_secs(2);

/// Everything the engine is composed of (built by [`crate::EngineBuilder`]).
pub(crate) struct Parts {
    pub cfg: NanoConfig,
    pub profile: HardwareProfile,
    pub limits: ProfileLimits,
    pub router: Arc<NanoRouter>,
    pub planner: Arc<dyn Planner>,
    pub algo: Arc<dyn Executor>,
    pub neural: Option<Arc<dyn Executor>>,
    pub retrieval: Option<Arc<dyn Executor>>,
    pub specialists: HashMap<String, Arc<dyn Executor>>,
    pub validators: HashMap<String, Arc<dyn Validator>>,
    pub manager: Option<ModelManager>,
    pub cache: Option<Arc<CacheEngine>>,
    pub memory: Option<Arc<MemoryStore>>,
    pub embedder: Option<Arc<dyn Embedder>>,
    pub snapshots: Arc<dyn SnapshotSource>,
    /// Hash of everything besides the request that changes cached answers.
    pub fingerprint: String,
    /// Sampling of answer steps (part of answer cache keys).
    pub sampling: Sampling,
}

/// The engine. Share it as `Arc<Engine>`; every method takes `&self`.
pub struct Engine {
    p: Parts,
    inflight: Mutex<HashMap<RequestId, CancellationToken>>,
    root: CancellationToken,
    shutting_down: AtomicBool,
    admitted: AtomicU32,
    waiting_neural: AtomicU32,
    neural_permits: Arc<Semaphore>,
    epoch: AtomicU64,
    stats: StatsCollector,
    cpu: CpuMeter,
    started: Instant,
}

impl std::fmt::Debug for Engine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Engine")
            .field("profile", &self.p.profile)
            .field("in_flight", &self.admitted.load(Ordering::SeqCst))
            .finish_non_exhaustive()
    }
}

/// Route and plan of a request without executing it (`--explain`, Router UI).
#[derive(Debug, Clone, Serialize)]
pub struct Explanation {
    pub decision: RouteDecision,
    pub plan: Option<ExecutionPlan>,
    /// Why no plan could be made (e.g. no installed model).
    pub plan_error: Option<String>,
}

/// Decrements a counter when dropped.
struct CountGuard<'a>(&'a AtomicU32);

impl Drop for CountGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Removes the request from the in-flight registry when dropped.
struct Registered<'a> {
    engine: &'a Engine,
    id: RequestId,
}

impl Drop for Registered<'_> {
    fn drop(&mut self) {
        if let Ok(mut m) = self.engine.inflight.lock() {
            m.remove(&self.id);
        }
    }
}

/// Totals over all executed steps of a request.
#[derive(Debug, Default)]
struct Totals {
    queue_ms: f64,
    prompt_tokens: u32,
    completion_tokens: u32,
    last_gen: Option<GenStats>,
    /// Request-relative time of the final step's first token.
    first_token_ms: Option<f64>,
    /// The request deadline stopped the final, streaming step after text reached the
    /// client; the output is that partial text (finish reason `length`).
    cut_by_deadline: bool,
}

/// Output of one plan run.
struct Executed {
    output: StepOutput,
    steps: Vec<StepOutput>,
}

fn describe_step(s: &Step) -> String {
    match &s.kind {
        StepKind::Algorithmic { handler } => format!("algorithmic:{handler}"),
        StepKind::Specialist { name } => format!("specialist:{name}"),
        StepKind::Retrieval { k, rerank, .. } => format!("retrieval:k{k}{}", if *rerank { "+rerank" } else { "" }),
        StepKind::Neural { tier, model, formalize, compose, thinking, .. } => format!(
            "neural:{}{}{}{}{}",
            nano_router::policy::table::tier_str(*tier),
            model.as_ref().map(|m| format!("({m})")).unwrap_or_default(),
            if *formalize { "+formalize" } else { "" },
            if *compose { "+compose" } else { "" },
            if *thinking { "+thinking" } else { "" }
        ),
    }
}

/// `route[step → step]`, for escalation records and logs.
pub fn describe_plan(p: &ExecutionPlan) -> String {
    format!("{}[{}]", p.route, p.steps.iter().map(describe_step).collect::<Vec<_>>().join(" → "))
}

fn is_neural(s: &Step) -> bool {
    matches!(s.kind, StepKind::Neural { .. })
}

/// `[neural formalize, algorithmic]` at the start of a plan.
fn starts_with_formalize_pair(plan: &ExecutionPlan) -> bool {
    plan.steps.len() >= 2
        && matches!(plan.steps[0].kind, StepKind::Neural { formalize: true, .. })
        && matches!(plan.steps[1].kind, StepKind::Algorithmic { .. })
}

/// The request the model steps read after a retrieval step took passages from an inline
/// document (`nano_core::inline_doc`): the user's own message with the document cut down to
/// those passages (document order, blank line between), the question where the user put it.
/// The passages are the user's text, so they stay in the user's message as the whole
/// document did, not in the data block of knowledge-base fragments: that block (rules in a
/// system message, tagged fragments) cost more tokens than the passages themselves.
/// `None` for any other step output.
fn inline_passages_request(req: &Arc<NormalizedRequest>, out: &StepOutput) -> Option<Arc<NormalizedRequest>> {
    let Output::Chunks(chunks) = &out.output else { return None };
    if chunks.is_empty() || !chunks.iter().all(|c| c.document_id == nano_core::inline_doc::INLINE_DOCUMENT_ID) {
        return None;
    }
    let doc = nano_core::inline_doc::split_inline_document(&req.text)?;
    let passages = chunks.iter().map(|c| c.text.trim()).collect::<Vec<_>>().join("\n\n");
    let text = if doc.question_first {
        format!("{}\n\n{passages}", doc.question.trim())
    } else {
        format!("{passages}\n\n{}", doc.question.trim())
    };
    let mut r = (**req).clone();
    if let Some(m) = r.request.messages.iter_mut().rev().find(|m| m.role == Role::User) {
        m.content = text.clone();
    }
    r.text = text;
    Some(Arc::new(r))
}

/// Exactly `[neural formalize, algorithmic]`: the final output is the computed value.
fn is_formalize_pair(plan: &ExecutionPlan) -> bool {
    plan.steps.len() == 2 && starts_with_formalize_pair(plan)
}

/// `[neural formalize, algorithmic, neural compose]`: the model writes the answer around the
/// computed value.
fn is_formalize_pair_then_compose(plan: &ExecutionPlan) -> bool {
    plan.steps.len() == 3
        && starts_with_formalize_pair(plan)
        && matches!(plan.steps[2].kind, StepKind::Neural { compose: true, .. })
}

/// The final step writes the answer text with a model (a direct, RAG or compose answer): it
/// can stream to the client. Formalize steps never stream.
fn streams_final_text(plan: &ExecutionPlan) -> bool {
    matches!(plan.steps.last().map(|s| &s.kind), Some(StepKind::Neural { formalize: false, .. }))
}

/// A live plan's final neural step already sent its answer to the client: `NeuralExecutor`
/// forwards every content token of a non-empty answer to the sink as it is generated.
fn streamed_text(plan: &ExecutionPlan, out: &StepOutput) -> bool {
    streams_final_text(plan) && !out.output.to_text().trim().is_empty()
}

/// The plan keeps its answer only after a check that may hand the request to the next tier
/// (a cascade's confidence gate, the copy check of a constrained extraction): the answer
/// cannot stream, because a failure replaces it with the next tier's answer.
fn has_confidence_gate(plan: &ExecutionPlan) -> bool {
    plan.validators.iter().any(|v| nano_router::policy::confidence_gate(v).is_some() || v == V_COPIED)
}

/// Why an answer fails a confidence gate (cascade), `None` when it passes. No reported
/// log-probabilities fail the gate: an unknown confidence is not a high one.
fn below_gate(gate: f32, out: &StepOutput) -> Option<String> {
    match out.gen_stats.and_then(|g| g.logprob_min) {
        Some(lp) if lp.exp() >= gate => None,
        Some(lp) => Some(format!("least likely token p={:.3} < {gate:.3}", lp.exp())),
        None => Some("the runtime reported no token log-probabilities".into()),
    }
}

/// The client already sent earlier turns (more than one non-system message): memory turns
/// would repeat them.
fn carries_history(req: &NormalizedRequest) -> bool {
    req.request.messages.iter().filter(|m| m.role != Role::System).count() > 1
}

impl Engine {
    pub(crate) fn from_parts(p: Parts) -> Engine {
        let parallel = p.limits.max_parallel_inference.max(1) as usize;
        Engine {
            p,
            inflight: Mutex::new(HashMap::new()),
            root: CancellationToken::new(),
            shutting_down: AtomicBool::new(false),
            admitted: AtomicU32::new(0),
            waiting_neural: AtomicU32::new(0),
            neural_permits: Arc::new(Semaphore::new(parallel)),
            epoch: AtomicU64::new(0),
            stats: StatsCollector::default(),
            cpu: CpuMeter::new(),
            started: Instant::now(),
        }
    }

    pub fn config(&self) -> &NanoConfig {
        &self.p.cfg
    }

    pub fn hardware_profile(&self) -> HardwareProfile {
        self.p.profile
    }

    pub fn limits(&self) -> &ProfileLimits {
        &self.p.limits
    }

    /// The router (decision history and stats for the API and Desktop).
    pub fn router(&self) -> &NanoRouter {
        &self.p.router
    }

    pub fn model_manager(&self) -> Option<&ModelManager> {
        self.p.manager.as_ref()
    }

    pub fn cache(&self) -> Option<&Arc<CacheEngine>> {
        self.p.cache.as_ref()
    }

    pub fn memory(&self) -> Option<&Arc<MemoryStore>> {
        self.p.memory.as_ref()
    }

    /// Requests currently inside the engine (queued or running).
    pub fn in_flight(&self) -> u32 {
        self.admitted.load(Ordering::SeqCst)
    }

    /// Admission limit: running neural slots plus the bounded queue.
    fn capacity(&self) -> u32 {
        self.p.limits.queue_capacity.max(1) + self.p.limits.max_parallel_inference.max(1)
    }

    /// Cancel an in-flight request. `false` when no such request is running.
    pub fn cancel(&self, id: &RequestId) -> bool {
        let token = self.inflight.lock().ok().and_then(|m| m.get(id).cloned());
        match token {
            Some(t) => {
                t.cancel();
                true
            }
            None => false,
        }
    }

    /// Stop accepting requests, cancel everything in flight, wait for it to finish (up to
    /// [`SHUTDOWN_DRAIN`]) and unload all models. Idempotent.
    pub async fn shutdown(&self) {
        self.shutting_down.store(true, Ordering::SeqCst);
        self.root.cancel();
        let t = Instant::now();
        while self.admitted.load(Ordering::SeqCst) > 0 && t.elapsed() < SHUTDOWN_DRAIN {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        if let Some(m) = &self.p.manager {
            m.shutdown().await;
        }
    }

    pub fn stats(&self) -> EngineStats {
        let mut s = EngineStats {
            uptime_s: self.started.elapsed().as_secs_f64(),
            hardware_profile: format!("{:?}", self.p.profile),
            requests: 0,
            succeeded: 0,
            errors: 0,
            errors_by_code: Default::default(),
            by_route: Default::default(),
            cache_hits: Default::default(),
            escalations: 0,
            replans: 0,
            degraded: 0,
            latency: Default::default(),
            prompt_tokens: 0,
            completion_tokens: 0,
            decode_tokens_per_s_avg: None,
            cpu_ms_avg: None,
            cpu_measured_requests: 0,
            in_flight: self.admitted.load(Ordering::SeqCst),
            queue_depth: self.waiting_neural.load(Ordering::SeqCst),
            queue_capacity: self.p.limits.queue_capacity,
            max_parallel_inference: self.p.limits.max_parallel_inference,
            cache: self.p.cache.as_ref().map(|c| c.stats()),
            loaded_models: self.p.manager.as_ref().map(|m| m.loaded()).unwrap_or_default(),
            router: self.p.router.stats(),
        };
        self.stats.fill(&mut s);
        s
    }

    /// Route and plan without executing (no history entry, no side effects).
    pub fn explain(&self, request: Request) -> Explanation {
        let req = normalize(request, &self.p.limits);
        let snap = self.p.snapshots.snapshot();
        let decision = self.p.router.decide(&req);
        match self.p.planner.plan(&decision, &req, &snap) {
            Ok(plan) => Explanation { decision, plan: Some(plan), plan_error: None },
            Err(e) => Explanation { decision, plan: None, plan_error: Some(e.to_string()) },
        }
    }

    fn runtime_pids(&self) -> Vec<u32> {
        self.p.manager.as_ref().map(|m| m.loaded().iter().filter_map(|l| l.pid).collect()).unwrap_or_default()
    }

    /// Run one request. `sink` receives the answer text: streamed when the final step writes
    /// it with a model (a validation failure after streaming is recorded in the decision
    /// reasons, not escalated), otherwise as one chunk after validation.
    pub async fn run(&self, request: Request, sink: Option<TokenSink>) -> NanoResult<Response> {
        let t0 = Instant::now();
        if self.shutting_down.load(Ordering::SeqCst) {
            return Err(NanoError::NotReady("the engine is shutting down".into()));
        }
        let cap = self.capacity();
        if self.admitted.fetch_add(1, Ordering::SeqCst) >= cap {
            self.admitted.fetch_sub(1, Ordering::SeqCst);
            let err = NanoError::ResourceExhausted(format!("engine queue is full ({cap} requests in flight)"));
            self.stats.record(&Err(NanoError::ResourceExhausted(String::new())), 0);
            return Err(err);
        }
        let _admitted = CountGuard(&self.admitted);
        let epoch0 = self.epoch.fetch_add(1, Ordering::SeqCst) + 1;
        let alone = self.admitted.load(Ordering::SeqCst) == 1;
        let cpu0: Option<CpuSample> = if alone { self.cpu.sample(&self.runtime_pids()) } else { None };

        let id = request.id.clone();
        let token = self.root.child_token();
        {
            let mut m = self.inflight.lock().map_err(|_| NanoError::Internal("in-flight registry poisoned".into()))?;
            if m.contains_key(&id) {
                return Err(NanoError::InvalidInput(format!("request `{id}` is already in flight")));
            }
            m.insert(id.clone(), token.clone());
        }
        let _registered = Registered { engine: self, id };

        let mut replans = 0u32;
        let mut result = self.run_inner(request, sink, &token, t0, &mut replans).await;
        if let (Ok(r), Some(a)) = (&mut result, &cpu0)
            && self.epoch.load(Ordering::SeqCst) == epoch0
            && let Some(b) = self.cpu.sample(&self.runtime_pids())
        {
            r.stats.cpu_ms = Some(CpuMeter::delta_ms(a, &b));
        }
        self.stats.record(&result, u64::from(replans));
        result
    }

    /// The memory to prepend to this request. When the client already sent the earlier
    /// turns (the Playground with session memory sends the whole history), only the memory
    /// notes (facts, summaries: system messages) are kept, so no turn appears twice.
    fn memory_context(&self, req: &NormalizedRequest) -> Option<MemoryContext> {
        let r = &req.request;
        let session = r.session.as_ref().filter(|_| r.use_memory)?;
        let mem = self.p.memory.as_ref().filter(|m| m.enabled())?;
        let budget = self.p.cfg.memory.max_session_tokens.min(req.budget.max_context_tokens / 2);
        match mem.build_context(&r.tenant, session, budget) {
            Ok(mut c) => {
                if carries_history(req) {
                    c.messages.retain(|m| m.role == Role::System);
                }
                Some(c)
            }
            Err(e) => {
                tracing::warn!(error = %e, "memory context unavailable");
                None
            }
        }
    }

    /// Everything besides the request that changes an answer. The sampling setting is part
    /// of it, so answers sampled under `chat` and `greedy` never share a cache partition
    /// (the exact layer stores only algorithmic answers, which do not depend on it; the
    /// semantic layer may store model answers of allowed classes).
    fn answer_context(&self, req: &NormalizedRequest, mem: Option<&MemoryContext>) -> AnswerContext {
        AnswerContext {
            model: req.request.model.clone(),
            sampling: Some(self.p.sampling.for_request(&req.text).cache_params()),
            system_prompt_hash: Some(self.p.fingerprint.clone()),
            extra_context_hash: mem.and_then(MemoryContext::content_hash),
            ..AnswerContext::default()
        }
    }

    fn exact_key(&self, req: &NormalizedRequest, mem: Option<&MemoryContext>) -> Option<ExactKey> {
        let cache = self.p.cache.as_ref()?;
        // An answer about an attached file or image depends on it, which no cache key covers.
        if !cache.exact().enabled()
            || req.request.force_route.is_some()
            || !req.request.attachments.is_empty()
            || req.request.has_images()
        {
            return None;
        }
        Some(ExactKey::for_request(req, &CacheScope::tenant(&req.request.tenant), &self.answer_context(req, mem)))
    }

    fn post_memory(&self, req: &NormalizedRequest, answer: &str) {
        let r = &req.request;
        let (Some(session), true) = (r.session.as_ref(), r.use_memory) else { return };
        let Some(mem) = self.p.memory.as_ref().filter(|m| m.enabled()) else { return };
        let res = mem
            .append(&r.tenant, session, &nano_core::Message::user(req.text.clone()))
            .and_then(|_| mem.append(&r.tenant, session, &nano_core::Message::assistant(answer.to_string())));
        match res {
            Ok(o) if o.needs_compression => {
                if let Err(e) = mem.compress_extractive(&r.tenant, session, self.p.embedder.as_deref()) {
                    tracing::warn!(error = %e, "memory compression failed");
                }
            }
            Ok(_) => {}
            Err(e) => tracing::warn!(error = %e, "memory append failed"),
        }
    }

    async fn deliver(&self, sink: Option<&TokenSink>, text: &str) {
        if let Some(tx) = sink
            && !text.is_empty()
        {
            let _ = tx.send(text.to_string()).await;
        }
    }

    async fn run_inner(
        &self,
        request: Request,
        sink: Option<TokenSink>,
        token: &CancellationToken,
        t0: Instant,
        replans: &mut u32,
    ) -> NanoResult<Response> {
        let req = normalize(request, &self.p.limits);
        if req.text.trim().is_empty() && !req.request.has_images() {
            return Err(NanoError::InvalidInput("the request has no user message text".into()));
        }
        let deadline = t0 + Duration::from_millis(req.budget.max_latency_ms);
        let mem = self.memory_context(&req);

        // Exact cache (before routing: the key does not depend on the route).
        let key = self.exact_key(&req, mem.as_ref());
        if let (Some(k), Some(cache)) = (&key, &self.p.cache)
            && let Some(mut hit) = cache.exact().get(k, &req.request.id)
        {
            hit.stats.total_ms = t0.elapsed().as_secs_f64() * 1000.0;
            self.deliver(sink.as_ref(), &hit.text()).await;
            self.post_memory(&req, &hit.text());
            return Ok(hit);
        }

        let snap = self.p.snapshots.snapshot();
        let decision = self.p.router.route(&req, &snap);
        let ctx_hash = self.answer_context(&req, mem.as_ref());

        // Semantic cache (needs the class; only when enabled and an embedder is wired). Never
        // with attachments: the answer depends on the files, not only on the question.
        let cacheable =
            req.request.force_route.is_none() && req.request.attachments.is_empty() && !req.request.has_images();
        if let (Some(cache), Some(emb)) = (&self.p.cache, &self.p.embedder)
            && cache.semantic().enabled()
            && cacheable
        {
            let scope = CacheScope::tenant(&req.request.tenant);
            let q = SemanticQuery { request: &req, class: decision.class, scope: &scope, context: &ctx_hash };
            match cache.semantic().lookup(&q, emb.as_ref()) {
                Ok(SemanticOutcome::Hit(hit)) => {
                    let mut r = hit.response;
                    r.stats.total_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    self.deliver(sink.as_ref(), &r.text()).await;
                    self.post_memory(&req, &r.text());
                    return Ok(r);
                }
                Ok(_) => {}
                Err(e) => tracing::warn!(error = %e, "semantic cache lookup failed"),
            }
        }

        let exec_req = {
            let mut r = req.clone();
            if let Some(m) = mem.as_ref().filter(|m| !m.messages.is_empty()) {
                let mut msgs = prompt::wrap_memory(req.request.id.as_str(), &m.messages);
                msgs.append(&mut r.request.messages);
                r.request.messages = msgs;
            }
            Arc::new(r)
        };

        let mut decision_now = decision.clone();
        let mut plan = self.p.planner.plan(&decision_now, &req, &snap)?;
        let mut plan_reasons = plan.reasons.clone();
        let mut degraded = plan.degraded;
        let mut escalations: Vec<Escalation> = Vec::new();
        let mut totals = Totals::default();
        let (executed, validation_failed, final_plan, streamed) = loop {
            let can_escalate = plan.max_escalations > 0 && !plan.validators.is_empty();
            // A streaming client sees the answer as it is written, even when the plan could
            // still escalate: a validation failure after text was streamed is then reported,
            // not escalated (below). Without a sink nothing changes: validate, then deliver.
            let live = sink.is_some()
                && !has_confidence_gate(&plan)
                && ((!can_escalate && !is_formalize_pair(&plan)) || streams_final_text(&plan));
            let run = self
                .execute_plan(
                    &plan,
                    &exec_req,
                    token,
                    deadline,
                    if live { sink.clone() } else { None },
                    t0,
                    &mut totals,
                )
                .await;
            match run {
                Ok(ex) => match self.validate(&plan, decision_now.class, &exec_req, &ex.output) {
                    None => break (ex, false, plan, live),
                    Some(reason) => {
                        if can_escalate && live && streamed_text(&plan, &ex.output) {
                            plan_reasons.push(format!("validation failed after streaming: {reason}; not escalated"));
                            break (ex, true, plan, live);
                        }
                        if can_escalate && let Some(next) = self.p.planner.escalate(&plan, &reason, &req, &snap) {
                            escalations.push(Escalation {
                                from: describe_plan(&plan),
                                to: describe_plan(&next),
                                reason: reason.clone(),
                            });
                            self.p.router.note_escalation();
                            degraded |= next.degraded;
                            plan_reasons.push(format!("validation failed: {reason}"));
                            plan_reasons.extend(next.reasons.iter().cloned());
                            plan = next;
                            continue;
                        }
                        plan_reasons.push(format!("validation failed, no escalation left: {reason}"));
                        break (ex, true, plan, live);
                    }
                },
                Err(NanoError::NotApplicable { reason }) => {
                    *replans += 1;
                    let next_decision = self.replan_decision(&decision_now, &plan, &reason, &req, *replans)?;
                    self.p.router.note_replan();
                    let next = self.p.planner.plan(&next_decision, &req, &snap)?;
                    plan_reasons.push(format!("{} not applicable: {reason}", describe_plan(&plan)));
                    plan_reasons.extend(next.reasons.iter().cloned());
                    degraded |= next.degraded;
                    decision_now = next_decision;
                    plan = next;
                }
                Err(e) => return Err(e),
            }
        };

        if !streamed {
            self.deliver(sink.as_ref(), &executed.output.output.to_text()).await;
            if sink.is_some() {
                totals.first_token_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
            }
        }

        let neural_final = final_plan.steps.last().is_some_and(is_neural);
        let finish_reason = match (&executed.output.gen_stats, final_plan.steps.last().map(|s| &s.kind)) {
            _ if totals.cut_by_deadline => Some(FinishReason::Length),
            (Some(g), Some(StepKind::Neural { max_tokens, .. })) if neural_final => {
                // StepOutput carries no finish reason: reaching max_tokens means truncation.
                Some(if g.completion_tokens >= *max_tokens { FinishReason::Length } else { FinishReason::Stop })
            }
            _ => None,
        };
        let citations = executed
            .steps
            .iter()
            .find_map(|s| match &s.output {
                Output::Chunks(c) => Some(c.clone()),
                _ => None,
            })
            .unwrap_or_else(|| prompt::attachment_citations(&req.request));
        let model = executed.steps.iter().rev().find_map(|s| s.model.clone());
        let mut decision_out = decision_now.clone();
        decision_out.reasons.extend(plan_reasons);
        let stats = ExecStats {
            total_ms: t0.elapsed().as_secs_f64() * 1000.0,
            ttft_ms: totals.first_token_ms,
            queue_ms: totals.queue_ms,
            cpu_ms: None,
            prompt_tokens: totals.prompt_tokens,
            completion_tokens: totals.completion_tokens,
            decode_tokens_per_s: totals.last_gen.map(|g| g.decode_tokens_per_s).filter(|t| *t > 0.0),
        };
        let response = Response {
            id: req.request.id.clone(),
            output: executed.output.output.clone(),
            finish_reason,
            citations,
            provenance: Provenance {
                route: final_plan.route,
                executor: executed.output.executor.clone(),
                model,
                cache_layer: None,
                decision: Some(decision_out),
                escalations,
                degraded,
            },
            stats,
        };

        // Exact cache: only answers computed by the Algorithmic Engine alone.
        let pure_algorithmic = final_plan.route == RouteKind::Algorithmic
            && executed.steps.iter().all(|s| s.executor.starts_with("algo."))
            && !validation_failed;
        if let (Some(k), Some(cache), true) = (&key, &self.p.cache, pure_algorithmic) {
            let adm = Admission { class: Some(decision_now.class), ..Admission::default() };
            cache.exact().put(&req, k, &response, &adm);
        }
        if let (Some(cache), Some(emb)) = (&self.p.cache, &self.p.embedder)
            && cache.semantic().enabled()
            && cacheable
        {
            let scope = CacheScope::tenant(&req.request.tenant);
            let q = SemanticQuery { request: &req, class: decision_now.class, scope: &scope, context: &ctx_hash };
            let adm = Admission {
                class: Some(decision_now.class),
                cacheable: false,
                finish_reason: response.finish_reason,
                validation_failed,
            };
            if let Err(e) = cache.semantic().put(&q, &response, &adm, emb.as_ref()) {
                tracing::warn!(error = %e, "semantic cache put failed");
            }
        }
        self.post_memory(&req, &response.text());
        Ok(response)
    }

    /// The decision to re-plan with after `NotApplicable`, or the refusal itself when no
    /// more general route may answer.
    fn replan_decision(
        &self,
        d: &RouteDecision,
        failed: &ExecutionPlan,
        reason: &str,
        req: &NormalizedRequest,
        n: u32,
    ) -> NanoResult<RouteDecision> {
        let refuse = |why: &str| Err(NanoError::not_applicable(format!("{reason} ({why})")));
        if n > MAX_REPLANS {
            return refuse("re-plan limit reached");
        }
        if req.request.force_route.is_some() {
            return refuse("the route was forced by the request");
        }
        let retrieval = failed.steps.iter().any(|s| matches!(s.kind, StepKind::Retrieval { .. }));
        let explicit_docs = !req.request.collections.is_empty() || d.decided_by == "detector:retrieval";
        if retrieval && (explicit_docs || d.class == TaskClass::Search) {
            return refuse("the request asks about the knowledge base; answering without documents could invent facts");
        }
        if failed.steps.iter().all(|s| matches!(s.kind, StepKind::Neural { formalize: false, .. })) {
            return refuse("no more general route");
        }
        let mut next = d.clone();
        next.route = RouteKind::Neural;
        next.decided_by = format!("{REPLAN_PREFIX}{}", failed.route);
        next.reasons.push(format!("{} refused ({reason}); re-planned to NEURAL", failed.route));
        Ok(next)
    }

    fn validate(
        &self,
        plan: &ExecutionPlan,
        class: TaskClass,
        req: &NormalizedRequest,
        out: &StepOutput,
    ) -> Option<String> {
        for name in &plan.validators {
            if let Some(gate) = nano_router::policy::confidence_gate(name) {
                if let Some(why) = below_gate(gate, out) {
                    return Some(format!("{name}: {why}"));
                }
                continue;
            }
            if name == V_COPIED {
                let missing = values_missing_from_text(&req.text, &out.output.to_text());
                if !missing.is_empty() {
                    return Some(format!("{name}: not in the request: {}", missing.join(", ")));
                }
                continue;
            }
            match self.p.validators.get(name) {
                Some(v) => {
                    if let Verdict::Fail(why) = v.validate(class, req, out) {
                        return Some(format!("{name}: {why}"));
                    }
                }
                None => tracing::warn!(validator = %name, "plan names an unknown validator"),
            }
        }
        None
    }

    fn executor_for(&self, step: &Step) -> NanoResult<Arc<dyn Executor>> {
        match &step.kind {
            StepKind::Algorithmic { .. } => Ok(self.p.algo.clone()),
            StepKind::Neural { .. } => {
                self.p.neural.clone().ok_or_else(|| NanoError::Unsupported("no neural executor is configured".into()))
            }
            StepKind::Retrieval { .. } => self
                .p
                .retrieval
                .clone()
                .ok_or_else(|| NanoError::Unsupported("no knowledge engine is configured".into())),
            StepKind::Specialist { name } => self
                .p
                .specialists
                .get(name)
                .cloned()
                .ok_or_else(|| NanoError::Unsupported(format!("no `{name}` specialist is configured"))),
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_plan(
        &self,
        plan: &ExecutionPlan,
        req: &Arc<NormalizedRequest>,
        token: &CancellationToken,
        deadline: Instant,
        sink: Option<TokenSink>,
        t0: Instant,
        totals: &mut Totals,
    ) -> NanoResult<Executed> {
        let samples = req.budget.self_consistency.max(1) as usize;
        if samples > 1 && (is_formalize_pair(plan) || is_formalize_pair_then_compose(plan)) {
            let (voted, formal) = self.self_consistency(plan, req, token, deadline, t0, totals, samples).await?;
            let Some(compose) = plan.steps.get(2) else { return Ok(voted) };
            // The answer is written around the winning sample only (its expression and value).
            let previous = vec![formal, voted.output.clone()];
            let out = self.run_step(compose, req, token, deadline, previous, sink, t0, totals).await?;
            let mut steps = voted.steps;
            steps.push(out.clone());
            return Ok(Executed { output: out, steps });
        }
        // What later steps see; `steps` keeps every output (citations come from there).
        let mut previous: Vec<StepOutput> = Vec::with_capacity(plan.steps.len());
        let mut steps: Vec<StepOutput> = Vec::with_capacity(plan.steps.len());
        let last = plan.steps.len().saturating_sub(1);
        // After passages were taken from an inline document, the model steps read the user's
        // message with only those passages left in it, not the whole pasted text again.
        let mut step_req = req.clone();
        for (i, step) in plan.steps.iter().enumerate() {
            let step_sink = if i == last { sink.clone() } else { None };
            let out = self.run_step(step, &step_req, token, deadline, previous.clone(), step_sink, t0, totals).await?;
            match inline_passages_request(req, &out) {
                Some(cut) => step_req = cut,
                None => previous.push(out.clone()),
            }
            steps.push(out);
        }
        let output = steps.last().cloned().ok_or_else(|| NanoError::Internal("empty execution plan".into()))?;
        Ok(Executed { output, steps })
    }

    /// Program-aided self-consistency (Deep): up to `n` formalize → compute pairs, majority
    /// vote over the computed answers; stops early once a value has a majority. Returns the
    /// winning computed value (with every step run) and the formalize output it came from.
    #[allow(clippy::too_many_arguments)]
    async fn self_consistency(
        &self,
        plan: &ExecutionPlan,
        req: &Arc<NormalizedRequest>,
        token: &CancellationToken,
        deadline: Instant,
        t0: Instant,
        totals: &mut Totals,
        n: usize,
    ) -> NanoResult<(Executed, StepOutput)> {
        let mut previous: Vec<StepOutput> = Vec::new();
        // (computed value, its formalize output, the computed output)
        let mut votes: Vec<(String, StepOutput, StepOutput)> = Vec::new();
        let mut refusal: Option<String> = None;
        for _ in 0..n {
            let formal =
                match self.run_step(&plan.steps[0], req, token, deadline, previous.clone(), None, t0, totals).await {
                    Ok(o) => o,
                    Err(NanoError::Timeout(ms)) if !votes.is_empty() => {
                        tracing::debug!(ms, "self-consistency stopped by the deadline");
                        break;
                    }
                    Err(e) => return Err(e),
                };
            previous.push(formal.clone());
            match self.run_step(&plan.steps[1], req, token, deadline, previous.clone(), None, t0, totals).await {
                Ok(a) => {
                    let key = a.output.to_text().trim().to_string();
                    previous.push(a.clone());
                    votes.push((key, formal, a));
                }
                Err(NanoError::NotApplicable { reason }) => refusal = Some(reason),
                Err(e) => return Err(e),
            }
            let best = votes.iter().filter(|(k, ..)| votes.iter().filter(|(k2, ..)| k2 == k).count() * 2 > n).count();
            if best > 0 {
                break;
            }
        }
        if votes.is_empty() {
            return Err(NanoError::not_applicable(
                refusal.unwrap_or_else(|| "no program-aided sample could be computed".into()),
            ));
        }
        // Majority; ties go to the earliest sample (the greedy one).
        let mut best: Option<(usize, &StepOutput, &StepOutput)> = None;
        for (k, formal, out) in &votes {
            let c = votes.iter().filter(|(k2, ..)| k2 == k).count();
            if best.is_none_or(|(bc, ..)| c > bc) {
                best = Some((c, formal, out));
            }
        }
        let (formal, output) =
            best.map(|(_, f, o)| (f.clone(), o.clone())).ok_or_else(|| NanoError::Internal("no vote".into()))?;
        Ok((Executed { output, steps: previous }, formal))
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_step(
        &self,
        step: &Step,
        req: &Arc<NormalizedRequest>,
        token: &CancellationToken,
        deadline: Instant,
        previous: Vec<StepOutput>,
        sink: Option<TokenSink>,
        t0: Instant,
        totals: &mut Totals,
    ) -> NanoResult<StepOutput> {
        let exec = self.executor_for(step)?;
        let budget_ms = req.budget.max_latency_ms;
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(NanoError::Timeout(budget_ms));
        }
        let mut timeout = remaining.min(Duration::from_millis(step.timeout_ms.max(1)));
        let _permit = if is_neural(step) {
            let wait = Instant::now();
            self.waiting_neural.fetch_add(1, Ordering::SeqCst);
            let acquired = {
                let _waiting = CountGuard(&self.waiting_neural);
                tokio::select! {
                    biased;
                    _ = token.cancelled() => Err(NanoError::Cancelled),
                    _ = tokio::time::sleep(timeout) => Err(NanoError::Timeout(budget_ms)),
                    p = self.neural_permits.clone().acquire_owned() => {
                        p.map_err(|_| NanoError::Internal("neural slots closed".into()))
                    }
                }
            };
            let waited = wait.elapsed();
            totals.queue_ms += waited.as_secs_f64() * 1000.0;
            timeout = timeout.saturating_sub(waited);
            Some(acquired?)
        } else {
            None
        };
        if timeout.is_zero() {
            return Err(NanoError::Timeout(budget_ms));
        }
        let step_cancel = token.child_token();
        let streaming = sink.is_some();
        let ctx = ExecCtx { request: req.clone(), cancel: step_cancel.clone(), deadline, sink, previous };
        let started = Instant::now();
        let fut = exec.execute(step, &ctx);
        tokio::pin!(fut);
        let stopped = tokio::select! {
            biased;
            _ = token.cancelled() => Err(NanoError::Cancelled),
            r = &mut fut => Ok(r),
            _ = tokio::time::sleep(timeout) => {
                Err(NanoError::Timeout(if Instant::now() >= deadline { budget_ms } else { timeout.as_millis() as u64 }))
            }
        };
        let res = match stopped {
            Ok(r) => r,
            Err(e) => {
                // Do not drop the executor's future: cancel its token and let it observe the
                // cancellation, so the backend can confirm the stop (nano-infer kills a
                // runtime stuck in prompt processing) before the CPU is considered free.
                step_cancel.cancel();
                match tokio::time::timeout(CANCEL_GRACE, &mut fut).await {
                    // The deadline (or the step timeout) stopped the final, streaming step
                    // after text reached the client: finish with that text, finish reason
                    // `length`, instead of an error after a half-streamed answer. A cancel
                    // stays an error.
                    Ok(Ok(partial))
                        if streaming
                            && is_neural(step)
                            && matches!(e, NanoError::Timeout(_))
                            && !partial.output.to_text().trim().is_empty() =>
                    {
                        tracing::debug!(step = %describe_step(step), "deadline: returning the streamed part");
                        totals.cut_by_deadline = true;
                        Ok(partial)
                    }
                    Ok(_) => Err(e),
                    Err(_) => {
                        tracing::warn!(step = %describe_step(step), "executor did not stop within the cancel grace");
                        Err(e)
                    }
                }
            }
        };
        if res.is_err() {
            step_cancel.cancel();
        }
        let out = res?;
        if let Some(g) = &out.gen_stats {
            totals.prompt_tokens += g.prompt_tokens;
            totals.completion_tokens += g.completion_tokens;
            totals.last_gen = Some(*g);
            if g.completion_tokens > 0 {
                let offset = started.duration_since(t0).as_secs_f64() * 1000.0;
                totals.first_token_ms = Some(offset + g.ttft_ms);
            }
        }
        Ok(out)
    }
}

/// Snapshot source used when the caller wires none (tests): the live host.
pub(crate) fn host_snapshot_source() -> Arc<dyn SnapshotSource> {
    Arc::new(crate::snapshot::CachedSnapshot::new(Duration::from_secs(1)))
}
