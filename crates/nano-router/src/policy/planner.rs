//! Adaptive Compute planner (Phase 6, ARCHITECTURE §6.6): decision + budget + resources →
//! `ExecutionPlan`, and the escalation ladder after a validation failure.
//!
//! Rules (every number comes from `Budget::for_mode`, the quality/cost table or the
//! resource snapshot; the plan's `reasons` say which):
//! - **Tier per mode.** Fast: the smallest installed tier. Deep: the largest tier the
//!   budget allows. Standard: the cheapest measured option whose quality for the class is
//!   within `tier_tolerance` (2 p.p.) of the best one when the user asked for a short answer
//!   (what the table measures), the best measured tier otherwise (ties → cheaper); the
//!   largest allowed tier when not every allowed tier is measured, when the classifier was
//!   unsure about the class (`fallback`), or when a numeric class asks several numbered
//!   questions (the table measures single short answers).
//! - **Cascade** (`cascade:<tier>` in the table, short answers only, both tiers loadable):
//!   the lower tier answers with token log-probabilities; when its least likely token is
//!   below the measured gate, the `min_token_prob>=` validator fails and the next tier
//!   answers (the usual escalation).
//! - **Constrained output**: an extraction request that names its JSON keys gets a JSON
//!   schema for its neural step ([`super::constraint`]).
//! - **Output length** follows the answer the user asked for (`nano_core::answer_style`):
//!   only an explicit short-answer instruction gets the class's measured cap (2 × the
//!   Jafari Mix `completion_tokens_p99`, at least 64); every other answer gets the mode's
//!   full output budget. Formalize steps only write an expression and keep a small cap.
//! - **Program-aided HYBRID** for numeric classes (`math_word`, and arithmetic/units/dates
//!   that missed the algorithmic threshold): the model writes an expression, the
//!   Algorithmic Engine computes it. Chosen over direct neural when the table measures it
//!   at least as good, or by the architectural default (`math_word` → HYBRID) when not measured.
//!   A request with several numbered questions is answered directly instead: one expression
//!   answers only one of them.
//! - **Calculator as a tool** (compose): when the answer of a numeric class would be a bare
//!   value from the Algorithmic Engine (ALGORITHMIC, or formalize → compute) but the user
//!   asked for an explanation, steps or a format, a final neural step writes the answer
//!   around the exact values (`StepKind::Neural { compose: true }`).
//! - **Retrieval**: `k` and rerank from the budget; rerank only if a reranker exists.
//! - **Downgrade** when the chosen model does not fit the available RAM (+ RAM of
//!   evictable loaded models − reserve) or its measured p95 latency exceeds the budget:
//!   the next cheaper tier, `degraded = true`.
//! - **Escalation** (≤ `max_escalations`: Fast 0, Standard 1, Deep 2): next tier up; then a
//!   method switch (program-aided ↔ direct) at the same tier; never an option tried before.
//!   A compose plan only moves its model up: the exact values are kept.

use super::catalog::{CatalogModel, ModelCatalog};
use super::constraint::requested_json_schema;
use super::table::{PlanOption, QualityCostTable, tier_str};
use crate::router::{Availability, FALLBACK, UNSURE_REASON, algorithmic_handler};
use nano_algo::common::split_instruction;
use nano_core::{
    AnswerStyle, Budget, ExecutionPlan, Mode, NanoError, NanoResult, NeuralTier, NormalizedRequest, Planner,
    ResourceSnapshot, RouteDecision, RouteKind, Step, StepKind, TaskClass, answer_style, numbered_questions,
};
use std::sync::Arc;

const ALGO_TIMEOUT_MS: u64 = 2_000;
const RETRIEVAL_TIMEOUT_MS: u64 = 10_000;
const TIERS: [NeuralTier; 3] = [NeuralTier::Small, NeuralTier::Standard, NeuralTier::Deep];
const MIB: u64 = 1024 * 1024;
/// Output cap of a formalize step: it writes one expression (the largest measured formalize
/// p99 is 240 tokens), however large the mode's answer budget is.
const FORMALIZE_MAX_TOKENS: u32 = 512;
/// Smallest measured cap for a short answer.
const MIN_SHORT_TOKENS: u32 = 64;

/// Validator names (as registered by `nano_algo::validate::all()`).
pub const V_FORMAT: &str = "format_length";
pub const V_LANGUAGE: &str = "language_match";
pub const V_ARITH: &str = "arith_recompute";
pub const V_JSON: &str = "json_schema";
/// Prefix of the confidence gate of a cascade: `min_token_prob>=<p>` fails when the least
/// likely generated token of the answer has a probability below `p` (or when the runtime
/// reported no log-probabilities), so the plan escalates to the next tier.
pub const V_CONFIDENCE_PREFIX: &str = "min_token_prob>=";
/// Validator of a constrained extraction: every extracted text value occurs in the data
/// of the request ([`crate::policy::constraint::values_missing_from_text`]).
pub const V_COPIED: &str = "json_values_in_text";

/// Validator name of a confidence gate `p`.
pub fn confidence_validator(p: f32) -> String {
    format!("{V_CONFIDENCE_PREFIX}{p:.3}")
}

/// The gate of a validator name made by [`confidence_validator`].
pub fn confidence_gate(name: &str) -> Option<f32> {
    name.strip_prefix(V_CONFIDENCE_PREFIX)?.parse().ok()
}

/// Reason of a plan that ends with a compose step.
pub const COMPOSE_REASON: &str =
    "compose: the user asked for an explanation/format; exact values from the Algorithmic Engine";

#[derive(Debug, Clone)]
pub struct PlannerSettings {
    pub availability: Availability,
    /// RAM kept free for the OS and the engine (`resources.min_free_ram_mb`).
    pub min_free_ram_bytes: u64,
    /// Standard mode: a cheaper tier is chosen when its measured quality for the class is at
    /// most this much (absolute accuracy) below the best measured tier.
    pub tier_tolerance: f32,
    /// Cascades (start low, escalate on low confidence) are allowed: the engine can keep the
    /// models of two tiers loaded (`max_loaded_models ≥ 2`).
    pub cascade: bool,
}

/// Default [`PlannerSettings::tier_tolerance`]: the accuracy non-inferiority margin of the
/// product hypothesis (BENCHMARK_PLAN §2).
pub const DEFAULT_TIER_TOLERANCE: f32 = 0.02;

impl Default for PlannerSettings {
    fn default() -> Self {
        PlannerSettings {
            availability: Availability::default(),
            min_free_ram_bytes: 0,
            tier_tolerance: DEFAULT_TIER_TOLERANCE,
            cascade: true,
        }
    }
}

#[derive(Debug)]
pub struct AdaptivePlanner {
    table: Arc<QualityCostTable>,
    catalog: Arc<dyn ModelCatalog>,
    settings: PlannerSettings,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Neural,
    Formalize,
    Rag,
}

impl Kind {
    fn option(self, t: NeuralTier) -> PlanOption {
        match self {
            Kind::Neural => PlanOption::Neural(t),
            Kind::Formalize => PlanOption::Formalize(t),
            Kind::Rag => PlanOption::Rag(t),
        }
    }
}

/// An option the Standard rule may pick for a class (see [`AdaptivePlanner::choose`]).
#[derive(Debug, Clone)]
struct Candidate {
    /// Start tier, as an index of the ladder.
    idx: usize,
    option: PlanOption,
    quality: f32,
    cost: Option<f32>,
    /// Confidence gate of a cascade.
    gate: Option<f32>,
    source: String,
}

/// Classes whose answer is a number computed from the text (program-aided candidates).
pub fn is_numeric(class: TaskClass) -> bool {
    matches!(class, TaskClass::MathWord | TaskClass::Arith | TaskClass::UnitConvert | TaskClass::DateTime)
}

fn is_json(class: TaskClass) -> bool {
    matches!(class, TaskClass::JsonOps | TaskClass::ExtractStructured | TaskClass::RegexExtract)
}

/// Validators for the final output of a plan.
pub fn validators_for(class: TaskClass, final_route: RouteKind) -> Vec<String> {
    match final_route {
        RouteKind::Algorithmic | RouteKind::Retrieval | RouteKind::Cache => Vec::new(),
        _ => {
            let mut v = vec![V_FORMAT.to_string()];
            // A JSON answer has no language of its own: its keys are identifiers the user
            // named and its values are copied from the data, so a language check would fail a
            // correct `{"date": "2027-11-06"}` for a Russian request and escalate it.
            if !is_json(class) {
                v.push(V_LANGUAGE.into());
            }
            if is_numeric(class) || class == TaskClass::Reasoning {
                v.push(V_ARITH.into());
            }
            if is_json(class) {
                v.push(V_JSON.into());
            }
            v
        }
    }
}

/// Validators for the text a compose step writes around exact values: format and language
/// only. The numbers come from the Algorithmic Engine; the numeric checks of a direct
/// answer (the final number of the text against a recomputation) would misread a step-by-
/// step explanation.
pub fn compose_validators() -> Vec<String> {
    vec![V_FORMAT.to_string(), V_LANGUAGE.to_string()]
}

/// `decided_by` prefix of a decision the engine re-plans after `NotApplicable`
/// (`replan:<failed route>`). The planner then builds a direct plan: the program-aided
/// compute step (or the exact route) has just refused this request.
pub const REPLAN_PREFIX: &str = "replan:";

const CLASS_MARK: &str = "class: ";
const ATTEMPT_MARK: &str = "attempt: ";
/// Attempt option of a compose step (`attempt: compose:<tier>`); not a table option.
const COMPOSE_OPTION: &str = "compose:";

fn class_of(plan: &ExecutionPlan) -> Option<TaskClass> {
    plan.reasons
        .iter()
        .find_map(|r| r.strip_prefix(CLASS_MARK))
        .and_then(|name| TaskClass::ALL.iter().copied().find(|c| c.as_str() == name))
}

fn tried(plan: &ExecutionPlan, option: PlanOption) -> bool {
    let s = format!("{ATTEMPT_MARK}{}", option.as_string());
    plan.reasons.iter().any(|r| r.starts_with(&s))
}

fn compose_attempt(t: NeuralTier) -> String {
    format!("{ATTEMPT_MARK}{COMPOSE_OPTION}{}", tier_str(t))
}

/// The classifier was unsure about the class: a `fallback` decision, also after the engine
/// re-planned it (a re-plan rewrites `decided_by` but keeps the reasons).
fn is_fallback(d: &RouteDecision) -> bool {
    d.decided_by == FALLBACK
        || (d.decided_by.starts_with(REPLAN_PREFIX) && d.reasons.iter().any(|r| r.starts_with(UNSURE_REASON)))
}

/// Number of numbered questions when the user asked several in one prose request.
fn several_questions(req: &NormalizedRequest) -> Option<usize> {
    if answer_style(&req.text) != AnswerStyle::Prose {
        return None;
    }
    Some(numbered_questions(&req.text)).filter(|n| *n >= 2)
}

/// Why the class's measured quality must not pick the tier in Standard mode, if it must not:
/// the classifier was unsure about the class, or a numeric class asks several questions
/// (answered directly instead of program-aided; the table measures single short answers).
fn table_does_not_apply(d: &RouteDecision, req: &NormalizedRequest) -> Option<String> {
    if is_fallback(d) {
        Some(format!("the classifier is unsure about {}, so its measured table does not pick the tier", d.class))
    } else if is_numeric(d.class) {
        several_questions(req)
            .map(|n| format!("{n} numbered questions in one request; the table measures single short answers"))
    } else {
        None
    }
}

impl AdaptivePlanner {
    pub fn new(table: Arc<QualityCostTable>, catalog: Arc<dyn ModelCatalog>, settings: PlannerSettings) -> Self {
        AdaptivePlanner { table, catalog, settings }
    }

    pub fn table(&self) -> &QualityCostTable {
        &self.table
    }

    /// Installed models per allowed tier, ascending.
    fn ladder(&self, class: TaskClass, budget: &Budget) -> Vec<(NeuralTier, CatalogModel)> {
        TIERS
            .iter()
            .filter(|t| **t <= budget.max_tier)
            .filter_map(|&t| self.catalog.model_for(class, t, None).map(|m| (t, m)))
            .collect()
    }

    fn fits(&self, m: &CatalogModel, res: &ResourceSnapshot) -> Result<(), String> {
        if m.loaded || res.ram_available_bytes == 0 {
            return Ok(());
        }
        let usable = (res.ram_available_bytes + self.catalog.reclaimable_bytes(&m.id))
            .saturating_sub(self.settings.min_free_ram_bytes);
        if m.ram_bytes > usable {
            return Err(format!(
                "`{}` needs ~{} MiB, ~{} MiB usable ({} MiB available, {} MiB reserved)",
                m.id,
                m.ram_bytes / MIB,
                usable / MIB,
                res.ram_available_bytes / MIB,
                self.settings.min_free_ram_bytes / MIB
            ));
        }
        Ok(())
    }

    fn latency_ok(&self, class: TaskClass, option: PlanOption, budget: &Budget) -> Result<(), String> {
        match self.table.get(class, option).and_then(|e| e.latency_ms_p95) {
            Some(p95) if p95 as u64 > budget.max_latency_ms => Err(format!(
                "{} p95 latency {:.0} ms (measured) exceeds the {} ms budget",
                option.as_string(),
                p95,
                budget.max_latency_ms
            )),
            _ => Ok(()),
        }
    }

    /// Pick the start tier for `kind` (mode rule + table), then walk down until the model fits.
    /// `no_table`: why the measured table must not pick the Standard tier (then the largest
    /// allowed tier, like an unmeasured class). `gate` receives the confidence gate when the
    /// pick is a cascade.
    #[allow(clippy::too_many_arguments)]
    fn choose(
        &self,
        class: TaskClass,
        kind: Kind,
        req: &NormalizedRequest,
        res: &ResourceSnapshot,
        no_table: Option<&str>,
        reasons: &mut Vec<String>,
        gate: &mut Option<f32>,
    ) -> NanoResult<(CatalogModel, bool)> {
        let budget = &req.budget;
        if let Some(pin) = &req.request.model {
            let m = self.catalog.model_for(class, budget.max_tier, Some(pin)).ok_or_else(|| {
                match self.catalog.blocked().into_iter().find(|(id, _)| id == pin) {
                    Some((_, why)) => NanoError::PermissionDenied(why),
                    None => NanoError::NotFound { kind: "model", id: pin.to_string() },
                }
            })?;
            if m.tier > budget.max_tier {
                return Err(NanoError::InvalidInput(format!(
                    "pinned model `{}` is tier {}, above the {} mode limit ({})",
                    m.id,
                    tier_str(m.tier),
                    budget.mode.as_str(),
                    tier_str(budget.max_tier)
                )));
            }
            self.fits(&m, res).map_err(NanoError::ResourceExhausted)?;
            reasons.push(format!("pinned model `{}` (tier {})", m.id, tier_str(m.tier)));
            return Ok((m, false));
        }
        let ladder = self.ladder(class, budget);
        if ladder.is_empty() {
            let blocked = self.catalog.blocked();
            if !blocked.is_empty() {
                let why: Vec<String> = blocked.into_iter().map(|(_, why)| why).collect();
                return Err(NanoError::PermissionDenied(format!(
                    "no installed model can answer until its license is accepted: {}",
                    why.join("; ")
                )));
            }
            return Err(NanoError::NotFound {
                kind: "installed model",
                id: format!("any tier ≤ {} ({} mode)", tier_str(budget.max_tier), budget.mode.as_str()),
            });
        }
        let start = match budget.mode {
            Mode::Fast => {
                reasons.push(format!("Fast mode: smallest installed tier ({})", tier_str(ladder[0].0)));
                0
            }
            Mode::Deep => {
                let i = ladder.len() - 1;
                reasons.push(format!("Deep mode: largest allowed tier ({})", tier_str(ladder[i].0)));
                i
            }
            Mode::Standard if no_table.is_some() => {
                let i = ladder.len() - 1;
                let why = no_table.unwrap_or_default();
                reasons.push(format!("Standard mode: {why}; largest allowed tier ({})", tier_str(ladder[i].0)));
                i
            }
            Mode::Standard => {
                let measured: Vec<(usize, f32, String)> = ladder
                    .iter()
                    .enumerate()
                    .filter_map(|(i, (t, _))| {
                        self.table.get(class, kind.option(*t)).map(|e| (i, e.quality, e.source.clone()))
                    })
                    .collect();
                if !measured.is_empty() && measured.len() == ladder.len() {
                    // The table measures short answers. Only a short answer the user asked
                    // for trades the tolerance for a cheaper option; an open answer (an
                    // explanation, a letter, a plain question) keeps the best measured tier.
                    let short = answer_style(&req.text) == AnswerStyle::Short;
                    let tol = if short { self.settings.tier_tolerance } else { 0.0 };
                    let mut cands: Vec<Candidate> = measured
                        .iter()
                        .map(|(i, q, src)| Candidate {
                            idx: *i,
                            option: kind.option(ladder[*i].0),
                            quality: *q,
                            cost: self.table.get(class, kind.option(ladder[*i].0)).and_then(|e| e.cpu_s_per_task),
                            gate: None,
                            source: src.clone(),
                        })
                        .collect();
                    // A cascade starts below the top tier and escalates on low confidence:
                    // only for short answers, with an escalation left, when both models can
                    // stay loaded (swapping models per request costs more than it saves).
                    if kind == Kind::Neural && short && budget.max_escalations > 0 && self.settings.cascade {
                        for (i, (t, _)) in ladder.iter().enumerate().take(ladder.len() - 1) {
                            if let Some(e) = self.table.get(class, PlanOption::Cascade(*t)) {
                                cands.push(Candidate {
                                    idx: i,
                                    option: PlanOption::Cascade(*t),
                                    quality: e.quality,
                                    cost: e.cpu_s_per_task,
                                    gate: e.gate_min_prob,
                                    source: e.source.clone(),
                                });
                            }
                        }
                    }
                    // Cheapest first: by measured CPU when every option has it, otherwise by
                    // tier (a cascade after the plain answer of its start tier).
                    if cands.iter().all(|c| c.cost.is_some()) {
                        cands.sort_by(|a, b| a.cost.partial_cmp(&b.cost).unwrap_or(std::cmp::Ordering::Equal));
                    } else {
                        cands.sort_by_key(|c| (c.idx, c.gate.is_some()));
                    }
                    let best_q = cands.iter().map(|c| c.quality).fold(f32::MIN, f32::max);
                    let pick = cands.iter().find(|c| c.quality >= best_q - tol).unwrap_or(&cands[0]).clone();
                    let summary: Vec<String> = cands
                        .iter()
                        .map(|c| {
                            let cost = c.cost.map(|x| format!(" {x:.2} CPU-s")).unwrap_or_default();
                            format!("{} {:.0}%{cost}", c.option.as_string(), c.quality * 100.0)
                        })
                        .collect();
                    reasons.push(format!(
                        "Standard mode: cheapest option within {:.0} p.p. of the best measured quality for {class}: \
                         {} (table: {}; source {})",
                        tol * 100.0,
                        pick.option.as_string(),
                        summary.join(", "),
                        pick.source
                    ));
                    if let Some(g) = pick.gate {
                        reasons.push(format!(
                            "cascade: the answer of tier {} is kept when its least likely token has p ≥ {g:.2}, \
                             otherwise the next tier answers",
                            tier_str(ladder[pick.idx].0)
                        ));
                    }
                    *gate = pick.gate;
                    pick.idx
                } else {
                    let i = ladder.len() - 1;
                    reasons.push(format!(
                        "Standard mode: {class} is not measured for every tier; largest allowed tier ({})",
                        tier_str(ladder[i].0)
                    ));
                    i
                }
            }
        };
        let mut degraded = false;
        for i in (0..=start).rev() {
            let (t, m) = &ladder[i];
            let fit = self.fits(m, res).and_then(|_| self.latency_ok(class, kind.option(*t), budget));
            match fit {
                Ok(()) => {
                    if degraded {
                        reasons.push(format!("downgraded to tier {} (`{}`)", tier_str(*t), m.id));
                        // The start tier changed: the measured gate does not apply.
                        *gate = None;
                    }
                    return Ok((m.clone(), degraded));
                }
                Err(why) => {
                    reasons.push(format!("tier {} does not fit: {why}", tier_str(*t)));
                    degraded = true;
                }
            }
        }
        Err(NanoError::ResourceExhausted(format!(
            "no installed model for {class} fits the available resources ({})",
            reasons.last().cloned().unwrap_or_default()
        )))
    }

    /// A neural step of `kind`. The output cap: formalize → a small cap; a short answer the
    /// user asked for → 2 × the measured p99 of the class (at least 64); otherwise the full
    /// output budget of the mode. Thinking (Deep) adds its own budget on top.
    fn neural_step(
        &self,
        class: TaskClass,
        kind: Kind,
        m: &CatalogModel,
        req: &NormalizedRequest,
        reasons: &mut Vec<String>,
    ) -> Step {
        let budget = &req.budget;
        let option = kind.option(m.tier);
        let measured = self.table.get(class, option).and_then(|e| e.completion_tokens_p99);
        let thinking = budget.thinking && kind != Kind::Formalize;
        // The request fixes the answer format: constrain the output to it (a direct
        // extraction answer only; thinking text would not fit a JSON grammar).
        let json_schema = if kind == Kind::Neural && !thinking && class == TaskClass::ExtractStructured {
            requested_json_schema(&req.text)
        } else {
            None
        };
        let base = match kind {
            // The grammar ends the answer at the closing brace; a cap measured on requests with
            // a few keys would cut a longer key list.
            Kind::Neural if json_schema.is_some() => {
                reasons.push(format!(
                    "max_tokens {}: full {} output budget, the JSON grammar ends the answer",
                    budget.max_output_tokens,
                    budget.mode.as_str()
                ));
                budget.max_output_tokens
            }
            Kind::Formalize => {
                let cap = FORMALIZE_MAX_TOKENS.min(budget.max_output_tokens);
                measured.map_or(cap, |p| p.saturating_mul(2).max(MIN_SHORT_TOKENS).min(cap))
            }
            Kind::Neural | Kind::Rag => {
                let style = answer_style(&req.text);
                match measured.filter(|_| style == AnswerStyle::Short) {
                    Some(p) => {
                        let n = p.saturating_mul(2).max(MIN_SHORT_TOKENS).min(budget.max_output_tokens);
                        reasons.push(format!(
                            "max_tokens {n}: the user asked for a short answer; 2 × measured p99 of {} ({p} tokens)",
                            option.as_string()
                        ));
                        n
                    }
                    None => {
                        reasons.push(format!(
                            "max_tokens {}: full {} output budget (answer style: {})",
                            budget.max_output_tokens,
                            budget.mode.as_str(),
                            style.as_str()
                        ));
                        budget.max_output_tokens
                    }
                }
            }
        };
        let max_tokens = if thinking { base + budget.thinking_budget_tokens } else { base };
        if json_schema.is_some() {
            reasons.push("constrained output: the JSON keys the request asks for (json_schema)".into());
        }
        Step {
            kind: StepKind::Neural {
                tier: m.tier,
                model: Some(m.id.clone()),
                max_tokens,
                context_tokens: budget.max_context_tokens,
                thinking,
                formalize: kind == Kind::Formalize,
                compose: false,
                json_schema,
                logprobs: false,
            },
            timeout_ms: budget.max_latency_ms,
        }
    }

    /// The final step of a compose plan: `m` writes the answer around the exact values of
    /// the earlier algorithmic step, with the full output budget.
    fn compose_step(
        &self,
        class: TaskClass,
        m: &CatalogModel,
        req: &NormalizedRequest,
        reasons: &mut Vec<String>,
    ) -> Step {
        let mut step = self.neural_step(class, Kind::Neural, m, req, reasons);
        if let StepKind::Neural { compose, .. } = &mut step.kind {
            *compose = true;
        }
        step
    }

    fn algorithmic_step(handler: &str, budget: &Budget) -> Step {
        Step {
            kind: StepKind::Algorithmic { handler: handler.to_string() },
            timeout_ms: ALGO_TIMEOUT_MS.min(budget.max_latency_ms),
        }
    }

    /// Calculator as a tool: should a model write the answer around the exact value(s) the
    /// Algorithmic Engine computes for `class`? Yes when the user asked for an explanation,
    /// steps, a format or several answers (`AnswerStyle::Prose`), except when:
    /// - the class is not a computed value (`json_ops`, `text_transform`, `regex_extract`):
    ///   the exact result is the requested artifact, and "в формате ..." there describes it;
    /// - the request ends with a value-format instruction the Algorithmic Engine itself
    ///   honours ("Ответь в формате ГГГГ-ММ-ДД.", "Answer with a number only.");
    /// - the route was forced (debugging, evaluations) or neural steps are not allowed.
    fn wants_compose(&self, class: TaskClass, req: &NormalizedRequest, reasons: &mut Vec<String>) -> bool {
        if answer_style(&req.text) != AnswerStyle::Prose {
            return false;
        }
        let skip = if !is_numeric(class) {
            Some(format!("{class} is an extraction/transformation, its exact result is the requested artifact"))
        } else if let (_, Some(instr)) = split_instruction(&req.text) {
            Some(format!("the request ends with a value-format instruction ({instr:?})"))
        } else if req.request.force_route.is_some() {
            Some("the route was forced by the request".to_string())
        } else if !req.budget.allow_neural {
            Some("the budget forbids neural steps (allow_neural = false)".to_string())
        } else {
            None
        };
        match skip {
            Some(why) => {
                reasons.push(format!("no compose step: {why}; the exact value is the answer"));
                false
            }
            None => {
                reasons.push(COMPOSE_REASON.to_string());
                true
            }
        }
    }

    /// `[algorithmic, compose]`: the exact value(s), then `m` writes the answer.
    #[allow(clippy::too_many_arguments)]
    fn algorithmic_compose_plan(
        &self,
        class: TaskClass,
        algo: Step,
        m: &CatalogModel,
        degraded: bool,
        req: &NormalizedRequest,
        mut reasons: Vec<String>,
        max_escalations: u8,
    ) -> ExecutionPlan {
        reasons.push(compose_attempt(m.tier));
        let compose = self.compose_step(class, m, req, &mut reasons);
        ExecutionPlan {
            route: RouteKind::Hybrid,
            steps: vec![algo, compose],
            validators: compose_validators(),
            max_escalations,
            degraded,
            reasons,
        }
    }

    fn retrieval_step(&self, req: &NormalizedRequest, reasons: &mut Vec<String>) -> Step {
        let b = &req.budget;
        let rerank = b.rerank && self.settings.availability.rerank;
        if b.rerank && !rerank {
            reasons.push("rerank requested by the mode, but no reranker is available".into());
        }
        Step {
            kind: StepKind::Retrieval { k: b.retrieval_k, rerank, collections: req.request.collections.clone() },
            timeout_ms: RETRIEVAL_TIMEOUT_MS.min(b.max_latency_ms),
        }
    }

    /// Build a model-based plan of `kind`. A program-aided plan gets a compose step when the
    /// user asked for more than the bare value ([`Self::wants_compose`]).
    #[allow(clippy::too_many_arguments)]
    fn model_plan(
        &self,
        class: TaskClass,
        kind: Kind,
        req: &NormalizedRequest,
        res: &ResourceSnapshot,
        mut reasons: Vec<String>,
        max_escalations: u8,
        no_table: Option<&str>,
    ) -> NanoResult<ExecutionPlan> {
        if !req.budget.allow_neural {
            return Err(NanoError::not_applicable(
                "this request needs a generative model, but the budget forbids neural steps (allow_neural = false)",
            ));
        }
        let mut gate = None;
        let (m, degraded) = self.choose(class, kind, req, res, no_table, &mut reasons, &mut gate)?;
        let option = kind.option(m.tier);
        reasons.push(format!("{ATTEMPT_MARK}{}", option.as_string()));
        let mut neural = self.neural_step(class, kind, &m, req, &mut reasons);
        let gate = gate.filter(|_| max_escalations > 0);
        if gate.is_some()
            && let StepKind::Neural { logprobs, .. } = &mut neural.kind
        {
            *logprobs = true;
        }
        let (route, mut steps) = match kind {
            Kind::Neural => (RouteKind::Neural, vec![neural]),
            Kind::Formalize => {
                let n = req.budget.self_consistency;
                if n > 1 {
                    reasons.push(format!("self-consistency: {n} program-aided samples, majority vote"));
                }
                (RouteKind::Hybrid, vec![neural, Self::algorithmic_step("arith", &req.budget)])
            }
            Kind::Rag => (RouteKind::Hybrid, vec![self.retrieval_step(req, &mut reasons), neural]),
        };
        let final_route = if kind == Kind::Formalize { RouteKind::Algorithmic } else { RouteKind::Neural };
        let mut validators = validators_for(class, final_route);
        if kind == Kind::Formalize && self.wants_compose(class, req, &mut reasons) {
            // The formalize model is already chosen (and loaded) for this request: it writes
            // the answer too, instead of swapping models on a CPU box.
            reasons.push(format!("compose: `{}` writes the answer around the computed value", m.id));
            steps.push(self.compose_step(class, &m, req, &mut reasons));
            validators = compose_validators();
        }
        if let Some(g) = gate {
            validators.push(confidence_validator(g));
        }
        let constrained = steps.iter().any(|s| matches!(&s.kind, StepKind::Neural { json_schema: Some(_), .. }));
        if constrained && max_escalations > 0 {
            validators.push(V_COPIED.into());
        }
        Ok(ExecutionPlan { route, steps, validators, max_escalations, degraded, reasons })
    }

    /// Program-aided or direct for a numeric class at the tier the mode would pick.
    fn numeric_kind(
        &self,
        class: TaskClass,
        default: Kind,
        req: &NormalizedRequest,
        reasons: &mut Vec<String>,
    ) -> Kind {
        let kind = self.table_numeric_kind(class, default, req, reasons);
        if kind == Kind::Formalize
            && let Some(n) = several_questions(req)
        {
            reasons.push(format!(
                "{class}: {n} numbered questions; one program-aided expression answers only one, so the model \
                 answers directly with the full output budget"
            ));
            return Kind::Neural;
        }
        kind
    }

    fn table_numeric_kind(
        &self,
        class: TaskClass,
        default: Kind,
        req: &NormalizedRequest,
        reasons: &mut Vec<String>,
    ) -> Kind {
        let tiers: Vec<NeuralTier> = self.ladder(class, &req.budget).into_iter().map(|(t, _)| t).collect();
        // Compare at the tier the mode would start with (largest for Standard/Deep, smallest for Fast).
        let tier = match req.budget.mode {
            Mode::Fast => tiers.first().copied(),
            _ => tiers.last().copied(),
        };
        let Some(t) = tier else { return default };
        match (self.table.get(class, PlanOption::Formalize(t)), self.table.get(class, PlanOption::Neural(t))) {
            (Some(f), Some(n)) => {
                let kind = if f.quality >= n.quality { Kind::Formalize } else { Kind::Neural };
                reasons.push(format!(
                    "{class} at tier {}: program-aided {:.0}% vs direct {:.0}% (table) → {}",
                    tier_str(t),
                    f.quality * 100.0,
                    n.quality * 100.0,
                    if kind == Kind::Formalize { "program-aided" } else { "direct" }
                ));
                kind
            }
            _ => {
                if default == Kind::Formalize {
                    reasons.push(format!(
                        "{class}: program-aided vs direct not measured at tier {}; architectural default HYBRID (ARCHITECTURE §5)",
                        tier_str(t)
                    ));
                }
                default
            }
        }
    }

    /// Escalation of `[algorithmic, compose]`: the next tier up writes the answer around the
    /// same exact values. A pinned model is never replaced.
    #[allow(clippy::too_many_arguments)]
    fn escalate_compose_writer(
        &self,
        failed: &ExecutionPlan,
        class: TaskClass,
        tier: NeuralTier,
        req: &NormalizedRequest,
        res: &ResourceSnapshot,
        carried: Vec<String>,
        left: u8,
    ) -> Option<ExecutionPlan> {
        if req.request.model.is_some() {
            return None;
        }
        let algo = failed.steps.iter().find(|s| matches!(s.kind, StepKind::Algorithmic { .. }))?.clone();
        let (t, m) = self.ladder(class, &req.budget).into_iter().find(|(t, m)| {
            *t > tier && !failed.reasons.iter().any(|r| r == &compose_attempt(*t)) && self.fits(m, res).is_ok()
        })?;
        let mut reasons = carried;
        reasons.push(format!(
            "compose: tier {} → {} for the writer; the exact values are kept",
            tier_str(tier),
            tier_str(t)
        ));
        Some(self.algorithmic_compose_plan(class, algo, &m, false, req, reasons, left))
    }
}

impl Planner for AdaptivePlanner {
    fn plan(&self, d: &RouteDecision, req: &NormalizedRequest, res: &ResourceSnapshot) -> NanoResult<ExecutionPlan> {
        let class = d.class;
        let budget = &req.budget;
        let mut reasons = vec![format!("{CLASS_MARK}{class}"), format!("mode: {}", budget.mode.as_str())];
        let avail = &self.settings.availability;
        let replanned = d.decided_by.starts_with(REPLAN_PREFIX);
        // Images: the model answers directly from the conversation it was sent. A
        // program-aided or RAG plan rewrites the prompt as text and would drop the picture.
        let direct_only = replanned || req.request.has_images();
        let no_table = table_does_not_apply(d, req);
        let no_table = no_table.as_deref();
        if replanned {
            reasons.push(format!("re-planned after NotApplicable ({})", &d.decided_by[REPLAN_PREFIX.len()..]));
        }
        if req.request.has_images() {
            reasons.push("images: direct answer by a vision model (no program-aided or RAG rewrite)".into());
        }
        match d.route {
            RouteKind::Cache => Err(NanoError::InvalidInput("CACHE is not a plannable route".into())),
            RouteKind::Algorithmic => {
                let handler = algorithmic_handler(d).to_string();
                reasons.push(format!("{ATTEMPT_MARK}algorithmic ({handler})"));
                if let Some(e) = self.table.get(class, PlanOption::Algorithmic) {
                    reasons.push(format!(
                        "algorithmic {class}: {:.0}% correct, {:.0}% answered (n={}, {})",
                        e.quality * 100.0,
                        e.coverage.unwrap_or(f32::NAN) * 100.0,
                        e.n,
                        e.source
                    ));
                }
                let algo = Self::algorithmic_step(&handler, budget);
                if self.wants_compose(class, req, &mut reasons) {
                    let mut writer = Vec::new();
                    match self.choose(class, Kind::Neural, req, res, no_table, &mut writer, &mut None) {
                        Ok((m, degraded)) => {
                            reasons.extend(writer);
                            return Ok(self.algorithmic_compose_plan(
                                class,
                                algo,
                                &m,
                                degraded,
                                req,
                                reasons,
                                budget.max_escalations,
                            ));
                        }
                        Err(e) => reasons.push(format!("compose skipped, the exact value is returned as is: {e}")),
                    }
                }
                Ok(ExecutionPlan {
                    route: RouteKind::Algorithmic,
                    steps: vec![algo],
                    validators: Vec::new(),
                    max_escalations: budget.max_escalations,
                    degraded: false,
                    reasons,
                })
            }
            RouteKind::Specialist => {
                if avail.specialists.contains(class.as_str()) {
                    reasons.push(format!("{ATTEMPT_MARK}specialist"));
                    Ok(ExecutionPlan {
                        route: RouteKind::Specialist,
                        steps: vec![Step {
                            kind: StepKind::Specialist { name: class.as_str().into() },
                            timeout_ms: ALGO_TIMEOUT_MS.min(budget.max_latency_ms),
                        }],
                        validators: vec![V_FORMAT.into()],
                        max_escalations: budget.max_escalations,
                        degraded: false,
                        reasons,
                    })
                } else {
                    reasons.push(format!("no `{class}` specialist: direct neural"));
                    self.model_plan(class, Kind::Neural, req, res, reasons, budget.max_escalations, no_table)
                }
            }
            RouteKind::Retrieval => {
                if !avail.retrieval {
                    return Err(NanoError::Unsupported(
                        "no knowledge engine is configured: RETRIEVAL cannot run".into(),
                    ));
                }
                reasons.push(format!("{ATTEMPT_MARK}retrieval"));
                let step = self.retrieval_step(req, &mut reasons);
                Ok(ExecutionPlan {
                    route: RouteKind::Retrieval,
                    steps: vec![step],
                    validators: Vec::new(),
                    max_escalations: budget.max_escalations,
                    degraded: false,
                    reasons,
                })
            }
            RouteKind::Neural => {
                let kind = if is_numeric(class) && !direct_only {
                    self.numeric_kind(class, Kind::Neural, req, &mut reasons)
                } else {
                    Kind::Neural
                };
                self.model_plan(class, kind, req, res, reasons, budget.max_escalations, no_table)
            }
            RouteKind::Hybrid => {
                let kind = if is_numeric(class) {
                    if direct_only {
                        Kind::Neural
                    } else {
                        self.numeric_kind(class, Kind::Formalize, req, &mut reasons)
                    }
                } else if avail.retrieval {
                    Kind::Rag
                } else {
                    reasons.push("HYBRID without a knowledge engine: direct neural".into());
                    Kind::Neural
                };
                self.model_plan(class, kind, req, res, reasons, budget.max_escalations, no_table)
            }
        }
    }

    fn escalate(
        &self,
        failed: &ExecutionPlan,
        reason: &str,
        req: &NormalizedRequest,
        res: &ResourceSnapshot,
    ) -> Option<ExecutionPlan> {
        if failed.max_escalations == 0 {
            return None;
        }
        let class = class_of(failed)?;
        let left = failed.max_escalations - 1;
        let neural_steps = || {
            failed.steps.iter().filter_map(|s| match &s.kind {
                StepKind::Neural { tier, formalize, compose, .. } => Some((*tier, *formalize, *compose)),
                _ => None,
            })
        };
        // The method is set by the formalize step when there is one (a compose step may follow it).
        let neural = neural_steps().find(|(_, f, _)| *f).or_else(|| neural_steps().next_back());
        let composed = neural_steps().any(|(_, _, c)| c);
        let has_retrieval = failed.steps.iter().any(|s| matches!(s.kind, StepKind::Retrieval { .. }));
        let carried: Vec<String> = failed
            .reasons
            .iter()
            .filter(|r| r.starts_with(CLASS_MARK) || r.starts_with(ATTEMPT_MARK) || r.starts_with("mode: "))
            .cloned()
            .chain(std::iter::once(format!("escalated after validation failure: {reason}")))
            .collect();
        let Some((tier, formalize, _)) = neural else {
            // A specialist that failed validation hands over to a model; exact routes do not escalate.
            return (failed.route == RouteKind::Specialist)
                .then(|| self.model_plan(class, Kind::Neural, req, res, carried, left, None).ok())
                .flatten();
        };
        if composed && !formalize {
            return self.escalate_compose_writer(failed, class, tier, req, res, carried, left);
        }
        let kind = if formalize {
            Kind::Formalize
        } else if has_retrieval {
            Kind::Rag
        } else {
            Kind::Neural
        };
        // 1. Next tier up with the same method (a pinned model is never replaced).
        let ladder = if req.request.model.is_some() { Vec::new() } else { self.ladder(class, &req.budget) };
        for (t, m) in ladder {
            if t <= tier || tried(failed, kind.option(t)) || self.fits(&m, res).is_err() {
                continue;
            }
            let mut reasons = carried.clone();
            reasons.push(format!("tier {} → {}", tier_str(tier), tier_str(t)));
            let mut sub = req.clone();
            sub.request.model = Some(m.id.clone());
            sub.budget.max_tier = t;
            return self.model_plan(class, kind, &sub, res, reasons, left, None).ok().map(|mut p| {
                // The pinned-model reason is an implementation detail of the escalation.
                p.reasons.retain(|r| !r.starts_with("pinned model"));
                p
            });
        }
        // 2. Method switch at the same tier (program-aided ↔ direct). Not for a compose plan:
        // its values are exact, a direct answer would drop them over a writing problem. Not
        // to program-aided for several questions: one expression answers only one.
        if composed {
            return None;
        }
        let switch = match kind {
            Kind::Formalize => Some(Kind::Neural),
            Kind::Neural if is_numeric(class) && several_questions(req).is_none() => Some(Kind::Formalize),
            _ => None,
        }?;
        if tried(failed, switch.option(tier)) {
            return None;
        }
        let m = self.catalog.model_for(class, tier, req.request.model.as_ref())?;
        let mut reasons = carried;
        reasons.push(format!(
            "method switch at tier {}: {} → {}",
            tier_str(tier),
            if kind == Kind::Formalize { "program-aided" } else { "direct" },
            if switch == Kind::Formalize { "program-aided" } else { "direct" }
        ));
        let mut sub = req.clone();
        sub.request.model = Some(m.id.clone());
        sub.budget.max_tier = tier;
        self.model_plan(class, switch, &sub, res, reasons, left, None).ok().map(|mut p| {
            p.reasons.retain(|r| !r.starts_with("pinned model"));
            p
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::catalog::StaticCatalog;
    use super::*;
    use nano_core::normalize::normalize;
    use nano_core::{HardwareProfile, ModelId, Request};

    const PERCENT_STEPS: &str = "Посчитай 15% от 3200 и прибавь к результату 120. Покажи вычисления.";
    const PETYA: &str =
        "У Пети было 5 яблок. Он отдал 2 Маше, а потом купил ещё 4. Сколько яблок у Пети? Объясни по шагам.";
    const APPLES: &str = "Реши задачу:\n\nУ тебя есть 3 коробки. В первой 12 яблок, во второй в 2 раза больше.\n\n\
                          1. Сколько яблок всего?\n2. Если отдать 7 яблок, сколько останется?\n\
                          3. Объясни решение кратко, по шагам.\n\nОтвет дай строго в формате:\nВсего: ...";

    fn catalog(loaded: bool) -> Arc<StaticCatalog> {
        Arc::new(StaticCatalog {
            models: vec![
                CatalogModel { id: ModelId::new("small"), tier: NeuralTier::Small, ram_bytes: 700 * MIB, loaded },
                CatalogModel {
                    id: ModelId::new("std"),
                    tier: NeuralTier::Standard,
                    ram_bytes: 1500 * MIB,
                    loaded: false,
                },
                CatalogModel { id: ModelId::new("deep"), tier: NeuralTier::Deep, ram_bytes: 3000 * MIB, loaded: false },
            ],
            by_class: vec![],
        })
    }

    fn table() -> Arc<QualityCostTable> {
        Arc::new(
            QualityCostTable::from_json(
                r#"{"version":1,"sources":[{"id":"t","kind":"test"}],"entries":[
                {"class":"classify","option":"neural:small","n":25,"quality":0.88,"completion_tokens_p99":10,"source":"t"},
                {"class":"classify","option":"neural:standard","n":25,"quality":1.0,"source":"t"},
                {"class":"math_word","option":"neural:small","n":25,"quality":0.36,"source":"t"},
                {"class":"math_word","option":"neural:standard","n":25,"quality":0.28,"source":"t"},
                {"class":"chat_simple","option":"neural:standard","n":25,"quality":0.96,"completion_tokens_p99":25,"source":"t"}
            ]}"#,
            )
            .unwrap(),
        )
    }

    fn planner() -> AdaptivePlanner {
        AdaptivePlanner::new(table(), catalog(false), PlannerSettings::default())
    }

    fn req(text: &str, mode: Mode, hw: HardwareProfile) -> NormalizedRequest {
        let mut r = Request::prompt(text);
        r.mode = mode;
        normalize(r, &hw.limits())
    }

    fn decision(class: TaskClass, route: RouteKind) -> RouteDecision {
        RouteDecision {
            class,
            confidence: 0.9,
            complexity: 0.1,
            route,
            decided_by: "classifier".into(),
            reasons: vec![],
            alternatives: vec![],
        }
    }

    fn detector(class: TaskClass, handler: &str) -> RouteDecision {
        RouteDecision { decided_by: format!("detector:{handler}"), ..decision(class, RouteKind::Algorithmic) }
    }

    fn snap(avail_mb: u64) -> ResourceSnapshot {
        ResourceSnapshot { ram_available_bytes: avail_mb * MIB, ..Default::default() }
    }

    fn tier_of(p: &ExecutionPlan) -> NeuralTier {
        p.steps
            .iter()
            .find_map(|s| match &s.kind {
                StepKind::Neural { tier, .. } => Some(*tier),
                _ => None,
            })
            .unwrap()
    }

    fn max_tokens(s: &Step) -> u32 {
        match s.kind {
            StepKind::Neural { max_tokens, .. } => max_tokens,
            _ => panic!("not a neural step: {s:?}"),
        }
    }

    /// `(formalize, compose)` flags of every neural step, `None` for other steps.
    fn shape(p: &ExecutionPlan) -> Vec<Option<(bool, bool)>> {
        p.steps
            .iter()
            .map(|s| match s.kind {
                StepKind::Neural { formalize, compose, .. } => Some((formalize, compose)),
                _ => None,
            })
            .collect()
    }

    fn model_of(s: &Step) -> Option<ModelId> {
        match &s.kind {
            StepKind::Neural { model, .. } => model.clone(),
            _ => None,
        }
    }

    /// A catalog whose only model waits for license acceptance.
    #[derive(Debug)]
    struct LicenseBlocked;

    impl ModelCatalog for LicenseBlocked {
        fn model_for(&self, _: TaskClass, _: NeuralTier, _: Option<&ModelId>) -> Option<CatalogModel> {
            None
        }
        fn reclaimable_bytes(&self, _: &ModelId) -> u64 {
            0
        }
        fn blocked(&self) -> Vec<(ModelId, String)> {
            vec![(ModelId::new("m"), "model `m` is under `unknown`, which requires explicit acceptance".into())]
        }
    }

    /// Nothing routable only because of a license: the error says so (permission denied
    /// with the model and the fix), for automatic and pinned choices; "not found" stays for
    /// models that really are missing.
    #[test]
    fn license_blocked_models_are_named_instead_of_not_found() {
        let p = AdaptivePlanner::new(table(), Arc::new(LicenseBlocked), PlannerSettings::default());
        let d = decision(TaskClass::ChatSimple, RouteKind::Neural);
        let e = p.plan(&d, &req("x", Mode::Standard, HardwareProfile::D), &snap(8000)).unwrap_err();
        assert_eq!(e.code(), "permission_denied", "{e}");
        assert!(e.to_string().contains("model `m`") && e.to_string().contains("license"), "{e}");
        let mut pinned = req("x", Mode::Standard, HardwareProfile::D);
        pinned.request.model = Some(ModelId::new("m"));
        let e = p.plan(&d, &pinned, &snap(8000)).unwrap_err();
        assert_eq!(e.code(), "permission_denied", "{e}");
        pinned.request.model = Some(ModelId::new("other"));
        let e = p.plan(&d, &pinned, &snap(8000)).unwrap_err();
        assert_eq!(e.code(), "not_found", "{e}");
        let e = planner_without_models().plan(&d, &req("x", Mode::Standard, HardwareProfile::D), &snap(8000));
        assert_eq!(e.unwrap_err().code(), "not_found");
    }

    fn planner_without_models() -> AdaptivePlanner {
        AdaptivePlanner::new(table(), Arc::new(StaticCatalog::default()), PlannerSettings::default())
    }

    #[test]
    fn modes_pick_tiers_from_budget_and_table() {
        let p = planner();
        let d = decision(TaskClass::Classify, RouteKind::Neural);
        let fast = p.plan(&d, &req("x", Mode::Fast, HardwareProfile::D), &snap(8000)).unwrap();
        assert_eq!(tier_of(&fast), NeuralTier::Small);
        assert_eq!(fast.max_escalations, 0);
        let std = p.plan(&d, &req("x", Mode::Standard, HardwareProfile::D), &snap(8000)).unwrap();
        assert_eq!(tier_of(&std), NeuralTier::Standard, "{:?}", std.reasons);
        let deep = p.plan(&d, &req("x", Mode::Deep, HardwareProfile::D), &snap(8000)).unwrap();
        assert_eq!(tier_of(&deep), NeuralTier::Deep);
        assert!(matches!(deep.steps[0].kind, StepKind::Neural { thinking: true, .. }));
        // Profile A caps every mode at the small tier.
        let a = p.plan(&d, &req("x", Mode::Deep, HardwareProfile::A), &snap(8000)).unwrap();
        assert_eq!(tier_of(&a), NeuralTier::Small);
        // Unmeasured class in Standard → largest allowed tier.
        let chat = p
            .plan(
                &decision(TaskClass::Code, RouteKind::Neural),
                &req("x", Mode::Standard, HardwareProfile::D),
                &snap(8000),
            )
            .unwrap();
        assert_eq!(tier_of(&chat), NeuralTier::Standard);
    }

    /// Standard mode takes the cheapest tier whose measured quality is within the tolerance
    /// of the best one; a larger gap keeps the better tier.
    #[test]
    fn standard_picks_the_cheapest_tier_within_the_tolerance() {
        let t = Arc::new(
            QualityCostTable::from_json(
                r#"{"version":1,"sources":[{"id":"t","kind":"test"}],"entries":[
                {"class":"translate","option":"neural:small","n":100,"quality":0.95,"source":"t"},
                {"class":"translate","option":"neural:standard","n":100,"quality":0.96,"source":"t"},
                {"class":"rewrite","option":"neural:small","n":100,"quality":0.90,"source":"t"},
                {"class":"rewrite","option":"neural:standard","n":100,"quality":0.96,"source":"t"}
            ]}"#,
            )
            .unwrap(),
        );
        let p = AdaptivePlanner::new(t.clone(), catalog(false), PlannerSettings::default());
        let r = req("Переведи на английский: «Кот спит». Ответь только переводом.", Mode::Standard, HardwareProfile::C);
        let close = p.plan(&decision(TaskClass::Translate, RouteKind::Neural), &r, &snap(8000)).unwrap();
        assert_eq!(tier_of(&close), NeuralTier::Small, "{:?}", close.reasons);
        assert!(close.reasons.iter().any(|x| x.contains("cheapest option within 2 p.p.")), "{:?}", close.reasons);
        let far = p.plan(&decision(TaskClass::Rewrite, RouteKind::Neural), &r, &snap(8000)).unwrap();
        assert_eq!(tier_of(&far), NeuralTier::Standard, "{:?}", far.reasons);
        // A zero tolerance keeps the best tier.
        let strict = AdaptivePlanner::new(
            t,
            catalog(false),
            PlannerSettings { tier_tolerance: 0.0, ..PlannerSettings::default() },
        );
        let best = strict.plan(&decision(TaskClass::Translate, RouteKind::Neural), &r, &snap(8000)).unwrap();
        assert_eq!(tier_of(&best), NeuralTier::Standard, "{:?}", best.reasons);
        // An open answer (no short-answer instruction) keeps the best measured tier: the
        // table measures short answers only.
        let open = req("Переведи на английский и объясни выбор слов: «Кот спит».", Mode::Standard, HardwareProfile::C);
        let plan = p.plan(&decision(TaskClass::Translate, RouteKind::Neural), &open, &snap(8000)).unwrap();
        assert_eq!(tier_of(&plan), NeuralTier::Standard, "{:?}", plan.reasons);
    }

    /// A measured cascade that is as good as the top tier and cheaper starts at the small
    /// tier with a confidence gate; the gate escalates to the next tier.
    #[test]
    fn cascade_starts_small_with_a_confidence_gate() {
        let t = Arc::new(
            QualityCostTable::from_json(
                r#"{"version":1,"sources":[{"id":"t","kind":"test"}],"entries":[
                {"class":"reasoning","option":"neural:small","n":100,"quality":0.40,"cpu_s_per_task":0.4,"source":"t"},
                {"class":"reasoning","option":"neural:standard","n":100,"quality":0.50,"cpu_s_per_task":1.0,"source":"t"},
                {"class":"reasoning","option":"cascade:small","n":100,"quality":0.50,"cpu_s_per_task":0.6,"gate_min_prob":0.7,"source":"t"}
            ]}"#,
            )
            .unwrap(),
        );
        let short = req("Кто выше всех? Ответь только именем.", Mode::Standard, HardwareProfile::C);
        let d = decision(TaskClass::Reasoning, RouteKind::Neural);
        let p = AdaptivePlanner::new(t.clone(), catalog(false), PlannerSettings::default());
        let plan = p.plan(&d, &short, &snap(8000)).unwrap();
        assert_eq!(tier_of(&plan), NeuralTier::Small, "{:?}", plan.reasons);
        assert!(matches!(plan.steps[0].kind, StepKind::Neural { logprobs: true, .. }));
        let gate = plan.validators.iter().find_map(|v| confidence_gate(v));
        assert_eq!(gate, Some(0.7), "{:?}", plan.validators);
        // Low confidence: the next tier answers, without a gate.
        let next = p.escalate(&plan, "min_token_prob>=0.700: low", &short, &snap(8000)).unwrap();
        assert_eq!(tier_of(&next), NeuralTier::Standard, "{:?}", next.reasons);
        assert!(next.validators.iter().all(|v| confidence_gate(v).is_none()));
        assert!(matches!(next.steps[0].kind, StepKind::Neural { logprobs: false, .. }));
        // No cascade for an open answer, or when two models cannot stay loaded.
        let open = req("Кто выше всех и почему?", Mode::Standard, HardwareProfile::C);
        assert_eq!(tier_of(&p.plan(&d, &open, &snap(8000)).unwrap()), NeuralTier::Standard);
        let one_model =
            AdaptivePlanner::new(t, catalog(false), PlannerSettings { cascade: false, ..PlannerSettings::default() });
        assert_eq!(tier_of(&one_model.plan(&d, &short, &snap(8000)).unwrap()), NeuralTier::Standard);
    }

    /// The shipped table (dev half A, TD-057): a JSON extraction the user asked for goes to
    /// the small tier (as good as standard, 2.3× cheaper); short answers of classes where the
    /// small model is measurably worse stay on standard.
    #[test]
    fn builtin_table_sends_extraction_to_the_small_tier() {
        let p = AdaptivePlanner::new(
            Arc::new(QualityCostTable::builtin().unwrap()),
            catalog(false),
            PlannerSettings::default(),
        );
        let extract = req(
            "Верни только JSON с ключами \"city\", \"temp\" (число). Текст: \"В Алматы +31.\"",
            Mode::Standard,
            HardwareProfile::C,
        );
        let plan = p.plan(&decision(TaskClass::ExtractStructured, RouteKind::Neural), &extract, &snap(8000)).unwrap();
        assert_eq!(tier_of(&plan), NeuralTier::Small, "{:?}", plan.reasons);
        for (class, text) in [
            (TaskClass::Translate, "Переведи на английский: «Где вокзал?» Ответь только переводом."),
            (TaskClass::Similarity, "Это одно и то же? Ответь «да» или «нет».\n1) Кот спит.\n2) Кошка дремлет."),
            (TaskClass::ChatSimple, "Столица Казахстана? Ответь одним словом."),
        ] {
            let plan = p.plan(
                &decision(class, RouteKind::Neural),
                &req(text, Mode::Standard, HardwareProfile::C),
                &snap(8000),
            );
            assert_eq!(tier_of(&plan.unwrap()), NeuralTier::Standard, "{class}");
        }
    }

    #[test]
    fn json_answers_skip_the_language_check() {
        let v = validators_for(TaskClass::ExtractStructured, RouteKind::Neural);
        assert!(v.contains(&V_JSON.to_string()) && !v.contains(&V_LANGUAGE.to_string()), "{v:?}");
        let v = validators_for(TaskClass::ChatSimple, RouteKind::Neural);
        assert!(v.contains(&V_LANGUAGE.to_string()), "{v:?}");
    }

    #[test]
    fn extraction_requests_constrain_the_json_keys() {
        let p = planner();
        let d = decision(TaskClass::ExtractStructured, RouteKind::Neural);
        let r = req(
            "Верни только JSON с ключами \"name\", \"age\" (число). Текст: \"Ане 30 лет.\"",
            Mode::Standard,
            HardwareProfile::C,
        );
        let plan = p.plan(&d, &r, &snap(8000)).unwrap();
        let StepKind::Neural { json_schema: Some(s), .. } = &plan.steps[0].kind else {
            panic!("no schema: {:?}", plan.steps)
        };
        assert_eq!(s["required"], serde_json::json!(["name", "age"]));
        assert_eq!(s["properties"]["age"]["type"], "number");
        assert_eq!(max_tokens(&plan.steps[0]), r.budget.max_output_tokens, "the grammar ends the answer");
        assert!(plan.validators.contains(&V_COPIED.to_string()), "{:?}", plan.validators);
        // Other classes and free-form requests are not constrained.
        let chat = p.plan(&decision(TaskClass::ChatSimple, RouteKind::Neural), &r, &snap(8000)).unwrap();
        assert!(matches!(chat.steps[0].kind, StepKind::Neural { json_schema: None, .. }));
    }

    #[test]
    fn output_cap_follows_the_answer_style() {
        let p = planner();
        let d = decision(TaskClass::Classify, RouteKind::Neural);
        // An explicit short answer keeps the measured cap (p99 10 → 2×, at least 64).
        let short = p
            .plan(&d, &req("Это спам? Ответь только да или нет.", Mode::Fast, HardwareProfile::D), &snap(8000))
            .unwrap();
        assert_eq!(max_tokens(&short.steps[0]), 64);
        assert!(short.reasons.iter().any(|r| r.starts_with("max_tokens 64: the user asked for a short answer")));
        // Anything else gets the mode's full output budget, measured class or not.
        for text in ["Это спам?", "Объясни, почему это письмо похоже на спам."]
        {
            let fast = p.plan(&d, &req(text, Mode::Fast, HardwareProfile::D), &snap(8000)).unwrap();
            assert_eq!(max_tokens(&fast.steps[0]), 512, "{text}");
            assert!(fast.reasons.iter().any(|r| r.starts_with("max_tokens 512: full fast output budget")), "{text}");
        }
        let chat = decision(TaskClass::ChatSimple, RouteKind::Neural);
        let std = p.plan(&chat, &req("Какая столица Австралии?", Mode::Standard, HardwareProfile::B), &snap(8000));
        assert_eq!(max_tokens(&std.unwrap().steps[0]), 1024);
        let std_short = p
            .plan(
                &chat,
                &req("Столица Австралии? Ответь одним словом.", Mode::Standard, HardwareProfile::B),
                &snap(8000),
            )
            .unwrap();
        assert_eq!(max_tokens(&std_short.steps[0]), 64, "chat_simple p99 25 → 2× = 50 → at least 64");
        // Deep adds the thinking budget on top of the answer budget.
        let deep = p.plan(&d, &req("Это спам?", Mode::Deep, HardwareProfile::D), &snap(8000)).unwrap();
        assert_eq!(max_tokens(&deep.steps[0]), 1536 + 1024);
        // A client override narrows (or raises) the budget the plan uses.
        let mut r = Request::prompt("Какая столица Австралии?");
        r.overrides.max_output_tokens = Some(2000);
        let raised = p.plan(&chat, &normalize(r, &HardwareProfile::B.limits()), &snap(8000)).unwrap();
        assert_eq!(max_tokens(&raised.steps[0]), 2000);
    }

    #[test]
    fn formalize_steps_keep_a_small_cap() {
        let p = planner();
        for mode in [Mode::Fast, Mode::Standard, Mode::Deep] {
            let plan = p
                .plan(
                    &decision(TaskClass::MathWord, RouteKind::Hybrid),
                    &req("Сколько яблок? Ответь только числом.", mode, HardwareProfile::D),
                    &snap(8000),
                )
                .unwrap();
            assert_eq!(shape(&plan), vec![Some((true, false)), None], "{mode:?}");
            // Unmeasured formalize: the expression cap, not the answer budget (no thinking).
            assert_eq!(max_tokens(&plan.steps[0]), FORMALIZE_MAX_TOKENS, "{mode:?}");
        }
    }

    #[test]
    fn math_word_is_program_aided_with_algorithmic_compute() {
        let p = planner();
        let plan = p
            .plan(
                &decision(TaskClass::MathWord, RouteKind::Hybrid),
                &req("x", Mode::Standard, HardwareProfile::D),
                &snap(8000),
            )
            .unwrap();
        assert_eq!(plan.route, RouteKind::Hybrid);
        assert!(matches!(plan.steps[0].kind, StepKind::Neural { formalize: true, .. }));
        assert!(matches!(&plan.steps[1].kind, StepKind::Algorithmic { handler } if handler == "arith"));
        // Measured direct small (36%) beats direct standard (28%) in Standard mode.
        let direct = p
            .plan(
                &decision(TaskClass::MathWord, RouteKind::Neural),
                &req("x", Mode::Standard, HardwareProfile::D),
                &snap(8000),
            )
            .unwrap();
        assert_eq!(tier_of(&direct), NeuralTier::Small, "{:?}", direct.reasons);
    }

    #[test]
    fn fallback_decisions_use_the_mode_tier_not_the_class_table() {
        let p = planner();
        let r = req("x", Mode::Standard, HardwareProfile::D);
        // The table prefers small for direct math_word, but the class itself is a guess.
        let mut d = decision(TaskClass::MathWord, RouteKind::Neural);
        d.decided_by = FALLBACK.into();
        let plan = p.plan(&d, &r, &snap(8000)).unwrap();
        assert_eq!(tier_of(&plan), NeuralTier::Standard, "{:?}", plan.reasons);
        assert!(plan.reasons.iter().any(|x| x.contains("classifier is unsure")), "{:?}", plan.reasons);
        // Still a fallback after the engine re-planned it (`decided_by` rewritten, reasons kept).
        let replanned = RouteDecision {
            decided_by: format!("{REPLAN_PREFIX}hybrid"),
            reasons: vec![format!("{UNSURE_REASON}: math_word p=0.30 < min_confidence 0.50")],
            ..d.clone()
        };
        assert_eq!(tier_of(&p.plan(&replanned, &r, &snap(8000)).unwrap()), NeuralTier::Standard);
        // Fast and Deep keep their mode tiers.
        assert_eq!(
            tier_of(&p.plan(&d, &req("x", Mode::Fast, HardwareProfile::D), &snap(8000)).unwrap()),
            NeuralTier::Small
        );
        // A confident classifier decision keeps the measured choice.
        let confident = decision(TaskClass::MathWord, RouteKind::Neural);
        assert_eq!(tier_of(&p.plan(&confident, &r, &snap(8000)).unwrap()), NeuralTier::Small);
    }

    #[test]
    fn prose_on_an_algorithmic_answer_adds_a_compose_step() {
        let p = planner();
        let d = decision(TaskClass::Arith, RouteKind::Algorithmic);
        let plan = p.plan(&d, &req(PERCENT_STEPS, Mode::Standard, HardwareProfile::B), &snap(8000)).unwrap();
        assert_eq!(plan.route, RouteKind::Hybrid);
        assert!(matches!(&plan.steps[0].kind, StepKind::Algorithmic { handler } if handler == "auto"));
        assert_eq!(shape(&plan), vec![None, Some((false, true))]);
        assert_eq!(max_tokens(&plan.steps[1]), 1024, "the full Standard output budget");
        assert_eq!(tier_of(&plan), NeuralTier::Standard, "chosen like a normal neural step of the class");
        assert_eq!(plan.validators, vec![V_FORMAT.to_string(), V_LANGUAGE.to_string()], "text validators only");
        assert!(plan.reasons.iter().any(|r| r == COMPOSE_REASON), "{:?}", plan.reasons);
        assert_eq!(plan.max_escalations, 1);
        // Deep: the writer thinks like any Deep neural step.
        let deep = p.plan(&d, &req(PERCENT_STEPS, Mode::Deep, HardwareProfile::D), &snap(8000)).unwrap();
        assert!(matches!(deep.steps[1].kind, StepKind::Neural { compose: true, thinking: true, max_tokens: 2560, .. }));
        // Short and default questions keep the bare exact value.
        for text in ["Сколько будет 2+2? Ответь только числом.", "Сколько будет 17% от 2450?"]
        {
            let bare = p.plan(
                &detector(TaskClass::Arith, "arith"),
                &req(text, Mode::Standard, HardwareProfile::B),
                &snap(8000),
            );
            let bare = bare.unwrap();
            assert_eq!(bare.route, RouteKind::Algorithmic, "{text}");
            assert_eq!(bare.steps.len(), 1, "{text}");
            assert!(bare.validators.is_empty(), "{text}");
        }
    }

    #[test]
    fn compose_is_skipped_where_the_bare_value_is_the_answer() {
        let p = planner();
        let r = |text: &str| req(text, Mode::Standard, HardwareProfile::B);
        let bare = |plan: &ExecutionPlan| plan.route == RouteKind::Algorithmic && plan.steps.len() == 1;
        // A trailing value-format instruction the Algorithmic Engine honours (Jafari Mix style).
        // A plain value format is not prose ...
        let plain = "Какая дата будет через 231 день после 2022-03-05? Ответь в формате ГГГГ-ММ-ДД.";
        assert_eq!(answer_style(plain), AnswerStyle::Default);
        let plan = p.plan(&detector(TaskClass::DateTime, "datetime"), &r(plain), &snap(8000)).unwrap();
        assert!(bare(&plan), "{:?}", plan.reasons);
        // ... and a prose request that still ends with a value format keeps the bare value.
        let date = "Какая дата будет через 231 день после 2022-03-05? Объясни. Ответь в формате ГГГГ-ММ-ДД.";
        assert_eq!(answer_style(date), AnswerStyle::Prose);
        let plan = p.plan(&detector(TaskClass::DateTime, "datetime"), &r(date), &snap(8000)).unwrap();
        assert!(bare(&plan), "{:?}", plan.reasons);
        assert!(plan.reasons.iter().any(|x| x.contains("value-format instruction")), "{:?}", plan.reasons);
        // Extraction: the result is the requested artifact.
        let phones =
            "Найди все номера телефонов и верни JSON-массив строк в формате +7XXXXXXXXXX. Текст: \"+7 900 123-45-67\"";
        let plan = p.plan(&detector(TaskClass::RegexExtract, "extract"), &r(phones), &snap(8000)).unwrap();
        assert!(bare(&plan), "{:?}", plan.reasons);
        // Neural steps not allowed, or a forced route.
        let mut no_neural = r(PERCENT_STEPS);
        no_neural.budget.allow_neural = false;
        assert!(bare(&p.plan(&decision(TaskClass::Arith, RouteKind::Algorithmic), &no_neural, &snap(8000)).unwrap()));
        let mut forced = r(PERCENT_STEPS);
        forced.request.force_route = Some(RouteKind::Algorithmic);
        assert!(bare(&p.plan(&decision(TaskClass::Arith, RouteKind::Algorithmic), &forced, &snap(8000)).unwrap()));
        // No model fits: the exact value is still returned, with the reason.
        let plan = p.plan(&decision(TaskClass::Arith, RouteKind::Algorithmic), &r(PERCENT_STEPS), &snap(300)).unwrap();
        assert!(bare(&plan));
        assert!(plan.reasons.iter().any(|x| x.starts_with("compose skipped")), "{:?}", plan.reasons);
    }

    #[test]
    fn prose_on_a_program_aided_answer_adds_a_compose_step() {
        let p = planner();
        let d = decision(TaskClass::MathWord, RouteKind::Hybrid);
        let plan = p.plan(&d, &req(PETYA, Mode::Standard, HardwareProfile::B), &snap(8000)).unwrap();
        assert_eq!(plan.route, RouteKind::Hybrid);
        assert_eq!(shape(&plan), vec![Some((true, false)), None, Some((false, true))]);
        assert!(matches!(&plan.steps[1].kind, StepKind::Algorithmic { handler } if handler == "arith"));
        assert_eq!(model_of(&plan.steps[2]), model_of(&plan.steps[0]), "the formalize model writes the answer");
        assert_eq!(max_tokens(&plan.steps[0]), FORMALIZE_MAX_TOKENS);
        assert_eq!(max_tokens(&plan.steps[2]), 1024);
        assert_eq!(plan.validators, compose_validators());
        // The same task with a short-answer instruction keeps the benchmark plan.
        let short = p
            .plan(
                &d,
                &req(
                    "У Пети было 5 яблок. Сколько яблок у Пети? Ответь только числом.",
                    Mode::Standard,
                    HardwareProfile::B,
                ),
                &snap(8000),
            )
            .unwrap();
        assert_eq!(shape(&short), vec![Some((true, false)), None]);
        assert!(short.validators.is_empty());
    }

    #[test]
    fn several_numbered_questions_are_answered_directly() {
        let p = planner();
        let r = req(APPLES, Mode::Standard, HardwareProfile::B);
        let plan = p.plan(&decision(TaskClass::MathWord, RouteKind::Hybrid), &r, &snap(8000)).unwrap();
        assert_eq!(plan.route, RouteKind::Neural);
        assert_eq!(shape(&plan), vec![Some((false, false))]);
        assert_eq!(max_tokens(&plan.steps[0]), 1024);
        assert!(plan.reasons.iter().any(|x| x.contains("2 numbered questions")), "{:?}", plan.reasons);
        assert_eq!(tier_of(&plan), NeuralTier::Standard);
        // Escalation never switches it to one program-aided expression (the plan is already
        // at the top tier of the Standard ladder, so only a method switch could follow).
        let next = p.escalate(&plan, "arith_recompute: wrong claim", &r, &snap(8000));
        assert!(next.is_none(), "{next:?}");
        // Without several questions the same direct plan would switch to program-aided.
        let one = req("x", Mode::Standard, HardwareProfile::B);
        let mut d = decision(TaskClass::MathWord, RouteKind::Neural);
        d.decided_by = FALLBACK.into();
        let direct = p.plan(&d, &one, &snap(8000)).unwrap();
        assert_eq!((tier_of(&direct), shape(&direct)), (NeuralTier::Standard, vec![Some((false, false))]));
        let switched = p.escalate(&direct, "arith_recompute: wrong claim", &one, &snap(8000)).unwrap();
        assert_eq!(shape(&switched), vec![Some((true, false)), None]);
    }

    #[test]
    fn downgrade_under_memory_pressure() {
        let p = planner();
        let d = decision(TaskClass::Code, RouteKind::Neural);
        let plan = p.plan(&d, &req("x", Mode::Deep, HardwareProfile::D), &snap(1200)).unwrap();
        assert_eq!(tier_of(&plan), NeuralTier::Small);
        assert!(plan.degraded);
        assert!(plan.reasons.iter().any(|r| r.contains("does not fit")), "{:?}", plan.reasons);
        let none = p.plan(&d, &req("x", Mode::Deep, HardwareProfile::D), &snap(300));
        assert!(matches!(none, Err(NanoError::ResourceExhausted(_))));
        // A loaded model always fits.
        let loaded = AdaptivePlanner::new(table(), catalog(true), PlannerSettings::default());
        let plan = loaded.plan(&d, &req("x", Mode::Fast, HardwareProfile::D), &snap(300)).unwrap();
        assert!(!plan.degraded);
    }

    #[test]
    fn escalation_ladder_respects_mode_budget() {
        let p = planner();
        let d = decision(TaskClass::Code, RouteKind::Neural);
        let r = req("x", Mode::Deep, HardwareProfile::D);
        // Start from a small-tier plan as if it had been chosen.
        let mut small = req("x", Mode::Deep, HardwareProfile::D);
        small.budget.max_tier = NeuralTier::Small;
        let first = p.plan(&d, &small, &snap(8000)).unwrap();
        assert_eq!(first.max_escalations, 2);
        let second = p.escalate(&first, "format", &r, &snap(8000)).unwrap();
        assert_eq!(tier_of(&second), NeuralTier::Standard);
        assert_eq!(second.max_escalations, 1);
        let third = p.escalate(&second, "format", &r, &snap(8000)).unwrap();
        assert_eq!(tier_of(&third), NeuralTier::Deep);
        assert!(p.escalate(&third, "format", &r, &snap(8000)).is_none());
        // Fast never escalates.
        let fast = p.plan(&d, &req("x", Mode::Fast, HardwareProfile::D), &snap(8000)).unwrap();
        assert!(p.escalate(&fast, "x", &req("x", Mode::Fast, HardwareProfile::D), &snap(8000)).is_none());
    }

    #[test]
    fn numeric_escalation_switches_method_at_the_top_tier() {
        let p = planner();
        let r = req("x", Mode::Standard, HardwareProfile::B);
        let first = p.plan(&decision(TaskClass::MathWord, RouteKind::Hybrid), &r, &snap(8000)).unwrap();
        assert_eq!(tier_of(&first), NeuralTier::Standard);
        let next = p.escalate(&first, "bad number", &r, &snap(8000)).unwrap();
        assert!(matches!(next.steps[0].kind, StepKind::Neural { formalize: false, .. }), "{:?}", next.reasons);
        assert_eq!(next.max_escalations, 0);
        // A direct prose answer that fails the arithmetic check switches to program-aided and
        // keeps the explanation: formalize → compute → compose (the re-plan after an
        // algorithmic refusal, as in the live "покажи вычисления" case).
        let prose = req(PERCENT_STEPS, Mode::Standard, HardwareProfile::B);
        let mut d = decision(TaskClass::Arith, RouteKind::Neural);
        d.decided_by = format!("{REPLAN_PREFIX}hybrid");
        let direct = p.plan(&d, &prose, &snap(8000)).unwrap();
        assert_eq!(shape(&direct), vec![Some((false, false))]);
        assert_eq!(max_tokens(&direct.steps[0]), 1024);
        let switched = p.escalate(&direct, "arith_recompute: wrong", &prose, &snap(8000)).unwrap();
        assert_eq!(shape(&switched), vec![Some((true, false)), None, Some((false, true))], "{:?}", switched.reasons);
        assert_eq!(switched.validators, compose_validators());
    }

    #[test]
    fn compose_plans_escalate_the_writer_and_keep_the_exact_values() {
        let p = planner();
        let r = req(PERCENT_STEPS, Mode::Deep, HardwareProfile::D);
        let d = detector(TaskClass::Arith, "arith");
        let mut small = r.clone();
        small.budget.max_tier = NeuralTier::Small;
        let first = p.plan(&d, &small, &snap(8000)).unwrap();
        assert_eq!(tier_of(&first), NeuralTier::Small);
        let second = p.escalate(&first, "language_match: wrong language", &r, &snap(8000)).unwrap();
        assert!(matches!(&second.steps[0].kind, StepKind::Algorithmic { handler } if handler == "arith"));
        assert_eq!(shape(&second), vec![None, Some((false, true))]);
        assert_eq!(tier_of(&second), NeuralTier::Standard);
        assert_eq!(second.validators, compose_validators());
        assert_eq!(second.max_escalations, 1);
        let third = p.escalate(&second, "format_length: too long", &r, &snap(8000)).unwrap();
        assert_eq!(tier_of(&third), NeuralTier::Deep);
        assert!(p.escalate(&third, "x", &r, &snap(8000)).is_none(), "no higher tier and no method switch");
        // A pinned writer is never replaced.
        let mut pinned = small.clone();
        pinned.request.model = Some(ModelId::new("small"));
        let plan = p.plan(&d, &pinned, &snap(8000)).unwrap();
        assert!(p.escalate(&plan, "x", &pinned, &snap(8000)).is_none());

        // formalize → compute → compose: tier up for both model steps, then stop (no switch
        // to a direct answer that would drop the computed value).
        let r = req(PETYA, Mode::Deep, HardwareProfile::D);
        let mut low = r.clone();
        low.budget.max_tier = NeuralTier::Standard;
        let first = p.plan(&decision(TaskClass::MathWord, RouteKind::Hybrid), &low, &snap(8000)).unwrap();
        assert_eq!(shape(&first), vec![Some((true, false)), None, Some((false, true))]);
        let next = p.escalate(&first, "language_match: wrong language", &r, &snap(8000)).unwrap();
        assert_eq!(shape(&next), vec![Some((true, false)), None, Some((false, true))], "{:?}", next.reasons);
        assert_eq!(tier_of(&next), NeuralTier::Deep);
        assert_eq!(model_of(&next.steps[2]), Some(ModelId::new("deep")));
        assert!(p.escalate(&next, "x", &r, &snap(8000)).is_none());
    }

    #[test]
    fn algorithmic_retrieval_and_refusals() {
        let p = planner();
        let mut d = decision(TaskClass::Arith, RouteKind::Algorithmic);
        d.decided_by = "detector:arith".into();
        let plan = p.plan(&d, &req("2+2", Mode::Standard, HardwareProfile::B), &snap(8000)).unwrap();
        assert!(matches!(&plan.steps[0].kind, StepKind::Algorithmic { handler } if handler == "arith"));
        assert!(plan.validators.is_empty());
        assert!(matches!(
            p.plan(
                &decision(TaskClass::Search, RouteKind::Retrieval),
                &req("x", Mode::Standard, HardwareProfile::B),
                &snap(8000)
            ),
            Err(NanoError::Unsupported(_))
        ));
        let mut no_neural = req("x", Mode::Standard, HardwareProfile::B);
        no_neural.budget.allow_neural = false;
        assert!(matches!(
            p.plan(&decision(TaskClass::ChatSimple, RouteKind::Neural), &no_neural, &snap(8000)),
            Err(NanoError::NotApplicable { .. })
        ));
        let rag = AdaptivePlanner::new(
            table(),
            catalog(false),
            PlannerSettings {
                availability: Availability { retrieval: true, ..Default::default() },
                ..Default::default()
            },
        );
        let plan = rag
            .plan(
                &decision(TaskClass::DocQa, RouteKind::Hybrid),
                &req("x", Mode::Deep, HardwareProfile::D),
                &snap(8000),
            )
            .unwrap();
        assert!(matches!(plan.steps[0].kind, StepKind::Retrieval { k: 8, rerank: false, .. }));
        assert!(matches!(plan.steps[1].kind, StepKind::Neural { .. }));
    }
}
