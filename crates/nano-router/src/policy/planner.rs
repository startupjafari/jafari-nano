//! Adaptive Compute planner (Phase 6, ARCHITECTURE §6.6): decision + budget + resources →
//! `ExecutionPlan`, and the escalation ladder after a validation failure.
//!
//! Rules (every number comes from `Budget::for_mode`, the quality/cost table or the
//! resource snapshot; the plan's `reasons` say which):
//! - **Tier per mode.** Fast: the smallest installed tier. Deep: the largest tier the
//!   budget allows. Standard: the tier with the best measured quality for the class (ties
//!   → cheaper); when not every allowed tier is measured, the largest allowed tier.
//! - **Program-aided HYBRID** for numeric classes (`math_word`, and arithmetic/units/dates
//!   that missed the algorithmic threshold): the model writes an expression, the
//!   Algorithmic Engine computes it. Chosen over direct neural when the table measures it
//!   at least as good, or by the architectural default (`math_word` → HYBRID) when not measured.
//! - **Retrieval**: `k` and rerank from the budget; rerank only if a reranker exists.
//! - **Downgrade** when the chosen model does not fit the available RAM (+ RAM of
//!   evictable loaded models − reserve) or its measured p95 latency exceeds the budget:
//!   the next cheaper tier, `degraded = true`.
//! - **Escalation** (≤ `max_escalations`: Fast 0, Standard 1, Deep 2): next tier up; then a
//!   method switch (program-aided ↔ direct) at the same tier; never an option tried before.

use super::catalog::{CatalogModel, ModelCatalog};
use super::table::{PlanOption, QualityCostTable, tier_str};
use crate::router::{Availability, algorithmic_handler};
use nano_core::{
    Budget, ExecutionPlan, Mode, NanoError, NanoResult, NeuralTier, NormalizedRequest, Planner, ResourceSnapshot,
    RouteDecision, RouteKind, Step, StepKind, TaskClass,
};
use std::sync::Arc;

const ALGO_TIMEOUT_MS: u64 = 2_000;
const RETRIEVAL_TIMEOUT_MS: u64 = 10_000;
const TIERS: [NeuralTier; 3] = [NeuralTier::Small, NeuralTier::Standard, NeuralTier::Deep];
const MIB: u64 = 1024 * 1024;

/// Validator names (as registered by `nano_algo::validate::all()`).
pub const V_FORMAT: &str = "format_length";
pub const V_LANGUAGE: &str = "language_match";
pub const V_ARITH: &str = "arith_recompute";
pub const V_JSON: &str = "json_schema";

#[derive(Debug, Clone, Default)]
pub struct PlannerSettings {
    pub availability: Availability,
    /// RAM kept free for the OS and the engine (`resources.min_free_ram_mb`).
    pub min_free_ram_bytes: u64,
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
            let mut v = vec![V_FORMAT.to_string(), V_LANGUAGE.to_string()];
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

/// `decided_by` prefix of a decision the engine re-plans after `NotApplicable`
/// (`replan:<failed route>`). The planner then builds a direct plan: the program-aided
/// compute step (or the exact route) has just refused this request.
pub const REPLAN_PREFIX: &str = "replan:";

const CLASS_MARK: &str = "class: ";
const ATTEMPT_MARK: &str = "attempt: ";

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
    fn choose(
        &self,
        class: TaskClass,
        kind: Kind,
        req: &NormalizedRequest,
        res: &ResourceSnapshot,
        reasons: &mut Vec<String>,
    ) -> NanoResult<(CatalogModel, bool)> {
        let budget = &req.budget;
        if let Some(pin) = &req.request.model {
            let m = self
                .catalog
                .model_for(class, budget.max_tier, Some(pin))
                .ok_or_else(|| NanoError::NotFound { kind: "model", id: pin.to_string() })?;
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
            Mode::Standard => {
                let measured: Vec<(usize, f32, String)> = ladder
                    .iter()
                    .enumerate()
                    .filter_map(|(i, (t, _))| {
                        self.table.get(class, kind.option(*t)).map(|e| (i, e.quality, e.source.clone()))
                    })
                    .collect();
                if !measured.is_empty() && measured.len() == ladder.len() {
                    let best = measured.iter().fold(&measured[0], |b, x| if x.1 > b.1 { x } else { b });
                    let summary: Vec<String> = measured
                        .iter()
                        .map(|(i, q, _)| format!("{} {:.0}%", kind.option(ladder[*i].0).as_string(), q * 100.0))
                        .collect();
                    reasons.push(format!(
                        "Standard mode: best measured quality for {class}: {} (table: {}; source {})",
                        kind.option(ladder[best.0].0).as_string(),
                        summary.join(", "),
                        best.2
                    ));
                    best.0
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

    fn neural_step(&self, class: TaskClass, kind: Kind, m: &CatalogModel, budget: &Budget) -> Step {
        let option = kind.option(m.tier);
        let measured = self.table.get(class, option).and_then(|e| e.completion_tokens_p99);
        let base =
            measured.map_or(budget.max_output_tokens, |p| (p.saturating_mul(2)).max(64).min(budget.max_output_tokens));
        let thinking = budget.thinking && kind != Kind::Formalize;
        let max_tokens = if thinking { base + budget.thinking_budget_tokens } else { base };
        Step {
            kind: StepKind::Neural {
                tier: m.tier,
                model: Some(m.id.clone()),
                max_tokens,
                context_tokens: budget.max_context_tokens,
                thinking,
                formalize: kind == Kind::Formalize,
                compose: false,
            },
            timeout_ms: budget.max_latency_ms,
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

    /// Build a model-based plan of `kind`.
    fn model_plan(
        &self,
        class: TaskClass,
        kind: Kind,
        req: &NormalizedRequest,
        res: &ResourceSnapshot,
        mut reasons: Vec<String>,
        max_escalations: u8,
    ) -> NanoResult<ExecutionPlan> {
        if !req.budget.allow_neural {
            return Err(NanoError::not_applicable(
                "this request needs a generative model, but the budget forbids neural steps (allow_neural = false)",
            ));
        }
        let (m, degraded) = self.choose(class, kind, req, res, &mut reasons)?;
        let option = kind.option(m.tier);
        reasons.push(format!("{ATTEMPT_MARK}{}", option.as_string()));
        let neural = self.neural_step(class, kind, &m, &req.budget);
        let (route, steps) = match kind {
            Kind::Neural => (RouteKind::Neural, vec![neural]),
            Kind::Formalize => {
                let n = req.budget.self_consistency;
                if n > 1 {
                    reasons.push(format!("self-consistency: {n} program-aided samples, majority vote"));
                }
                let algo =
                    Step { kind: StepKind::Algorithmic { handler: "arith".into() }, timeout_ms: ALGO_TIMEOUT_MS };
                (RouteKind::Hybrid, vec![neural, algo])
            }
            Kind::Rag => (RouteKind::Hybrid, vec![self.retrieval_step(req, &mut reasons), neural]),
        };
        let final_route = if kind == Kind::Formalize { RouteKind::Algorithmic } else { RouteKind::Neural };
        Ok(ExecutionPlan {
            route,
            steps,
            validators: validators_for(class, final_route),
            max_escalations,
            degraded,
            reasons,
        })
    }

    /// Program-aided or direct for a numeric class at the tier the mode would pick.
    fn numeric_kind(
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
}

impl Planner for AdaptivePlanner {
    fn plan(&self, d: &RouteDecision, req: &NormalizedRequest, res: &ResourceSnapshot) -> NanoResult<ExecutionPlan> {
        let class = d.class;
        let budget = &req.budget;
        let mut reasons = vec![format!("{CLASS_MARK}{class}"), format!("mode: {}", budget.mode.as_str())];
        let avail = &self.settings.availability;
        let direct_only = d.decided_by.starts_with(REPLAN_PREFIX);
        if direct_only {
            reasons.push(format!("re-planned after NotApplicable ({})", &d.decided_by[REPLAN_PREFIX.len()..]));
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
                Ok(ExecutionPlan {
                    route: RouteKind::Algorithmic,
                    steps: vec![Step {
                        kind: StepKind::Algorithmic { handler },
                        timeout_ms: ALGO_TIMEOUT_MS.min(budget.max_latency_ms),
                    }],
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
                    self.model_plan(class, Kind::Neural, req, res, reasons, budget.max_escalations)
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
                self.model_plan(class, kind, req, res, reasons, budget.max_escalations)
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
                self.model_plan(class, kind, req, res, reasons, budget.max_escalations)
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
        let neural = failed.steps.iter().rev().find_map(|s| match &s.kind {
            StepKind::Neural { tier, formalize, .. } => Some((*tier, *formalize)),
            _ => None,
        });
        let has_retrieval = failed.steps.iter().any(|s| matches!(s.kind, StepKind::Retrieval { .. }));
        let carried: Vec<String> = failed
            .reasons
            .iter()
            .filter(|r| r.starts_with(CLASS_MARK) || r.starts_with(ATTEMPT_MARK) || r.starts_with("mode: "))
            .cloned()
            .chain(std::iter::once(format!("escalated after validation failure: {reason}")))
            .collect();
        let Some((tier, formalize)) = neural else {
            // A specialist that failed validation hands over to a model; exact routes do not escalate.
            return (failed.route == RouteKind::Specialist)
                .then(|| self.model_plan(class, Kind::Neural, req, res, carried, left).ok())
                .flatten();
        };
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
            return self.model_plan(class, kind, &sub, res, reasons, left).ok().map(|mut p| {
                // The pinned-model reason is an implementation detail of the escalation.
                p.reasons.retain(|r| !r.starts_with("pinned model"));
                p
            });
        }
        // 2. Method switch at the same tier (program-aided ↔ direct).
        let switch = match kind {
            Kind::Formalize => Some(Kind::Neural),
            Kind::Neural if is_numeric(class) => Some(Kind::Formalize),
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
        self.model_plan(class, switch, &sub, res, reasons, left).ok().map(|mut p| {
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
                {"class":"math_word","option":"neural:standard","n":25,"quality":0.28,"source":"t"}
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

    #[test]
    fn modes_pick_tiers_from_budget_and_table() {
        let p = planner();
        let d = decision(TaskClass::Classify, RouteKind::Neural);
        let fast = p.plan(&d, &req("x", Mode::Fast, HardwareProfile::D), &snap(8000)).unwrap();
        assert_eq!(tier_of(&fast), NeuralTier::Small);
        assert_eq!(fast.max_escalations, 0);
        // classify: max_tokens from the measured p99 (10 → 2×, at least 64).
        assert!(matches!(fast.steps[0].kind, StepKind::Neural { max_tokens: 64, .. }));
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
