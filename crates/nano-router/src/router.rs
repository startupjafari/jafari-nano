//! `NanoRouter`: Stage 1 detectors → Stage 2 classifier → route policy (ARCHITECTURE §4
//! step 3, §6.5). Never calls an LLM (TD-016).
//!
//! Route policy:
//! - a detector fires → its class with confidence 1.0;
//! - the classifier's top class `c` with probability `p`:
//!   - `p < router.min_confidence` → `fallback`: the neural route of `c`;
//!   - `c` algorithmic → ALGORITHMIC only if `p ≥ router.algorithmic_min_confidence`
//!     (R-04: a wrong exact answer sounds confident), otherwise NEURAL;
//!   - otherwise the class route, adjusted to what is available (no specialist executor →
//!     NEURAL; no knowledge engine → `doc_qa` answers without documents).
//! - `force_route` overrides the route (class is still classified), `decided_by = forced`.

use crate::classifier::{Classifier, Prediction};
use crate::complexity;
use crate::detect;
use crate::history::{DecisionRecord, History, RouterStats};
use nano_core::config::RouterConfig;
use nano_core::{NanoResult, NormalizedRequest, ResourceSnapshot, RouteDecision, RouteKind, Router, TaskClass};
use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Instant;

/// What the engine can execute. The router adjusts routes to it and explains why.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Availability {
    /// At least one generative model is installed/configured.
    pub neural: bool,
    /// A RETRIEVAL executor (Knowledge Engine) is wired.
    pub retrieval: bool,
    /// A reranker is available for retrieval.
    pub rerank: bool,
    /// Names of SPECIALIST executors (by class name, e.g. `classify`).
    pub specialists: BTreeSet<String>,
}

impl Default for Availability {
    fn default() -> Self {
        Availability { neural: true, retrieval: false, rerank: false, specialists: BTreeSet::new() }
    }
}

/// True for the classes the Algorithmic Engine handles (ARCHITECTURE §5).
pub fn is_algorithmic(class: TaskClass) -> bool {
    class.default_route() == RouteKind::Algorithmic
}

/// Route of a class when it is known with full confidence, given what is available.
pub fn class_route(class: TaskClass, avail: &Availability) -> (RouteKind, Option<String>) {
    use TaskClass::*;
    match class {
        Classify | ExtractStructured | Similarity => {
            if avail.specialists.contains(class.as_str()) {
                (RouteKind::Specialist, None)
            } else {
                (
                    RouteKind::Neural,
                    Some(format!("no `{class}` specialist executor: FAST neural with an explicit answer format")),
                )
            }
        }
        DocQa => {
            if avail.retrieval {
                (RouteKind::Hybrid, None)
            } else {
                (RouteKind::Neural, Some("no knowledge engine wired: answering without documents".into()))
            }
        }
        Search => {
            if avail.retrieval {
                (RouteKind::Retrieval, None)
            } else {
                (RouteKind::Retrieval, Some("no knowledge engine wired: the search cannot run".into()))
            }
        }
        other => (other.default_route(), None),
    }
}

/// The neural route of a class (fallback when the classifier is unsure).
pub fn neural_route(class: TaskClass, avail: &Availability) -> RouteKind {
    match class {
        TaskClass::MathWord => RouteKind::Hybrid,
        TaskClass::DocQa | TaskClass::Search if avail.retrieval => class_route(class, avail).0,
        _ => RouteKind::Neural,
    }
}

/// The router. One per engine; `route` is cheap and thread-safe.
#[derive(Debug)]
pub struct NanoRouter {
    classifier: Arc<Classifier>,
    cfg: RouterConfig,
    avail: Availability,
    clock: Option<Arc<dyn nano_algo::Clock>>,
    history: History,
}

impl NanoRouter {
    /// Router with the classifier from `cfg.classifier_path`, or the built-in weights.
    pub fn new(cfg: &RouterConfig, avail: Availability) -> NanoResult<Self> {
        let classifier = match &cfg.classifier_path {
            Some(p) => Classifier::load(p)?,
            None => Classifier::builtin()?,
        };
        Ok(Self::with_classifier(Arc::new(classifier), cfg, avail))
    }

    pub fn with_classifier(classifier: Arc<Classifier>, cfg: &RouterConfig, avail: Availability) -> Self {
        NanoRouter { classifier, cfg: cfg.clone(), avail, clock: None, history: History::new(cfg.history_size) }
    }

    /// A clock lets relative dates ("завтра") be detected as algorithmic.
    pub fn with_clock(mut self, clock: Arc<dyn nano_algo::Clock>) -> Self {
        self.clock = Some(clock);
        self
    }

    pub fn classifier(&self) -> &Arc<Classifier> {
        &self.classifier
    }

    pub fn availability(&self) -> &Availability {
        &self.avail
    }

    pub fn config(&self) -> &RouterConfig {
        &self.cfg
    }

    /// Class probabilities only (Stage 2), for evaluation and `--explain`.
    pub fn classify(&self, req: &NormalizedRequest) -> Prediction {
        self.classifier.predict(&req.text, &req.key_text)
    }

    /// The full decision without recording it in the history.
    pub fn decide(&self, req: &NormalizedRequest) -> RouteDecision {
        let pred = self.classify(req);
        let cx = complexity::estimate(&req.text);
        let (top, p) = pred.top();
        let alternatives: Vec<(TaskClass, f32)> = pred.ranked.iter().skip(1).take(3).copied().collect();
        let mut reasons = Vec::new();

        // Stage 1.
        let stage1: Option<(TaskClass, String, String)> =
            if let Some(d) = detect::algorithmic(req, self.clock.as_deref()) {
                Some((d.class, format!("detector:{}", d.handler), d.reason))
            } else if let Some((class, why)) = detect::retrieval(req) {
                Some((class, "detector:retrieval".into(), why))
            } else {
                detect::code_fence(&req.text)
                    .map(|lang| (TaskClass::Code, "detector:code_fence".into(), format!("fenced `{lang}` code block")))
            };

        let (class, confidence, mut route, decided_by) = match stage1 {
            Some((class, by, why)) => {
                reasons.push(why);
                let (route, note) = class_route(class, &self.avail);
                reasons.extend(note);
                (class, 1.0, route, by)
            }
            None if p < self.cfg.min_confidence => {
                reasons.push(format!(
                    "classifier unsure: {top} p={p:.2} < min_confidence {:.2}; neural route of the most likely class",
                    self.cfg.min_confidence
                ));
                (top, p, neural_route(top, &self.avail), "fallback".to_string())
            }
            None if is_algorithmic(top) => {
                if p >= self.cfg.algorithmic_min_confidence {
                    reasons.push(format!(
                        "classifier: {top} p={p:.3} ≥ algorithmic threshold {:.2}",
                        self.cfg.algorithmic_min_confidence
                    ));
                    (top, p, RouteKind::Algorithmic, "classifier".to_string())
                } else {
                    reasons.push(format!(
                        "classifier: {top} p={p:.3} < algorithmic threshold {:.2} and no detector fired: NEURAL (R-04)",
                        self.cfg.algorithmic_min_confidence
                    ));
                    (top, p, RouteKind::Neural, "classifier".to_string())
                }
            }
            None => {
                reasons.push(format!("classifier: {top} p={p:.3}"));
                let (route, note) = class_route(top, &self.avail);
                reasons.extend(note);
                (top, p, route, "classifier".to_string())
            }
        };

        let decided_by = match req.request.force_route {
            Some(forced) => {
                reasons.push(format!("route forced by the request: {forced} (was {route})"));
                route = forced;
                "forced".to_string()
            }
            None => decided_by,
        };
        if !matches!(route, RouteKind::Algorithmic | RouteKind::Retrieval | RouteKind::Specialist) && !self.avail.neural
        {
            reasons.push("no generative model is available; the neural step will fail".into());
        }
        reasons.push(format!(
            "complexity {:.2} (length {:.2}, steps {:.2}, numbers {:.2}, code/formula {:.1})",
            cx.score, cx.length, cx.steps, cx.numbers, cx.code_or_formula
        ));
        RouteDecision { class, confidence, complexity: cx.score, route, decided_by, reasons, alternatives }
    }

    pub fn history(&self, limit: usize, tenant: Option<&str>) -> Vec<DecisionRecord> {
        self.history.recent(limit, tenant)
    }

    pub fn stats(&self) -> RouterStats {
        let mut s = self.history.stats();
        s.classifier_id = self.classifier.id();
        s.classifier_bytes = self.classifier.size_bytes();
        s
    }

    /// The engine reports a validation-driven escalation.
    pub fn note_escalation(&self) {
        self.history.note_escalation();
    }

    /// The engine reports a re-plan after `NotApplicable`.
    pub fn note_replan(&self) {
        self.history.note_replan();
    }
}

impl Router for NanoRouter {
    fn route(&self, req: &NormalizedRequest, _res: &ResourceSnapshot) -> RouteDecision {
        let t0 = Instant::now();
        let d = self.decide(req);
        let us = t0.elapsed().as_secs_f64() * 1e6;
        self.history.record(&d, req.request.id.as_str(), req.request.tenant.as_str(), req.language, &req.text, us);
        d
    }
}

/// Handler named by a detector decision (`detector:arith` → `arith`), `auto` otherwise.
pub fn algorithmic_handler(decision: &RouteDecision) -> &str {
    match decision.decided_by.strip_prefix("detector:") {
        Some(h) if nano_algo::common::Module::from_handler(h).is_some() => h,
        _ => "auto",
    }
}
