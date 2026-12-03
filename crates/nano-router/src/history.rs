//! Bounded decision history and aggregate router statistics (explainability, ТЗ §3):
//! the source of the future `/api/v1/router/stats` and the Desktop Router screen.
//!
//! - The ring keeps the last `router.history_size` decisions (memory only, cleared on
//!   restart). A record keeps at most [`PREVIEW_CHARS`] characters of the request so the
//!   screen can show *what* was routed without storing whole prompts.
//! - Counters are cumulative since start (not limited to the ring).

use nano_core::{Language, RouteDecision, RouteKind, TaskClass};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};
use std::sync::Mutex;

/// Characters of the request text kept per record.
pub const PREVIEW_CHARS: usize = 48;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecisionRecord {
    pub seq: u64,
    pub unix_ms: u64,
    pub request_id: String,
    pub tenant: String,
    pub language: Language,
    pub preview: String,
    pub class: TaskClass,
    pub route: RouteKind,
    pub confidence: f32,
    pub complexity: f32,
    pub decided_by: String,
    pub latency_us: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub struct LatencySummary {
    pub n: usize,
    pub p50_us: f64,
    pub p99_us: f64,
    pub max_us: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct RouterStats {
    pub decisions: u64,
    pub by_route: BTreeMap<String, u64>,
    pub by_class: BTreeMap<String, u64>,
    /// `detector`, `classifier`, `fallback`, `forced`.
    pub by_stage: BTreeMap<String, u64>,
    /// Detector name → count (`detector:arith`, `detector:retrieval`, ...).
    pub by_detector: BTreeMap<String, u64>,
    /// Re-plans after a validation failure, reported by the engine.
    pub escalations: u64,
    /// Re-plans after `NotApplicable` (e.g. ALGORITHMIC could not answer), reported by the engine.
    pub replans: u64,
    /// Routing latency over the decisions currently in the ring.
    pub latency: LatencySummary,
    pub history_len: usize,
    pub history_capacity: usize,
    pub classifier_id: String,
    pub classifier_bytes: usize,
}

#[derive(Debug, Default)]
struct Inner {
    ring: VecDeque<DecisionRecord>,
    seq: u64,
    stats: RouterStats,
}

#[derive(Debug)]
pub struct History {
    capacity: usize,
    inner: Mutex<Inner>,
}

fn stage_of(decided_by: &str) -> &str {
    decided_by.split(':').next().unwrap_or(decided_by)
}

impl History {
    pub fn new(capacity: usize) -> Self {
        History { capacity, inner: Mutex::new(Inner::default()) }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &self,
        d: &RouteDecision,
        request_id: &str,
        tenant: &str,
        language: Language,
        text: &str,
        latency_us: f64,
    ) {
        let unix_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|t| t.as_millis() as u64)
            .unwrap_or(0);
        let Ok(mut g) = self.inner.lock() else { return };
        g.seq += 1;
        let s = &mut g.stats;
        s.decisions += 1;
        *s.by_route.entry(d.route.as_str().into()).or_default() += 1;
        *s.by_class.entry(d.class.as_str().into()).or_default() += 1;
        *s.by_stage.entry(stage_of(&d.decided_by).into()).or_default() += 1;
        if d.decided_by.starts_with("detector:") {
            *s.by_detector.entry(d.decided_by.clone()).or_default() += 1;
        }
        if self.capacity == 0 {
            return;
        }
        let rec = DecisionRecord {
            seq: g.seq,
            unix_ms,
            request_id: request_id.into(),
            tenant: tenant.into(),
            language,
            preview: text.chars().take(PREVIEW_CHARS).collect(),
            class: d.class,
            route: d.route,
            confidence: d.confidence,
            complexity: d.complexity,
            decided_by: d.decided_by.clone(),
            latency_us,
        };
        if g.ring.len() == self.capacity {
            g.ring.pop_front();
        }
        g.ring.push_back(rec);
    }

    pub fn note_escalation(&self) {
        if let Ok(mut g) = self.inner.lock() {
            g.stats.escalations += 1;
        }
    }

    pub fn note_replan(&self) {
        if let Ok(mut g) = self.inner.lock() {
            g.stats.replans += 1;
        }
    }

    /// The newest `limit` records, newest first; optionally only one tenant's.
    pub fn recent(&self, limit: usize, tenant: Option<&str>) -> Vec<DecisionRecord> {
        let Ok(g) = self.inner.lock() else { return Vec::new() };
        g.ring.iter().rev().filter(|r| tenant.is_none_or(|t| r.tenant == t)).take(limit).cloned().collect()
    }

    pub fn stats(&self) -> RouterStats {
        let Ok(g) = self.inner.lock() else { return RouterStats::default() };
        let mut s = g.stats.clone();
        let mut lat: Vec<f64> = g.ring.iter().map(|r| r.latency_us).collect();
        lat.sort_by(f64::total_cmp);
        let q =
            |p: f64| -> f64 { if lat.is_empty() { 0.0 } else { lat[(((lat.len() - 1) as f64) * p).round() as usize] } };
        s.latency = LatencySummary {
            n: lat.len(),
            p50_us: q(0.5),
            p99_us: q(0.99),
            max_us: lat.last().copied().unwrap_or(0.0),
        };
        s.history_len = g.ring.len();
        s.history_capacity = self.capacity;
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(class: TaskClass, route: RouteKind, by: &str) -> RouteDecision {
        RouteDecision {
            class,
            confidence: 1.0,
            complexity: 0.1,
            route,
            decided_by: by.into(),
            reasons: vec![],
            alternatives: vec![],
        }
    }

    #[test]
    fn ring_is_bounded_and_counters_cumulative() {
        let h = History::new(3);
        for i in 0..5 {
            h.record(
                &d(TaskClass::Arith, RouteKind::Algorithmic, "detector:arith"),
                &format!("r{i}"),
                "local",
                Language::Ru,
                "2+2",
                i as f64,
            );
        }
        h.record(
            &d(TaskClass::ChatSimple, RouteKind::Neural, "classifier"),
            "r5",
            "other",
            Language::En,
            "hello there",
            9.0,
        );
        h.note_escalation();
        let s = h.stats();
        assert_eq!(s.decisions, 6);
        assert_eq!(s.history_len, 3);
        assert_eq!(s.by_route["algorithmic"], 5);
        assert_eq!(s.by_stage["detector"], 5);
        assert_eq!(s.by_detector["detector:arith"], 5);
        assert_eq!(s.escalations, 1);
        let recent = h.recent(10, None);
        assert_eq!(recent[0].request_id, "r5");
        assert_eq!(recent.len(), 3);
        assert_eq!(h.recent(10, Some("other")).len(), 1);
        assert!(s.latency.max_us >= 9.0);
    }

    #[test]
    fn zero_capacity_keeps_counters_only() {
        let h = History::new(0);
        h.record(&d(TaskClass::Code, RouteKind::Neural, "classifier"), "r", "t", Language::En, &"x".repeat(500), 1.0);
        assert_eq!(h.stats().decisions, 1);
        assert!(h.recent(5, None).is_empty());
    }
}
