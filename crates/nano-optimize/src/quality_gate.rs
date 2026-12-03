//! Quality gate for quality-relevant changes (R-07, ARCHITECTURE §6.10): a change of the
//! model, its quantization, the KV cache type or the context is applied automatically only
//! if a quality A/B on a reference set (a dev slice of `datasets/quality/jafari-mix`) shows
//! quality ≥ baseline − tolerance.
//!
//! The A/B is **paired**: both runs answer the same task ids of the same dataset (same
//! sha256) with the same generation settings. The gate passes only if all hold:
//! 1. at least `min_tasks` common tasks, identical task sets and dataset sha256;
//! 2. Δaccuracy = (correct_B − correct_A) / n ≥ −tolerance;
//! 3. no significant regression overall or in any class (Newcombe 95 % CI of the
//!    difference entirely below 0);
//! 4. the candidate has no more request errors than the baseline.

use nano_bench::schema::BenchResult;
use nano_bench::stats::{Z95, newcombe_diff};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GatePolicy {
    /// Allowed drop of accuracy (absolute, 0.02 = 2 percentage points).
    pub tolerance: f64,
    pub min_tasks: u64,
}

impl Default for GatePolicy {
    fn default() -> Self {
        // 13 classes × 2 tasks minimum: a smaller slice cannot see per-class damage at all.
        GatePolicy { tolerance: 0.02, min_tasks: 26 }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QualityGateRecord {
    /// Config key the A/B was about (`inference.kv_cache_type`, `inference.models_by_tier.small`...).
    pub param: String,
    pub baseline_value: serde_json::Value,
    pub candidate_value: serde_json::Value,
    pub baseline_model_sha256: Option<String>,
    pub candidate_model_sha256: Option<String>,
    pub dataset_sha256: String,
    pub n: u64,
    pub baseline_correct: u64,
    pub candidate_correct: u64,
    pub delta_acc: f64,
    /// Tasks right in the baseline and wrong in the candidate (and vice versa).
    pub lost: u64,
    pub gained: u64,
    pub ci95: (f64, f64),
    pub regressed_classes: Vec<String>,
    pub policy: GatePolicy,
    pub passed: bool,
    pub reasons: Vec<String>,
    pub baseline_file: Option<String>,
    pub candidate_file: Option<String>,
    pub created_utc: String,
}

impl QualityGateRecord {
    /// True if this gate covers exactly the change `param: candidate`.
    pub fn covers(&self, param: &str, candidate: &serde_json::Value) -> bool {
        self.param == param && &self.candidate_value == candidate
    }
}

/// Evaluate a paired quality A/B. `a` = baseline run, `b` = candidate run.
pub fn evaluate(
    param: &str,
    baseline_value: serde_json::Value,
    candidate_value: serde_json::Value,
    a: &BenchResult,
    b: &BenchResult,
    policy: GatePolicy,
) -> QualityGateRecord {
    let mut reasons = Vec::new();
    let sha = |r: &BenchResult| r.model.as_ref().and_then(|m| m.sha256.clone());
    let mut rec = QualityGateRecord {
        param: param.to_string(),
        baseline_value,
        candidate_value,
        baseline_model_sha256: sha(a),
        candidate_model_sha256: sha(b),
        dataset_sha256: String::new(),
        n: 0,
        baseline_correct: 0,
        candidate_correct: 0,
        delta_acc: 0.0,
        lost: 0,
        gained: 0,
        ci95: (0.0, 0.0),
        regressed_classes: Vec::new(),
        policy,
        passed: false,
        reasons: Vec::new(),
        baseline_file: None,
        candidate_file: None,
        created_utc: crate::utc_now(),
    };
    let (Some(qa), Some(qb)) = (&a.quality, &b.quality) else {
        rec.reasons.push("both results must contain a quality report".into());
        return rec;
    };
    rec.dataset_sha256 = qa.dataset.sha256.clone();
    if qa.dataset.sha256 != qb.dataset.sha256 {
        reasons.push(format!("different datasets: {} vs {}", short(&qa.dataset.sha256), short(&qb.dataset.sha256)));
    }
    if qa.generation != qb.generation {
        reasons.push("different generation settings (temperature/max_tokens/thinking)".into());
    }
    let by_id_b: BTreeMap<&str, &nano_bench::quality::TaskOutcome> =
        qb.tasks.iter().map(|t| (t.id.as_str(), t)).collect();
    let ids_a: std::collections::BTreeSet<&str> = qa.tasks.iter().map(|t| t.id.as_str()).collect();
    let ids_b: std::collections::BTreeSet<&str> = by_id_b.keys().copied().collect();
    if ids_a != ids_b {
        reasons.push(format!(
            "task sets differ ({} vs {} tasks, {} common)",
            ids_a.len(),
            ids_b.len(),
            ids_a.intersection(&ids_b).count()
        ));
    }
    // Paired counts over common tasks, overall and per class.
    let mut per_class: BTreeMap<String, (u64, u64, u64)> = BTreeMap::new(); // (n, correct_a, correct_b)
    let (mut errors_a, mut errors_b) = (0u64, 0u64);
    for ta in &qa.tasks {
        let Some(tb) = by_id_b.get(ta.id.as_str()) else { continue };
        rec.n += 1;
        rec.baseline_correct += u64::from(ta.pass);
        rec.candidate_correct += u64::from(tb.pass);
        rec.lost += u64::from(ta.pass && !tb.pass);
        rec.gained += u64::from(!ta.pass && tb.pass);
        errors_a += u64::from(ta.error.is_some());
        errors_b += u64::from(tb.error.is_some());
        let c = per_class.entry(ta.class.clone()).or_default();
        c.0 += 1;
        c.1 += u64::from(ta.pass);
        c.2 += u64::from(tb.pass);
    }
    if rec.n < policy.min_tasks {
        reasons.push(format!("{} common tasks < min_tasks {}", rec.n, policy.min_tasks));
    }
    if rec.n > 0 {
        rec.delta_acc = (rec.candidate_correct as f64 - rec.baseline_correct as f64) / rec.n as f64;
        rec.ci95 = newcombe_diff(rec.baseline_correct, rec.n, rec.candidate_correct, rec.n, Z95);
        if rec.delta_acc < -policy.tolerance {
            reasons.push(format!(
                "accuracy dropped by {:.1} pp (> tolerance {:.1} pp)",
                -rec.delta_acc * 100.0,
                policy.tolerance * 100.0
            ));
        }
        if rec.ci95.1 < 0.0 {
            reasons.push(format!("significant overall regression (95 % CI {:+.3}..{:+.3})", rec.ci95.0, rec.ci95.1));
        }
    }
    for (class, (n, ca, cb)) in &per_class {
        let ci = newcombe_diff(*ca, *n, *cb, *n, Z95);
        if ci.1 < 0.0 {
            rec.regressed_classes.push(class.clone());
        }
    }
    if !rec.regressed_classes.is_empty() {
        reasons.push(format!("significant regression in classes: {}", rec.regressed_classes.join(", ")));
    }
    if errors_b > errors_a {
        reasons.push(format!("candidate has more request errors ({errors_b} vs {errors_a})"));
    }
    rec.passed = reasons.is_empty();
    rec.reasons = reasons;
    rec
}

fn short(s: &str) -> &str {
    &s[..s.len().min(12)]
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use nano_bench::env::Noise;
    use nano_bench::quality::{QualityReport, TaskOutcome};
    use nano_bench::schema::Suite;

    /// A quality result whose task `i` passes iff `pass(i)`; 13 classes.
    pub fn quality_result(n: usize, pass: impl Fn(usize) -> bool) -> BenchResult {
        let classes = [
            "arith",
            "chat_simple",
            "classify",
            "date_time",
            "extract_structured",
            "json_ops",
            "math_word",
            "reasoning",
            "regex_extract",
            "summarize",
            "text_transform",
            "translate",
            "unit_convert",
        ];
        let tasks: Vec<TaskOutcome> = (0..n)
            .map(|i| TaskOutcome {
                id: format!("t{i}"),
                class: classes[i % classes.len()].into(),
                lang: if i % 2 == 0 { "ru" } else { "en" }.into(),
                split: "dev".into(),
                trap: false,
                pass: pass(i),
                detail: String::new(),
                answer: String::new(),
                latency_ms: 1.0,
                cpu_s: Some(0.1),
                prompt_tokens: None,
                completion_tokens: None,
                finish_reason: None,
                error: None,
            })
            .collect();
        let mut q = QualityReport::from_outcomes(tasks);
        q.dataset.sha256 = "d".repeat(64);
        let mut r = BenchResult::new(Suite::Quality, "quality.b0", Noise::default());
        r.quality = Some(q);
        r
    }

    #[test]
    fn identical_runs_pass() {
        let a = quality_result(52, |i| i % 3 != 0);
        let g = evaluate("inference.kv_cache_type", "f16".into(), "q8_0".into(), &a, &a.clone(), GatePolicy::default());
        assert!(g.passed, "{:?}", g.reasons);
        assert_eq!((g.lost, g.gained), (0, 0));
        assert!(g.covers("inference.kv_cache_type", &serde_json::json!("q8_0")));
        assert!(!g.covers("inference.kv_cache_type", &serde_json::json!("f16")));
    }

    #[test]
    fn drop_beyond_tolerance_fails() {
        let a = quality_result(52, |i| i % 3 != 0);
        let b = quality_result(52, |i| i % 3 != 0 && i % 7 != 1); // loses several
        let g = evaluate("inference.kv_cache_type", "f16".into(), "q8_0".into(), &a, &b, GatePolicy::default());
        assert!(!g.passed);
        assert!(g.lost > 0 && g.delta_acc < -0.02, "{g:?}");
    }

    #[test]
    fn small_or_mismatched_sets_fail() {
        let a = quality_result(10, |_| true);
        let g = evaluate("k", "a".into(), "b".into(), &a, &a.clone(), GatePolicy::default());
        assert!(!g.passed && g.reasons.iter().any(|r| r.contains("min_tasks")));
        let a = quality_result(52, |_| true);
        let mut b = quality_result(52, |_| true);
        b.quality.as_mut().unwrap().dataset.sha256 = "e".repeat(64);
        assert!(!evaluate("k", "a".into(), "b".into(), &a, &b, GatePolicy::default()).passed);
        let none = BenchResult::new(Suite::Quality, "q", Noise::default());
        assert!(!evaluate("k", "a".into(), "b".into(), &none, &none, GatePolicy::default()).passed);
    }

    #[test]
    fn class_wipeout_fails_even_within_overall_tolerance() {
        // 260 tasks: candidate loses every `arith` task that passed (20 tasks = 7.7 pp overall).
        let a = quality_result(260, |_| true);
        let b = quality_result(260, |i| i % 13 != 0);
        let lenient = GatePolicy { tolerance: 0.10, min_tasks: 26 };
        let g = evaluate("k", "a".into(), "b".into(), &a, &b, lenient);
        assert!(!g.passed);
        assert_eq!(g.regressed_classes, vec!["arith".to_string()]);
    }
}
