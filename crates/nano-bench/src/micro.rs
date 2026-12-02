//! In-process micro-benchmark harness (suite `micro`, BENCHMARK_PLAN §4).
//!
//! Protocol: warm-up for a fixed time, then `rounds` rounds of `iters` timed calls each.
//! Calls faster than ~1 µs are timed in batches (one `Instant` pair per batch) so timer
//! overhead does not dominate; percentiles then describe batch means and the result says so.
//! Round means feed the CV used for the noisy flag (stable even when single calls have tails).

use crate::schema::{Better, Metric, MetricDef};
use crate::stats::Summary;
use serde::{Deserialize, Serialize};
use std::hint::black_box;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MicroConfig {
    pub warmup: Duration,
    pub rounds: u32,
    pub iters_per_round: u32,
}

impl Default for MicroConfig {
    fn default() -> Self {
        MicroConfig { warmup: Duration::from_millis(200), rounds: 10, iters_per_round: 200 }
    }
}

/// Outcome of one micro benchmark.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MicroOutcome {
    pub name: String,
    /// Calls per timed sample (1 = every call timed individually).
    pub batch: u32,
    /// Per-call latency, ns (p50/p95/p99 over samples).
    pub per_call_ns: Summary,
    /// Mean per-call latency of each round, ns (CV source).
    pub round_means_ns: Vec<f64>,
    pub round_cv: f64,
}

impl MicroOutcome {
    pub fn metric(&self, cv_threshold: f64) -> Metric {
        let mut m = Metric::new(MetricDef::OpLatency, "ns", Better::Lower, self.round_means_ns.clone(), cv_threshold);
        // Report call-level percentiles alongside round statistics.
        m.summary.p95 = self.per_call_ns.p95;
        m.summary.p99 = self.per_call_ns.p99;
        m
    }
}

/// Run `f` under the protocol.
pub fn run<F: FnMut() -> R, R>(name: &str, cfg: MicroConfig, mut f: F) -> MicroOutcome {
    // Warm-up and calibration.
    let start = Instant::now();
    let mut calls: u64 = 0;
    while start.elapsed() < cfg.warmup || calls < 10 {
        black_box(f());
        calls += 1;
    }
    let per_call = start.elapsed().as_nanos() as f64 / calls as f64;
    let batch = if per_call < 1_000.0 { ((1_000.0 / per_call.max(1.0)).ceil() as u32).clamp(1, 10_000) } else { 1 };

    let mut samples = Vec::with_capacity((cfg.rounds * cfg.iters_per_round) as usize);
    let mut round_means = Vec::with_capacity(cfg.rounds as usize);
    for _ in 0..cfg.rounds {
        let mut sum = 0.0;
        for _ in 0..cfg.iters_per_round {
            let t = Instant::now();
            for _ in 0..batch {
                black_box(f());
            }
            let ns = t.elapsed().as_nanos() as f64 / batch as f64;
            samples.push(ns);
            sum += ns;
        }
        round_means.push(sum / cfg.iters_per_round as f64);
    }
    let rs = Summary::of(&round_means);
    MicroOutcome {
        name: name.to_string(),
        batch,
        per_call_ns: Summary::of(&samples),
        round_means_ns: round_means,
        round_cv: rs.cv,
    }
}

/// A registered micro benchmark.
pub struct MicroCase {
    pub name: &'static str,
    pub run: fn(MicroConfig) -> MicroOutcome,
}

impl std::fmt::Debug for MicroCase {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MicroCase").field("name", &self.name).finish()
    }
}

/// Built-in cases. Algorithmic Engine operations register here in Phase 3.
pub fn builtin() -> Vec<MicroCase> {
    use crate::checker;
    use crate::dataset::{Check, Split, Task};
    use nano_core::{Language, TaskClass};

    fn task(check: Check, expected: &str) -> Task {
        Task {
            id: "micro".into(),
            suite: "micro".into(),
            split: Split::Dev,
            class: TaskClass::Arith,
            lang: Language::Ru,
            input: String::new(),
            context: None,
            expected: expected.into(),
            check,
            trap: false,
            tags: vec![],
            collection: None,
            sources: vec![],
            reference: None,
        }
    }

    vec![
        MicroCase {
            name: "core.key_text",
            run: |c| run("core.key_text", c, || nano_core::normalize::key_text("  Ёлка ЗЕЛЁНАЯ, Привет МИР  Hello  ")),
        },
        MicroCase {
            name: "check.numeric",
            run: |c| {
                let t = task(Check::Numeric { tolerance: 0.0 }, "391");
                run("check.numeric", c, || checker::check(&t, &checker::Answer::Text("17 * 23 = 391")).pass)
            },
        },
        MicroCase {
            name: "check.exact",
            run: |c| {
                let t = task(Check::Exact { case_sensitive: false }, "alarm");
                run("check.exact", c, || checker::check(&t, &checker::Answer::Text("**Alarm.**")).pass)
            },
        },
        MicroCase {
            name: "check.choice",
            run: |c| {
                let opts = ["positive", "negative", "neutral"].iter().map(|s| s.to_string()).collect();
                let t = task(Check::Choice { options: opts }, "negative");
                run("check.choice", c, || checker::check(&t, &checker::Answer::Text("The sentiment is negative.")).pass)
            },
        },
        MicroCase {
            name: "check.json_equal",
            run: |c| {
                let t = task(
                    Check::JsonEqual { ignore_extra_keys: false, normalize_strings: true, unordered_arrays: false },
                    r#"{"name":"Айгерим","email":"a@example.kz","city":"Алматы"}"#,
                );
                let ans = r#"Вот: {"city":"Алматы","email":"a@example.kz","name":"Айгерим"}"#;
                run("check.json_equal", c, || checker::check(&t, &checker::Answer::Text(ans)).pass)
            },
        },
        MicroCase {
            name: "check.regex",
            run: |c| {
                let t = task(Check::Regex { pattern: r"^\d{4}-\d{2}-\d{2}$".into() }, "");
                run("check.regex", c, || checker::check(&t, &checker::Answer::Text("2026-03-09")).pass)
            },
        },
        MicroCase {
            name: "sampler.read_tree_self",
            run: |c| {
                let me = std::process::id();
                let c = MicroConfig { iters_per_round: c.iters_per_round.min(20), ..c };
                run("sampler.read_tree_self", c, || crate::sampler::read_tree(me).0.rss_kib)
            },
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn harness_measures_something() {
        let cfg = MicroConfig { warmup: Duration::from_millis(5), rounds: 3, iters_per_round: 20 };
        let o = run("sum", cfg, || (0..100u64).sum::<u64>());
        assert_eq!(o.round_means_ns.len(), 3);
        assert!(o.per_call_ns.median > 0.0);
        assert!(o.batch >= 1);
    }

    #[test]
    fn builtin_cases_run() {
        let cfg = MicroConfig { warmup: Duration::from_millis(1), rounds: 2, iters_per_round: 3 };
        for case in builtin() {
            let o = (case.run)(cfg);
            assert_eq!(o.name, case.name);
        }
    }
}
