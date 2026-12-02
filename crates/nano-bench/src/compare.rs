//! `compare`: two result files → per-metric verdict with noise bands (BENCHMARK_PLAN §7).
//!
//! A change is **significant** only if all hold:
//! 1. |Δ| exceeds the noise band `max(min_effect, cv_k · max(CV_a, CV_b))`;
//! 2. when both sides have ≥ 2 samples, the 95 % bootstrap CI of the median difference
//!    excludes 0.
//!
//! Otherwise the verdict is `no_significant_change`. Results measured under different
//! conditions (profile, runtime build, model sha256, dataset) are flagged as not
//! comparable (BENCHMARK_PLAN §1.3) — the numbers are still printed.

use crate::schema::{BenchResult, Better};
use crate::stats::{Z95, bootstrap_median_diff_ci, newcombe_diff};
use serde::{Deserialize, Serialize};

/// Samples per side needed for a significance verdict on a metric (single values such as
/// a peak or a total get `InsufficientData`; quality is compared by Newcombe instead).
pub const MIN_SAMPLES: usize = 3;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CompareConfig {
    /// Minimum relative effect regarded as real (BENCHMARK_PLAN §7: 3 % for speed/memory).
    pub min_effect: f64,
    /// Multiplier of the larger CV that forms the noise band.
    pub cv_k: f64,
    pub bootstrap_iters: usize,
    pub seed: u64,
}

impl Default for CompareConfig {
    fn default() -> Self {
        CompareConfig { min_effect: 0.03, cv_k: 2.0, bootstrap_iters: 5000, seed: 0x5eed }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    Improved,
    Regressed,
    NoSignificantChange,
    InsufficientData,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetricDelta {
    pub metric: String,
    pub unit: String,
    pub a_median: f64,
    pub b_median: f64,
    pub delta_rel: f64,
    pub band_rel: f64,
    pub ci95_abs: Option<(f64, f64)>,
    pub verdict: Verdict,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QualityDelta {
    pub group: String,
    pub a_correct: u64,
    pub a_n: u64,
    pub b_correct: u64,
    pub b_n: u64,
    pub delta_acc: f64,
    pub ci95: (f64, f64),
    pub verdict: Verdict,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Comparison {
    pub a: String,
    pub b: String,
    pub comparable: bool,
    pub warnings: Vec<String>,
    pub metrics: Vec<MetricDelta>,
    pub quality: Vec<QualityDelta>,
}

/// Compare `b` (new) against `a` (baseline).
pub fn compare(a: &BenchResult, b: &BenchResult, cfg: &CompareConfig) -> Comparison {
    let mut warnings = Vec::new();
    if a.suite != b.suite {
        warnings.push(format!("different suites: {} vs {}", a.suite.as_str(), b.suite.as_str()));
    }
    if a.profile.id != b.profile.id || a.profile.mem_limit_mib != b.profile.mem_limit_mib {
        warnings.push(format!("different profiles: {:?} vs {:?}", a.profile.id, b.profile.id));
    }
    let build = |r: &BenchResult| r.runtime.as_ref().and_then(|x| x.build.clone());
    if build(a) != build(b) {
        warnings.push(format!("different runtime builds: {:?} vs {:?}", build(a), build(b)));
    }
    let sha = |r: &BenchResult| r.model.as_ref().and_then(|m| m.sha256.clone());
    if sha(a) != sha(b) {
        warnings.push("different model sha256".into());
    }
    let ds = |r: &BenchResult| r.quality.as_ref().map(|q| q.dataset.sha256.clone());
    if ds(a) != ds(b) {
        warnings.push("different dataset sha256".into());
    }
    if a.noisy || b.noisy {
        warnings.push(format!("noisy input: a={} b={} (verdicts are less reliable)", a.noisy, b.noisy));
    }

    let mut metrics = Vec::new();
    for (name, ma) in &a.metrics {
        let Some(mb) = b.metrics.get(name) else { continue };
        let (am, bm) = (ma.summary.median, mb.summary.median);
        let delta_rel = if am != 0.0 { (bm - am) / am.abs() } else { 0.0 };
        // Without ≥ MIN_SAMPLES per side there is no noise estimate: report Δ, no verdict.
        if ma.summary.n < MIN_SAMPLES || mb.summary.n < MIN_SAMPLES || am == 0.0 {
            metrics.push(MetricDelta {
                metric: name.clone(),
                unit: ma.unit.clone(),
                a_median: am,
                b_median: bm,
                delta_rel,
                band_rel: 0.0,
                ci95_abs: None,
                verdict: Verdict::InsufficientData,
            });
            continue;
        }
        let band_rel = cfg.min_effect.max(cfg.cv_k * ma.summary.cv.max(mb.summary.cv));
        let ci = bootstrap_median_diff_ci(&ma.samples, &mb.samples, cfg.bootstrap_iters, cfg.seed);
        let ci_excludes_zero = ci.is_some_and(|(lo, hi)| lo > 0.0 || hi < 0.0);
        let verdict = if delta_rel.abs() <= band_rel || !ci_excludes_zero {
            Verdict::NoSignificantChange
        } else {
            let up = delta_rel > 0.0;
            match (ma.better, up) {
                (Better::Higher, true) | (Better::Lower, false) => Verdict::Improved,
                _ => Verdict::Regressed,
            }
        };
        metrics.push(MetricDelta {
            metric: name.clone(),
            unit: ma.unit.clone(),
            a_median: am,
            b_median: bm,
            delta_rel,
            band_rel,
            ci95_abs: ci,
            verdict,
        });
    }

    let mut quality = Vec::new();
    if let (Some(qa), Some(qb)) = (&a.quality, &b.quality) {
        let mut groups = vec![("overall".to_string(), qa.overall.clone(), qb.overall.clone())];
        for (k, sa) in &qa.by_class {
            if let Some(sb) = qb.by_class.get(k) {
                groups.push((format!("class:{k}"), sa.clone(), sb.clone()));
            }
        }
        for (g, sa, sb) in groups {
            let ci = newcombe_diff(sa.correct, sa.n, sb.correct, sb.n, Z95);
            let verdict = if sa.n == 0 || sb.n == 0 {
                Verdict::InsufficientData
            } else if ci.0 > 0.0 {
                Verdict::Improved
            } else if ci.1 < 0.0 {
                Verdict::Regressed
            } else {
                Verdict::NoSignificantChange
            };
            quality.push(QualityDelta {
                group: g,
                a_correct: sa.correct,
                a_n: sa.n,
                b_correct: sb.correct,
                b_n: sb.n,
                delta_acc: sb.accuracy - sa.accuracy,
                ci95: ci,
                verdict,
            });
        }
    }

    Comparison {
        a: a.name.clone(),
        b: b.name.clone(),
        comparable: warnings.iter().all(|w| w.starts_with("noisy")),
        warnings,
        metrics,
        quality,
    }
}

impl Comparison {
    /// Plain-text table for the terminal.
    pub fn render(&self) -> String {
        let mut s = String::new();
        s.push_str(&format!("A = {}\nB = {}\n", self.a, self.b));
        if !self.comparable {
            s.push_str("NOT COMPARABLE (conditions differ):\n");
        }
        for w in &self.warnings {
            s.push_str(&format!("  ! {w}\n"));
        }
        s.push_str(&format!(
            "{:<34} {:>12} {:>12} {:>8} {:>7}  verdict\n",
            "metric", "A median", "B median", "Δ%", "band%"
        ));
        for m in &self.metrics {
            s.push_str(&format!(
                "{:<34} {:>12.3} {:>12.3} {:>+8.1} {:>7.1}  {:?}\n",
                format!("{} [{}]", m.metric, m.unit),
                m.a_median,
                m.b_median,
                m.delta_rel * 100.0,
                m.band_rel * 100.0,
                m.verdict
            ));
        }
        for q in &self.quality {
            s.push_str(&format!(
                "{:<34} {:>5}/{:<6} {:>5}/{:<6} {:>+8.1}  CI [{:+.3}, {:+.3}]  {:?}\n",
                q.group,
                q.a_correct,
                q.a_n,
                q.b_correct,
                q.b_n,
                q.delta_acc * 100.0,
                q.ci95.0,
                q.ci95.1,
                q.verdict
            ));
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::Noise;
    use crate::schema::{Metric, MetricDef, Suite};

    fn result(samples: Vec<f64>) -> BenchResult {
        let mut r = BenchResult::new(Suite::Runtime, "r", Noise::default());
        r.put("tg_tps", Metric::new(MetricDef::DecodeTps, "tok/s", Better::Higher, samples, 0.05));
        r
    }

    #[test]
    fn small_delta_inside_band_is_no_change() {
        let a = result(vec![100.0, 101.0, 99.0, 100.5, 99.5]);
        let b = result(vec![101.0, 102.0, 100.0, 101.5, 100.5]);
        let c = compare(&a, &b, &CompareConfig::default());
        assert_eq!(c.metrics[0].verdict, Verdict::NoSignificantChange);
        assert!(c.comparable);
    }

    #[test]
    fn clear_improvement_and_regression() {
        let a = result(vec![100.0, 101.0, 99.0, 100.5, 99.5]);
        let b = result(vec![120.0, 121.0, 119.0, 120.5, 119.5]);
        assert_eq!(compare(&a, &b, &CompareConfig::default()).metrics[0].verdict, Verdict::Improved);
        assert_eq!(compare(&b, &a, &CompareConfig::default()).metrics[0].verdict, Verdict::Regressed);
    }

    #[test]
    fn noisy_samples_widen_the_band() {
        let a = result(vec![80.0, 120.0, 90.0, 110.0, 100.0]);
        let b = result(vec![95.0, 135.0, 105.0, 125.0, 115.0]); // +15 % but CV ≈ 16 %
        assert_eq!(compare(&a, &b, &CompareConfig::default()).metrics[0].verdict, Verdict::NoSignificantChange);
    }

    #[test]
    fn single_values_get_no_verdict() {
        let a = result(vec![500.0]);
        let b = result(vec![400.0]);
        let m = &compare(&a, &b, &CompareConfig::default()).metrics[0];
        assert_eq!(m.verdict, Verdict::InsufficientData);
        assert!((m.delta_rel + 0.2).abs() < 1e-12);
    }

    #[test]
    fn different_models_are_flagged() {
        let mut a = result(vec![1.0, 1.0]);
        let mut b = result(vec![1.0, 1.0]);
        a.model = Some(crate::schema::ModelInfo { sha256: Some("aa".into()), ..Default::default() });
        b.model = Some(crate::schema::ModelInfo { sha256: Some("bb".into()), ..Default::default() });
        assert!(!compare(&a, &b, &CompareConfig::default()).comparable);
    }
}
