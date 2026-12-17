//! `adaptive` — Jafari Adaptive Neural Codec (ТЗ-3 §11.7, §12 hypothesis 10).
//!
//! No codec wins on every tensor: attention projections, MLP matrices, embeddings and norms
//! have different spectra, outliers and sensitivity. Instead of guessing, the adaptive codec
//! *measures*: it encodes the tensor with every candidate, decodes it, and scores each by
//! true stored bits and distortion — importance-weighted output error
//! (`ErrorStats::output_rel`) when calibration is present, relative Frobenius error
//! otherwise. The candidates are any `TensorCodec`s (G1 scalar/rotated, G2 vector, G3
//! low-rank/spectral/sparse and their [`crate::lowrank::Residual`] compositions); the result
//! is the Pareto front and the best candidate within the bit budget. The full menu feeds
//! [`crate::allocate`] to spread a model-wide budget across tensors.

use crate::allocate::{BitOption, TensorOptions};
use crate::metrics::{ErrorStats, compare};
use crate::{EncodeCtx, Encoded, SharedStore, TensorCodec, TensorView, decode};
use nano_core::{NanoError, NanoResult};
use serde::Serialize;

/// Which number `distortion` holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum Metric {
    /// `ErrorStats::output_rel` (calibration importance present).
    OutputRel,
    /// `ErrorStats::rel_fro`.
    RelFro,
}

/// One candidate's measured result.
#[derive(Debug, Clone, Serialize)]
pub struct CandidateReport {
    pub id: String,
    pub stored_bytes: u64,
    pub bits_per_weight: f64,
    pub distortion: f64,
    pub stats: Option<ErrorStats>,
    /// Encode/decode failure (e.g. a block size that does not tile the tensor).
    pub error: Option<String>,
}

impl CandidateReport {
    pub fn ok(&self) -> bool {
        self.error.is_none()
    }
}

/// Encode with every candidate and measure. `keep` decides which encodings are returned
/// (others are dropped right after measuring, so memory stays at ~one tensor per candidate
/// in flight).
fn measure(
    t: &TensorView<'_>,
    ctx: &EncodeCtx<'_>,
    candidates: &[Box<dyn TensorCodec>],
) -> (Metric, Vec<(CandidateReport, Option<Encoded>)>) {
    let imp = ctx.calibration.importance.filter(|i| i.len() == t.cols && t.cols > 0);
    let metric = if imp.is_some() { Metric::OutputRel } else { Metric::RelFro };
    let empty = SharedStore::default();
    let shared = ctx.shared.unwrap_or(&empty);
    let out = candidates
        .iter()
        .map(|c| {
            let id = c.id();
            let run = || -> NanoResult<(Encoded, ErrorStats)> {
                let e = c.encode(t, ctx)?;
                let back = decode(&e, shared)?;
                if back.len() != t.data.len() {
                    return Err(NanoError::Integrity(format!("{id}: decoded {} values", back.len())));
                }
                let stats = compare(t.data, &back, t.cols, imp);
                Ok((e, stats))
            };
            match run() {
                Ok((e, s)) => {
                    let d = match metric {
                        Metric::OutputRel => s.output_rel.unwrap_or(s.rel_fro),
                        Metric::RelFro => s.rel_fro,
                    };
                    let r = CandidateReport {
                        id,
                        stored_bytes: e.stored_bytes(),
                        bits_per_weight: e.bits_per_weight(),
                        distortion: d,
                        stats: Some(s),
                        error: None,
                    };
                    (r, Some(e))
                }
                Err(err) => {
                    let r = CandidateReport {
                        id,
                        stored_bytes: 0,
                        bits_per_weight: f64::NAN,
                        distortion: f64::NAN,
                        stats: None,
                        error: Some(err.to_string()),
                    };
                    (r, None)
                }
            }
        })
        .collect();
    (metric, out)
}

/// Measure every candidate (no selection).
pub fn evaluate(
    t: &TensorView<'_>,
    ctx: &EncodeCtx<'_>,
    candidates: &[Box<dyn TensorCodec>],
) -> (Metric, Vec<CandidateReport>) {
    let (metric, r) = measure(t, ctx, candidates);
    (metric, r.into_iter().map(|(r, _)| r).collect())
}

/// Indices of the successful reports on the Pareto front (fewer bits *and* lower
/// distortion is better), sorted by bits.
pub fn pareto_front(reports: &[CandidateReport]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..reports.len()).filter(|&i| reports[i].ok()).collect();
    idx.sort_by(|&a, &b| {
        reports[a]
            .stored_bytes
            .cmp(&reports[b].stored_bytes)
            .then(reports[a].distortion.total_cmp(&reports[b].distortion))
    });
    let mut front = Vec::new();
    let mut best = f64::INFINITY;
    for i in idx {
        if reports[i].distortion < best {
            best = reports[i].distortion;
            front.push(i);
        }
    }
    front
}

/// Result of [`choose`].
#[derive(Debug, Clone)]
pub struct Choice {
    pub metric: Metric,
    pub reports: Vec<CandidateReport>,
    pub pareto: Vec<usize>,
    /// Index into `reports`: the lowest distortion within the budget, or — when nothing
    /// fits — the smallest encoding (`within_budget = false`).
    pub chosen: Option<usize>,
    pub within_budget: bool,
    pub encoded: Option<Encoded>,
}

impl Choice {
    /// The measured menu as allocator options (`distortion²`, so it adds like an MSE).
    pub fn options(&self, name: &str, sensitivity: f64) -> TensorOptions {
        TensorOptions {
            name: name.to_string(),
            sensitivity,
            options: self
                .reports
                .iter()
                .filter(|r| r.ok())
                .map(|r| BitOption { bits: r.stored_bytes * 8, distortion: r.distortion * r.distortion })
                .collect(),
        }
    }
}

/// Encode `t` with every candidate and pick the best one within `ctx.target_bits`.
pub fn choose(t: &TensorView<'_>, ctx: &EncodeCtx<'_>, candidates: &[Box<dyn TensorCodec>]) -> NanoResult<Choice> {
    let (metric, results) = measure(t, ctx, candidates);
    let budget = f64::from(ctx.target_bits);
    let ok: Vec<usize> = (0..results.len()).filter(|&i| results[i].0.ok()).collect();
    let fits: Vec<usize> = ok.iter().copied().filter(|&i| results[i].0.bits_per_weight <= budget).collect();
    let chosen = if fits.is_empty() {
        ok.iter().copied().min_by(|&a, &b| results[a].0.stored_bytes.cmp(&results[b].0.stored_bytes))
    } else {
        fits.iter().copied().min_by(|&a, &b| {
            results[a]
                .0
                .distortion
                .total_cmp(&results[b].0.distortion)
                .then(results[a].0.stored_bytes.cmp(&results[b].0.stored_bytes))
        })
    };
    let mut reports = Vec::with_capacity(results.len());
    let mut encoded = None;
    for (i, (r, e)) in results.into_iter().enumerate() {
        if Some(i) == chosen {
            encoded = e;
        }
        reports.push(r);
    }
    let pareto = pareto_front(&reports);
    Ok(Choice { metric, reports, pareto, chosen, within_budget: !fits.is_empty(), encoded })
}

/// The adaptive codec: `encode` returns the chosen candidate's encoding (which is
/// self-describing, so no decoder of its own is needed).
pub struct Adaptive {
    pub candidates: Vec<Box<dyn TensorCodec>>,
}

impl std::fmt::Debug for Adaptive {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.id())
    }
}

impl TensorCodec for Adaptive {
    fn id(&self) -> String {
        let ids: Vec<String> = self.candidates.iter().map(|c| c.id()).collect();
        format!("adaptive[{}]", ids.join("|"))
    }

    fn lossless(&self) -> bool {
        // Only if whatever is chosen is lossless.
        !self.candidates.is_empty() && self.candidates.iter().all(|c| c.lossless())
    }

    fn encode(&self, t: &TensorView<'_>, ctx: &EncodeCtx<'_>) -> NanoResult<Encoded> {
        let c = choose(t, ctx, &self.candidates)?;
        c.encoded.ok_or_else(|| {
            let why: Vec<String> =
                c.reports.iter().filter_map(|r| r.error.as_ref().map(|e| format!("{}: {e}", r.id))).collect();
            NanoError::Unsupported(format!("adaptive: no candidate could encode {} ({})", t.name, why.join("; ")))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::Rng;
    use crate::lowrank::{FactorStore, LowRank, RankRule, Residual};
    use crate::raw::Raw;
    use crate::spectral::Spectral;
    use crate::{Calibration, decode as decode_any};
    use nano_tensor::DType;

    fn candidates() -> Vec<Box<dyn TensorCodec>> {
        vec![
            Box::new(Raw { dtype: DType::BF16 }),
            Box::new(Spectral::rtn(2, 32)),
            Box::new(Spectral::rtn(4, 32)),
            Box::new(Spectral::rtn(8, 32)),
            Box::new(LowRank::new(RankRule::TargetBits, FactorStore::F16)),
            Box::new(Residual {
                base: Box::new(LowRank::new(RankRule::Fixed(2), FactorStore::F16)),
                correction: Box::new(Spectral::rtn(2, 32)),
                base_bits: 1.0,
            }),
            // Fails on 48 columns (WHT needs power-of-two blocks dividing cols): must be reported, not fatal.
            Box::new(Spectral { transform: crate::spectral::Transform::Wht, block: 32, keep: 32, bits: 4 }),
        ]
    }

    fn low_rank_plus_noise(m: usize, n: usize) -> Vec<f32> {
        let mut rng = Rng::new(9);
        let x: Vec<f64> = (0..m * 2).map(|_| rng.normal()).collect();
        let y: Vec<f64> = (0..2 * n).map(|_| rng.normal()).collect();
        (0..m * n)
            .map(|p| {
                let (i, j) = (p / n, p % n);
                (x[i * 2] * y[j] + x[i * 2 + 1] * y[n + j] + 0.02 * rng.normal()) as f32
            })
            .collect()
    }

    #[test]
    fn picks_best_within_budget_and_reports_pareto() {
        let (m, n) = (64, 48);
        let w = low_rank_plus_noise(m, n);
        let shape = [m as u64, n as u64];
        let t = TensorView::new("w", &shape, &w).unwrap();
        let cands = candidates();
        let ctx = EncodeCtx { target_bits: 5.0, ..Default::default() };
        let c = choose(&t, &ctx, &cands).unwrap();
        assert_eq!(c.metric, Metric::RelFro);
        assert!(c.within_budget);
        let chosen = &c.reports[c.chosen.unwrap()];
        assert!(chosen.bits_per_weight <= 5.0);
        for r in c.reports.iter().filter(|r| r.ok() && r.bits_per_weight <= 5.0) {
            assert!(chosen.distortion <= r.distortion);
        }
        // The chosen encoding decodes to what was measured.
        let back = decode_any(c.encoded.as_ref().unwrap(), &SharedStore::default()).unwrap();
        assert!((compare(&w, &back, n, None).rel_fro - chosen.distortion).abs() < 1e-12);
        assert!(c.reports.last().unwrap().error.is_some());
        // Pareto front: bits strictly up, distortion strictly down; every report dominated by one on it.
        let front: Vec<&CandidateReport> = c.pareto.iter().map(|&i| &c.reports[i]).collect();
        assert!(front.windows(2).all(|w| w[0].stored_bytes <= w[1].stored_bytes && w[0].distortion > w[1].distortion));
        for r in c.reports.iter().filter(|r| r.ok()) {
            assert!(front.iter().any(|f| f.stored_bytes <= r.stored_bytes && f.distortion <= r.distortion));
        }
        // Budget below every candidate → smallest one, flagged.
        let tiny = choose(&t, &EncodeCtx { target_bits: 0.01, ..Default::default() }, &cands).unwrap();
        assert!(!tiny.within_budget);
        let opts = c.options("w", 1.0);
        assert_eq!(opts.options.len(), c.reports.iter().filter(|r| r.ok()).count());
    }

    #[test]
    fn calibration_switches_to_output_error() {
        let (m, n) = (16, 64);
        let mut rng = Rng::new(3);
        let w: Vec<f32> = (0..m * n).map(|_| rng.normal() as f32).collect();
        let shape = [m as u64, n as u64];
        let t = TensorView::new("w", &shape, &w).unwrap();
        let imp: Vec<f32> = (0..n).map(|j| if j < 8 { 100.0 } else { 0.01 }).collect();
        let ctx = EncodeCtx {
            target_bits: 16.0,
            calibration: Calibration { importance: Some(&imp), hessian: None },
            ..Default::default()
        };
        let cands: Vec<Box<dyn TensorCodec>> = vec![Box::new(Spectral::rtn(3, 32)), Box::new(Spectral::rtn(6, 32))];
        let (metric, reports) = evaluate(&t, &ctx, &cands);
        assert_eq!(metric, Metric::OutputRel);
        assert_eq!(reports[0].distortion, reports[0].stats.unwrap().output_rel.unwrap());
        let a = Adaptive { candidates: cands };
        let e = a.encode(&t, &ctx).unwrap();
        assert_eq!(e.params["bits"], 6, "lower error wins within budget");
    }
}
