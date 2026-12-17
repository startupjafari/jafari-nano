//! **Jafari Adaptive Fusion** (experimental): search per-block merge coefficients against a
//! measured objective.
//!
//! A fixed recipe (one λ or `t` for the whole model) ignores that layers change
//! differently during fine-tuning. Adaptive Fusion splits the stack into blocks (contiguous
//! layer groups, optionally attention vs the rest, plus the non-layer tensors), gives each
//! block its own coefficient, and searches the coefficients with a fixed budget of
//! evaluations. Every candidate is a real merge (streamed to disk, validated) scored by an
//! [`Evaluator`] — perplexity, KL to a reference, task accuracy — that the caller supplies;
//! this crate has no runtime, so it does not judge quality by itself.
//!
//! Strategies: coordinate search (try `±step` per block, accept improvements, halve the
//! step when a full pass fails) and a (1+λ) evolution strategy with Gaussian mutations and
//! step decay. Both are deterministic for a seed; every evaluated candidate is reported.
//!
//! Status: experimental. The search finds the optimum of whatever the evaluator measures;
//! with a small evaluation set it can overfit that set. Treat the result as a candidate
//! for a held-out evaluation, not as a proven better model.

use crate::merge::{MergeMethod, MergeOptions, MergeSpec, merge_with};
use crate::model::FusionModel;
use crate::names::Family;
use crate::provenance::{FileHash, hash_model_files};
use crate::schedule::{Override, ParamValue, Scheduled, TensorFilter};
use crate::stats::Rng;
use nano_core::{NanoError, NanoResult};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Scores a model directory. Higher-is-better or lower-is-better is decided by the
/// objective weights, not by the evaluator.
pub trait Evaluator {
    fn score(&self, model_dir: &Path) -> NanoResult<BTreeMap<String, f64>>;
}

/// `objective = Σ weight × metric`, maximized (use a negative weight to minimize).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObjectiveTerm {
    pub metric: String,
    pub weight: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "strategy", rename_all = "snake_case")]
pub enum SearchStrategy {
    Coordinate { step: f64, min_step: f64 },
    Evolution { population: usize, sigma: f64, decay: f64 },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdaptiveSpec {
    /// The recipe whose coefficient is searched: SLERP `t`, Linear (two inputs: the second
    /// input's weight, the first gets `1 − c`), Task Arithmetic λ (all inputs), TIES/DARE λ.
    pub template: MergeSpec,
    /// Number of contiguous layer groups.
    pub layer_groups: u64,
    /// Separate coefficients for attention and the rest of each group.
    pub split_attention: bool,
    pub init: f64,
    pub bounds: [f64; 2],
    /// Maximum number of evaluated candidates (including the initial one).
    pub budget: usize,
    pub strategy: SearchStrategy,
    pub objective: Vec<ObjectiveTerm>,
    pub seed: u64,
    /// Keep every candidate's directory (otherwise only the best survives).
    pub keep_candidates: bool,
}

/// One searched coefficient and the tensors it governs (`None` — the fallback block:
/// tensors outside layers, i.e. embeddings, final norm, LM head).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Block {
    pub name: String,
    pub filter: Option<TensorFilter>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Candidate {
    pub index: usize,
    pub coefficients: Vec<f64>,
    pub metrics: BTreeMap<String, f64>,
    pub objective: Option<f64>,
    pub elapsed_ms: u64,
    pub error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdaptiveReport {
    pub experimental: bool,
    pub blocks: Vec<Block>,
    pub strategy: SearchStrategy,
    pub budget: usize,
    pub candidates: Vec<Candidate>,
    pub initial_objective: Option<f64>,
    pub best: usize,
    pub best_objective: f64,
    pub best_coefficients: Vec<f64>,
    pub best_dir: PathBuf,
}

/// Blocks for a model with `num_layers` layers.
pub fn make_blocks(num_layers: u64, groups: u64, split_attention: bool) -> Vec<Block> {
    let g = groups.clamp(1, num_layers.max(1));
    let mut out = Vec::new();
    for i in 0..g {
        let (a, b) = (i * num_layers / g, (i + 1) * num_layers / g);
        if a == b {
            continue;
        }
        if split_attention {
            out.push(Block {
                name: format!("layers_{a}_{b}_attention"),
                filter: Some(TensorFilter {
                    family: Some(Family::Attention),
                    layers: Some([a, b]),
                    ..Default::default()
                }),
            });
            out.push(Block {
                name: format!("layers_{a}_{b}_rest"),
                filter: Some(TensorFilter { layers: Some([a, b]), ..Default::default() }),
            });
        } else {
            out.push(Block {
                name: format!("layers_{a}_{b}"),
                filter: Some(TensorFilter { layers: Some([a, b]), ..Default::default() }),
            });
        }
    }
    out.push(Block { name: "non_layer".into(), filter: None });
    out
}

fn param(blocks: &[Block], coeffs: &[f64], f: impl Fn(f64) -> f64) -> Scheduled {
    let mut fallback = 0.0;
    let mut overrides = Vec::new();
    for (b, &c) in blocks.iter().zip(coeffs) {
        match &b.filter {
            Some(filter) => overrides.push(Override { filter: filter.clone(), value: ParamValue::Const(f(c)) }),
            None => fallback = f(c),
        }
    }
    Scheduled { value: ParamValue::Const(fallback), overrides }
}

/// The template with per-block coefficients applied.
pub fn apply_coefficients(template: &MergeSpec, blocks: &[Block], coeffs: &[f64]) -> NanoResult<MergeSpec> {
    if coeffs.len() != blocks.len() {
        return Err(NanoError::InvalidInput(format!("{} coefficients for {} blocks", coeffs.len(), blocks.len())));
    }
    let mut spec = template.clone();
    let n = spec.inputs.len();
    match &mut spec.method {
        MergeMethod::Slerp { t } => *t = param(blocks, coeffs, |c| c),
        MergeMethod::Linear { weights, .. } if n == 2 => {
            *weights = vec![param(blocks, coeffs, |c| 1.0 - c), param(blocks, coeffs, |c| c)];
        }
        MergeMethod::TaskArithmetic { lambdas } => *lambdas = vec![param(blocks, coeffs, |c| c); n],
        MergeMethod::Ties { lambda, .. } | MergeMethod::Dare { lambda, .. } => *lambda = param(blocks, coeffs, |c| c),
        other => {
            return Err(NanoError::Unsupported(format!(
                "adaptive fusion supports SLERP, two-input Linear, Task Arithmetic, TIES and DARE, not {}",
                other.kind().as_str()
            )));
        }
    }
    spec.validate()?;
    Ok(spec)
}

struct Search<'a> {
    spec: &'a AdaptiveSpec,
    blocks: &'a [Block],
    evaluator: &'a dyn Evaluator,
    work_dir: &'a Path,
    hashes: Vec<Vec<FileHash>>,
    candidates: Vec<Candidate>,
    seen: HashMap<Vec<i64>, f64>,
    best: Option<(usize, f64, PathBuf)>,
}

impl Search<'_> {
    fn key(c: &[f64]) -> Vec<i64> {
        c.iter().map(|x| (x * 1e9).round() as i64).collect()
    }

    fn budget_left(&self) -> bool {
        self.candidates.len() < self.spec.budget
    }

    /// Evaluate (or recall) a coefficient vector; returns its objective (−∞ on failure).
    fn eval(&mut self, coeffs: &[f64]) -> NanoResult<f64> {
        if let Some(&v) = self.seen.get(&Self::key(coeffs)) {
            return Ok(v);
        }
        let index = self.candidates.len();
        let dir = self.work_dir.join(format!("candidate-{index:03}"));
        let t = Instant::now();
        let mut cand = Candidate {
            index,
            coefficients: coeffs.to_vec(),
            metrics: BTreeMap::new(),
            objective: None,
            elapsed_ms: 0,
            error: None,
        };
        let outcome = (|| -> NanoResult<(BTreeMap<String, f64>, f64)> {
            let spec = apply_coefficients(&self.spec.template, self.blocks, coeffs)?;
            let opts = MergeOptions {
                input_hashes: Some(self.hashes.clone()),
                experimental: true,
                extra_provenance: Some(serde_json::json!({
                    "jafari_adaptive_fusion": {
                        "status": "experimental",
                        "candidate": index,
                        "blocks": self.blocks.iter().map(|b| b.name.clone()).collect::<Vec<_>>(),
                        "coefficients": coeffs,
                        "objective": self.spec.objective,
                    }
                })),
                ..MergeOptions::default()
            };
            merge_with(&spec, &dir, &opts)?;
            let metrics = self.evaluator.score(&dir)?;
            let mut obj = 0.0;
            for term in &self.spec.objective {
                let v = metrics.get(&term.metric).copied().ok_or_else(|| {
                    NanoError::InvalidInput(format!("evaluator returned no metric `{}`", term.metric))
                })?;
                obj += term.weight * v;
            }
            if !obj.is_finite() {
                return Err(NanoError::InvalidInput(format!("objective is {obj}")));
            }
            Ok((metrics, obj))
        })();
        cand.elapsed_ms = t.elapsed().as_millis() as u64;
        let obj = match outcome {
            Ok((metrics, obj)) => {
                cand.metrics = metrics;
                cand.objective = Some(obj);
                obj
            }
            Err(e) => {
                cand.error = Some(e.to_string());
                f64::NEG_INFINITY
            }
        };
        let improves = self.best.as_ref().is_none_or(|b| obj > b.1) && obj.is_finite();
        if improves {
            if let Some((_, _, old)) = self.best.take()
                && !self.spec.keep_candidates
            {
                let _ = std::fs::remove_dir_all(old);
            }
            self.best = Some((index, obj, dir));
        } else if !self.spec.keep_candidates {
            let _ = std::fs::remove_dir_all(&dir);
        }
        self.seen.insert(Self::key(coeffs), obj);
        self.candidates.push(cand);
        Ok(obj)
    }

    fn clamp(&self, x: f64) -> f64 {
        x.clamp(self.spec.bounds[0], self.spec.bounds[1])
    }

    fn coordinate(&mut self, step: f64, min_step: f64) -> NanoResult<()> {
        let mut x = vec![self.clamp(self.spec.init); self.blocks.len()];
        let mut fx = self.eval(&x)?;
        let mut step = step;
        while self.budget_left() && step >= min_step {
            let mut improved = false;
            'blocks: for b in 0..x.len() {
                for dir in [1.0, -1.0] {
                    if !self.budget_left() {
                        break 'blocks;
                    }
                    let mut y = x.clone();
                    y[b] = self.clamp(x[b] + dir * step);
                    if y[b] == x[b] {
                        continue;
                    }
                    let fy = self.eval(&y)?;
                    if fy > fx {
                        x = y;
                        fx = fy;
                        improved = true;
                        break;
                    }
                }
            }
            if !improved {
                step /= 2.0;
            }
        }
        Ok(())
    }

    fn evolution(&mut self, population: usize, sigma: f64, decay: f64) -> NanoResult<()> {
        let mut rng = Rng::new(self.spec.seed);
        let mut parent = vec![self.clamp(self.spec.init); self.blocks.len()];
        let mut fp = self.eval(&parent)?;
        let mut sigma = sigma;
        let mut stale = 0;
        while self.budget_left() && stale < 3 * self.spec.budget.max(1) {
            let before = self.candidates.len();
            let mut best_child: Option<(Vec<f64>, f64)> = None;
            for _ in 0..population.max(1) {
                if !self.budget_left() {
                    break;
                }
                let child: Vec<f64> = parent.iter().map(|&p| self.clamp(p + sigma * rng.gaussian())).collect();
                let fc = self.eval(&child)?;
                if best_child.as_ref().is_none_or(|b| fc > b.1) {
                    best_child = Some((child, fc));
                }
            }
            // Children that were all cache hits do not consume budget; stop eventually.
            stale = if self.candidates.len() == before { stale + 1 } else { 0 };
            match best_child {
                Some((c, fc)) if fc > fp => {
                    parent = c;
                    fp = fc;
                }
                _ => sigma *= decay,
            }
        }
        Ok(())
    }
}

/// Run the search. Candidates are merged into `work_dir/candidate-NNN`; the best one is
/// kept (all of them with `keep_candidates`), and the report is also written to
/// `work_dir/adaptive_report.json`.
pub fn adaptive_fusion(spec: &AdaptiveSpec, evaluator: &dyn Evaluator, work_dir: &Path) -> NanoResult<AdaptiveReport> {
    if spec.budget == 0 {
        return Err(NanoError::InvalidInput("evaluation budget must be > 0".into()));
    }
    if spec.objective.is_empty() {
        return Err(NanoError::InvalidInput("objective has no terms".into()));
    }
    let [lo, hi] = spec.bounds;
    if !(lo.is_finite() && hi.is_finite() && lo < hi) {
        return Err(NanoError::InvalidInput(format!("bounds {lo}..{hi}")));
    }
    match spec.strategy {
        SearchStrategy::Coordinate { step, min_step } if !(step > 0.0 && min_step > 0.0) => {
            return Err(NanoError::InvalidInput("coordinate steps must be > 0".into()));
        }
        SearchStrategy::Evolution { sigma, decay, .. } if !(sigma > 0.0 && decay > 0.0 && decay < 1.0) => {
            return Err(NanoError::InvalidInput("evolution needs sigma > 0 and decay in (0, 1)".into()));
        }
        _ => {}
    }
    spec.template.validate()?;
    let reference = spec.template.base.as_ref().unwrap_or(&spec.template.inputs[0]);
    let num_layers = FusionModel::open(reference)?.num_layers();
    let blocks = make_blocks(num_layers, spec.layer_groups, spec.split_attention);
    // Validate the coefficient mapping before spending any evaluation.
    apply_coefficients(&spec.template, &blocks, &vec![spec.init.clamp(lo, hi); blocks.len()])?;
    std::fs::create_dir_all(work_dir)?;
    let mut hashes = Vec::new();
    if let Some(b) = &spec.template.base {
        hashes.push(hash_model_files(b)?);
    }
    for p in &spec.template.inputs {
        hashes.push(hash_model_files(p)?);
    }
    let mut s = Search {
        spec,
        blocks: &blocks,
        evaluator,
        work_dir,
        hashes,
        candidates: Vec::new(),
        seen: HashMap::new(),
        best: None,
    };
    match spec.strategy {
        SearchStrategy::Coordinate { step, min_step } => s.coordinate(step, min_step)?,
        SearchStrategy::Evolution { population, sigma, decay } => s.evolution(population, sigma, decay)?,
    }
    let Some((best, best_objective, best_dir)) = s.best.clone() else {
        let errors: Vec<String> = s.candidates.iter().filter_map(|c| c.error.clone()).take(3).collect();
        return Err(NanoError::Backend {
            backend: "adaptive_fusion".into(),
            message: format!("no candidate could be merged and scored: {errors:?}"),
        });
    };
    let report = AdaptiveReport {
        experimental: true,
        blocks: blocks.clone(),
        strategy: spec.strategy.clone(),
        budget: spec.budget,
        initial_objective: s.candidates.first().and_then(|c| c.objective),
        best_coefficients: s.candidates[best].coefficients.clone(),
        candidates: s.candidates,
        best,
        best_objective,
        best_dir,
    };
    let text = serde_json::to_vec_pretty(&report).map_err(|e| NanoError::Internal(e.to_string()))?;
    std::fs::write(work_dir.join("adaptive_report.json"), text)?;
    Ok(report)
}
