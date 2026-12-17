//! Functional layer analysis: measurable statistics of task vectors `τ_i = θ_i − θ_base`.
//!
//! Nothing here claims what a layer "does". The numbers are the ones merge methods are
//! sensitive to:
//! - **relative norm** `‖τ‖ / ‖θ_base‖` — how far fine-tuning moved a tensor; DARE's
//!   rescaling is reliable only for small deltas;
//! - **energy concentration** — the share of `‖τ‖²` in the top 1 % / 10 % of entries and
//!   the fraction of entries carrying 90 %; it bounds how much TIES can trim;
//! - **task-vector cosine** between models — near 1 means the fine-tunes learned the
//!   same direction (plain averaging is enough), near 0 means orthogonal skills (task
//!   arithmetic adds them with little interference);
//! - **sign-conflict ratio** (TIES-style) — among entries kept by trimming in at least two
//!   models, the share where the models disagree in sign; high values are what TIES'
//!   sign election exists for.
//!
//! [`PlanHints`] turns them into a starting recipe with stated rules; it is a heuristic
//! and says so — the result still has to be evaluated.

use crate::analysis::{MethodKind, read_sampled};
use crate::model::FusionModel;
use crate::names::{family, layer_index};
use crate::stats::{EnergyProfile, energy_profile, median, top_k_mask};
use nano_core::{NanoError, NanoResult};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone)]
pub struct LayerAnalysisOptions {
    /// Larger tensors are analyzed on evenly spaced row blocks of this many elements.
    pub max_elements_per_tensor: u64,
    /// Trim density used for the sign-conflict statistic (TIES default 0.2).
    pub trim_density: f64,
}

impl Default for LayerAnalysisOptions {
    fn default() -> Self {
        Self { max_elements_per_tensor: 1 << 22, trim_density: 0.2 }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TaskVectorStats {
    pub norm: f64,
    pub rel_norm: Option<f64>,
    pub top1_energy: Option<f64>,
    pub top10_energy: Option<f64>,
    pub density_for_90: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairValue {
    pub a: usize,
    pub b: usize,
    pub value: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TensorTaskStats {
    pub name: String,
    pub layer: Option<u64>,
    pub family: String,
    pub elements: u64,
    pub sampled: bool,
    pub base_norm: f64,
    /// One entry per fine-tuned model.
    pub models: Vec<TaskVectorStats>,
    pub task_cosine: Vec<PairValue>,
    /// `None` with fewer than two models or no overlapping kept entries.
    pub sign_conflict: Option<f64>,
}

/// Aggregate over a group of tensors (one layer or one family), energy-weighted.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroupStats {
    pub key: String,
    pub tensors: usize,
    pub elements: u64,
    /// Per model: `sqrt(Σ‖τ‖² / Σ‖θ_base‖²)`.
    pub rel_norm: Vec<Option<f64>>,
    /// Per pair: cosine of the concatenated task vectors.
    pub task_cosine: Vec<PairValue>,
    pub sign_conflict: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlanHints {
    pub recommended: MethodKind,
    pub ties_density: f64,
    pub dare_drop: f64,
    /// Layers whose relative change is more than twice the median (candidates for a
    /// per-layer schedule).
    pub hot_layers: Vec<u64>,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayerReport {
    pub base: String,
    pub models: Vec<String>,
    pub tensors: Vec<TensorTaskStats>,
    pub skipped: Vec<String>,
    pub by_layer: Vec<GroupStats>,
    pub by_family: Vec<GroupStats>,
    pub overall: GroupStats,
    pub hints: PlanHints,
}

#[derive(Default, Clone)]
struct Acc {
    tensors: usize,
    elements: u64,
    base2: f64,
    tau2: Vec<f64>,
    dots: Vec<f64>,
    conflicts: u64,
    overlaps: u64,
}

impl Acc {
    fn new(n: usize) -> Self {
        Self { tau2: vec![0.0; n], dots: vec![0.0; n * n], ..Default::default() }
    }

    fn finish(&self, key: String, n: usize) -> GroupStats {
        let rel_norm =
            self.tau2.iter().map(|t| if self.base2 > 0.0 { Some((t / self.base2).sqrt()) } else { None }).collect();
        let mut task_cosine = Vec::new();
        for a in 0..n {
            for b in a + 1..n {
                let d = self.tau2[a] * self.tau2[b];
                let value = if d > 0.0 { Some((self.dots[a * n + b] / d.sqrt()).clamp(-1.0, 1.0)) } else { None };
                task_cosine.push(PairValue { a, b, value });
            }
        }
        GroupStats {
            key,
            tensors: self.tensors,
            elements: self.elements,
            rel_norm,
            task_cosine,
            sign_conflict: if self.overlaps > 0 { Some(self.conflicts as f64 / self.overlaps as f64) } else { None },
        }
    }
}

/// Analyze the task vectors of `models` relative to `base`, tensor by tensor (streaming).
pub fn analyze_layers(
    base: &FusionModel,
    models: &[&FusionModel],
    opts: &LayerAnalysisOptions,
) -> NanoResult<LayerReport> {
    if models.is_empty() {
        return Err(NanoError::InvalidInput("layer analysis needs at least one fine-tuned model".into()));
    }
    if !(0.0..=1.0).contains(&opts.trim_density) {
        return Err(NanoError::InvalidInput(format!("trim density {} outside [0, 1]", opts.trim_density)));
    }
    let n = models.len();
    let mut tensors = Vec::new();
    let mut skipped = Vec::new();
    let mut by_layer: BTreeMap<Option<u64>, Acc> = BTreeMap::new();
    let mut by_family: BTreeMap<String, Acc> = BTreeMap::new();
    let mut overall = Acc::new(n);
    for info in base.weights.tensors() {
        let comparable = info.dtype.is_float()
            && models
                .iter()
                .all(|m| m.weights.get(&info.name).is_some_and(|t| t.shape == info.shape && t.dtype.is_float()));
        if !comparable {
            skipped.push(info.name.clone());
            continue;
        }
        let (b, sampled) = read_sampled(&base.weights, info, opts.max_elements_per_tensor)?;
        let mut taus = Vec::with_capacity(n);
        for m in models {
            let t = m.weights.get(&info.name).ok_or_else(|| NanoError::Internal("checked above".into()))?;
            let (mut v, _) = read_sampled(&m.weights, t, opts.max_elements_per_tensor)?;
            for (x, &y) in v.iter_mut().zip(&b) {
                *x -= y;
            }
            taus.push(v);
        }
        let base2: f64 = b.iter().map(|&x| f64::from(x).powi(2)).sum();
        let tau2: Vec<f64> = taus.iter().map(|t| t.iter().map(|&x| f64::from(x).powi(2)).sum()).collect();
        let mut dots = vec![0.0; n * n];
        let mut task_cosine = Vec::new();
        for i in 0..n {
            for j in i + 1..n {
                let d: f64 = taus[i].iter().zip(&taus[j]).map(|(&x, &y)| f64::from(x) * f64::from(y)).sum();
                dots[i * n + j] = d;
                let p = tau2[i] * tau2[j];
                task_cosine.push(PairValue { a: i, b: j, value: (p > 0.0).then(|| (d / p.sqrt()).clamp(-1.0, 1.0)) });
            }
        }
        let (conflicts, overlaps) = if n >= 2 { sign_conflicts(&taus, opts.trim_density) } else { (0, 0) };
        let stats: Vec<TaskVectorStats> = taus
            .iter()
            .zip(&tau2)
            .map(|(t, &t2)| {
                let e: Option<EnergyProfile> = energy_profile(t);
                TaskVectorStats {
                    norm: t2.sqrt(),
                    rel_norm: (base2 > 0.0).then(|| (t2 / base2).sqrt()),
                    top1_energy: e.map(|e| e.top1),
                    top10_energy: e.map(|e| e.top10),
                    density_for_90: e.map(|e| e.density_for_90),
                }
            })
            .collect();
        let layer = layer_index(&info.name);
        let fam = family(&info.name).as_str().to_string();
        for acc in [
            by_layer.entry(layer).or_insert_with(|| Acc::new(n)),
            by_family.entry(fam.clone()).or_insert_with(|| Acc::new(n)),
            &mut overall,
        ] {
            acc.tensors += 1;
            acc.elements += b.len() as u64;
            acc.base2 += base2;
            for (x, y) in acc.tau2.iter_mut().zip(&tau2) {
                *x += y;
            }
            for (x, y) in acc.dots.iter_mut().zip(&dots) {
                *x += y;
            }
            acc.conflicts += conflicts;
            acc.overlaps += overlaps;
        }
        tensors.push(TensorTaskStats {
            name: info.name.clone(),
            layer,
            family: fam,
            elements: b.len() as u64,
            sampled,
            base_norm: base2.sqrt(),
            models: stats,
            task_cosine,
            sign_conflict: (overlaps > 0).then(|| conflicts as f64 / overlaps as f64),
        });
    }
    if tensors.is_empty() {
        return Err(NanoError::Unsupported("no tensor is comparable between the base and the models".into()));
    }
    let by_layer: Vec<GroupStats> = by_layer
        .into_iter()
        .map(|(k, a)| a.finish(k.map_or_else(|| "non_layer".to_string(), |l| format!("layer_{l}")), n))
        .collect();
    let by_family: Vec<GroupStats> = by_family.into_iter().map(|(k, a)| a.finish(k, n)).collect();
    let overall = overall.finish("all".into(), n);
    let hints = plan_hints(&tensors, &by_layer, &overall, n);
    Ok(LayerReport {
        base: base.name.clone(),
        models: models.iter().map(|m| m.name.clone()).collect(),
        tensors,
        skipped,
        by_layer,
        by_family,
        overall,
        hints,
    })
}

/// `(conflicting entries, entries kept by ≥ 2 models)` after trimming each τ to `density`.
pub fn sign_conflicts(taus: &[Vec<f32>], density: f64) -> (u64, u64) {
    let len = taus.first().map_or(0, Vec::len);
    let k = (density * len as f64).floor() as usize;
    let masks: Vec<Vec<bool>> = taus.iter().map(|t| top_k_mask(t, k)).collect();
    let (mut conflicts, mut overlaps) = (0u64, 0u64);
    for j in 0..len {
        let (mut pos, mut neg) = (0u32, 0u32);
        for (t, m) in taus.iter().zip(&masks) {
            if m[j] && t[j] > 0.0 {
                pos += 1;
            } else if m[j] && t[j] < 0.0 {
                neg += 1;
            }
        }
        if pos + neg >= 2 {
            overlaps += 1;
            if pos > 0 && neg > 0 {
                conflicts += 1;
            }
        }
    }
    (conflicts, overlaps)
}

fn round_to(x: f64, step: f64) -> f64 {
    (x / step).round() * step
}

fn plan_hints(tensors: &[TensorTaskStats], by_layer: &[GroupStats], overall: &GroupStats, n: usize) -> PlanHints {
    let mut notes = Vec::new();
    let r = overall.rel_norm.iter().flatten().copied().fold(0.0f64, f64::max);
    let d90: Vec<f64> = tensors.iter().flat_map(|t| t.models.iter().filter_map(|m| m.density_for_90)).collect();
    let d90 = median(&d90).unwrap_or(0.5);
    let ties_density = round_to(d90, 0.05).clamp(0.1, 0.9);
    notes.push(format!(
        "median fraction of entries carrying 90% of task-vector energy: {d90:.3} → TIES density {ties_density:.2}"
    ));
    let dare_drop = if r < 0.02 {
        0.9
    } else if r < 0.1 {
        0.7
    } else if r < 0.3 {
        0.5
    } else {
        notes.push(format!(
            "large task vectors (relative norm {r:.3}): DARE rescaling is unreliable at high drop rates"
        ));
        0.3
    };
    notes.push(format!("overall relative task-vector norm {r:.4} → DARE drop {dare_drop}"));
    let conflict = overall.sign_conflict;
    let min_cos = overall.task_cosine.iter().filter_map(|p| p.value).fold(f64::INFINITY, f64::min);
    let recommended = if n == 1 {
        notes.push(
            "one fine-tune: Task Arithmetic with λ < 1 (or SLERP toward the base) trades the fine-tune's change \
             against the base; sign election needs two or more task vectors"
                .into(),
        );
        MethodKind::TaskArithmetic
    } else if conflict.is_some_and(|c| c > 0.25) {
        notes.push(format!(
            "sign conflict {:.3} > 0.25 among trimmed entries: use sign election",
            conflict.unwrap_or(0.0)
        ));
        if r < 0.1 { MethodKind::DareTies } else { MethodKind::Ties }
    } else if min_cos > 0.9 {
        notes.push(format!("task vectors nearly parallel (min cosine {min_cos:.3}): plain averaging suffices"));
        MethodKind::Linear
    } else {
        notes.push(
            "low sign conflict and non-parallel task vectors: Task Arithmetic adds them with little interference"
                .into(),
        );
        MethodKind::TaskArithmetic
    };
    let layer_rel: Vec<(u64, f64)> = by_layer
        .iter()
        .filter_map(|g| {
            let l = g.key.strip_prefix("layer_")?.parse().ok()?;
            let v = g.rel_norm.iter().flatten().copied().fold(0.0f64, f64::max);
            Some((l, v))
        })
        .collect();
    let med = median(&layer_rel.iter().map(|x| x.1).collect::<Vec<_>>()).unwrap_or(0.0);
    let hot_layers: Vec<u64> = layer_rel.iter().filter(|(_, v)| med > 0.0 && *v > 2.0 * med).map(|x| x.0).collect();
    if !hot_layers.is_empty() {
        notes.push(format!(
            "layers {hot_layers:?} changed more than twice the median ({med:.4}): candidates for a per-layer schedule"
        ));
    }
    PlanHints { recommended, ties_density, dare_drop, hot_layers, notes }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sign_conflicts_hand_checked() {
        // density 1: positions with ≥2 non-zero: 0 (+,+), 1 (+,−), 2 (−,−); 3 has one.
        let t = vec![vec![1.0, 2.0, -1.0, 0.0], vec![3.0, -1.0, -2.0, 5.0]];
        assert_eq!(sign_conflicts(&t, 1.0), (1, 3));
        // density 0.5 (k = 2): τ1 keeps idx 0,1 (|1| ties with |−1| → lower index); τ2 keeps 0? no: 5, 3 → idx 3, 0.
        // Overlap only at 0 (+,+): no conflict.
        assert_eq!(sign_conflicts(&t, 0.5), (0, 1));
    }
}
