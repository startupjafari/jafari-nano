//! `allocate`: distribute a model-wide bit budget across tensors (ТЗ-3 §12, hypothesis 6
//! "adaptive bit budget between layers").
//!
//! Every tensor offers a menu of encodings — `(true stored bits, distortion)` pairs, e.g.
//! from [`crate::adaptive::evaluate`] — and a sensitivity weight. We pick one option per
//! tensor to minimise `Σ sensitivity_i · distortion_i` subject to `Σ bits_i ≤ budget`.
//!
//! That is a multiple-choice knapsack (NP-hard in general). The solver is the classic
//! Lagrangian relaxation (Shoham & Gersho 1988): for a multiplier `λ` each tensor
//! independently takes `argmin s·D + λ·bits`; bisection finds the smallest `λ` whose
//! total fits. That lands exactly on the lower convex hull of the global rate–distortion
//! curve; the gap to the budget is then closed by a greedy fill (best distortion drop per
//! extra bit), pairwise exchanges and upgrade-with-repair moves. Real menus are not convex
//! (1-bit RTN is ruinous), and on them the hull point alone was measured *worse* than
//! uniform bits; so the search also starts from a dynamic programme on a ≤ 65 536-unit bit
//! grid (sizes rounded up, hence always feasible) and keeps the best result. The unit
//! tests compare it with exhaustive search and with the Lagrangian dual bound.

use nano_core::{NanoError, NanoResult};
use serde::Serialize;

/// One way to store a tensor.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct BitOption {
    /// True stored size in bits (`Encoded::stored_bytes() * 8`).
    pub bits: u64,
    /// Additive distortion, e.g. the squared relative error.
    pub distortion: f64,
}

/// The menu of one tensor.
#[derive(Debug, Clone, Serialize)]
pub struct TensorOptions {
    pub name: String,
    pub sensitivity: f64,
    pub options: Vec<BitOption>,
}

/// The chosen option index per tensor.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Allocation {
    pub choice: Vec<usize>,
    pub total_bits: u64,
    pub objective: f64,
    /// The Lagrange multiplier of the relaxed solution the greedy passes started from.
    pub lambda: f64,
}

fn validate(tensors: &[TensorOptions]) -> NanoResult<()> {
    for t in tensors {
        if t.options.is_empty() || !t.sensitivity.is_finite() || t.sensitivity < 0.0 {
            return Err(NanoError::InvalidInput(format!("allocate: {} has no options or a bad sensitivity", t.name)));
        }
        if t.options.iter().any(|o| !o.distortion.is_finite()) {
            return Err(NanoError::InvalidInput(format!("allocate: {} has a non-finite distortion", t.name)));
        }
    }
    Ok(())
}

fn cost(t: &TensorOptions, k: usize) -> f64 {
    t.sensitivity * t.options[k].distortion
}

/// `Σ sensitivity · distortion` of a choice.
pub fn objective(tensors: &[TensorOptions], choice: &[usize]) -> f64 {
    tensors.iter().zip(choice).map(|(t, &k)| cost(t, k)).sum()
}

pub fn total_bits(tensors: &[TensorOptions], choice: &[usize]) -> u64 {
    tensors.iter().zip(choice).map(|(t, &k)| t.options[k].bits).sum()
}

/// Per-tensor `argmin s·D + λ·bits` (ties: fewer bits, then lower distortion).
fn relaxed(tensors: &[TensorOptions], lambda: f64) -> Vec<usize> {
    tensors
        .iter()
        .map(|t| {
            (0..t.options.len())
                .min_by(|&a, &b| {
                    let la = cost(t, a) + lambda * t.options[a].bits as f64;
                    let lb = cost(t, b) + lambda * t.options[b].bits as f64;
                    la.total_cmp(&lb)
                        .then(t.options[a].bits.cmp(&t.options[b].bits))
                        .then(cost(t, a).total_cmp(&cost(t, b)))
                })
                .unwrap_or(0)
        })
        .collect()
}

/// Choose one option per tensor minimising `Σ s·D` with `Σ bits ≤ budget`.
pub fn allocate(tensors: &[TensorOptions], budget: u64) -> NanoResult<Allocation> {
    validate(tensors)?;
    let min_bits: u64 = tensors.iter().map(|t| t.options.iter().map(|o| o.bits).min().unwrap_or(0)).sum();
    if min_bits > budget {
        return Err(NanoError::InvalidInput(format!(
            "allocate: the smallest options need {min_bits} bits > budget {budget}"
        )));
    }
    let mut lambda = 0.0;
    let mut choice = relaxed(tensors, 0.0);
    if total_bits(tensors, &choice) > budget {
        let mut hi = 1e-30f64;
        let mut guard = 0;
        while total_bits(tensors, &relaxed(tensors, hi)) > budget {
            hi *= 4.0;
            guard += 1;
            if guard > 400 || !hi.is_finite() {
                return Err(NanoError::Internal("allocate: λ search diverged".into()));
            }
        }
        let mut lo = 0.0;
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if mid <= lo || mid >= hi {
                break;
            }
            if total_bits(tensors, &relaxed(tensors, mid)) > budget { lo = mid } else { hi = mid }
        }
        lambda = hi;
        choice = relaxed(tensors, hi);
        // Rate–distortion menus of real codecs are not convex (1-bit RTN is ruinous, a
        // low-rank option may beat RTN only at some rates), so the hull point can sit far
        // from the optimum. Also start from the solutions just *above* the budget and from
        // the unconstrained optimum (repaired by the cheapest downgrades) and from a
        // dynamic programme on a coarse bit grid, and keep the best.
        let mut best = choice.clone();
        improve(tensors, budget, &mut best);
        let mut seeds = vec![relaxed(tensors, lo), relaxed(tensors, 0.0)];
        seeds.extend(dp_seed(tensors, budget, true));
        seeds.extend(dp_seed(tensors, budget, false));
        for mut seed in seeds {
            repair(tensors, budget, &mut seed, None);
            improve(tensors, budget, &mut seed);
            if objective(tensors, &seed) < objective(tensors, &best) {
                best = seed;
            }
        }
        choice = best;
    } else {
        improve(tensors, budget, &mut choice);
    }
    Ok(Allocation { total_bits: total_bits(tensors, &choice), objective: objective(tensors, &choice), choice, lambda })
}

/// Multiple-choice knapsack solved exactly by dynamic programming on a grid of at most
/// 65 536 bit units (fewer if the table would exceed ~2·10⁸ cells). With `round_up` every
/// size is rounded up, so the result always fits the true budget (but a choice that fills
/// the budget exactly — e.g. uniform bits — may be excluded); otherwise sizes are rounded
/// down (nothing feasible is excluded; the result may overshoot by ≤ one unit per tensor
/// and is then repaired). Exact when the budget fits in the grid.
fn dp_seed(tensors: &[TensorOptions], budget: u64, round_up: bool) -> Option<Vec<usize>> {
    let options: u64 = tensors.iter().map(|t| t.options.len() as u64).sum::<u64>().max(1);
    let grid = (200_000_000 / options).min(65_536);
    if grid < 256 {
        return None;
    }
    let unit = budget.div_ceil(grid).max(1);
    let cap = (budget / unit) as usize;
    if cap == 0 {
        return None;
    }
    let units = |b: u64| if round_up { b.div_ceil(unit) as usize } else { (b / unit) as usize };
    let mut best = vec![0f64; cap + 1];
    let mut pick: Vec<Vec<u16>> = Vec::with_capacity(tensors.len());
    for t in tensors {
        if t.options.len() > usize::from(u16::MAX) {
            return None;
        }
        let mut next = vec![f64::INFINITY; cap + 1];
        let mut arg = vec![u16::MAX; cap + 1];
        for (k, o) in t.options.iter().enumerate() {
            let w = units(o.bits);
            if w > cap {
                continue;
            }
            let c = t.sensitivity * o.distortion;
            for u in w..=cap {
                let v = best[u - w] + c;
                if v < next[u] {
                    next[u] = v;
                    arg[u] = k as u16;
                }
            }
        }
        best = next;
        pick.push(arg);
    }
    let mut u = (0..=cap).min_by(|&a, &b| best[a].total_cmp(&best[b]))?;
    if !best[u].is_finite() {
        return None;
    }
    let mut choice = vec![0usize; tensors.len()];
    for i in (0..tensors.len()).rev() {
        let k = pick[i][u];
        if k == u16::MAX {
            return None;
        }
        choice[i] = usize::from(k);
        u -= units(tensors[i].options[choice[i]].bits);
    }
    Some(choice)
}

/// While over budget, apply the downgrade with the smallest objective increase per saved
/// bit (`frozen` is never touched).
fn repair(tensors: &[TensorOptions], budget: u64, choice: &mut [usize], frozen: Option<usize>) {
    while total_bits(tensors, choice) > budget {
        let mut best: Option<(f64, usize, usize)> = None;
        for (i, t) in tensors.iter().enumerate() {
            if Some(i) == frozen {
                continue;
            }
            let (c0, b0) = (cost(t, choice[i]), t.options[choice[i]].bits);
            for k in 0..t.options.len() {
                let b = t.options[k].bits;
                if b >= b0 {
                    continue;
                }
                let per_bit = (cost(t, k) - c0) / (b0 - b) as f64;
                if best.is_none_or(|x| per_bit < x.0) {
                    best = Some((per_bit, i, k));
                }
            }
        }
        match best {
            Some((_, i, k)) => choice[i] = k,
            None => return,
        }
    }
}

/// Greedy fill, pairwise exchanges and upgrade-with-repair moves until none improves the
/// objective (bounded rounds).
fn improve(tensors: &[TensorOptions], budget: u64, choice: &mut [usize]) {
    let n = tensors.len();
    for _round in 0..(4 * n + 16) {
        greedy_fill(tensors, budget, choice);
        let spare = budget - total_bits(tensors, choice);
        // Best (downgrade i→a, upgrade j→b) pair that fits and lowers the objective.
        let mut best: Option<(f64, usize, usize, usize, usize)> = None;
        for i in 0..n {
            let ti = &tensors[i];
            let (ci, bi) = (cost(ti, choice[i]), ti.options[choice[i]].bits);
            for a in 0..ti.options.len() {
                let ba = ti.options[a].bits;
                if ba >= bi {
                    continue;
                }
                let loss = cost(ti, a) - ci;
                let room = spare + (bi - ba);
                for (j, tj) in tensors.iter().enumerate() {
                    if j == i {
                        continue;
                    }
                    let (cj, bj) = (cost(tj, choice[j]), tj.options[choice[j]].bits);
                    for b in 0..tj.options.len() {
                        let bb = tj.options[b].bits;
                        if bb <= bj || bb - bj > room {
                            continue;
                        }
                        let gain = cj - cost(tj, b) - loss;
                        if gain > 1e-12 * (1.0 + ci.abs() + cj.abs()) && best.is_none_or(|x| gain > x.0) {
                            best = Some((gain, i, a, j, b));
                        }
                    }
                }
            }
        }
        if let Some((_, i, a, j, b)) = best {
            choice[i] = a;
            choice[j] = b;
            continue;
        }
        // Upgrade-with-repair: improve one tensor, pay with the cheapest downgrades of the
        // others (any number of them), spend what is left greedily.
        let current = objective(tensors, choice);
        let mut best_trial: Option<(f64, Vec<usize>)> = None;
        for (j, tj) in tensors.iter().enumerate() {
            let cj = cost(tj, choice[j]);
            for b in 0..tj.options.len() {
                if cost(tj, b) >= cj || tj.options[b].bits <= tj.options[choice[j]].bits {
                    continue;
                }
                let mut trial = choice.to_vec();
                trial[j] = b;
                repair(tensors, budget, &mut trial, Some(j));
                if total_bits(tensors, &trial) > budget {
                    continue;
                }
                greedy_fill(tensors, budget, &mut trial);
                let obj = objective(tensors, &trial);
                if obj < current - 1e-12 * (1.0 + current.abs()) && best_trial.as_ref().is_none_or(|x| obj < x.0) {
                    best_trial = Some((obj, trial));
                }
            }
        }
        match best_trial {
            Some((_, trial)) => choice.copy_from_slice(&trial),
            None => break,
        }
    }
}

/// Repeatedly apply the single-tensor change with the best distortion drop per extra bit.
fn greedy_fill(tensors: &[TensorOptions], budget: u64, choice: &mut [usize]) {
    loop {
        let spare = budget - total_bits(tensors, choice);
        let mut best: Option<(f64, usize, usize)> = None;
        for (i, t) in tensors.iter().enumerate() {
            let (c0, b0) = (cost(t, choice[i]), t.options[choice[i]].bits);
            for k in 0..t.options.len() {
                let drop = c0 - cost(t, k);
                let b = t.options[k].bits;
                if drop <= 0.0 || (b > b0 && b - b0 > spare) {
                    continue;
                }
                // A change that also saves bits is always taken first.
                let score = if b <= b0 { f64::INFINITY } else { drop / (b - b0) as f64 };
                if best.is_none_or(|x| {
                    score > x.0 || (score == x.0 && drop > cost(&tensors[x.1], choice[x.1]) - cost(&tensors[x.1], x.2))
                }) {
                    best = Some((score, i, k));
                }
            }
        }
        match best {
            Some((_, i, k)) => choice[i] = k,
            None => return,
        }
    }
}

/// Lagrangian dual lower bound on the optimum: `max_λ≥0 Σ_i min_k (s·D_ik + λ·b_ik) − λ·B`.
/// Any feasible allocation's objective minus this bound bounds its distance from optimal
/// without enumerating anything — how the allocator is checked on real (large) instances.
pub fn dual_bound(tensors: &[TensorOptions], budget: u64) -> NanoResult<f64> {
    validate(tensors)?;
    let dual = |lambda: f64| -> f64 {
        let c = relaxed(tensors, lambda);
        objective(tensors, &c) + lambda * (total_bits(tensors, &c) as f64 - budget as f64)
    };
    // The dual is concave and piecewise linear in λ: find a λ where the relaxed solution
    // fits, then golden-section search on [0, hi].
    let mut hi = 1e-30f64;
    let mut guard = 0;
    while total_bits(tensors, &relaxed(tensors, hi)) > budget {
        hi *= 4.0;
        guard += 1;
        if guard > 400 {
            return Err(NanoError::InvalidInput("dual_bound: infeasible budget".into()));
        }
    }
    let (mut a, mut b) = (0.0f64, hi);
    let g = (5f64.sqrt() - 1.0) / 2.0;
    for _ in 0..200 {
        let (x1, x2) = (b - g * (b - a), a + g * (b - a));
        if dual(x1) < dual(x2) { a = x1 } else { b = x2 }
    }
    Ok(dual(0.0).max(dual(hi)).max(dual(0.5 * (a + b))))
}

/// Exhaustive search — exact, for small instances (≤ `limit` combinations) and tests.
pub fn brute_force(tensors: &[TensorOptions], budget: u64, limit: u64) -> NanoResult<Option<Allocation>> {
    validate(tensors)?;
    let combos = tensors.iter().try_fold(1u64, |a, t| a.checked_mul(t.options.len() as u64));
    if combos.is_none_or(|c| c > limit) {
        return Err(NanoError::InvalidInput("brute_force: too many combinations".into()));
    }
    let mut choice = vec![0usize; tensors.len()];
    let mut best: Option<Allocation> = None;
    loop {
        let bits = total_bits(tensors, &choice);
        if bits <= budget {
            let obj = objective(tensors, &choice);
            if best.as_ref().is_none_or(|b| obj < b.objective) {
                best = Some(Allocation { choice: choice.clone(), total_bits: bits, objective: obj, lambda: f64::NAN });
            }
        }
        // Odometer increment.
        let mut i = 0;
        loop {
            if i == tensors.len() {
                return Ok(best);
            }
            choice[i] += 1;
            if choice[i] < tensors[i].options.len() {
                break;
            }
            choice[i] = 0;
            i += 1;
        }
    }
}

/// A sensitivity weight computed from the weights alone — a stand-in until the runtime
/// supplies measured sensitivities (wave B: KL / output error per tensor).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Proxy {
    /// Every tensor's relative error counts the same ("every layer equally important").
    Uniform,
    /// `‖W‖²_F`: with `distortion = rel_fro²` the objective becomes the total absolute
    /// squared weight error `Σ ‖ΔW‖²_F`, i.e. the output error of every layer under an
    /// isotropic unit-variance input. Big, high-energy tensors get more bits.
    Energy,
}

pub fn sensitivity_proxy(data: &[f32], proxy: Proxy) -> f64 {
    match proxy {
        Proxy::Uniform => 1.0,
        Proxy::Energy => data.iter().map(|&x| f64::from(x) * f64::from(x)).sum(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::Rng;

    fn random_instance(rng: &mut Rng) -> Vec<TensorOptions> {
        let n = 2 + (rng.next_u64() % 4) as usize;
        (0..n)
            .map(|i| {
                let k = 2 + (rng.next_u64() % 4) as usize;
                let mut bits = 1 + rng.next_u64() % 20;
                let mut d = 1.0 + 4.0 * rng.uniform();
                let options = (0..k)
                    .map(|_| {
                        // Mostly rate–distortion-like (more bits, less error), not always convex.
                        bits += 1 + rng.next_u64() % 30;
                        d *= 0.2 + 0.8 * rng.uniform();
                        BitOption { bits, distortion: d }
                    })
                    .collect();
                TensorOptions { name: format!("t{i}"), sensitivity: 0.1 + 3.0 * rng.uniform(), options }
            })
            .collect()
    }

    #[test]
    fn matches_brute_force_on_small_instances() {
        let mut rng = Rng::new(42);
        let (mut cases, mut exact, mut worst_gap) = (0, 0, 0f64);
        for _ in 0..400 {
            let ts = random_instance(&mut rng);
            let lo: u64 = ts.iter().map(|t| t.options[0].bits).sum();
            let hi: u64 = ts.iter().map(|t| t.options.last().unwrap().bits).sum();
            for _ in 0..5 {
                let budget = lo + rng.next_u64() % (hi - lo + 1);
                let got = allocate(&ts, budget).unwrap();
                let opt = brute_force(&ts, budget, 1 << 20).unwrap().unwrap();
                assert!(got.total_bits <= budget, "feasible");
                assert!(got.objective >= opt.objective - 1e-9, "never better than the optimum");
                cases += 1;
                if got.objective <= opt.objective * (1.0 + 1e-12) + 1e-12 {
                    exact += 1;
                } else {
                    worst_gap = worst_gap.max(got.objective / opt.objective - 1.0);
                }
            }
        }
        // Budgets here fit the DP grid, so the DP seed is exact; without it (Lagrangian +
        // greedy + exchanges) this seed gave 1986/2000 exact, worst miss 16.7 %.
        assert_eq!(exact, cases, "worst relative gap {worst_gap}");
    }

    #[test]
    fn near_optimal_on_large_instances() {
        let mut rng = Rng::new(3);
        for _ in 0..10 {
            let ts: Vec<TensorOptions> = (0..10).flat_map(|_| random_instance(&mut rng)).collect();
            let lo: u64 = ts.iter().map(|t| t.options[0].bits).sum();
            let hi: u64 = ts.iter().map(|t| t.options.last().unwrap().bits).sum();
            for f in [0.2, 0.5, 0.8] {
                let budget = lo + ((hi - lo) as f64 * f) as u64;
                let got = allocate(&ts, budget).unwrap();
                let bound = dual_bound(&ts, budget).unwrap();
                assert!(got.total_bits <= budget);
                assert!(bound <= got.objective + 1e-9);
                assert!(got.objective <= bound * 1.02, "{} tensors: {} vs bound {bound}", ts.len(), got.objective);
            }
        }
    }

    #[test]
    fn hull_budgets_are_solved_exactly() {
        // A budget equal to a relaxed solution's total is optimal by Lagrangian duality.
        let mut rng = Rng::new(7);
        for _ in 0..200 {
            let ts = random_instance(&mut rng);
            for lambda in [0.0, 0.01, 0.05, 0.2, 1.0] {
                let c = relaxed(&ts, lambda);
                let budget = total_bits(&ts, &c);
                let got = allocate(&ts, budget).unwrap();
                let opt = brute_force(&ts, budget, 1 << 20).unwrap().unwrap();
                assert!((got.objective - opt.objective).abs() <= 1e-9 * (1.0 + opt.objective));
            }
        }
    }

    #[test]
    fn infeasible_and_invalid_inputs() {
        let ts = vec![TensorOptions {
            name: "a".into(),
            sensitivity: 1.0,
            options: vec![BitOption { bits: 10, distortion: 1.0 }],
        }];
        assert!(allocate(&ts, 9).is_err());
        assert_eq!(allocate(&ts, 10).unwrap().choice, vec![0]);
        let bad = vec![TensorOptions { name: "b".into(), sensitivity: f64::NAN, options: vec![] }];
        assert!(allocate(&bad, 100).is_err());
    }

    #[test]
    fn proxies() {
        assert_eq!(sensitivity_proxy(&[3.0, 4.0], Proxy::Energy), 25.0);
        assert_eq!(sensitivity_proxy(&[3.0, 4.0], Proxy::Uniform), 1.0);
    }
}
