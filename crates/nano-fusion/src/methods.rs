//! Per-tensor merge arithmetic. Pure functions over flat f32 slices; the streaming driver
//! ([`crate::merge`]) feeds them one tensor at a time.
//!
//! Formulas (θ — weights, τ_i = θ_i − θ_base — task vectors):
//! - Linear: `Σ w_i θ_i / Σ w_i` (or the plain weighted sum when not normalized);
//! - SLERP (Shoemake, as in mergekit): spherical interpolation of the *flattened* tensors,
//!   with the angle taken from the normalized vectors and the coefficients applied to the
//!   original ones; falls back to linear interpolation when the vectors are nearly
//!   colinear (|cos| > 0.9995) or one of them is zero;
//! - Task Arithmetic (Ilharco et al. 2023): `θ_base + Σ λ_i τ_i`;
//! - TIES (Yadav et al. 2023): trim each τ_i to its top-`density` entries by magnitude,
//!   elect the sign of `Σ w_i τ̂_i` per entry (zero counts as +), average only the entries
//!   that agree with it, weighted by `w_i` (disjoint mean), add `λ ×` that to θ_base;
//! - DARE (Yu et al. 2024): drop each entry of τ_i with probability `p`, rescale the rest
//!   by `1/(1−p)`; then combine linearly (`θ_base + λ Σ w_i τ̃_i`) or with the TIES sign
//!   election and disjoint mean (DARE-TIES).

use crate::stats::{Rng, dot, norm, top_k_mask};
use nano_core::{NanoError, NanoResult};

/// Above this |cos| SLERP degenerates to linear interpolation (mergekit's threshold).
pub const SLERP_COLINEAR: f64 = 0.9995;

fn same_len(what: &str, a: usize, b: usize) -> NanoResult<()> {
    if a != b {
        return Err(NanoError::InvalidInput(format!("{what}: length {a} vs {b}")));
    }
    Ok(())
}

/// Weighted combination of tensors. With `normalize`, divides by `Σ w_i` (which must be
/// non-zero).
pub fn linear(inputs: &[&[f32]], weights: &[f64], normalize: bool) -> NanoResult<Vec<f32>> {
    same_len("linear: inputs vs weights", inputs.len(), weights.len())?;
    let first = inputs.first().ok_or_else(|| NanoError::InvalidInput("linear: no inputs".into()))?;
    let n = first.len();
    for x in inputs {
        same_len("linear", n, x.len())?;
    }
    let total: f64 = weights.iter().sum();
    let scale = if normalize {
        if total.abs() < 1e-12 {
            return Err(NanoError::InvalidInput("linear: weights sum to zero".into()));
        }
        1.0 / total
    } else {
        1.0
    };
    let w: Vec<f64> = weights.iter().map(|w| w * scale).collect();
    Ok((0..n).map(|j| inputs.iter().zip(&w).map(|(x, wi)| f64::from(x[j]) * wi).sum::<f64>() as f32).collect())
}

/// Result of [`slerp`]: the tensor and whether the linear fallback was used.
#[derive(Debug, Clone, PartialEq)]
pub struct SlerpOut {
    pub values: Vec<f32>,
    pub linear_fallback: bool,
    /// Cosine between the inputs (`None` if one is zero).
    pub cosine: Option<f64>,
}

/// Spherical interpolation from `a` (t = 0) to `b` (t = 1).
pub fn slerp(a: &[f32], b: &[f32], t: f64) -> NanoResult<SlerpOut> {
    same_len("slerp", a.len(), b.len())?;
    let (na, nb) = (norm(a), norm(b));
    let lerp = |cos| SlerpOut {
        values: a.iter().zip(b).map(|(&x, &y)| ((1.0 - t) * f64::from(x) + t * f64::from(y)) as f32).collect(),
        linear_fallback: true,
        cosine: cos,
    };
    if na <= 1e-12 || nb <= 1e-12 {
        return Ok(lerp(None));
    }
    let cos = (dot(a, b) / (na * nb)).clamp(-1.0, 1.0);
    if cos.abs() > SLERP_COLINEAR {
        return Ok(lerp(Some(cos)));
    }
    let theta0 = cos.acos();
    let sin0 = theta0.sin();
    let theta_t = theta0 * t;
    let s0 = (theta0 - theta_t).sin() / sin0;
    let s1 = theta_t.sin() / sin0;
    Ok(SlerpOut {
        values: a.iter().zip(b).map(|(&x, &y)| (s0 * f64::from(x) + s1 * f64::from(y)) as f32).collect(),
        linear_fallback: false,
        cosine: Some(cos),
    })
}

/// Turn model tensors into task vectors in place: `m ← m − base`.
pub fn to_task_vectors(base: &[f32], models: &mut [Vec<f32>]) -> NanoResult<()> {
    for m in models.iter_mut() {
        same_len("task vector", base.len(), m.len())?;
        for (x, &b) in m.iter_mut().zip(base) {
            *x -= b;
        }
    }
    Ok(())
}

/// `base + Σ λ_i τ_i` for task vectors `taus`.
pub fn add_scaled(base: &[f32], taus: &[Vec<f32>], lambdas: &[f64]) -> NanoResult<Vec<f32>> {
    same_len("task arithmetic: models vs lambdas", taus.len(), lambdas.len())?;
    for t in taus {
        same_len("task arithmetic", base.len(), t.len())?;
    }
    Ok(base
        .iter()
        .enumerate()
        .map(|(j, &b)| (f64::from(b) + taus.iter().zip(lambdas).map(|(t, l)| f64::from(t[j]) * l).sum::<f64>()) as f32)
        .collect())
}

/// Task Arithmetic from model tensors (convenience for tests and small inputs).
pub fn task_arithmetic(base: &[f32], models: &[&[f32]], lambdas: &[f64]) -> NanoResult<Vec<f32>> {
    let mut taus: Vec<Vec<f32>> = models.iter().map(|m| m.to_vec()).collect();
    to_task_vectors(base, &mut taus)?;
    add_scaled(base, &taus, lambdas)
}

/// Keep the `floor(density · n)` largest-magnitude entries of `tau`, zero the rest.
pub fn trim_to_density(tau: &mut [f32], density: f64) {
    let k = ((density.clamp(0.0, 1.0) * tau.len() as f64).floor()) as usize;
    if k >= tau.len() {
        return;
    }
    let mask = top_k_mask(tau, k);
    for (x, keep) in tau.iter_mut().zip(mask) {
        if !keep {
            *x = 0.0;
        }
    }
}

/// DARE: drop each entry with probability `p`, rescale survivors by `1/(1−p)`.
pub fn dare_drop(tau: &mut [f32], p: f64, rng: &mut Rng) -> NanoResult<()> {
    if !(0.0..1.0).contains(&p) {
        return Err(NanoError::InvalidInput(format!("DARE drop rate {p} is outside [0, 1)")));
    }
    if p == 0.0 {
        return Ok(());
    }
    let scale = (1.0 / (1.0 - p)) as f32;
    for x in tau.iter_mut() {
        if rng.next_f64() < p {
            *x = 0.0;
        } else {
            *x *= scale;
        }
    }
    Ok(())
}

/// TIES sign election and disjoint weighted mean of (already sparsified) task vectors,
/// then `base + λ · mixed`. Entries where no model agrees with the elected sign keep the
/// base value.
pub fn sign_consensus(base: &[f32], taus: &[Vec<f32>], weights: &[f64], lambda: f64) -> NanoResult<Vec<f32>> {
    same_len("ties: models vs weights", taus.len(), weights.len())?;
    for t in taus {
        same_len("ties", base.len(), t.len())?;
    }
    Ok(base
        .iter()
        .enumerate()
        .map(|(j, &b)| {
            let total: f64 = taus.iter().zip(weights).map(|(t, w)| w * f64::from(t[j])).sum();
            let elected = if total >= 0.0 { 1.0 } else { -1.0 };
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for (t, w) in taus.iter().zip(weights) {
                let v = w * f64::from(t[j]);
                if v != 0.0 && v.signum() == elected {
                    num += v;
                    den += w;
                }
            }
            let mixed = if den.abs() < 1e-12 { 0.0 } else { num / den };
            (f64::from(b) + lambda * mixed) as f32
        })
        .collect())
}

/// TIES from model tensors (convenience for tests and small inputs).
pub fn ties(base: &[f32], models: &[&[f32]], weights: &[f64], density: f64, lambda: f64) -> NanoResult<Vec<f32>> {
    let mut taus: Vec<Vec<f32>> = models.iter().map(|m| m.to_vec()).collect();
    to_task_vectors(base, &mut taus)?;
    for t in &mut taus {
        trim_to_density(t, density);
    }
    sign_consensus(base, &taus, weights, lambda)
}

/// DARE (linear or TIES-style) from model tensors; `seeds[i]` seeds model `i`'s mask.
pub fn dare(
    base: &[f32],
    models: &[&[f32]],
    weights: &[f64],
    p: f64,
    lambda: f64,
    ties_consensus: bool,
    seeds: &[u64],
) -> NanoResult<Vec<f32>> {
    same_len("dare: models vs seeds", models.len(), seeds.len())?;
    let mut taus: Vec<Vec<f32>> = models.iter().map(|m| m.to_vec()).collect();
    to_task_vectors(base, &mut taus)?;
    for (t, &s) in taus.iter_mut().zip(seeds) {
        dare_drop(t, p, &mut Rng::new(s))?;
    }
    if ties_consensus {
        sign_consensus(base, &taus, weights, lambda)
    } else {
        let l: Vec<f64> = weights.iter().map(|w| w * lambda).collect();
        add_scaled(base, &taus, &l)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() < 1e-6, "{a:?} vs {b:?}");
        }
    }

    #[test]
    fn linear_hand_checked() {
        let a = [1.0, 2.0, 3.0, 4.0];
        let b = [3.0, 2.0, 1.0, 0.0];
        // (1·a + 3·b) / 4
        close(&linear(&[&a, &b], &[1.0, 3.0], true).unwrap(), &[2.5, 2.0, 1.5, 1.0]);
        // Not normalized: 1·a + 3·b
        close(&linear(&[&a, &b], &[1.0, 3.0], false).unwrap(), &[10.0, 8.0, 6.0, 4.0]);
        assert!(linear(&[&a, &b], &[1.0, -1.0], true).is_err());
        assert!(linear(&[&a, &b[..3]], &[1.0, 1.0], true).is_err());
    }

    #[test]
    fn slerp_hand_checked() {
        // Orthogonal unit vectors, t = 0.5 → 45° → (√2/2, √2/2).
        let h = std::f32::consts::FRAC_1_SQRT_2;
        let r = slerp(&[1.0, 0.0], &[0.0, 1.0], 0.5).unwrap();
        assert!(!r.linear_fallback);
        close(&r.values, &[h, h]);
        // Norm 2 on both: the coefficients apply to the original vectors → (√2, √2).
        close(&slerp(&[2.0, 0.0], &[0.0, 2.0], 0.5).unwrap().values, &[2.0 * h, 2.0 * h]);
        // t = 1/3 of 90° → (cos 30°, sin 30°).
        close(&slerp(&[1.0, 0.0], &[0.0, 1.0], 1.0 / 3.0).unwrap().values, &[0.866_025_4, 0.5]);
        // Endpoints are exact.
        close(&slerp(&[1.0, 0.0], &[0.0, 1.0], 0.0).unwrap().values, &[1.0, 0.0]);
        // Colinear: linear fallback, (1−0.25)·(1,1) + 0.25·(2,2) = (1.25, 1.25).
        let r = slerp(&[1.0, 1.0], &[2.0, 2.0], 0.25).unwrap();
        assert!(r.linear_fallback);
        close(&r.values, &[1.25, 1.25]);
        // Zero vector: linear fallback.
        assert!(slerp(&[0.0, 0.0], &[1.0, 0.0], 0.5).unwrap().linear_fallback);
    }

    #[test]
    fn task_arithmetic_hand_checked() {
        // τ1 = (1, 0, −1), τ2 = (0, 2, 0); base + 1·τ1 + 0.5·τ2 = (2, 2, 0).
        let base = [1.0, 1.0, 1.0];
        close(&task_arithmetic(&base, &[&[2.0, 1.0, 0.0], &[1.0, 3.0, 1.0]], &[1.0, 0.5]).unwrap(), &[2.0, 2.0, 0.0]);
    }

    #[test]
    fn ties_hand_checked() {
        // τ1 = (4, −1, 2, 0.5) → top-2: (4, 0, 2, 0); τ2 = (−3, 2, 1, −1) → top-2: (−3, 2, 0, 0).
        // Σ = (1, 2, 2, 0) → signs (+, +, +, + [zero counts as +]).
        // Agreeing: e0 only τ1 → 4; e1 only τ2 → 2; e2 only τ1 → 2; e3 nobody → 0.
        let base = [0.0; 4];
        let m1 = [4.0, -1.0, 2.0, 0.5];
        let m2 = [-3.0, 2.0, 1.0, -1.0];
        close(&ties(&base, &[&m1, &m2], &[1.0, 1.0], 0.5, 1.0).unwrap(), &[4.0, 2.0, 2.0, 0.0]);
        // Weights 1 and 3: Σ = (4−9, …) → e0 elects −, only τ2 agrees → −3 (disjoint mean of one).
        close(&ties(&base, &[&m1, &m2], &[1.0, 3.0], 0.5, 1.0).unwrap(), &[-3.0, 2.0, 2.0, 0.0]);
        // Density 1, both agree on e2 (2 and 1): weighted mean (1·2 + 1·1)/2 = 1.5; λ = 2 doubles it.
        let r = ties(&[1.0; 4], &[&[5.0, 0.0, 3.0, 1.5], &[-2.0, 3.0, 2.0, 0.0]], &[1.0, 1.0], 1.0, 2.0).unwrap();
        // τ1 = (4, −1, 2, 0.5), τ2 = (−3, 2, 1, −1); Σ = (1, 1, 3, −0.5) → (+, +, +, −).
        // mixed = (4, 2, 1.5, −1) → base + 2·mixed = (9, 5, 4, −1).
        close(&r, &[9.0, 5.0, 4.0, -1.0]);
    }

    #[test]
    fn dare_properties() {
        let base = vec![0.5f32; 4000];
        let m: Vec<f32> = (0..4000).map(|i| 0.5 + (i % 7) as f32 * 0.1 - 0.3).collect();
        // p = 0 is exactly Task Arithmetic with λ·w.
        let a = dare(&base, &[&m], &[1.0], 0.0, 0.7, false, &[1]).unwrap();
        close(&a, &task_arithmetic(&base, &[&m], &[0.7]).unwrap());
        // p = 0.5: every entry is either base or base + 2τ; about half survive.
        let d = dare(&base, &[&m], &[1.0], 0.5, 1.0, false, &[42]).unwrap();
        let mut kept = 0;
        for ((&o, &b), &x) in d.iter().zip(&base).zip(&m) {
            let tau = x - b;
            if tau == 0.0 {
                continue;
            }
            if (o - b).abs() < 1e-7 {
                continue;
            }
            assert!((o - (b + 2.0 * tau)).abs() < 1e-6);
            kept += 1;
        }
        let nonzero = m.iter().zip(&base).filter(|(x, b)| (*x - *b) != 0.0).count();
        let frac = kept as f64 / nonzero as f64;
        assert!((frac - 0.5).abs() < 0.05, "kept {frac}");
        // Same seed → identical; different seed → different.
        assert_eq!(d, dare(&base, &[&m], &[1.0], 0.5, 1.0, false, &[42]).unwrap());
        assert_ne!(d, dare(&base, &[&m], &[1.0], 0.5, 1.0, false, &[43]).unwrap());
        // DARE-TIES with p = 0 equals TIES with density 1.
        let m2: Vec<f32> = (0..4000).map(|i| 0.5 - (i % 5) as f32 * 0.07 + 0.1).collect();
        close(
            &dare(&base, &[&m, &m2], &[1.0, 2.0], 0.0, 1.0, true, &[1, 2]).unwrap(),
            &ties(&base, &[&m, &m2], &[1.0, 2.0], 1.0, 1.0).unwrap(),
        );
        assert!(dare(&base, &[&m], &[1.0], 1.0, 1.0, false, &[1]).is_err());
    }
}
