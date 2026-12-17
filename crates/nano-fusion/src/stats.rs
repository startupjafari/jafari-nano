//! Vector statistics and the deterministic random source shared by analysis and merges.
//!
//! Sums run in f64 in index order, so every statistic is reproducible bit for bit on one
//! platform; nothing here is multithreaded.

use crate::NanoResult;
use nano_core::NanoError;

pub fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| f64::from(x) * f64::from(y)).sum()
}

pub fn norm(a: &[f32]) -> f64 {
    dot(a, a).sqrt()
}

/// Cosine similarity; `None` when either vector is (numerically) zero.
pub fn cosine(a: &[f32], b: &[f32]) -> Option<f64> {
    let (na, nb) = (norm(a), norm(b));
    if na <= f64::MIN_POSITIVE || nb <= f64::MIN_POSITIVE {
        return None;
    }
    Some((dot(a, b) / (na * nb)).clamp(-1.0, 1.0))
}

/// `‖a − b‖ / ‖a‖`; `None` when `a` is zero.
pub fn rel_distance(a: &[f32], b: &[f32]) -> Option<f64> {
    let na = norm(a);
    if na <= f64::MIN_POSITIVE {
        return None;
    }
    let d: f64 = a.iter().zip(b).map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2)).sum();
    Some(d.sqrt() / na)
}

/// Number of non-finite values.
pub fn count_nonfinite(a: &[f32]) -> u64 {
    a.iter().filter(|v| !v.is_finite()).count() as u64
}

/// Fail with `Integrity` if a tensor read from disk holds NaN/Inf: merging such a tensor
/// would silently spread the corruption.
pub fn require_finite(name: &str, what: &str, a: &[f32]) -> NanoResult<()> {
    let bad = count_nonfinite(a);
    if bad > 0 {
        return Err(NanoError::Integrity(format!("{what}: tensor {name} holds {bad} NaN/Inf values")));
    }
    Ok(())
}

/// Mask of exactly `k` entries with the largest `|v|`; ties at the threshold go to the
/// lower index, so the result is deterministic. O(n) via selection, not a full sort.
pub fn top_k_mask(v: &[f32], k: usize) -> Vec<bool> {
    let n = v.len();
    if k >= n {
        return vec![true; n];
    }
    if k == 0 {
        return vec![false; n];
    }
    let mut mags: Vec<f32> = v.iter().map(|x| x.abs()).collect();
    let (_, thr, _) = mags.select_nth_unstable_by(n - k, f32::total_cmp);
    let thr = *thr;
    drop(mags);
    let above = v.iter().filter(|x| x.abs() > thr).count();
    let mut at_thr = k - above;
    v.iter()
        .map(|x| {
            let m = x.abs();
            if m > thr {
                true
            } else if m == thr && at_thr > 0 {
                at_thr -= 1;
                true
            } else {
                false
            }
        })
        .collect()
}

/// Energy profile of a vector: the share of `Σ v²` carried by the largest entries.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnergyProfile {
    /// Share of energy in the top 1 % of entries by magnitude.
    pub top1: f64,
    /// Share of energy in the top 10 % of entries.
    pub top10: f64,
    /// Smallest fraction of entries that carries 90 % of the energy.
    pub density_for_90: f64,
}

/// Sorts a copy of the squared values (O(n log n)); callers sample large tensors first.
pub fn energy_profile(v: &[f32]) -> Option<EnergyProfile> {
    let n = v.len();
    let mut sq: Vec<f64> = v.iter().map(|&x| f64::from(x) * f64::from(x)).collect();
    let total: f64 = sq.iter().sum();
    if n == 0 || total <= f64::MIN_POSITIVE {
        return None;
    }
    sq.sort_unstable_by(|a, b| b.total_cmp(a));
    let share = |frac: f64| -> f64 {
        let k = ((frac * n as f64).ceil() as usize).clamp(1, n);
        sq[..k].iter().sum::<f64>() / total
    };
    let mut acc = 0.0;
    let mut k90 = n;
    for (i, &s) in sq.iter().enumerate() {
        acc += s;
        if acc >= 0.9 * total {
            k90 = i + 1;
            break;
        }
    }
    Some(EnergyProfile { top1: share(0.01), top10: share(0.10), density_for_90: k90 as f64 / n as f64 })
}

/// Median of finite values (`None` for an empty slice).
pub fn median(values: &[f64]) -> Option<f64> {
    let mut v: Vec<f64> = values.iter().copied().filter(|x| x.is_finite()).collect();
    if v.is_empty() {
        return None;
    }
    v.sort_unstable_by(f64::total_cmp);
    let m = v.len() / 2;
    Some(if v.len().is_multiple_of(2) { (v[m - 1] + v[m]) / 2.0 } else { v[m] })
}

pub fn mean(values: &[f64]) -> Option<f64> {
    if values.is_empty() { None } else { Some(values.iter().sum::<f64>() / values.len() as f64) }
}

/// SplitMix64: tiny, fast, statistically sound for dropout masks and search mutations,
/// and fully specified — the same seed gives the same merge on every platform.
#[derive(Debug, Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)` with 53 random bits.
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// Standard normal (Box–Muller).
    pub fn gaussian(&mut self) -> f64 {
        let u1 = self.next_f64().max(f64::MIN_POSITIVE);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

/// Seed of the random stream for one (tensor, model) pair. Derived from the name rather
/// than the processing order, so sharding or reordering never changes a DARE mask.
pub fn tensor_seed(seed: u64, name: &str, model: usize) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in name.bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    let mut r = Rng::new(seed ^ h.rotate_left(17) ^ (model as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93));
    r.next_u64()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic_vector_stats() {
        assert_eq!(dot(&[1.0, 2.0], &[3.0, 4.0]), 11.0);
        assert_eq!(norm(&[3.0, 4.0]), 5.0);
        assert_eq!(cosine(&[1.0, 0.0], &[0.0, 2.0]), Some(0.0));
        assert_eq!(cosine(&[0.0, 0.0], &[0.0, 2.0]), None);
        assert_eq!(rel_distance(&[3.0, 4.0], &[3.0, 4.0]), Some(0.0));
        assert_eq!(rel_distance(&[3.0, 4.0], &[0.0, 0.0]), Some(1.0));
        assert_eq!(median(&[3.0, 1.0, 2.0]), Some(2.0));
        assert_eq!(median(&[4.0, 1.0, 2.0, 3.0]), Some(2.5));
    }

    #[test]
    fn top_k_is_exact_and_deterministic() {
        let v = [1.0, -3.0, 2.0, -2.0, 0.5];
        assert_eq!(top_k_mask(&v, 2), vec![false, true, true, false, false]);
        assert_eq!(top_k_mask(&v, 3), vec![false, true, true, true, false]);
        assert_eq!(top_k_mask(&v, 0), vec![false; 5]);
        assert_eq!(top_k_mask(&v, 9), vec![true; 5]);
        // All equal: the lowest indices win.
        assert_eq!(top_k_mask(&[1.0; 4], 2), vec![true, true, false, false]);
    }

    #[test]
    fn energy_profile_hand_checked() {
        // Energies 9, 1, 0, 0 ... (100 entries): top 1 % = 1 entry = 9/10.
        let mut v = vec![0.0f32; 100];
        v[0] = 3.0;
        v[1] = 1.0;
        let p = energy_profile(&v).unwrap();
        assert!((p.top1 - 0.9).abs() < 1e-12);
        assert!((p.top10 - 1.0).abs() < 1e-12);
        assert!((p.density_for_90 - 0.01).abs() < 1e-12);
        assert!(energy_profile(&[0.0; 4]).is_none());
    }

    #[test]
    fn rng_is_reproducible() {
        let a: Vec<u64> = {
            let mut r = Rng::new(7);
            (0..4).map(|_| r.next_u64()).collect()
        };
        let mut r = Rng::new(7);
        assert_eq!(a, (0..4).map(|_| r.next_u64()).collect::<Vec<_>>());
        assert_ne!(tensor_seed(1, "a", 0), tensor_seed(1, "a", 1));
        assert_ne!(tensor_seed(1, "a", 0), tensor_seed(1, "b", 0));
        assert_eq!(tensor_seed(1, "a", 0), tensor_seed(1, "a", 0));
        let mut r = Rng::new(3);
        let m = (0..20000).map(|_| r.next_f64()).sum::<f64>() / 20000.0;
        assert!((m - 0.5).abs() < 0.01);
    }
}
