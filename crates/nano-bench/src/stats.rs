//! Descriptive statistics, confidence intervals and a tiny deterministic PRNG.
//!
//! Everything here is pure and dependency-free so results are reproducible bit for bit
//! (the bootstrap uses a fixed seed).

use serde::{Deserialize, Serialize};

/// Summary of a sample. `cv` is the coefficient of variation (stdev / |mean|).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct Summary {
    pub n: usize,
    pub mean: f64,
    pub median: f64,
    pub stdev: f64,
    pub cv: f64,
    pub iqr: f64,
    pub min: f64,
    pub max: f64,
    pub p95: f64,
    pub p99: f64,
}

impl Summary {
    /// Summarize `values`; non-finite values are ignored. Empty input gives `n = 0`.
    pub fn of(values: &[f64]) -> Summary {
        let mut v: Vec<f64> = values.iter().copied().filter(|x| x.is_finite()).collect();
        if v.is_empty() {
            return Summary::default();
        }
        v.sort_by(f64::total_cmp);
        let n = v.len();
        let mean = v.iter().sum::<f64>() / n as f64;
        let stdev = sample_stdev(&v, mean);
        Summary {
            n,
            mean,
            median: percentile_sorted(&v, 0.5),
            stdev,
            cv: if mean.abs() > f64::EPSILON { stdev / mean.abs() } else { 0.0 },
            iqr: percentile_sorted(&v, 0.75) - percentile_sorted(&v, 0.25),
            min: v[0],
            max: v[n - 1],
            p95: percentile_sorted(&v, 0.95),
            p99: percentile_sorted(&v, 0.99),
        }
    }
}

/// Sample standard deviation (n − 1). Zero for n < 2.
pub fn sample_stdev(values: &[f64], mean: f64) -> f64 {
    if values.len() < 2 {
        return 0.0;
    }
    let ss: f64 = values.iter().map(|x| (x - mean).powi(2)).sum();
    (ss / (values.len() - 1) as f64).sqrt()
}

/// Percentile with linear interpolation between closest ranks (R type 7, NumPy default).
/// `sorted` must be ascending and non-empty; `q` in [0, 1].
pub fn percentile_sorted(sorted: &[f64], q: f64) -> f64 {
    debug_assert!(!sorted.is_empty());
    let q = q.clamp(0.0, 1.0);
    let pos = q * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] + (sorted[hi] - sorted[lo]) * frac
}

/// Median of an unsorted slice (NaN-free). Returns NaN for empty input.
pub fn median(values: &[f64]) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    let mut v = values.to_vec();
    v.sort_by(f64::total_cmp);
    percentile_sorted(&v, 0.5)
}

/// z for a two-sided 95 % interval.
pub const Z95: f64 = 1.959_963_984_540_054;

/// Wilson score interval for a binomial proportion k/n. Returns (0, 1) for n = 0.
pub fn wilson(k: u64, n: u64, z: f64) -> (f64, f64) {
    if n == 0 {
        return (0.0, 1.0);
    }
    let n_f = n as f64;
    let p = k as f64 / n_f;
    let z2 = z * z;
    let denom = 1.0 + z2 / n_f;
    let centre = (p + z2 / (2.0 * n_f)) / denom;
    let half = z * ((p * (1.0 - p) + z2 / (4.0 * n_f)) / n_f).sqrt() / denom;
    ((centre - half).max(0.0), (centre + half).min(1.0))
}

/// Newcombe's hybrid score interval (method 10) for p2 − p1 of two independent proportions.
pub fn newcombe_diff(k1: u64, n1: u64, k2: u64, n2: u64, z: f64) -> (f64, f64) {
    let p1 = if n1 > 0 { k1 as f64 / n1 as f64 } else { 0.0 };
    let p2 = if n2 > 0 { k2 as f64 / n2 as f64 } else { 0.0 };
    let (l1, u1) = wilson(k1, n1, z);
    let (l2, u2) = wilson(k2, n2, z);
    let d = p2 - p1;
    let lo = d - ((p2 - l2).powi(2) + (u1 - p1).powi(2)).sqrt();
    let hi = d + ((u2 - p2).powi(2) + (p1 - l1).powi(2)).sqrt();
    (lo.max(-1.0), hi.min(1.0))
}

/// SplitMix64: tiny, fast, deterministic. Good enough for bootstrap resampling.
#[derive(Debug, Clone)]
pub struct SplitMix64(u64);

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        SplitMix64(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform index in `0..n` (n > 0). Modulo bias is negligible for bootstrap sizes.
    pub fn index(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

/// Percentile bootstrap 95 % CI of `median(b) − median(a)`.
/// Returns `None` if either sample has fewer than 2 values.
pub fn bootstrap_median_diff_ci(a: &[f64], b: &[f64], iters: usize, seed: u64) -> Option<(f64, f64)> {
    if a.len() < 2 || b.len() < 2 || iters == 0 {
        return None;
    }
    let mut rng = SplitMix64::new(seed);
    let mut diffs = Vec::with_capacity(iters);
    let mut ra = vec![0.0; a.len()];
    let mut rb = vec![0.0; b.len()];
    for _ in 0..iters {
        for x in ra.iter_mut() {
            *x = a[rng.index(a.len())];
        }
        for x in rb.iter_mut() {
            *x = b[rng.index(b.len())];
        }
        diffs.push(median(&rb) - median(&ra));
    }
    diffs.sort_by(f64::total_cmp);
    Some((percentile_sorted(&diffs, 0.025), percentile_sorted(&diffs, 0.975)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64, eps: f64) -> bool {
        (a - b).abs() <= eps
    }

    #[test]
    fn summary_basic() {
        let s = Summary::of(&[1.0, 2.0, 3.0, 4.0, 5.0]);
        assert_eq!(s.n, 5);
        assert!(close(s.mean, 3.0, 1e-12));
        assert!(close(s.median, 3.0, 1e-12));
        assert!(close(s.stdev, 2.5f64.sqrt(), 1e-12));
        assert!(close(s.iqr, 2.0, 1e-12));
        assert!(close(s.cv, 2.5f64.sqrt() / 3.0, 1e-12));
        assert_eq!(Summary::of(&[]).n, 0);
        assert_eq!(Summary::of(&[f64::NAN, 2.0]).n, 1);
    }

    #[test]
    fn percentile_interpolates_like_numpy() {
        let v = [10.0, 20.0, 30.0, 40.0];
        assert!(close(percentile_sorted(&v, 0.5), 25.0, 1e-12));
        assert!(close(percentile_sorted(&v, 0.95), 38.5, 1e-12));
        assert!(close(percentile_sorted(&v, 0.0), 10.0, 1e-12));
        assert!(close(percentile_sorted(&v, 1.0), 40.0, 1e-12));
    }

    #[test]
    fn wilson_matches_reference_values() {
        // Reference: 8/10 → [0.4902, 0.9433]; 0/10 → [0, 0.2775]; 50/100 → [0.4038, 0.5962].
        let (lo, hi) = wilson(8, 10, Z95);
        assert!(close(lo, 0.4902, 1e-4) && close(hi, 0.9433, 1e-4), "{lo} {hi}");
        let (lo, hi) = wilson(0, 10, Z95);
        assert!(close(lo, 0.0, 1e-12) && close(hi, 0.2775, 1e-4), "{lo} {hi}");
        let (lo, hi) = wilson(50, 100, Z95);
        assert!(close(lo, 0.4038, 1e-4) && close(hi, 0.5962, 1e-4), "{lo} {hi}");
        assert_eq!(wilson(0, 0, Z95), (0.0, 1.0));
    }

    #[test]
    fn newcombe_reference() {
        // Newcombe (1998) example: 56/70 vs 48/80 → difference p1−p2 = 0.2, CI [0.0524, 0.3339].
        // Our function returns p2 − p1, so pass the groups swapped.
        let (lo, hi) = newcombe_diff(48, 80, 56, 70, Z95);
        assert!(close(lo, 0.0524, 1e-3) && close(hi, 0.3339, 1e-3), "{lo} {hi}");
    }

    #[test]
    fn bootstrap_detects_shift_and_is_deterministic() {
        let a: Vec<f64> = (0..20).map(|i| 100.0 + (i % 5) as f64).collect();
        let b: Vec<f64> = (0..20).map(|i| 120.0 + (i % 5) as f64).collect();
        let ci = bootstrap_median_diff_ci(&a, &b, 2000, 7).unwrap();
        assert!(ci.0 > 0.0, "{ci:?}");
        assert_eq!(ci, bootstrap_median_diff_ci(&a, &b, 2000, 7).unwrap());
        let same = bootstrap_median_diff_ci(&a, &a, 2000, 7).unwrap();
        assert!(same.0 <= 0.0 && same.1 >= 0.0, "{same:?}");
        assert!(bootstrap_median_diff_ci(&[1.0], &a, 10, 1).is_none());
    }
}
