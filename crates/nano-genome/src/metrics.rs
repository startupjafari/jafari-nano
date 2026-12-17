//! Reconstruction error metrics. All accumulate in f64.

/// Error summary of a reconstruction `w_hat` of `w`.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ErrorStats {
    /// Mean squared error.
    pub mse: f64,
    /// Relative Frobenius error `‖W − Ŵ‖ / ‖W‖`.
    pub rel_fro: f64,
    /// Signal-to-quantization-noise ratio in dB (`+inf` for an exact match).
    pub sqnr_db: f64,
    /// Largest absolute element error.
    pub max_abs: f64,
    /// Importance-weighted relative error `Σ_j imp_j Σ_i (ΔW_ij)² / Σ_j imp_j Σ_i W_ij²`
    /// — a proxy for the relative error of the layer *output* `W x` (activation-aware).
    /// `None` without calibration.
    pub output_rel: Option<f64>,
}

/// Compare `w_hat` against `w` (both `[rows, cols]` row-major).
pub fn compare(w: &[f32], w_hat: &[f32], cols: usize, importance: Option<&[f32]>) -> ErrorStats {
    assert_eq!(w.len(), w_hat.len(), "compare: length mismatch");
    let (mut se, mut sig, mut max_abs) = (0f64, 0f64, 0f64);
    for (&a, &b) in w.iter().zip(w_hat) {
        let d = f64::from(a) - f64::from(b);
        se += d * d;
        sig += f64::from(a) * f64::from(a);
        max_abs = max_abs.max(d.abs());
    }
    let n = w.len().max(1) as f64;
    let output_rel = importance.filter(|imp| cols > 0 && imp.len() == cols).map(|imp| {
        let (mut num, mut den) = (0f64, 0f64);
        for (i, (&a, &b)) in w.iter().zip(w_hat).enumerate() {
            let s = f64::from(imp[i % cols]);
            let d = f64::from(a) - f64::from(b);
            num += s * d * d;
            den += s * f64::from(a) * f64::from(a);
        }
        if den > 0.0 { (num / den).sqrt() } else { 0.0 }
    });
    ErrorStats {
        mse: se / n,
        rel_fro: if sig > 0.0 { (se / sig).sqrt() } else { se.sqrt() },
        sqnr_db: if se > 0.0 { 10.0 * (sig / se).log10() } else { f64::INFINITY },
        max_abs,
        output_rel,
    }
}

/// Bits per weight for `bytes` spent on `numel` weights.
pub fn bits_per_weight(bytes: u64, numel: u64) -> f64 {
    bytes as f64 * 8.0 / numel.max(1) as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_match_has_infinite_sqnr() {
        let s = compare(&[1.0, 2.0], &[1.0, 2.0], 2, None);
        assert_eq!(s.mse, 0.0);
        assert!(s.sqnr_db.is_infinite());
    }

    #[test]
    fn importance_weights_columns() {
        // Error only in column 1, which has zero importance → no output error.
        let w = [1.0, 1.0, 1.0, 1.0];
        let w_hat = [1.0, 0.0, 1.0, 0.0];
        let s = compare(&w, &w_hat, 2, Some(&[1.0, 0.0]));
        assert_eq!(s.output_rel, Some(0.0));
        assert!(s.rel_fro > 0.7);
    }
}
