//! Output error with the real Hessian: `tr(ΔW H ΔWᵀ) / tr(W H Wᵀ)`.
//!
//! For a linear layer `y = W x` and calibration inputs with `H = E[x xᵀ]`, the numerator is
//! the mean squared error of the layer output, `E‖(W − Ŵ) x‖²`, and the denominator the
//! mean squared output, so the ratio is the relative output MSE on the calibration
//! distribution — the quantity GPTQ minimizes and the one codec selection must use (G1
//! measured that GPTQ *raises* weight error while lowering output error, so `rel_fro` would
//! pick the wrong codec). The product `ΔW H` runs on the runtime's matmul kernel in chunks of
//! 64 rows (the chunk stays in L2 while `H` streams), ~0.6 s for a 896 × 4864 `down_proj`
//! instead of ~7 s for the naive double loop (measured on the development machine).

use nano_core::{NanoError, NanoResult};
use nano_kernels::{Exec, Format, Matrix};

/// Rows of `d` multiplied per kernel call.
const CHUNK_ROWS: usize = 64;

/// A Hessian prepared for repeated quadratic forms.
#[derive(Debug)]
pub struct Quad {
    h: Matrix,
    n: usize,
}

impl Quad {
    pub fn new(h: &[f32], n: usize) -> NanoResult<Self> {
        if h.len() != n * n {
            return Err(NanoError::InvalidInput(format!("hessian of {} values for {n} inputs", h.len())));
        }
        Ok(Self { h: Matrix::from_f32(n, n, h, Format::F32)?, n })
    }

    /// `Σ_r d_r H d_rᵀ` for `d` = `[rows, n]` (f64 accumulation).
    pub fn form(&self, exec: &Exec, d: &[f32]) -> NanoResult<f64> {
        let n = self.n;
        if n == 0 || !d.len().is_multiple_of(n) {
            return Err(NanoError::InvalidInput(format!("{} values are not rows of {n}", d.len())));
        }
        let mut total = 0f64;
        let mut y = Vec::new();
        for chunk in d.chunks(CHUNK_ROWS * n) {
            let k = chunk.len() / n;
            y.resize(k * n, 0.0);
            // y[r, j] = Σ_i H[j, i] d[r, i] = (d H)[r, j] (H symmetric).
            self.h.matmul(exec, chunk, k, &mut y)?;
            total += chunk.iter().zip(&y).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum::<f64>();
        }
        Ok(total)
    }

    /// `tr(ΔW H ΔWᵀ) / tr(W H Wᵀ)` (0 when the denominator is 0).
    pub fn relative(&self, exec: &Exec, w: &[f32], w_hat: &[f32], denom: Option<f64>) -> NanoResult<f64> {
        if w.len() != w_hat.len() {
            return Err(NanoError::InvalidInput("relative output error: length mismatch".into()));
        }
        let d: Vec<f32> = w.iter().zip(w_hat).map(|(a, b)| a - b).collect();
        let num = self.form(exec, &d)?;
        let den = match denom {
            Some(v) => v,
            None => self.form(exec, w)?,
        };
        Ok(if den > 0.0 { num.max(0.0) / den } else { 0.0 })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_the_naive_quadratic_form() {
        let (rows, n) = (70, 33);
        let mut s = 7u64;
        let mut r = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        };
        let x: Vec<f32> = (0..50 * n).map(|_| r()).collect();
        let mut h = vec![0f32; n * n];
        for t in 0..50 {
            for i in 0..n {
                for j in 0..n {
                    h[i * n + j] += x[t * n + i] * x[t * n + j] / 50.0;
                }
            }
        }
        let w: Vec<f32> = (0..rows * n).map(|_| r()).collect();
        let wh: Vec<f32> = w.iter().map(|v| v + 0.01 * r()).collect();
        let exec = Exec::new(2).unwrap();
        let q = Quad::new(&h, n).unwrap();
        let got = q.relative(&exec, &w, &wh, None).unwrap();
        let want = nano_genome::gptq::output_rel_error(&w, &wh, n, &h).powi(2);
        assert!((got - want).abs() <= 1e-5 * want, "{got} vs {want}");
        assert_eq!(q.relative(&exec, &w, &w, None).unwrap(), 0.0);
        assert!(q.form(&exec, &w[..n + 1]).is_err());
    }
}
