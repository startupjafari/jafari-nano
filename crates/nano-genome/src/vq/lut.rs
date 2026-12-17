//! Matrix–vector product computed directly on the VQ representation (reference, scalar).
//!
//! `y = W x` with `W[r, b·d + j] = s(r, b) · Σ_m C[p(b)][m][i(r, b, m)][j]` splits into
//! `y_r = Σ_b s(r, b) Σ_m ⟨C[p(b)][m][i(r, b, m)], x_b⟩`. The inner products depend on the
//! block `b` and the codeword only, not on the row, so they are computed **once per block**
//! into a lookup table of `M · 2^k` entries; every row then costs `nb · M` table lookups and
//! additions instead of `cols` multiply-adds, and the weights are never expanded.
//!
//! Cost: building the tables is `cols · M · 2^k` multiply-adds; the gathers are
//! `rows · cols · M / d`. It beats the dense `rows · cols` when `2^k ≪ rows` and `M/d < 1`
//! (e.g. `k = 8`, `d = 4`, `rows ≥ 1024`). A runtime kernel would keep the table in L1 (one
//! block's table is `M · 2^k` floats — 1 KiB for `k = 8`), quantize it to int8/f16 and
//! vectorize the gathers (shuffle-based lookups for `k ≤ 4`, AVX2 gathers beyond).
//!
//! Requirement: the scale must be constant inside a sub-vector — always true for
//! [`ScaleMode::None`] and [`ScaleMode::Row`], and for [`ScaleMode::Group`] when `g % d == 0`.

use super::{ScaleMode, VqMatrix};
use crate::{Encoded, SharedStore};
use nano_core::{NanoError, NanoResult};

/// Largest whole-matrix table (floats) built at once: 16 MiB.
const FULL_TABLE_MAX: usize = 1 << 22;

/// `y = W x` for an encoded VQ-family tensor without decoding `W` (parses it first; a
/// runtime parses once and calls [`VqMatrix::lut_matvec`] per token).
pub fn lut_matvec(e: &Encoded, shared: &SharedStore, x: &[f32]) -> NanoResult<Vec<f32>> {
    VqMatrix::parse(e, shared)?.lut_matvec(x)
}

impl VqMatrix {
    /// `y = W x` through per-block lookup tables of codeword·x products. `x` has `cols` values.
    pub fn lut_matvec(&self, x: &[f32]) -> NanoResult<Vec<f32>> {
        self.lut_matvec_with(x, FULL_TABLE_MAX)
    }

    /// `full_max`: largest whole-matrix table; above it the per-block path is used.
    pub(crate) fn lut_matvec_with(&self, x: &[f32], full_max: usize) -> NanoResult<Vec<f32>> {
        let ps = self;
        if x.len() != ps.cols {
            return Err(NanoError::InvalidInput(format!("lut_matvec: x has {} values, cols {}", x.len(), ps.cols)));
        }
        if let ScaleMode::Group(g) = ps.scale
            && g % ps.d != 0
        {
            return Err(NanoError::Unsupported(format!("lut_matvec: group {g} is not a multiple of d {}", ps.d)));
        }
        let (d, m, kc, nb) = (ps.d, ps.m, ps.kc, ps.nb);
        let per_vector_scale = matches!(ps.scale, ScaleMode::Group(_));
        // Zero-padded input block (padded weights are never used, padded x is 0).
        let block = |b: usize, xb: &mut [f32]| {
            xb.iter_mut().for_each(|v| *v = 0.0);
            let hi = ((b + 1) * d).min(ps.cols);
            xb[..hi - b * d].copy_from_slice(&x[b * d..hi]);
        };
        let fill = |b: usize, xb: &[f32], tab: &mut [f32]| {
            let sp = ps.subspace(b);
            for mi in 0..m {
                for c in 0..kc {
                    let cw = ps.codeword(sp, mi, c as u32);
                    tab[mi * kc + c] = cw.iter().zip(xb).map(|(a, b)| a * b).sum();
                }
            }
        };
        let mut xb = vec![0f32; d];
        let mut y = vec![0f64; ps.rows];
        if nb * m * kc <= full_max {
            // Whole table first (entry order = code order: block → stage → codeword), then
            // every row is one sequential pass over its codes.
            let mut tab = vec![0f32; nb * m * kc];
            for b in 0..nb {
                block(b, &mut xb);
                fill(b, &xb, &mut tab[b * m * kc..(b + 1) * m * kc]);
            }
            for (r, acc) in y.iter_mut().enumerate() {
                let codes = &ps.codes[r * nb * m..(r + 1) * nb * m];
                if per_vector_scale {
                    for b in 0..nb {
                        let mut part = 0f32;
                        for mi in 0..m {
                            let t = b * m + mi;
                            part += tab[t * kc + codes[t] as usize];
                        }
                        *acc += f64::from(ps.scale_at(r, b * d) * part);
                    }
                } else {
                    let sum: f32 = codes.iter().enumerate().map(|(t, &c)| tab[t * kc + c as usize]).sum();
                    *acc = f64::from(sum);
                }
            }
        } else {
            // Huge codebooks: one block's table at a time (bounded memory, strided codes).
            let mut tab = vec![0f32; m * kc];
            for b in 0..nb {
                block(b, &mut xb);
                fill(b, &xb, &mut tab);
                for (r, acc) in y.iter_mut().enumerate() {
                    let cs = &ps.codes[(r * nb + b) * m..(r * nb + b + 1) * m];
                    let part: f32 = cs.iter().enumerate().map(|(mi, &c)| tab[mi * kc + c as usize]).sum();
                    let s = if per_vector_scale { ps.scale_at(r, b * d) } else { 1.0 };
                    *acc += f64::from(s * part);
                }
            }
        }
        Ok(y.into_iter()
            .enumerate()
            .map(|(r, v)| match ps.scale {
                ScaleMode::Row => v as f32 * ps.scale_at(r, 0),
                _ => v as f32,
            })
            .collect())
    }
}
