//! GPTQ: scalar quantization with second-order error feedback (Frantar et al., 2022).
//!
//! The layer error to minimize is `‖(W − Ŵ) Xᵀ‖² = Σ_rows Δwᵀ H Δw` with `H = XᵀX / n`
//! (`EncodeCtx::calibration.hessian`, `cols × cols`). Columns are quantized one at a
//! time; after column `i` is fixed, the not-yet-quantized columns of the same row are
//! moved to the exact least-squares optimum given everything fixed so far (the OBS
//! update `δ = −(w_i − q_i) / U_ii · U_{i, i+1..}`), where `U` is the upper Cholesky
//! factor of `H⁻¹` — the reformulation that makes GPTQ stable and fast.
//!
//! Details, as implemented here:
//! - dead inputs (`H_jj = 0`) get `H_jj = 1` and weight 0, as in the reference code;
//! - damping `λ = damp · mean(diag H)` (default `damp = 0.01`) is added to the diagonal;
//!   if `H + λI` still fails to factor, `λ` is multiplied by 10 (up to 4 times);
//! - `U` is computed without forming `H⁻¹`: with `J` the reversal permutation,
//!   `chol(J H J) = L̃` gives `U = J L̃⁻¹ J` (one Cholesky + one triangular inverse);
//! - rows are independent given `U`, so they are processed in batches of 16 (so that
//!   each row of `U` is read once per batch) on up to four threads. This is the same
//!   arithmetic as GPTQ's lazy-batch column blocks, reassociated;
//! - groups (along the input dimension, the `rtn` layout) are chosen when the first
//!   column of the group is reached, from the **updated** weights (GPTQ's
//!   `groupsize` behaviour); with **act-order** (columns in decreasing `H_jj`) the groups
//!   are fixed up front from the original weights ("static groups"), so the stored layout
//!   stays the plain `rtn` one and the decoder needs no column permutation;
//! - with `rotate`, `W` and `H` are first rotated consistently (`W' = W Rᵀ`,
//!   `H' = R H Rᵀ`, see [`crate::rotate`]) and the result is a `hadamard-rtn` tensor —
//!   QuIP-style incoherence plus GPTQ.
//!
//! The output is a `rtn` (or `hadamard-rtn`) tensor with `alg = "gptq"`: decoding is
//! shared with round-to-nearest; only the choice of codes differs.

use crate::rotate::Rotation;
use crate::scalar::{self, GroupParams, QMatrix, RtnConfig, group_params, par_map};
use crate::{EncodeCtx, Encoded, TensorCodec, TensorView};
use nano_core::{NanoError, NanoResult};

/// Rows quantized together (each row of `U` is streamed once per batch).
const ROW_BATCH: usize = 16;

/// GPTQ codec configuration.
#[derive(Debug, Clone, Copy)]
pub struct Gptq {
    pub cfg: RtnConfig,
    /// Quantize columns in decreasing order of `H_jj` (static groups).
    pub act_order: bool,
    /// Relative damping (fraction of the mean Hessian diagonal).
    pub damp: f64,
    /// Rotate `W` and `H` with the randomized Hadamard transform first.
    pub rotate: bool,
}

impl Gptq {
    pub fn new(cfg: RtnConfig) -> Self {
        Self { cfg, act_order: false, damp: 0.01, rotate: false }
    }
}

/// `U` (upper triangular, row-major `n × n`) with `UᵀU = (H + λI)⁻¹`, plus the `λ` used.
#[derive(Debug, Clone)]
pub struct Prepared {
    pub n: usize,
    pub u: Vec<f64>,
    pub lambda: f64,
}

/// Block size of the factorizations (a 64-wide f64 row slice is 512 B, so the panel rows a
/// thread touches stay in L1/L2).
const BLOCK: usize = 64;

/// Worker threads for the factorizations (the machine's logical CPUs, at most 8).
fn workers() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get()).clamp(1, 8)
}

/// Run `f(item)` for every item, handing items to threads dynamically (work sizes differ:
/// triangular loops). Items are taken in order, so the result does not depend on timing.
fn par_each<T: Send>(items: Vec<T>, f: impl Fn(T) + Sync) {
    let threads = workers().min(items.len());
    if threads <= 1 {
        items.into_iter().for_each(f);
        return;
    }
    let queue = std::sync::Mutex::new(items.into_iter());
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| {
                loop {
                    let next = queue.lock().unwrap_or_else(|e| e.into_inner()).next();
                    match next {
                        Some(item) => f(item),
                        None => break,
                    }
                }
            });
        }
    });
}

/// `Σ a_i b_i` with four independent accumulators (vectorizable, fixed summation order).
#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = [0f64; 4];
    let (ca, ra) = a.as_chunks::<4>();
    let (cb, rb) = b[..a.len()].as_chunks::<4>();
    for (x, y) in ca.iter().zip(cb) {
        for k in 0..4 {
            acc[k] += x[k] * y[k];
        }
    }
    let tail: f64 = ra.iter().zip(rb).map(|(x, y)| x * y).sum();
    (acc[0] + acc[1]) + (acc[2] + acc[3]) + tail
}

/// Lower Cholesky factor of the symmetric positive definite `a` (row-major `n × n`; only
/// the lower triangle is read), or `None` if a pivot is not positive.
///
/// Right-looking blocked algorithm: factor the diagonal block, solve the panel below it,
/// then subtract `L21 L21ᵀ` from the trailing lower triangle. The panel is copied into a
/// contiguous buffer so the trailing rows can be updated in parallel (one thread per row
/// chunk) without aliasing. ~n³/6 multiply-adds, almost all in the parallel update.
fn cholesky(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut l = a.to_vec();
    // Only the lower triangle is meaningful; clear the rest so the result is exactly L.
    for i in 0..n {
        l[i * n + i + 1..(i + 1) * n].fill(0.0);
    }
    for k0 in (0..n).step_by(BLOCK) {
        let k1 = (k0 + BLOCK).min(n);
        let b = k1 - k0;
        // 1. Diagonal block (columns < k0 already subtracted by earlier trailing updates).
        for i in k0..k1 {
            for j in k0..=i {
                let v = l[i * n + j] - dot(&l[i * n + k0..i * n + j], &l[j * n + k0..j * n + j]);
                if i == j {
                    if !(v > 0.0 && v.is_finite()) {
                        return None;
                    }
                    l[i * n + i] = v.sqrt();
                } else {
                    l[i * n + j] = v / l[j * n + j];
                }
            }
        }
        if k1 == n {
            break;
        }
        let diag: Vec<f64> = (k0..k1).flat_map(|i| l[i * n + k0..i * n + k1].to_vec()).collect();
        // 2. Panel: rows below solve x L_kkᵀ = a (row by row, independent).
        let (_, below) = l.split_at_mut(k1 * n);
        par_each(below.chunks_mut(n * 8).collect(), |rows| {
            for row in rows.chunks_mut(n) {
                for j in 0..b {
                    let v = row[k0 + j] - dot(&row[k0..k0 + j], &diag[j * b..j * b + j]);
                    row[k0 + j] = v / diag[j * b + j];
                }
            }
        });
        // 3. Trailing update of the lower triangle with the panel (copied, read-only).
        let panel: Vec<f64> = (k1..n).flat_map(|i| l[i * n + k0..i * n + k1].to_vec()).collect();
        let (_, below) = l.split_at_mut(k1 * n);
        let chunks: Vec<(usize, &mut [f64])> =
            below.chunks_mut(n * 4).enumerate().map(|(c, rows)| (k1 + 4 * c, rows)).collect();
        par_each(chunks, |(i0, rows)| {
            for (r, row) in rows.chunks_mut(n).enumerate() {
                let i = i0 + r;
                let pi = &panel[(i - k1) * b..(i - k1 + 1) * b];
                for j in k1..=i {
                    row[j] -= dot(pi, &panel[(j - k1) * b..(j - k1 + 1) * b]);
                }
            }
        });
    }
    Some(l)
}

/// Inverse of a lower-triangular matrix (row-major).
///
/// Column blocks are independent: block `J` solves `L X = E_J` by blocked forward
/// substitution, `X_I = L_II⁻¹ (E_IJ − Σ_{K<I} L_IK X_K)`, accumulated as row `axpy`s
/// (vectorizable, no reductions). Blocks run in parallel; ~n³/6 multiply-adds.
fn lower_inverse(l: &[f64], n: usize) -> Vec<f64> {
    let blocks: Vec<usize> = (0..n).step_by(BLOCK).collect();
    let results = std::sync::Mutex::new(Vec::with_capacity(blocks.len()));
    par_each(blocks, |j0| {
        let j1 = (j0 + BLOCK).min(n);
        let b = j1 - j0;
        // X: rows j0..n of columns j0..j1 (rows above j0 are zero).
        let mut x = vec![0f64; (n - j0) * b];
        for i in j0..n {
            let (done, cur) = x.split_at_mut((i - j0) * b);
            let acc = &mut cur[..b];
            if i < j1 {
                acc[i - j0] = 1.0;
            }
            let lrow = &l[i * n..i * n + i];
            for (k, &c) in lrow.iter().enumerate().skip(j0) {
                if c != 0.0 {
                    let xk = &done[(k - j0) * b..(k - j0 + 1) * b];
                    for (a, &v) in acc.iter_mut().zip(xk) {
                        *a -= c * v;
                    }
                }
            }
            let d = l[i * n + i];
            acc.iter_mut().for_each(|a| *a /= d);
        }
        results.lock().unwrap_or_else(|e| e.into_inner()).push((j0, x));
    });
    let mut m = vec![0f64; n * n];
    for (j0, x) in results.into_inner().unwrap_or_else(|e| e.into_inner()) {
        let b = (j0 + BLOCK).min(n) - j0;
        for i in j0..n {
            m[i * n + j0..i * n + j0 + b].copy_from_slice(&x[(i - j0) * b..(i - j0 + 1) * b]);
        }
    }
    m
}

/// Factor `H + λI` (`h`: symmetric, row-major, already permuted) into the GPTQ `U`.
pub fn prepare(h: &[f64], n: usize, damp: f64) -> NanoResult<Prepared> {
    let mean_diag = (0..n).map(|j| h[j * n + j]).sum::<f64>() / n.max(1) as f64;
    let mut lambda = damp * mean_diag;
    if lambda.is_nan() || lambda <= 0.0 {
        lambda = 1e-8;
    }
    for _ in 0..5 {
        // J (H + λI) J: reverse rows and columns.
        let mut rev = vec![0f64; n * n];
        for a in 0..n {
            for b in 0..n {
                rev[a * n + b] = h[(n - 1 - a) * n + (n - 1 - b)];
            }
            rev[a * n + a] += lambda;
        }
        if let Some(l) = cholesky(&rev, n) {
            let m = lower_inverse(&l, n);
            let mut u = vec![0f64; n * n];
            for a in 0..n {
                for b in a..n {
                    u[a * n + b] = m[(n - 1 - a) * n + (n - 1 - b)];
                }
            }
            return Ok(Prepared { n, u, lambda });
        }
        lambda *= 10.0;
    }
    Err(NanoError::InvalidInput("gptq: Hessian is not positive definite even after damping".into()))
}

/// The data-independent part of GPTQ for one Hessian: dead inputs, column order and the
/// factor `U`. Computing it is `O(cols³)`; quantizing with it is `O(rows · cols²)`, so one
/// factor serves every bit width / group size / symmetry quantized against the same `H`
/// (the pipeline encodes several candidates per tensor, and q/k/v and gate/up share `H`).
#[derive(Debug, Clone)]
pub struct Factor {
    pub n: usize,
    pub act_order: bool,
    pub dead: Vec<bool>,
    /// `diag(H)` after dead inputs are set to 1 (clipping-search weights).
    pub diag: Vec<f32>,
    /// Column order (identity without act-order).
    pub perm: Vec<usize>,
    pub prep: Prepared,
}

/// Factor `h` (`n × n`) for [`quantize_with`].
pub fn factor(h: &[f32], n: usize, act_order: bool, damp: f64) -> NanoResult<Factor> {
    if h.len() != n * n {
        return Err(NanoError::InvalidInput(format!("gptq: Hessian of {} values for {n} inputs", h.len())));
    }
    if h.iter().any(|v| !v.is_finite()) {
        return Err(NanoError::InvalidInput("gptq: non-finite Hessian".into()));
    }
    let mut hd: Vec<f64> = h.iter().map(|&v| f64::from(v)).collect();
    let dead: Vec<bool> = (0..n).map(|j| hd[j * n + j] <= 0.0).collect();
    for j in (0..n).filter(|&j| dead[j]) {
        hd[j * n + j] = 1.0;
    }
    let diag: Vec<f32> = (0..n).map(|j| hd[j * n + j] as f32).collect();
    let mut perm: Vec<usize> = (0..n).collect();
    if act_order {
        perm.sort_by(|&a, &b| diag[b].total_cmp(&diag[a]).then(a.cmp(&b)));
    }
    let hp = if act_order {
        let mut hp = vec![0f64; n * n];
        for a in 0..n {
            for b in 0..n {
                hp[a * n + b] = hd[perm[a] * n + perm[b]];
            }
        }
        hp
    } else {
        hd
    };
    let prep = prepare(&hp, n, damp)?;
    Ok(Factor { n, act_order, dead, diag, perm, prep })
}

/// Quantize `[rows, cols]` weights with GPTQ against Hessian `h` (`cols × cols`).
pub fn quantize(
    cfg: &RtnConfig,
    data: &[f32],
    rows: usize,
    cols: usize,
    h: &[f32],
    act_order: bool,
    damp: f64,
) -> NanoResult<QMatrix> {
    cfg.validate()?;
    if rows.checked_mul(cols) != Some(data.len()) || h.len() != cols * cols {
        return Err(NanoError::InvalidInput(format!("gptq: [{rows}, {cols}] weights, Hessian of {} values", h.len())));
    }
    let f = factor(h, cols, act_order, damp)?;
    quantize_with(cfg, data, rows, cols, &f)
}

/// GPTQ with a precomputed [`Factor`] of the Hessian.
pub fn quantize_with(cfg: &RtnConfig, data: &[f32], rows: usize, cols: usize, f: &Factor) -> NanoResult<QMatrix> {
    cfg.validate()?;
    let n = cols;
    if rows.checked_mul(cols) != Some(data.len()) || f.n != n {
        return Err(NanoError::InvalidInput(format!("gptq: [{rows}, {cols}] weights, factor for {} inputs", f.n)));
    }
    if data.iter().any(|v| !v.is_finite()) {
        return Err(NanoError::InvalidInput("gptq: non-finite weights".into()));
    }
    let (dead, diag, perm, prep, act_order) = (&f.dead, &f.diag, &f.perm, &f.prep, f.act_order);
    let imp = (cfg.search > 0).then_some(diag.as_slice());
    let gl = cfg.group_len(cols);
    let gpr = cols.div_ceil(gl);
    let qmax = cfg.qmax();
    let u = &prep.u;
    let batches = rows.div_ceil(ROW_BATCH);
    let results = par_map(batches, |bi| -> NanoResult<Vec<(Vec<u8>, Vec<GroupParams>)>> {
        let r0 = bi * ROW_BATCH;
        let r1 = (r0 + ROW_BATCH).min(rows);
        let mut ws: Vec<Vec<f64>> = Vec::with_capacity(r1 - r0);
        let mut gps: Vec<Vec<Option<GroupParams>>> = Vec::with_capacity(r1 - r0);
        for r in r0..r1 {
            let row = &data[r * cols..(r + 1) * cols];
            let clean: Vec<f32> = (0..n).map(|j| if dead[j] { 0.0 } else { row[j] }).collect();
            ws.push(perm.iter().map(|&j| f64::from(clean[j])).collect());
            let mut g = vec![None; gpr];
            if act_order {
                for (gi, slot) in g.iter_mut().enumerate() {
                    let (a, b) = (gi * gl, ((gi + 1) * gl).min(cols));
                    *slot = Some(group_params(cfg, &clean[a..b], imp.map(|i| &i[a..b]))?);
                }
            }
            gps.push(g);
        }
        let mut codes = vec![vec![0u8; cols]; r1 - r0];
        for i in 0..n {
            let col = perm[i];
            let gi = col / gl;
            let urow = &u[i * n..(i + 1) * n];
            let d = urow[i];
            for ((w, g), c) in ws.iter_mut().zip(gps.iter_mut()).zip(codes.iter_mut()) {
                if g[gi].is_none() {
                    // No act-order: perm is the identity and `col` starts its group.
                    let (a, b) = (gi * gl, ((gi + 1) * gl).min(cols));
                    let cur: Vec<f32> = w[a..b].iter().map(|&v| v as f32).collect();
                    g[gi] = Some(group_params(cfg, &cur, imp.map(|x| &x[a..b]))?);
                }
                let gp = g[gi].as_ref().expect("set above");
                let q = gp.code(w[i] as f32, qmax);
                c[col] = q;
                let err = (w[i] - f64::from(gp.value(q))) / d;
                for (wj, &uj) in w[i + 1..].iter_mut().zip(&urow[i + 1..]) {
                    *wj -= err * uj;
                }
            }
        }
        Ok(codes
            .into_iter()
            .zip(gps)
            .map(|(c, g)| (c, g.into_iter().map(|x| x.expect("every group visited")).collect()))
            .collect())
    });
    let mut codes = Vec::with_capacity(rows * cols);
    let mut groups = Vec::with_capacity(rows * gpr);
    for batch in results {
        for (c, g) in batch? {
            codes.extend_from_slice(&c);
            groups.extend_from_slice(&g);
        }
    }
    Ok(QMatrix { cfg: *cfg, rows, cols, groups, codes })
}

impl TensorCodec for Gptq {
    fn id(&self) -> String {
        let mut s = format!("{}-{}", if self.rotate { "hadamard-gptq" } else { "gptq" }, self.cfg.tag());
        if self.act_order {
            s.push_str("-ao");
        }
        s
    }

    fn encode(&self, t: &TensorView<'_>, ctx: &EncodeCtx<'_>) -> NanoResult<Encoded> {
        let h = ctx
            .calibration
            .hessian
            .ok_or_else(|| NanoError::InvalidInput(format!("gptq: {} needs a calibration Hessian", t.name)))?;
        if h.len() != t.cols * t.cols {
            return Err(NanoError::InvalidInput(format!("gptq: Hessian of {} values for {} inputs", h.len(), t.cols)));
        }
        if self.rotate {
            let rot = Rotation::new(t.cols, ctx.seed);
            let w = rot.rotate_rows(t.data, t.rows);
            let hr = rot.rotate_hessian(h);
            let q = quantize(&self.cfg, &w, t.rows, rot.p, &hr, self.act_order, self.damp)?;
            return Ok(rot.encoded(&q, ctx.seed, "gptq", t.shape));
        }
        let q = quantize(&self.cfg, t.data, t.rows, t.cols, h, self.act_order, self.damp)?;
        let (params, payload) = q.to_parts("gptq");
        Ok(Encoded {
            codec: scalar::CODEC.into(),
            params,
            payload,
            shape: t.shape.to_vec(),
            shared_refs: Vec::new(),
            correction: None,
        })
    }
}

/// Relative output error `sqrt(Σ_rows Δwᵀ H Δw / Σ_rows wᵀ H w)` — the quantity GPTQ
/// minimizes, i.e. `‖(W − Ŵ)Xᵀ‖ / ‖W Xᵀ‖` for `H = XᵀX/n`.
pub fn output_rel_error(w: &[f32], w_hat: &[f32], cols: usize, h: &[f32]) -> f64 {
    let rows = w.len() / cols.max(1);
    let parts = par_map(rows, |r| {
        let (a, b) = (&w[r * cols..(r + 1) * cols], &w_hat[r * cols..(r + 1) * cols]);
        let d: Vec<f64> = a.iter().zip(b).map(|(x, y)| f64::from(*x) - f64::from(*y)).collect();
        let (mut num, mut den) = (0f64, 0f64);
        for i in 0..cols {
            let hrow = &h[i * cols..(i + 1) * cols];
            let (mut hd, mut hw) = (0f64, 0f64);
            for j in 0..cols {
                hd += f64::from(hrow[j]) * d[j];
                hw += f64::from(hrow[j]) * f64::from(a[j]);
            }
            num += d[i] * hd;
            den += f64::from(a[i]) * hw;
        }
        (num, den)
    });
    let (num, den) = parts.iter().fold((0.0, 0.0), |(n, d), (a, b)| (n + a, d + b));
    if den > 0.0 { (num.max(0.0) / den).sqrt() } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rotate::SplitMix64;
    use crate::scalar::tests::gauss_matrix;
    use crate::{Calibration, SharedStore, decode as decode_any};

    /// `H = XᵀX / n` for `n` samples with strongly correlated inputs and uneven scales.
    pub(crate) fn correlated_hessian(cols: usize, samples: usize, seed: u64) -> Vec<f32> {
        let mut rng = SplitMix64::new(seed);
        let scales: Vec<f64> = (0..cols).map(|j| 0.5 + 2.0 * ((j * 7919) % 13) as f64 / 13.0).collect();
        let mut h = vec![0f64; cols * cols];
        let mut x = vec![0f64; cols];
        for _ in 0..samples {
            let common = rng.next_f64() * 2.0 - 1.0;
            let mut prev = 0.0;
            for j in 0..cols {
                // AR(1) along the columns plus a shared factor.
                prev = 0.8 * prev + (rng.next_f64() * 2.0 - 1.0);
                x[j] = scales[j] * (prev + 1.5 * common);
            }
            for a in 0..cols {
                for b in 0..cols {
                    h[a * cols + b] += x[a] * x[b];
                }
            }
        }
        h.iter().map(|v| (v / samples as f64) as f32).collect()
    }

    fn matmul(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
        let mut c = vec![0f64; n * n];
        for i in 0..n {
            for k in 0..n {
                for j in 0..n {
                    c[i * n + j] += a[i * n + k] * b[k * n + j];
                }
            }
        }
        c
    }

    /// The textbook unblocked versions, as references for the blocked parallel ones.
    fn naive_cholesky(a: &[f64], n: usize) -> Vec<f64> {
        let mut l = vec![0f64; n * n];
        for i in 0..n {
            for j in 0..=i {
                let s: f64 = (0..j).map(|k| l[i * n + k] * l[j * n + k]).sum();
                let v = a[i * n + j] - s;
                l[i * n + j] = if i == j { v.sqrt() } else { v / l[j * n + j] };
            }
        }
        l
    }

    #[test]
    fn blocked_factorizations_match_the_textbook_ones() {
        for n in [1usize, 5, 64, 65, 130, 200] {
            let h: Vec<f64> = correlated_hessian(n, n + 20, n as u64).iter().map(|&v| f64::from(v)).collect();
            let mut a = h.clone();
            (0..n).for_each(|j| a[j * n + j] += 0.01);
            let l = cholesky(&a, n).unwrap();
            let want = naive_cholesky(&a, n);
            let scale = want.iter().fold(0f64, |m, v| m.max(v.abs()));
            for (x, y) in l.iter().zip(&want) {
                assert!((x - y).abs() <= 1e-10 * scale, "chol n={n}: {x} vs {y}");
            }
            let m = lower_inverse(&l, n);
            let prod = matmul(&l, &m, n);
            for i in 0..n {
                for j in 0..n {
                    assert!((prod[i * n + j] - f64::from(u8::from(i == j))).abs() < 1e-8, "inv n={n} ({i},{j})");
                    if j > i {
                        assert_eq!(m[i * n + j], 0.0);
                    }
                }
            }
        }
    }

    #[test]
    fn one_factor_serves_every_bit_width() {
        let (rows, cols) = (20, 70);
        let h = correlated_hessian(cols, 200, 3);
        let w = gauss_matrix(rows, cols, 4);
        for act_order in [false, true] {
            let f = factor(&h, cols, act_order, 0.01).unwrap();
            for bits in [2u8, 4] {
                let cfg = RtnConfig::new(bits, 32, bits == 4);
                let a = quantize(&cfg, &w, rows, cols, &h, act_order, 0.01).unwrap();
                let b = quantize_with(&cfg, &w, rows, cols, &f).unwrap();
                assert_eq!(a.codes, b.codes);
            }
        }
    }

    #[test]
    fn prepared_u_is_the_upper_cholesky_of_the_inverse() {
        let n = 9;
        let h: Vec<f64> = correlated_hessian(n, 50, 4).iter().map(|&v| f64::from(v)).collect();
        let p = prepare(&h, n, 0.01).unwrap();
        let mut hd = h.clone();
        (0..n).for_each(|j| hd[j * n + j] += p.lambda);
        let ut: Vec<f64> = (0..n * n).map(|k| p.u[(k % n) * n + k / n]).collect();
        let prod = matmul(&matmul(&ut, &p.u, n), &hd, n); // UᵀU (H+λI) = I
        for i in 0..n {
            for j in 0..n {
                assert!((prod[i * n + j] - f64::from(u8::from(i == j))).abs() < 1e-9, "({i},{j})");
                if j < i {
                    assert_eq!(p.u[i * n + j], 0.0, "upper triangular");
                }
            }
            assert!(p.u[i * n + i] > 0.0);
        }
        assert!(cholesky(&[-1.0], 1).is_none());
    }

    /// Solve `A x = b` (small, dense) by Gaussian elimination with partial pivoting.
    fn solve(mut a: Vec<f64>, mut b: Vec<f64>, n: usize) -> Vec<f64> {
        for c in 0..n {
            let p = (c..n).max_by(|&i, &j| a[i * n + c].abs().total_cmp(&a[j * n + c].abs())).unwrap();
            for k in 0..n {
                a.swap(c * n + k, p * n + k);
            }
            b.swap(c, p);
            for r in c + 1..n {
                let f = a[r * n + c] / a[c * n + c];
                for k in c..n {
                    a[r * n + k] -= f * a[c * n + k];
                }
                b[r] -= f * b[c];
            }
        }
        let mut x = vec![0f64; n];
        for c in (0..n).rev() {
            let s: f64 = (c + 1..n).map(|k| a[c * n + k] * x[k]).sum();
            x[c] = (b[c] - s) / a[c * n + c];
        }
        x
    }

    #[test]
    fn matches_the_sequential_least_squares_definition() {
        // GPTQ = "quantize column i, then move the free columns to the exact quadratic
        // optimum given the fixed ones". Recompute that optimum from scratch every step.
        let n = 7;
        for seed in 0..5u64 {
            let h = correlated_hessian(n, 40, 10 + seed);
            let w = gauss_matrix(1, n, 20 + seed);
            let cfg = RtnConfig::new(2, 0, false);
            let q = quantize(&cfg, &w, 1, n, &h, false, 0.01).unwrap();
            let mut hd: Vec<f64> = h.iter().map(|&v| f64::from(v)).collect();
            let lambda = 0.01 * (0..n).map(|j| hd[j * n + j]).sum::<f64>() / n as f64;
            (0..n).for_each(|j| hd[j * n + j] += lambda);
            let gp = group_params(&cfg, &w, None).unwrap();
            let w0: Vec<f64> = w.iter().map(|&v| f64::from(v)).collect();
            let mut fixed: Vec<f64> = Vec::new();
            for i in 0..n {
                // Free set R = i..n, fixed F = 0..i with values `fixed`.
                let m = n - i;
                let a: Vec<f64> = (0..m * m).map(|k| hd[(i + k / m) * n + i + k % m]).collect();
                let rhs: Vec<f64> =
                    (0..m).map(|r| -(0..i).map(|f| hd[(i + r) * n + f] * (fixed[f] - w0[f])).sum::<f64>()).collect();
                let delta = solve(a, rhs, m);
                let wi = w0[i] + delta[0];
                let code = gp.code(wi as f32, cfg.qmax());
                assert_eq!(q.codes[i], code, "seed {seed}, column {i}");
                fixed.push(f64::from(gp.value(code)));
            }
        }
    }

    #[test]
    fn between_brute_force_optimum_and_rtn() {
        let n = 6;
        let cfg = RtnConfig::new(2, 0, false);
        let (mut sum_g, mut sum_r) = (0.0, 0.0);
        for seed in 0..8u64 {
            let h = correlated_hessian(n, 30, 100 + seed);
            let w = gauss_matrix(1, n, 200 + seed);
            let gp = group_params(&cfg, &w, None).unwrap();
            let err = |codes: &[u8]| {
                let wh: Vec<f32> = codes.iter().map(|&c| gp.value(c)).collect();
                output_rel_error(&w, &wh, n, &h)
            };
            let g = quantize(&cfg, &w, 1, n, &h, false, 0.01).unwrap();
            let r = scalar::quantize(&cfg, &w, 1, n, None).unwrap();
            let mut best = f64::INFINITY;
            for k in 0..4usize.pow(n as u32) {
                let codes: Vec<u8> = (0..n).map(|i| ((k >> (2 * i)) & 3) as u8).collect();
                best = best.min(err(&codes));
            }
            let (eg, er) = (err(&g.codes), err(&r.codes));
            assert!(best <= eg + 1e-12, "brute force is optimal on the same grid");
            sum_g += eg;
            sum_r += er;
        }
        assert!(sum_g < sum_r, "GPTQ beats RTN on average: {sum_g} vs {sum_r}");
    }

    #[test]
    fn beats_rtn_on_output_error_all_variants() {
        let (rows, cols) = (48, 96);
        let h = correlated_hessian(cols, 400, 7);
        let w = gauss_matrix(rows, cols, 8);
        let shape = [rows as u64, cols as u64];
        let t = TensorView::new("w", &shape, &w).unwrap();
        let ctx =
            EncodeCtx { calibration: Calibration { importance: None, hessian: Some(&h) }, ..EncodeCtx::default() };
        let store = SharedStore::default();
        for bits in [2u8, 3, 4] {
            let cfg = RtnConfig::new(bits, 32, false);
            let rtn = decode_any(&scalar::Rtn { cfg }.encode(&t, &ctx).unwrap(), &store).unwrap();
            let e_rtn = output_rel_error(&w, &rtn, cols, &h);
            for (act_order, rotate) in [(false, false), (true, false), (false, true), (true, true)] {
                let codec = Gptq { act_order, rotate, ..Gptq::new(cfg) };
                let e = codec.encode(&t, &ctx).unwrap();
                assert_eq!(e.codec, if rotate { crate::rotate::CODEC } else { scalar::CODEC });
                assert_eq!(e.params["alg"], "gptq");
                let back = decode_any(&e, &store).unwrap();
                let err = output_rel_error(&w, &back, cols, &h);
                assert!(err < e_rtn, "b{bits} {}: {err} vs rtn {e_rtn}", codec.id());
            }
        }
        assert!(Gptq::new(RtnConfig::new(4, 0, true)).encode(&t, &EncodeCtx::default()).is_err(), "needs H");
    }

    #[test]
    fn dead_inputs_and_singular_hessians_are_handled() {
        let (rows, cols) = (4, 8);
        let mut h = correlated_hessian(cols, 3, 1); // rank 3: singular without damping.
        for j in 0..cols {
            h[2 * cols + j] = 0.0;
            h[j * cols + 2] = 0.0;
        }
        let w = gauss_matrix(rows, cols, 2);
        let q = quantize(&RtnConfig::new(4, 0, true), &w, rows, cols, &h, true, 0.01).unwrap();
        let back = q.dequantize();
        for r in 0..rows {
            assert_eq!(back[r * cols + 2], 0.0, "dead input is zeroed");
        }
    }
}
