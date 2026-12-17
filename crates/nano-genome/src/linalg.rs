//! Small dense linear algebra for the spectral / low-rank codecs (G3).
//!
//! Pure Rust, f64 accumulation, deterministic for a seed. Only what the codecs need:
//! a seeded Gaussian generator, a symmetric eigensolver (Householder tridiagonalisation +
//! implicit QL, the classic EISPACK `tred2`/`tql2` pair), exact singular values through the
//! Gram matrix, and a randomized truncated SVD (Halko–Martinsson–Tropp range finder with
//! power iterations). No BLAS: the matrices here are at most a few thousand on a side, and
//! keeping the crate dependency-free matters more than the last 3× of speed.

use nano_core::{NanoError, NanoResult};

/// Largest tensor (elements) any G3 decoder will materialise. A corrupt shape must not be
/// able to request an absurd allocation; 2³² f32 values (16 GiB) is above every single
/// tensor of the models the platform targets.
pub const MAX_DECODE_NUMEL: u64 = 1 << 32;

/// Allocate `n` zeroed f32 values, failing with an error (not an abort) when the request is
/// above [`MAX_DECODE_NUMEL`] or the allocator refuses it.
pub fn try_zeroed(n: u64, what: &str) -> NanoResult<Vec<f32>> {
    if n > MAX_DECODE_NUMEL {
        return Err(NanoError::Integrity(format!("{what}: {n} elements exceed the decode limit")));
    }
    let n = usize::try_from(n).map_err(|_| NanoError::Integrity(format!("{what}: {n} elements")))?;
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| NanoError::ResourceExhausted(format!("{what}: cannot allocate {n} values")))?;
    v.resize(n, 0.0);
    Ok(v)
}

/// `[rows, cols]` of a logical shape, with the crate-wide convention (`TensorView::new`).
pub fn rows_cols(shape: &[u64]) -> NanoResult<(usize, usize)> {
    let (r, c) = match shape.len() {
        0 => (1u64, 1u64),
        1 => (1, shape[0]),
        _ => {
            let mut c = 1u64;
            for &d in &shape[1..] {
                c = c.checked_mul(d).ok_or_else(|| NanoError::Integrity(format!("shape {shape:?} overflows")))?;
            }
            (shape[0], c)
        }
    };
    let n = r.checked_mul(c).ok_or_else(|| NanoError::Integrity(format!("shape {shape:?} overflows")))?;
    if n > MAX_DECODE_NUMEL {
        return Err(NanoError::Integrity(format!("shape {shape:?} exceeds the decode limit")));
    }
    Ok((r as usize, c as usize))
}

/// SplitMix64 — tiny, seedable, good enough to draw Gaussian test matrices.
#[derive(Debug, Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed ^ 0x9e37_79b9_7f4a_7c15)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in `(0, 1]`.
    pub fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 1.0) * (1.0 / (1u64 << 53) as f64)
    }

    /// Standard normal (Box–Muller; one value per call keeps the stream simple).
    pub fn normal(&mut self) -> f64 {
        let (u1, u2) = (self.uniform(), self.uniform());
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

#[inline]
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    // Four partial sums let the compiler vectorise without reassociating a single chain.
    let mut s = [0f64; 4];
    let (ca, ra) = a.as_chunks::<4>();
    let (cb, rb) = b.as_chunks::<4>();
    for (x, y) in ca.iter().zip(cb) {
        for k in 0..4 {
            s[k] += x[k] * y[k];
        }
    }
    let tail: f64 = ra.iter().zip(rb).map(|(x, y)| x * y).sum();
    (s[0] + s[1]) + (s[2] + s[3]) + tail
}

#[inline]
pub fn axpy(y: &mut [f64], alpha: f64, x: &[f64]) {
    y.iter_mut().zip(x).for_each(|(y, x)| *y += alpha * x);
}

/// Eigen-decomposition of a symmetric `n × n` matrix (row-major). Returns eigenvalues in
/// **descending** order and, if `vectors`, the matching eigenvectors as the *rows* of an
/// `n × n` matrix.
pub fn sym_eig(a: &[f64], n: usize, vectors: bool) -> NanoResult<(Vec<f64>, Option<Vec<f64>>)> {
    if a.len() != n * n {
        return Err(NanoError::InvalidInput(format!("sym_eig: {} values for {n}×{n}", a.len())));
    }
    if n == 0 {
        return Ok((Vec::new(), vectors.then(Vec::new)));
    }
    let mut v = a.to_vec();
    let mut d = vec![0f64; n];
    let mut e = vec![0f64; n];
    tred2(&mut v, &mut d, &mut e, n);
    tql2(&mut v, &mut d, &mut e, n, vectors)?;
    // tql2 leaves eigenvalues ascending with eigenvectors in the columns of v.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| d[j].total_cmp(&d[i]));
    let vals = order.iter().map(|&i| d[i]).collect();
    let vecs = vectors.then(|| {
        let mut out = vec![0f64; n * n];
        for (row, &col) in order.iter().enumerate() {
            for k in 0..n {
                out[row * n + k] = v[k * n + col];
            }
        }
        out
    });
    Ok((vals, vecs))
}

/// Householder reduction to tridiagonal form (EISPACK `tred2`, as in JAMA).
#[allow(clippy::needless_range_loop)]
fn tred2(v: &mut [f64], d: &mut [f64], e: &mut [f64], n: usize) {
    let idx = |r: usize, c: usize| r * n + c;
    for j in 0..n {
        d[j] = v[idx(n - 1, j)];
    }
    for i in (1..n).rev() {
        let mut scale = 0.0;
        let mut h = 0.0;
        for k in 0..i {
            scale += d[k].abs();
        }
        if scale == 0.0 {
            e[i] = d[i - 1];
            for j in 0..i {
                d[j] = v[idx(i - 1, j)];
                v[idx(i, j)] = 0.0;
                v[idx(j, i)] = 0.0;
            }
        } else {
            for k in 0..i {
                d[k] /= scale;
                h += d[k] * d[k];
            }
            let mut f = d[i - 1];
            let mut g = h.sqrt();
            if f > 0.0 {
                g = -g;
            }
            e[i] = scale * g;
            h -= f * g;
            d[i - 1] = f - g;
            for j in 0..i {
                e[j] = 0.0;
            }
            for j in 0..i {
                f = d[j];
                v[idx(j, i)] = f;
                g = e[j] + v[idx(j, j)] * f;
                for k in j + 1..i {
                    g += v[idx(k, j)] * d[k];
                    e[k] += v[idx(k, j)] * f;
                }
                e[j] = g;
            }
            f = 0.0;
            for j in 0..i {
                e[j] /= h;
                f += e[j] * d[j];
            }
            let hh = f / (h + h);
            for j in 0..i {
                e[j] -= hh * d[j];
            }
            for j in 0..i {
                f = d[j];
                g = e[j];
                for k in j..i {
                    v[idx(k, j)] -= f * e[k] + g * d[k];
                }
                d[j] = v[idx(i - 1, j)];
                v[idx(i, j)] = 0.0;
            }
        }
        d[i] = h;
    }
    for i in 0..n - 1 {
        v[idx(n - 1, i)] = v[idx(i, i)];
        v[idx(i, i)] = 1.0;
        let h = d[i + 1];
        if h != 0.0 {
            for k in 0..=i {
                d[k] = v[idx(k, i + 1)] / h;
            }
            for j in 0..=i {
                let mut g = 0.0;
                for k in 0..=i {
                    g += v[idx(k, i + 1)] * v[idx(k, j)];
                }
                for k in 0..=i {
                    v[idx(k, j)] -= g * d[k];
                }
            }
        }
        for k in 0..=i {
            v[idx(k, i + 1)] = 0.0;
        }
    }
    for j in 0..n {
        d[j] = v[idx(n - 1, j)];
        v[idx(n - 1, j)] = 0.0;
    }
    v[idx(n - 1, n - 1)] = 1.0;
    e[0] = 0.0;
}

/// Implicit QL on the tridiagonal matrix (EISPACK `tql2`). Bounded iterations: a matrix
/// with NaN/inf entries returns an error instead of spinning.
#[allow(clippy::needless_range_loop)]
fn tql2(v: &mut [f64], d: &mut [f64], e: &mut [f64], n: usize, vectors: bool) -> NanoResult<()> {
    for i in 1..n {
        e[i - 1] = e[i];
    }
    e[n - 1] = 0.0;
    let mut f = 0.0;
    let mut tst1: f64 = 0.0;
    let eps = f64::EPSILON;
    for l in 0..n {
        tst1 = tst1.max(d[l].abs() + e[l].abs());
        let mut m = l;
        while m < n {
            if e[m].abs() <= eps * tst1 {
                break;
            }
            m += 1;
        }
        if m == n {
            return Err(NanoError::Internal("sym_eig: non-finite input".into()));
        }
        if m > l {
            let mut iter = 0;
            loop {
                iter += 1;
                if iter > 200 || !tst1.is_finite() {
                    return Err(NanoError::Internal("sym_eig: QL did not converge".into()));
                }
                let mut g = d[l];
                let mut p = (d[l + 1] - g) / (2.0 * e[l]);
                let mut r = p.hypot(1.0);
                if p < 0.0 {
                    r = -r;
                }
                d[l] = e[l] / (p + r);
                d[l + 1] = e[l] * (p + r);
                let dl1 = d[l + 1];
                let mut h = g - d[l];
                for i in l + 2..n {
                    d[i] -= h;
                }
                f += h;
                p = d[m];
                let mut c = 1.0;
                let mut c2 = c;
                let mut c3 = c;
                let el1 = e[l + 1];
                let mut s = 0.0;
                let mut s2 = 0.0;
                for i in (l..m).rev() {
                    c3 = c2;
                    c2 = c;
                    s2 = s;
                    g = c * e[i];
                    h = c * p;
                    r = p.hypot(e[i]);
                    e[i + 1] = s * r;
                    s = e[i] / r;
                    c = p / r;
                    p = c * d[i] - s * g;
                    d[i + 1] = h + s * (c * g + s * d[i]);
                    if vectors {
                        for k in 0..n {
                            let vk = k * n;
                            h = v[vk + i + 1];
                            v[vk + i + 1] = s * v[vk + i] + c * h;
                            v[vk + i] = c * v[vk + i] - s * h;
                        }
                    }
                }
                p = -s * s2 * c3 * el1 * e[l] / dl1;
                e[l] = s * p;
                d[l] = c * p;
                if e[l].abs() <= eps * tst1 {
                    break;
                }
            }
        }
        d[l] += f;
        e[l] = 0.0;
    }
    Ok(())
}

/// All singular values (descending) of an `m × n` row-major matrix, via the eigenvalues of
/// the smaller Gram matrix. Accurate in *energy* terms (σ² to ~1e-13 of ‖A‖²) — what the
/// spectrum summaries need; tiny singular values lose relative precision.
pub fn singular_values(a: &[f32], m: usize, n: usize) -> NanoResult<Vec<f64>> {
    check_len(a, m, n)?;
    let a64: Vec<f64> = a.iter().map(|&x| f64::from(x)).collect();
    let g = if m <= n { gram_rows(&a64, m, n) } else { gram_cols(&a64, m, n) };
    let k = m.min(n);
    let (vals, _) = sym_eig(&g, k, false)?;
    Ok(vals.into_iter().map(|l| l.max(0.0).sqrt()).collect())
}

/// `A Aᵀ` (`m × m`).
fn gram_rows(a: &[f64], m: usize, n: usize) -> Vec<f64> {
    let mut g = vec![0f64; m * m];
    for i in 0..m {
        for j in 0..=i {
            let s = dot(&a[i * n..(i + 1) * n], &a[j * n..(j + 1) * n]);
            g[i * m + j] = s;
            g[j * m + i] = s;
        }
    }
    g
}

/// `Aᵀ A` (`n × n`), accumulated row by row so `A` is read contiguously.
fn gram_cols(a: &[f64], m: usize, n: usize) -> Vec<f64> {
    let mut g = vec![0f64; n * n];
    for i in 0..m {
        let row = &a[i * n..(i + 1) * n];
        for (j, &x) in row.iter().enumerate() {
            if x != 0.0 {
                // Upper triangle only; mirrored below.
                axpy(&mut g[j * n + j..(j + 1) * n], x, &row[j..]);
            }
        }
    }
    for j in 0..n {
        for k in 0..j {
            g[j * n + k] = g[k * n + j];
        }
    }
    g
}

fn check_len(a: &[f32], m: usize, n: usize) -> NanoResult<()> {
    if m.checked_mul(n) != Some(a.len()) {
        return Err(NanoError::InvalidInput(format!("{} values for a {m}×{n} matrix", a.len())));
    }
    Ok(())
}

/// Truncated SVD `A ≈ Σ_k s_k u_k v_kᵀ`.
#[derive(Debug, Clone)]
pub struct Svd {
    pub rows: usize,
    pub cols: usize,
    /// Left singular vectors as rows: `rank × rows`.
    pub u: Vec<f64>,
    /// Singular values, descending.
    pub s: Vec<f64>,
    /// Right singular vectors as rows: `rank × cols`.
    pub vt: Vec<f64>,
}

impl Svd {
    pub fn rank(&self) -> usize {
        self.s.len()
    }

    /// Keep the leading `r` triplets.
    pub fn truncate(&mut self, r: usize) {
        let r = r.min(self.rank());
        self.s.truncate(r);
        self.u.truncate(r * self.rows);
        self.vt.truncate(r * self.cols);
    }

    /// Dense `rows × cols` reconstruction of the first `r` triplets.
    pub fn reconstruct(&self, r: usize) -> Vec<f32> {
        let r = r.min(self.rank());
        let mut out = vec![0f32; self.rows * self.cols];
        let mut acc = vec![0f64; self.cols];
        for i in 0..self.rows {
            acc.iter_mut().for_each(|x| *x = 0.0);
            for k in 0..r {
                let c = self.s[k] * self.u[k * self.rows + i];
                if c != 0.0 {
                    axpy(&mut acc, c, &self.vt[k * self.cols..(k + 1) * self.cols]);
                }
            }
            out[i * self.cols..(i + 1) * self.cols].iter_mut().zip(&acc).for_each(|(o, &a)| *o = a as f32);
        }
        out
    }
}

/// Orthonormalise the rows of `q` (`l × len`) in place by Gram–Schmidt applied twice
/// ("twice is enough", Giraud et al.). A row that is numerically dependent on the earlier
/// ones is set to zero so a rank-deficient input stays exactly rank-deficient.
fn orthonormalize_rows(q: &mut [f64], l: usize, len: usize) {
    for i in 0..l {
        let (done, rest) = q.split_at_mut(i * len);
        let row = &mut rest[..len];
        let before = dot(row, row).sqrt();
        if before == 0.0 {
            continue;
        }
        for _ in 0..2 {
            for j in 0..i {
                let prev = &done[j * len..(j + 1) * len];
                let c = dot(row, prev);
                if c != 0.0 {
                    axpy(row, -c, prev);
                }
            }
        }
        let after = dot(row, row).sqrt();
        if after <= 1e-10 * before {
            row.iter_mut().for_each(|x| *x = 0.0);
        } else {
            row.iter_mut().for_each(|x| *x /= after);
        }
    }
}

/// `out[c] = A · x_c` for each row `x_c` of `x` (`l × n`) → `l × m`.
fn mul_a_rows(a: &[f64], m: usize, n: usize, x: &[f64], l: usize) -> Vec<f64> {
    let mut out = vec![0f64; l * m];
    for i in 0..m {
        let ai = &a[i * n..(i + 1) * n];
        for c in 0..l {
            out[c * m + i] = dot(ai, &x[c * n..(c + 1) * n]);
        }
    }
    out
}

/// `out[c] = Aᵀ · y_c` for each row `y_c` of `y` (`l × m`) → `l × n`.
fn mul_at_rows(a: &[f64], m: usize, n: usize, y: &[f64], l: usize) -> Vec<f64> {
    let mut out = vec![0f64; l * n];
    for i in 0..m {
        let ai = &a[i * n..(i + 1) * n];
        for c in 0..l {
            let w = y[c * m + i];
            if w != 0.0 {
                axpy(&mut out[c * n..(c + 1) * n], w, ai);
            }
        }
    }
    out
}

/// Randomized truncated SVD of an `m × n` row-major matrix (Halko, Martinsson & Tropp 2011,
/// Alg. 4.4 + 5.1): Gaussian sketch with `oversample` extra columns, `power_iters` subspace
/// iterations (re-orthonormalised each half-step for stability), then an exact SVD of the
/// small `l × n` projection through its `l × l` Gram matrix. Deterministic for `seed`.
pub fn randomized_svd(
    a: &[f32],
    m: usize,
    n: usize,
    rank: usize,
    oversample: usize,
    power_iters: usize,
    seed: u64,
) -> NanoResult<Svd> {
    check_len(a, m, n)?;
    let k = m.min(n);
    let rank = rank.min(k);
    if rank == 0 {
        return Ok(Svd { rows: m, cols: n, u: Vec::new(), s: Vec::new(), vt: Vec::new() });
    }
    let l = (rank + oversample).min(k);
    let a64: Vec<f64> = a.iter().map(|&x| f64::from(x)).collect();
    let mut rng = Rng::new(seed);
    let omega: Vec<f64> = (0..l * n).map(|_| rng.normal()).collect();
    // Q (as rows `l × m`) spans the range of A Ω.
    let mut q = mul_a_rows(&a64, m, n, &omega, l);
    orthonormalize_rows(&mut q, l, m);
    for _ in 0..power_iters {
        let mut z = mul_at_rows(&a64, m, n, &q, l);
        orthonormalize_rows(&mut z, l, n);
        q = mul_a_rows(&a64, m, n, &z, l);
        orthonormalize_rows(&mut q, l, m);
    }
    // B = Qᵀ A (`l × n`, row c = Σ_i q_c[i] · A_i).
    let b = mul_at_rows(&a64, m, n, &q, l);
    let mut g = vec![0f64; l * l];
    for i in 0..l {
        for j in 0..=i {
            let s = dot(&b[i * n..(i + 1) * n], &b[j * n..(j + 1) * n]);
            g[i * l + j] = s;
            g[j * l + i] = s;
        }
    }
    let (vals, vecs) = sym_eig(&g, l, true)?;
    let vecs = vecs.unwrap_or_default();
    let mut u = vec![0f64; rank * m];
    let mut s = vec![0f64; rank];
    let mut vt = vec![0f64; rank * n];
    for t in 0..rank {
        let sigma = vals[t].max(0.0).sqrt();
        let ub = &vecs[t * l..(t + 1) * l];
        // A small σ relative to σ₁ means the direction is noise; dividing by it would only
        // amplify rounding, so it is dropped (an exact zero triplet).
        if sigma <= 1e-12 * vals[0].max(0.0).sqrt() || sigma == 0.0 {
            continue;
        }
        s[t] = sigma;
        for c in 0..l {
            if ub[c] != 0.0 {
                axpy(&mut u[t * m..(t + 1) * m], ub[c], &q[c * m..(c + 1) * m]);
                axpy(&mut vt[t * n..(t + 1) * n], ub[c] / sigma, &b[c * n..(c + 1) * n]);
            }
        }
    }
    Ok(Svd { rows: m, cols: n, u, s, vt })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random_low_rank(m: usize, n: usize, r: usize, seed: u64) -> Vec<f32> {
        let mut rng = Rng::new(seed);
        let x: Vec<f64> = (0..m * r).map(|_| rng.normal()).collect();
        let y: Vec<f64> = (0..r * n).map(|_| rng.normal()).collect();
        let mut a = vec![0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                a[i * n + j] = (0..r).map(|k| x[i * r + k] * y[k * n + j]).sum::<f64>() as f32;
            }
        }
        a
    }

    #[test]
    fn sym_eig_diagonalises() {
        let mut rng = Rng::new(7);
        let n = 23;
        let mut a = vec![0f64; n * n];
        for i in 0..n {
            for j in 0..=i {
                let x = rng.normal();
                a[i * n + j] = x;
                a[j * n + i] = x;
            }
        }
        let (vals, vecs) = sym_eig(&a, n, true).unwrap();
        let v = vecs.unwrap();
        assert!(vals.windows(2).all(|w| w[0] >= w[1]));
        for k in 0..n {
            let vk = &v[k * n..(k + 1) * n];
            // A v = λ v
            for i in 0..n {
                let av = dot(&a[i * n..(i + 1) * n], vk);
                assert!((av - vals[k] * vk[i]).abs() < 1e-9, "eigenpair {k}");
            }
            for j in 0..n {
                let d = dot(vk, &v[j * n..(j + 1) * n]);
                assert!((d - if j == k { 1.0 } else { 0.0 }).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn exact_singular_values_of_known_matrix() {
        // diag(3, 2, 0) padded into a 3×5 matrix, then both orientations.
        let a = [3.0f32, 0., 0., 0., 0., 0., 2., 0., 0., 0., 0., 0., 0., 0., 0.];
        let s = singular_values(&a, 3, 5).unwrap();
        assert!((s[0] - 3.0).abs() < 1e-12 && (s[1] - 2.0).abs() < 1e-12 && s[2].abs() < 1e-6);
        let mut t = [0f32; 15];
        for i in 0..3 {
            for j in 0..5 {
                t[j * 3 + i] = a[i * 5 + j];
            }
        }
        let st = singular_values(&t, 5, 3).unwrap();
        assert!((st[0] - 3.0).abs() < 1e-12 && (st[1] - 2.0).abs() < 1e-12);
    }

    #[test]
    fn randomized_svd_reconstructs_low_rank_matrix() {
        let (m, n, r) = (60, 45, 5);
        let a = random_low_rank(m, n, r, 11);
        let svd = randomized_svd(&a, m, n, r, 6, 1, 3).unwrap();
        let back = svd.reconstruct(r);
        let err = crate::metrics::compare(&a, &back, n, None);
        assert!(err.rel_fro < 1e-6, "rel error {}", err.rel_fro);
        // Asking for more rank than exists yields zero triplets, not noise.
        let svd = randomized_svd(&a, m, n, 12, 4, 1, 3).unwrap();
        assert!(svd.s[r..].iter().all(|&s| s < 1e-6 * svd.s[0]));
        assert!(crate::metrics::compare(&a, &svd.reconstruct(12), n, None).rel_fro < 1e-6);
    }

    #[test]
    fn randomized_singular_vectors_are_orthonormal_and_match_exact_values() {
        let (m, n) = (70, 40);
        let mut rng = Rng::new(5);
        // Decaying spectrum + noise: the realistic case for power iterations.
        let mut a = random_low_rank(m, n, 8, 2);
        a.iter_mut().for_each(|x| *x += 0.05 * rng.normal() as f32);
        let r = 8;
        let svd = randomized_svd(&a, m, n, r, 8, 2, 9).unwrap();
        let exact = singular_values(&a, m, n).unwrap();
        for k in 0..r {
            assert!((svd.s[k] - exact[k]).abs() < 1e-6 * exact[0], "σ{k}: {} vs {}", svd.s[k], exact[k]);
        }
        for i in 0..r {
            for j in 0..r {
                let want = if i == j { 1.0 } else { 0.0 };
                let du = dot(&svd.u[i * m..(i + 1) * m], &svd.u[j * m..(j + 1) * m]);
                let dv = dot(&svd.vt[i * n..(i + 1) * n], &svd.vt[j * n..(j + 1) * n]);
                assert!((du - want).abs() < 1e-9 && (dv - want).abs() < 1e-9, "({i},{j}) {du} {dv}");
            }
        }
    }

    #[test]
    fn try_zeroed_refuses_absurd_sizes() {
        assert!(try_zeroed(MAX_DECODE_NUMEL + 1, "t").is_err());
        assert!(rows_cols(&[u64::MAX, 2]).is_err());
        assert_eq!(rows_cols(&[4, 3, 2]).unwrap(), (4, 6));
    }
}
