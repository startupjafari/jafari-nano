//! Weighted k-means over small (`d ≤ 16`) vectors.
//!
//! Every coordinate carries its own non-negative weight, so the distortion is
//! `Σ_i Σ_j w_ij (x_ij − c_j)²`. The weight combines the activation importance of the input
//! column (`E[x_j²]`, TD-047 convention) with the square of the pre-normalization scale, so the
//! codebook minimizes the error of the *original* weights as seen by the layer output, not the
//! error of the normalized values. The weighted centroid is the per-coordinate weighted mean.

use super::util::{Rng, par_items};

/// `n` vectors of dimension `d` with per-coordinate weights (both row-major `n × d`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Vectors<'a> {
    pub d: usize,
    pub x: &'a [f32],
    pub w: &'a [f32],
}

impl<'a> Vectors<'a> {
    pub(crate) fn n(&self) -> usize {
        self.x.len() / self.d
    }

    pub(crate) fn get(&self, i: usize) -> (&'a [f32], &'a [f32]) {
        let r = i * self.d..(i + 1) * self.d;
        (&self.x[r.clone()], &self.w[r])
    }
}

/// Knobs of one Lloyd run.
#[derive(Debug, Clone, Copy)]
pub(crate) struct KmeansCfg {
    pub max_iters: usize,
    /// Stop when the relative distortion improvement of an iteration falls below this.
    pub tol: f64,
}

#[inline]
pub(crate) fn wdist(x: &[f32], w: &[f32], c: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for j in 0..x.len() {
        let e = x[j] - c[j];
        s += w[j] * e * e;
    }
    s
}

#[inline]
fn nearest_const<const D: usize>(x: &[f32], w: &[f32], cb: &[f32]) -> (u32, f32) {
    let (mut xa, mut wa) = ([0f32; D], [0f32; D]);
    xa.copy_from_slice(x);
    wa.copy_from_slice(w);
    let mut best = (0u32, f32::INFINITY);
    for (c, cw) in cb.as_chunks::<D>().0.iter().enumerate() {
        let mut s = 0.0f32;
        for j in 0..D {
            let e = xa[j] - cw[j];
            s += wa[j] * e * e;
        }
        if s < best.1 {
            best = (c as u32, s);
        }
    }
    best
}

/// Nearest codeword of `cb` (`K × d`) under the weighted distance; ties go to the lower index.
#[inline]
pub(crate) fn nearest(x: &[f32], w: &[f32], cb: &[f32]) -> (u32, f32) {
    // Monomorphized loops for the common sub-vector sizes: the compiler unrolls and
    // vectorizes them, which the dynamic-`d` loop does not get.
    match x.len() {
        2 => nearest_const::<2>(x, w, cb),
        3 => nearest_const::<3>(x, w, cb),
        4 => nearest_const::<4>(x, w, cb),
        6 => nearest_const::<6>(x, w, cb),
        8 => nearest_const::<8>(x, w, cb),
        d => {
            let mut best = (0u32, f32::INFINITY);
            for (c, cw) in cb.chunks_exact(d).enumerate() {
                let s = wdist(x, w, cw);
                if s < best.1 {
                    best = (c as u32, s);
                }
            }
            best
        }
    }
}

/// Assign every vector to its nearest codeword (multithreaded; result independent of the
/// thread count).
pub(crate) fn assign(v: Vectors<'_>, cb: &[f32], out: &mut [(u32, f32)]) {
    par_items(out, 1, |first, chunk| {
        for (k, slot) in chunk.iter_mut().enumerate() {
            let (x, w) = v.get(first + k);
            *slot = nearest(x, w, cb);
        }
    });
}

/// Train `kc` centroids (`kc × d`, f32) with weighted k-means++ seeding and Lloyd iterations.
/// Returns the centroids and the final weighted distortion on `v`.
pub(crate) fn kmeans(v: Vectors<'_>, kc: usize, cfg: KmeansCfg, rng: &mut Rng) -> (Vec<f32>, f64) {
    let d = v.d;
    let n = v.n();
    let mut cb = init_pp(v, kc, rng);
    if n == 0 {
        return (cb, 0.0);
    }
    let mut asg = vec![(0u32, 0f32); n];
    let mut prev = f64::INFINITY;
    let mut total = f64::INFINITY;
    for _ in 0..cfg.max_iters.max(1) {
        assign(v, &cb, &mut asg);
        total = asg.iter().map(|a| f64::from(a.1)).sum();
        if prev.is_finite() && prev - total <= cfg.tol * prev {
            return (cb, total);
        }
        prev = total;
        update(v, &asg, &mut cb, kc, d);
    }
    // The last update moved the centroids after the last measurement: measure again so the
    // reported distortion belongs to the returned codebook.
    if cfg.max_iters > 0 {
        assign(v, &cb, &mut asg);
        total = asg.iter().map(|a| f64::from(a.1)).sum();
    }
    (cb, total)
}

/// Weighted k-means++: the first centroid is a random vector, each next one is drawn with
/// probability proportional to the weighted squared distance to the nearest chosen centroid.
fn init_pp(v: Vectors<'_>, kc: usize, rng: &mut Rng) -> Vec<f32> {
    let d = v.d;
    let n = v.n();
    let mut cb = vec![0f32; kc * d];
    if n == 0 {
        return cb;
    }
    let first = rng.below(n);
    cb[..d].copy_from_slice(v.get(first).0);
    let mut mind = vec![0f32; n];
    {
        let c0 = &cb[..d];
        par_items(&mut mind, 1, |s, ch| {
            for (k, m) in ch.iter_mut().enumerate() {
                let (x, w) = v.get(s + k);
                *m = wdist(x, w, c0);
            }
        });
    }
    for c in 1..kc {
        let total: f64 = mind.iter().map(|&m| f64::from(m)).sum();
        let pick = if total > 0.0 {
            let target = rng.next_f64() * total;
            let mut acc = 0.0f64;
            let mut chosen = n - 1;
            for (i, &m) in mind.iter().enumerate() {
                acc += f64::from(m);
                if acc > target && m > 0.0 {
                    chosen = i;
                    break;
                }
            }
            chosen
        } else {
            // Fewer distinct vectors than centroids: duplicates are harmless (never chosen
            // before an equal lower index), and the codebook size stays what was asked.
            rng.below(n)
        };
        cb[c * d..(c + 1) * d].copy_from_slice(v.get(pick).0);
        let cc = &cb[c * d..(c + 1) * d];
        par_items(&mut mind, 1, |s, ch| {
            for (k, m) in ch.iter_mut().enumerate() {
                let (x, w) = v.get(s + k);
                let dd = wdist(x, w, cc);
                if dd < *m {
                    *m = dd;
                }
            }
        });
    }
    cb
}

/// Weighted centroid update; empty clusters are re-seeded with the worst-served vectors.
fn update(v: Vectors<'_>, asg: &[(u32, f32)], cb: &mut [f32], kc: usize, d: usize) {
    let mut sum = vec![0f64; kc * d];
    let mut wsum = vec![0f64; kc * d];
    for (i, a) in asg.iter().enumerate() {
        let (x, w) = v.get(i);
        let base = a.0 as usize * d;
        for j in 0..d {
            let wj = f64::from(w[j]);
            sum[base + j] += wj * f64::from(x[j]);
            wsum[base + j] += wj;
        }
    }
    let mut empty = Vec::new();
    for c in 0..kc {
        let cw = &wsum[c * d..(c + 1) * d];
        if cw.iter().all(|&s| s <= 0.0) {
            empty.push(c);
            continue;
        }
        for j in 0..d {
            if cw[j] > 0.0 {
                cb[c * d + j] = (sum[c * d + j] / cw[j]) as f32;
            }
        }
    }
    if empty.is_empty() {
        return;
    }
    // Deterministic: highest distortion first, ties by index.
    let mut order: Vec<usize> = (0..asg.len()).filter(|&i| asg[i].1 > 0.0).collect();
    order.sort_unstable_by(|&a, &b| asg[b].1.total_cmp(&asg[a].1).then(a.cmp(&b)));
    for (c, &i) in empty.iter().zip(order.iter()) {
        cb[c * d..(c + 1) * d].copy_from_slice(v.get(i).0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_separable_clusters() {
        // Four tight clusters in 2-D; k-means with k = 4 must put one centroid on each.
        let centers = [[-5.0f32, -5.0], [5.0, -5.0], [-5.0, 5.0], [5.0, 5.0]];
        let mut rng = Rng::new(3);
        let mut x = Vec::new();
        for i in 0..800 {
            let c = centers[i % 4];
            x.push(c[0] + (rng.next_f64() as f32 - 0.5) * 0.2);
            x.push(c[1] + (rng.next_f64() as f32 - 0.5) * 0.2);
        }
        let w = vec![1.0f32; x.len()];
        let v = Vectors { d: 2, x: &x, w: &w };
        let (cb, dist) = kmeans(v, 4, KmeansCfg { max_iters: 50, tol: 1e-6 }, &mut Rng::new(9));
        for c in centers {
            let best = cb
                .as_chunks::<2>()
                .0
                .iter()
                .map(|q| (q[0] - c[0]).abs().max((q[1] - c[1]).abs()))
                .fold(f32::MAX, f32::min);
            assert!(best < 0.05, "no centroid near {c:?}: {cb:?}");
        }
        assert!(dist / 800.0 < 0.01, "distortion {dist}");
    }

    #[test]
    fn weights_pull_centroids() {
        // One cluster, two points; the heavier point dominates the weighted mean.
        let x = [0.0f32, 0.0, 1.0, 1.0];
        let w = [3.0f32, 3.0, 1.0, 1.0];
        let v = Vectors { d: 2, x: &x, w: &w };
        let (cb, _) = kmeans(v, 1, KmeansCfg { max_iters: 5, tol: 0.0 }, &mut Rng::new(1));
        assert!((cb[0] - 0.25).abs() < 1e-6 && (cb[1] - 0.25).abs() < 1e-6, "{cb:?}");
    }

    #[test]
    fn more_centroids_than_points_is_fine() {
        let x = [1.0f32, 2.0, 1.0, 2.0];
        let w = [1.0f32; 4];
        let v = Vectors { d: 2, x: &x, w: &w };
        let (cb, dist) = kmeans(v, 8, KmeansCfg { max_iters: 5, tol: 0.0 }, &mut Rng::new(1));
        assert_eq!(cb.len(), 16);
        assert_eq!(dist, 0.0);
    }
}
