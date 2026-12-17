//! Multi-codebook quantization: a vector is the **sum** of `M` codewords, one per codebook.
//!
//! - RVQ trains the codebooks greedily — stage `m` is k-means on the residual left by stages
//!   `< m` — and encodes greedily in the same order.
//! - AQ (additive quantization, the AQLM family) starts from the RVQ solution and then
//!   alternates (a) exact block-coordinate codebook updates — each codebook is the weighted
//!   least-squares optimum given the codes and the other codebooks — and (b) re-encoding by
//!   beam search followed by ICM sweeps (re-choose one code at a time with the others fixed).
//!   Both steps never increase the training distortion, so the result is at least as good as
//!   the RVQ it started from on the training sample.
//!
//! Books are stored `M × K × d` row-major.

use super::kmeans::{KmeansCfg, Vectors, assign, kmeans, nearest, wdist};
use super::util::{Rng, par_items, round_f16};

/// Upper bounds that keep the beam state on the stack.
pub(crate) const MAX_M: usize = 8;
pub(crate) const MAX_D: usize = 16;

/// How codes are searched for given fixed codebooks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Search {
    /// Stage by stage, nearest codeword on the running residual (RVQ).
    Greedy,
    /// Beam search over the stages keeping `beam` partial sums, then ICM sweeps (AQ).
    Beam(usize),
}

/// ICM sweeps after beam search: two passes catch nearly all of the gain in practice.
const ICM_SWEEPS: usize = 2;

fn book(books: &[f32], m: usize, kc: usize, d: usize) -> &[f32] {
    &books[m * kc * d..(m + 1) * kc * d]
}

/// Greedy residual encoding; returns the weighted distortion.
fn encode_greedy(x: &[f32], w: &[f32], books: &[f32], mm: usize, kc: usize, codes: &mut [u32]) -> f32 {
    let d = x.len();
    let mut r = [0f32; MAX_D];
    r[..d].copy_from_slice(x);
    for (m, code) in codes.iter_mut().enumerate().take(mm) {
        let b = book(books, m, kc, d);
        let (c, _) = nearest(&r[..d], w, b);
        *code = c;
        let cw = &b[c as usize * d..(c as usize + 1) * d];
        for j in 0..d {
            r[j] -= cw[j];
        }
    }
    let z = [0f32; MAX_D];
    wdist(&r[..d], w, &z[..d])
}

/// Re-choose each code with the others fixed until no change (at most `sweeps` passes).
fn icm(x: &[f32], w: &[f32], books: &[f32], mm: usize, kc: usize, codes: &mut [u32], sweeps: usize) -> f32 {
    let d = x.len();
    // Residual of the full reconstruction.
    let mut r = [0f32; MAX_D];
    r[..d].copy_from_slice(x);
    for (m, &c) in codes.iter().enumerate().take(mm) {
        let cw = &book(books, m, kc, d)[c as usize * d..(c as usize + 1) * d];
        for j in 0..d {
            r[j] -= cw[j];
        }
    }
    for _ in 0..sweeps {
        let mut changed = false;
        for (m, code) in codes.iter_mut().enumerate().take(mm) {
            let b = book(books, m, kc, d);
            let old = *code as usize;
            // Target for codebook m: the residual with its own codeword added back.
            for j in 0..d {
                r[j] += b[old * d + j];
            }
            let (c, _) = nearest(&r[..d], w, b);
            for j in 0..d {
                r[j] -= b[c as usize * d + j];
            }
            if c as usize != old {
                *code = c;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let z = [0f32; MAX_D];
    wdist(&r[..d], w, &z[..d])
}

#[derive(Clone, Copy)]
struct Cand {
    dist: f32,
    codes: [u32; MAX_M],
    part: [f32; MAX_D],
}

/// Beam search over the stages in a fixed order, then ICM.
fn encode_beam(x: &[f32], w: &[f32], books: &[f32], mm: usize, kc: usize, beam: usize, codes: &mut [u32]) -> f32 {
    let d = x.len();
    let beam = beam.max(1);
    let mut beams = vec![Cand { dist: 0.0, codes: [0; MAX_M], part: [0.0; MAX_D] }];
    // (dist, beam index, code), sorted ascending, length ≤ beam.
    let mut top: Vec<(f32, usize, u32)> = Vec::with_capacity(beam + 1);
    for m in 0..mm {
        let b = book(books, m, kc, d);
        top.clear();
        for (bi, cand) in beams.iter().enumerate() {
            let mut r = [0f32; MAX_D];
            for j in 0..d {
                r[j] = x[j] - cand.part[j];
            }
            for (c, cw) in b.chunks_exact(d).enumerate() {
                let dd = wdist(&r[..d], w, cw);
                if top.len() == beam && dd >= top[beam - 1].0 {
                    continue;
                }
                let pos = top.partition_point(|t| t.0 <= dd);
                top.insert(pos, (dd, bi, c as u32));
                top.truncate(beam);
            }
        }
        beams = top
            .iter()
            .map(|&(dist, bi, c)| {
                let mut n = beams[bi];
                n.dist = dist;
                n.codes[m] = c;
                for j in 0..d {
                    n.part[j] += b[c as usize * d + j];
                }
                n
            })
            .collect();
    }
    codes[..mm].copy_from_slice(&beams[0].codes[..mm]);
    icm(x, w, books, mm, kc, codes, ICM_SWEEPS)
}

/// Encode every vector of `v` (`codes` is `n × M`). With `warm`, the existing codes are
/// refined by ICM and kept if they beat the fresh search — training never gets worse.
/// Returns the total weighted distortion.
pub(crate) fn encode_all(
    v: Vectors<'_>,
    books: &[f32],
    mm: usize,
    kc: usize,
    search: Search,
    warm: bool,
    codes: &mut [u32],
) -> f64 {
    let n = v.n();
    let mut dist = vec![0f32; n];
    // Codes and distortions are written per vector, so pair them in one slice.
    let mut both: Vec<(u32, f32)> = vec![(0, 0.0); n * mm];
    for (i, c) in codes.iter().enumerate() {
        both[i].0 = *c;
    }
    par_items(&mut both, mm, |first, chunk| {
        let mut cs = [0u32; MAX_M];
        for (k, item) in chunk.chunks_mut(mm).enumerate() {
            let (x, w) = v.get(first + k);
            let fresh = match search {
                Search::Greedy => encode_greedy(x, w, books, mm, kc, &mut cs[..mm]),
                Search::Beam(b) => encode_beam(x, w, books, mm, kc, b, &mut cs[..mm]),
            };
            let mut best = fresh;
            if warm {
                let mut old = [0u32; MAX_M];
                for (o, it) in old.iter_mut().zip(item.iter()) {
                    *o = it.0;
                }
                let dw = icm(x, w, books, mm, kc, &mut old[..mm], ICM_SWEEPS);
                if dw < fresh {
                    cs[..mm].copy_from_slice(&old[..mm]);
                    best = dw;
                }
            }
            for (it, &c) in item.iter_mut().zip(cs.iter()) {
                *it = (c, best);
            }
        }
    });
    for i in 0..n {
        dist[i] = both[i * mm].1;
        for m in 0..mm {
            codes[i * mm + m] = both[i * mm + m].0;
        }
    }
    dist.iter().map(|&x| f64::from(x)).sum()
}

/// Exact block-coordinate update: codebook `m` becomes the weighted mean of
/// `x − Σ_{m'≠m} C_{m'}[code]` over the vectors that use each of its codewords.
fn update_books(v: Vectors<'_>, codes: &[u32], books: &mut [f32], mm: usize, kc: usize) {
    let d = v.d;
    for m in 0..mm {
        let mut sum = vec![0f64; kc * d];
        let mut wsum = vec![0f64; kc * d];
        for i in 0..v.n() {
            let (x, w) = v.get(i);
            let cs = &codes[i * mm..(i + 1) * mm];
            let mut t = [0f32; MAX_D];
            t[..d].copy_from_slice(x);
            for (m2, &c) in cs.iter().enumerate() {
                if m2 != m {
                    let cw = &book(books, m2, kc, d)[c as usize * d..(c as usize + 1) * d];
                    for j in 0..d {
                        t[j] -= cw[j];
                    }
                }
            }
            let base = cs[m] as usize * d;
            for j in 0..d {
                let wj = f64::from(w[j]);
                sum[base + j] += wj * f64::from(t[j]);
                wsum[base + j] += wj;
            }
        }
        let b = &mut books[m * kc * d..(m + 1) * kc * d];
        for i in 0..kc * d {
            if wsum[i] > 0.0 {
                b[i] = (sum[i] / wsum[i]) as f32;
            }
        }
    }
}

/// Train `mm` RVQ codebooks on `v`; returns f16-rounded books (`M × K × d`).
pub(crate) fn train_rvq(v: Vectors<'_>, mm: usize, kc: usize, cfg: KmeansCfg, seed: u64) -> Vec<f32> {
    let d = v.d;
    let n = v.n();
    let mut resid = v.x.to_vec();
    let mut books = Vec::with_capacity(mm * kc * d);
    let mut asg = vec![(0u32, 0f32); n];
    for m in 0..mm {
        let rv = Vectors { d, x: &resid, w: v.w };
        let (mut cb, _) = kmeans(rv, kc, cfg, &mut Rng::derive(seed, 0x5256, m as u64));
        cb.iter_mut().for_each(|c| *c = round_f16(*c));
        assign(rv, &cb, &mut asg);
        for (i, a) in asg.iter().enumerate() {
            let cw = &cb[a.0 as usize * d..(a.0 as usize + 1) * d];
            for j in 0..d {
                resid[i * d + j] -= cw[j];
            }
        }
        books.extend_from_slice(&cb);
    }
    books
}

/// Train `mm` additive codebooks: RVQ init, then `iters` rounds of codebook update +
/// beam/ICM re-encoding. Returns f16-rounded books.
pub(crate) fn train_aq(
    v: Vectors<'_>,
    mm: usize,
    kc: usize,
    beam: usize,
    iters: usize,
    cfg: KmeansCfg,
    seed: u64,
) -> Vec<f32> {
    let mut books = train_rvq(v, mm, kc, cfg, seed);
    let mut codes = vec![0u32; v.n() * mm];
    let mut prev = encode_all(v, &books, mm, kc, Search::Greedy, false, &mut codes);
    for _ in 0..iters {
        update_books(v, &codes, &mut books, mm, kc);
        let cur = encode_all(v, &books, mm, kc, Search::Beam(beam), true, &mut codes);
        if prev.is_finite() && prev - cur <= cfg.tol * prev {
            break;
        }
        prev = cur;
    }
    books.iter_mut().for_each(|c| *c = round_f16(*c));
    books
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gauss(rng: &mut Rng) -> f32 {
        // Box–Muller.
        let u = rng.next_f64().max(1e-12);
        let v = rng.next_f64();
        ((-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()) as f32
    }

    #[test]
    fn aq_is_not_worse_than_rvq_on_training_data() {
        let mut rng = Rng::new(11);
        let d = 4;
        let x: Vec<f32> = (0..d * 3000).map(|_| gauss(&mut rng)).collect();
        let w = vec![1.0f32; x.len()];
        let v = Vectors { d, x: &x, w: &w };
        let cfg = KmeansCfg { max_iters: 15, tol: 1e-5 };
        let rvq = train_rvq(v, 2, 16, cfg, 1);
        let aq = train_aq(v, 2, 16, 4, 4, cfg, 1);
        let mut c = vec![0u32; v.n() * 2];
        let e_rvq = encode_all(v, &rvq, 2, 16, Search::Greedy, false, &mut c);
        let e_aq = encode_all(v, &aq, 2, 16, Search::Beam(4), false, &mut c);
        assert!(e_aq <= e_rvq * 1.001, "aq {e_aq} vs rvq {e_rvq}");
        // A second stage must help over the first alone.
        let e1 = encode_all(v, &rvq[..16 * d], 1, 16, Search::Greedy, false, &mut c[..v.n()]);
        assert!(e_rvq < e1 * 0.9, "rvq2 {e_rvq} vs rvq1 {e1}");
    }

    #[test]
    fn beam_search_beats_or_ties_greedy() {
        let mut rng = Rng::new(2);
        let d = 2;
        let x: Vec<f32> = (0..d * 500).map(|_| gauss(&mut rng)).collect();
        let w = vec![1.0f32; x.len()];
        let v = Vectors { d, x: &x, w: &w };
        let books: Vec<f32> = (0..3 * 8 * d).map(|_| gauss(&mut rng)).collect();
        let mut c = vec![0u32; v.n() * 3];
        let g = encode_all(v, &books, 3, 8, Search::Greedy, false, &mut c);
        let b = encode_all(v, &books, 3, 8, Search::Beam(8), false, &mut c);
        assert!(b <= g, "beam {b} vs greedy {g}");
    }
}
