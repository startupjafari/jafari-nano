//! Portable scalar kernels. They are the *reference*: every SIMD kernel is tested against
//! them on random data, and they run on any CPU the other paths do not cover.
//!
//! Shapes are checked by the callers in [`crate::matrix`]; here `x.len() >= w.len()`
//! (in elements) is a precondition, so plain indexing panics only on a caller bug.

use crate::bf16_bits_to_f32;
use crate::matrix::Q4_BLOCK;

#[inline]
fn f16(bits: u16) -> f32 {
    half::f16::from_bits(bits).to_f32()
}

pub fn dot1_f32(w: &[f32], x: &[f32]) -> f32 {
    // Four partial sums: same association order as a 4-lane accumulation, and it lets the
    // compiler pipeline the loop even without SIMD.
    let mut acc = [0f32; 4];
    let chunks = w.len() / 4;
    for c in 0..chunks {
        for l in 0..4 {
            acc[l] += w[c * 4 + l] * x[c * 4 + l];
        }
    }
    let mut s = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    for j in chunks * 4..w.len() {
        s += w[j] * x[j];
    }
    s
}

pub fn dot4_f32(w: &[f32], xs: [&[f32]; 4]) -> [f32; 4] {
    let mut out = [0f32; 4];
    for (o, x) in out.iter_mut().zip(xs) {
        *o = dot1_f32(w, x);
    }
    out
}

pub fn dot1_bf16(w: &[u16], x: &[f32]) -> f32 {
    let mut acc = [0f32; 4];
    let chunks = w.len() / 4;
    for c in 0..chunks {
        for l in 0..4 {
            acc[l] += bf16_bits_to_f32(w[c * 4 + l]) * x[c * 4 + l];
        }
    }
    let mut s = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    for j in chunks * 4..w.len() {
        s += bf16_bits_to_f32(w[j]) * x[j];
    }
    s
}

pub fn dot4_bf16(w: &[u16], xs: [&[f32]; 4]) -> [f32; 4] {
    let mut out = [0f32; 4];
    for (o, x) in out.iter_mut().zip(xs) {
        *o = dot1_bf16(w, x);
    }
    out
}

/// Symmetric int8: `w = d · q` per group of `g` consecutive columns.
pub fn dot1_q8(qs: &[i8], scales: &[u16], g: usize, x: &[f32]) -> f32 {
    let mut total = 0f32;
    for (gi, &s) in scales.iter().enumerate() {
        let base = gi * g;
        let mut acc = 0f32;
        for j in 0..g {
            acc += f32::from(qs[base + j]) * x[base + j];
        }
        total += f16(s) * acc;
    }
    total
}

pub fn dot4_q8(qs: &[i8], scales: &[u16], g: usize, xs: [&[f32]; 4]) -> [f32; 4] {
    let mut out = [0f32; 4];
    for (o, x) in out.iter_mut().zip(xs) {
        *o = dot1_q8(qs, scales, g, x);
    }
    out
}

/// Unpacked 4-bit code of column `j` of a row (layout in [`crate::matrix::QMat4`]).
#[inline]
pub fn q4_code(qs: &[u8], j: usize) -> u8 {
    let block = j / Q4_BLOCK;
    let within = j % Q4_BLOCK;
    let half_block = Q4_BLOCK / 2;
    let byte = qs[block * half_block + within % half_block];
    if within < half_block { byte & 0x0f } else { byte >> 4 }
}

/// Asymmetric int4: `w = d · q + m` per group; `xsum[g] = Σ x` over the group, so the
/// offset term costs one multiply per group: `Σ (d q + m) x = d Σ q x + m Σ x`.
pub fn dot1_q4(qs: &[u8], scales: &[u16], mins: &[u16], g: usize, x: &[f32], xsum: &[f32]) -> f32 {
    let mut total = 0f32;
    for gi in 0..scales.len() {
        let base = gi * g;
        let mut acc = 0f32;
        for (j, xj) in x.iter().enumerate().skip(base).take(g) {
            acc += f32::from(q4_code(qs, j)) * xj;
        }
        total += f16(scales[gi]) * acc + f16(mins[gi]) * xsum[gi];
    }
    total
}

pub fn dot4_q4(qs: &[u8], scales: &[u16], mins: &[u16], g: usize, xs: [&[f32]; 4], xsums: [&[f32]; 4]) -> [f32; 4] {
    let mut out = [0f32; 4];
    for t in 0..4 {
        out[t] = dot1_q4(qs, scales, mins, g, xs[t], xsums[t]);
    }
    out
}

/// `y += a · x`.
pub fn axpy(a: f32, x: &[f32], y: &mut [f32]) {
    for (yi, xi) in y.iter_mut().zip(x) {
        *yi += a * xi;
    }
}

pub fn dots_strided(q: &[f32], base: &[f32], stride: usize, out: &mut [f32]) {
    let d = q.len();
    for (s, o) in out.iter_mut().enumerate() {
        *o = dot1_f32(q, &base[s * stride..s * stride + d]);
    }
}

pub fn axpys_strided(p: &[f32], base: &[f32], stride: usize, out: &mut [f32]) {
    let d = out.len();
    for (s, &a) in p.iter().enumerate() {
        axpy(a, &base[s * stride..s * stride + d], out);
    }
}
