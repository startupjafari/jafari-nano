//! AVX2 + FMA + F16C kernels (x86-64).
//!
//! `unsafe` is confined to this module (TD-046). Soundness rests on two things:
//! 1. a [`Avx2`] token exists only after `is_x86_feature_detected!` confirmed avx2, fma
//!    and f16c, so the `#[target_feature]` functions are never executed on a CPU without
//!    them;
//! 2. every safe wrapper checks the slice lengths the unaligned loads rely on before
//!    calling the inner function, so every pointer read stays inside its slice.

use crate::matrix::Q4_BLOCK;
use std::arch::x86_64::*;

/// Proof that the running CPU supports AVX2, FMA and F16C.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Avx2(());

impl Avx2 {
    pub fn detect() -> Option<Self> {
        (is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c"))
            .then_some(Avx2(()))
    }

    pub fn dot1_f32(self, w: &[f32], x: &[f32]) -> f32 {
        assert!(x.len() >= w.len());
        // SAFETY: the token proves avx2/fma/f16c; x covers w.len() elements (checked above).
        unsafe { dot1_f32(w, x) }
    }

    pub fn dot4_f32(self, w: &[f32], xs: [&[f32]; 4]) -> [f32; 4] {
        assert!(xs.iter().all(|x| x.len() >= w.len()));
        // SAFETY: token proves the features; every x covers w.len() elements.
        unsafe { dot4_f32(w, xs) }
    }

    pub fn dot1_bf16(self, w: &[u16], x: &[f32]) -> f32 {
        assert!(x.len() >= w.len());
        // SAFETY: token proves the features; x covers w.len() elements.
        unsafe { dot1_bf16(w, x) }
    }

    pub fn dot4_bf16(self, w: &[u16], xs: [&[f32]; 4]) -> [f32; 4] {
        assert!(xs.iter().all(|x| x.len() >= w.len()));
        // SAFETY: token proves the features; every x covers w.len() elements.
        unsafe { dot4_bf16(w, xs) }
    }

    pub fn dot1_q8(self, qs: &[i8], scales: &[u16], g: usize, x: &[f32]) -> f32 {
        assert!(g.is_multiple_of(16) && qs.len() == scales.len() * g && x.len() >= qs.len());
        // SAFETY: token proves the features; qs and x cover scales.len()·g elements and g
        // is a multiple of the 16-element step.
        unsafe { dot1_q8(qs, scales, g, x) }
    }

    pub fn dot4_q8(self, qs: &[i8], scales: &[u16], g: usize, xs: [&[f32]; 4]) -> [f32; 4] {
        assert!(g.is_multiple_of(16) && qs.len() == scales.len() * g && xs.iter().all(|x| x.len() >= qs.len()));
        // SAFETY: as in dot1_q8, for all four x.
        unsafe { dot4_q8(qs, scales, g, xs) }
    }

    pub fn dot1_q4(self, qs: &[u8], scales: &[u16], mins: &[u16], g: usize, x: &[f32], xsum: &[f32]) -> f32 {
        let groups = scales.len();
        assert!(g.is_multiple_of(Q4_BLOCK) && mins.len() == groups && qs.len() * 2 == groups * g);
        assert!(x.len() >= groups * g && xsum.len() >= groups);
        // SAFETY: token proves the features; qs holds groups·g/2 bytes, x groups·g floats,
        // g is a whole number of 32-element blocks.
        unsafe { dot1_q4(qs, scales, mins, g, x, xsum) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dot4_q4(
        self,
        qs: &[u8],
        scales: &[u16],
        mins: &[u16],
        g: usize,
        xs: [&[f32]; 4],
        xsums: [&[f32]; 4],
    ) -> [f32; 4] {
        let groups = scales.len();
        assert!(g.is_multiple_of(Q4_BLOCK) && mins.len() == groups && qs.len() * 2 == groups * g);
        assert!(xs.iter().all(|x| x.len() >= groups * g) && xsums.iter().all(|s| s.len() >= groups));
        // SAFETY: as in dot1_q4, for all four x.
        unsafe { dot4_q4(qs, scales, mins, g, xs, xsums) }
    }

    pub fn axpy(self, a: f32, x: &[f32], y: &mut [f32]) {
        assert!(x.len() >= y.len());
        // SAFETY: token proves the features; x covers y.len() elements.
        unsafe { axpy(a, x, y) }
    }

    pub fn dots_strided(self, q: &[f32], base: &[f32], stride: usize, out: &mut [f32]) {
        crate::check_strided(q.len(), base.len(), stride, out.len());
        // SAFETY: token proves the features; every row slice is bounds-checked by slicing.
        unsafe { dots_strided(q, base, stride, out) }
    }

    pub fn axpys_strided(self, p: &[f32], base: &[f32], stride: usize, out: &mut [f32]) {
        crate::check_strided(out.len(), base.len(), stride, p.len());
        // SAFETY: token proves the features; every row slice is bounds-checked by slicing.
        unsafe { axpys_strided(p, base, stride, out) }
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dots_strided(q: &[f32], base: &[f32], stride: usize, out: &mut [f32]) {
    let d = q.len();
    for (s, o) in out.iter_mut().enumerate() {
        // SAFETY: the row slice has exactly d = q.len() elements.
        *o = unsafe { dot1_f32(q, &base[s * stride..s * stride + d]) };
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn axpys_strided(p: &[f32], base: &[f32], stride: usize, out: &mut [f32]) {
    let d = out.len();
    for (s, &a) in p.iter().enumerate() {
        // SAFETY: the row slice has exactly d = out.len() elements.
        unsafe { axpy(a, &base[s * stride..s * stride + d], out) };
    }
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn hsum(v: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps::<1>(v);
    let s = _mm_add_ps(lo, hi);
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_shuffle_ps::<1>(s, s));
    _mm_cvtss_f32(s)
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn f16_to_f32(bits: u16) -> f32 {
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(bits))))
}

/// 8 bf16 values at `p` widened to f32 (bf16 is the high half of an f32).
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn load_bf16x8(p: *const u16) -> __m256 {
    // SAFETY: the caller guarantees 8 readable u16 at p; loadu has no alignment demand.
    unsafe { _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(_mm_loadu_si128(p.cast())))) }
}

/// 8 int8 values at `p` widened to f32.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn load_i8x8(p: *const i8) -> __m256 {
    // SAFETY: the caller guarantees 8 readable bytes at p; loadl reads exactly 8 bytes.
    unsafe { _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(p.cast()))) }
}

/// One 32-column int4 block (16 bytes at `p`) as four vectors of 8 codes in column order.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn load_q4_block(p: *const u8) -> [__m256; 4] {
    // SAFETY: the caller guarantees 16 readable bytes at p.
    let bytes = unsafe { _mm_loadu_si128(p.cast()) };
    let mask = _mm_set1_epi8(0x0f);
    let lo = _mm_and_si128(bytes, mask);
    let hi = _mm_and_si128(_mm_srli_epi16::<4>(bytes), mask);
    [
        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo)),
        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(lo))),
        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi)),
        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(hi))),
    ]
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot1_f32(w: &[f32], x: &[f32]) -> f32 {
    let n = w.len();
    let (wp, xp) = (w.as_ptr(), x.as_ptr());
    let mut a = [_mm256_setzero_ps(); 4];
    let mut j = 0;
    // SAFETY (all loads below): j + width <= n <= x.len(), checked by the loop conditions
    // and the wrapper.
    unsafe {
        while j + 32 <= n {
            for (k, acc) in a.iter_mut().enumerate() {
                let o = j + 8 * k;
                *acc = _mm256_fmadd_ps(_mm256_loadu_ps(wp.add(o)), _mm256_loadu_ps(xp.add(o)), *acc);
            }
            j += 32;
        }
        while j + 8 <= n {
            a[0] = _mm256_fmadd_ps(_mm256_loadu_ps(wp.add(j)), _mm256_loadu_ps(xp.add(j)), a[0]);
            j += 8;
        }
    }
    let mut s = hsum(_mm256_add_ps(_mm256_add_ps(a[0], a[1]), _mm256_add_ps(a[2], a[3])));
    for k in j..n {
        s += w[k] * x[k];
    }
    s
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot4_f32(w: &[f32], xs: [&[f32]; 4]) -> [f32; 4] {
    let n = w.len();
    let wp = w.as_ptr();
    let xp = xs.map(<[f32]>::as_ptr);
    let mut a = [_mm256_setzero_ps(); 4];
    let mut b = [_mm256_setzero_ps(); 4];
    let mut j = 0;
    // SAFETY (all loads below): j + 16 (or 8) <= n and every x has >= n elements.
    unsafe {
        while j + 16 <= n {
            let w0 = _mm256_loadu_ps(wp.add(j));
            let w1 = _mm256_loadu_ps(wp.add(j + 8));
            for t in 0..4 {
                a[t] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp[t].add(j)), a[t]);
                b[t] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp[t].add(j + 8)), b[t]);
            }
            j += 16;
        }
        while j + 8 <= n {
            let w0 = _mm256_loadu_ps(wp.add(j));
            for t in 0..4 {
                a[t] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp[t].add(j)), a[t]);
            }
            j += 8;
        }
    }
    let mut out = [0f32; 4];
    for t in 0..4 {
        out[t] = hsum(_mm256_add_ps(a[t], b[t]));
        for k in j..n {
            out[t] += w[k] * xs[t][k];
        }
    }
    out
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot1_bf16(w: &[u16], x: &[f32]) -> f32 {
    let n = w.len();
    let (wp, xp) = (w.as_ptr(), x.as_ptr());
    let mut a = [_mm256_setzero_ps(); 4];
    let mut j = 0;
    // SAFETY (all loads below): j + width <= n <= x.len().
    unsafe {
        while j + 32 <= n {
            for (k, acc) in a.iter_mut().enumerate() {
                let o = j + 8 * k;
                *acc = _mm256_fmadd_ps(load_bf16x8(wp.add(o)), _mm256_loadu_ps(xp.add(o)), *acc);
            }
            j += 32;
        }
        while j + 8 <= n {
            a[0] = _mm256_fmadd_ps(load_bf16x8(wp.add(j)), _mm256_loadu_ps(xp.add(j)), a[0]);
            j += 8;
        }
    }
    let mut s = hsum(_mm256_add_ps(_mm256_add_ps(a[0], a[1]), _mm256_add_ps(a[2], a[3])));
    for k in j..n {
        s += crate::bf16_bits_to_f32(w[k]) * x[k];
    }
    s
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot4_bf16(w: &[u16], xs: [&[f32]; 4]) -> [f32; 4] {
    let n = w.len();
    let wp = w.as_ptr();
    let xp = xs.map(<[f32]>::as_ptr);
    let mut a = [_mm256_setzero_ps(); 4];
    let mut b = [_mm256_setzero_ps(); 4];
    let mut j = 0;
    // SAFETY (all loads below): j + 16 (or 8) <= n and every x has >= n elements.
    unsafe {
        while j + 16 <= n {
            let w0 = load_bf16x8(wp.add(j));
            let w1 = load_bf16x8(wp.add(j + 8));
            for t in 0..4 {
                a[t] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp[t].add(j)), a[t]);
                b[t] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp[t].add(j + 8)), b[t]);
            }
            j += 16;
        }
        while j + 8 <= n {
            let w0 = load_bf16x8(wp.add(j));
            for t in 0..4 {
                a[t] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp[t].add(j)), a[t]);
            }
            j += 8;
        }
    }
    let mut out = [0f32; 4];
    for t in 0..4 {
        out[t] = hsum(_mm256_add_ps(a[t], b[t]));
        for k in j..n {
            out[t] += crate::bf16_bits_to_f32(w[k]) * xs[t][k];
        }
    }
    out
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot1_q8(qs: &[i8], scales: &[u16], g: usize, x: &[f32]) -> f32 {
    let (qp, xp) = (qs.as_ptr(), x.as_ptr());
    let mut total = _mm256_setzero_ps();
    for (gi, &s) in scales.iter().enumerate() {
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut j = gi * g;
        let end = j + g;
        // SAFETY: j + 16 <= end <= qs.len() <= x.len() (g is a multiple of 16).
        unsafe {
            while j < end {
                a0 = _mm256_fmadd_ps(load_i8x8(qp.add(j)), _mm256_loadu_ps(xp.add(j)), a0);
                a1 = _mm256_fmadd_ps(load_i8x8(qp.add(j + 8)), _mm256_loadu_ps(xp.add(j + 8)), a1);
                j += 16;
            }
        }
        total = _mm256_fmadd_ps(_mm256_set1_ps(f16_to_f32(s)), _mm256_add_ps(a0, a1), total);
    }
    hsum(total)
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot4_q8(qs: &[i8], scales: &[u16], g: usize, xs: [&[f32]; 4]) -> [f32; 4] {
    // The weight vector is scaled once and shared by four tokens; two accumulators per
    // token keep eight independent FMA chains in flight.
    let qp = qs.as_ptr();
    let xp = xs.map(<[f32]>::as_ptr);
    let mut a = [_mm256_setzero_ps(); 4];
    let mut b = [_mm256_setzero_ps(); 4];
    for (gi, &s) in scales.iter().enumerate() {
        let d = _mm256_set1_ps(f16_to_f32(s));
        let mut j = gi * g;
        let end = j + g;
        // SAFETY: j + 16 <= end <= qs.len() <= every x.len() (g is a multiple of 16).
        unsafe {
            while j < end {
                let w0 = _mm256_mul_ps(load_i8x8(qp.add(j)), d);
                let w1 = _mm256_mul_ps(load_i8x8(qp.add(j + 8)), d);
                for t in 0..4 {
                    a[t] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp[t].add(j)), a[t]);
                    b[t] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp[t].add(j + 8)), b[t]);
                }
                j += 16;
            }
        }
    }
    let mut out = [0f32; 4];
    for t in 0..4 {
        out[t] = hsum(_mm256_add_ps(a[t], b[t]));
    }
    out
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot1_q4(qs: &[u8], scales: &[u16], mins: &[u16], g: usize, x: &[f32], xsum: &[f32]) -> f32 {
    let (qp, xp) = (qs.as_ptr(), x.as_ptr());
    let mut total = _mm256_setzero_ps();
    let mut offset = 0f32;
    for gi in 0..scales.len() {
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut j = gi * g;
        let end = j + g;
        // SAFETY: each block reads 16 bytes at j/2 and 32 floats at j with j + 32 <= end;
        // qs has end/2 bytes and x has >= end floats (checked by the wrapper).
        unsafe {
            while j < end {
                let w = load_q4_block(qp.add(j / 2));
                a0 = _mm256_fmadd_ps(w[0], _mm256_loadu_ps(xp.add(j)), a0);
                a1 = _mm256_fmadd_ps(w[1], _mm256_loadu_ps(xp.add(j + 8)), a1);
                a0 = _mm256_fmadd_ps(w[2], _mm256_loadu_ps(xp.add(j + 16)), a0);
                a1 = _mm256_fmadd_ps(w[3], _mm256_loadu_ps(xp.add(j + 24)), a1);
                j += Q4_BLOCK;
            }
        }
        total = _mm256_fmadd_ps(_mm256_set1_ps(f16_to_f32(scales[gi])), _mm256_add_ps(a0, a1), total);
        offset += f16_to_f32(mins[gi]) * xsum[gi];
    }
    hsum(total) + offset
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot4_q4(qs: &[u8], scales: &[u16], mins: &[u16], g: usize, xs: [&[f32]; 4], xsums: [&[f32]; 4]) -> [f32; 4] {
    // Codes are scaled once per block and shared by four tokens (see dot4_q8).
    let qp = qs.as_ptr();
    let xp = xs.map(<[f32]>::as_ptr);
    let mut a = [_mm256_setzero_ps(); 4];
    let mut b = [_mm256_setzero_ps(); 4];
    let mut offset = [0f32; 4];
    for gi in 0..scales.len() {
        let d = _mm256_set1_ps(f16_to_f32(scales[gi]));
        let mut j = gi * g;
        let end = j + g;
        // SAFETY: each block reads 16 bytes at j/2 and 32 floats at j with j + 32 <= end;
        // qs has end/2 bytes and every x has >= end floats (checked by the wrapper).
        unsafe {
            while j < end {
                let w = load_q4_block(qp.add(j / 2)).map(|v| _mm256_mul_ps(v, d));
                for t in 0..4 {
                    let p = xp[t].add(j);
                    a[t] = _mm256_fmadd_ps(w[0], _mm256_loadu_ps(p), a[t]);
                    b[t] = _mm256_fmadd_ps(w[1], _mm256_loadu_ps(p.add(8)), b[t]);
                    a[t] = _mm256_fmadd_ps(w[2], _mm256_loadu_ps(p.add(16)), a[t]);
                    b[t] = _mm256_fmadd_ps(w[3], _mm256_loadu_ps(p.add(24)), b[t]);
                }
                j += Q4_BLOCK;
            }
        }
        let m = f16_to_f32(mins[gi]);
        for t in 0..4 {
            offset[t] += m * xsums[t][gi];
        }
    }
    let mut out = [0f32; 4];
    for t in 0..4 {
        out[t] = hsum(_mm256_add_ps(a[t], b[t])) + offset[t];
    }
    out
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn axpy(a: f32, x: &[f32], y: &mut [f32]) {
    let n = y.len();
    let av = _mm256_set1_ps(a);
    let (xp, yp) = (x.as_ptr(), y.as_mut_ptr());
    let mut j = 0;
    // SAFETY: j + 8 <= n = y.len() <= x.len(); y is exclusively borrowed.
    unsafe {
        while j + 8 <= n {
            _mm256_storeu_ps(yp.add(j), _mm256_fmadd_ps(av, _mm256_loadu_ps(xp.add(j)), _mm256_loadu_ps(yp.add(j))));
            j += 8;
        }
    }
    for k in j..n {
        y[k] += a * x[k];
    }
}
