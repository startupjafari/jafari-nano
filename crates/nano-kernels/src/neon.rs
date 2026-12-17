//! NEON kernels (aarch64). NEON (Advanced SIMD) is part of the aarch64 baseline, so the
//! token is still obtained through runtime detection for symmetry with x86, but it always
//! succeeds on a conforming CPU.
//!
//! `unsafe` is confined to this module (TD-046): the safe wrappers check every slice length
//! the loads rely on before entering the `unsafe` inner functions.
//!
//! Status: compile-checked on `aarch64-apple-darwin` (no aarch64 machine is available to
//! run the tests); the same scalar-comparison tests run automatically on such a machine.

use crate::matrix::Q4_BLOCK;
use std::arch::aarch64::*;

/// Proof that the running CPU supports NEON.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Neon(());

#[inline]
fn f16(bits: u16) -> f32 {
    half::f16::from_bits(bits).to_f32()
}

impl Neon {
    pub fn detect() -> Option<Self> {
        std::arch::is_aarch64_feature_detected!("neon").then_some(Neon(()))
    }

    pub fn dot1_f32(self, w: &[f32], x: &[f32]) -> f32 {
        assert!(x.len() >= w.len());
        // SAFETY: NEON is present (token); x covers w.len() elements.
        unsafe { dot1_f32(w, x) }
    }

    pub fn dot4_f32(self, w: &[f32], xs: [&[f32]; 4]) -> [f32; 4] {
        assert!(xs.iter().all(|x| x.len() >= w.len()));
        // SAFETY: NEON is present; every x covers w.len() elements.
        unsafe { [dot1_f32(w, xs[0]), dot1_f32(w, xs[1]), dot1_f32(w, xs[2]), dot1_f32(w, xs[3])] }
    }

    pub fn dot1_bf16(self, w: &[u16], x: &[f32]) -> f32 {
        assert!(x.len() >= w.len());
        // SAFETY: NEON is present; x covers w.len() elements.
        unsafe { dot1_bf16(w, x) }
    }

    pub fn dot4_bf16(self, w: &[u16], xs: [&[f32]; 4]) -> [f32; 4] {
        assert!(xs.iter().all(|x| x.len() >= w.len()));
        // SAFETY: NEON is present; every x covers w.len() elements.
        unsafe { dot4_bf16(w, xs) }
    }

    pub fn dot1_q8(self, qs: &[i8], scales: &[u16], g: usize, x: &[f32]) -> f32 {
        assert!(g.is_multiple_of(8) && qs.len() == scales.len() * g && x.len() >= qs.len());
        // SAFETY: NEON is present; qs and x cover scales.len()·g elements, g.is_multiple_of(8).
        unsafe { dot1_q8(qs, scales, g, x) }
    }

    pub fn dot4_q8(self, qs: &[i8], scales: &[u16], g: usize, xs: [&[f32]; 4]) -> [f32; 4] {
        assert!(g.is_multiple_of(8) && qs.len() == scales.len() * g && xs.iter().all(|x| x.len() >= qs.len()));
        // SAFETY: as in dot1_q8 for each x.
        unsafe { xs.map(|x| dot1_q8(qs, scales, g, x)) }
    }

    pub fn dot1_q4(self, qs: &[u8], scales: &[u16], mins: &[u16], g: usize, x: &[f32], xsum: &[f32]) -> f32 {
        let groups = scales.len();
        assert!(g.is_multiple_of(Q4_BLOCK) && mins.len() == groups && qs.len() * 2 == groups * g);
        assert!(x.len() >= groups * g && xsum.len() >= groups);
        // SAFETY: NEON is present; qs holds groups·g/2 bytes and x groups·g floats.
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
        let mut out = [0f32; 4];
        for t in 0..4 {
            out[t] = self.dot1_q4(qs, scales, mins, g, xs[t], xsums[t]);
        }
        out
    }

    pub fn axpy(self, a: f32, x: &[f32], y: &mut [f32]) {
        assert!(x.len() >= y.len());
        // SAFETY: NEON is present; x covers y.len() elements.
        unsafe { axpy(a, x, y) }
    }

    pub fn dots_strided(self, q: &[f32], base: &[f32], stride: usize, out: &mut [f32]) {
        crate::check_strided(q.len(), base.len(), stride, out.len());
        let d = q.len();
        for (s, o) in out.iter_mut().enumerate() {
            *o = self.dot1_f32(q, &base[s * stride..s * stride + d]);
        }
    }

    pub fn axpys_strided(self, p: &[f32], base: &[f32], stride: usize, out: &mut [f32]) {
        crate::check_strided(out.len(), base.len(), stride, p.len());
        let d = out.len();
        for (s, &a) in p.iter().enumerate() {
            self.axpy(a, &base[s * stride..s * stride + d], out);
        }
    }
}

#[target_feature(enable = "neon")]
unsafe fn dot1_f32(w: &[f32], x: &[f32]) -> f32 {
    let n = w.len();
    let (wp, xp) = (w.as_ptr(), x.as_ptr());
    let mut a0 = vdupq_n_f32(0.0);
    let mut a1 = vdupq_n_f32(0.0);
    let mut j = 0;
    // SAFETY: j + 8 <= n <= x.len().
    unsafe {
        while j + 8 <= n {
            a0 = vfmaq_f32(a0, vld1q_f32(wp.add(j)), vld1q_f32(xp.add(j)));
            a1 = vfmaq_f32(a1, vld1q_f32(wp.add(j + 4)), vld1q_f32(xp.add(j + 4)));
            j += 8;
        }
    }
    let mut s = vaddvq_f32(vaddq_f32(a0, a1));
    for k in j..n {
        s += w[k] * x[k];
    }
    s
}

/// 4 bf16 at `p` widened to f32.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn load_bf16x4(p: *const u16) -> float32x4_t {
    // SAFETY: the caller guarantees 4 readable u16 at p.
    unsafe { vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(vld1_u16(p)))) }
}

#[target_feature(enable = "neon")]
unsafe fn dot1_bf16(w: &[u16], x: &[f32]) -> f32 {
    let n = w.len();
    let (wp, xp) = (w.as_ptr(), x.as_ptr());
    let mut a0 = vdupq_n_f32(0.0);
    let mut a1 = vdupq_n_f32(0.0);
    let mut j = 0;
    // SAFETY: j + 8 <= n <= x.len().
    unsafe {
        while j + 8 <= n {
            a0 = vfmaq_f32(a0, load_bf16x4(wp.add(j)), vld1q_f32(xp.add(j)));
            a1 = vfmaq_f32(a1, load_bf16x4(wp.add(j + 4)), vld1q_f32(xp.add(j + 4)));
            j += 8;
        }
    }
    let mut s = vaddvq_f32(vaddq_f32(a0, a1));
    for k in j..n {
        s += crate::bf16_bits_to_f32(w[k]) * x[k];
    }
    s
}

#[target_feature(enable = "neon")]
unsafe fn dot4_bf16(w: &[u16], xs: [&[f32]; 4]) -> [f32; 4] {
    let n = w.len();
    let wp = w.as_ptr();
    let xp = xs.map(<[f32]>::as_ptr);
    let mut a = [vdupq_n_f32(0.0); 4];
    let mut j = 0;
    // SAFETY: j + 4 <= n and every x has >= n elements.
    unsafe {
        while j + 4 <= n {
            let wv = load_bf16x4(wp.add(j));
            for t in 0..4 {
                a[t] = vfmaq_f32(a[t], wv, vld1q_f32(xp[t].add(j)));
            }
            j += 4;
        }
    }
    let mut out = [0f32; 4];
    for t in 0..4 {
        out[t] = vaddvq_f32(a[t]);
        for k in j..n {
            out[t] += crate::bf16_bits_to_f32(w[k]) * xs[t][k];
        }
    }
    out
}

#[target_feature(enable = "neon")]
unsafe fn dot1_q8(qs: &[i8], scales: &[u16], g: usize, x: &[f32]) -> f32 {
    let (qp, xp) = (qs.as_ptr(), x.as_ptr());
    let mut total = 0f32;
    for (gi, &s) in scales.iter().enumerate() {
        let mut a0 = vdupq_n_f32(0.0);
        let mut a1 = vdupq_n_f32(0.0);
        let mut j = gi * g;
        let end = j + g;
        // SAFETY: j + 8 <= end <= qs.len() <= x.len().
        unsafe {
            while j < end {
                let q = vmovl_s8(vld1_s8(qp.add(j)));
                let lo = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q)));
                let hi = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q)));
                a0 = vfmaq_f32(a0, lo, vld1q_f32(xp.add(j)));
                a1 = vfmaq_f32(a1, hi, vld1q_f32(xp.add(j + 4)));
                j += 8;
            }
        }
        total += f16(s) * vaddvq_f32(vaddq_f32(a0, a1));
    }
    total
}

#[target_feature(enable = "neon")]
unsafe fn dot1_q4(qs: &[u8], scales: &[u16], mins: &[u16], g: usize, x: &[f32], xsum: &[f32]) -> f32 {
    let (qp, xp) = (qs.as_ptr(), x.as_ptr());
    let mut total = 0f32;
    for gi in 0..scales.len() {
        let mut acc = vdupq_n_f32(0.0);
        let mut j = gi * g;
        let end = j + g;
        // SAFETY: each block reads 16 bytes at j/2 and 32 floats at j, j + 32 <= end.
        unsafe {
            while j < end {
                let bytes = vld1q_u8(qp.add(j / 2));
                let lo = vandq_u8(bytes, vdupq_n_u8(0x0f));
                let hi = vshrq_n_u8::<4>(bytes);
                for (half_idx, codes) in [lo, hi].into_iter().enumerate() {
                    let base = j + half_idx * 16;
                    let w16_lo = vmovl_u8(vget_low_u8(codes));
                    let w16_hi = vmovl_u8(vget_high_u8(codes));
                    let parts = [
                        vcvtq_f32_u32(vmovl_u16(vget_low_u16(w16_lo))),
                        vcvtq_f32_u32(vmovl_u16(vget_high_u16(w16_lo))),
                        vcvtq_f32_u32(vmovl_u16(vget_low_u16(w16_hi))),
                        vcvtq_f32_u32(vmovl_u16(vget_high_u16(w16_hi))),
                    ];
                    for (k, wv) in parts.into_iter().enumerate() {
                        acc = vfmaq_f32(acc, wv, vld1q_f32(xp.add(base + 4 * k)));
                    }
                }
                j += Q4_BLOCK;
            }
        }
        total += f16(scales[gi]) * vaddvq_f32(acc) + f16(mins[gi]) * xsum[gi];
    }
    total
}

#[target_feature(enable = "neon")]
unsafe fn axpy(a: f32, x: &[f32], y: &mut [f32]) {
    let n = y.len();
    let (xp, yp) = (x.as_ptr(), y.as_mut_ptr());
    let mut j = 0;
    // SAFETY: j + 4 <= n = y.len() <= x.len(); y is exclusively borrowed.
    unsafe {
        while j + 4 <= n {
            vst1q_f32(yp.add(j), vfmaq_n_f32(vld1q_f32(yp.add(j)), vld1q_f32(xp.add(j)), a));
            j += 4;
        }
    }
    for k in j..n {
        y[k] += a * x[k];
    }
}
