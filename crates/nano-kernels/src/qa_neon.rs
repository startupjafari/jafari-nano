//! NEON kernels of the `qa` layout and the FWHT (aarch64).
//!
//! `unsafe` is confined to this module (TD-046): the safe wrappers check every slice length
//! the loads rely on before entering the `unsafe` inner functions.
//!
//! Status: compile-checked on `aarch64-apple-darwin` (no aarch64 machine is available to run
//! the tests); the same scalar-comparison tests run automatically on such a machine.

use crate::neon::Neon;
use crate::qa::{GATHER, Kernel, Layout, NIBBLE_BLOCK, PAD, QA_RUN, lane_mask};
use crate::rotation::fwht_scale;
use std::arch::aarch64::*;

fn check(k: &Kernel<'_>, scales: &[u16], zeros: &[u8], x: &[f32], xsum: &[f32]) {
    let groups = k.width.div_ceil(k.group);
    assert!((2..=8).contains(&k.bits) && k.group.is_multiple_of(QA_RUN) && k.group > 0);
    assert!(k.width.is_multiple_of(QA_RUN) && k.codes.len() >= k.width / QA_RUN * k.bits as usize + PAD);
    assert!(scales.len() == groups && zeros.len() == groups && xsum.len() >= groups && x.len() >= k.width);
}

#[inline]
fn f16(bits: u16) -> f32 {
    half::f16::from_bits(bits).to_f32()
}

pub fn dot1(_t: Neon, k: &Kernel<'_>, scales: &[u16], zeros: &[u8], x: &[f32], xsum: &[f32]) -> f32 {
    check(k, scales, zeros, x, xsum);
    // SAFETY: NEON is present (token); code reads stay within stride + PAD and x covers
    // width floats (checked above).
    unsafe { dot1_inner(k, scales, zeros, x, xsum) }
}

pub fn dot4(t: Neon, k: &Kernel<'_>, scales: &[u16], zeros: &[u8], xs: [&[f32]; 4], xsums: [&[f32]; 4]) -> [f32; 4] {
    [0, 1, 2, 3].map(|i| dot1(t, k, scales, zeros, xs[i], xsums[i]))
}

/// In-place normalized FWHT; bit-identical to the scalar reference.
pub fn fwht(_t: Neon, x: &mut [f32]) {
    if x.len() < 4 {
        crate::rotation::fwht_scalar(x);
        return;
    }
    assert!(x.len().is_power_of_two());
    // SAFETY: NEON is present; the length is a power of two ≥ 4, so every 4-float access
    // below is inside the slice.
    unsafe { fwht_inner(x) };
    fwht_scale(x);
}

/// The 8 codes of run `c` as two f32 vectors.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn run(codes: *const u8, c: usize, bits: usize, mlo: uint32x4_t, mhi: uint32x4_t) -> [float32x4_t; 2] {
    let sh0 = [0i32, -1, -2, -3];
    let sh1 = [-4i32, -5, -6, -7];
    // SAFETY: caller guarantees the shift arrays and c·bits + 4 (+ 8 for bits > 4) bytes.
    unsafe {
        let (s0, s1) = (vld1q_s32(sh0.as_ptr()), vld1q_s32(sh1.as_ptr()));
        let g = vdupq_n_u32(GATHER);
        let lo = vdupq_n_u32(codes.add(c * bits).cast::<u32>().read_unaligned());
        let mut q0 = vshrq_n_u32::<24>(vmulq_u32(vandq_u32(vshlq_u32(lo, s0), mlo), g));
        let mut q1 = vshrq_n_u32::<24>(vmulq_u32(vandq_u32(vshlq_u32(lo, s1), mlo), g));
        if bits > 4 {
            let hi = vdupq_n_u32(codes.add(c * bits + 4).cast::<u32>().read_unaligned());
            let h0 = vshrq_n_u32::<24>(vmulq_u32(vandq_u32(vshlq_u32(hi, s0), mhi), g));
            let h1 = vshrq_n_u32::<24>(vmulq_u32(vandq_u32(vshlq_u32(hi, s1), mhi), g));
            q0 = vorrq_u32(q0, vshlq_n_u32::<4>(h0));
            q1 = vorrq_u32(q1, vshlq_n_u32::<4>(h1));
        }
        [vcvtq_f32_u32(q0), vcvtq_f32_u32(q1)]
    }
}

/// 8 byte codes at `p` as two f32 vectors.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn byte_run(p: *const u8) -> [float32x4_t; 2] {
    // SAFETY: the caller guarantees 8 readable bytes at p.
    unsafe {
        let w = vmovl_u8(vld1_u8(p));
        [vcvtq_f32_u32(vmovl_u16(vget_low_u16(w))), vcvtq_f32_u32(vmovl_u16(vget_high_u16(w)))]
    }
}

/// Run `c` (8 columns) of nibble blocks as two f32 vectors.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn nibble_run(codes: *const u8, c: usize) -> [float32x4_t; 2] {
    let (blk, part) = (c / 4, c % 4);
    // SAFETY: the caller guarantees the 16 bytes of block `blk`; 8 of them are read.
    unsafe {
        let b = vld1_u8(codes.add(blk * NIBBLE_BLOCK / 2 + (part % 2) * 8));
        let v = if part < 2 { vand_u8(b, vdup_n_u8(0x0f)) } else { vshr_n_u8::<4>(b) };
        let w = vmovl_u8(v);
        [vcvtq_f32_u32(vmovl_u16(vget_low_u16(w))), vcvtq_f32_u32(vmovl_u16(vget_high_u16(w)))]
    }
}

#[target_feature(enable = "neon")]
unsafe fn dot1_inner(k: &Kernel<'_>, scales: &[u16], zeros: &[u8], x: &[f32], xsum: &[f32]) -> f32 {
    let bits = k.bits as usize;
    let mlo = vdupq_n_u32(lane_mask(k.bits.min(4)));
    let mhi = vdupq_n_u32(lane_mask(k.bits.saturating_sub(4)));
    let (cp, xp) = (k.codes.as_ptr(), x.as_ptr());
    let mut total = 0f32;
    for gi in 0..scales.len() {
        let (c0, c1) = (gi * k.group / QA_RUN, ((gi + 1) * k.group).min(k.width) / QA_RUN);
        let (mut a0, mut a1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        // SAFETY: runs c < c1 ≤ width/8 (code reads in bounds, wrapper); x reads at
        // 8c..8c+8 ≤ width.
        unsafe {
            for c in c0..c1 {
                let q = match k.layout {
                    Layout::Sliced => run(cp, c, bits, mlo, mhi),
                    Layout::Byte => byte_run(cp.add(c * 8)),
                    Layout::Nibble => nibble_run(cp, c),
                };
                a0 = vfmaq_f32(a0, q[0], vld1q_f32(xp.add(c * QA_RUN)));
                a1 = vfmaq_f32(a1, q[1], vld1q_f32(xp.add(c * QA_RUN + 4)));
            }
        }
        let s = f16(scales[gi]);
        total += s * (vaddvq_f32(vaddq_f32(a0, a1)) - f32::from(zeros[gi]) * xsum[gi]);
    }
    total
}

#[target_feature(enable = "neon")]
unsafe fn fwht_inner(x: &mut [f32]) {
    let n = x.len();
    let p = x.as_mut_ptr();
    let s1 = [1.0f32, -1.0, 1.0, -1.0];
    let s2 = [1.0f32, 1.0, -1.0, -1.0];
    // SAFETY: every access is at i (+ h) with i + 4 ≤ n (n a power of two ≥ 4); x is
    // exclusively borrowed; the sign arrays hold 4 floats.
    unsafe {
        let (v1, v2) = (vld1q_f32(s1.as_ptr()), vld1q_f32(s2.as_ptr()));
        for i in (0..n).step_by(4) {
            let mut v = vld1q_f32(p.add(i));
            // swap + v·sign: a + b on the lower lane of each pair, a − b on the upper one.
            v = vfmaq_f32(vrev64q_f32(v), v, v1);
            v = vfmaq_f32(vextq_f32::<2>(v, v), v, v2);
            vst1q_f32(p.add(i), v);
        }
        let mut h = 4;
        while h < n {
            for i in (0..n).step_by(2 * h) {
                for j in (i..i + h).step_by(4) {
                    let a = vld1q_f32(p.add(j));
                    let b = vld1q_f32(p.add(j + h));
                    vst1q_f32(p.add(j), vaddq_f32(a, b));
                    vst1q_f32(p.add(j + h), vsubq_f32(a, b));
                }
            }
            h *= 2;
        }
    }
}
