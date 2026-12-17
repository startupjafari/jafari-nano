//! AVX2 + FMA + F16C kernels of the `qa` layout and the FWHT (x86-64).
//!
//! `unsafe` is confined to this module (TD-046). Soundness: the [`Avx2`] token exists only
//! after the CPU feature check, and every safe wrapper checks the slice lengths the unaligned
//! loads rely on before calling the `#[target_feature]` inner function.

use crate::avx2::Avx2;
use crate::qa::{Kernel, Layout, NIBBLE_BLOCK, PAD, QA_RUN, lane_mask};
use crate::rotation::fwht_scale;
use std::arch::x86_64::*;

fn check(k: &Kernel<'_>, scales: &[u16], zeros: &[u8], x: &[f32], xsum: &[f32]) {
    let groups = k.width.div_ceil(k.group);
    assert!((2..=8).contains(&k.bits) && k.group.is_multiple_of(QA_RUN) && k.group > 0);
    assert!(k.width.is_multiple_of(QA_RUN) && k.codes.len() >= k.width / QA_RUN * k.bits as usize + PAD);
    assert!(scales.len() == groups && zeros.len() == groups && xsum.len() >= groups && x.len() >= k.width);
}

pub fn dot1(_t: Avx2, k: &Kernel<'_>, scales: &[u16], zeros: &[u8], x: &[f32], xsum: &[f32]) -> f32 {
    check(k, scales, zeros, x, xsum);
    // SAFETY: the token proves avx2/fma/f16c; the code buffer covers every u32 read (run
    // offset + 4 ≤ stride + PAD, checked above) and x covers width floats.
    unsafe { dot1_inner(k, scales, zeros, x, xsum) }
}

pub fn dot4(_t: Avx2, k: &Kernel<'_>, scales: &[u16], zeros: &[u8], xs: [&[f32]; 4], xsums: [&[f32]; 4]) -> [f32; 4] {
    for i in 0..4 {
        check(k, scales, zeros, xs[i], xsums[i]);
    }
    // SAFETY: as in dot1, for all four inputs.
    unsafe { dot4_inner(k, scales, zeros, xs, xsums) }
}

/// In-place normalized FWHT; bit-identical to the scalar reference.
pub fn fwht(_t: Avx2, x: &mut [f32]) {
    if x.len() < 8 {
        crate::rotation::fwht_scalar(x);
        return;
    }
    assert!(x.len().is_power_of_two());
    // SAFETY: the token proves the features; the length is a power of two ≥ 8, so every
    // 8-float load/store below is inside the slice.
    unsafe { fwht_inner(x) };
    fwht_scale(x);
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

/// Constants of the bit-plane unpacking: lane shifts, low/high plane masks, plane weights.
#[derive(Clone, Copy)]
struct Unpack {
    shifts: __m256i,
    mlo: __m256i,
    mhi: __m256i,
    /// Bytes `[1, 2, 1, 2, …]`: `maddubs` folds plane pairs into 16-bit `b0 + 2·b1`.
    pair: __m256i,
    /// 16-bit `[1, 4]` / `[16, 64]`: `madd` folds the two pairs into the 32-bit code.
    quad_lo: __m256i,
    quad_hi: __m256i,
    bits: usize,
}

impl Unpack {
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    fn new(bits: u8) -> Self {
        Self {
            shifts: _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
            mlo: _mm256_set1_epi32(lane_mask(bits.min(4)) as i32),
            mhi: _mm256_set1_epi32(lane_mask(bits.saturating_sub(4)) as i32),
            pair: _mm256_set1_epi16(0x0201),
            quad_lo: _mm256_set1_epi32(0x0004_0001),
            quad_hi: _mm256_set1_epi32(0x0040_0010),
            bits: bits as usize,
        }
    }

    /// The 8 codes of bit-sliced run `c` as f32. After the shift by the lane index and the
    /// mask, byte `k` of lane `i` is bit `k` of code `i`; `maddubs` + `madd` weigh the bytes
    /// by 1, 2, 4, 8 (16, 32, 64, 128 for planes 4–7) and add them.
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn run(&self, codes: *const u8, c: usize) -> __m256 {
        // SAFETY: the caller guarantees c·bits + 4 (and + 8 for bits > 4) readable bytes.
        let lo = unsafe { codes.add(c * self.bits).cast::<u32>().read_unaligned() };
        let v = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(lo as i32), self.shifts), self.mlo);
        let mut q = _mm256_madd_epi16(_mm256_maddubs_epi16(v, self.pair), self.quad_lo);
        if self.bits > 4 {
            // SAFETY: as above (bits > 4 ⇒ c·bits + 8 ≤ stride + PAD).
            let hi = unsafe { codes.add(c * self.bits + 4).cast::<u32>().read_unaligned() };
            let v = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(hi as i32), self.shifts), self.mhi);
            q = _mm256_add_epi32(q, _mm256_madd_epi16(_mm256_maddubs_epi16(v, self.pair), self.quad_hi));
        }
        _mm256_cvtepi32_ps(q)
    }
}

/// 8 byte codes at `p` as f32.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn byte_run(p: *const u8) -> __m256 {
    // SAFETY: the caller guarantees 8 readable bytes at p.
    unsafe { _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(p.cast()))) }
}

/// One 32-column nibble block (16 bytes at `p`) as four vectors of 8 codes in column order.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn nibble_block(p: *const u8) -> [__m256; 4] {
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

/// `Σ q x` over runs `c0..c1` of one group (two accumulators).
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn group_dot(k: &Kernel<'_>, u: &Unpack, xp: *const f32, c0: usize, c1: usize) -> __m256 {
    let cp = k.codes.as_ptr();
    let (mut a0, mut a1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    // SAFETY: runs c0..c1 lie inside the row (code reads checked by the wrapper: nibble
    // blocks of 16 bytes, byte runs of 8, plane words of 4/8 within stride + PAD); x is
    // read at 8c..8c+8 ≤ width.
    unsafe {
        match k.layout {
            Layout::Nibble => {
                for blk in c0 / 4..c1 / 4 {
                    let w = nibble_block(cp.add(blk * NIBBLE_BLOCK / 2));
                    let p = xp.add(blk * NIBBLE_BLOCK);
                    a0 = _mm256_fmadd_ps(w[0], _mm256_loadu_ps(p), a0);
                    a1 = _mm256_fmadd_ps(w[1], _mm256_loadu_ps(p.add(8)), a1);
                    a0 = _mm256_fmadd_ps(w[2], _mm256_loadu_ps(p.add(16)), a0);
                    a1 = _mm256_fmadd_ps(w[3], _mm256_loadu_ps(p.add(24)), a1);
                }
            }
            Layout::Byte => {
                let mut c = c0;
                while c + 2 <= c1 {
                    a0 = _mm256_fmadd_ps(byte_run(cp.add(c * 8)), _mm256_loadu_ps(xp.add(c * QA_RUN)), a0);
                    a1 = _mm256_fmadd_ps(byte_run(cp.add(c * 8 + 8)), _mm256_loadu_ps(xp.add(c * QA_RUN + 8)), a1);
                    c += 2;
                }
                if c < c1 {
                    a0 = _mm256_fmadd_ps(byte_run(cp.add(c * 8)), _mm256_loadu_ps(xp.add(c * QA_RUN)), a0);
                }
            }
            Layout::Sliced => {
                let mut c = c0;
                while c + 2 <= c1 {
                    a0 = _mm256_fmadd_ps(u.run(cp, c), _mm256_loadu_ps(xp.add(c * QA_RUN)), a0);
                    a1 = _mm256_fmadd_ps(u.run(cp, c + 1), _mm256_loadu_ps(xp.add(c * QA_RUN + QA_RUN)), a1);
                    c += 2;
                }
                if c < c1 {
                    a0 = _mm256_fmadd_ps(u.run(cp, c), _mm256_loadu_ps(xp.add(c * QA_RUN)), a0);
                }
            }
        }
    }
    _mm256_add_ps(a0, a1)
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot1_inner(k: &Kernel<'_>, scales: &[u16], zeros: &[u8], x: &[f32], xsum: &[f32]) -> f32 {
    let u = Unpack::new(k.bits);
    let xp = x.as_ptr();
    let mut total = _mm256_setzero_ps();
    let mut offset = 0f32;
    for gi in 0..scales.len() {
        let (c0, c1) = (gi * k.group / QA_RUN, ((gi + 1) * k.group).min(k.width) / QA_RUN);
        // SAFETY: c0..c1 are runs of this row (see group_dot).
        let a = unsafe { group_dot(k, &u, xp, c0, c1) };
        let s = f16_to_f32(scales[gi]);
        total = _mm256_fmadd_ps(_mm256_set1_ps(s), a, total);
        offset += s * f32::from(zeros[gi]) * xsum[gi];
    }
    hsum(total) - offset
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot4_inner(k: &Kernel<'_>, scales: &[u16], zeros: &[u8], xs: [&[f32]; 4], xsums: [&[f32]; 4]) -> [f32; 4] {
    // Codes are unpacked once per run and shared by four tokens.
    let u = Unpack::new(k.bits);
    let cp = k.codes.as_ptr();
    let xp = xs.map(<[f32]>::as_ptr);
    let mut total = [_mm256_setzero_ps(); 4];
    let mut offset = [0f32; 4];
    for gi in 0..scales.len() {
        let (c0, c1) = (gi * k.group / QA_RUN, ((gi + 1) * k.group).min(k.width) / QA_RUN);
        let mut a = [_mm256_setzero_ps(); 4];
        // SAFETY: as in group_dot, for every x.
        unsafe {
            match k.layout {
                Layout::Nibble => {
                    for blk in c0 / 4..c1 / 4 {
                        let w = nibble_block(cp.add(blk * NIBBLE_BLOCK / 2));
                        for t in 0..4 {
                            let p = xp[t].add(blk * NIBBLE_BLOCK);
                            a[t] = _mm256_fmadd_ps(w[0], _mm256_loadu_ps(p), a[t]);
                            a[t] = _mm256_fmadd_ps(w[1], _mm256_loadu_ps(p.add(8)), a[t]);
                            a[t] = _mm256_fmadd_ps(w[2], _mm256_loadu_ps(p.add(16)), a[t]);
                            a[t] = _mm256_fmadd_ps(w[3], _mm256_loadu_ps(p.add(24)), a[t]);
                        }
                    }
                }
                Layout::Byte | Layout::Sliced => {
                    for c in c0..c1 {
                        let q = if k.layout == Layout::Byte { byte_run(cp.add(c * 8)) } else { u.run(cp, c) };
                        for t in 0..4 {
                            a[t] = _mm256_fmadd_ps(q, _mm256_loadu_ps(xp[t].add(c * QA_RUN)), a[t]);
                        }
                    }
                }
            }
        }
        let s = f16_to_f32(scales[gi]);
        let sv = _mm256_set1_ps(s);
        let sz = s * f32::from(zeros[gi]);
        for t in 0..4 {
            total[t] = _mm256_fmadd_ps(sv, a[t], total[t]);
            offset[t] += sz * xsums[t][gi];
        }
    }
    [0, 1, 2, 3].map(|t| hsum(total[t]) - offset[t])
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn fwht_inner(x: &mut [f32]) {
    let n = x.len();
    let p = x.as_mut_ptr();
    // Stages h = 1, 2, 4 inside each 8-float vector: y = v·sign + swap(v) is a + b on the
    // lower lane of each pair and a − b on the upper one, rounded once — the same as the
    // scalar butterflies.
    let s1 = _mm256_setr_ps(1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0);
    let s2 = _mm256_setr_ps(1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0);
    let s4 = _mm256_setr_ps(1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0);
    // SAFETY: every access is at an offset i (+ h) with i + 8 ≤ n (n is a power of two ≥ 8);
    // x is exclusively borrowed.
    unsafe {
        for i in (0..n).step_by(8) {
            let mut v = _mm256_loadu_ps(p.add(i));
            v = _mm256_fmadd_ps(v, s1, _mm256_permute_ps::<0b1011_0001>(v));
            v = _mm256_fmadd_ps(v, s2, _mm256_permute_ps::<0b0100_1110>(v));
            v = _mm256_fmadd_ps(v, s4, _mm256_permute2f128_ps::<1>(v, v));
            _mm256_storeu_ps(p.add(i), v);
        }
        let mut h = 8;
        while h < n {
            for i in (0..n).step_by(2 * h) {
                for j in (i..i + h).step_by(8) {
                    let a = _mm256_loadu_ps(p.add(j));
                    let b = _mm256_loadu_ps(p.add(j + h));
                    _mm256_storeu_ps(p.add(j), _mm256_add_ps(a, b));
                    _mm256_storeu_ps(p.add(j + h), _mm256_sub_ps(a, b));
                }
            }
            h *= 2;
        }
    }
}
