//! SIMD paths of the VQ lookup-table kernel ([`crate::vq`]): table building and gathers.
//!
//! `unsafe` is confined to this module (TD-046). Soundness rests on:
//! 1. a CPU-feature token ([`crate::avx2::Avx2`] / [`crate::neon::Neon`]) that exists only
//!    after run-time detection, so the `#[target_feature]` functions run only on CPUs that
//!    have the features;
//! 2. the safe wrappers checking every length the raw loads rely on (codes, high-bit words,
//!    tables, accumulators) before entering the inner functions;
//! 3. every table index being masked with `table.len() − 1` (a power of two) right before
//!    the gather, so no lookup can leave its table whatever bytes the code planes hold.
//!
//! The arithmetic mirrors the scalar reference operation by operation (multiply, then add;
//! no FMA), so all paths give bit-identical results.

use crate::vq::Plane;

/// Panics unless the plane slices cover `n` rows (`n` a multiple of 8) for `h` high bits.
fn check_planes(planes: &[Plane<'_>], h: u32, n: usize) {
    assert!(n.is_multiple_of(8) && h <= 4, "vq gather: {n} rows, {h} high bits");
    for p in planes {
        assert!(p.tab.len().is_power_of_two() && p.lo.len() >= n, "vq gather: plane too short");
        if h > 0 && n > 0 {
            // The last group's high bits are read as one u32 starting at (n/8 − 1)·h.
            assert!(p.hi.len() >= (n / 8 - 1) * h as usize + 4, "vq gather: high bits too short");
        }
    }
}

fn check_table(book: &[f32], d: usize, x: &[f32], tab: &[f32], lanes: usize) {
    let kc = tab.len();
    assert!(d >= 1 && kc.is_multiple_of(lanes) && book.len() >= d * kc && x.len() >= d, "vq table: bad shape");
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{check_planes, check_table};
    use crate::avx2::Avx2;
    use crate::vq::Plane;
    use std::arch::x86_64::*;

    pub(crate) fn build_table_avx2(_t: Avx2, book: &[f32], d: usize, x: &[f32], tab: &mut [f32]) {
        check_table(book, d, x, tab, 8);
        // SAFETY: the token proves avx2/fma/f16c; book holds d rows of tab.len() floats,
        // tab.len() is a multiple of 8 and x holds d values (checked above).
        unsafe { build_table(book, d, x, tab) }
    }

    pub(crate) fn gather_avx2(_t: Avx2, planes: &[Plane<'_>], h: u32, acc: &mut [f32]) {
        check_planes(planes, h, acc.len());
        // SAFETY: the token proves the features; every plane covers acc.len() rows (codes
        // and high-bit words, checked above); indices are masked to the table length.
        unsafe { gather(planes, h, acc) }
    }

    pub(crate) fn gather_scaled_avx2(_t: Avx2, plane: Plane<'_>, h: u32, s: &[f32], acc: &mut [f32]) {
        check_planes(&[plane], h, acc.len());
        assert!(s.len() >= acc.len(), "vq gather: scales too short");
        // SAFETY: as in gather_avx2; s covers acc.len() rows.
        unsafe { gather_scaled(plane, h, s, acc) }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn build_table(book: &[f32], d: usize, x: &[f32], tab: &mut [f32]) {
        let kc = tab.len();
        let (bp, tp) = (book.as_ptr(), tab.as_mut_ptr());
        let x0 = _mm256_set1_ps(x[0]);
        for c in (0..kc).step_by(8) {
            // SAFETY: c + 8 <= kc and j·kc + c + 8 <= d·kc <= book.len() (wrapper).
            unsafe {
                let mut v = _mm256_mul_ps(x0, _mm256_loadu_ps(bp.add(c)));
                for (j, &xj) in x.iter().enumerate().take(d).skip(1) {
                    v = _mm256_add_ps(v, _mm256_mul_ps(_mm256_set1_ps(xj), _mm256_loadu_ps(bp.add(j * kc + c))));
                }
                _mm256_storeu_ps(tp.add(c), v);
            }
        }
    }

    /// Indices of rows `8q … 8q + 7` of a plane, masked to its table.
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn indices(p: &Plane<'_>, q: usize, h: u32, shifts: __m256i, hmask: __m256i) -> __m256i {
        // SAFETY: the wrapper checked that lo covers 8q + 8 bytes and hi covers the 4-byte
        // word at q·h.
        unsafe {
            let mut idx = _mm256_cvtepu8_epi32(_mm_loadl_epi64(p.lo.as_ptr().add(q * 8).cast()));
            if h > 0 {
                let w = p.hi.as_ptr().add(q * h as usize).cast::<u32>().read_unaligned();
                let hv = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(w as i32), shifts), hmask);
                idx = _mm256_or_si256(idx, _mm256_slli_epi32::<8>(hv));
            }
            _mm256_and_si256(idx, _mm256_set1_epi32(p.tab.len() as i32 - 1))
        }
    }

    fn shift_vectors(h: u32) -> (__m256i, __m256i) {
        let h = h as i32;
        // SAFETY: plain register construction (AVX is implied by the caller's token).
        unsafe { (_mm256_setr_epi32(0, h, 2 * h, 3 * h, 4 * h, 5 * h, 6 * h, 7 * h), _mm256_set1_epi32((1 << h) - 1)) }
    }

    /// Dispatch to a version specialized on the plane count (1–4) and the high-bit width, so
    /// the plane pointers stay in registers and the high-bit branch disappears.
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn gather(planes: &[Plane<'_>], h: u32, acc: &mut [f32]) {
        for chunk in planes.chunks(4) {
            // SAFETY: forwarded preconditions (wrapper-checked lengths, masked indices).
            unsafe {
                match (chunk.len(), h) {
                    (1, 0) => gather_n::<1, 0>(chunk, acc),
                    (2, 0) => gather_n::<2, 0>(chunk, acc),
                    (3, 0) => gather_n::<3, 0>(chunk, acc),
                    (4, 0) => gather_n::<4, 0>(chunk, acc),
                    (1, 1) => gather_n::<1, 1>(chunk, acc),
                    (2, 1) => gather_n::<2, 1>(chunk, acc),
                    (3, 1) => gather_n::<3, 1>(chunk, acc),
                    (4, 1) => gather_n::<4, 1>(chunk, acc),
                    (1, 2) => gather_n::<1, 2>(chunk, acc),
                    (2, 2) => gather_n::<2, 2>(chunk, acc),
                    (3, 2) => gather_n::<3, 2>(chunk, acc),
                    (4, 2) => gather_n::<4, 2>(chunk, acc),
                    (1, 3) => gather_n::<1, 3>(chunk, acc),
                    (2, 3) => gather_n::<2, 3>(chunk, acc),
                    (3, 3) => gather_n::<3, 3>(chunk, acc),
                    (4, 3) => gather_n::<4, 3>(chunk, acc),
                    (1, _) => gather_n::<1, 4>(chunk, acc),
                    (2, _) => gather_n::<2, 4>(chunk, acc),
                    (3, _) => gather_n::<3, 4>(chunk, acc),
                    (_, _) => gather_n::<4, 4>(chunk, acc),
                }
            }
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn gather_n<const N: usize, const H: u32>(planes: &[Plane<'_>], acc: &mut [f32]) {
        let tabs: [*const f32; N] = std::array::from_fn(|i| planes[i].tab.as_ptr());
        let los: [*const u8; N] = std::array::from_fn(|i| planes[i].lo.as_ptr());
        let his: [*const u8; N] = std::array::from_fn(|i| planes[i].hi.as_ptr());
        let masks: [__m256i; N] = std::array::from_fn(|i| _mm256_set1_epi32(planes[i].tab.len() as i32 - 1));
        let (shifts, hmask) = shift_vectors(H);
        let ap = acc.as_mut_ptr();
        for q in 0..acc.len() / 8 {
            // SAFETY: 8q + 8 <= acc.len(); each lo covers 8q + 8 bytes and each hi the u32 at
            // q·H (wrapper); indices are masked to each table's length.
            unsafe {
                let mut v = _mm256_loadu_ps(ap.add(q * 8));
                for i in 0..N {
                    let mut idx = _mm256_cvtepu8_epi32(_mm_loadl_epi64(los[i].add(q * 8).cast()));
                    if H > 0 {
                        let w = his[i].add(q * H as usize).cast::<u32>().read_unaligned();
                        let hv = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(w as i32), shifts), hmask);
                        idx = _mm256_or_si256(idx, _mm256_slli_epi32::<8>(hv));
                    }
                    idx = _mm256_and_si256(idx, masks[i]);
                    v = _mm256_add_ps(v, _mm256_i32gather_ps::<4>(tabs[i], idx));
                }
                _mm256_storeu_ps(ap.add(q * 8), v);
            }
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn gather_scaled(p: Plane<'_>, h: u32, s: &[f32], acc: &mut [f32]) {
        let (shifts, hmask) = shift_vectors(h);
        let (ap, sp) = (acc.as_mut_ptr(), s.as_ptr());
        for q in 0..acc.len() / 8 {
            // SAFETY: 8q + 8 <= acc.len() <= s.len(); indices are masked to the table.
            unsafe {
                let idx = indices(&p, q, h, shifts, hmask);
                let g = _mm256_i32gather_ps::<4>(p.tab.as_ptr(), idx);
                let v = _mm256_add_ps(_mm256_loadu_ps(ap.add(q * 8)), _mm256_mul_ps(_mm256_loadu_ps(sp.add(q * 8)), g));
                _mm256_storeu_ps(ap.add(q * 8), v);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) use x86::{build_table_avx2, gather_avx2, gather_scaled_avx2};

#[cfg(target_arch = "aarch64")]
mod arm {
    use super::{check_planes, check_table};
    use crate::neon::Neon;
    use crate::vq::Plane;
    use std::arch::aarch64::*;

    pub(crate) fn build_table_neon(_t: Neon, book: &[f32], d: usize, x: &[f32], tab: &mut [f32]) {
        check_table(book, d, x, tab, 4);
        // SAFETY: NEON is present (token); book holds d rows of tab.len() floats, tab.len()
        // is a multiple of 4 and x holds d values (checked above).
        unsafe { build_table(book, d, x, tab) }
    }

    pub(crate) fn gather_neon(_t: Neon, planes: &[Plane<'_>], h: u32, acc: &mut [f32]) {
        check_planes(planes, h, acc.len());
        // SAFETY: NEON is present; every plane covers acc.len() rows (checked above).
        unsafe { gather(planes, h, acc) }
    }

    pub(crate) fn gather_scaled_neon(_t: Neon, plane: Plane<'_>, h: u32, s: &[f32], acc: &mut [f32]) {
        check_planes(&[plane], h, acc.len());
        assert!(s.len() >= acc.len(), "vq gather: scales too short");
        // SAFETY: as in gather_neon; s covers acc.len() rows.
        unsafe { gather_scaled(plane, h, s, acc) }
    }

    #[target_feature(enable = "neon")]
    unsafe fn build_table(book: &[f32], d: usize, x: &[f32], tab: &mut [f32]) {
        let kc = tab.len();
        let (bp, tp) = (book.as_ptr(), tab.as_mut_ptr());
        for c in (0..kc).step_by(4) {
            // SAFETY: c + 4 <= kc and j·kc + c + 4 <= d·kc <= book.len() (wrapper).
            unsafe {
                let mut v = vmulq_f32(vdupq_n_f32(x[0]), vld1q_f32(bp.add(c)));
                for (j, &xj) in x.iter().enumerate().take(d).skip(1) {
                    v = vaddq_f32(v, vmulq_f32(vdupq_n_f32(xj), vld1q_f32(bp.add(j * kc + c))));
                }
                vst1q_f32(tp.add(c), v);
            }
        }
    }

    /// Table values of rows `4q … 4q + 3` of a plane (masked scalar lookups: NEON has no gather).
    #[inline]
    fn lookups(p: &Plane<'_>, q: usize, h: u32) -> [f32; 4] {
        let mask = p.tab.len() - 1;
        std::array::from_fn(|i| p.tab[crate::vq::code_at(p.lo, p.hi, h as usize, 4 * q + i) & mask])
    }

    #[target_feature(enable = "neon")]
    unsafe fn gather(planes: &[Plane<'_>], h: u32, acc: &mut [f32]) {
        let ap = acc.as_mut_ptr();
        for q in 0..acc.len() / 4 {
            // SAFETY: 4q + 4 <= acc.len().
            unsafe {
                let mut v = vld1q_f32(ap.add(q * 4));
                for p in planes {
                    let g = lookups(p, q, h);
                    v = vaddq_f32(v, vld1q_f32(g.as_ptr()));
                }
                vst1q_f32(ap.add(q * 4), v);
            }
        }
    }

    #[target_feature(enable = "neon")]
    unsafe fn gather_scaled(p: Plane<'_>, h: u32, s: &[f32], acc: &mut [f32]) {
        let (ap, sp) = (acc.as_mut_ptr(), s.as_ptr());
        for q in 0..acc.len() / 4 {
            // SAFETY: 4q + 4 <= acc.len() <= s.len().
            unsafe {
                let g = lookups(&p, q, h);
                let v = vaddq_f32(vld1q_f32(ap.add(q * 4)), vmulq_f32(vld1q_f32(sp.add(q * 4)), vld1q_f32(g.as_ptr())));
                vst1q_f32(ap.add(q * 4), v);
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
pub(crate) use arm::{build_table_neon, gather_neon, gather_scaled_neon};
