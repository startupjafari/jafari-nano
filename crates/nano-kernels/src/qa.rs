//! `qa`: group-wise scalar-quantized weights with an integer zero point, 2–8 bits, any group
//! size that is a multiple of 8, optionally in a rotated input basis.
//!
//! This is the run-time layout of the `.jng` `rtn` codec family as it is stored
//! (`w = s · (q − z)`, f16 scale `s`, integer zero point `z`, codes `q ∈ [0, 2^b − 1]`, groups
//! of `g` consecutive input columns, the last group possibly shorter) — symmetric and
//! asymmetric grids, round-to-nearest and GPTQ codes alike — and of `hadamard-rtn`
//! (the same grid on `W' = W Rᵀ`, see [`crate::rotation`]). The codes are repacked without
//! re-quantizing, so the matrix holds exactly the values the codec decoder produces, at the
//! codec's bit width, and the kernels compute
//!
//! `Σ_j w_j x_j = Σ_groups s · (Σ_{j∈g} q_j x_j − z · Σ_{j∈g} x_j)`
//!
//! with the per-group sums of `x` computed once per call and shared by every row. A rotated
//! matrix multiplies `R x` (computed once per token, `O(p log p)`), never `Rᵀ`.
//!
//! ## Bit-sliced code layout
//! Per row, the codes of each run of 8 columns take `b` bytes: byte `k` holds bit `k` of the
//! 8 codes (bit `i` = column `i` of the run). So a row of `p` columns takes exactly
//! `p / 8 · b` bytes — the file's bit width, for every `b` — and 8 codes unpack with a
//! handful of SIMD instructions independent of `b`: the (up to) 4 low planes are read as
//! one `u32` (byte `k` = plane `k`), broadcast to 8 lanes, shifted right by the lane index
//! and masked with `0x01010101`, which leaves bit `k` of the lane's code at bit `8k`; the
//! multiplication by `0x01020408` moves bits 0/8/16/24 to bits 24/25/26/27 without carries,
//! so `>> 24` is the 4-bit code. Planes 4–7 (5–8 bit codes) repeat this on the next `u32`.
//! The buffer has [`PAD`] spare bytes so the last `u32` read stays in bounds.
//!
//! Two widths have a cheaper layout of the same size (chosen by [`Layout::choose`]):
//! **4-bit** codes with groups and width that are multiples of 32 use the nibble blocks of
//! the int4 kernel (per 32 columns 16 bytes, byte `i` = column `i` | column `i + 16` << 4),
//! **8-bit** codes one byte per code — a 3–4× cheaper unpack than the bit planes.
//!
//! Group parameters: `rows × ⌈p/g⌉` f16 scales and `u8` zero points (3 bytes per group).

use crate::rotation::Rotation;
use crate::{Backend, Exec};
use nano_core::{NanoError, NanoResult};
use std::sync::Arc;

/// Columns per bit-sliced run.
pub const QA_RUN: usize = 8;
/// Spare bytes after the codes (the kernels read whole `u32`s).
pub const PAD: usize = 4;
/// Below this many multiply-adds a call runs on the calling thread.
const PARALLEL_MIN_MACS: usize = 64 * 1024;
/// Target working set of the weight rows one tile re-uses across tokens (≈ L1 size).
const TILE_BYTES: usize = 32 * 1024;

/// Bytes of a `rows × width` `qa` matrix with `bits`-bit codes and groups of `group`.
pub fn qa_bytes(rows: usize, width: usize, bits: u8, group: usize) -> usize {
    let groups = if group == 0 { 0 } else { width.div_ceil(group) };
    rows * (width / QA_RUN * bits as usize + 3 * groups)
}

/// Check the layout parameters of a `qa` matrix with `cols` inputs stored `width` wide.
pub fn check_layout(cols: usize, width: usize, bits: u8, group: usize) -> NanoResult<()> {
    if !(2..=8).contains(&bits) {
        return Err(NanoError::Unsupported(format!("qa: {bits}-bit codes (2..=8)")));
    }
    if cols == 0 || width < cols || !width.is_multiple_of(QA_RUN) {
        return Err(NanoError::Unsupported(format!(
            "qa: {cols} input columns stored {width} wide (a non-zero multiple of {QA_RUN} ≥ the input width)"
        )));
    }
    if group == 0 || !group.is_multiple_of(QA_RUN) || group > width {
        return Err(NanoError::Unsupported(format!("qa: group size {group} (a multiple of {QA_RUN}, ≤ {width})")));
    }
    Ok(())
}

/// How the codes of a row are laid out (all three take exactly `bits / 8` bytes per code).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Layout {
    /// Bit planes per run of 8 columns (any width 2..=8).
    Sliced,
    /// 4-bit nibbles in 32-column blocks (the int4 kernel's packing).
    Nibble,
    /// One byte per 8-bit code.
    Byte,
}

/// Columns per nibble block.
pub(crate) const NIBBLE_BLOCK: usize = 32;

impl Layout {
    pub(crate) fn choose(bits: u8, group: usize, width: usize) -> Layout {
        match bits {
            4 if group.is_multiple_of(NIBBLE_BLOCK) && width.is_multiple_of(NIBBLE_BLOCK) => Layout::Nibble,
            8 => Layout::Byte,
            _ => Layout::Sliced,
        }
    }
}

/// A `qa` matrix (see the module docs).
#[derive(Debug, Clone)]
pub struct QaMatrix {
    rows: usize,
    /// Logical input width.
    cols: usize,
    /// Stored width (`p` of the rotation, else `cols`).
    width: usize,
    bits: u8,
    group: usize,
    layout: Layout,
    /// Codes, `rows × width/8 × bits` bytes + [`PAD`].
    codes: Vec<u8>,
    scales: Vec<u16>,
    zeros: Vec<u8>,
    rot: Option<Arc<Rotation>>,
}

impl QaMatrix {
    /// Build from one code per byte (`rows × width`, row-major, each `< 2^bits`), f16 scales
    /// and integer zero points (`rows × ⌈width/group⌉` each), and the input rotation if the
    /// codes are in a rotated basis (`width == rot.p()`, `cols == rot.n()`).
    #[allow(clippy::too_many_arguments)]
    pub fn from_codes(
        rows: usize,
        cols: usize,
        bits: u8,
        group: usize,
        codes: &[u8],
        scales: Vec<u16>,
        zeros: Vec<u8>,
        rot: Option<Arc<Rotation>>,
    ) -> NanoResult<Self> {
        let width = match &rot {
            Some(r) => {
                if r.n() != cols {
                    return Err(NanoError::InvalidInput(format!("qa: rotation of width {} for {cols} inputs", r.n())));
                }
                r.p()
            }
            None => cols,
        };
        check_layout(cols, width, bits, group)?;
        let n =
            rows.checked_mul(width).ok_or_else(|| NanoError::InvalidInput(format!("qa: {rows}×{width} overflows")))?;
        let gpr = width.div_ceil(group);
        if codes.len() != n || scales.len() != rows * gpr || zeros.len() != rows * gpr {
            return Err(NanoError::InvalidInput(format!(
                "qa parts: {} codes / {} scales / {} zeros for {rows}×{width} g{group}",
                codes.len(),
                scales.len(),
                zeros.len()
            )));
        }
        let qmax = ((1u32 << bits) - 1) as u8;
        if let Some(&c) = codes.iter().chain(&zeros).find(|&&c| c > qmax) {
            return Err(NanoError::InvalidInput(format!("qa parts: code {c} > {qmax}")));
        }
        if let Some(bad) = scales.iter().find(|&&s| !half::f16::from_bits(s).is_finite()) {
            return Err(NanoError::InvalidInput(format!("qa parts: non-finite scale bits {bad:#06x}")));
        }
        let b = bits as usize;
        let layout = Layout::choose(bits, group, width);
        let mut packed = vec![0u8; n / QA_RUN * b + PAD];
        match layout {
            Layout::Sliced => {
                for (run, out) in codes.as_chunks::<QA_RUN>().0.iter().zip(packed.chunks_exact_mut(b)) {
                    for (k, byte) in out.iter_mut().enumerate() {
                        *byte = run.iter().enumerate().fold(0u8, |acc, (i, &c)| acc | (((c >> k) & 1) << i));
                    }
                }
            }
            Layout::Nibble => {
                let half = NIBBLE_BLOCK / 2;
                for (blk, out) in codes.as_chunks::<NIBBLE_BLOCK>().0.iter().zip(packed.chunks_exact_mut(half)) {
                    for (i, byte) in out.iter_mut().enumerate() {
                        *byte = blk[i] | (blk[i + half] << 4);
                    }
                }
            }
            Layout::Byte => packed[..n].copy_from_slice(codes),
        }
        Ok(Self { rows, cols, width, bits, group, layout, codes: packed, scales, zeros, rot })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Stored width (`≥ cols` when rotated with padding).
    pub fn width(&self) -> usize {
        self.width
    }

    pub fn bits(&self) -> u8 {
        self.bits
    }

    pub fn group(&self) -> usize {
        self.group
    }

    pub fn rotation(&self) -> Option<&Arc<Rotation>> {
        self.rot.as_ref()
    }

    fn groups_per_row(&self) -> usize {
        self.width.div_ceil(self.group)
    }

    fn row_stride(&self) -> usize {
        self.width / QA_RUN * self.bits as usize
    }

    /// Code bytes of row `r`, including the bytes the kernels may over-read.
    fn row_codes(&self, r: usize) -> &[u8] {
        let s = self.row_stride();
        &self.codes[r * s..(r + 1) * s + PAD]
    }

    /// Code of column `j` of row `r`.
    pub fn code(&self, r: usize, j: usize) -> u8 {
        let row = r * self.row_stride();
        match self.layout {
            Layout::Sliced => {
                let base = row + j / QA_RUN * self.bits as usize;
                (0..self.bits as usize).fold(0u8, |acc, k| acc | (((self.codes[base + k] >> (j % QA_RUN)) & 1) << k))
            }
            Layout::Nibble => {
                let (blk, i) = (j / NIBBLE_BLOCK, j % NIBBLE_BLOCK);
                let byte = self.codes[row + blk * NIBBLE_BLOCK / 2 + i % (NIBBLE_BLOCK / 2)];
                if i < NIBBLE_BLOCK / 2 { byte & 0x0f } else { byte >> 4 }
            }
            Layout::Byte => self.codes[row + j],
        }
    }

    /// Row `r` in the stored (rotated) basis: `s · (q − z)` per column.
    pub fn stored_row(&self, r: usize) -> Vec<f32> {
        let gpr = self.groups_per_row();
        (0..self.width)
            .map(|j| {
                let gi = r * gpr + j / self.group;
                let s = half::f16::from_bits(self.scales[gi]).to_f32();
                s * (f32::from(self.code(r, j)) - f32::from(self.zeros[gi]))
            })
            .collect()
    }

    /// Row `r` of the logical matrix `W` (`Rᵀ` applied to the stored row when rotated).
    pub fn row_to_f32(&self, r: usize, out: &mut [f32]) -> NanoResult<()> {
        let row = self.stored_row(r);
        match &self.rot {
            None => out.copy_from_slice(&row),
            Some(rot) => out.copy_from_slice(&rot.unrotate(&row)?),
        }
        Ok(())
    }

    /// Per-token group sums of `xr` (`[n, width]`): `[n, groups]`.
    fn group_sums(&self, xr: &[f32], n: usize) -> Vec<f32> {
        let gpr = self.groups_per_row();
        let mut out = Vec::with_capacity(n * gpr);
        for t in 0..n {
            let x = &xr[t * self.width..(t + 1) * self.width];
            out.extend(x.chunks(self.group).map(|g| g.iter().sum::<f32>()));
        }
        out
    }

    /// `y = W x` for `n` tokens (`x`: `[n, cols]`, `y`: `[n, rows]`). Shapes are checked by
    /// the caller ([`crate::Matrix::matmul`]).
    pub(crate) fn matmul(&self, exec: &Exec, x: &[f32], n: usize, y: &mut [f32]) -> NanoResult<()> {
        match &self.rot {
            Some(r) => {
                let xr = r.apply(exec, x, n)?;
                self.matmul_stored(exec, &xr, n, y)
            }
            None => self.matmul_stored(exec, x, n, y),
        }
    }

    /// `y = W' xr` with an input already in the stored basis (`xr`: `[n, width]`).
    pub(crate) fn matmul_stored(&self, exec: &Exec, xr: &[f32], n: usize, y: &mut [f32]) -> NanoResult<()> {
        if xr.len() != n * self.width || y.len() != n * self.rows {
            return Err(NanoError::InvalidInput(format!(
                "qa matmul {}×{} with x of {} and y of {} values for {n} tokens",
                self.rows,
                self.width,
                xr.len(),
                y.len()
            )));
        }
        if n == 0 || self.rows == 0 {
            return Ok(());
        }
        let xsum = self.group_sums(xr, n);
        let b = exec.backend();
        let threads = exec.threads();
        let chunk_rows = if threads == 1 || self.rows * self.width * n < PARALLEL_MIN_MACS {
            self.rows
        } else {
            self.rows.div_ceil(threads * 4).max(4)
        };
        if n == 1 {
            exec.par_chunks_mut(y, chunk_rows, |ci, out| self.rows_into(b, ci * chunk_rows, xr, 1, &xsum, out));
        } else {
            let mut tmp = vec![0f32; self.rows * n];
            exec.par_chunks_mut(&mut tmp, chunk_rows * n, |ci, out| {
                self.rows_into(b, ci * chunk_rows, xr, n, &xsum, out)
            });
            for (r, vals) in tmp.chunks_exact(n).enumerate() {
                for (t, &v) in vals.iter().enumerate() {
                    y[t * self.rows + r] = v;
                }
            }
        }
        Ok(())
    }

    /// Rows `r0 .. r0 + out.len()/n` into `out` laid out `[row][token]`.
    fn rows_into(&self, b: Backend, r0: usize, xr: &[f32], n: usize, xsum: &[f32], out: &mut [f32]) {
        let rows = out.len() / n;
        let (w, gpr) = (self.width, self.groups_per_row());
        let row_bytes = (self.row_stride() + 3 * gpr).max(1);
        let tile = (TILE_BYTES / row_bytes).clamp(1, rows.max(1));
        let xt = |t: usize| &xr[t * w..(t + 1) * w];
        let st = |t: usize| &xsum[t * gpr..(t + 1) * gpr];
        for tr0 in (0..rows).step_by(tile) {
            let tr1 = (tr0 + tile).min(rows);
            let mut t = 0;
            while t < n {
                let left = n - t;
                if left == 1 {
                    for lr in tr0..tr1 {
                        out[lr * n + t] = self.dot1(b, r0 + lr, xt(t), st(t));
                    }
                    t += 1;
                } else {
                    let idx = [t, t + 1, t + 2.min(left - 1), t + 3.min(left - 1)];
                    let (xs, ss) = (idx.map(xt), idx.map(st));
                    for lr in tr0..tr1 {
                        let v = self.dot4(b, r0 + lr, xs, ss);
                        for k in 0..left.min(4) {
                            out[lr * n + t + k] = v[k];
                        }
                    }
                    t += 4;
                }
            }
        }
    }

    fn kernel(&self, r: usize) -> Kernel<'_> {
        Kernel { codes: self.row_codes(r), bits: self.bits, group: self.group, width: self.width, layout: self.layout }
    }

    fn row_params(&self, r: usize) -> (&[u16], &[u8]) {
        let gpr = self.groups_per_row();
        (&self.scales[r * gpr..(r + 1) * gpr], &self.zeros[r * gpr..(r + 1) * gpr])
    }

    #[inline]
    pub(crate) fn dot1(&self, b: Backend, r: usize, x: &[f32], xsum: &[f32]) -> f32 {
        let (s, z) = self.row_params(r);
        let k = self.kernel(r);
        match b {
            Backend::Scalar => k.dot1_scalar(s, z, x, xsum),
            #[cfg(target_arch = "x86_64")]
            Backend::Avx2(t) => crate::qa_avx2::dot1(t, &k, s, z, x, xsum),
            #[cfg(target_arch = "aarch64")]
            Backend::Neon(t) => crate::qa_neon::dot1(t, &k, s, z, x, xsum),
        }
    }

    #[inline]
    pub(crate) fn dot4(&self, b: Backend, r: usize, xs: [&[f32]; 4], xsums: [&[f32]; 4]) -> [f32; 4] {
        let (s, z) = self.row_params(r);
        let k = self.kernel(r);
        match b {
            Backend::Scalar => [0, 1, 2, 3].map(|i| k.dot1_scalar(s, z, xs[i], xsums[i])),
            #[cfg(target_arch = "x86_64")]
            Backend::Avx2(t) => crate::qa_avx2::dot4(t, &k, s, z, xs, xsums),
            #[cfg(target_arch = "aarch64")]
            Backend::Neon(t) => crate::qa_neon::dot4(t, &k, s, z, xs, xsums),
        }
    }

    /// One row times a *logical* input (`x.len() == cols`): rotates and sums on the spot.
    /// Used by the generic per-row paths of [`crate::Matrix`]; batched products go through
    /// [`Self::matmul`].
    pub(crate) fn dot_logical(&self, b: Backend, r: usize, x: &[f32]) -> f32 {
        let xr = match &self.rot {
            Some(rot) => {
                let mut o = vec![0f32; rot.p()];
                rot.forward_with(b, &x[..self.cols], &mut o);
                o
            }
            None => x[..self.cols].to_vec(),
        };
        let sums = self.group_sums(&xr, 1);
        self.dot1(b, r, &xr, &sums)
    }
}

/// One row's codes and layout, as the kernels see it.
pub(crate) struct Kernel<'a> {
    /// Row codes + [`PAD`] readable bytes.
    pub codes: &'a [u8],
    pub bits: u8,
    pub group: usize,
    pub width: usize,
    pub layout: Layout,
}

/// Plane mask of the low word: `0x01` in the byte of every plane below `bits` (≤ 4).
#[inline]
pub(crate) fn lane_mask(planes: u8) -> u32 {
    match planes {
        0 => 0,
        1 => 0x0000_0001,
        2 => 0x0000_0101,
        3 => 0x0001_0101,
        _ => 0x0101_0101,
    }
}

/// The carry-free gather multiplier (see the module docs).
pub(crate) const GATHER: u32 = 0x0102_0408;

impl Kernel<'_> {
    /// Little-endian `u32` at byte `at` (callers keep `at + 4 ≤ codes.len()`).
    #[inline]
    pub(crate) fn word(&self, at: usize) -> u32 {
        u32::from_le_bytes([self.codes[at], self.codes[at + 1], self.codes[at + 2], self.codes[at + 3]])
    }

    /// The 8 codes of run `c`.
    #[inline]
    pub(crate) fn run_codes(&self, c: usize) -> [u32; 8] {
        let b = self.bits as usize;
        match self.layout {
            Layout::Sliced => {}
            Layout::Nibble => {
                let (blk, part) = (c / 4, c % 4);
                let base = blk * NIBBLE_BLOCK / 2 + (part % 2) * 8;
                return std::array::from_fn(|i| {
                    let byte = self.codes[base + i];
                    u32::from(if part < 2 { byte & 0x0f } else { byte >> 4 })
                });
            }
            Layout::Byte => return std::array::from_fn(|i| u32::from(self.codes[c * 8 + i])),
        }
        let lo = self.word(c * b);
        let mlo = lane_mask(self.bits.min(4));
        let mut out = [0u32; 8];
        for (i, o) in out.iter_mut().enumerate() {
            *o = ((lo >> i) & mlo).wrapping_mul(GATHER) >> 24;
        }
        if b > 4 {
            let hi = self.word(c * b + 4);
            let mhi = lane_mask(self.bits - 4);
            for (i, o) in out.iter_mut().enumerate() {
                *o |= (((hi >> i) & mhi).wrapping_mul(GATHER) >> 24) << 4;
            }
        }
        out
    }

    /// Scalar reference: `Σ_groups s · (Σ q x − z · Σ x)`.
    pub(crate) fn dot1_scalar(&self, scales: &[u16], zeros: &[u8], x: &[f32], xsum: &[f32]) -> f32 {
        let mut total = 0f32;
        for (gi, (&s, &z)) in scales.iter().zip(zeros).enumerate() {
            let (j0, j1) = (gi * self.group, ((gi + 1) * self.group).min(self.width));
            let mut acc = [0f32; 8];
            for c in j0 / QA_RUN..j1 / QA_RUN {
                let q = self.run_codes(c);
                for i in 0..8 {
                    acc[i] += q[i] as f32 * x[c * QA_RUN + i];
                }
            }
            let a = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
            total += half::f16::from_bits(s).to_f32() * (a - f32::from(z) * xsum[gi]);
        }
        total
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rotation::Rotation;
    use crate::testutil::Rng;
    use crate::{Isa, Matrix};

    fn backends() -> Vec<Backend> {
        [Isa::Scalar, Isa::Avx2, Isa::Neon].into_iter().filter_map(Backend::for_isa).collect()
    }

    struct Parts {
        codes: Vec<u8>,
        scales: Vec<u16>,
        zeros: Vec<u8>,
    }

    fn random_parts(rng: &mut Rng, rows: usize, width: usize, bits: u8, group: usize) -> Parts {
        let qmax = (1u64 << bits) - 1;
        let gpr = width.div_ceil(group);
        Parts {
            codes: (0..rows * width).map(|_| (rng.next_u64() % (qmax + 1)) as u8).collect(),
            scales: (0..rows * gpr).map(|_| half::f16::from_f32(rng.f32() * 0.02).to_bits()).collect(),
            zeros: (0..rows * gpr).map(|_| (rng.next_u64() % (qmax + 1)) as u8).collect(),
        }
    }

    /// `s · (q − z)` straight from the parts, f64.
    fn dense(p: &Parts, rows: usize, width: usize, group: usize) -> Vec<f64> {
        let gpr = width.div_ceil(group);
        (0..rows * width)
            .map(|i| {
                let (r, j) = (i / width, i % width);
                let gi = r * gpr + j / group;
                f64::from(half::f16::from_bits(p.scales[gi]).to_f32())
                    * (f64::from(p.codes[i]) - f64::from(p.zeros[gi]))
            })
            .collect()
    }

    #[test]
    fn bit_slicing_roundtrips_every_width() {
        let mut rng = Rng(3);
        // 40 = 2·16 + 8: a short last group (bit planes); 96 / 32: nibble blocks for 4 bits.
        for (bits, (rows, width, group)) in (2..=8u8).flat_map(|b| [(b, (3, 40, 16)), (b, (2, 96, 32))]) {
            let p = random_parts(&mut rng, rows, width, bits, group);
            let m = QaMatrix::from_codes(rows, width, bits, group, &p.codes, p.scales.clone(), p.zeros.clone(), None)
                .unwrap();
            for r in 0..rows {
                for j in 0..width {
                    assert_eq!(m.code(r, j), p.codes[r * width + j], "b{bits} ({r},{j})");
                }
                let k = m.kernel(r);
                for c in 0..width / 8 {
                    let q = k.run_codes(c);
                    for i in 0..8 {
                        assert_eq!(q[i] as u8, p.codes[r * width + c * 8 + i]);
                    }
                }
            }
            assert_eq!(m.codes.len(), rows * width / 8 * bits as usize + PAD, "exactly b bits per code");
            let d = dense(&p, rows, width, group);
            let mut row = vec![0f32; width];
            for r in 0..rows {
                m.row_to_f32(r, &mut row).unwrap();
                for (a, b) in row.iter().zip(&d[r * width..]) {
                    assert_eq!(f64::from(*a), (*b as f32) as f64);
                }
            }
        }
    }

    #[test]
    fn every_isa_bits_group_and_thread_count_matches_the_reference() {
        let mut rng = Rng(17);
        for bits in [2u8, 3, 4, 5, 6, 8] {
            for (rows, width, group) in [(1usize, 64usize, 64usize), (37, 192, 64), (21, 576, 128), (9, 136, 32)] {
                let p = random_parts(&mut rng, rows, width, bits, group);
                let m = Matrix::from_qa(
                    QaMatrix::from_codes(rows, width, bits, group, &p.codes, p.scales.clone(), p.zeros.clone(), None)
                        .unwrap(),
                );
                let w = dense(&p, rows, width, group);
                for n in [1usize, 2, 4, 5, 9] {
                    let x = rng.vec(n * width);
                    for b in backends() {
                        for threads in [1, 3] {
                            let exec = Exec::with_isa(threads, b.isa()).unwrap();
                            let mut y = vec![0f32; n * rows];
                            m.matmul(&exec, &x, n, &mut y).unwrap();
                            for t in 0..n {
                                for r in 0..rows {
                                    let want: f64 =
                                        (0..width).map(|j| w[r * width + j] * f64::from(x[t * width + j])).sum();
                                    let mag: f64 = (0..width)
                                        .map(|j| (w[r * width + j] * f64::from(x[t * width + j])).abs())
                                        .sum();
                                    let got = f64::from(y[t * rows + r]);
                                    // f32 accumulation of q·x and the z·Σx term: error relative to
                                    // the magnitude of the terms, times the code range.
                                    let tol = 1e-5 * (1u64 << bits) as f64 * (mag + 1e-3) + 1e-5;
                                    assert!(
                                        (got - want).abs() <= tol,
                                        "b{bits} {rows}x{width} g{group} n={n} {b:?} t={threads}: {got} vs {want}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn simd_kernels_match_scalar_closely() {
        let mut rng = Rng(23);
        for bits in 2..=8u8 {
            let (width, group) = (320, 128); // groups 128, 128, 64
            let p = random_parts(&mut rng, 1, width, bits, group);
            let m =
                QaMatrix::from_codes(1, width, bits, group, &p.codes, p.scales.clone(), p.zeros.clone(), None).unwrap();
            let xs: Vec<Vec<f32>> = (0..4).map(|_| rng.vec(width)).collect();
            let sums: Vec<Vec<f32>> = xs.iter().map(|x| m.group_sums(x, 1)).collect();
            let xr = [&xs[0][..], &xs[1], &xs[2], &xs[3]];
            let sr = [&sums[0][..], &sums[1], &sums[2], &sums[3]];
            let want = m.dot4(Backend::Scalar, 0, xr, sr);
            for b in backends() {
                let got4 = m.dot4(b, 0, xr, sr);
                let got1 = m.dot1(b, 0, xr[0], sr[0]);
                for (g, w) in got4.iter().zip(&want) {
                    assert!((g - w).abs() <= 1e-4 * w.abs().max(1.0), "b{bits} {b:?}: {g} vs {w}");
                }
                assert!((got1 - want[0]).abs() <= 1e-4 * want[0].abs().max(1.0));
            }
        }
    }

    #[test]
    fn rotated_matrix_multiplies_the_unrotated_weights() {
        // W' = stored codes (rotated basis); the logical W = W' R (rows). W x must equal W' (R x).
        let mut rng = Rng(31);
        for (n, pow2, m) in [(96usize, 32usize, 3usize), (100, 128, 1), (64, 64, 1)] {
            let rot = Arc::new(crate::rotation::tests::random_rotation(n, pow2, m, 5));
            let (rows, bits, group) = (13, 3u8, 32);
            let p = random_parts(&mut rng, rows, rot.p(), bits, group);
            let qa = QaMatrix::from_codes(rows, n, bits, group, &p.codes, p.scales.clone(), p.zeros.clone(), Some(rot))
                .unwrap();
            let mat = Matrix::from_qa(qa);
            assert_eq!((mat.rows(), mat.cols()), (rows, n));
            // Logical rows (Rᵀ applied) as an f32 matrix: the decoded path.
            let logical = mat.to_f32();
            let dense = Matrix::from_f32(rows, n, &logical, crate::Format::F32).unwrap();
            for tokens in [1usize, 3, 6] {
                let x = rng.vec(tokens * n);
                for b in backends() {
                    let exec = Exec::with_isa(2, b.isa()).unwrap();
                    let (mut y1, mut y2) = (vec![0f32; tokens * rows], vec![0f32; tokens * rows]);
                    mat.matmul(&exec, &x, tokens, &mut y1).unwrap();
                    dense.matmul(&exec, &x, tokens, &mut y2).unwrap();
                    for (a, c) in y1.iter().zip(&y2) {
                        assert!((a - c).abs() <= 1e-4 * c.abs().max(1.0), "n={n} {b:?}: {a} vs {c}");
                    }
                    // Pre-rotated input through the shared-rotation entry point.
                    let xr = mat.input_rotation().unwrap().apply(&exec, &x, tokens).unwrap();
                    let mut y3 = vec![0f32; tokens * rows];
                    mat.matmul_rotated(&exec, &xr, tokens, &mut y3).unwrap();
                    assert_eq!(y1, y3);
                    // Per-row logical dot (generic path) agrees too.
                    let d = mat.qa().unwrap().dot_logical(b, 0, &x[..n]);
                    assert!((d - y1[0]).abs() <= 1e-4 * y1[0].abs().max(1.0));
                }
            }
        }
    }

    #[test]
    fn bad_parts_are_refused() {
        let ok = |bits: u8, group: usize, codes: &[u8], s: usize, z: Vec<u8>| {
            QaMatrix::from_codes(1, 16, bits, group, codes, vec![0x3c00; s], z, None)
        };
        assert!(ok(3, 8, &[0; 16], 2, vec![0; 2]).is_ok());
        assert!(ok(1, 8, &[0; 16], 2, vec![0; 2]).is_err(), "1-bit");
        assert!(ok(9, 8, &[0; 16], 2, vec![0; 2]).is_err(), "9-bit");
        assert!(ok(3, 12, &[0; 16], 2, vec![0; 2]).is_err(), "group not a multiple of 8");
        assert!(ok(3, 8, &[8; 16], 2, vec![0; 2]).is_err(), "code out of range");
        assert!(ok(3, 8, &[0; 16], 2, vec![9; 2]).is_err(), "zero out of range");
        assert!(ok(3, 8, &[0; 15], 2, vec![0; 2]).is_err(), "short codes");
        assert!(ok(3, 8, &[0; 16], 1, vec![0; 1]).is_err(), "short scales");
        assert!(
            QaMatrix::from_codes(1, 16, 3, 8, &[0; 16], vec![0x7c00; 2], vec![0; 2], None).is_err(),
            "infinite scale"
        );
        assert!(QaMatrix::from_codes(1, 12, 3, 8, &[0; 12], vec![0; 2], vec![0; 2], None).is_err(), "width % 8");
        let rot = Arc::new(Rotation::from_parts(8, 8, 1, vec![1.0; 8], vec![]).unwrap());
        assert!(QaMatrix::from_codes(1, 16, 3, 8, &[0; 16], vec![0; 2], vec![0; 2], Some(rot)).is_err());
    }
}
