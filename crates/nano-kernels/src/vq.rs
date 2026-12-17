//! Native execution of vector-quantized weights (the `vq` / `pq` / `rvq` / `aq` codecs of
//! `nano-genome`) through per-block lookup tables, without expanding the weights.
//!
//! ## What is computed
//! A VQ matrix `[rows, cols]` is cut into `d`-column blocks (`nb = ⌈cols / d⌉`). Element
//! `(r, b·d + j)` is `s(r, b) · Σ_m C[p(b)][m][i(r, b, m)][j]`: `M` codeword indices per
//! row and block (one per stage), codebooks per sub-space `p(b)`, and a scale per row, per
//! group of columns, or none. For one input vector `x`,
//!
//! `y_r = Σ_b s(r, b) Σ_m T[b, m][i(r, b, m)]`, with `T[b, m][c] = ⟨C[p(b)][m][c], x_b⟩`.
//!
//! The table `T[b, m]` (`2^k` floats) depends on the block and the input only, so it is
//! built **once per block** and shared by every row; a row then costs `nb · M` table
//! lookups and additions instead of `cols` multiply-adds.
//!
//! ## Layout (in memory, built from the codec's parts by [`VqData::new`])
//! - **Codes, block-major.** Plane `t = b·M + m` holds the index of every row for block `b`,
//!   stage `m`, so a block's lookups stream through contiguous memory. The low 8 bits of each
//!   index are one byte per row (`lo`); for `k > 8` the `h = k − 8` high bits of 8 rows are
//!   packed little-endian into `h` bytes (`hi`, row `8q + i` at bits `i·h … i·h + h − 1` of
//!   group `q`). Rows are padded to a multiple of 8 (padding codes are 0). Index storage is
//!   therefore exactly `max(k, 8)` bits per index — `k` bits for the menu's `k ≥ 8` codecs,
//!   the same as the file. `k ≤ 12` (`h ≤ 4`, so one 32-bit word holds 8 rows' high bits).
//! - **Codebooks, transposed** per (sub-space, stage): `[d][2^k]` f32, so a table is built
//!   with 8 codewords per SIMD step. A shared codebook is one [`VqBooks`] behind an `Arc`.
//! - **Scales** as f32, `rows` (row scale) or `groups × rows` (group-major).
//!
//! ## Kernel
//! The blocks are split between workers (not the rows): each worker builds the tables of its
//! blocks (`BLOCKS_PER_PASS` blocks at a time, so they stay in L1 next to the codebook) and
//! accumulates all rows into its own partial `y`; the partials are summed at the end. A
//! table is thus built exactly once per call and never leaves the core that built it.
//! The gather is `_mm256_i32gather_ps` on AVX2 and scalar lookups elsewhere. Indices are
//! masked with `2^k − 1` before every lookup, so a lookup cannot leave its table whatever
//! the stored codes are.
//!
//! Scalar, AVX2 and NEON produce **bit-identical** results for the same thread count: the
//! tables are built with separate multiply and add (no FMA) in the same order, and the
//! accumulation order per row is the same. Different thread counts split the block sum
//! differently (f32 rounding differs in the last bits).

use crate::{Backend, Exec};
use nano_core::{NanoError, NanoResult};
use std::sync::Arc;

/// Largest sub-vector dimension.
pub const VQ_MAX_DIM: usize = 16;
/// Largest index width executed natively (`h = k − 8 ≤ 4` high bits per index).
pub const VQ_MAX_BITS: u32 = 12;
/// Largest number of summed codewords per vector (RVQ/AQ stages).
pub const VQ_MAX_STAGES: usize = 8;

/// Blocks whose tables are built and consumed together (4 × 1024 floats = 16 KiB at `k = 10`).
const BLOCKS_PER_PASS: usize = 4;
/// Tokens of a multi-token call processed per pass (bounds the partial sums per worker).
const TOKENS_PER_PASS: usize = 8;
/// Below this many lookups + table products a call runs on the calling thread.
const PARALLEL_MIN_WORK: usize = 64 * 1024;
/// Slack bytes after the high-bit planes: the kernels read the high bits of 8 rows as one
/// unaligned `u32`, which may extend up to 3 bytes past the last group.
const HI_SLACK: usize = 4;

/// Scale applied after the codebook sum.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VqScale {
    /// Raw codewords.
    None,
    /// One scale per row.
    Row,
    /// One scale per `g` consecutive columns of a row (`g` must be a multiple of `d`).
    Group(u32),
}

/// Geometry of a VQ matrix (what [`crate::Format::Vq`] carries).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VqFormat {
    /// Sub-vector dimension `d`.
    pub dim: u8,
    /// Bits per index `k` (`2^k` codewords).
    pub bits: u8,
    /// Codewords summed per vector `M` (1 for `vq` / `pq`).
    pub stages: u8,
    /// Column sub-spaces with their own codebooks `P` (1 except for `pq`).
    pub subspaces: u16,
    pub scale: VqScale,
    /// The codebooks are shared with other matrices: [`VqFormat::bytes`] then leaves them
    /// out (they are counted once by whoever owns the shared set).
    pub shared_books: bool,
}

impl VqFormat {
    /// The `vq` codec as the pipeline writes it: one codebook, per-row scales.
    pub fn plain(dim: u8, bits: u8) -> Self {
        Self { dim, bits, stages: 1, subspaces: 1, scale: VqScale::Row, shared_books: false }
    }

    fn d(self) -> usize {
        usize::from(self.dim)
    }

    fn m(self) -> usize {
        usize::from(self.stages)
    }

    fn p(self) -> usize {
        usize::from(self.subspaces)
    }

    fn kc(self) -> usize {
        1usize << self.bits
    }

    /// High bits per index stored outside the low byte.
    fn hi_bits(self) -> usize {
        usize::from(self.bits).saturating_sub(8)
    }

    /// Blocks per row.
    pub fn blocks(self, cols: usize) -> usize {
        cols.div_ceil(self.d().max(1))
    }

    fn groups(self, cols: usize) -> usize {
        match self.scale {
            VqScale::None => 0,
            VqScale::Row => 1,
            VqScale::Group(g) => cols.div_ceil(g.max(1) as usize),
        }
    }

    /// `vq-d3-k9` (+ `-m2` for several stages, `-p4` for sub-spaces, the scale unless it is
    /// per row, `-shared`).
    pub fn name(self) -> String {
        let mut s = format!("vq-d{}-k{}", self.dim, self.bits);
        if self.stages != 1 {
            s.push_str(&format!("-m{}", self.stages));
        }
        if self.subspaces != 1 {
            s.push_str(&format!("-p{}", self.subspaces));
        }
        match self.scale {
            VqScale::Row => {}
            VqScale::None => s.push_str("-noscale"),
            VqScale::Group(g) => s.push_str(&format!("-g{g}")),
        }
        if self.shared_books {
            s.push_str("-shared");
        }
        s
    }

    /// Whether a matrix with `cols` inputs can be executed in this format.
    pub fn check(self, cols: usize) -> NanoResult<()> {
        let bad = |m: String| Err(NanoError::Unsupported(format!("{}: {m}", self.name())));
        if !(1..=VQ_MAX_DIM).contains(&self.d()) {
            return bad(format!("dimension not in 1..={VQ_MAX_DIM}"));
        }
        if !(1..=VQ_MAX_BITS).contains(&u32::from(self.bits)) {
            return bad(format!("index width not in 1..={VQ_MAX_BITS} bits"));
        }
        if !(1..=VQ_MAX_STAGES).contains(&self.m()) {
            return bad(format!("stages not in 1..={VQ_MAX_STAGES}"));
        }
        if cols == 0 {
            return bad("no input columns".into());
        }
        if self.p() == 0 || self.p() > self.blocks(cols) {
            return bad(format!("{} sub-spaces for {} blocks", self.subspaces, self.blocks(cols)));
        }
        if let VqScale::Group(g) = self.scale
            && (g == 0 || !(g as usize).is_multiple_of(self.d()))
        {
            return bad(format!("group {g} is not a multiple of the dimension {}", self.dim));
        }
        Ok(())
    }

    /// Bytes of the converted codebooks of this format (counted once for a shared set).
    pub fn book_bytes(self) -> usize {
        VqBooks::bytes_for(self)
    }

    /// Exact bytes of a `rows × cols` matrix in memory (see the module docs for the layout).
    pub fn bytes(self, rows: usize, cols: usize) -> usize {
        let rows_pad = rows.div_ceil(8) * 8;
        let planes = self.blocks(cols) * self.m();
        let h = self.hi_bits();
        let lo = planes * rows_pad;
        let hi = if h > 0 { planes * (rows_pad / 8) * h + HI_SLACK } else { 0 };
        let scales = 4 * self.groups(cols) * rows_pad;
        let books = if self.shared_books { 0 } else { VqBooks::bytes_for(self) };
        lo + hi + scales + books
    }
}

/// Codebooks of a VQ matrix, transposed for table building: per (sub-space, stage) a
/// `[d][2^k]` f32 array. Share one `Arc<VqBooks>` between matrices that use the same set.
#[derive(Debug)]
pub struct VqBooks {
    dim: usize,
    bits: u32,
    stages: usize,
    subspaces: usize,
    t: Vec<f32>,
}

impl VqBooks {
    /// From the codec's row-major layout `P × M × 2^k × d` (f32 values of the stored f16).
    pub fn from_row_major(
        dim: usize,
        bits: u32,
        stages: usize,
        subspaces: usize,
        books: &[f32],
    ) -> NanoResult<Arc<VqBooks>> {
        if !(1..=VQ_MAX_DIM).contains(&dim)
            || !(1..=VQ_MAX_BITS).contains(&bits)
            || !(1..=VQ_MAX_STAGES).contains(&stages)
            || subspaces == 0
        {
            return Err(NanoError::InvalidInput(format!(
                "vq books: d={dim} k={bits} m={stages} p={subspaces} out of range"
            )));
        }
        let kc = 1usize << bits;
        let len = subspaces
            .checked_mul(stages * kc * dim)
            .ok_or_else(|| NanoError::InvalidInput("vq books: size overflows".into()))?;
        if books.len() != len {
            return Err(NanoError::InvalidInput(format!("vq books: {} values, expected {len}", books.len())));
        }
        if books.iter().any(|v| !v.is_finite()) {
            return Err(NanoError::InvalidInput("vq books: non-finite codeword".into()));
        }
        let mut t = vec![0f32; len];
        for book in 0..subspaces * stages {
            let src = &books[book * kc * dim..(book + 1) * kc * dim];
            let dst = &mut t[book * kc * dim..(book + 1) * kc * dim];
            for c in 0..kc {
                for j in 0..dim {
                    dst[j * kc + c] = src[c * dim + j];
                }
            }
        }
        Ok(Arc::new(VqBooks { dim, bits, stages, subspaces, t }))
    }

    fn bytes_for(f: VqFormat) -> usize {
        4 * f.p() * f.m() * f.kc() * f.d()
    }

    /// Bytes held.
    pub fn bytes(&self) -> usize {
        4 * self.t.len()
    }

    fn kc(&self) -> usize {
        1usize << self.bits
    }

    /// The transposed codebook `[d][2^k]` of sub-space `sp`, stage `m`.
    fn plane(&self, sp: usize, m: usize) -> &[f32] {
        let n = self.kc() * self.dim;
        let at = (sp * self.stages + m) * n;
        &self.t[at..at + n]
    }
}

/// A VQ weight matrix in the runtime layout (see the module docs).
#[derive(Debug, Clone)]
pub(crate) struct VqData {
    fmt: VqFormat,
    rows: usize,
    cols: usize,
    nb: usize,
    rows_pad: usize,
    books: Arc<VqBooks>,
    /// `Row`: `rows_pad`; `Group`: `groups × rows_pad`; `None`: empty.
    scales: Vec<f32>,
    lo: Vec<u8>,
    hi: Vec<u8>,
}

/// One code plane prepared for the gather: its table and its codes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Plane<'a> {
    pub tab: &'a [f32],
    pub lo: &'a [u8],
    pub hi: &'a [u8],
}

impl VqData {
    /// Build from the codec's parts: `scales` row-major `rows × groups` (empty without
    /// scales), `codes` row-major `rows × nb × M` (the order `nano-genome` unpacks them in).
    pub(crate) fn new(
        rows: usize,
        cols: usize,
        fmt: VqFormat,
        books: Arc<VqBooks>,
        scales: &[f32],
        codes: &[u32],
    ) -> NanoResult<Self> {
        fmt.check(cols)?;
        let bad = |m: String| NanoError::InvalidInput(format!("{}: {m}", fmt.name()));
        if (books.dim, books.bits, books.stages, books.subspaces) != (fmt.d(), u32::from(fmt.bits), fmt.m(), fmt.p()) {
            return Err(bad(format!(
                "codebooks are d={} k={} m={} p={}",
                books.dim, books.bits, books.stages, books.subspaces
            )));
        }
        let (nb, m, ng, h) = (fmt.blocks(cols), fmt.m(), fmt.groups(cols), fmt.hi_bits());
        let n_codes = rows.checked_mul(nb * m).ok_or_else(|| bad("size overflows".into()))?;
        if codes.len() != n_codes {
            return Err(bad(format!("{} codes for {rows}×{cols}, expected {n_codes}", codes.len())));
        }
        if scales.len() != rows * ng {
            return Err(bad(format!("{} scales, expected {}", scales.len(), rows * ng)));
        }
        if scales.iter().any(|s| !s.is_finite()) {
            return Err(bad("non-finite scale".into()));
        }
        let kc = fmt.kc() as u32;
        if let Some(c) = codes.iter().find(|&&c| c >= kc) {
            return Err(bad(format!("code {c} ≥ {kc}")));
        }
        let rows_pad = rows.div_ceil(8) * 8;
        let planes = nb * m;
        let mut lo = vec![0u8; planes * rows_pad];
        let hstride = (rows_pad / 8) * h;
        let mut hi = if h > 0 { vec![0u8; planes * hstride + HI_SLACK] } else { Vec::new() };
        for r in 0..rows {
            let row = &codes[r * nb * m..(r + 1) * nb * m];
            for (t, &c) in row.iter().enumerate() {
                lo[t * rows_pad + r] = c as u8;
                if h > 0 {
                    let high = u64::from(c >> 8);
                    let base = t * hstride + (r / 8) * h;
                    let shift = (r % 8) * h;
                    let mut word = read_le(&hi[base..base + h]);
                    word |= high << shift;
                    hi[base..base + h].copy_from_slice(&word.to_le_bytes()[..h]);
                }
            }
        }
        let mut s = Vec::new();
        match fmt.scale {
            VqScale::None => {}
            VqScale::Row => {
                s = vec![1f32; rows_pad];
                s[..rows].copy_from_slice(scales);
            }
            VqScale::Group(_) => {
                s = vec![0f32; ng * rows_pad];
                for r in 0..rows {
                    for g in 0..ng {
                        s[g * rows_pad + r] = scales[r * ng + g];
                    }
                }
            }
        }
        Ok(Self { fmt, rows, cols, nb, rows_pad, books, scales: s, lo, hi })
    }

    pub(crate) fn format(&self) -> VqFormat {
        self.fmt
    }

    pub(crate) fn books(&self) -> &Arc<VqBooks> {
        &self.books
    }

    fn hstride(&self) -> usize {
        (self.rows_pad / 8) * self.fmt.hi_bits()
    }

    /// Index of plane `t`, row `r`.
    fn code(&self, t: usize, r: usize) -> usize {
        code_at(
            &self.lo[t * self.rows_pad..],
            &self.hi[(t * self.hstride()).min(self.hi.len())..],
            self.fmt.hi_bits(),
            r,
        )
    }

    /// Scale of row `r`, block `b`.
    fn scale_of(&self, r: usize, b: usize) -> f32 {
        match self.fmt.scale {
            VqScale::None => 1.0,
            VqScale::Row => self.scales[r],
            VqScale::Group(g) => self.scales[(b * self.fmt.d() / g as usize) * self.rows_pad + r],
        }
    }

    /// Row `r` expanded to f32, in the same operation order as the codec's decoder (sum the
    /// stages' codewords, then scale), so the values are bit-identical to it.
    pub(crate) fn row_to_f32(&self, r: usize, out: &mut [f32]) {
        let (d, m, kc) = (self.fmt.d(), self.fmt.m(), self.fmt.kc());
        let p = self.fmt.p();
        out.iter_mut().for_each(|v| *v = 0.0);
        for b in 0..self.nb {
            let sp = b * p / self.nb;
            let lo = b * d;
            let hi = (lo + d).min(self.cols);
            for mi in 0..m {
                let c = self.code(b * m + mi, r);
                let book = self.books.plane(sp, mi);
                for (j, o) in out[lo..hi].iter_mut().enumerate() {
                    *o += book[j * kc + c];
                }
            }
        }
        if self.fmt.scale != VqScale::None {
            for (col, o) in out.iter_mut().enumerate() {
                *o *= self.scale_of(r, col / d);
            }
        }
    }

    /// `Σ_j W[r, j] x[j]` for one row (slow path, used only outside the LUT kernel).
    pub(crate) fn row_dot(&self, r: usize, x: &[f32]) -> f32 {
        let mut row = vec![0f32; self.cols];
        self.row_to_f32(r, &mut row);
        row.iter().zip(x).map(|(a, b)| a * b).sum()
    }

    /// `y[t, r] = Σ_j W[r, j] x[t, j]`; shapes are checked by the caller
    /// (`x`: `n × cols`, `y`: `n × rows`).
    pub(crate) fn matmul(&self, exec: &Exec, x: &[f32], n: usize, y: &mut [f32]) {
        let (rows, rows_pad, nb) = (self.rows, self.rows_pad, self.nb);
        let work = rows_pad * nb * self.fmt.m() + self.cols * self.fmt.kc();
        let workers = if exec.threads() <= 1 || work < PARALLEL_MIN_WORK { 1 } else { exec.threads().min(nb) };
        let per = nb.div_ceil(workers);
        let workers = nb.div_ceil(per);
        let tt = n.min(TOKENS_PER_PASS);
        let stride = tt * rows_pad;
        let backend = exec.backend();
        let mut part = vec![0f32; workers * stride];
        for t0 in (0..n).step_by(TOKENS_PER_PASS) {
            let tn = (n - t0).min(TOKENS_PER_PASS);
            let xs = &x[t0 * self.cols..(t0 + tn) * self.cols];
            if t0 > 0 {
                part.iter_mut().for_each(|v| *v = 0.0);
            }
            exec.par_chunks_mut(&mut part, stride, |w, acc| {
                self.accumulate(backend, w * per..((w + 1) * per).min(nb), xs, tn, acc);
            });
            for t in 0..tn {
                let out = &mut y[(t0 + t) * rows..(t0 + t + 1) * rows];
                out.copy_from_slice(&part[t * rows_pad..t * rows_pad + rows]);
                for w in 1..workers {
                    let p = &part[w * stride + t * rows_pad..w * stride + t * rows_pad + rows];
                    out.iter_mut().zip(p).for_each(|(o, v)| *o += v);
                }
                if self.fmt.scale == VqScale::Row {
                    out.iter_mut().zip(&self.scales).for_each(|(o, s)| *o *= s);
                }
            }
        }
    }

    /// Accumulate blocks `blocks` of `tn` tokens (`xs`: `tn × cols`) into `acc`
    /// (`tn × rows_pad`, unscaled for row scales, group scales applied).
    fn accumulate(&self, b: Backend, blocks: std::ops::Range<usize>, xs: &[f32], tn: usize, acc: &mut [f32]) {
        let (d, m, kc, p) = (self.fmt.d(), self.fmt.m(), self.fmt.kc(), self.fmt.p());
        let (rows_pad, hstride, h) = (self.rows_pad, self.hstride(), self.fmt.hi_bits() as u32);
        let mut tabs = vec![0f32; BLOCKS_PER_PASS * m * kc];
        let mut xb = [0f32; VQ_MAX_DIM];
        let mut bs = blocks.start;
        while bs < blocks.end {
            let be = (bs + BLOCKS_PER_PASS).min(blocks.end);
            for t in 0..tn {
                let x = &xs[t * self.cols..(t + 1) * self.cols];
                for blk in bs..be {
                    let lo = blk * d;
                    let hi = (lo + d).min(self.cols);
                    xb[..d].iter_mut().for_each(|v| *v = 0.0);
                    xb[..hi - lo].copy_from_slice(&x[lo..hi]);
                    let sp = blk * p / self.nb;
                    for mi in 0..m {
                        let at = ((blk - bs) * m + mi) * kc;
                        build_table(b, self.books.plane(sp, mi), d, &xb[..d], &mut tabs[at..at + kc]);
                    }
                }
                let acc_t = &mut acc[t * rows_pad..(t + 1) * rows_pad];
                let plane = |blk: usize, mi: usize| {
                    let tp = blk * m + mi;
                    let at = ((blk - bs) * m + mi) * kc;
                    Plane {
                        tab: &tabs[at..at + kc],
                        lo: &self.lo[tp * rows_pad..(tp + 1) * rows_pad],
                        hi: if h > 0 { &self.hi[tp * hstride..] } else { &[] },
                    }
                };
                if let VqScale::Group(g) = self.fmt.scale {
                    for blk in bs..be {
                        let gi = blk * d / g as usize;
                        let s = &self.scales[gi * rows_pad..(gi + 1) * rows_pad];
                        for mi in 0..m {
                            gather_scaled(b, plane(blk, mi), h, s, acc_t);
                        }
                    }
                } else {
                    let mut ps = [plane(bs, 0); BLOCKS_PER_PASS];
                    let mut np = 0;
                    for blk in bs..be {
                        for mi in 0..m {
                            ps[np] = plane(blk, mi);
                            np += 1;
                            if np == BLOCKS_PER_PASS {
                                gather(b, &ps[..np], h, acc_t);
                                np = 0;
                            }
                        }
                    }
                    if np > 0 {
                        gather(b, &ps[..np], h, acc_t);
                    }
                }
            }
            bs = be;
        }
    }
}

/// Little-endian value of up to 8 bytes.
fn read_le(b: &[u8]) -> u64 {
    let mut w = [0u8; 8];
    w[..b.len()].copy_from_slice(b);
    u64::from_le_bytes(w)
}

/// Index of row `r` in a plane (`lo`: one byte per row; `hi`: `h`-bit groups of 8 rows).
#[inline]
pub(crate) fn code_at(lo: &[u8], hi: &[u8], h: usize, r: usize) -> usize {
    let mut c = usize::from(lo[r]);
    if h > 0 {
        let base = (r / 8) * h;
        let word = read_le(&hi[base..base + h]);
        c |= (((word >> ((r % 8) * h)) & ((1 << h) - 1)) as usize) << 8;
    }
    c
}

/// `tab[c] = Σ_j x[j] · book[j][c]` (separate multiply and add, `j` ascending).
#[inline]
fn build_table(b: Backend, book: &[f32], d: usize, x: &[f32], tab: &mut [f32]) {
    match b {
        #[cfg(target_arch = "x86_64")]
        Backend::Avx2(t) if tab.len() >= 8 => crate::vq_simd::build_table_avx2(t, book, d, x, tab),
        #[cfg(target_arch = "aarch64")]
        Backend::Neon(t) if tab.len() >= 4 => crate::vq_simd::build_table_neon(t, book, d, x, tab),
        _ => build_table_scalar(book, d, x, tab),
    }
}

pub(crate) fn build_table_scalar(book: &[f32], d: usize, x: &[f32], tab: &mut [f32]) {
    let kc = tab.len();
    for (c, o) in tab.iter_mut().enumerate() {
        let mut v = x[0] * book[c];
        for j in 1..d {
            v += x[j] * book[j * kc + c];
        }
        *o = v;
    }
}

/// `acc[r] += Σ_p planes[p].tab[code_p(r)]` (planes in order) for every padded row.
#[inline]
fn gather(b: Backend, planes: &[Plane<'_>], h: u32, acc: &mut [f32]) {
    match b {
        #[cfg(target_arch = "x86_64")]
        Backend::Avx2(t) => crate::vq_simd::gather_avx2(t, planes, h, acc),
        #[cfg(target_arch = "aarch64")]
        Backend::Neon(t) => crate::vq_simd::gather_neon(t, planes, h, acc),
        _ => gather_scalar(planes, h, acc),
    }
}

pub(crate) fn gather_scalar(planes: &[Plane<'_>], h: u32, acc: &mut [f32]) {
    let h = h as usize;
    for (r, a) in acc.iter_mut().enumerate() {
        let mut v = *a;
        for p in planes {
            v += p.tab[code_at(p.lo, p.hi, h, r) & (p.tab.len() - 1)];
        }
        *a = v;
    }
}

/// `acc[r] += s[r] · plane.tab[code(r)]` for every padded row.
#[inline]
fn gather_scaled(b: Backend, plane: Plane<'_>, h: u32, s: &[f32], acc: &mut [f32]) {
    match b {
        #[cfg(target_arch = "x86_64")]
        Backend::Avx2(t) => crate::vq_simd::gather_scaled_avx2(t, plane, h, s, acc),
        #[cfg(target_arch = "aarch64")]
        Backend::Neon(t) => crate::vq_simd::gather_scaled_neon(t, plane, h, s, acc),
        _ => gather_scaled_scalar(plane, h, s, acc),
    }
}

pub(crate) fn gather_scaled_scalar(p: Plane<'_>, h: u32, s: &[f32], acc: &mut [f32]) {
    for (r, a) in acc.iter_mut().enumerate() {
        *a += s[r] * p.tab[code_at(p.lo, p.hi, h as usize, r) & (p.tab.len() - 1)];
    }
}

#[cfg(test)]
mod tests;
