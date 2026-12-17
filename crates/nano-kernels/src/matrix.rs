//! Weight matrices in the runtime's internal layouts, and `Y = X Wᵀ`.
//!
//! A matrix is row-major `[rows, cols]` = `[out_features, in_features]` (HF `Linear`).
//!
//! ## Runtime-packed quantized layouts
//! These are the runtime's own in-memory formats, built at load time from f32 values; they
//! are not a file format (the `.jng` container stores codec outputs, see `nano-genome`).
//! Groups run along a row (the input dimension); `cols` must be a multiple of the group
//! size, and the group size a multiple of [`Q4_BLOCK`] = 32 (allowed: 32, 64, 128).
//!
//! - **int8, symmetric** ([`Format::Q8`]): per group one f16 scale `d = max|w| / 127`;
//!   codes `q = round(w / d)` in `[-127, 127]`, stored as `i8`, row-major; `w ≈ d · q`.
//!   Scales: `rows × cols/g` f16, row-major. 8 + 16/g bits per weight.
//! - **int4, asymmetric** ([`Format::Q4`]): per group an f16 scale `d = (max − min) / 15`
//!   and an f16 offset `m = min` (the "zero point" kept as a value, so no integer zero
//!   point is needed); codes `q = round((w − m) / d)` in `[0, 15]`; `w ≈ d · q + m`.
//!   Codes are packed per 32-column block into 16 bytes: byte `i` holds column `i` in its low
//!   nibble and column `i + 16` in its high nibble (both halves unpack with one mask/shift
//!   into column order, as in llama.cpp's Q4 blocks). 4 + 32/g bits per weight.
//!
//! The fused int4 kernel uses `Σ (d q + m) x = d Σ q x + m Σ x`, with `Σ x` per group
//! computed once per call and shared by every row.
//!
//! ## Vector-quantized matrices
//! [`Format::Vq`] holds the codes, codebooks and scales of a `nano-genome` VQ-family codec
//! as they are and multiplies through per-block lookup tables ([`crate::vq`]); such a matrix
//! is built only from the codec's parts ([`Matrix::from_vq_parts`]), never quantized here.

use crate::qa::QaMatrix;
use crate::rotation::Rotation;
use crate::vq::{VqBooks, VqData, VqFormat};
use crate::{Backend, Exec, bf16_bits_to_f32, f32_to_bf16_bits};
use nano_core::{NanoError, NanoResult};
use std::sync::Arc;

/// Columns per packed int4 block.
pub const Q4_BLOCK: usize = 32;

/// Target working set of the weight rows one tile re-uses across tokens (≈ L1 size).
const TILE_BYTES: usize = 32 * 1024;
/// Below this many multiply-adds a call runs on the calling thread.
const PARALLEL_MIN_MACS: usize = 64 * 1024;

/// Storage format of a weight matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Format {
    F32,
    Bf16,
    Q8 {
        group: usize,
    },
    Q4 {
        group: usize,
    },
    /// `qa` codes (see [`crate::qa`]): `bits` 2..=8, groups of `group` (a multiple of 8),
    /// `rot = Some(p)` when the codes are in a rotated basis stored `p` wide. Built only from
    /// codec parts ([`Matrix::from_qa`]), never by quantizing f32 values.
    Qa {
        bits: u8,
        group: usize,
        rot: Option<usize>,
    },
    /// Vector-quantized, executed natively through lookup tables ([`crate::vq`]).
    Vq(VqFormat),
}

impl Format {
    /// `f32`, `bf16`, `q8` / `q8g64`, `q4` / `q4g128` (default group 64 when omitted).
    pub fn parse(s: &str) -> NanoResult<Format> {
        let bad = || NanoError::InvalidInput(format!("weight format {s:?} (f32|bf16|q8[gN]|q4[gN], N=32|64|128)"));
        let group = |rest: &str| -> NanoResult<usize> {
            if rest.is_empty() {
                return Ok(64);
            }
            let g: usize = rest.strip_prefix('g').and_then(|g| g.parse().ok()).ok_or_else(bad)?;
            if matches!(g, 32 | 64 | 128) { Ok(g) } else { Err(bad()) }
        };
        match s {
            "f32" => Ok(Format::F32),
            "bf16" => Ok(Format::Bf16),
            _ if s.starts_with("q8") => Ok(Format::Q8 { group: group(&s[2..])? }),
            _ if s.starts_with("q4") => Ok(Format::Q4 { group: group(&s[2..])? }),
            _ => Err(bad()),
        }
    }

    pub fn name(self) -> String {
        match self {
            Format::F32 => "f32".into(),
            Format::Bf16 => "bf16".into(),
            Format::Q8 { group } => format!("q8g{group}"),
            Format::Q4 { group } => format!("q4g{group}"),
            Format::Qa { bits, group, rot } => format!("qa{bits}g{group}{}", if rot.is_some() { "-had" } else { "" }),
            Format::Vq(f) => f.name(),
        }
    }

    /// Check that a matrix with `cols` columns can use this format.
    pub fn check_cols(self, cols: usize) -> NanoResult<()> {
        match self {
            Format::F32 | Format::Bf16 => Ok(()),
            Format::Q8 { group } | Format::Q4 { group } => {
                if !matches!(group, 32 | 64 | 128) {
                    return Err(NanoError::InvalidInput(format!("group size {group} (32|64|128)")));
                }
                if cols == 0 || !cols.is_multiple_of(group) {
                    return Err(NanoError::Unsupported(format!(
                        "{}: {cols} input columns are not a multiple of the group size {group}",
                        self.name()
                    )));
                }
                Ok(())
            }
            Format::Qa { bits, group, rot } => crate::qa::check_layout(cols, rot.unwrap_or(cols), bits, group),
            Format::Vq(f) => f.check(cols),
        }
    }

    /// Exact storage bytes of a `rows × cols` matrix.
    pub fn bytes(self, rows: usize, cols: usize) -> usize {
        let n = rows * cols;
        match self {
            Format::F32 => 4 * n,
            Format::Bf16 => 2 * n,
            Format::Q8 { group } => n + 2 * (n / group),
            Format::Q4 { group } => n / 2 + 4 * (n / group),
            Format::Qa { bits, group, rot } => crate::qa::qa_bytes(rows, rot.unwrap_or(cols), bits, group),
            Format::Vq(f) => f.bytes(rows, cols),
        }
    }
}

#[derive(Debug, Clone)]
enum Data {
    F32(Vec<f32>),
    Bf16(Vec<u16>),
    Q8 { group: usize, qs: Vec<i8>, scales: Vec<u16> },
    Q4 { group: usize, qs: Vec<u8>, scales: Vec<u16>, mins: Vec<u16> },
    Qa(Box<QaMatrix>),
    Vq(Box<VqData>),
}

/// A weight matrix in one of the [`Format`]s.
#[derive(Debug, Clone)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    data: Data,
}

/// Builds a [`Matrix`] row block by row block, so a large tensor is never held as f32 whole.
#[derive(Debug)]
pub struct MatrixBuilder {
    rows: usize,
    cols: usize,
    filled: usize,
    data: Data,
}

impl MatrixBuilder {
    pub fn new(rows: usize, cols: usize, format: Format) -> NanoResult<Self> {
        format.check_cols(cols)?;
        let n =
            rows.checked_mul(cols).ok_or_else(|| NanoError::InvalidInput(format!("matrix {rows}×{cols} overflows")))?;
        let data = match format {
            Format::F32 => Data::F32(Vec::with_capacity(n)),
            Format::Bf16 => Data::Bf16(Vec::with_capacity(n)),
            Format::Q8 { group } => {
                Data::Q8 { group, qs: Vec::with_capacity(n), scales: Vec::with_capacity(n / group) }
            }
            Format::Q4 { group } => Data::Q4 {
                group,
                qs: Vec::with_capacity(n / 2),
                scales: Vec::with_capacity(n / group),
                mins: Vec::with_capacity(n / group),
            },
            Format::Qa { .. } => {
                return Err(NanoError::Unsupported(
                    "qa matrices are built from codec parts (Matrix::from_qa), not by quantizing".into(),
                ));
            }
            Format::Vq(f) => {
                return Err(NanoError::Unsupported(format!(
                    "{}: VQ matrices are built from codec parts (Matrix::from_vq_parts), not quantized from f32",
                    f.name()
                )));
            }
        };
        Ok(Self { rows, cols, filled: 0, data })
    }

    /// Append whole rows (`values.len()` must be a multiple of `cols`).
    pub fn push_rows(&mut self, values: &[f32]) -> NanoResult<()> {
        if self.cols == 0 || !values.len().is_multiple_of(self.cols) {
            return Err(NanoError::InvalidInput(format!(
                "{} values are not whole rows of {}",
                values.len(),
                self.cols
            )));
        }
        let new_rows = values.len() / self.cols;
        if self.filled + new_rows > self.rows {
            return Err(NanoError::InvalidInput(format!("more than {} rows pushed", self.rows)));
        }
        if let Some(bad) = values.iter().find(|v| !v.is_finite()) {
            return Err(NanoError::InvalidInput(format!("non-finite weight {bad}")));
        }
        match &mut self.data {
            Data::F32(d) => d.extend_from_slice(values),
            Data::Bf16(d) => d.extend(values.iter().map(|&v| f32_to_bf16_bits(v))),
            Data::Q8 { group, qs, scales } => {
                for chunk in values.chunks_exact(*group) {
                    quantize_q8_group(chunk, qs, scales)?;
                }
            }
            Data::Q4 { group, qs, scales, mins } => {
                for chunk in values.chunks_exact(*group) {
                    quantize_q4_group(chunk, qs, scales, mins)?;
                }
            }
            Data::Qa(_) => return Err(NanoError::Internal("qa matrices have no builder".into())),
            Data::Vq(_) => return Err(NanoError::Unsupported("VQ matrices cannot be built from f32 rows".into())),
        }
        self.filled += new_rows;
        Ok(())
    }

    pub fn finish(self) -> NanoResult<Matrix> {
        if self.filled != self.rows {
            return Err(NanoError::InvalidInput(format!("{} of {} rows pushed", self.filled, self.rows)));
        }
        Ok(Matrix { rows: self.rows, cols: self.cols, data: self.data })
    }
}

fn f16_bits(x: f32) -> NanoResult<u16> {
    let h = half::f16::from_f32(x);
    if h.is_finite() {
        Ok(h.to_bits())
    } else {
        Err(NanoError::Unsupported(format!("quantization scale {x} does not fit f16")))
    }
}

fn f16_value(bits: u16) -> f32 {
    half::f16::from_bits(bits).to_f32()
}

fn quantize_q8_group(w: &[f32], qs: &mut Vec<i8>, scales: &mut Vec<u16>) -> NanoResult<()> {
    let amax = w.iter().fold(0f32, |m, v| m.max(v.abs()));
    let d_bits = f16_bits(amax / 127.0)?;
    // Codes are computed against the *stored* (rounded) scale so decode matches encode.
    let d = f16_value(d_bits);
    let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
    qs.extend(w.iter().map(|&v| (v * inv).round().clamp(-127.0, 127.0) as i8));
    scales.push(d_bits);
    Ok(())
}

fn quantize_q4_group(w: &[f32], qs: &mut Vec<u8>, scales: &mut Vec<u16>, mins: &mut Vec<u16>) -> NanoResult<()> {
    let (lo, hi) = w.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
    let m_bits = f16_bits(lo)?;
    let m = f16_value(m_bits);
    let d_bits = f16_bits((hi - m).max(0.0) / 15.0)?;
    let d = f16_value(d_bits);
    let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
    let code = |v: f32| ((v - m) * inv).round().clamp(0.0, 15.0) as u8;
    let half_block = Q4_BLOCK / 2;
    for block in w.as_chunks::<Q4_BLOCK>().0 {
        for i in 0..half_block {
            qs.push(code(block[i]) | (code(block[i + half_block]) << 4));
        }
    }
    scales.push(d_bits);
    mins.push(m_bits);
    Ok(())
}

impl Matrix {
    /// Build an int8 matrix directly from codes and f16 scales (`w = d · q`), without
    /// re-quantizing: an encoder that already chose codes on this grid (e.g. the `.jng`
    /// `rtn` symmetric 8-bit codec) is repacked bit-exactly. `qs` is `rows × cols`
    /// row-major, `scales` is `rows × cols/group` row-major f16 bits; codes may use the
    /// whole i8 range (`-128` included — the kernels widen i8 to f32).
    pub fn from_q8_parts(rows: usize, cols: usize, group: usize, qs: Vec<i8>, scales: Vec<u16>) -> NanoResult<Matrix> {
        let format = Format::Q8 { group };
        format.check_cols(cols)?;
        let n =
            rows.checked_mul(cols).ok_or_else(|| NanoError::InvalidInput(format!("matrix {rows}×{cols} overflows")))?;
        if qs.len() != n || scales.len() != n / group {
            return Err(NanoError::InvalidInput(format!(
                "q8 parts: {} codes / {} scales for {rows}×{cols} g{group}",
                qs.len(),
                scales.len()
            )));
        }
        if let Some(bad) = scales.iter().find(|&&s| !half::f16::from_bits(s).is_finite()) {
            return Err(NanoError::InvalidInput(format!("q8 parts: non-finite scale bits {bad:#06x}")));
        }
        Ok(Matrix { rows, cols, data: Data::Q8 { group, qs, scales } })
    }

    /// Build an int4 matrix directly from codes `0..=15` (`rows × cols`, one per byte,
    /// row-major), f16 scales `d` and f16 offsets `m` (`w = d · q + m`, one pair per group),
    /// packing the codes into the kernel layout. Used for bit-exact repacking of `.jng`
    /// codecs whose grid is expressible this way (symmetric 4-bit `rtn`: `d = s`,
    /// `m = −8 s`, exact in f16).
    pub fn from_q4_parts(
        rows: usize,
        cols: usize,
        group: usize,
        codes: &[u8],
        scales: Vec<u16>,
        mins: Vec<u16>,
    ) -> NanoResult<Matrix> {
        let format = Format::Q4 { group };
        format.check_cols(cols)?;
        let n =
            rows.checked_mul(cols).ok_or_else(|| NanoError::InvalidInput(format!("matrix {rows}×{cols} overflows")))?;
        if codes.len() != n || scales.len() != n / group || mins.len() != n / group {
            return Err(NanoError::InvalidInput(format!(
                "q4 parts: {} codes / {} scales / {} mins for {rows}×{cols} g{group}",
                codes.len(),
                scales.len(),
                mins.len()
            )));
        }
        if let Some(&c) = codes.iter().find(|&&c| c > 15) {
            return Err(NanoError::InvalidInput(format!("q4 parts: code {c} > 15")));
        }
        if let Some(bad) = scales.iter().chain(&mins).find(|&&s| !half::f16::from_bits(s).is_finite()) {
            return Err(NanoError::InvalidInput(format!("q4 parts: non-finite f16 bits {bad:#06x}")));
        }
        let half_block = Q4_BLOCK / 2;
        let mut qs = Vec::with_capacity(n / 2);
        for block in codes.as_chunks::<Q4_BLOCK>().0 {
            for i in 0..half_block {
                qs.push(block[i] | (block[i + half_block] << 4));
            }
        }
        Ok(Matrix { rows, cols, data: Data::Q4 { group, qs, scales, mins } })
    }

    /// Wrap a [`QaMatrix`] (codec codes repacked without re-quantizing; see [`crate::qa`]).
    pub fn from_qa(q: QaMatrix) -> Matrix {
        Matrix { rows: q.rows(), cols: q.cols(), data: Data::Qa(Box::new(q)) }
    }

    /// The `qa` matrix inside, if this is one.
    pub fn qa(&self) -> Option<&QaMatrix> {
        match &self.data {
            Data::Qa(q) => Some(q),
            _ => None,
        }
    }

    /// Build a bf16 matrix from raw bf16 bit patterns (row-major), without conversion: the
    /// fast path for bf16 checkpoints. Non-finite values (exponent all ones) are refused.
    pub fn from_bf16_bits(rows: usize, cols: usize, bits: Vec<u16>) -> NanoResult<Matrix> {
        if rows.checked_mul(cols) != Some(bits.len()) {
            return Err(NanoError::InvalidInput(format!("{} bf16 values for a {rows}×{cols} matrix", bits.len())));
        }
        if bits.iter().any(|&b| b & 0x7f80 == 0x7f80) {
            return Err(NanoError::InvalidInput("non-finite bf16 weight".into()));
        }
        Ok(Matrix { rows, cols, data: Data::Bf16(bits) })
    }

    /// Build a vector-quantized matrix from a VQ-family codec's parts, bit-exactly:
    /// `books` (shared between matrices through the `Arc`), `scales` row-major
    /// `rows × groups` (empty for [`crate::VqScale::None`]) and `codes` row-major
    /// `rows × blocks × stages`, every code `< 2^bits` — the layout `nano-genome` unpacks.
    pub fn from_vq_parts(
        rows: usize,
        cols: usize,
        format: VqFormat,
        books: Arc<VqBooks>,
        scales: &[f32],
        codes: &[u32],
    ) -> NanoResult<Matrix> {
        let data = VqData::new(rows, cols, format, books, scales, codes)?;
        Ok(Matrix { rows, cols, data: Data::Vq(Box::new(data)) })
    }

    /// The codebooks of a VQ matrix (to share or account them), `None` for other formats.
    pub fn vq_books(&self) -> Option<&Arc<VqBooks>> {
        match &self.data {
            Data::Vq(v) => Some(v.books()),
            _ => None,
        }
    }

    /// The rotation this matrix expects its input to be multiplied by (`hadamard-rtn`
    /// codes): several matrices reading the same activation with an equal rotation can share
    /// one `R x` ([`Rotation::apply`]) through [`Self::matmul_rotated`].
    pub fn input_rotation(&self) -> Option<&Arc<Rotation>> {
        self.qa().and_then(QaMatrix::rotation)
    }

    /// `y = W x` given `xr = R x` (`[n, p]`) for a matrix with an [`Self::input_rotation`].
    pub fn matmul_rotated(&self, exec: &Exec, xr: &[f32], n: usize, y: &mut [f32]) -> NanoResult<()> {
        match self.qa() {
            Some(q) if q.rotation().is_some() => q.matmul_stored(exec, xr, n, y),
            _ => Err(NanoError::InvalidInput("matmul_rotated on a matrix without an input rotation".into())),
        }
    }

    /// Build from a full row-major f32 buffer.
    pub fn from_f32(rows: usize, cols: usize, values: &[f32], format: Format) -> NanoResult<Matrix> {
        if rows.checked_mul(cols) != Some(values.len()) {
            return Err(NanoError::InvalidInput(format!("{} values for a {rows}×{cols} matrix", values.len())));
        }
        let mut b = MatrixBuilder::new(rows, cols, format)?;
        b.push_rows(values)?;
        b.finish()
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn format(&self) -> Format {
        match &self.data {
            Data::F32(_) => Format::F32,
            Data::Bf16(_) => Format::Bf16,
            Data::Q8 { group, .. } => Format::Q8 { group: *group },
            Data::Q4 { group, .. } => Format::Q4 { group: *group },
            Data::Qa(q) => Format::Qa { bits: q.bits(), group: q.group(), rot: q.rotation().map(|r| r.p()) },
            Data::Vq(v) => Format::Vq(v.format()),
        }
    }

    /// Bytes held by the matrix data.
    pub fn bytes(&self) -> usize {
        self.format().bytes(self.rows, self.cols)
    }

    /// Dequantize row `r` into `out` (`out.len() == cols`).
    pub fn row_to_f32(&self, r: usize, out: &mut [f32]) -> NanoResult<()> {
        if r >= self.rows || out.len() != self.cols {
            return Err(NanoError::InvalidInput(format!(
                "row {r} / {} values of a {}×{}",
                out.len(),
                self.rows,
                self.cols
            )));
        }
        let c = self.cols;
        match &self.data {
            Data::F32(d) => out.copy_from_slice(&d[r * c..(r + 1) * c]),
            Data::Bf16(d) => out.iter_mut().zip(&d[r * c..(r + 1) * c]).for_each(|(o, &b)| *o = bf16_bits_to_f32(b)),
            Data::Q8 { group, qs, scales } => {
                let gpr = c / group;
                for (j, o) in out.iter_mut().enumerate() {
                    *o = f16_value(scales[r * gpr + j / group]) * f32::from(qs[r * c + j]);
                }
            }
            Data::Q4 { group, qs, scales, mins } => {
                let gpr = c / group;
                let row = &qs[r * c / 2..(r + 1) * c / 2];
                for (j, o) in out.iter_mut().enumerate() {
                    let gi = r * gpr + j / group;
                    *o = f16_value(scales[gi]) * f32::from(crate::scalar::q4_code(row, j)) + f16_value(mins[gi]);
                }
            }
            Data::Qa(q) => q.row_to_f32(r, out)?,
            Data::Vq(v) => v.row_to_f32(r, out),
        }
        Ok(())
    }

    /// The whole matrix as f32 (tests, diagnostics).
    pub fn to_f32(&self) -> Vec<f32> {
        let mut out = vec![0f32; self.rows * self.cols];
        for (r, row) in out.chunks_exact_mut(self.cols.max(1)).enumerate() {
            // Shapes are consistent by construction.
            let _ = self.row_to_f32(r, row);
        }
        out
    }

    /// `y[t, r] = Σ_j W[r, j] · x[t, j]` for `n` tokens: `x` is `[n, cols]`, `y` is `[n, rows]`.
    pub fn matmul(&self, exec: &Exec, x: &[f32], n: usize, y: &mut [f32]) -> NanoResult<()> {
        if x.len() != n * self.cols || y.len() != n * self.rows {
            return Err(NanoError::InvalidInput(format!(
                "matmul {}×{} with x of {} and y of {} values for {n} tokens",
                self.rows,
                self.cols,
                x.len(),
                y.len()
            )));
        }
        if n == 0 || self.rows == 0 {
            return Ok(());
        }
        if let Data::Qa(q) = &self.data {
            return q.matmul(exec, x, n, y);
        }
        if let Data::Vq(v) = &self.data {
            v.matmul(exec, x, n, y);
            return Ok(());
        }
        // Per-token group sums for the int4 offset term.
        let xsum = match &self.data {
            Data::Q4 { group, .. } => x.chunks_exact(*group).map(|g| g.iter().sum()).collect(),
            _ => Vec::new(),
        };
        let backend = exec.backend();
        let threads = exec.threads();
        let chunk_rows = if threads == 1 || self.rows * self.cols * n < PARALLEL_MIN_MACS {
            self.rows
        } else {
            self.rows.div_ceil(threads * 4).max(4)
        };
        if n == 1 {
            exec.par_chunks_mut(y, chunk_rows, |ci, out| self.rows_into(backend, ci * chunk_rows, x, 1, &xsum, out));
        } else {
            // Rows are computed into a [rows, n] buffer so each worker owns a contiguous
            // piece, then transposed into [n, rows].
            let mut tmp = vec![0f32; self.rows * n];
            exec.par_chunks_mut(&mut tmp, chunk_rows * n, |ci, out| {
                self.rows_into(backend, ci * chunk_rows, x, n, &xsum, out)
            });
            for (r, vals) in tmp.chunks_exact(n).enumerate() {
                for (t, &v) in vals.iter().enumerate() {
                    y[t * self.rows + r] = v;
                }
            }
        }
        Ok(())
    }

    /// `y = W x` for one token.
    pub fn matvec(&self, exec: &Exec, x: &[f32], y: &mut [f32]) -> NanoResult<()> {
        self.matmul(exec, x, 1, y)
    }

    /// Rows `r0 .. r0 + out.len()/n` into `out` laid out `[row][token]`.
    fn rows_into(&self, b: Backend, r0: usize, x: &[f32], n: usize, xsum: &[f32], out: &mut [f32]) {
        let rows = out.len() / n;
        let c = self.cols;
        let groups_per_row = match &self.data {
            Data::Q4 { group, .. } | Data::Q8 { group, .. } => c / group,
            _ => 0,
        };
        let row_bytes = self.format().bytes(1, c).max(1);
        let tile = (TILE_BYTES / row_bytes).clamp(1, rows.max(1));
        let xt = |t: usize| &x[t * c..(t + 1) * c];
        let st = |t: usize| if xsum.is_empty() { xsum } else { &xsum[t * groups_per_row..(t + 1) * groups_per_row] };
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
                    // 2–3 leftover tokens reuse the 4-token kernel with repeated inputs.
                    let idx = [t, t + 1, t + 2.min(left - 1), t + 3.min(left - 1)];
                    let xs = idx.map(xt);
                    let ss = idx.map(st);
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

    #[inline]
    fn dot1(&self, b: Backend, r: usize, x: &[f32], xsum: &[f32]) -> f32 {
        let c = self.cols;
        match &self.data {
            Data::F32(d) => b.dot1_f32(&d[r * c..(r + 1) * c], x),
            Data::Bf16(d) => b.dot1_bf16(&d[r * c..(r + 1) * c], x),
            Data::Q8 { group, qs, scales } => {
                let gpr = c / group;
                b.dot1_q8(&qs[r * c..(r + 1) * c], &scales[r * gpr..(r + 1) * gpr], *group, x)
            }
            Data::Q4 { group, qs, scales, mins } => {
                let gpr = c / group;
                let s = r * gpr..(r + 1) * gpr;
                b.dot1_q4(&qs[r * c / 2..(r + 1) * c / 2], &scales[s.clone()], &mins[s], *group, x, xsum)
            }
            Data::Qa(q) => q.dot_logical(b, r, x),
            Data::Vq(v) => v.row_dot(r, x),
        }
    }

    #[inline]
    fn dot4(&self, b: Backend, r: usize, xs: [&[f32]; 4], xsums: [&[f32]; 4]) -> [f32; 4] {
        let c = self.cols;
        match &self.data {
            Data::F32(d) => b.dot4_f32(&d[r * c..(r + 1) * c], xs),
            Data::Bf16(d) => b.dot4_bf16(&d[r * c..(r + 1) * c], xs),
            Data::Q8 { group, qs, scales } => {
                let gpr = c / group;
                b.dot4_q8(&qs[r * c..(r + 1) * c], &scales[r * gpr..(r + 1) * gpr], *group, xs)
            }
            Data::Q4 { group, qs, scales, mins } => {
                let gpr = c / group;
                let s = r * gpr..(r + 1) * gpr;
                b.dot4_q4(&qs[r * c / 2..(r + 1) * c / 2], &scales[s.clone()], &mins[s], *group, xs, xsums)
            }
            Data::Qa(q) => [0, 1, 2, 3].map(|i| q.dot_logical(b, r, xs[i])),
            Data::Vq(v) => xs.map(|x| v.row_dot(r, x)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Isa;
    use crate::testutil::Rng;

    const FORMATS: [Format; 8] = [
        Format::F32,
        Format::Bf16,
        Format::Q8 { group: 32 },
        Format::Q8 { group: 64 },
        Format::Q8 { group: 128 },
        Format::Q4 { group: 32 },
        Format::Q4 { group: 64 },
        Format::Q4 { group: 128 },
    ];

    /// Independent f64 reference over the dequantized matrix.
    fn reference(m: &Matrix, x: &[f32], n: usize) -> Vec<f64> {
        let w = m.to_f32();
        let mut y = vec![0f64; n * m.rows()];
        for t in 0..n {
            for r in 0..m.rows() {
                y[t * m.rows() + r] =
                    (0..m.cols()).map(|j| f64::from(w[r * m.cols() + j]) * f64::from(x[t * m.cols() + j])).sum();
            }
        }
        y
    }

    fn assert_close(got: &[f32], want: &[f64], cols: usize, what: &str) {
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            let tol = 2e-5 * (cols as f64).sqrt() * w.abs().max(1.0) + 1e-4;
            assert!((f64::from(*g) - w).abs() <= tol, "{what}: [{i}] {g} vs {w}");
        }
    }

    #[test]
    fn every_format_isa_and_thread_count_matches_the_reference() {
        let mut rng = Rng(7);
        let isas: Vec<Isa> = [Isa::Scalar, Isa::Avx2, Isa::Neon].into_iter().filter(|i| i.available()).collect();
        for (rows, cols) in [(1, 128), (37, 256), (130, 384), (64, 640)] {
            let w = rng.vec(rows * cols);
            for format in FORMATS {
                let m = Matrix::from_f32(rows, cols, &w, format).unwrap();
                for n in [1usize, 2, 3, 4, 5, 9] {
                    let x = rng.vec(n * cols);
                    let want = reference(&m, &x, n);
                    for &isa in &isas {
                        for threads in [1, 3] {
                            let exec = Exec::with_isa(threads, isa).unwrap();
                            let mut y = vec![0f32; n * rows];
                            m.matmul(&exec, &x, n, &mut y).unwrap();
                            assert_close(
                                &y,
                                &want,
                                cols,
                                &format!("{} {rows}x{cols} n={n} {isa:?} t={threads}", format.name()),
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn bf16_bits_match_the_converting_builder_and_refuse_bad_input() {
        let mut rng = Rng(11);
        let (rows, cols) = (5, 33);
        let w = rng.vec(rows * cols);
        let via_f32 = Matrix::from_f32(rows, cols, &w, Format::Bf16).unwrap();
        let bits: Vec<u16> = w.iter().map(|v| crate::f32_to_bf16_bits(*v)).collect();
        let direct = Matrix::from_bf16_bits(rows, cols, bits.clone()).unwrap();
        assert_eq!(direct.format(), Format::Bf16);
        assert_eq!(direct.to_f32(), via_f32.to_f32());
        assert!(Matrix::from_bf16_bits(rows, cols, bits[1..].to_vec()).is_err());
        let mut inf = bits;
        inf[7] = 0x7f80;
        assert!(Matrix::from_bf16_bits(rows, cols, inf).is_err());
    }

    #[test]
    fn f32_and_bf16_handle_ragged_columns() {
        let mut rng = Rng(3);
        let (rows, cols) = (19, 77);
        let w = rng.vec(rows * cols);
        for format in [Format::F32, Format::Bf16] {
            let m = Matrix::from_f32(rows, cols, &w, format).unwrap();
            for n in [1, 4, 6] {
                let x = rng.vec(n * cols);
                let want = reference(&m, &x, n);
                for isa in [Isa::Scalar, Isa::Avx2, Isa::Neon].into_iter().filter(|i| i.available()) {
                    let mut y = vec![0f32; n * rows];
                    m.matmul(&Exec::with_isa(2, isa).unwrap(), &x, n, &mut y).unwrap();
                    assert_close(&y, &want, cols, &format!("{format:?} {isa:?}"));
                }
            }
        }
    }

    #[test]
    fn quantization_error_is_within_half_a_step() {
        let mut rng = Rng(11);
        let cols = 256;
        let w: Vec<f32> = rng.vec(4 * cols).iter().map(|v| v * 0.05).collect();
        for format in
            [Format::Q8 { group: 32 }, Format::Q8 { group: 128 }, Format::Q4 { group: 32 }, Format::Q4 { group: 128 }]
        {
            let m = Matrix::from_f32(4, cols, &w, format).unwrap();
            let back = m.to_f32();
            let (g, levels) = match format {
                Format::Q8 { group } => (group, 254.0),
                Format::Q4 { group } => (group, 15.0),
                _ => unreachable!(),
            };
            for (gw, gb) in w.chunks(g).zip(back.chunks(g)) {
                let (lo, hi) = gw.iter().fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
                let range = if levels > 200.0 { 2.0 * lo.abs().max(hi.abs()) } else { hi - lo };
                // Half a quantization step plus f16 rounding of the scale / offset.
                let tol = 0.5 * range / levels * 1.01 + 1e-3 * range;
                for (a, b) in gw.iter().zip(gb) {
                    assert!((a - b).abs() <= tol, "{} {a} vs {b} tol {tol}", format.name());
                }
            }
            assert_eq!(m.bytes(), format.bytes(4, cols));
        }
    }

    #[test]
    fn int4_packing_follows_the_documented_layout() {
        // One row of 32 columns: value j has code j % 16 with min 0 and scale 1.
        let w: Vec<f32> = (0..32).map(|j| (j % 16) as f32).collect();
        let m = Matrix::from_f32(1, 32, &w, Format::Q4 { group: 32 }).unwrap();
        let Data::Q4 { qs, .. } = &m.data else { panic!() };
        for (i, &b) in qs.iter().enumerate() {
            assert_eq!(b & 0x0f, (i % 16) as u8);
            assert_eq!(b >> 4, ((i + 16) % 16) as u8);
        }
        assert_eq!(m.to_f32(), w);
    }

    #[test]
    fn parts_constructors_match_the_quantizing_builder() {
        let mut rng = Rng(21);
        let (rows, cols) = (5, 128);
        let w = rng.vec(rows * cols);
        for g in [32usize, 64, 128] {
            let m = Matrix::from_f32(rows, cols, &w, Format::Q4 { group: g }).unwrap();
            let Data::Q4 { qs, scales, mins, .. } = &m.data else { panic!() };
            let codes: Vec<u8> =
                (0..rows * cols).map(|i| crate::scalar::q4_code(&qs[(i / cols) * cols / 2..], i % cols)).collect();
            let back = Matrix::from_q4_parts(rows, cols, g, &codes, scales.clone(), mins.clone()).unwrap();
            assert_eq!(back.to_f32(), m.to_f32());
            let m8 = Matrix::from_f32(rows, cols, &w, Format::Q8 { group: g }).unwrap();
            let Data::Q8 { qs, scales, .. } = &m8.data else { panic!() };
            let back = Matrix::from_q8_parts(rows, cols, g, qs.clone(), scales.clone()).unwrap();
            assert_eq!(back.to_f32(), m8.to_f32());
        }
        // -128 is a valid i8 code and is widened correctly by every kernel.
        let qs = vec![-128i8; 64];
        let one = half::f16::from_f32(0.5).to_bits();
        let m = Matrix::from_q8_parts(1, 64, 32, qs, vec![one; 2]).unwrap();
        let x = vec![1.0f32; 64];
        for isa in [Isa::Scalar, Isa::Avx2, Isa::Neon].into_iter().filter(|i| i.available()) {
            let mut y = [0f32];
            m.matvec(&Exec::with_isa(1, isa).unwrap(), &x, &mut y).unwrap();
            assert_eq!(y[0], -64.0 * 64.0);
        }
        assert!(Matrix::from_q4_parts(1, 32, 32, &[16; 32], vec![one], vec![one]).is_err());
        assert!(Matrix::from_q4_parts(1, 32, 32, &[0; 31], vec![one], vec![one]).is_err());
        assert!(Matrix::from_q8_parts(1, 48, 32, vec![0; 48], vec![one]).is_err());
        let inf = half::f16::INFINITY.to_bits();
        assert!(Matrix::from_q8_parts(1, 32, 32, vec![0; 32], vec![inf]).is_err());
    }

    #[test]
    fn bad_shapes_and_values_are_errors() {
        assert!(Matrix::from_f32(2, 3, &[0.0; 5], Format::F32).is_err());
        assert!(matches!(
            Matrix::from_f32(1, 96, &[0.0; 96], Format::Q4 { group: 64 }),
            Err(NanoError::Unsupported(_))
        ));
        assert!(Matrix::from_f32(1, 32, &[f32::NAN; 32], Format::Bf16).is_err());
        let m = Matrix::from_f32(2, 32, &[1.0; 64], Format::Q8 { group: 32 }).unwrap();
        let exec = Exec::new(1).unwrap();
        assert!(m.matmul(&exec, &[0.0; 32], 2, &mut [0.0; 4]).is_err());
        assert_eq!(Format::parse("q4g128").unwrap(), Format::Q4 { group: 128 });
        assert_eq!(Format::parse("q8").unwrap(), Format::Q8 { group: 64 });
        assert!(Format::parse("q4g48").is_err());
    }

    #[test]
    fn simd_quantized_kernels_match_scalar_exactly_enough() {
        // Direct kernel comparison on random codes, independent of the quantizer.
        let mut rng = Rng(5);
        for b in [Isa::Avx2, Isa::Neon].into_iter().filter_map(crate::Backend::for_isa) {
            for g in [32usize, 64, 128] {
                let groups = 5;
                let n = g * groups;
                let qs8: Vec<i8> = (0..n).map(|_| (rng.next_u64() % 255) as i8).collect();
                let qs4: Vec<u8> = (0..n / 2).map(|_| rng.next_u64() as u8).collect();
                let scales: Vec<u16> = (0..groups).map(|_| half::f16::from_f32(rng.f32() * 0.01).to_bits()).collect();
                let mins: Vec<u16> = (0..groups).map(|_| half::f16::from_f32(rng.f32() * 0.1).to_bits()).collect();
                let xs: Vec<Vec<f32>> = (0..4).map(|_| rng.vec(n)).collect();
                let sums: Vec<Vec<f32>> = xs.iter().map(|x| x.chunks(g).map(|c| c.iter().sum()).collect()).collect();
                let xr = [&xs[0][..], &xs[1], &xs[2], &xs[3]];
                let sr = [&sums[0][..], &sums[1], &sums[2], &sums[3]];
                let tol = |v: f32| 1e-4 * v.abs().max(1.0);
                let s = crate::scalar::dot1_q8(&qs8, &scales, g, xr[0]);
                assert!((b.dot1_q8(&qs8, &scales, g, xr[0]) - s).abs() <= tol(s));
                for (a, c) in b.dot4_q8(&qs8, &scales, g, xr).iter().zip(crate::scalar::dot4_q8(&qs8, &scales, g, xr)) {
                    assert!((a - c).abs() <= tol(c), "q8 dot4 g={g}: {a} vs {c}");
                }
                let s = crate::scalar::dot1_q4(&qs4, &scales, &mins, g, xr[0], sr[0]);
                assert!((b.dot1_q4(&qs4, &scales, &mins, g, xr[0], sr[0]) - s).abs() <= tol(s));
                let got = b.dot4_q4(&qs4, &scales, &mins, g, xr, sr);
                for (a, c) in got.iter().zip(crate::scalar::dot4_q4(&qs4, &scales, &mins, g, xr, sr)) {
                    assert!((a - c).abs() <= tol(c), "q4 dot4 g={g}: {a} vs {c}");
                }
            }
        }
    }
}
