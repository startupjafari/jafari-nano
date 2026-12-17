//! # nano-kernels — Jafari Nano CPU Engine (ТЗ-3 §14)
//!
//! Dense linear-algebra kernels for the Jafari Neural Runtime: `y = W x` for one token
//! (matvec, the decode step) and `Y = X Wᵀ` for many tokens (matmul, prefill / evaluation),
//! where `W` is a row-major `[out, in]` weight matrix stored as
//!
//! - **f32**, **bf16** (converted to f32 on the fly in the kernel — bf16 is the upper half of
//!   an f32, so the conversion is a shift),
//! - **int8** symmetric, or **int4** asymmetric group-quantized with **fused dequantization**
//!   (the weights are never expanded to f32 in memory; layouts in [`matrix`]),
//! - **qa**: 2–8-bit codes with f16 scales and integer zero points in any group size that
//!   is a multiple of 8, bit-sliced at exactly the codec's bit width, optionally in a
//!   randomized-Hadamard-rotated input basis — the run-time form of the `.jng` `rtn` /
//!   GPTQ / `hadamard-rtn` codecs ([`qa`], [`rotation`]: the activation is rotated with a
//!   fast Walsh–Hadamard transform instead of rotating the weights back).
//!
//! Activations are always f32. Each format has a scalar reference kernel ([`scalar`]
//! internals), an AVX2+FMA+F16C path selected at run time with `is_x86_feature_detected!`,
//! and a NEON path on aarch64. Every SIMD kernel is tested against the scalar one on random
//! data. `unsafe` lives only in the SIMD modules (TD-046); the rest of the crate is safe.
//!
//! ## Threading
//! [`Exec`] owns a persistent rayon pool. A decode step of a 30-layer model issues ~200
//! matvecs per token, several of them only ~0.1 M multiply-adds: spawning OS threads per
//! call (`std::thread::scope`) costs tens of microseconds each, which is comparable to the
//! work itself; a pool wakes parked workers instead, and work stealing balances the uneven
//! row chunks of different matrices. With one thread no pool exists and everything runs
//! inline, so single-thread numbers carry no scheduling overhead.

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
mod avx2;
pub mod matrix;
#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
mod neon;
pub mod qa;
#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
mod qa_avx2;
#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
mod qa_neon;
pub mod rotation;
mod scalar;
pub mod vq;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[allow(unsafe_code)]
mod vq_simd;

pub use matrix::{Format, Matrix, MatrixBuilder, Q4_BLOCK};
pub use qa::QaMatrix;
pub use rotation::Rotation;
pub use vq::{VqBooks, VqFormat, VqScale};

use nano_core::{NanoError, NanoResult};
use rayon::prelude::*;

/// bf16 bits → f32 (exact: bf16 is the high half of an IEEE f32).
#[inline]
pub fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// f32 → bf16 bits, round to nearest even.
#[inline]
pub fn f32_to_bf16_bits(x: f32) -> u16 {
    half::bf16::from_f32(x).to_bits()
}

/// Instruction-set path of the kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Isa {
    /// Portable reference code.
    Scalar,
    /// x86-64 AVX2 + FMA + F16C.
    Avx2,
    /// aarch64 Advanced SIMD.
    Neon,
}

impl Isa {
    /// The fastest path the running CPU supports.
    pub fn best() -> Isa {
        Backend::detect_best().isa()
    }

    /// Whether this path can run on the current CPU.
    pub fn available(self) -> bool {
        Backend::for_isa(self).is_some()
    }

    pub fn name(self) -> &'static str {
        match self {
            Isa::Scalar => "scalar",
            Isa::Avx2 => "avx2",
            Isa::Neon => "neon",
        }
    }

    pub fn parse(s: &str) -> NanoResult<Isa> {
        match s {
            "scalar" => Ok(Isa::Scalar),
            "avx2" => Ok(Isa::Avx2),
            "neon" => Ok(Isa::Neon),
            "auto" => Ok(Isa::best()),
            other => Err(NanoError::InvalidInput(format!("unknown ISA {other:?} (scalar|avx2|neon|auto)"))),
        }
    }
}

/// A detected kernel path. The SIMD variants carry a token that can only be obtained after
/// a successful CPU feature check, which is what makes calling them sound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Backend {
    Scalar,
    #[cfg(target_arch = "x86_64")]
    Avx2(avx2::Avx2),
    #[cfg(target_arch = "aarch64")]
    Neon(neon::Neon),
}

impl Backend {
    fn detect_best() -> Backend {
        #[cfg(target_arch = "x86_64")]
        if let Some(t) = avx2::Avx2::detect() {
            return Backend::Avx2(t);
        }
        #[cfg(target_arch = "aarch64")]
        if let Some(t) = neon::Neon::detect() {
            return Backend::Neon(t);
        }
        Backend::Scalar
    }

    fn for_isa(isa: Isa) -> Option<Backend> {
        match isa {
            Isa::Scalar => Some(Backend::Scalar),
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => avx2::Avx2::detect().map(Backend::Avx2),
            #[cfg(target_arch = "aarch64")]
            Isa::Neon => neon::Neon::detect().map(Backend::Neon),
            #[allow(unreachable_patterns)]
            _ => None,
        }
    }

    fn isa(self) -> Isa {
        match self {
            Backend::Scalar => Isa::Scalar,
            #[cfg(target_arch = "x86_64")]
            Backend::Avx2(_) => Isa::Avx2,
            #[cfg(target_arch = "aarch64")]
            Backend::Neon(_) => Isa::Neon,
        }
    }

    #[inline]
    pub(crate) fn dot1_f32(self, w: &[f32], x: &[f32]) -> f32 {
        match self {
            Backend::Scalar => scalar::dot1_f32(w, x),
            #[cfg(target_arch = "x86_64")]
            Backend::Avx2(t) => t.dot1_f32(w, x),
            #[cfg(target_arch = "aarch64")]
            Backend::Neon(t) => t.dot1_f32(w, x),
        }
    }

    #[inline]
    pub(crate) fn dot4_f32(self, w: &[f32], xs: [&[f32]; 4]) -> [f32; 4] {
        match self {
            Backend::Scalar => scalar::dot4_f32(w, xs),
            #[cfg(target_arch = "x86_64")]
            Backend::Avx2(t) => t.dot4_f32(w, xs),
            #[cfg(target_arch = "aarch64")]
            Backend::Neon(t) => t.dot4_f32(w, xs),
        }
    }

    #[inline]
    pub(crate) fn dot1_bf16(self, w: &[u16], x: &[f32]) -> f32 {
        match self {
            Backend::Scalar => scalar::dot1_bf16(w, x),
            #[cfg(target_arch = "x86_64")]
            Backend::Avx2(t) => t.dot1_bf16(w, x),
            #[cfg(target_arch = "aarch64")]
            Backend::Neon(t) => t.dot1_bf16(w, x),
        }
    }

    #[inline]
    pub(crate) fn dot4_bf16(self, w: &[u16], xs: [&[f32]; 4]) -> [f32; 4] {
        match self {
            Backend::Scalar => scalar::dot4_bf16(w, xs),
            #[cfg(target_arch = "x86_64")]
            Backend::Avx2(t) => t.dot4_bf16(w, xs),
            #[cfg(target_arch = "aarch64")]
            Backend::Neon(t) => t.dot4_bf16(w, xs),
        }
    }

    #[inline]
    pub(crate) fn dot1_q8(self, qs: &[i8], scales: &[u16], g: usize, x: &[f32]) -> f32 {
        match self {
            Backend::Scalar => scalar::dot1_q8(qs, scales, g, x),
            #[cfg(target_arch = "x86_64")]
            Backend::Avx2(t) => t.dot1_q8(qs, scales, g, x),
            #[cfg(target_arch = "aarch64")]
            Backend::Neon(t) => t.dot1_q8(qs, scales, g, x),
        }
    }

    #[inline]
    pub(crate) fn dot4_q8(self, qs: &[i8], scales: &[u16], g: usize, xs: [&[f32]; 4]) -> [f32; 4] {
        match self {
            Backend::Scalar => scalar::dot4_q8(qs, scales, g, xs),
            #[cfg(target_arch = "x86_64")]
            Backend::Avx2(t) => t.dot4_q8(qs, scales, g, xs),
            #[cfg(target_arch = "aarch64")]
            Backend::Neon(t) => t.dot4_q8(qs, scales, g, xs),
        }
    }

    #[inline]
    pub(crate) fn dot1_q4(self, qs: &[u8], scales: &[u16], mins: &[u16], g: usize, x: &[f32], xsum: &[f32]) -> f32 {
        match self {
            Backend::Scalar => scalar::dot1_q4(qs, scales, mins, g, x, xsum),
            #[cfg(target_arch = "x86_64")]
            Backend::Avx2(t) => t.dot1_q4(qs, scales, mins, g, x, xsum),
            #[cfg(target_arch = "aarch64")]
            Backend::Neon(t) => t.dot1_q4(qs, scales, mins, g, x, xsum),
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dot4_q4(
        self,
        qs: &[u8],
        scales: &[u16],
        mins: &[u16],
        g: usize,
        xs: [&[f32]; 4],
        xsums: [&[f32]; 4],
    ) -> [f32; 4] {
        match self {
            Backend::Scalar => scalar::dot4_q4(qs, scales, mins, g, xs, xsums),
            #[cfg(target_arch = "x86_64")]
            Backend::Avx2(t) => t.dot4_q4(qs, scales, mins, g, xs, xsums),
            #[cfg(target_arch = "aarch64")]
            Backend::Neon(t) => t.dot4_q4(qs, scales, mins, g, xs, xsums),
        }
    }

    #[inline]
    pub(crate) fn dots_strided(self, q: &[f32], base: &[f32], stride: usize, out: &mut [f32]) {
        match self {
            Backend::Scalar => scalar::dots_strided(q, base, stride, out),
            #[cfg(target_arch = "x86_64")]
            Backend::Avx2(t) => t.dots_strided(q, base, stride, out),
            #[cfg(target_arch = "aarch64")]
            Backend::Neon(t) => t.dots_strided(q, base, stride, out),
        }
    }

    #[inline]
    pub(crate) fn axpys_strided(self, p: &[f32], base: &[f32], stride: usize, out: &mut [f32]) {
        match self {
            Backend::Scalar => scalar::axpys_strided(p, base, stride, out),
            #[cfg(target_arch = "x86_64")]
            Backend::Avx2(t) => t.axpys_strided(p, base, stride, out),
            #[cfg(target_arch = "aarch64")]
            Backend::Neon(t) => t.axpys_strided(p, base, stride, out),
        }
    }

    #[inline]
    pub(crate) fn axpy(self, a: f32, x: &[f32], y: &mut [f32]) {
        match self {
            Backend::Scalar => scalar::axpy(a, x, y),
            #[cfg(target_arch = "x86_64")]
            Backend::Avx2(t) => t.axpy(a, x, y),
            #[cfg(target_arch = "aarch64")]
            Backend::Neon(t) => t.axpy(a, x, y),
        }
    }
}

/// Default worker count: physical cores, not logical CPUs. The kernels are FMA-bound in
/// prefill and bandwidth-bound in decode; a hyper-thread sibling shares both with its core,
/// so it adds synchronization at every one of the ~200 join points per token without adding
/// throughput (measured on the dev machine: 2 cores × 2 threads, see docs/platform/nano-runtime.md).
pub fn default_threads() -> usize {
    let logical = std::thread::available_parallelism().map_or(1, |n| n.get());
    physical_cores().map_or(logical, |p| p.clamp(1, logical))
}

/// Distinct physical cores from Linux sysfs topology (`None` elsewhere or if unreadable).
pub fn physical_cores() -> Option<usize> {
    let dir = std::fs::read_dir("/sys/devices/system/cpu").ok()?;
    let mut cores = std::collections::BTreeSet::new();
    for e in dir.flatten() {
        let name = e.file_name();
        let name = name.to_string_lossy();
        if !name.strip_prefix("cpu").is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit())) {
            continue;
        }
        let topo = e.path().join("topology");
        let siblings = std::fs::read_to_string(topo.join("core_cpus_list"))
            .or_else(|_| std::fs::read_to_string(topo.join("thread_siblings_list")))
            .ok()?;
        cores.insert(siblings.trim().to_string());
    }
    (!cores.is_empty()).then_some(cores.len())
}

/// Panics unless `count` rows of `width` at `stride` fit in `base_len` (a caller bug).
pub(crate) fn check_strided(width: usize, base_len: usize, stride: usize, count: usize) {
    assert!(count == 0 || (count - 1) * stride + width <= base_len, "strided rows out of bounds");
}

/// Execution context: kernel path + worker threads.
#[derive(Debug)]
pub struct Exec {
    pool: Option<rayon::ThreadPool>,
    threads: usize,
    backend: Backend,
}

impl Exec {
    /// `threads` workers (0 = [`default_threads`]) with the best kernel path.
    pub fn new(threads: usize) -> NanoResult<Self> {
        Self::build(threads, Backend::detect_best())
    }

    /// Force a kernel path (benchmarks, tests). Fails if the CPU lacks it.
    pub fn with_isa(threads: usize, isa: Isa) -> NanoResult<Self> {
        let backend = Backend::for_isa(isa)
            .ok_or_else(|| NanoError::Unsupported(format!("{} kernels on this CPU", isa.name())))?;
        Self::build(threads, backend)
    }

    fn build(threads: usize, backend: Backend) -> NanoResult<Self> {
        let threads = if threads == 0 { default_threads() } else { threads };
        let pool = if threads > 1 {
            Some(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .thread_name(|i| format!("nano-kernels-{i}"))
                    .build()
                    .map_err(|e| NanoError::Internal(format!("thread pool: {e}")))?,
            )
        } else {
            None
        };
        Ok(Self { pool, threads, backend })
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    pub fn isa(&self) -> Isa {
        self.backend.isa()
    }

    pub(crate) fn backend(&self) -> Backend {
        self.backend
    }

    /// Run `f(chunk_index, chunk)` over `chunk`-sized pieces of `data`, in parallel when the
    /// context has more than one thread.
    pub fn par_chunks_mut<T: Send>(&self, data: &mut [T], chunk: usize, f: impl Fn(usize, &mut [T]) + Sync + Send) {
        let chunk = chunk.max(1);
        match &self.pool {
            Some(pool) if data.len() > chunk => {
                pool.install(|| data.par_chunks_mut(chunk).enumerate().for_each(|(i, c)| f(i, c)));
            }
            _ => data.chunks_mut(chunk).enumerate().for_each(|(i, c)| f(i, c)),
        }
    }

    /// `Σ a_i b_i` over `a.len()` elements (`b` may be longer).
    #[inline]
    pub fn dot(&self, a: &[f32], b: &[f32]) -> f32 {
        self.backend.dot1_f32(a, b)
    }

    /// `y += a · x` over `y.len()` elements.
    #[inline]
    pub fn axpy(&self, a: f32, x: &[f32], y: &mut [f32]) {
        self.backend.axpy(a, x, y);
    }

    /// Attention scores: `out[s] = q · base[s·stride .. s·stride + q.len()]`.
    /// Panics if the rows do not fit in `base`.
    #[inline]
    pub fn dots_strided(&self, q: &[f32], base: &[f32], stride: usize, out: &mut [f32]) {
        self.backend.dots_strided(q, base, stride, out);
    }

    /// Attention mix: `out += Σ_s p[s] · base[s·stride .. s·stride + out.len()]`.
    /// Panics if the rows do not fit in `base`.
    #[inline]
    pub fn axpys_strided(&self, p: &[f32], base: &[f32], stride: usize, out: &mut [f32]) {
        self.backend.axpys_strided(p, base, stride, out);
    }
}

#[cfg(test)]
pub(crate) mod testutil {
    /// Small deterministic generator (SplitMix64) so tests need no `rand` dependency.
    #[derive(Debug)]
    pub struct Rng(pub u64);

    impl Rng {
        pub fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        /// Uniform in [-1, 1).
        pub fn f32(&mut self) -> f32 {
            ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }

        pub fn vec(&mut self, n: usize) -> Vec<f32> {
            (0..n).map(|_| self.f32()).collect()
        }
    }

    pub fn close(a: f32, b: f32, scale: f32) -> bool {
        (a - b).abs() <= 1e-4 * scale.max(1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::testutil::{Rng, close};
    use super::*;

    fn simd_backends() -> Vec<Backend> {
        [Isa::Avx2, Isa::Neon].into_iter().filter_map(Backend::for_isa).collect()
    }

    #[test]
    fn simd_dot_and_axpy_match_scalar() {
        let mut rng = Rng(1);
        for b in simd_backends() {
            for n in [0usize, 1, 7, 8, 15, 16, 33, 64, 577, 1000] {
                let w = rng.vec(n);
                let xs: Vec<Vec<f32>> = (0..4).map(|_| rng.vec(n)).collect();
                let xr = [&xs[0][..], &xs[1], &xs[2], &xs[3]];
                let scale = n as f32;
                assert!(close(b.dot1_f32(&w, xr[0]), scalar::dot1_f32(&w, xr[0]), scale), "{b:?} f32 n={n}");
                let (s4, r4) = (b.dot4_f32(&w, xr), scalar::dot4_f32(&w, xr));
                assert!(s4.iter().zip(r4).all(|(a, c)| close(*a, c, scale)), "{b:?} dot4 f32 n={n}");
                let wb: Vec<u16> = w.iter().map(|&v| f32_to_bf16_bits(v)).collect();
                assert!(close(b.dot1_bf16(&wb, xr[0]), scalar::dot1_bf16(&wb, xr[0]), scale), "{b:?} bf16 n={n}");
                let (s4, r4) = (b.dot4_bf16(&wb, xr), scalar::dot4_bf16(&wb, xr));
                assert!(s4.iter().zip(r4).all(|(a, c)| close(*a, c, scale)), "{b:?} dot4 bf16 n={n}");
                let mut y1 = xs[1].clone();
                let mut y2 = xs[1].clone();
                b.axpy(0.37, &xs[2], &mut y1);
                scalar::axpy(0.37, &xs[2], &mut y2);
                assert!(y1.iter().zip(&y2).all(|(a, c)| close(*a, *c, 1.0)), "{b:?} axpy n={n}");
                // Strided attention helpers: 3 rows of width n/3 at stride n/3 + 1.
                let width = n / 4;
                let stride = width + 1;
                if n >= 8 {
                    let mut s1 = [0f32; 3];
                    let mut s2 = [0f32; 3];
                    b.dots_strided(&xs[0][..width], &w, stride, &mut s1);
                    scalar::dots_strided(&xs[0][..width], &w, stride, &mut s2);
                    assert!(s1.iter().zip(&s2).all(|(a, c)| close(*a, *c, scale)), "{b:?} dots_strided n={n}");
                    let mut o1 = xs[3][..width].to_vec();
                    let mut o2 = o1.clone();
                    b.axpys_strided(&xs[2][..3], &w, stride, &mut o1);
                    scalar::axpys_strided(&xs[2][..3], &w, stride, &mut o2);
                    assert!(o1.iter().zip(&o2).all(|(a, c)| close(*a, *c, 1.0)), "{b:?} axpys_strided n={n}");
                }
            }
        }
    }

    #[test]
    fn forced_isa_is_reported_and_unknown_isa_is_refused() {
        let e = Exec::with_isa(1, Isa::Scalar).unwrap();
        assert_eq!(e.isa(), Isa::Scalar);
        assert!(Isa::parse("sse9").is_err());
        #[cfg(target_arch = "x86_64")]
        assert!(Exec::with_isa(1, Isa::Neon).is_err());
    }

    #[test]
    fn default_threads_is_within_the_logical_cpus() {
        let logical = std::thread::available_parallelism().map_or(1, |n| n.get());
        assert!((1..=logical).contains(&default_threads()));
    }

    #[test]
    fn par_chunks_covers_everything_once() {
        for threads in [1, 3] {
            let e = Exec::new(threads).unwrap();
            let mut v = vec![0u32; 1001];
            e.par_chunks_mut(&mut v, 64, |i, c| c.iter_mut().enumerate().for_each(|(k, x)| *x = (i * 64 + k) as u32));
            assert!(v.iter().enumerate().all(|(i, &x)| x == i as u32));
        }
    }
}
