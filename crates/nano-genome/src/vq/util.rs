//! Small shared helpers: a seeded RNG, deterministic sampling, scoped-thread parallelism and
//! f16 rounding. No third-party crates: the RNG only has to be reproducible, not strong.

use nano_tensor::{f16_to_f32, f32_to_f16};

/// SplitMix64 — tiny, fast and fully determined by its seed (the codecs promise that the
/// same seed gives the same bytes on every machine).
#[derive(Debug, Clone)]
pub(crate) struct Rng(u64);

impl Rng {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed ^ 0x9e37_79b9_7f4a_7c15)
    }

    /// Derive an independent stream for a sub-task (stage, sub-space, tensor …).
    pub(crate) fn derive(seed: u64, a: u64, b: u64) -> Self {
        let mut r = Self::new(seed ^ a.wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ b.wrapping_mul(0x94d0_49bb_1331_11eb));
        r.next_u64();
        r
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)`.
    pub(crate) fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Uniform in `[0, n)`; `n > 0`.
    pub(crate) fn below(&mut self, n: usize) -> usize {
        // Multiply-shift: unbiased enough for sampling, and platform independent.
        ((u128::from(self.next_u64()) * n as u128) >> 64) as usize
    }
}

/// `min(n, cap)` distinct indices out of `0..n`, sorted (cache-friendly gathers).
pub(crate) fn sample_indices(n: usize, cap: usize, rng: &mut Rng) -> Vec<usize> {
    if n <= cap {
        return (0..n).collect();
    }
    // Partial Fisher–Yates over an index vector: O(n) memory, O(cap) swaps.
    let mut idx: Vec<usize> = (0..n).collect();
    for i in 0..cap {
        let j = i + rng.below(n - i);
        idx.swap(i, j);
    }
    idx.truncate(cap);
    idx.sort_unstable();
    idx
}

/// Worker threads for assignment loops. Capped: the encoders are memory-bound beyond that.
pub(crate) fn threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get()).clamp(1, 16)
}

/// Process `out` in parallel: `f(first_item, chunk)` gets disjoint chunks of whole items of
/// `stride` elements. Results are written per item, so they do not depend on the split —
/// the encoders stay deterministic regardless of the machine's core count.
pub(crate) fn par_items<T: Send>(out: &mut [T], stride: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    let items = out.len() / stride.max(1);
    let nt = threads().min(items.div_ceil(2048)).max(1);
    if nt <= 1 {
        f(0, out);
        return;
    }
    let per = items.div_ceil(nt);
    std::thread::scope(|s| {
        for (t, chunk) in out.chunks_mut(per * stride).enumerate() {
            let f = &f;
            s.spawn(move || f(t * per, chunk));
        }
    });
}

/// Round to the nearest f16 value (what the payload stores), back as f32.
pub(crate) fn round_f16(x: f32) -> f32 {
    f16_to_f32(f32_to_f16(x))
}

pub(crate) fn push_f16(buf: &mut Vec<u8>, xs: &[f32]) {
    buf.reserve(xs.len() * 2);
    for &x in xs {
        buf.extend_from_slice(&f32_to_f16(x).to_le_bytes());
    }
}

pub(crate) fn read_f16(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<2>().0.iter().map(|c| f16_to_f32(u16::from_le_bytes(*c))).collect()
}

/// Pack `k`-bit codes (`k ≤ 16`) little-endian, LSB first.
pub(crate) fn pack_codes(codes: &[u32], k: u32, out: &mut Vec<u8>) {
    let start = out.len();
    out.resize(start + (codes.len() * k as usize).div_ceil(8), 0);
    let dst = &mut out[start..];
    let (mut acc, mut nbits, mut pos) = (0u64, 0u32, 0usize);
    for &c in codes {
        acc |= u64::from(c) << nbits;
        nbits += k;
        while nbits >= 8 {
            dst[pos] = acc as u8;
            pos += 1;
            acc >>= 8;
            nbits -= 8;
        }
    }
    if nbits > 0 {
        dst[pos] = acc as u8;
    }
}

/// Inverse of [`pack_codes`]; the caller has checked `bytes.len()` against `count`.
pub(crate) fn unpack_codes(bytes: &[u8], k: u32, count: usize) -> Vec<u32> {
    let mask = (1u64 << k) - 1;
    let mut out = Vec::with_capacity(count);
    let (mut acc, mut nbits, mut pos) = (0u64, 0u32, 0usize);
    for _ in 0..count {
        while nbits < k {
            acc |= u64::from(bytes[pos]) << nbits;
            pos += 1;
            nbits += 8;
        }
        out.push((acc & mask) as u32);
        acc >>= k;
        nbits -= k;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_roundtrip_all_widths() {
        let mut rng = Rng::new(1);
        for k in 1..=16u32 {
            let codes: Vec<u32> = (0..37).map(|_| (rng.next_u64() & ((1 << k) - 1)) as u32).collect();
            let mut buf = vec![7u8];
            pack_codes(&codes, k, &mut buf);
            assert_eq!(buf.len(), 1 + (37 * k as usize).div_ceil(8));
            assert_eq!(unpack_codes(&buf[1..], k, 37), codes, "k={k}");
        }
    }

    #[test]
    fn sampling_is_seeded_and_distinct() {
        let a = sample_indices(1000, 100, &mut Rng::new(5));
        let b = sample_indices(1000, 100, &mut Rng::new(5));
        assert_eq!(a, b);
        assert!(a.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(sample_indices(10, 100, &mut Rng::new(5)).len(), 10);
    }
}
