//! `entropy`: a static order-0 rANS coder for byte streams (alphabet ≤ 256).
//!
//! Used as an optional last stage on quantized indices (`rtn` with `ans`) and as the core
//! of the bit-exact `lossless-*` codecs (exponent streams of bf16/f16 weights).
//!
//! Why rANS: it codes within a fraction of a percent of the order-0 entropy (Huffman
//! loses up to 1 bit per symbol on skewed streams like bf16 exponents, whose most
//! frequent symbol has p ≈ 0.25–0.5), and decoding is one table lookup, one multiply and a
//! conditional byte read per symbol.
//!
//! Stream layout (all varints are LEB128, see [`crate::bitpack`]):
//! ```text
//! varint n                      number of symbols (0 → stream ends here)
//! u8     scale_bits             frequencies sum to 2^scale_bits (1..=15)
//! varint k                      distinct symbols (1..=256)
//! k × (u8 symbol, varint freq)  ascending symbols; freq omitted when k == 1
//! varint chunk                  symbols per chunk (independent rANS states)
//! ceil(n/chunk) × varint len    byte length of each chunk
//! chunk bytes…
//! ```
//! Each chunk is an independent 32-bit rANS state with byte-wise renormalization
//! (Giesen's `rans_byte` construction, L = 2^23). The encoder starts every chunk from
//! state L and the decoder checks that it ends there with every byte consumed, so
//! corruption is detected rather than silently decoded. Chunks are coded on several
//! threads; the chunk size does not change the output of a given input.

use crate::bitpack::{get_len, get_varint, put_varint};
use nano_core::{NanoError, NanoResult};

/// Lower bound of the normalized rANS state.
const RANS_L: u64 = 1 << 23;
/// Default probability resolution: frequencies sum to 2^15.
pub const SCALE_BITS: u32 = 15;
/// Symbols per independent chunk.
pub const CHUNK: usize = 1 << 20;

/// Order-0 Shannon entropy of `symbols`, in bits per symbol.
pub fn entropy_bits(symbols: &[u8]) -> f64 {
    let counts = histogram(symbols);
    let n = symbols.len() as f64;
    if symbols.is_empty() {
        return 0.0;
    }
    counts
        .iter()
        .filter(|&&c| c > 0)
        .map(|&c| {
            let p = c as f64 / n;
            -p * p.log2()
        })
        .sum()
}

fn histogram(symbols: &[u8]) -> [u64; 256] {
    let mut c = [0u64; 256];
    for &s in symbols {
        c[s as usize] += 1;
    }
    c
}

/// Quantized frequency table.
#[derive(Debug, Clone)]
struct Table {
    scale_bits: u32,
    freq: [u32; 256],
    start: [u32; 256],
}

impl Table {
    /// Normalize counts so that they sum to `2^scale_bits` and every present symbol keeps
    /// a frequency ≥ 1 (otherwise it could not be coded).
    fn from_counts(counts: &[u64; 256], scale_bits: u32) -> Self {
        let total: u64 = counts.iter().sum();
        let m = 1u64 << scale_bits;
        let mut freq = [0u32; 256];
        for (f, &c) in freq.iter_mut().zip(counts) {
            if c > 0 {
                *f = ((c as u128 * m as u128 + total as u128 / 2) / total as u128).max(1) as u32;
            }
        }
        // Fix the rounding drift, taking from / giving to the largest symbols first
        // (their relative error, hence the cost, is the smallest).
        let mut sum: i64 = freq.iter().map(|&f| i64::from(f)).sum();
        let target = m as i64;
        while sum != target {
            let mut order: Vec<usize> = (0..256).filter(|&s| freq[s] > 0).collect();
            order.sort_by_key(|&s| std::cmp::Reverse(freq[s]));
            for &s in &order {
                if sum == target {
                    break;
                }
                if sum > target {
                    let room = i64::from(freq[s]) - 1;
                    let take = room.min(sum - target).min(i64::from(freq[s]) / 2 + 1);
                    freq[s] -= take as u32;
                    sum -= take;
                } else {
                    let give = (target - sum).min(i64::from(freq[s]));
                    freq[s] += give as u32;
                    sum += give;
                }
            }
        }
        Self::with_freqs(scale_bits, freq)
    }

    fn with_freqs(scale_bits: u32, freq: [u32; 256]) -> Self {
        let mut start = [0u32; 256];
        let mut acc = 0u32;
        for s in 0..256 {
            start[s] = acc;
            acc += freq[s];
        }
        Self { scale_bits, freq, start }
    }

    fn write(&self, out: &mut Vec<u8>) {
        out.push(self.scale_bits as u8);
        let present: Vec<usize> = (0..256).filter(|&s| self.freq[s] > 0).collect();
        put_varint(out, present.len() as u64);
        for &s in &present {
            out.push(s as u8);
            if present.len() > 1 {
                put_varint(out, u64::from(self.freq[s]));
            }
        }
    }

    fn read(buf: &[u8], pos: &mut usize) -> NanoResult<Self> {
        let scale_bits = u32::from(*buf.get(*pos).ok_or_else(|| bad("table: unexpected end"))?);
        *pos += 1;
        if !(1..=SCALE_BITS).contains(&scale_bits) {
            return Err(bad("table: scale bits out of range"));
        }
        let m = 1u64 << scale_bits;
        let k = get_len(buf, pos, 256)?;
        if k == 0 {
            return Err(bad("table: no symbols"));
        }
        let mut freq = [0u32; 256];
        let mut prev: Option<u8> = None;
        let mut sum = 0u64;
        for _ in 0..k {
            let s = *buf.get(*pos).ok_or_else(|| bad("table: unexpected end"))?;
            *pos += 1;
            if prev.is_some_and(|p| s <= p) {
                return Err(bad("table: symbols not ascending"));
            }
            prev = Some(s);
            let f = if k == 1 { m } else { get_varint(buf, pos)? };
            if f == 0 || f > m {
                return Err(bad("table: frequency out of range"));
            }
            freq[s as usize] = f as u32;
            sum += f;
        }
        if sum != m {
            return Err(bad("table: frequencies do not sum to the scale"));
        }
        Ok(Self::with_freqs(scale_bits, freq))
    }
}

fn bad(msg: &str) -> NanoError {
    NanoError::Integrity(format!("rANS {msg}"))
}

fn encode_chunk(symbols: &[u8], t: &Table) -> Vec<u8> {
    let mut out = Vec::with_capacity(symbols.len() / 2 + 8);
    // All quantities fit u32: x < 2^32 always, and x_max ≤ 2^(31) for scale_bits ≤ 15.
    let mut x = RANS_L as u32;
    let sb = t.scale_bits;
    let base = ((RANS_L >> sb) << 8) as u32;
    for &s in symbols.iter().rev() {
        let f = t.freq[s as usize];
        let x_max = base * f;
        while x >= x_max {
            out.push(x as u8);
            x >>= 8;
        }
        x = ((x / f) << sb) + (x % f) + t.start[s as usize];
    }
    out.extend_from_slice(&x.to_be_bytes());
    out.reverse();
    out
}

/// Decoder table entry for one slot of the `2^scale_bits` range.
#[derive(Debug, Clone, Copy, Default)]
struct Slot {
    /// Symbol frequency (≤ 2^15, fits u16).
    freq: u16,
    /// `slot − start(symbol)`.
    bias: u16,
    sym: u8,
}

fn decode_chunk(bytes: &[u8], t: &Table, slots: &[Slot], out: &mut [u8]) -> NanoResult<()> {
    let Some((state, rest)) = bytes.split_first_chunk::<4>() else {
        return Err(bad("chunk shorter than its state"));
    };
    let mut x = u32::from_le_bytes(*state);
    let mut it = rest.iter();
    let sb = t.scale_bits;
    let mask = (1u32 << sb) - 1;
    for o in out.iter_mut() {
        let e = slots[(x & mask) as usize];
        *o = e.sym;
        // freq·(x >> sb) + bias < freq·((x >> sb) + 1) ≤ 2^sb · 2^(32−sb): no overflow even
        // for a corrupt state; wrapping ops only make that explicit.
        x = u32::from(e.freq).wrapping_mul(x >> sb).wrapping_add(u32::from(e.bias));
        while x < RANS_L as u32 {
            let b = *it.next().ok_or_else(|| bad("chunk ended early"))?;
            x = (x << 8) | u32::from(b);
        }
    }
    if u64::from(x) != RANS_L || it.next().is_some() {
        return Err(bad("chunk does not end in the initial state"));
    }
    Ok(())
}

fn threads_for(chunks: usize) -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get()).clamp(1, 4).min(chunks.max(1))
}

/// Encode a byte stream (self-describing; see the module docs for the layout).
pub fn encode(symbols: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    put_varint(&mut out, symbols.len() as u64);
    if symbols.is_empty() {
        return out;
    }
    let table = Table::from_counts(&histogram(symbols), SCALE_BITS);
    table.write(&mut out);
    put_varint(&mut out, CHUNK as u64);
    let chunks: Vec<&[u8]> = symbols.chunks(CHUNK).collect();
    let threads = threads_for(chunks.len());
    let per = chunks.len().div_ceil(threads);
    let coded: Vec<Vec<u8>> = std::thread::scope(|sc| {
        let handles: Vec<_> = chunks
            .chunks(per)
            .map(|group| sc.spawn(|| group.iter().map(|c| encode_chunk(c, &table)).collect::<Vec<_>>()))
            .collect();
        handles.into_iter().flat_map(|h| h.join().expect("rANS encoder thread panicked")).collect()
    });
    for c in &coded {
        put_varint(&mut out, c.len() as u64);
    }
    for c in &coded {
        out.extend_from_slice(c);
    }
    out
}

/// Decode a stream produced by [`encode`]. `max_symbols` bounds the allocation (a stream
/// of one repeated symbol costs no bits per symbol, so the byte length cannot bound it).
pub fn decode(buf: &[u8], max_symbols: usize) -> NanoResult<Vec<u8>> {
    let mut pos = 0;
    let n = get_len(buf, &mut pos, max_symbols)?;
    if n == 0 {
        return if pos == buf.len() { Ok(Vec::new()) } else { Err(bad("trailing bytes after an empty stream")) };
    }
    let table = Table::read(buf, &mut pos)?;
    let chunk = get_len(buf, &mut pos, usize::MAX)?;
    if chunk == 0 {
        return Err(bad("zero chunk size"));
    }
    let nchunks = n.div_ceil(chunk);
    let mut lens = Vec::with_capacity(nchunks.min(buf.len()));
    let mut total = 0usize;
    for _ in 0..nchunks {
        let l = get_len(buf, &mut pos, buf.len())?;
        total = total.checked_add(l).ok_or_else(|| bad("chunk lengths overflow"))?;
        lens.push(l);
    }
    if pos.checked_add(total) != Some(buf.len()) {
        return Err(bad("chunk lengths do not match the stream size"));
    }
    let mut lut = vec![Slot::default(); 1 << table.scale_bits];
    for s in 0..256 {
        let (a, f) = (table.start[s] as usize, table.freq[s] as usize);
        for (k, e) in lut[a..a + f].iter_mut().enumerate() {
            *e = Slot { freq: f as u16, bias: k as u16, sym: s as u8 };
        }
    }
    let mut out = vec![0u8; n];
    let mut jobs = Vec::with_capacity(nchunks);
    let mut rest: &mut [u8] = &mut out;
    for (i, &l) in lens.iter().enumerate() {
        let take = chunk.min(rest.len());
        let (head, tail) = std::mem::take(&mut rest).split_at_mut(take);
        rest = tail;
        jobs.push((&buf[pos..pos + l], head));
        pos += l;
        debug_assert!(i < nchunks);
    }
    let threads = threads_for(jobs.len());
    let per = jobs.len().div_ceil(threads);
    let (table, lut) = (&table, &lut);
    std::thread::scope(|sc| {
        let handles: Vec<_> = jobs
            .chunks_mut(per)
            .map(|group| {
                sc.spawn(move || {
                    for (bytes, dst) in group.iter_mut() {
                        decode_chunk(bytes, table, lut, dst)?;
                    }
                    Ok::<(), NanoError>(())
                })
            })
            .collect();
        handles.into_iter().try_for_each(|h| h.join().expect("rANS decoder thread panicked"))
    })?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rng(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    fn roundtrip(data: &[u8]) -> Vec<u8> {
        let enc = encode(data);
        let dec = decode(&enc, data.len()).unwrap();
        assert_eq!(dec, data);
        enc
    }

    #[test]
    fn empty_single_and_uniform() {
        assert_eq!(roundtrip(&[]).len(), 1);
        // One repeated symbol: the stream is header + a 4-byte final state.
        let enc = roundtrip(&[42u8; 10_000]);
        assert!(enc.len() < 16, "{} bytes", enc.len());
        roundtrip(&[0]);
        roundtrip(&[255]);
        // Uniform bytes cannot be compressed: stay within ~1 % of 8 bits.
        let mut s = 1u64;
        let data: Vec<u8> = (0..200_000).map(|_| rng(&mut s) as u8).collect();
        let enc = roundtrip(&data);
        assert!((enc.len() as f64) < data.len() as f64 * 1.01 + 600.0);
        // Every byte value once.
        roundtrip(&(0..=255u8).collect::<Vec<_>>());
    }

    #[test]
    fn skewed_stream_is_near_entropy_and_multi_chunk() {
        let mut s = 9u64;
        // Geometric-like distribution over 40 symbols, longer than two chunks.
        let data: Vec<u8> = (0..(2 * CHUNK + 12345))
            .map(|_| {
                let r = rng(&mut s);
                (r.trailing_zeros().min(39)) as u8
            })
            .collect();
        let enc = roundtrip(&data);
        let ideal = entropy_bits(&data) * data.len() as f64 / 8.0;
        assert!((enc.len() as f64) < ideal * 1.005 + 200.0, "{} vs ideal {ideal}", enc.len());
    }

    #[test]
    fn rare_symbols_keep_nonzero_frequency() {
        let mut data = vec![0u8; 1_000_000];
        for (i, d) in data.iter_mut().enumerate().take(256) {
            *d = i as u8; // 255 symbols that appear once among a million.
        }
        roundtrip(&data);
    }

    #[test]
    fn corruption_is_an_error_not_a_panic() {
        let mut s = 3u64;
        let data: Vec<u8> = (0..5000).map(|_| (rng(&mut s) % 7) as u8).collect();
        let enc = encode(&data);
        assert!(decode(&enc, 10).is_err(), "limit on the symbol count");
        assert!(decode(&enc[..enc.len() - 1], data.len()).is_err());
        let mut extra = enc.clone();
        extra.push(0);
        assert!(decode(&extra, data.len()).is_err());
        for i in 0..enc.len() {
            let mut c = enc.clone();
            c[i] ^= 0x5a;
            // Must not panic; most flips are detected, a few may decode to other data.
            let _ = decode(&c, data.len());
        }
    }
}
