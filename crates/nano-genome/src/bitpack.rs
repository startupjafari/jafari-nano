//! Tight bit packing of small unsigned codes (1–8 bits per code) and LEB128 varints.
//!
//! Codes are written LSB-first into a little-endian bit stream with no per-row or
//! per-group padding: `n` codes of `b` bits take exactly `ceil(n·b / 8)` bytes. That is
//! what "true stored size" means for the scalar codecs — a 3-bit tensor really costs
//! 3 bits per weight, not 4.

use nano_core::{NanoError, NanoResult};

/// Bytes needed for `n` codes of `bits` bits (`None` on overflow).
pub fn packed_len(n: usize, bits: u8) -> Option<usize> {
    n.checked_mul(usize::from(bits)).map(|b| b.div_ceil(8))
}

/// Pack `codes` (each `< 2^bits`, higher bits are masked off) into a bit stream.
///
/// # Panics
/// If `bits` is not in `1..=8` (a programming error, not a data error).
pub fn pack(codes: &[u8], bits: u8) -> Vec<u8> {
    assert!((1..=8).contains(&bits), "pack: {bits} bits");
    if bits == 8 {
        return codes.to_vec();
    }
    let mask = (1u32 << bits) - 1;
    let mut out = Vec::with_capacity(packed_len(codes.len(), bits).unwrap_or(0));
    let (mut acc, mut nacc) = (0u32, 0u32);
    for &c in codes {
        acc |= (u32::from(c) & mask) << nacc;
        nacc += u32::from(bits);
        if nacc >= 8 {
            out.push(acc as u8);
            acc >>= 8;
            nacc -= 8;
        }
    }
    if nacc > 0 {
        out.push(acc as u8);
    }
    out
}

/// Inverse of [`pack`]: exactly `n` codes; `bytes` must have exactly the packed length.
pub fn unpack(bytes: &[u8], bits: u8, n: usize) -> NanoResult<Vec<u8>> {
    if !(1..=8).contains(&bits) {
        return Err(NanoError::Integrity(format!("bitpack: {bits} bits per code")));
    }
    let want = packed_len(n, bits).ok_or_else(|| NanoError::Integrity("bitpack: size overflow".into()))?;
    if bytes.len() != want {
        return Err(NanoError::Integrity(format!(
            "bitpack: {} bytes for {n} codes of {bits} bits (want {want})",
            bytes.len()
        )));
    }
    if bits == 8 {
        return Ok(bytes.to_vec());
    }
    if bits == 4 {
        // Fast path (the runtime's int4 repack): two codes per byte, low nibble first.
        let mut out = vec![0u8; n];
        let (pairs, rest) = out.as_chunks_mut::<2>();
        for (p, &b) in pairs.iter_mut().zip(bytes) {
            *p = [b & 0x0f, b >> 4];
        }
        if let (Some(r), Some(&b)) = (rest.first_mut(), bytes.last()) {
            *r = b & 0x0f;
        }
        return Ok(out);
    }
    let mask = (1u32 << bits) - 1;
    let mut out = Vec::with_capacity(n);
    let (mut acc, mut nacc) = (0u32, 0u32);
    let mut it = bytes.iter();
    while out.len() < n {
        if nacc < u32::from(bits) {
            // Cannot run dry: the length check above guarantees enough bytes.
            let b = it.next().copied().unwrap_or(0);
            acc |= u32::from(b) << nacc;
            nacc += 8;
        }
        out.push((acc & mask) as u8);
        acc >>= bits;
        nacc -= u32::from(bits);
    }
    Ok(out)
}

/// Append `v` as an unsigned LEB128 varint.
pub fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

/// Read an unsigned LEB128 varint at `*pos`, advancing it.
pub fn get_varint(buf: &[u8], pos: &mut usize) -> NanoResult<u64> {
    let mut v = 0u64;
    for shift in (0..64).step_by(7) {
        let b = *buf.get(*pos).ok_or_else(|| NanoError::Integrity("varint: unexpected end".into()))?;
        *pos += 1;
        let part = u64::from(b & 0x7f);
        if shift == 63 && part > 1 {
            return Err(NanoError::Integrity("varint: overflow".into()));
        }
        v |= part << shift;
        if b & 0x80 == 0 {
            return Ok(v);
        }
    }
    Err(NanoError::Integrity("varint: too long".into()))
}

/// Read a varint that must fit a `usize` and not exceed `max`.
pub fn get_len(buf: &[u8], pos: &mut usize, max: usize) -> NanoResult<usize> {
    let v = get_varint(buf, pos)?;
    usize::try_from(v)
        .ok()
        .filter(|&v| v <= max)
        .ok_or_else(|| NanoError::Integrity(format!("length {v} exceeds the limit {max}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> u64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *seed >> 33
    }

    #[test]
    fn pack_unpack_every_width_and_length() {
        let mut s = 7u64;
        for bits in 1..=8u8 {
            for n in [0usize, 1, 2, 3, 7, 8, 9, 63, 64, 65, 1000] {
                let codes: Vec<u8> = (0..n).map(|_| (lcg(&mut s) % (1 << bits)) as u8).collect();
                let packed = pack(&codes, bits);
                assert_eq!(packed.len(), (n * bits as usize).div_ceil(8), "tight for {bits} bits, n={n}");
                assert_eq!(unpack(&packed, bits, n).unwrap(), codes, "{bits} bits, n={n}");
            }
        }
    }

    #[test]
    fn pack_masks_high_bits_and_unpack_rejects_bad_lengths() {
        assert_eq!(pack(&[0xff, 0x00], 3), vec![0b0000_0111]);
        assert!(unpack(&[0u8; 3], 4, 4).is_err());
        assert!(unpack(&[0u8; 2], 0, 4).is_err());
        assert!(unpack(&[0u8; 2], 9, 1).is_err());
    }

    #[test]
    fn varint_roundtrip_and_corruption() {
        let mut buf = Vec::new();
        let vals = [0u64, 1, 127, 128, 300, u32::MAX as u64, u64::MAX];
        for &v in &vals {
            put_varint(&mut buf, v);
        }
        let mut pos = 0;
        for &v in &vals {
            assert_eq!(get_varint(&buf, &mut pos).unwrap(), v);
        }
        assert_eq!(pos, buf.len());
        assert!(get_varint(&[0x80], &mut 0).is_err());
        assert!(get_varint(&[0xff; 11], &mut 0).is_err());
        assert!(get_len(&[0x7f], &mut 0, 10).is_err());
    }
}
