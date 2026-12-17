//! Minimal bounded GGUF header reader for local catalog scans.
//!
//! Reads only what the catalog shows: architecture, name, license, context length,
//! `general.file_type` (quantization) and the parameter count summed from tensor shapes.
//! Large values (vocabularies, chat templates) are skipped without being stored.
//! `nano-infer` has a fuller reader for the Registry; this crate does not depend on
//! `nano-infer` so that the Registry can later depend on the hub without a cycle.

use crate::types::GgufFacts;
use nano_core::{NanoError, NanoResult};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

const MAX_KV: u64 = 65_536;
const MAX_TENSORS: u64 = 1 << 20;
const MAX_KEY_LEN: u64 = 65_535;
/// Only short strings are kept; longer ones are skipped.
const MAX_KEPT_STRING: u64 = 4096;
const MAX_DIMS: u32 = 4;

/// Parse the header of a GGUF file.
pub fn read_facts(path: &Path) -> NanoResult<GgufFacts> {
    let file = File::open(path)?;
    let len = file.metadata()?.len();
    parse(BufReader::with_capacity(128 * 1024, file), len).map_err(|e| match e {
        NanoError::Integrity(m) => NanoError::Integrity(format!("{}: {m}", path.display())),
        other => other,
    })
}

/// Parse GGUF metadata from a reader of `total_len` bytes.
pub fn parse<R: Read>(reader: R, total_len: u64) -> NanoResult<GgufFacts> {
    let mut r = Bounded { inner: reader, pos: 0, len: total_len };
    let mut magic = [0u8; 4];
    r.bytes(&mut magic).map_err(|_| NanoError::Integrity("not a GGUF file (too short)".into()))?;
    if &magic != b"GGUF" {
        return Err(NanoError::Integrity("not a GGUF file (bad magic)".into()));
    }
    let version = r.u32()?;
    if !(2..=3).contains(&version) {
        return Err(NanoError::Unsupported(format!("GGUF version {version}")));
    }
    let tensors = r.u64()?;
    let kvs = r.u64()?;
    if kvs > MAX_KV || kvs.saturating_mul(13) > r.remaining() {
        return Err(NanoError::Integrity(format!("impossible GGUF key count {kvs}")));
    }
    if tensors > MAX_TENSORS || tensors.saturating_mul(24) > r.remaining() {
        return Err(NanoError::Integrity(format!("impossible GGUF tensor count {tensors}")));
    }
    let mut facts = GgufFacts::default();
    let mut file_type = None;
    let mut ctx_by_arch: Vec<(String, u64)> = Vec::new();
    for _ in 0..kvs {
        let key = r.string(MAX_KEY_LEN)?.ok_or_else(|| NanoError::Integrity("GGUF key too long".into()))?;
        let ty = r.u32()?;
        let v = r.value(ty, 0)?;
        match key.as_str() {
            "general.architecture" => facts.architecture = v.text(),
            "general.name" => facts.name = v.text(),
            "general.license" => facts.license = v.text(),
            "general.file_type" => file_type = v.int(),
            k if k.ends_with(".context_length") => {
                if let Some(n) = v.int() {
                    ctx_by_arch.push((k.trim_end_matches(".context_length").to_string(), n));
                }
            }
            _ => {}
        }
    }
    facts.context_length = ctx_by_arch
        .iter()
        .find(|(a, _)| Some(a) == facts.architecture.as_ref())
        .or(ctx_by_arch.first())
        .map(|(_, n)| *n);
    facts.quantization = file_type.and_then(|t| u32::try_from(t).ok()).map(file_type_name);
    let mut params: u64 = 0;
    for _ in 0..tensors {
        r.string(0)?; // name, skipped
        let dims = r.u32()?;
        if dims == 0 || dims > MAX_DIMS {
            return Err(NanoError::Integrity(format!("GGUF tensor with {dims} dimensions")));
        }
        let mut n: u64 = 1;
        for _ in 0..dims {
            n = n.checked_mul(r.u64()?).ok_or_else(|| NanoError::Integrity("GGUF tensor size overflows".into()))?;
        }
        r.u32()?; // ggml type
        r.u64()?; // offset
        params = params.saturating_add(n);
    }
    facts.params = (tensors > 0).then_some(params);
    Ok(facts)
}

/// llama.cpp `llama_ftype` → conventional quantization name (same table as nano-infer).
pub fn file_type_name(t: u32) -> String {
    let n = match t {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        19 => "IQ2_XXS",
        20 => "IQ2_XS",
        21 => "Q2_K_S",
        22 => "IQ3_XS",
        23 => "IQ3_XXS",
        24 => "IQ1_S",
        25 => "IQ4_NL",
        26 => "IQ3_S",
        27 => "IQ3_M",
        28 => "IQ2_S",
        29 => "IQ2_M",
        30 => "IQ4_XS",
        31 => "IQ1_M",
        32 => "BF16",
        36 => "TQ1_0",
        37 => "TQ2_0",
        38 => "MXFP4_MOE",
        other => return format!("FTYPE_{other}"),
    };
    n.to_string()
}

enum Val {
    Int(u64),
    Text(String),
    Skipped,
}

impl Val {
    fn int(&self) -> Option<u64> {
        if let Val::Int(n) = self { Some(*n) } else { None }
    }
    fn text(&self) -> Option<String> {
        if let Val::Text(s) = self { Some(s.clone()) } else { None }
    }
}

struct Bounded<R> {
    inner: R,
    pos: u64,
    len: u64,
}

impl<R: Read> Bounded<R> {
    fn remaining(&self) -> u64 {
        self.len.saturating_sub(self.pos)
    }

    fn need(&self, n: u64) -> NanoResult<()> {
        if n > self.remaining() {
            Err(NanoError::Integrity(format!("truncated GGUF at byte {}", self.pos)))
        } else {
            Ok(())
        }
    }

    fn bytes(&mut self, buf: &mut [u8]) -> NanoResult<()> {
        self.need(buf.len() as u64)?;
        self.inner.read_exact(buf).map_err(|_| NanoError::Integrity(format!("truncated GGUF at byte {}", self.pos)))?;
        self.pos += buf.len() as u64;
        Ok(())
    }

    fn skip(&mut self, mut n: u64) -> NanoResult<()> {
        self.need(n)?;
        let mut scratch = [0u8; 8192];
        while n > 0 {
            let step = n.min(scratch.len() as u64) as usize;
            self.bytes(&mut scratch[..step])?;
            n -= step as u64;
        }
        Ok(())
    }

    fn u32(&mut self) -> NanoResult<u32> {
        let mut b = [0u8; 4];
        self.bytes(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    fn u64(&mut self) -> NanoResult<u64> {
        let mut b = [0u8; 8];
        self.bytes(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    /// A string kept when ≤ `keep` bytes (else skipped → `None`).
    fn string(&mut self, keep: u64) -> NanoResult<Option<String>> {
        let n = self.u64()?;
        self.need(n)?;
        if n > keep {
            self.skip(n)?;
            return Ok(None);
        }
        let mut buf = vec![0u8; n as usize];
        self.bytes(&mut buf)?;
        Ok(Some(String::from_utf8_lossy(&buf).into_owned()))
    }

    fn value(&mut self, ty: u32, depth: u8) -> NanoResult<Val> {
        let fixed = |ty: u32| -> Option<u64> {
            match ty {
                0 | 1 | 7 => Some(1),
                2 | 3 => Some(2),
                4..=6 => Some(4),
                10..=12 => Some(8),
                _ => None,
            }
        };
        Ok(match ty {
            0 | 7 => {
                let mut b = [0u8; 1];
                self.bytes(&mut b)?;
                Val::Int(u64::from(b[0]))
            }
            4 => Val::Int(u64::from(self.u32()?)),
            5 => {
                let v = self.u32()? as i32;
                if v >= 0 { Val::Int(v as u64) } else { Val::Skipped }
            }
            10 => Val::Int(self.u64()?),
            11 => {
                let v = self.u64()? as i64;
                if v >= 0 { Val::Int(v as u64) } else { Val::Skipped }
            }
            8 => self.string(MAX_KEPT_STRING)?.map_or(Val::Skipped, Val::Text),
            9 => {
                if depth > 0 {
                    return Err(NanoError::Integrity("nested GGUF arrays".into()));
                }
                let elem = self.u32()?;
                let n = self.u64()?;
                if let Some(sz) = fixed(elem) {
                    self.skip(n.checked_mul(sz).ok_or_else(|| NanoError::Integrity("GGUF array too large".into()))?)?;
                } else if elem == 8 {
                    // Each string costs ≥ 8 bytes: impossible counts fail before the loop.
                    self.need(n.saturating_mul(8))?;
                    for _ in 0..n {
                        self.string(0)?;
                    }
                } else {
                    return Err(NanoError::Integrity(format!("GGUF array of type {elem}")));
                }
                Val::Skipped
            }
            other => match fixed(other) {
                Some(sz) => {
                    self.skip(sz)?;
                    Val::Skipped
                }
                None => return Err(NanoError::Integrity(format!("unknown GGUF value type {other}"))),
            },
        })
    }
}

/// Write a small GGUF v3 file (tests and fixtures): metadata `(key, value)` pairs of
/// strings or u32, and tensors `(name, dims)` of type F32 with no data alignment care.
#[cfg(test)]
pub(crate) fn write_test_gguf(
    path: &Path,
    strings: &[(&str, &str)],
    ints: &[(&str, u32)],
    tensors: &[(&str, &[u64])],
) -> std::io::Result<()> {
    use std::io::Write;
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&((strings.len() + ints.len()) as u64).to_le_bytes());
    let s = |out: &mut Vec<u8>, v: &str| {
        out.extend_from_slice(&(v.len() as u64).to_le_bytes());
        out.extend_from_slice(v.as_bytes());
    };
    for (k, v) in strings {
        s(&mut out, k);
        out.extend_from_slice(&8u32.to_le_bytes());
        s(&mut out, v);
    }
    for (k, v) in ints {
        s(&mut out, k);
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&v.to_le_bytes());
    }
    for (name, dims) in tensors {
        s(&mut out, name);
        out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in *dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
    }
    out.extend_from_slice(&[0u8; 64]);
    std::fs::File::create(path)?.write_all(&out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_written_header() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("m-Q4_K_M.gguf");
        write_test_gguf(
            &p,
            &[("general.architecture", "llama"), ("general.name", "Tiny"), ("general.license", "mit")],
            &[("general.file_type", 15), ("llama.context_length", 4096)],
            &[("a", &[4, 8]), ("b", &[8])],
        )
        .unwrap();
        let f = read_facts(&p).unwrap();
        assert_eq!(f.architecture.as_deref(), Some("llama"));
        assert_eq!(f.name.as_deref(), Some("Tiny"));
        assert_eq!(f.license.as_deref(), Some("mit"));
        assert_eq!(f.quantization.as_deref(), Some("Q4_K_M"));
        assert_eq!(f.context_length, Some(4096));
        assert_eq!(f.params, Some(40));
    }

    #[test]
    fn corrupt_input_is_integrity_error() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("m.gguf");
        write_test_gguf(&p, &[("general.architecture", "llama")], &[], &[("a", &[4])]).unwrap();
        let full = std::fs::read(&p).unwrap();
        for cut in [3usize, 10, 30, 45] {
            let e = parse(&full[..cut], cut as u64).unwrap_err();
            assert_eq!(e.code(), "integrity_failed", "cut {cut}: {e}");
        }
        let mut bad = full.clone();
        bad[16..24].copy_from_slice(&u64::MAX.to_le_bytes()); // kv count
        assert_eq!(parse(&bad[..], bad.len() as u64).unwrap_err().code(), "integrity_failed");
        assert_eq!(parse(&b"NOPE"[..], 4).unwrap_err().code(), "integrity_failed");
    }
}
