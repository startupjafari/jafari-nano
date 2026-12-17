//! Fixed-size binary structures of a `.jng` volume: the 64-byte header at offset 0 and the
//! 128-byte footer at the very end, plus the registries (section kinds, feature bits) and
//! volume naming. The byte-level specification is `docs/platform/jng-format.md`; every
//! constant here is part of that spec and must not change within major version 1.

use nano_core::{NanoError, NanoResult};
use std::path::{Path, PathBuf};

/// First 8 bytes of every volume. Like PNG's signature, the high byte and the CR LF / ^Z
/// sequence catch transfers that mangle binary files (text mode, 7-bit channels).
pub const MAGIC: [u8; 8] = *b"\x89JNG\r\n\x1a\n";
/// First 8 bytes of every footer.
pub const FOOTER_MAGIC: [u8; 8] = *b"JNGFOOT\0";

pub const VERSION_MAJOR: u16 = 1;
pub const VERSION_MINOR: u16 = 0;

pub const HEADER_LEN: u64 = 64;
/// A future minor version may grow the header; v1 readers accept up to this size and skip
/// the bytes they do not know.
pub const MAX_HEADER_LEN: u64 = 4096;
pub const FOOTER_LEN: u64 = 128;
/// Every blob (section, shared dictionary, tensor payload) starts at a multiple of this
/// offset inside its volume, so a future mmap reader gets SIMD-aligned slices for free.
pub const ALIGN: u64 = 64;

/// Upper bound on the number of volumes of one set (file names stay `name.jng.NNNN`).
pub const MAX_VOLUMES: u32 = 9999;
/// Smallest allowed `max_volume_bytes`: header + footer + room for real data.
pub const MIN_VOLUME_BYTES: u64 = 1024;

/// Required feature: at least one blob is split across volumes (its extent list has more
/// than one entry). A reader that cannot concatenate extents must refuse the set.
pub const REQ_SPANNED_BLOBS: u64 = 1 << 0;
/// Every required bit this implementation understands.
pub const KNOWN_REQUIRED: u64 = REQ_SPANNED_BLOBS;

/// Optional feature: blobs start at [`ALIGN`]-byte offsets (always set by this writer).
pub const OPT_ALIGNED_64: u64 = 1 << 0;
/// Every optional bit this implementation understands (unknown optional bits are ignored).
pub const KNOWN_OPTIONAL: u64 = OPT_ALIGNED_64;

/// Typed section kinds. The value is a `u32` in the index so files written by a newer
/// version may carry kinds this reader does not know; those are skipped unless the index
/// entry is marked `required`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize)]
#[serde(transparent)]
pub struct SectionKind(pub u32);

impl SectionKind {
    /// Model manifest (JSON): name, origin, tool, counts.
    pub const MODEL_MANIFEST: Self = Self(1);
    /// Architecture files verbatim: `config.json`, `generation_config.json` (name = file name).
    pub const ARCHITECTURE: Self = Self(2);
    /// Source model references (JSON): source files, sizes, optional SHA-256, metadata.
    pub const SOURCE_REFERENCES: Self = Self(3);
    /// License manifest (JSON): identifier and where it was found.
    pub const LICENSE_MANIFEST: Self = Self(4);
    /// One original license text verbatim (name = original file name).
    pub const LICENSE_TEXT: Self = Self(5);
    /// One tokenizer file verbatim (name = file name: `tokenizer.json`, `merges.txt`, …).
    pub const TOKENIZER: Self = Self(6);
    /// Precision map (JSON): chosen codec / bits per tensor.
    pub const PRECISION_MAP: Self = Self(7);
    /// Hardware profiles (JSON).
    pub const HARDWARE_PROFILES: Self = Self(8);
    /// Runtime configuration (JSON).
    pub const RUNTIME_CONFIG: Self = Self(9);
    /// Benchmark results (JSON).
    pub const BENCHMARK_RESULTS: Self = Self(10);
    /// Optimization history (JSON).
    pub const OPTIMIZATION_HISTORY: Self = Self(11);
    /// Model card (`README.md` verbatim).
    pub const MODEL_CARD: Self = Self(12);
    /// Reserved for a detached signature over the set digest. **Not implemented**: this
    /// version never writes it and does not check it.
    pub const SIGNATURE: Self = Self(13);

    /// Stable lowercase name used in summaries and reports.
    pub fn name(self) -> String {
        match self.0 {
            1 => "model_manifest".into(),
            2 => "architecture".into(),
            3 => "source_references".into(),
            4 => "license_manifest".into(),
            5 => "license_text".into(),
            6 => "tokenizer".into(),
            7 => "precision_map".into(),
            8 => "hardware_profiles".into(),
            9 => "runtime_config".into(),
            10 => "benchmark_results".into(),
            11 => "optimization_history".into(),
            12 => "model_card".into(),
            13 => "signature".into(),
            n => format!("unknown_{n}"),
        }
    }

    /// `true` for kinds this version of the format defines.
    pub fn is_known(self) -> bool {
        (1..=13).contains(&self.0)
    }

    /// Kinds whose content is JSON (readers may parse them with a size cap).
    pub fn is_json(self) -> bool {
        matches!(self.0, 1 | 3 | 4 | 7 | 8 | 9 | 10 | 11)
    }
}

/// The 64-byte header at offset 0 of every volume.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Header {
    pub version_major: u16,
    pub version_minor: u16,
    pub header_len: u32,
    pub required_features: u64,
    pub optional_features: u64,
    pub set_uuid: [u8; 16],
    pub volume_index: u32,
}

impl Header {
    pub fn encode(&self) -> [u8; HEADER_LEN as usize] {
        let mut b = [0u8; HEADER_LEN as usize];
        b[0..8].copy_from_slice(&MAGIC);
        b[8..10].copy_from_slice(&self.version_major.to_le_bytes());
        b[10..12].copy_from_slice(&self.version_minor.to_le_bytes());
        b[12..16].copy_from_slice(&self.header_len.to_le_bytes());
        b[16..24].copy_from_slice(&self.required_features.to_le_bytes());
        b[24..32].copy_from_slice(&self.optional_features.to_le_bytes());
        b[32..48].copy_from_slice(&self.set_uuid);
        b[48..52].copy_from_slice(&self.volume_index.to_le_bytes());
        // 52..60 reserved, zero.
        let crc = crc32c::crc32c(&b[0..60]);
        b[60..64].copy_from_slice(&crc.to_le_bytes());
        b
    }

    /// Parse and check magic, CRC and major version. Feature bits are checked by the caller
    /// (they need the footer too).
    pub fn decode(b: &[u8; HEADER_LEN as usize], what: &str) -> NanoResult<Self> {
        if b[0..8] != MAGIC {
            return Err(NanoError::Integrity(format!("{what}: not a .jng volume (bad magic)")));
        }
        if crc32c::crc32c(&b[0..60]) != u32_at(b, 60) {
            return Err(NanoError::Integrity(format!("{what}: header checksum mismatch")));
        }
        let h = Self {
            version_major: u16::from_le_bytes([b[8], b[9]]),
            version_minor: u16::from_le_bytes([b[10], b[11]]),
            header_len: u32_at(b, 12),
            required_features: u64_at(b, 16),
            optional_features: u64_at(b, 24),
            set_uuid: b[32..48].try_into().unwrap_or([0; 16]),
            volume_index: u32_at(b, 48),
        };
        check_version(h.version_major, h.version_minor, what)?;
        if u64::from(h.header_len) < HEADER_LEN || u64::from(h.header_len) > MAX_HEADER_LEN {
            return Err(NanoError::Integrity(format!("{what}: header length {} is out of range", h.header_len)));
        }
        Ok(h)
    }
}

/// The 128-byte footer at the end of every volume. All volumes of a set carry the same
/// footer except for `volume_index`, so any single volume tells the reader how many
/// volumes exist and where the index is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Footer {
    pub version_major: u16,
    pub version_minor: u16,
    pub volume_index: u32,
    pub volume_count: u32,
    pub index_volume: u32,
    pub index_offset: u64,
    pub index_len: u64,
    pub required_features: u64,
    pub optional_features: u64,
    pub set_uuid: [u8; 16],
    pub set_digest: [u8; 32],
    pub index_crc32c: u32,
}

impl Footer {
    pub fn encode(&self) -> [u8; FOOTER_LEN as usize] {
        let mut b = [0u8; FOOTER_LEN as usize];
        b[0..8].copy_from_slice(&FOOTER_MAGIC);
        b[8..10].copy_from_slice(&self.version_major.to_le_bytes());
        b[10..12].copy_from_slice(&self.version_minor.to_le_bytes());
        b[12..16].copy_from_slice(&self.volume_index.to_le_bytes());
        b[16..20].copy_from_slice(&self.volume_count.to_le_bytes());
        b[20..24].copy_from_slice(&self.index_volume.to_le_bytes());
        b[24..32].copy_from_slice(&self.index_offset.to_le_bytes());
        b[32..40].copy_from_slice(&self.index_len.to_le_bytes());
        b[40..48].copy_from_slice(&self.required_features.to_le_bytes());
        b[48..56].copy_from_slice(&self.optional_features.to_le_bytes());
        b[56..72].copy_from_slice(&self.set_uuid);
        b[72..104].copy_from_slice(&self.set_digest);
        b[104..108].copy_from_slice(&self.index_crc32c.to_le_bytes());
        // 108..124 reserved, zero.
        let crc = crc32c::crc32c(&b[0..124]);
        b[124..128].copy_from_slice(&crc.to_le_bytes());
        b
    }

    pub fn decode(b: &[u8; FOOTER_LEN as usize], what: &str) -> NanoResult<Self> {
        if b[0..8] != FOOTER_MAGIC {
            return Err(NanoError::Integrity(format!(
                "{what}: no .jng footer (the file is truncated or was not finished)"
            )));
        }
        if crc32c::crc32c(&b[0..124]) != u32_at(b, 124) {
            return Err(NanoError::Integrity(format!("{what}: footer checksum mismatch")));
        }
        let f = Self {
            version_major: u16::from_le_bytes([b[8], b[9]]),
            version_minor: u16::from_le_bytes([b[10], b[11]]),
            volume_index: u32_at(b, 12),
            volume_count: u32_at(b, 16),
            index_volume: u32_at(b, 20),
            index_offset: u64_at(b, 24),
            index_len: u64_at(b, 32),
            required_features: u64_at(b, 40),
            optional_features: u64_at(b, 48),
            set_uuid: b[56..72].try_into().unwrap_or([0; 16]),
            set_digest: b[72..104].try_into().unwrap_or([0; 32]),
            index_crc32c: u32_at(b, 104),
        };
        check_version(f.version_major, f.version_minor, what)?;
        if f.volume_count == 0 || f.volume_count > MAX_VOLUMES {
            return Err(NanoError::Integrity(format!("{what}: volume count {} is out of range", f.volume_count)));
        }
        if f.volume_index >= f.volume_count || f.index_volume != f.volume_count - 1 {
            return Err(NanoError::Integrity(format!(
                "{what}: volume {} / index volume {} do not fit {} volumes",
                f.volume_index, f.index_volume, f.volume_count
            )));
        }
        Ok(f)
    }
}

fn check_version(major: u16, minor: u16, what: &str) -> NanoResult<()> {
    if major != VERSION_MAJOR {
        return Err(NanoError::Unsupported(format!(
            "{what}: .jng format version {major}.{minor}; this build reads {VERSION_MAJOR}.x"
        )));
    }
    Ok(())
}

/// Refuse feature sets with required bits this build does not implement. Unknown optional
/// bits are ignored by design.
pub fn check_required(required: u64, what: &str) -> NanoResult<()> {
    let unknown = required & !KNOWN_REQUIRED;
    if unknown != 0 {
        return Err(NanoError::Unsupported(format!(
            "{what}: requires .jng features {unknown:#x} that this build does not implement"
        )));
    }
    Ok(())
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

fn u64_at(b: &[u8], at: usize) -> u64 {
    let mut a = [0u8; 8];
    a.copy_from_slice(&b[at..at + 8]);
    u64::from_le_bytes(a)
}

/// Path of volume `index` of the set whose first volume is `first`:
/// `model.jng`, `model.jng.001`, `model.jng.002`, … (zero-padded to at least 3 digits).
pub fn volume_path(first: &Path, index: u32) -> PathBuf {
    if index == 0 {
        return first.to_path_buf();
    }
    let mut s = first.as_os_str().to_os_string();
    s.push(format!(".{index:03}"));
    PathBuf::from(s)
}

/// Round `x` up to a multiple of [`ALIGN`].
pub fn align_up(x: u64) -> u64 {
    x.div_ceil(ALIGN) * ALIGN
}

/// Lowercase hex of bytes (UUIDs, digests).
pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Windows device names: `CON`, `NUL.txt`, `COM1.json` open a device, not a file.
const WINDOWS_DEVICES: &[&str] = &[
    "con", "prn", "aux", "nul", "conin$", "conout$", "com1", "com2", "com3", "com4", "com5", "com6", "com7", "com8",
    "com9", "lpt1", "lpt2", "lpt3", "lpt4", "lpt5", "lpt6", "lpt7", "lpt8", "lpt9",
];

/// A file name stored in a section must be one plain path component, so exporting the
/// sections of a hostile file can never write outside the target directory — or, on
/// Windows, into a device (`COM1.json` writes to a serial port) or a name the OS changes
/// (trailing dots and spaces are stripped, so `LICENSE.` would overwrite `LICENSE`).
pub fn check_file_name(name: &str) -> NanoResult<()> {
    let p = Path::new(name);
    let stem = name.split('.').next().unwrap_or(name).trim_end().to_ascii_lowercase();
    let plain = name.len() <= 255
        && !name.contains(['/', '\\', ':', '\0'])
        && !name.chars().any(|c| c.is_control() || matches!(c, '<' | '>' | '"' | '|' | '?' | '*'))
        && !name.ends_with(['.', ' '])
        && !WINDOWS_DEVICES.contains(&stem.as_str())
        && p.components().count() == 1
        && matches!(p.components().next(), Some(std::path::Component::Normal(_)));
    if plain { Ok(()) } else { Err(NanoError::Integrity(format!("section name {name:?} is not a plain file name"))) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_and_footer_roundtrip() {
        let h = Header {
            version_major: 1,
            version_minor: 0,
            header_len: 64,
            required_features: 0,
            optional_features: OPT_ALIGNED_64,
            set_uuid: [7; 16],
            volume_index: 3,
        };
        assert_eq!(Header::decode(&h.encode(), "t").unwrap(), h);
        let f = Footer {
            version_major: 1,
            version_minor: 2,
            volume_index: 0,
            volume_count: 2,
            index_volume: 1,
            index_offset: 4096,
            index_len: 100,
            required_features: 1,
            optional_features: 1,
            set_uuid: [1; 16],
            set_digest: [9; 32],
            index_crc32c: 42,
        };
        assert_eq!(Footer::decode(&f.encode(), "t").unwrap(), f);
        let mut bad = f.encode();
        bad[30] ^= 1;
        assert!(matches!(Footer::decode(&bad, "t"), Err(NanoError::Integrity(_))));
    }

    #[test]
    fn names_and_alignment() {
        assert_eq!(volume_path(Path::new("/m/x.jng"), 0), PathBuf::from("/m/x.jng"));
        assert_eq!(volume_path(Path::new("/m/x.jng"), 2), PathBuf::from("/m/x.jng.002"));
        assert_eq!(volume_path(Path::new("x.jng"), 1234), PathBuf::from("x.jng.1234"));
        assert_eq!(align_up(0), 0);
        assert_eq!(align_up(1), 64);
        assert_eq!(align_up(128), 128);
        assert!(check_file_name("tokenizer.json").is_ok());
        assert!(check_file_name("LICENSE-console.txt").is_ok() && check_file_name("connector.json").is_ok());
        for bad in [
            "../x",
            "a/b",
            "..",
            ".",
            "",
            "c:x",
            "a\\b",
            "CON",
            "nul.txt",
            "COM1.json",
            "LICENSE.",
            "x ",
            "a\nb",
            "a*b",
        ] {
            assert!(check_file_name(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn unknown_required_bits_are_refused() {
        assert!(check_required(REQ_SPANNED_BLOBS, "t").is_ok());
        assert!(matches!(check_required(1 << 40, "t"), Err(NanoError::Unsupported(_))));
    }
}
