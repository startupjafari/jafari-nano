//! # nano-jng — the `.jng` container (ТЗ-3 §19, TD-048)
//!
//! A `.jng` set stores one model as encoded tensors ([`nano_genome::Encoded`]), shared
//! dictionaries ([`nano_genome::SharedStore`]) and typed metadata sections (manifests,
//! `config.json`, tokenizer files, license texts, precision map, …).
//!
//! Design goals and how they are met (byte-level spec: `docs/platform/jng-format.md`):
//! - **streaming write** — blobs are appended as they are produced; the index and the
//!   footer come last, so converting a model needs memory for one tensor only;
//! - **partial load** — [`JngReader::open`] reads headers, footers and the index; payloads
//!   are fetched with positioned reads, so many threads can share one reader;
//! - **mmap/SIMD-ready** — every blob starts at a 64-byte boundary of its volume;
//! - **integrity** — CRC-32C per blob (checked on every read), SHA-256 over the whole
//!   set (checked by [`JngReader::verify`], which names each damaged tensor/section);
//!   corrupt, truncated or hostile files give `NanoError::Integrity`, and every length
//!   read from a file is bounded before it is allocated;
//! - **forward compatibility** — format version major.minor, required/optional feature
//!   bitsets (an unknown required bit is refused, unknown optional bits are ignored),
//!   unknown section kinds are skipped unless marked required, unknown index fields are
//!   ignored;
//! - **multi-volume** — `max_volume_bytes` splits a set into `name.jng`, `name.jng.001`, …
//!   tied together by a set UUID; every volume carries the footer, so any one of them
//!   tells how many volumes exist;
//! - **honest size** — [`JngSummary::effective_bits_per_param`] divides *all* bytes of the
//!   set (index, sections, padding, footers included) by the logical parameter count.
//!
//! Signatures are not implemented: section kind [`SectionKind::SIGNATURE`] is reserved.

pub mod convert;
pub mod format;
pub mod index;
pub mod reader;
pub mod writer;

pub use convert::{ConvertOptions, OutputDType, export_model_files, jng_to_safetensors, safetensors_to_jng};
pub use format::SectionKind;
pub use reader::{Damage, JngReader, SectionMeta, TensorMeta, VerifyReport};
pub use writer::{JngOptions, JngSummary, JngWriter};
