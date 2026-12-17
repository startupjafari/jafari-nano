//! Streaming `.jng` writer: blobs are appended as they are produced (one tensor in memory
//! at a time), the index and the footers are written by [`JngWriter::finish`].

use crate::format::{
    ALIGN, FOOTER_LEN, Footer, HEADER_LEN, Header, MAX_VOLUMES, MIN_VOLUME_BYTES, OPT_ALIGNED_64, REQ_SPANNED_BLOBS,
    SectionKind, VERSION_MAJOR, VERSION_MINOR, align_up, check_file_name, hex, volume_path,
};
use crate::index::{
    Blob, EncodedEntry, Extent, INDEX_FORMAT, Index, MAX_CORRECTION_DEPTH, MAX_INDEX_BYTES, MAX_NAME_BYTES,
    SectionEntry, SharedEntry, TensorEntry, checked_numel,
};
use nano_core::{NanoError, NanoResult};
use nano_genome::{Encoded, SharedStore};
use nano_tensor::DType;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

/// Writer options.
#[derive(Debug, Clone, Default)]
pub struct JngOptions {
    /// Split the set into volumes of at most this many bytes (`name.jng`, `name.jng.001`,
    /// …). `None` writes one file. A blob larger than a whole volume is split across
    /// volumes (required feature `SPANNED_BLOBS`); smaller blobs never straddle volumes.
    pub max_volume_bytes: Option<u64>,
    /// Fixed set UUID (tests, reproducible builds); random v4 otherwise.
    pub set_uuid: Option<[u8; 16]>,
}

/// What [`JngWriter::finish`] wrote. Sizes are the real on-disk bytes (TD-048).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct JngSummary {
    pub volumes: Vec<PathBuf>,
    pub volume_bytes: Vec<u64>,
    /// All bytes of all volumes: headers, data, padding, index, footers.
    pub total_bytes: u64,
    /// Section payload bytes by kind name (`tokenizer`, `architecture`, …).
    pub section_bytes: BTreeMap<String, u64>,
    /// Tensor payload bytes, nested corrections included.
    pub tensor_payload_bytes: u64,
    /// Shared dictionary bytes (counted once per set).
    pub shared_bytes: u64,
    /// The JSON index (codec names, params, shapes and locations live there).
    pub index_bytes: u64,
    /// Headers, footers and alignment padding.
    pub framing_bytes: u64,
    pub tensor_count: usize,
    /// Sum of the logical element counts of all tensors.
    pub logical_params: u64,
    /// `total_bytes × 8 / logical_params` — everything counted, per TD-048.
    pub effective_bits_per_param: f64,
    pub set_uuid: String,
    /// SHA-256 over every volume byte except the footers, hex.
    pub set_digest: String,
    pub required_features: u64,
}

/// Streaming writer of one `.jng` set.
#[derive(Debug)]
pub struct JngWriter {
    first: PathBuf,
    max_volume: Option<u64>,
    uuid: [u8; 16],
    out: BufWriter<File>,
    vol: u32,
    pos: u64,
    /// Lengths of closed volumes (footer included).
    closed: Vec<u64>,
    hasher: Sha256,
    required: u64,
    sections: Vec<SectionEntry>,
    shared: Vec<SharedEntry>,
    tensors: Vec<TensorEntry>,
    tensor_names: HashSet<String>,
    shared_ids: HashSet<String>,
    section_keys: HashSet<(SectionKind, Option<String>)>,
    section_bytes: BTreeMap<String, u64>,
    tensor_payload_bytes: u64,
    shared_bytes: u64,
    logical_params: u64,
    /// Set after a failed write: the file state is unknown, so further calls are refused.
    poisoned: bool,
}

impl JngWriter {
    /// Create (truncate) `path` — the first volume — and write its header.
    pub fn create(path: &Path, options: JngOptions) -> NanoResult<Self> {
        if let Some(m) = options.max_volume_bytes
            && m < MIN_VOLUME_BYTES
        {
            return Err(NanoError::InvalidInput(format!("max_volume_bytes {m} < {MIN_VOLUME_BYTES}")));
        }
        let uuid = options.set_uuid.unwrap_or_else(|| *uuid::Uuid::new_v4().as_bytes());
        let out = BufWriter::with_capacity(1 << 20, File::create(path)?);
        let mut w = Self {
            first: path.to_path_buf(),
            max_volume: options.max_volume_bytes,
            uuid,
            out,
            vol: 0,
            pos: 0,
            closed: Vec::new(),
            hasher: Sha256::new(),
            required: 0,
            sections: Vec::new(),
            shared: Vec::new(),
            tensors: Vec::new(),
            tensor_names: HashSet::new(),
            shared_ids: HashSet::new(),
            section_keys: HashSet::new(),
            section_bytes: BTreeMap::new(),
            tensor_payload_bytes: 0,
            shared_bytes: 0,
            logical_params: 0,
            poisoned: false,
        };
        w.write_header()?;
        Ok(w)
    }

    /// Add a section of a known or future kind without a name.
    pub fn add_section(&mut self, kind: SectionKind, bytes: &[u8]) -> NanoResult<()> {
        self.add_section_ext(kind, None, false, bytes)
    }

    /// Add a section with a file name (tokenizer files, license texts, config files).
    pub fn add_named_section(&mut self, kind: SectionKind, name: &str, bytes: &[u8]) -> NanoResult<()> {
        self.add_section_ext(kind, Some(name), false, bytes)
    }

    /// Full control: `required = true` makes readers that do not know `kind` refuse the
    /// set. Each `(kind, name)` pair may appear once.
    pub fn add_section_ext(
        &mut self,
        kind: SectionKind,
        name: Option<&str>,
        required: bool,
        bytes: &[u8],
    ) -> NanoResult<()> {
        if let Some(n) = name {
            check_file_name(n).map_err(|e| NanoError::InvalidInput(e.to_string()))?;
        }
        if kind.is_json() {
            serde_json::from_slice::<serde::de::IgnoredAny>(bytes)
                .map_err(|e| NanoError::InvalidInput(format!("section {} is not JSON: {e}", kind.name())))?;
        }
        let key = (kind, name.map(str::to_string));
        if self.section_keys.contains(&key) {
            return Err(NanoError::InvalidInput(format!("section {}/{name:?} added twice", kind.name())));
        }
        let blob = self.write_blob(bytes)?;
        self.section_keys.insert(key);
        *self.section_bytes.entry(kind.name()).or_default() += bytes.len() as u64;
        self.sections.push(SectionEntry { kind, name: name.map(str::to_string), required, blob });
        Ok(())
    }

    /// Serialize `value` as compact JSON into a section.
    pub fn add_json_section<T: Serialize>(&mut self, kind: SectionKind, value: &T) -> NanoResult<()> {
        let bytes = serde_json::to_vec(value).map_err(|e| NanoError::Internal(e.to_string()))?;
        self.add_section(kind, &bytes)
    }

    /// Store shared dictionaries; every blob is written once for the whole set.
    pub fn add_shared(&mut self, store: &SharedStore) -> NanoResult<()> {
        for (id, b) in &store.blobs {
            if id.is_empty() || id.len() > MAX_NAME_BYTES || self.shared_ids.contains(id) {
                return Err(NanoError::InvalidInput(format!("shared id {id:?} is empty, too long or a duplicate")));
            }
            let blob = self.write_blob(&b.data)?;
            self.shared_bytes += b.data.len() as u64;
            self.shared_ids.insert(id.clone());
            self.shared.push(SharedEntry { id: id.clone(), kind: b.kind.clone(), params: b.params.clone(), blob });
        }
        Ok(())
    }

    /// Append one encoded tensor (payload and nested corrections are written now).
    pub fn add_tensor(&mut self, name: &str, enc: &Encoded) -> NanoResult<()> {
        self.add_tensor_typed(name, enc, None)
    }

    /// Like [`Self::add_tensor`], recording the tensor's dtype in the source model so a
    /// converter can restore it (`jng_to_safetensors` with `OutputDType::Source`).
    pub fn add_tensor_typed(&mut self, name: &str, enc: &Encoded, source_dtype: Option<DType>) -> NanoResult<()> {
        if name.is_empty() || name.len() > MAX_NAME_BYTES {
            return Err(NanoError::InvalidInput(format!("tensor name of {} bytes", name.len())));
        }
        if self.tensor_names.contains(name) {
            return Err(NanoError::InvalidInput(format!("tensor {name} added twice")));
        }
        let numel = check_encoded_input(enc, name, 0, None)?;
        for r in all_refs(enc) {
            if !self.shared_ids.contains(r) {
                return Err(NanoError::InvalidInput(format!("tensor {name}: add shared dictionary {r} first")));
            }
        }
        let entry = self.write_encoded(enc)?;
        self.tensor_names.insert(name.to_string());
        self.logical_params += numel;
        self.tensors.push(TensorEntry {
            name: name.to_string(),
            source_dtype: source_dtype.map(|d| d.safetensors_name().to_string()),
            enc: entry,
        });
        Ok(())
    }

    /// Bytes written so far (all volumes, without the index and footers still to come).
    pub fn bytes_written(&self) -> u64 {
        self.closed.iter().sum::<u64>() + self.pos
    }

    /// Write the index and the footers, flush and sync every volume.
    pub fn finish(mut self) -> NanoResult<JngSummary> {
        self.check_usable()?;
        let index_bytes = loop {
            let index = Index {
                format: INDEX_FORMAT.into(),
                writer: concat!("nano-jng ", env!("CARGO_PKG_VERSION")).into(),
                volumes: self.closed.clone(),
                sections: std::mem::take(&mut self.sections),
                shared: std::mem::take(&mut self.shared),
                tensors: std::mem::take(&mut self.tensors),
            };
            let bytes = serde_json::to_vec(&index).map_err(|e| NanoError::Internal(e.to_string()))?;
            (self.sections, self.shared, self.tensors) = (index.sections, index.shared, index.tensors);
            if bytes.len() as u64 > MAX_INDEX_BYTES {
                return Err(NanoError::ResourceExhausted(format!("index of {} bytes", bytes.len())));
            }
            let cap = self.capacity();
            if self.pos + bytes.len() as u64 <= cap {
                break bytes;
            }
            if HEADER_LEN + bytes.len() as u64 > cap || self.pos == HEADER_LEN {
                return Err(NanoError::InvalidInput(format!(
                    "max_volume_bytes is too small for the {}-byte index",
                    bytes.len()
                )));
            }
            // The index never straddles volumes; start a new one (its length enters the
            // `volumes` list, so serialize again).
            self.roll()?;
        };
        let index_offset = self.pos;
        self.put(&index_bytes)?;
        let digest: [u8; 32] = std::mem::take(&mut self.hasher).finalize().into();
        let count = self.vol + 1;
        let footer = |i: u32| Footer {
            version_major: VERSION_MAJOR,
            version_minor: VERSION_MINOR,
            volume_index: i,
            volume_count: count,
            index_volume: count - 1,
            index_offset,
            index_len: index_bytes.len() as u64,
            required_features: self.required,
            optional_features: OPT_ALIGNED_64,
            set_uuid: self.uuid,
            set_digest: digest,
            index_crc32c: crc32c::crc32c(&index_bytes),
        };
        self.out.write_all(&footer(self.vol).encode())?;
        self.out.flush()?;
        self.out.get_ref().sync_all()?;
        let last_len = self.pos + FOOTER_LEN;
        for i in 0..self.vol {
            let mut f = OpenOptions::new().append(true).open(volume_path(&self.first, i))?;
            f.write_all(&footer(i).encode())?;
            f.sync_all()?;
        }
        let mut volume_bytes = self.closed.clone();
        volume_bytes.push(last_len);
        let total_bytes: u64 = volume_bytes.iter().sum();
        let payload = self.section_bytes.values().sum::<u64>() + self.tensor_payload_bytes + self.shared_bytes;
        Ok(JngSummary {
            volumes: (0..count).map(|i| volume_path(&self.first, i)).collect(),
            volume_bytes,
            total_bytes,
            section_bytes: self.section_bytes,
            tensor_payload_bytes: self.tensor_payload_bytes,
            shared_bytes: self.shared_bytes,
            index_bytes: index_bytes.len() as u64,
            framing_bytes: total_bytes - payload - index_bytes.len() as u64,
            tensor_count: self.tensors.len(),
            logical_params: self.logical_params,
            effective_bits_per_param: total_bytes as f64 * 8.0 / self.logical_params.max(1) as f64,
            set_uuid: hex(&self.uuid),
            set_digest: hex(&digest),
            required_features: self.required,
        })
    }

    fn write_encoded(&mut self, e: &Encoded) -> NanoResult<EncodedEntry> {
        let blob = self.write_blob(&e.payload)?;
        self.tensor_payload_bytes += e.payload.len() as u64;
        let correction = match &e.correction {
            Some(c) => Some(Box::new(self.write_encoded(c)?)),
            None => None,
        };
        Ok(EncodedEntry {
            codec: e.codec.clone(),
            params: e.params.clone(),
            shape: e.shape.clone(),
            shared_refs: e.shared_refs.clone(),
            blob,
            correction,
        })
    }

    fn capacity(&self) -> u64 {
        self.max_volume.map_or(u64::MAX, |m| m - FOOTER_LEN)
    }

    fn check_usable(&self) -> NanoResult<()> {
        if self.poisoned {
            return Err(NanoError::Internal("the .jng writer failed earlier; the set is incomplete".into()));
        }
        Ok(())
    }

    fn put(&mut self, bytes: &[u8]) -> NanoResult<()> {
        if let Err(e) = self.out.write_all(bytes) {
            self.poisoned = true;
            return Err(e.into());
        }
        self.hasher.update(bytes);
        self.pos += bytes.len() as u64;
        Ok(())
    }

    fn pad_to(&mut self, target: u64) -> NanoResult<()> {
        const ZEROS: [u8; ALIGN as usize] = [0; ALIGN as usize];
        while self.pos < target {
            let n = (target - self.pos).min(ALIGN) as usize;
            self.put(&ZEROS[..n])?;
        }
        Ok(())
    }

    fn write_header(&mut self) -> NanoResult<()> {
        let h = Header {
            version_major: VERSION_MAJOR,
            version_minor: VERSION_MINOR,
            header_len: HEADER_LEN as u32,
            required_features: self.required,
            optional_features: OPT_ALIGNED_64,
            set_uuid: self.uuid,
            volume_index: self.vol,
        };
        self.put(&h.encode())
    }

    /// Close the current volume (its footer is appended by `finish`) and open the next.
    fn roll(&mut self) -> NanoResult<()> {
        if self.vol + 1 >= MAX_VOLUMES {
            return Err(NanoError::ResourceExhausted(format!("more than {MAX_VOLUMES} volumes")));
        }
        if let Err(e) = self.out.flush() {
            self.poisoned = true;
            return Err(e.into());
        }
        self.closed.push(self.pos + FOOTER_LEN);
        self.vol += 1;
        self.pos = 0;
        self.out = BufWriter::with_capacity(1 << 20, File::create(volume_path(&self.first, self.vol))?);
        self.write_header()
    }

    /// Write one blob at a 64-byte boundary. It goes into the current volume if it fits,
    /// else into a fresh volume if it fits there, else it is split across volumes.
    fn write_blob(&mut self, bytes: &[u8]) -> NanoResult<Blob> {
        self.check_usable()?;
        let crc = crc32c::crc32c(bytes);
        let len = bytes.len() as u64;
        let mut at = Vec::new();
        if len > 0 {
            let cap = self.capacity();
            if align_up(self.pos) + len > cap && HEADER_LEN + len <= cap {
                self.roll()?;
            }
            let mut rest = bytes;
            while !rest.is_empty() {
                let start = align_up(self.pos);
                if start >= cap {
                    self.roll()?;
                    continue;
                }
                let take = (rest.len() as u64).min(cap - start) as usize;
                self.pad_to(start)?;
                self.put(&rest[..take])?;
                at.push(Extent(self.vol, start, take as u64));
                rest = &rest[take..];
            }
            if at.len() > 1 {
                self.required |= REQ_SPANNED_BLOBS;
            }
        }
        Ok(Blob { len, crc32c: crc, at })
    }
}

fn check_encoded_input(e: &Encoded, name: &str, depth: usize, parent: Option<u64>) -> NanoResult<u64> {
    let invalid = |m: String| NanoError::InvalidInput(format!("tensor {name}: {m}"));
    if depth > MAX_CORRECTION_DEPTH {
        return Err(invalid(format!("corrections nested deeper than {MAX_CORRECTION_DEPTH}")));
    }
    if e.codec.is_empty() || e.codec.len() > 64 {
        return Err(invalid(format!("codec name {:?}", e.codec)));
    }
    let n = checked_numel(&e.shape, name).map_err(|err| invalid(err.to_string()))?;
    if parent.is_some_and(|p| p != n) {
        return Err(invalid(format!("correction shape {:?} has a different size", e.shape)));
    }
    if let Some(c) = &e.correction {
        check_encoded_input(c, name, depth + 1, Some(n))?;
    }
    Ok(n)
}

fn all_refs(e: &Encoded) -> Vec<&str> {
    let mut v: Vec<&str> = e.shared_refs.iter().map(String::as_str).collect();
    if let Some(c) = &e.correction {
        v.extend(all_refs(c));
    }
    v
}
