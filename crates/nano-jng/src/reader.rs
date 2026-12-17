//! `.jng` reader: opening reads only the headers, the footers and the index; tensors and
//! sections are fetched on demand with positioned reads (safe for concurrent use).

use crate::format::{
    FOOTER_LEN, Footer, HEADER_LEN, Header, MAX_HEADER_LEN, SectionKind, check_required, hex, volume_path,
};
use crate::index::{Blob, EncodedEntry, Extent, Index, MAX_INDEX_BYTES, VolumeBounds};
use nano_core::{NanoError, NanoResult};
use nano_genome::{Encoded, SharedBlob, SharedStore};
use nano_tensor::io::read_exact_at;
use nano_tensor::{DType, TensorInfo, TensorSource};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// One read of a blob is capped (bounds allocations on hostile lengths).
pub const MAX_BLOB_READ_BYTES: u64 = 16 * 1024 * 1024 * 1024;
/// Non-tensor sections (tokenizer files, licenses, configs) are capped at this size.
pub const MAX_SECTION_BYTES: u64 = 256 * 1024 * 1024;
/// JSON sections parsed by [`JngReader::read_section_json`] are capped at this size.
pub const MAX_JSON_SECTION_BYTES: u64 = 64 * 1024 * 1024;

/// Listing entry of a tensor (no payload is read to build it).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TensorMeta {
    pub name: String,
    pub codec: String,
    pub params: serde_json::Value,
    pub shape: Vec<u64>,
    pub source_dtype: Option<DType>,
    /// Payload bytes, nested corrections included.
    pub payload_bytes: u64,
    /// Payload + params + codec name of the tensor and its corrections — the same
    /// accounting as `Encoded::stored_bytes`.
    pub stored_bytes: u64,
    /// `stored_bytes × 8 / numel` (without shared dictionaries).
    pub effective_bits: f64,
    /// Number of nested corrections (0 = none).
    pub corrections: usize,
    pub shared_refs: Vec<String>,
}

/// Listing entry of a section.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SectionMeta {
    pub kind: SectionKind,
    pub kind_name: String,
    pub name: Option<String>,
    pub required: bool,
    /// `false` for kinds this build does not know (they are skipped, never interpreted).
    pub known: bool,
    pub bytes: u64,
}

/// One damaged item found by [`JngReader::verify`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Damage {
    /// `tensor <name>`, `tensor <name> correction 1`, `section tokenizer/tokenizer.json`,
    /// `shared <id>` or `set digest`.
    pub item: String,
    pub message: String,
}

/// Result of a full verification pass.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct VerifyReport {
    pub bytes_read: u64,
    pub blobs_checked: usize,
    pub digest_ok: bool,
    pub damaged: Vec<Damage>,
}

impl VerifyReport {
    pub fn is_ok(&self) -> bool {
        self.damaged.is_empty() && self.digest_ok
    }

    /// `Ok` or an `Integrity` error listing every damaged item.
    pub fn into_result(self) -> NanoResult<Self> {
        if self.is_ok() {
            return Ok(self);
        }
        let list: Vec<String> = self.damaged.iter().map(|d| format!("{}: {}", d.item, d.message)).collect();
        Err(NanoError::Integrity(list.join("; ")))
    }
}

#[derive(Debug)]
struct Volume {
    path: PathBuf,
    file: File,
    len: u64,
}

/// An open `.jng` set.
#[derive(Debug)]
pub struct JngReader {
    volumes: Vec<Volume>,
    footer: Footer,
    header_minor: u16,
    index: Index,
    by_name: HashMap<String, usize>,
    shared_cache: Mutex<Option<Arc<SharedStore>>>,
}

impl JngReader {
    /// Open the set whose first volume is `path` (`model.jng`); further volumes are
    /// `model.jng.001`, … Reads only headers, footers and the index.
    pub fn open(path: &Path) -> NanoResult<Self> {
        let (v0, h0, f0) = open_volume(path, 0)?;
        let mut volumes = vec![v0];
        let mut header_lens = vec![u64::from(h0.header_len)];
        for i in 1..f0.volume_count {
            let p = volume_path(path, i);
            if !p.is_file() {
                return Err(NanoError::Integrity(format!(
                    "volume {i} of {} ({}) is missing",
                    f0.volume_count,
                    p.display()
                )));
            }
            let (v, h, f) = open_volume(&p, i)?;
            if h.set_uuid != h0.set_uuid || f.set_uuid != f0.set_uuid {
                return Err(NanoError::Integrity(format!("{}: belongs to another .jng set", p.display())));
            }
            if (Footer { volume_index: 0, ..f }) != f0 {
                return Err(NanoError::Integrity(format!("{}: footer disagrees with volume 0", p.display())));
            }
            header_lens.push(u64::from(h.header_len));
            volumes.push(v);
        }
        if h0.set_uuid != f0.set_uuid {
            return Err(NanoError::Integrity(format!("{}: header and footer set UUIDs differ", path.display())));
        }
        let last = volumes.len() - 1;
        let last_len = volumes[last].len;
        let index_end = f0.index_offset.checked_add(f0.index_len).and_then(|e| e.checked_add(FOOTER_LEN));
        if f0.index_len > MAX_INDEX_BYTES || f0.index_offset < header_lens[last] || index_end != Some(last_len) {
            return Err(NanoError::Integrity(format!(
                "index {}+{} does not fit the last volume of {last_len} bytes",
                f0.index_offset, f0.index_len
            )));
        }
        let mut raw = vec![0u8; f0.index_len as usize];
        read_at(&volumes[last], &mut raw, f0.index_offset)?;
        if crc32c::crc32c(&raw) != f0.index_crc32c {
            return Err(NanoError::Integrity("index checksum mismatch".into()));
        }
        let index: Index =
            serde_json::from_slice(&raw).map_err(|e| NanoError::Integrity(format!("index JSON: {e}")))?;
        drop(raw);
        // Volume lengths recorded at write time must match the files (catches truncation
        // of a middle volume that kept its footer, and appended garbage).
        for (i, (&want, v)) in index.volumes.iter().zip(&volumes).enumerate() {
            if want != v.len {
                return Err(NanoError::Integrity(format!("volume {i} is {} bytes, the index says {want}", v.len)));
            }
        }
        let bounds: Vec<VolumeBounds> = volumes
            .iter()
            .enumerate()
            .map(|(i, v)| VolumeBounds {
                data_start: header_lens[i],
                data_end: if i == last { f0.index_offset } else { v.len - FOOTER_LEN },
            })
            .collect();
        index.validate(&bounds)?;
        let by_name = index.tensors.iter().enumerate().map(|(i, t)| (t.name.clone(), i)).collect();
        Ok(Self { volumes, footer: f0, header_minor: h0.version_minor, index, by_name, shared_cache: Mutex::new(None) })
    }

    pub fn volume_paths(&self) -> Vec<&Path> {
        self.volumes.iter().map(|v| v.path.as_path()).collect()
    }

    /// Format version `(major, minor)` of the file.
    pub fn version(&self) -> (u16, u16) {
        (self.footer.version_major, self.footer.version_minor.max(self.header_minor))
    }

    pub fn set_uuid(&self) -> String {
        hex(&self.footer.set_uuid)
    }

    /// Recorded whole-set SHA-256 (checked by [`Self::verify`], not by `open`).
    pub fn set_digest(&self) -> String {
        hex(&self.footer.set_digest)
    }

    pub fn required_features(&self) -> u64 {
        self.footer.required_features
    }

    pub fn optional_features(&self) -> u64 {
        self.footer.optional_features
    }

    /// Writer tool recorded in the index.
    pub fn writer(&self) -> &str {
        &self.index.writer
    }

    /// All bytes of all volumes.
    pub fn total_bytes(&self) -> u64 {
        self.volumes.iter().map(|v| v.len).sum()
    }

    pub fn tensor_count(&self) -> usize {
        self.index.tensors.len()
    }

    /// Sum of the logical element counts of all tensors.
    pub fn logical_params(&self) -> u64 {
        self.index.tensors.iter().map(|t| nano_tensor::numel(&t.enc.shape)).sum()
    }

    /// TD-048: all bytes of the set × 8 / logical parameters.
    pub fn effective_bits_per_param(&self) -> f64 {
        self.total_bytes() as f64 * 8.0 / self.logical_params().max(1) as f64
    }

    /// Every tensor, in write order.
    pub fn tensors(&self) -> Vec<TensorMeta> {
        self.index.tensors.iter().map(|t| meta_of(&t.name, t.source_dtype.as_deref(), &t.enc)).collect()
    }

    pub fn tensor(&self, name: &str) -> NanoResult<TensorMeta> {
        let t = &self.index.tensors[self.position(name)?];
        Ok(meta_of(&t.name, t.source_dtype.as_deref(), &t.enc))
    }

    /// Every section, unknown kinds included (flagged `known: false`).
    pub fn sections(&self) -> Vec<SectionMeta> {
        self.index
            .sections
            .iter()
            .map(|s| SectionMeta {
                kind: s.kind,
                kind_name: s.kind.name(),
                name: s.name.clone(),
                required: s.required,
                known: s.kind.is_known(),
                bytes: s.blob.len,
            })
            .collect()
    }

    /// Bytes of the section `(kind, name)`, checksum-verified; `None` if absent.
    pub fn read_section(&self, kind: SectionKind, name: Option<&str>) -> NanoResult<Option<Vec<u8>>> {
        let Some(s) = self.index.sections.iter().find(|s| s.kind == kind && s.name.as_deref() == name) else {
            return Ok(None);
        };
        let label = section_label(kind, name);
        if s.blob.len > MAX_SECTION_BYTES {
            return Err(NanoError::ResourceExhausted(format!("{label}: {} bytes", s.blob.len)));
        }
        self.read_blob(&s.blob, &label).map(Some)
    }

    /// A JSON section parsed into a value (size-capped); `None` if absent.
    pub fn read_section_json(&self, kind: SectionKind, name: Option<&str>) -> NanoResult<Option<serde_json::Value>> {
        let found = self.index.sections.iter().find(|s| s.kind == kind && s.name.as_deref() == name);
        if found.is_some_and(|s| s.blob.len > MAX_JSON_SECTION_BYTES) {
            return Err(NanoError::ResourceExhausted(format!("{}: JSON over 64 MiB", section_label(kind, name))));
        }
        match self.read_section(kind, name)? {
            None => Ok(None),
            Some(b) => serde_json::from_slice(&b)
                .map(Some)
                .map_err(|e| NanoError::Integrity(format!("{}: {e}", section_label(kind, name)))),
        }
    }

    /// The encoded tensor with its payload and the payloads of all nested corrections,
    /// each checksum-verified.
    pub fn read_encoded(&self, name: &str) -> NanoResult<Encoded> {
        let t = &self.index.tensors[self.position(name)?];
        self.load_encoded(&t.enc, &format!("tensor {name}"), 0)
    }

    /// All shared dictionaries (loaded once, then cached).
    pub fn shared_store(&self) -> NanoResult<Arc<SharedStore>> {
        let mut guard = self.shared_cache.lock().map_err(|_| NanoError::Internal("shared cache poisoned".into()))?;
        if let Some(s) = guard.as_ref() {
            return Ok(Arc::clone(s));
        }
        let mut store = SharedStore::default();
        for s in &self.index.shared {
            if s.blob.len > MAX_SECTION_BYTES * 4 {
                return Err(NanoError::ResourceExhausted(format!("shared {}: {} bytes", s.id, s.blob.len)));
            }
            let data = self.read_blob(&s.blob, &format!("shared {}", s.id))?;
            store.blobs.insert(s.id.clone(), SharedBlob { kind: s.kind.clone(), params: s.params.clone(), data });
        }
        let store = Arc::new(store);
        *guard = Some(Arc::clone(&store));
        Ok(store)
    }

    /// Decode one tensor to f32 through `nano_genome::decode`.
    pub fn decode_f32(&self, name: &str) -> NanoResult<Vec<f32>> {
        let enc = self.read_encoded(name)?;
        let needs_shared = !all_refs_empty(&enc);
        let shared = if needs_shared { self.shared_store()? } else { Arc::new(SharedStore::default()) };
        nano_genome::decode(&enc, &shared)
    }

    /// Read every byte once: recompute the whole-set SHA-256 and the CRC-32C of every
    /// section, shared dictionary, tensor payload and correction. Reports every damaged
    /// item by name; only I/O failures are returned as `Err`.
    pub fn verify(&self) -> NanoResult<VerifyReport> {
        // Every extent of every blob, tagged with its blob, sorted by position.
        let mut labels: Vec<String> = Vec::new();
        let mut blobs: Vec<&Blob> = Vec::new();
        for s in &self.index.sections {
            labels.push(section_label(s.kind, s.name.as_deref()));
            blobs.push(&s.blob);
        }
        for s in &self.index.shared {
            labels.push(format!("shared {}", s.id));
            blobs.push(&s.blob);
        }
        for t in &self.index.tensors {
            let mut e = Some(&t.enc);
            let mut depth = 0;
            while let Some(x) = e {
                labels.push(if depth == 0 {
                    format!("tensor {}", t.name)
                } else {
                    format!("tensor {} correction {depth}", t.name)
                });
                blobs.push(&x.blob);
                e = x.correction.as_deref();
                depth += 1;
            }
        }
        let mut extents: Vec<(Extent, usize)> =
            blobs.iter().enumerate().flat_map(|(i, b)| b.at.iter().map(move |&e| (e, i))).collect();
        extents.sort_by_key(|(e, _)| (e.0, e.1));
        let mut crcs = vec![0u32; blobs.len()];

        let mut hasher = Sha256::new();
        let mut buf = vec![0u8; 8 << 20];
        let mut bytes_read = 0u64;
        let mut next = 0usize; // first extent that may still intersect the current chunk
        for (vi, v) in self.volumes.iter().enumerate() {
            let end = v.len - FOOTER_LEN;
            let mut pos = 0u64;
            while pos < end {
                let n = (end - pos).min(buf.len() as u64) as usize;
                read_at(v, &mut buf[..n], pos)?;
                hasher.update(&buf[..n]);
                let chunk_end = pos + n as u64;
                let mut k = next;
                while let Some(&(Extent(ev, eo, el), bi)) = extents.get(k) {
                    if (ev as usize, eo) >= (vi, chunk_end) {
                        break;
                    }
                    if ev as usize == vi {
                        let (s, e) = (eo.max(pos), (eo + el).min(chunk_end));
                        if s < e {
                            crcs[bi] = crc32c::crc32c_append(crcs[bi], &buf[(s - pos) as usize..(e - pos) as usize]);
                        }
                    }
                    k += 1;
                }
                while extents.get(next).is_some_and(|&(Extent(ev, eo, el), _)| {
                    (ev as usize) < vi || (ev as usize == vi && eo + el <= chunk_end)
                }) {
                    next += 1;
                }
                bytes_read += n as u64;
                pos = chunk_end;
            }
        }
        let digest: [u8; 32] = hasher.finalize().into();
        let mut damaged: Vec<Damage> = blobs
            .iter()
            .zip(&crcs)
            .zip(&labels)
            .filter(|((b, crc), _)| b.crc32c != **crc)
            .map(|((b, crc), label)| Damage {
                item: label.clone(),
                message: format!("CRC-32C {crc:08x}, recorded {:08x}", b.crc32c),
            })
            .collect();
        let digest_ok = digest == self.footer.set_digest;
        if !digest_ok {
            damaged.push(Damage {
                item: "set digest".into(),
                message: format!("SHA-256 {}, recorded {}", hex(&digest), hex(&self.footer.set_digest)),
            });
        }
        Ok(VerifyReport { bytes_read, blobs_checked: blobs.len(), digest_ok, damaged })
    }

    fn position(&self, name: &str) -> NanoResult<usize> {
        self.by_name.get(name).copied().ok_or_else(|| NanoError::NotFound { kind: "tensor", id: name.to_string() })
    }

    fn load_encoded(&self, e: &EncodedEntry, label: &str, depth: usize) -> NanoResult<Encoded> {
        let own_label = if depth == 0 { label.to_string() } else { format!("{label} correction {depth}") };
        let payload = self.read_blob(&e.blob, &own_label)?;
        let correction = match &e.correction {
            Some(c) => Some(Box::new(self.load_encoded(c, label, depth + 1)?)),
            None => None,
        };
        Ok(Encoded {
            codec: e.codec.clone(),
            params: e.params.clone(),
            payload,
            shape: e.shape.clone(),
            shared_refs: e.shared_refs.clone(),
            correction,
        })
    }

    /// Read a whole blob and check its CRC-32C.
    fn read_blob(&self, b: &Blob, label: &str) -> NanoResult<Vec<u8>> {
        if b.len > MAX_BLOB_READ_BYTES {
            return Err(NanoError::ResourceExhausted(format!("{label}: read of {} bytes", b.len)));
        }
        let mut out = vec![0u8; b.len as usize];
        let mut at = 0usize;
        for &Extent(vol, off, len) in &b.at {
            read_at(&self.volumes[vol as usize], &mut out[at..at + len as usize], off)?;
            at += len as usize;
        }
        if crc32c::crc32c(&out) != b.crc32c {
            return Err(NanoError::Integrity(format!("{label}: checksum mismatch (the payload is damaged)")));
        }
        Ok(out)
    }

    /// Bytes `[rel, rel + len)` of a blob, unchecked (a partial read cannot verify the
    /// blob's CRC; callers that need it use whole reads or [`Self::verify`]).
    fn read_blob_range(&self, b: &Blob, rel: u64, len: u64) -> NanoResult<Vec<u8>> {
        if rel.checked_add(len).is_none_or(|e| e > b.len) || len > MAX_BLOB_READ_BYTES {
            return Err(NanoError::InvalidInput(format!("range {rel}+{len} of a {}-byte blob", b.len)));
        }
        let mut out = vec![0u8; len as usize];
        let (mut blob_pos, mut done) = (0u64, 0u64);
        for &Extent(vol, off, elen) in &b.at {
            let (s, e) = (rel.max(blob_pos), (rel + len).min(blob_pos + elen));
            if s < e {
                let dst = &mut out[done as usize..(done + e - s) as usize];
                read_at(&self.volumes[vol as usize], dst, off + (s - blob_pos))?;
                done += e - s;
            }
            blob_pos += elen;
        }
        Ok(out)
    }
}

impl TensorSource for JngReader {
    /// `dtype` is the source dtype when recorded, else F32 (what decoding yields);
    /// `shard`/`offset` locate the first payload extent, `byte_len` is the payload size.
    fn tensor_infos(&self) -> Vec<TensorInfo> {
        self.index.tensors.iter().map(info_of).collect()
    }

    fn info(&self, name: &str) -> NanoResult<TensorInfo> {
        Ok(info_of(&self.index.tensors[self.position(name)?]))
    }

    fn read_f32(&self, name: &str) -> NanoResult<Vec<f32>> {
        self.decode_f32(name)
    }

    /// `raw` tensors without corrections read only the requested rows (unchecked: see
    /// `read_blob_range`); every other codec decodes the whole tensor and slices it.
    fn read_rows_f32(&self, name: &str, row_start: u64, rows: u64) -> NanoResult<Vec<f32>> {
        let t = &self.index.tensors[self.position(name)?];
        let (total_rows, cols) = match t.enc.shape.len() {
            0 => (1, 1),
            1 => (1, t.enc.shape[0]),
            _ => (t.enc.shape[0], nano_tensor::numel(&t.enc.shape[1..])),
        };
        let end = row_start
            .checked_add(rows)
            .filter(|&e| e <= total_rows)
            .ok_or_else(|| NanoError::InvalidInput(format!("rows {row_start}+{rows} out of {total_rows} in {name}")))?;
        if t.enc.codec == nano_genome::raw::CODEC && t.enc.correction.is_none() {
            let dtype = t
                .enc
                .params
                .get("dtype")
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| NanoError::Integrity(format!("tensor {name}: raw without dtype")))
                .and_then(|d| DType::from_safetensors(d).map_err(|e| NanoError::Integrity(e.to_string())))?;
            let row_bytes = cols * dtype.size() as u64;
            if row_bytes * total_rows != t.enc.blob.len {
                return Err(NanoError::Integrity(format!("tensor {name}: payload size does not match its shape")));
            }
            let bytes = self.read_blob_range(&t.enc.blob, row_start * row_bytes, (end - row_start) * row_bytes)?;
            return nano_tensor::to_f32_vec(dtype, &bytes);
        }
        let all = self.decode_f32(name)?;
        Ok(all[(row_start * cols) as usize..(end * cols) as usize].to_vec())
    }
}

fn info_of(t: &crate::index::TensorEntry) -> TensorInfo {
    let first = t.enc.blob.at.first().copied().unwrap_or(Extent(0, 0, 0));
    TensorInfo {
        name: t.name.clone(),
        dtype: t.source_dtype.as_deref().and_then(|d| DType::from_safetensors(d).ok()).unwrap_or(DType::F32),
        shape: t.enc.shape.clone(),
        shard: first.0 as usize,
        offset: first.1,
        byte_len: t.enc.blob.len,
    }
}

fn meta_of(name: &str, source_dtype: Option<&str>, e: &EncodedEntry) -> TensorMeta {
    let (mut payload, mut stored, mut corrections) = (0u64, 0u64, 0usize);
    let mut cur = Some(e);
    while let Some(x) = cur {
        payload += x.blob.len;
        stored += x.blob.len + x.params.to_string().len() as u64 + x.codec.len() as u64;
        cur = x.correction.as_deref();
        if cur.is_some() {
            corrections += 1;
        }
    }
    let numel = nano_tensor::numel(&e.shape).max(1);
    TensorMeta {
        name: name.to_string(),
        codec: e.codec.clone(),
        params: e.params.clone(),
        shape: e.shape.clone(),
        source_dtype: source_dtype.and_then(|d| DType::from_safetensors(d).ok()),
        payload_bytes: payload,
        stored_bytes: stored,
        effective_bits: stored as f64 * 8.0 / numel as f64,
        corrections,
        shared_refs: e.shared_refs.clone(),
    }
}

fn all_refs_empty(e: &Encoded) -> bool {
    e.shared_refs.is_empty() && e.correction.as_deref().is_none_or(all_refs_empty)
}

fn section_label(kind: SectionKind, name: Option<&str>) -> String {
    match name {
        Some(n) => format!("section {}/{n}", kind.name()),
        None => format!("section {}", kind.name()),
    }
}

fn read_at(v: &Volume, buf: &mut [u8], offset: u64) -> NanoResult<()> {
    read_exact_at(&v.file, buf, offset).map_err(|e| {
        if e.kind() == std::io::ErrorKind::UnexpectedEof {
            NanoError::Integrity(format!("{}: unexpected end of file (truncated?)", v.path.display()))
        } else {
            e.into()
        }
    })
}

/// Open one volume and parse its header and footer.
fn open_volume(path: &Path, index: u32) -> NanoResult<(Volume, Header, Footer)> {
    let file = File::open(path)?;
    let len = file.metadata()?.len();
    let what = path.display().to_string();
    let v = Volume { path: path.to_path_buf(), file, len };
    if len < HEADER_LEN + FOOTER_LEN {
        return Err(NanoError::Integrity(format!("{what}: {len} bytes is too short for a .jng volume")));
    }
    let mut hb = [0u8; HEADER_LEN as usize];
    read_at(&v, &mut hb, 0)?;
    let h = Header::decode(&hb, &what)?;
    let mut fb = [0u8; FOOTER_LEN as usize];
    read_at(&v, &mut fb, len - FOOTER_LEN)?;
    let f = Footer::decode(&fb, &what)?;
    check_required(h.required_features | f.required_features, &what)?;
    if h.volume_index != index || f.volume_index != index {
        return Err(NanoError::Integrity(format!(
            "{what}: is volume {}/{} but was opened as volume {index}",
            h.volume_index, f.volume_index
        )));
    }
    if u64::from(h.header_len) > MAX_HEADER_LEN || u64::from(h.header_len) + FOOTER_LEN > len {
        return Err(NanoError::Integrity(format!("{what}: header length {} does not fit", h.header_len)));
    }
    Ok((v, h, f))
}
