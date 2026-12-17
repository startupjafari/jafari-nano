//! Bounded safetensors reader and streaming writer.
//!
//! Layout: `u64` little-endian header length, UTF-8 JSON header
//! (`{"name": {"dtype", "shape", "data_offsets": [begin, end]}, "__metadata__": {..}}`),
//! then the data section. Every offset is checked against the file size and the declared
//! dtype × shape before anything is read; tensors are read with positioned reads, so a
//! 405B model never has to fit in memory.

use crate::dtype::{DType, from_f32_slice, to_f32_vec};
use crate::io::read_exact_at;
use crate::{TensorSource, numel};
use nano_core::{NanoError, NanoResult};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

/// Headers above this size are refused (real models stay well under 10 MiB).
pub const MAX_HEADER_BYTES: u64 = 100 * 1024 * 1024;
/// `model.safetensors.index.json` above this size is refused (a 100k-tensor index is
/// ~10 MiB).
pub const MAX_INDEX_JSON_BYTES: u64 = 64 << 20;
/// A single read request is capped (bounds allocations on hostile shapes).
pub const MAX_READ_BYTES: u64 = 16 * 1024 * 1024 * 1024;

/// Where one tensor lives.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorInfo {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<u64>,
    /// Index of the shard (file) in [`SafetensorsModel::files`].
    pub shard: usize,
    /// Absolute byte offset of the tensor data in its shard.
    pub offset: u64,
    pub byte_len: u64,
}

impl TensorInfo {
    pub fn numel(&self) -> u64 {
        numel(&self.shape)
    }

    /// `[rows, cols]` view: rows = `shape[0]`, cols = product of the rest (1-D → `[1, n]`).
    pub fn rows_cols(&self) -> (u64, u64) {
        match self.shape.len() {
            0 => (1, 1),
            1 => (1, self.shape[0]),
            _ => (self.shape[0], numel(&self.shape[1..])),
        }
    }
}

#[derive(Deserialize)]
struct RawEntry {
    dtype: String,
    shape: Vec<u64>,
    data_offsets: [u64; 2],
}

#[derive(Debug)]
struct Shard {
    path: PathBuf,
    file: File,
    metadata: BTreeMap<String, String>,
}

/// One model stored as one or more safetensors files.
#[derive(Debug)]
pub struct SafetensorsModel {
    shards: Vec<Shard>,
    tensors: Vec<TensorInfo>,
    by_name: HashMap<String, usize>,
}

impl SafetensorsModel {
    /// Open a `.safetensors` file, or a directory: `model.safetensors.index.json` if present,
    /// otherwise every `*.safetensors` file in name order.
    pub fn open(path: &Path) -> NanoResult<Self> {
        let files = if path.is_dir() {
            let index = path.join("model.safetensors.index.json");
            if index.is_file() { shards_from_index(&index)? } else { shards_in_dir(path)? }
        } else {
            vec![path.to_path_buf()]
        };
        if files.is_empty() {
            return Err(NanoError::NotFound { kind: "safetensors", id: path.display().to_string() });
        }
        Self::open_files(&files)
    }

    /// Open an explicit list of shards.
    pub fn open_files(files: &[PathBuf]) -> NanoResult<Self> {
        let mut shards = Vec::with_capacity(files.len());
        let mut tensors = Vec::new();
        let mut by_name = HashMap::new();
        for (idx, path) in files.iter().enumerate() {
            let (shard, infos) = open_shard(path, idx)?;
            for info in infos {
                if by_name.insert(info.name.clone(), tensors.len()).is_some() {
                    return Err(NanoError::Integrity(format!("tensor {} appears in two shards", info.name)));
                }
                tensors.push(info);
            }
            shards.push(shard);
        }
        Ok(Self { shards, tensors, by_name })
    }

    pub fn files(&self) -> Vec<&Path> {
        self.shards.iter().map(|s| s.path.as_path()).collect()
    }

    /// `__metadata__` of the first shard (where writers put it).
    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.shards[0].metadata
    }

    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    pub fn get(&self, name: &str) -> Option<&TensorInfo> {
        self.by_name.get(name).map(|&i| &self.tensors[i])
    }

    /// Total bytes of tensor data.
    pub fn data_bytes(&self) -> u64 {
        self.tensors.iter().map(|t| t.byte_len).sum()
    }

    /// Total number of elements (parameters) of floating-point tensors.
    pub fn float_params(&self) -> u64 {
        self.tensors.iter().filter(|t| t.dtype.is_float()).map(TensorInfo::numel).sum()
    }

    /// Raw little-endian bytes of a tensor.
    pub fn read_bytes(&self, name: &str) -> NanoResult<Vec<u8>> {
        let t = self.require(name)?;
        self.read_range(t, 0, t.byte_len)
    }

    fn require(&self, name: &str) -> NanoResult<&TensorInfo> {
        self.get(name).ok_or_else(|| NanoError::NotFound { kind: "tensor", id: name.to_string() })
    }

    fn read_range(&self, t: &TensorInfo, rel: u64, len: u64) -> NanoResult<Vec<u8>> {
        if len > MAX_READ_BYTES {
            return Err(NanoError::ResourceExhausted(format!("read of {len} bytes from {}", t.name)));
        }
        let mut buf = vec![0u8; len as usize];
        read_exact_at(&self.shards[t.shard].file, &mut buf, t.offset + rel)?;
        Ok(buf)
    }
}

impl TensorSource for SafetensorsModel {
    fn tensor_infos(&self) -> Vec<TensorInfo> {
        self.tensors.clone()
    }

    fn info(&self, name: &str) -> NanoResult<TensorInfo> {
        self.require(name).cloned()
    }

    fn read_f32(&self, name: &str) -> NanoResult<Vec<f32>> {
        let t = self.require(name)?;
        to_f32_vec(t.dtype, &self.read_range(t, 0, t.byte_len)?)
    }

    fn read_rows_bf16(&self, name: &str, row_start: u64, rows: u64) -> NanoResult<Option<Vec<u16>>> {
        let t = self.require(name)?;
        if t.dtype != DType::BF16 {
            return Ok(None);
        }
        let bytes = self.read_rows_bytes(t, row_start, rows)?;
        Ok(Some(bytes.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect()))
    }

    fn read_rows_f32(&self, name: &str, row_start: u64, rows: u64) -> NanoResult<Vec<f32>> {
        let t = self.require(name)?;
        to_f32_vec(t.dtype, &self.read_rows_bytes(t, row_start, rows)?)
    }
}

impl SafetensorsModel {
    /// Raw bytes of rows `[row_start, row_start + rows)` of `t` viewed as `[shape[0], rest]`.
    fn read_rows_bytes(&self, t: &TensorInfo, row_start: u64, rows: u64) -> NanoResult<Vec<u8>> {
        let name = &t.name;
        let (total_rows, cols) = t.rows_cols();
        let end = row_start
            .checked_add(rows)
            .filter(|&e| e <= total_rows)
            .ok_or_else(|| NanoError::InvalidInput(format!("rows {row_start}+{rows} out of {total_rows} in {name}")))?;
        // Checked: a zero-element tensor may declare a huge row width (`[0, 2^63]` passes the
        // size check because its byte length is 0).
        let overflow = || NanoError::Integrity(format!("{name}: row range of shape {:?} overflows", t.shape));
        let row_bytes = cols.checked_mul(t.dtype.size() as u64).ok_or_else(overflow)?;
        let offset = row_start.checked_mul(row_bytes).ok_or_else(overflow)?;
        let len = (end - row_start).checked_mul(row_bytes).ok_or_else(overflow)?;
        self.read_range(t, offset, len)
    }
}

fn shards_from_index(index: &Path) -> NanoResult<Vec<PathBuf>> {
    #[derive(Deserialize)]
    struct Index {
        weight_map: BTreeMap<String, String>,
    }
    let text = crate::io::read_to_string_capped(index, MAX_INDEX_JSON_BYTES)?;
    let idx: Index =
        serde_json::from_str(&text).map_err(|e| NanoError::Integrity(format!("{}: {e}", index.display())))?;
    let dir = index.parent().unwrap_or(Path::new("."));
    let mut names: Vec<&String> = idx.weight_map.values().collect();
    names.sort();
    names.dedup();
    names
        .into_iter()
        .map(|n| {
            // Shard names come from a downloaded file: never let them escape the directory.
            let p = Path::new(n);
            if p.components().count() != 1 || !matches!(p.components().next(), Some(std::path::Component::Normal(_))) {
                return Err(NanoError::Integrity(format!("shard name {n:?} is not a plain file name")));
            }
            Ok(dir.join(p))
        })
        .collect()
}

fn shards_in_dir(dir: &Path) -> NanoResult<Vec<PathBuf>> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "safetensors") && p.is_file())
        .collect();
    v.sort();
    Ok(v)
}

fn open_shard(path: &Path, shard: usize) -> NanoResult<(Shard, Vec<TensorInfo>)> {
    let file = File::open(path)?;
    let file_len = file.metadata()?.len();
    let bad = |m: String| NanoError::Integrity(format!("{}: {m}", path.display()));
    if file_len < 8 {
        return Err(bad("shorter than the 8-byte header length".into()));
    }
    let mut len_bytes = [0u8; 8];
    read_exact_at(&file, &mut len_bytes, 0)?;
    let header_len = u64::from_le_bytes(len_bytes);
    if header_len > MAX_HEADER_BYTES || 8 + header_len > file_len {
        return Err(bad(format!("header length {header_len} is out of bounds")));
    }
    let mut header = vec![0u8; header_len as usize];
    read_exact_at(&file, &mut header, 8)?;
    let raw: BTreeMap<String, serde_json::Value> =
        serde_json::from_slice(&header).map_err(|e| bad(format!("header JSON: {e}")))?;
    let data_start = 8 + header_len;
    let data_len = file_len - data_start;
    let mut metadata = BTreeMap::new();
    let mut infos = Vec::with_capacity(raw.len());
    for (name, value) in raw {
        if name == "__metadata__" {
            if let Some(obj) = value.as_object() {
                for (k, v) in obj {
                    metadata.insert(k.clone(), v.as_str().map(str::to_string).unwrap_or_else(|| v.to_string()));
                }
            }
            continue;
        }
        let e: RawEntry = serde_json::from_value(value).map_err(|e| bad(format!("tensor {name}: {e}")))?;
        let dtype = DType::from_safetensors(&e.dtype)?;
        let [begin, end] = e.data_offsets;
        let expect = numel(&e.shape).checked_mul(dtype.size() as u64);
        if begin > end || end > data_len || expect != Some(end - begin) {
            return Err(bad(format!("tensor {name}: offsets {begin}..{end} do not match {dtype:?}{:?}", e.shape)));
        }
        infos.push(TensorInfo {
            name,
            dtype,
            shape: e.shape,
            shard,
            offset: data_start + begin,
            byte_len: end - begin,
        });
    }
    infos.sort_by_key(|t| t.offset);
    for w in infos.windows(2) {
        if w[0].offset + w[0].byte_len > w[1].offset {
            return Err(bad(format!("tensors {} and {} overlap", w[0].name, w[1].name)));
        }
    }
    Ok((Shard { path: path.to_path_buf(), file, metadata }, infos))
}

/// Streaming safetensors writer: declare every tensor first (the header needs all offsets),
/// then write the data in declaration order. Memory use is one tensor at a time.
#[derive(Debug)]
pub struct SafetensorsWriter {
    out: BufWriter<File>,
    plan: Vec<(String, DType, Vec<u64>, u64)>,
    next: usize,
    written: u64,
    path: PathBuf,
}

impl SafetensorsWriter {
    /// Create `path` with the given tensors `(name, dtype, shape)` and `__metadata__`.
    pub fn create(
        path: &Path,
        tensors: &[(String, DType, Vec<u64>)],
        metadata: &BTreeMap<String, String>,
    ) -> NanoResult<Self> {
        let mut header = serde_json::Map::new();
        if !metadata.is_empty() {
            header.insert(
                "__metadata__".into(),
                serde_json::to_value(metadata).map_err(|e| NanoError::Internal(e.to_string()))?,
            );
        }
        let mut offset = 0u64;
        let mut plan = Vec::with_capacity(tensors.len());
        for (name, dtype, shape) in tensors {
            let len = numel(shape) * dtype.size() as u64;
            header.insert(
                name.clone(),
                serde_json::json!({"dtype": dtype.safetensors_name(), "shape": shape, "data_offsets": [offset, offset + len]}),
            );
            plan.push((name.clone(), *dtype, shape.clone(), len));
            offset += len;
        }
        let mut bytes = serde_json::to_vec(&header).map_err(|e| NanoError::Internal(e.to_string()))?;
        // Pad the header with spaces to an 8-byte boundary (aligned data, as upstream does).
        while bytes.len() % 8 != 0 {
            bytes.push(b' ');
        }
        let mut out = BufWriter::new(File::create(path)?);
        out.write_all(&(bytes.len() as u64).to_le_bytes())?;
        out.write_all(&bytes)?;
        Ok(Self { out, plan, next: 0, written: 0, path: path.to_path_buf() })
    }

    /// Write the raw bytes of the next declared tensor.
    pub fn write_bytes(&mut self, name: &str, bytes: &[u8]) -> NanoResult<()> {
        let (want, _, _, len) = self
            .plan
            .get(self.next)
            .ok_or_else(|| NanoError::InvalidInput(format!("{name}: all declared tensors are written")))?;
        if want != name || *len != bytes.len() as u64 {
            return Err(NanoError::InvalidInput(format!(
                "expected tensor {want} ({len} bytes), got {name} ({} bytes)",
                bytes.len()
            )));
        }
        self.out.write_all(bytes)?;
        self.written += bytes.len() as u64;
        self.next += 1;
        Ok(())
    }

    /// Write the next declared tensor from f32 values (converted to its declared dtype).
    pub fn write_f32(&mut self, name: &str, values: &[f32]) -> NanoResult<()> {
        let dtype = self.plan.get(self.next).map(|p| p.1).unwrap_or(DType::F32);
        let bytes = from_f32_slice(dtype, values)?;
        self.write_bytes(name, &bytes)
    }

    /// Flush and close; fails if a declared tensor was not written.
    pub fn finish(mut self) -> NanoResult<PathBuf> {
        if self.next != self.plan.len() {
            return Err(NanoError::InvalidInput(format!("{} of {} tensors written", self.next, self.plan.len())));
        }
        self.out.flush()?;
        self.out.get_ref().sync_all()?;
        Ok(self.path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_sample(path: &Path) {
        let tensors = vec![("a".to_string(), DType::F32, vec![2, 3]), ("b".to_string(), DType::BF16, vec![4])];
        let mut meta = BTreeMap::new();
        meta.insert("format".into(), "pt".into());
        let mut w = SafetensorsWriter::create(path, &tensors, &meta).unwrap();
        w.write_f32("a", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        w.write_f32("b", &[0.5, -1.0, 2.0, 8.0]).unwrap();
        w.finish().unwrap();
    }

    #[test]
    fn writer_and_reader_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("m.safetensors");
        write_sample(&p);
        let m = SafetensorsModel::open(&p).unwrap();
        assert_eq!(m.metadata().get("format").map(String::as_str), Some("pt"));
        assert_eq!(m.read_f32("a").unwrap(), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(m.read_rows_f32("a", 1, 1).unwrap(), vec![4.0, 5.0, 6.0]);
        assert_eq!(m.read_f32("b").unwrap(), vec![0.5, -1.0, 2.0, 8.0]);
        assert_eq!(m.float_params(), 10);
        assert!(m.read_rows_f32("a", 1, 2).is_err());
    }

    #[test]
    fn directory_with_index_is_sharded() {
        let dir = tempfile::tempdir().unwrap();
        write_sample(&dir.path().join("model-00001-of-00002.safetensors"));
        let tensors = vec![("c".to_string(), DType::F16, vec![2])];
        let mut w =
            SafetensorsWriter::create(&dir.path().join("model-00002-of-00002.safetensors"), &tensors, &BTreeMap::new())
                .unwrap();
        w.write_f32("c", &[1.0, 2.0]).unwrap();
        w.finish().unwrap();
        std::fs::write(
            dir.path().join("model.safetensors.index.json"),
            r#"{"metadata":{},"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00001-of-00002.safetensors","c":"model-00002-of-00002.safetensors"}}"#,
        )
        .unwrap();
        let m = SafetensorsModel::open(dir.path()).unwrap();
        assert_eq!(m.files().len(), 2);
        assert_eq!(m.read_f32("c").unwrap(), vec![1.0, 2.0]);
        assert_eq!(m.get("c").unwrap().shard, 1);
    }

    #[test]
    fn index_cannot_escape_the_directory() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("model.safetensors.index.json"),
            r#"{"weight_map":{"a":"../evil.safetensors"}}"#,
        )
        .unwrap();
        assert!(SafetensorsModel::open(dir.path()).is_err());
    }

    #[test]
    fn hostile_zero_element_shape_and_huge_index_do_not_panic() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("z.safetensors");
        // Zero elements (valid byte length 0) but a row width of 2^63.
        let header = br#"{"z":{"dtype":"F32","shape":[0,9223372036854775808],"data_offsets":[0,0]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        std::fs::write(&p, &bytes).unwrap();
        let m = SafetensorsModel::open(&p).unwrap();
        assert!(matches!(m.read_rows_f32("z", 0, 0), Err(NanoError::Integrity(_))));

        // An index above the cap is refused before it is read into memory.
        let d = dir.path().join("big");
        std::fs::create_dir_all(&d).unwrap();
        let f = std::fs::File::create(d.join("model.safetensors.index.json")).unwrap();
        f.set_len(MAX_INDEX_JSON_BYTES + 1).unwrap();
        assert!(matches!(SafetensorsModel::open(&d), Err(NanoError::Integrity(_))));
    }

    #[test]
    fn corrupt_files_are_integrity_errors() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("bad.safetensors");
        // Header length larger than the file.
        std::fs::write(&p, [0xff, 0, 0, 0, 0, 0, 0, 0, b'{', b'}']).unwrap();
        assert!(matches!(SafetensorsModel::open(&p), Err(NanoError::Integrity(_))));
        // Offsets that do not match dtype × shape.
        let header = br#"{"x":{"dtype":"F32","shape":[4],"data_offsets":[0,8]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes.extend_from_slice(&[0u8; 8]);
        std::fs::write(&p, &bytes).unwrap();
        assert!(matches!(SafetensorsModel::open(&p), Err(NanoError::Integrity(_))));
        // Truncated data section.
        let header = br#"{"x":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes.extend_from_slice(&[0u8; 8]);
        std::fs::write(&p, &bytes).unwrap();
        assert!(matches!(SafetensorsModel::open(&p), Err(NanoError::Integrity(_))));
    }

    #[test]
    fn writer_refuses_out_of_order_tensors() {
        let dir = tempfile::tempdir().unwrap();
        let tensors = vec![("a".to_string(), DType::F32, vec![1]), ("b".to_string(), DType::F32, vec![1])];
        let mut w = SafetensorsWriter::create(&dir.path().join("x.safetensors"), &tensors, &BTreeMap::new()).unwrap();
        assert!(w.write_f32("b", &[1.0]).is_err());
        w.write_f32("a", &[1.0]).unwrap();
        assert!(w.finish().is_err());
    }
}
