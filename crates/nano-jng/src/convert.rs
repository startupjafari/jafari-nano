//! Converters between safetensors models and `.jng` sets. Both stream tensor by tensor:
//! peak memory is about one tensor (its f32 copy plus its encoded payload).
//!
//! GGUF and ONNX import are out of scope for this version.

use crate::format::{SectionKind, check_file_name};
use crate::reader::JngReader;
use crate::writer::{JngOptions, JngSummary, JngWriter};
use nano_core::{NanoError, NanoResult};
use nano_genome::{EncodeCtx, Encoded, TensorCodec, TensorView};
use nano_tensor::{DType, SafetensorsModel, SafetensorsWriter, TensorInfo, TensorSource};
use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};

/// Model files copied verbatim into sections (others in the directory are ignored).
const ARCHITECTURE_FILES: &[&str] = &["config.json", "generation_config.json"];
const TOKENIZER_FILES: &[&str] = &[
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "vocab.txt",
    "merges.txt",
    "tokenizer.model",
    "chat_template.jinja",
    "chat_template.json",
];
const LICENSE_PREFIXES: &[&str] = &["LICENSE", "LICENCE", "COPYING", "NOTICE", "USE_POLICY"];

/// Options of [`safetensors_to_jng`].
#[derive(Debug, Clone)]
pub struct ConvertOptions {
    pub jng: JngOptions,
    /// Directory to copy config/tokenizer/license files from; defaults to the directory
    /// of the first safetensors file.
    pub model_dir: Option<PathBuf>,
    /// Record SHA-256 of every source safetensors file in `SourceModelReferences` (reads
    /// the source a second time).
    pub hash_sources: bool,
    /// Passed to codecs through [`EncodeCtx`].
    pub target_bits: f32,
    pub seed: u64,
}

impl Default for ConvertOptions {
    fn default() -> Self {
        let ctx = EncodeCtx::default();
        Self {
            jng: JngOptions::default(),
            model_dir: None,
            hash_sources: false,
            target_bits: ctx.target_bits,
            seed: ctx.seed,
        }
    }
}

/// Convert a safetensors model to `.jng`, choosing a codec per tensor with `policy`.
///
/// Floating-point tensors go through the chosen codec; integer/bool tensors are stored
/// as `raw` bytes in their own dtype (codecs work on f32 and would change them).
/// Codecs that need model-wide shared dictionaries are not driven from here: build the
/// `SharedStore` first and use [`JngWriter`] directly.
pub fn safetensors_to_jng(
    src: &SafetensorsModel,
    policy: &dyn Fn(&TensorInfo) -> Box<dyn TensorCodec>,
    out: &Path,
    options: &ConvertOptions,
) -> NanoResult<JngSummary> {
    let model_dir = match &options.model_dir {
        Some(d) => d.clone(),
        None => src.files().first().and_then(|p| p.parent()).map(Path::to_path_buf).unwrap_or_default(),
    };
    let mut w = JngWriter::create(out, options.jng.clone())?;
    let ctx = EncodeCtx { target_bits: options.target_bits, seed: options.seed, ..EncodeCtx::default() };
    let mut precision = serde_json::Map::new();
    let mut codec_use: BTreeMap<String, u64> = BTreeMap::new();
    for info in src.tensors() {
        let enc = if info.dtype.is_float() {
            let data = src.read_f32(&info.name)?;
            let view = TensorView::new(&info.name, &info.shape, &data)?;
            let codec = policy(info);
            let enc = codec.encode(&view, &ctx)?;
            precision.insert(
                info.name.clone(),
                serde_json::json!({"codec": codec.id(), "bits": enc.bits_per_weight(), "lossless": codec.lossless()}),
            );
            *codec_use.entry(codec.id()).or_default() += 1;
            enc
        } else {
            Encoded {
                codec: nano_genome::raw::CODEC.into(),
                params: serde_json::json!({ "dtype": info.dtype.safetensors_name() }),
                payload: src.read_bytes(&info.name)?,
                shape: info.shape.clone(),
                shared_refs: Vec::new(),
                correction: None,
            }
        };
        w.add_tensor_typed(&info.name, &enc, Some(info.dtype))?;
    }

    // Model files, verbatim.
    for name in ARCHITECTURE_FILES {
        if let Some(b) = read_model_file(&model_dir, name)? {
            w.add_named_section(SectionKind::ARCHITECTURE, name, &b)?;
        }
    }
    for name in TOKENIZER_FILES {
        if let Some(b) = read_model_file(&model_dir, name)? {
            w.add_named_section(SectionKind::TOKENIZER, name, &b)?;
        }
    }
    let mut license_texts = Vec::new();
    for name in license_files(&model_dir)? {
        if let Some(b) = read_model_file(&model_dir, &name)? {
            w.add_named_section(SectionKind::LICENSE_TEXT, &name, &b)?;
            license_texts.push(name);
        }
    }
    let card = read_model_file(&model_dir, "README.md")?;
    if let Some(b) = &card {
        w.add_named_section(SectionKind::MODEL_CARD, "README.md", b)?;
    }
    let card_license = card.as_deref().and_then(front_matter_license);
    w.add_json_section(
        SectionKind::LICENSE_MANIFEST,
        &serde_json::json!({
            "license": card_license,
            "source": card_license.as_ref().map(|_| "README.md front matter"),
            "texts": license_texts,
        }),
    )?;

    let mut files = Vec::new();
    for p in src.files() {
        let mut f = serde_json::json!({
            "name": p.file_name().map(|n| n.to_string_lossy().into_owned()),
            "bytes": std::fs::metadata(p)?.len(),
        });
        if options.hash_sources {
            f["sha256"] = serde_json::Value::String(sha256_file(p)?);
        }
        files.push(f);
    }
    w.add_json_section(
        SectionKind::SOURCE_REFERENCES,
        &serde_json::json!({
            "format": "safetensors",
            "files": files,
            "safetensors_metadata": src.metadata(),
        }),
    )?;
    w.add_json_section(SectionKind::PRECISION_MAP, &precision)?;
    let config: Option<serde_json::Value> =
        read_model_file(&model_dir, "config.json")?.and_then(|b| serde_json::from_slice(&b).ok());
    w.add_json_section(
        SectionKind::MODEL_MANIFEST,
        &serde_json::json!({
            "name": model_dir.file_name().map(|n| n.to_string_lossy().into_owned()),
            "source_format": "safetensors",
            "architectures": config.as_ref().and_then(|c| c.get("architectures")).cloned(),
            "model_type": config.as_ref().and_then(|c| c.get("model_type")).cloned(),
            "tensors": src.tensors().len(),
            "logical_params": src.tensors().iter().map(TensorInfo::numel).sum::<u64>(),
            "codecs": codec_use,
            "tool": concat!("nano-jng ", env!("CARGO_PKG_VERSION")),
        }),
    )?;
    w.finish()
}

/// Output element type of [`jng_to_safetensors`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputDType {
    Bf16,
    F32,
    /// The dtype recorded for each tensor in the source model (F32 if none).
    Source,
}

/// Decode a `.jng` set back to one safetensors file. `raw` tensors whose stored dtype is
/// the output dtype are copied byte for byte (bit-exact, NaN payloads included); every
/// other tensor is decoded to f32 and rounded to the output dtype. Integer tensors keep
/// their dtype. Returns the bytes written.
pub fn jng_to_safetensors(reader: &JngReader, out: &Path, dtype: OutputDType) -> NanoResult<u64> {
    let metas = reader.tensors();
    let mut plan = Vec::with_capacity(metas.len());
    for m in &metas {
        let src = m.source_dtype;
        let d = match (dtype, src) {
            (_, Some(s)) if !s.is_float() => s,
            (OutputDType::Bf16, _) => DType::BF16,
            (OutputDType::F32, _) => DType::F32,
            (OutputDType::Source, s) => s.unwrap_or(DType::F32),
        };
        plan.push((m.name.clone(), d, m.shape.clone()));
    }
    let mut metadata = BTreeMap::new();
    if let Some(refs) = reader.read_section_json(SectionKind::SOURCE_REFERENCES, None)?
        && let Some(obj) = refs.get("safetensors_metadata").and_then(|v| v.as_object())
    {
        for (k, v) in obj {
            metadata.insert(k.clone(), v.as_str().map(str::to_string).unwrap_or_else(|| v.to_string()));
        }
    }
    metadata.entry("format".into()).or_insert_with(|| "pt".into());
    let mut w = SafetensorsWriter::create(out, &plan, &metadata)?;
    for (name, d, _) in &plan {
        let enc = reader.read_encoded(name)?;
        let raw_dtype = (enc.codec == nano_genome::raw::CODEC && enc.correction.is_none())
            .then(|| enc.params.get("dtype").and_then(serde_json::Value::as_str))
            .flatten();
        if raw_dtype == Some(d.safetensors_name()) {
            w.write_bytes(name, &enc.payload)?;
        } else if d.is_float() {
            let shared =
                if enc.shared_refs.is_empty() { Default::default() } else { (*reader.shared_store()?).clone() };
            let values = nano_genome::decode(&enc, &shared)?;
            w.write_f32(name, &values)?;
        } else {
            return Err(NanoError::Unsupported(format!(
                "tensor {name}: {d:?} output from codec {} (only raw integer tensors can be restored)",
                enc.codec
            )));
        }
    }
    w.finish()?;
    Ok(std::fs::metadata(out)?.len())
}

/// Write the architecture, tokenizer, license and model-card sections of a set into
/// `dir` under their recorded file names (together with [`jng_to_safetensors`] this
/// rebuilds a loadable Hugging Face model directory). Returns the files written.
pub fn export_model_files(reader: &JngReader, dir: &Path) -> NanoResult<Vec<PathBuf>> {
    let kinds = [SectionKind::ARCHITECTURE, SectionKind::TOKENIZER, SectionKind::LICENSE_TEXT, SectionKind::MODEL_CARD];
    std::fs::create_dir_all(dir)?;
    let mut written = Vec::new();
    for s in reader.sections() {
        let Some(name) = s.name.as_deref() else { continue };
        if !kinds.contains(&s.kind) {
            continue;
        }
        check_file_name(name)?;
        if let Some(bytes) = reader.read_section(s.kind, Some(name))? {
            let p = dir.join(name);
            std::fs::write(&p, bytes)?;
            written.push(p);
        }
    }
    Ok(written)
}

/// A model file, size-capped; `None` if it does not exist.
fn read_model_file(dir: &Path, name: &str) -> NanoResult<Option<Vec<u8>>> {
    let p = dir.join(name);
    if !p.is_file() {
        return Ok(None);
    }
    let f = std::fs::File::open(&p)?;
    let len = f.metadata()?.len();
    if len > crate::reader::MAX_SECTION_BYTES {
        return Err(NanoError::ResourceExhausted(format!("{}: {len} bytes", p.display())));
    }
    let mut buf = Vec::with_capacity(len as usize);
    f.take(crate::reader::MAX_SECTION_BYTES).read_to_end(&mut buf)?;
    Ok(Some(buf))
}

fn license_files(dir: &Path) -> NanoResult<Vec<String>> {
    let mut v = Vec::new();
    if !dir.is_dir() {
        return Ok(v);
    }
    for e in std::fs::read_dir(dir)? {
        let e = e?;
        let name = e.file_name().to_string_lossy().into_owned();
        let upper = name.to_ascii_uppercase();
        if e.path().is_file() && LICENSE_PREFIXES.iter().any(|p| upper.starts_with(p)) && check_file_name(&name).is_ok()
        {
            v.push(name);
        }
    }
    v.sort();
    Ok(v)
}

/// `license:` from a model card's YAML front matter (`---` … `---`), if present.
fn front_matter_license(card: &[u8]) -> Option<String> {
    let text = std::str::from_utf8(card).ok()?;
    let mut lines = text.lines();
    if lines.next()?.trim() != "---" {
        return None;
    }
    for line in lines {
        if line.trim() == "---" {
            break;
        }
        if let Some(v) = line.strip_prefix("license:") {
            let v = v.trim().trim_matches(['"', '\'']);
            if !v.is_empty() {
                return Some(v.to_string());
            }
        }
    }
    None
}

fn sha256_file(p: &Path) -> NanoResult<String> {
    use sha2::{Digest, Sha256};
    let mut f = std::fs::File::open(p)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 8 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(crate::format::hex(&h.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn license_from_front_matter() {
        assert_eq!(
            front_matter_license(b"---\nlibrary_name: x\nlicense: apache-2.0\n---\n# M").as_deref(),
            Some("apache-2.0")
        );
        assert_eq!(front_matter_license(b"# no front matter\nlicense: mit"), None);
        assert_eq!(front_matter_license(b"---\n---\nlicense: mit"), None);
    }
}
