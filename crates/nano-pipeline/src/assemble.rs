//! Stage 9: write the `.jng` set.
//!
//! Body tensors are **copied** from the candidate menus (the exact encodings that were
//! measured), embeddings / `lm_head` are encoded by the profile's [`EmbeddingPolicy`], every
//! other tensor (norms, biases) is stored losslessly. Sections: model files (config,
//! tokenizer, license texts, card), license manifest with the provenance record, source
//! references with SHA-256, precision map, optimization history; benchmark results are
//! added by [`reseal`] once the Quality Guard and the benchmark have run (a `.jng` set is
//! immutable, so resealing copies the tensors' encoded bytes into a new set — no
//! re-encoding).

use crate::analyze::{EMBED, HEAD, ModelInfo};
use crate::candidates::{MenuStore, TensorMenu};
use crate::profile::EmbeddingPolicy;
use crate::spec::{LosslessOrRaw, Spec};
use crate::work::WorkDir;
use nano_core::{NanoError, NanoResult};
use nano_genome::scalar::{Rtn, RtnConfig};
use nano_genome::{EncodeCtx, Encoded, TensorCodec, TensorView};
use nano_jng::{JngOptions, JngReader, JngSummary, JngWriter, SectionKind};
use nano_tensor::{SafetensorsModel, TensorSource};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

const ARCHITECTURE_FILES: &[&str] = &["config.json", "generation_config.json"];
const TOKENIZER_FILES: &[&str] = &[
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
    "chat_template.jinja",
];
const LICENSE_PREFIXES: &[&str] = &["LICENSE", "LICENCE", "COPYING", "NOTICE", "USE_POLICY"];
const MAX_MODEL_FILE: u64 = 64 << 20;

/// Precision-map entry of one tensor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Precision {
    pub spec: String,
    pub codec: String,
    pub algorithm: Option<String>,
    pub stored_bytes: u64,
    pub bits: f64,
    /// Relative output error with the calibration Hessian (body tensors).
    pub out_err: Option<f64>,
    pub native: bool,
}

/// Everything the writer needs besides tensors.
#[derive(Debug, Clone, Default)]
pub struct Sections {
    pub license_manifest: serde_json::Value,
    pub source_references: serde_json::Value,
    pub optimization_history: serde_json::Value,
    pub benchmark_results: Option<serde_json::Value>,
    pub manifest: serde_json::Value,
}

/// Encoding of embeddings / `lm_head` under a policy.
pub fn embedding_spec(policy: EmbeddingPolicy, cols: usize) -> Spec {
    match policy {
        EmbeddingPolicy::Lossless => Spec::Lossless,
        EmbeddingPolicy::Int8 => Spec::Rtn { bits: 8, group: if cols.is_multiple_of(64) { 64 } else { 32 }, sym: true },
        EmbeddingPolicy::Int4 => Spec::Rtn { bits: 4, group: 32, sym: true },
    }
}

fn read_model_file(dir: &Path, name: &str) -> NanoResult<Option<Vec<u8>>> {
    let p = dir.join(name);
    if !p.is_file() {
        return Ok(None);
    }
    let len = std::fs::metadata(&p)?.len();
    if len > MAX_MODEL_FILE {
        return Err(NanoError::ResourceExhausted(format!("{}: {len} bytes", p.display())));
    }
    Ok(Some(std::fs::read(p)?))
}

/// License-like files of the model directory, in name order.
pub fn license_files(dir: &Path) -> NanoResult<Vec<String>> {
    let mut v = Vec::new();
    for e in std::fs::read_dir(dir)? {
        let name = e?.file_name().to_string_lossy().into_owned();
        if LICENSE_PREFIXES.iter().any(|p| name.to_ascii_uppercase().starts_with(p)) {
            v.push(name);
        }
    }
    v.sort();
    Ok(v)
}

fn write_model_files(w: &mut JngWriter, dir: &Path) -> NanoResult<()> {
    for n in ARCHITECTURE_FILES {
        if let Some(b) = read_model_file(dir, n)? {
            w.add_named_section(SectionKind::ARCHITECTURE, n, &b)?;
        }
    }
    for n in TOKENIZER_FILES {
        if let Some(b) = read_model_file(dir, n)? {
            w.add_named_section(SectionKind::TOKENIZER, n, &b)?;
        }
    }
    for n in license_files(dir)? {
        if let Some(b) = read_model_file(dir, &n)? {
            w.add_named_section(SectionKind::LICENSE_TEXT, &n, &b)?;
        }
    }
    if let Some(b) = read_model_file(dir, "README.md")? {
        w.add_named_section(SectionKind::MODEL_CARD, "README.md", &b)?;
    }
    Ok(())
}

/// Input width of a weight shape (`[out, in]`).
fn m_cols(shape: &[u64]) -> usize {
    shape.get(1).map_or(0, |&c| c as usize)
}

fn algorithm(enc: &Encoded) -> Option<String> {
    enc.params.get("alg").and_then(|v| v.as_str()).map(str::to_string)
}

fn encode_direct(src: &SafetensorsModel, name: &str, shape: &[u64], spec: &Spec, seed: u64) -> NanoResult<Encoded> {
    let data = src.read_f32(name)?;
    let view = TensorView::new(name, shape, &data)?;
    let ctx = EncodeCtx { seed, ..EncodeCtx::default() };
    let codec: Box<dyn TensorCodec> = match spec {
        Spec::Rtn { bits, group, sym } => Box::new(Rtn { cfg: RtnConfig::new(*bits, *group, *sym) }),
        Spec::Lossless => Box::new(LosslessOrRaw),
        other => other.codec().ok_or_else(|| NanoError::Internal(format!("{}: no direct codec", other.id())))?,
    };
    codec.encode(&view, &ctx)
}

/// Embedding / head encodings are the same for every plan of a run: encode once, keep in
/// `menu/aux_<tensor>_<spec>.jng`.
fn cached_encoding(
    work: &WorkDir,
    src: &SafetensorsModel,
    name: &str,
    shape: &[u64],
    spec: &Spec,
    seed: u64,
) -> NanoResult<Encoded> {
    let safe: String = name.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
    let p = work.path(&format!("menu/aux_{safe}_{}.jng", spec.id()));
    if p.exists() {
        return JngReader::open(&p)?.read_encoded(name);
    }
    let enc = encode_direct(src, name, shape, spec, seed)?;
    let tmp = crate::work::tmp_path(&p);
    let mut w = JngWriter::create(&tmp, JngOptions::default())?;
    w.add_tensor(name, &enc)?;
    w.finish()?;
    std::fs::rename(&tmp, &p)?;
    Ok(enc)
}

/// Write the optimized model: `choice` maps body tensors to menu spec ids.
#[allow(clippy::too_many_arguments)]
pub fn write(
    src: &SafetensorsModel,
    info: &ModelInfo,
    model_dir: &Path,
    work: &WorkDir,
    menu_info: &[TensorMenu],
    choice: &BTreeMap<String, String>,
    embeddings: EmbeddingPolicy,
    sections: &Sections,
    out: &Path,
    seed: u64,
) -> NanoResult<(JngSummary, BTreeMap<String, Precision>)> {
    let mut menus = MenuStore::default();
    let tmp = crate::work::tmp_path(out);
    let mut w = JngWriter::create(&tmp, JngOptions::default())?;
    let mut precision = BTreeMap::new();
    let mut out_errs: BTreeMap<String, Option<f64>> = BTreeMap::new();
    let layer_of: BTreeMap<&str, usize> = info.linears.iter().map(|l| (l.name.as_str(), l.layer)).collect();
    for t in src.tensors() {
        let (enc, spec, native) = if let Some(&layer) = layer_of.get(t.name.as_str()) {
            let id =
                choice.get(&t.name).ok_or_else(|| NanoError::Internal(format!("no encoding chosen for {}", t.name)))?;
            let enc = match menus.encoded(work, layer, &t.name, id)? {
                Some(e) => e,
                // The lossless profile has no menus: encode directly.
                None if id == "lossless" => encode_direct(src, &t.name, &t.shape, &Spec::Lossless, seed)?,
                None => {
                    return Err(NanoError::Internal(format!(
                        "{}: candidate {id} is not in the menu of layer {layer}",
                        t.name
                    )));
                }
            };
            let cand = menu_info.iter().find(|m| m.tensor.name == t.name).and_then(|m| m.get(id));
            out_errs.insert(t.name.clone(), cand.map(|c| c.out_err));
            let native = cand.is_some_and(|c| c.native || c.spec.runtime_native(m_cols(&t.shape)));
            (enc, id.clone(), native)
        } else if !t.dtype.is_float() {
            let enc = Encoded {
                codec: nano_genome::raw::CODEC.into(),
                params: serde_json::json!({ "dtype": t.dtype.safetensors_name() }),
                payload: src.read_bytes(&t.name)?,
                shape: t.shape.clone(),
                shared_refs: Vec::new(),
                correction: None,
            };
            (enc, "raw".into(), false)
        } else {
            let spec = if (t.name == EMBED || t.name == HEAD) && t.shape.len() == 2 {
                embedding_spec(embeddings, t.shape[1] as usize)
            } else {
                Spec::Lossless
            };
            let enc = if spec == Spec::Lossless {
                encode_direct(src, &t.name, &t.shape, &spec, seed)?
            } else {
                cached_encoding(work, src, &t.name, &t.shape, &spec, seed)?
            };
            let native = t.shape.len() == 2 && spec.runtime_native(t.shape[1] as usize);
            (enc, spec.id(), native)
        };
        precision.insert(
            t.name.clone(),
            Precision {
                spec,
                codec: enc.codec.clone(),
                algorithm: algorithm(&enc),
                stored_bytes: enc.stored_bytes(),
                bits: enc.bits_per_weight(),
                out_err: out_errs.get(&t.name).copied().flatten(),
                native,
            },
        );
        w.add_tensor_typed(&t.name, &enc, Some(t.dtype))?;
    }
    write_sections(&mut w, model_dir, &precision, sections)?;
    let summary = w.finish()?;
    std::fs::rename(&tmp, out)?;
    let mut summary = summary;
    summary.volumes = vec![out.to_path_buf()];
    Ok((summary, precision))
}

fn write_sections(
    w: &mut JngWriter,
    model_dir: &Path,
    precision: &BTreeMap<String, Precision>,
    s: &Sections,
) -> NanoResult<()> {
    write_model_files(w, model_dir)?;
    w.add_json_section(SectionKind::LICENSE_MANIFEST, &s.license_manifest)?;
    w.add_json_section(SectionKind::SOURCE_REFERENCES, &s.source_references)?;
    w.add_json_section(SectionKind::PRECISION_MAP, precision)?;
    w.add_json_section(SectionKind::OPTIMIZATION_HISTORY, &s.optimization_history)?;
    w.add_json_section(SectionKind::MODEL_MANIFEST, &s.manifest)?;
    if let Some(b) = &s.benchmark_results {
        w.add_json_section(SectionKind::BENCHMARK_RESULTS, b)?;
    }
    Ok(())
}

/// Copy a written set into `out` with new sections (benchmark, final history): the tensor
/// payloads are copied as encoded, so the result decodes bit-identically.
pub fn reseal(from: &Path, model_dir: &Path, sections: &Sections, out: &Path) -> NanoResult<JngSummary> {
    let r = JngReader::open(from)?;
    let precision: BTreeMap<String, Precision> = match r.read_section_json(SectionKind::PRECISION_MAP, None)? {
        Some(v) => serde_json::from_value(v).map_err(|e| NanoError::Integrity(format!("precision map: {e}")))?,
        None => BTreeMap::new(),
    };
    let tmp = crate::work::tmp_path(out);
    let mut w = JngWriter::create(&tmp, JngOptions::default())?;
    for t in r.tensors() {
        let enc = r.read_encoded(&t.name)?;
        w.add_tensor_typed(&t.name, &enc, t.source_dtype)?;
    }
    write_sections(&mut w, model_dir, &precision, sections)?;
    let mut summary = w.finish()?;
    std::fs::rename(&tmp, out)?;
    summary.volumes = vec![out.to_path_buf()];
    Ok(summary)
}

/// Lossless check: every tensor of `jng` decodes to exactly the source values (bit for bit,
/// at f32 — the bf16 → f32 widening is exact). Returns the number of tensors checked.
pub fn verify_bit_exact(src: &SafetensorsModel, jng: &Path) -> NanoResult<usize> {
    let r = JngReader::open(jng)?;
    let mut n = 0;
    for t in src.tensors() {
        if !t.dtype.is_float() {
            let enc = r.read_encoded(&t.name)?;
            if enc.payload != src.read_bytes(&t.name)? {
                return Err(NanoError::Integrity(format!("{}: raw bytes differ", t.name)));
            }
        } else {
            let a = src.read_f32(&t.name)?;
            let b = r.decode_f32(&t.name)?;
            if a.len() != b.len() || a.iter().zip(&b).any(|(x, y)| x.to_bits() != y.to_bits()) {
                return Err(NanoError::Integrity(format!("{}: decoded values are not bit-exact", t.name)));
            }
        }
        n += 1;
    }
    if r.tensor_count() != n {
        return Err(NanoError::Integrity(format!("{} tensors in the set, {n} in the source", r.tensor_count())));
    }
    Ok(n)
}
