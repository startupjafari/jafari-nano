//! The streaming merge driver.
//!
//! One tensor at a time: read it from every input (f32), compute, convert to the output
//! dtype, write, forget. Peak memory is about `(models + 2) × largest tensor × 4 bytes`,
//! independent of model size. The output is built in a sibling staging directory
//! (`<out>.partial`), validated, and only then renamed into place — a failed or invalid
//! merge leaves no model behind (ТЗ-3 §10: never produce a broken model).
//!
//! Before any weight is read the inputs go through [`crate::analysis`]: a method the
//! report does not allow is refused with the blockers as the reason.

use crate::analysis::{AnalyzeOptions, CompatibilityReport, MethodKind, analyze_with};
use crate::methods::{add_scaled, dare_drop, linear, sign_consensus, slerp, to_task_vectors, trim_to_density};
use crate::model::FusionModel;
use crate::names::{Family, family, layer_index, with_layer_index};
use crate::provenance::{
    FileHash, InputRecord, PROVENANCE_FILE, PROVENANCE_FORMAT, Provenance, TOOL, hash_model_files, sha256_file, utc_now,
};
use crate::schedule::Scheduled;
use crate::stats::{Rng, norm, require_finite, tensor_seed};
use crate::validate::{TensorMergeStat, ValidationReport, validate_output};
use nano_core::{NanoError, NanoResult};
use nano_tensor::{DType, SafetensorsWriter, TensorSource, from_f32_slice, to_f32_vec};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Files copied from the tokenizer donor (generation_config follows the donor's special
/// tokens, so it travels with them).
pub const TOKENIZER_FILES: &[&str] = &[
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
    "added_tokens.json",
    "chat_template.jinja",
    "chat_template.json",
    "generation_config.json",
];
/// Default maximum shard size (Hugging Face uses 5 GB; smaller shards suit 4–16 GiB RAM
/// machines that copy or hash them).
pub const DEFAULT_MAX_SHARD_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const STAGING_MARKER: &str = ".jafari-fusion-staging";
/// Copied files above this size are refused (a tokenizer is tens of MiB at most).
const MAX_AUX_FILE_BYTES: u64 = 256 * 1024 * 1024;

/// A block range of one input for layer stacking: blocks `[start, end)` of `inputs[model]`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerSlice {
    pub model: usize,
    pub start: u64,
    pub end: u64,
}

fn yes() -> bool {
    true
}
fn one() -> Scheduled {
    Scheduled::constant(1.0)
}

/// A merge method with its parameters. Weights/λ lists have one entry per input (in
/// `MergeSpec::inputs` order, the base excluded).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "method", rename_all = "snake_case")]
pub enum MergeMethod {
    Linear {
        weights: Vec<Scheduled>,
        #[serde(default = "yes")]
        normalize: bool,
    },
    /// `inputs[0]` at t = 0, `inputs[1]` at t = 1.
    Slerp {
        t: Scheduled,
    },
    TaskArithmetic {
        lambdas: Vec<Scheduled>,
    },
    Ties {
        weights: Vec<Scheduled>,
        density: Scheduled,
        #[serde(default = "one")]
        lambda: Scheduled,
    },
    /// DARE; with `ties: true` — DARE-TIES.
    Dare {
        weights: Vec<Scheduled>,
        drop: Scheduled,
        #[serde(default = "one")]
        lambda: Scheduled,
        #[serde(default)]
        ties: bool,
    },
    /// Layer stacking (frankenmerge). Non-layer tensors (embeddings, final norm, LM head)
    /// come from `inputs[non_layer_from]`.
    Passthrough {
        slices: Vec<LayerSlice>,
        #[serde(default)]
        non_layer_from: usize,
    },
}

impl MergeMethod {
    pub fn kind(&self) -> MethodKind {
        match self {
            MergeMethod::Linear { .. } => MethodKind::Linear,
            MergeMethod::Slerp { .. } => MethodKind::Slerp,
            MergeMethod::TaskArithmetic { .. } => MethodKind::TaskArithmetic,
            MergeMethod::Ties { .. } => MethodKind::Ties,
            MergeMethod::Dare { ties: false, .. } => MethodKind::Dare,
            MergeMethod::Dare { ties: true, .. } => MethodKind::DareTies,
            MergeMethod::Passthrough { .. } => MethodKind::Passthrough,
        }
    }
}

/// Whose tokenizer (and special-token ids) the output gets.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TokenizerDonor {
    /// The base when there is one; `non_layer_from` for passthrough; else `inputs[0]`.
    #[default]
    Auto,
    Base,
    Input(usize),
}

fn default_shard() -> u64 {
    DEFAULT_MAX_SHARD_BYTES
}

/// A complete, serializable merge recipe.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MergeSpec {
    pub inputs: Vec<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base: Option<PathBuf>,
    pub method: MergeMethod,
    #[serde(default)]
    pub seed: u64,
    #[serde(default)]
    pub tokenizer_donor: TokenizerDonor,
    /// Output dtype for float tensors; default — the reference model's dtype per tensor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_dtype: Option<DType>,
    #[serde(default = "default_shard")]
    pub max_shard_bytes: u64,
}

impl MergeSpec {
    pub fn new(inputs: Vec<PathBuf>, base: Option<PathBuf>, method: MergeMethod) -> Self {
        Self {
            inputs,
            base,
            method,
            seed: 0,
            tokenizer_donor: TokenizerDonor::Auto,
            output_dtype: None,
            max_shard_bytes: DEFAULT_MAX_SHARD_BYTES,
        }
    }

    /// Check parameters without touching the files.
    pub fn validate(&self) -> NanoResult<()> {
        let n = self.inputs.len();
        let bad = |m: String| Err(NanoError::InvalidInput(m));
        if n == 0 {
            return bad("merge needs at least one input".into());
        }
        let per_input = |what: &str, v: &[Scheduled], lo: f64, hi: f64| -> NanoResult<()> {
            if v.len() != n {
                return Err(NanoError::InvalidInput(format!("{what}: {} values for {n} inputs", v.len())));
            }
            for (i, s) in v.iter().enumerate() {
                s.validate(&format!("{what}[{i}]"), lo, hi)?;
            }
            Ok(())
        };
        let need_base = MethodKind::NEED_BASE.contains(&self.method.kind());
        if need_base && self.base.is_none() {
            return bad(format!("{} needs a base model", self.method.kind().as_str()));
        }
        if !need_base && self.base.is_some() {
            return bad(format!("{} does not use a base model", self.method.kind().as_str()));
        }
        match &self.method {
            MergeMethod::Linear { weights, .. } => {
                if n < 2 {
                    return bad("linear merge needs at least two inputs".into());
                }
                per_input("weights", weights, -100.0, 100.0)?;
            }
            MergeMethod::Slerp { t } => {
                if n != 2 {
                    return bad(format!("SLERP needs exactly two inputs, got {n}"));
                }
                t.validate("t", 0.0, 1.0)?;
            }
            MergeMethod::TaskArithmetic { lambdas } => per_input("lambdas", lambdas, -10.0, 10.0)?,
            MergeMethod::Ties { weights, density, lambda } => {
                per_input("weights", weights, 0.0, 100.0)?;
                density.validate("density", 0.0, 1.0)?;
                lambda.validate("lambda", -10.0, 10.0)?;
            }
            MergeMethod::Dare { weights, drop, lambda, .. } => {
                per_input("weights", weights, 0.0, 100.0)?;
                drop.validate("drop", 0.0, 0.999)?;
                lambda.validate("lambda", -10.0, 10.0)?;
            }
            MergeMethod::Passthrough { slices, non_layer_from } => {
                if slices.is_empty() {
                    return bad("passthrough needs at least one slice".into());
                }
                if *non_layer_from >= n {
                    return bad(format!("non_layer_from {non_layer_from} out of {n} inputs"));
                }
                for s in slices {
                    if s.model >= n || s.start >= s.end {
                        return bad(format!("invalid slice {s:?}"));
                    }
                }
            }
        }
        match self.tokenizer_donor {
            TokenizerDonor::Base if self.base.is_none() => return bad("tokenizer donor `base` without a base".into()),
            TokenizerDonor::Input(i) if i >= n => return bad(format!("tokenizer donor input {i} out of {n}")),
            _ => {}
        }
        if let Some(d) = self.output_dtype
            && !d.is_float()
        {
            return bad(format!("output dtype {d:?} is not a float type"));
        }
        if self.max_shard_bytes == 0 {
            return bad("max_shard_bytes must be > 0".into());
        }
        Ok(())
    }
}

/// Knobs that are not part of the recipe (they do not change the output weights).
#[derive(Debug, Clone)]
pub struct MergeOptions {
    /// Per-tensor element cap for the lineage similarity check.
    pub similarity_max_elements: u64,
    /// Hash input files for provenance.
    pub hash_inputs: bool,
    /// Already computed input hashes (model order: base first), to avoid re-hashing.
    pub input_hashes: Option<Vec<Vec<FileHash>>>,
    pub experimental: bool,
    pub extra_provenance: Option<serde_json::Value>,
}

impl Default for MergeOptions {
    fn default() -> Self {
        Self {
            similarity_max_elements: 1 << 16,
            hash_inputs: true,
            input_hashes: None,
            experimental: false,
            extra_provenance: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MergeTimings {
    pub open_ms: u64,
    pub analysis_ms: u64,
    pub merge_ms: u64,
    pub validate_ms: u64,
    pub hash_ms: u64,
    pub total_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MergeOutcome {
    pub out_dir: PathBuf,
    pub method: MethodKind,
    pub files: Vec<FileHash>,
    pub tensors: Vec<TensorMergeStat>,
    pub validation: ValidationReport,
    /// `None` for passthrough of a single model (nothing to compare).
    pub compatibility: Option<CompatibilityReport>,
    pub timings: MergeTimings,
    /// Largest per-tensor working set (input + output buffers) — an analytic figure; the
    /// process peak RSS is measured by the caller.
    pub working_set_bytes: u64,
    pub slerp_linear_fallbacks: usize,
    pub num_hidden_layers: u64,
}

/// Merge with default options.
pub fn merge(spec: &MergeSpec, out_dir: &Path) -> NanoResult<MergeOutcome> {
    merge_with(spec, out_dir, &MergeOptions::default())
}

enum Source {
    /// Merge tensor `name` across all models.
    Merge(String),
    /// Copy tensor `name` from `models[model]`.
    Copy(usize, String),
}

struct Planned {
    out_name: String,
    dtype: DType,
    shape: Vec<u64>,
    source: Source,
}

pub fn merge_with(spec: &MergeSpec, out_dir: &Path, opts: &MergeOptions) -> NanoResult<MergeOutcome> {
    let t0 = Instant::now();
    spec.validate()?;
    // Model order: base first (when present), then inputs.
    let mut models = Vec::with_capacity(spec.inputs.len() + 1);
    if let Some(b) = &spec.base {
        models.push(FusionModel::open(b)?);
    }
    // Passthrough may stack one model with itself: open each distinct path once.
    let mut input_model: Vec<usize> = Vec::with_capacity(spec.inputs.len());
    for p in &spec.inputs {
        let canon = std::fs::canonicalize(p).unwrap_or_else(|_| p.clone());
        let existing = models.iter().position(|m| std::fs::canonicalize(&m.dir).ok().as_ref() == Some(&canon));
        match existing {
            Some(i) if matches!(spec.method, MergeMethod::Passthrough { .. }) => input_model.push(i),
            Some(_) => return Err(NanoError::InvalidInput(format!("{} is given twice", p.display()))),
            None => {
                input_model.push(models.len());
                models.push(FusionModel::open(p)?);
            }
        }
    }
    let open_ms = t0.elapsed().as_millis() as u64;

    let t1 = Instant::now();
    let kind = spec.method.kind();
    let compatibility = if models.len() >= 2 {
        let report = analyze_with(
            &models,
            &AnalyzeOptions {
                base: spec.base.as_ref().map(|_| 0),
                similarity: true,
                max_elements_per_tensor: opts.similarity_max_elements,
                keep_per_tensor: false,
            },
        )?;
        report.check(kind)?;
        Some(report)
    } else {
        None
    };
    let analysis_ms = t1.elapsed().as_millis() as u64;

    let staging = prepare_staging(out_dir)?;
    let result = (|| {
        let t2 = Instant::now();
        let ctx = Ctx { spec, models: &models, input_model: &input_model };
        let (plan, num_layers) = ctx.plan()?;
        let mut run = ctx.write_weights(&plan, num_layers, &staging)?;
        ctx.write_config(&staging, num_layers)?;
        ctx.copy_aux(&staging)?;
        let merge_ms = t2.elapsed().as_millis() as u64;

        let t3 = Instant::now();
        let validation = validate_output(&staging, Some(&run.stats))?;
        if !validation.ok {
            return Err(NanoError::Integrity(format!(
                "merged model failed validation: errors {:?}, non-finite {:?}, norm mismatches {:?}",
                validation.errors, validation.nonfinite_tensors, validation.norm_mismatches
            )));
        }
        let validate_ms = t3.elapsed().as_millis() as u64;

        let t4 = Instant::now();
        let input_hashes = match &opts.input_hashes {
            Some(h) => h.clone(),
            None if opts.hash_inputs => models.iter().map(|m| hash_model_files(&m.dir)).collect::<NanoResult<_>>()?,
            None => vec![Vec::new(); models.len()],
        };
        let mut files = Vec::new();
        for name in &run.files {
            files.push(sha256_file(&staging.join(name))?);
        }
        let hash_ms = t4.elapsed().as_millis() as u64;
        let timings = MergeTimings {
            open_ms,
            analysis_ms,
            merge_ms,
            validate_ms,
            hash_ms,
            total_ms: t0.elapsed().as_millis() as u64,
        };
        let provenance = Provenance {
            format: PROVENANCE_FORMAT,
            tool: TOOL.into(),
            tool_version: env!("CARGO_PKG_VERSION").into(),
            created_at: utc_now(),
            experimental: opts.experimental,
            method: serde_json::to_value(&spec.method).map_err(|e| NanoError::Internal(e.to_string()))?,
            seed: spec.seed,
            tokenizer_donor: models[ctx.tokenizer_donor()].name.clone(),
            inputs: models
                .iter()
                .enumerate()
                .map(|(i, m)| InputRecord {
                    role: if spec.base.is_some() && i == 0 { "base".into() } else { "input".into() },
                    name: m.name.clone(),
                    path: m.dir.clone(),
                    architecture: m.config.architecture.clone(),
                    license: m.card.license.clone(),
                    declared_base_model: m.card.base_model.clone(),
                    files: input_hashes.get(i).cloned().unwrap_or_default(),
                })
                .collect(),
            outputs: files.clone(),
            compatibility: compatibility.as_ref().map_or(serde_json::Value::Null, |c| {
                serde_json::json!({
                    "compatible_methods": c.compatible_methods,
                    "warnings": c.warnings,
                    "lineage": c.lineage.pairs.iter().map(|p| serde_json::json!({
                        "a": p.a, "b": p.b, "weighted_cosine": p.weighted_cosine,
                        "weighted_rel_distance": p.weighted_rel_distance, "relation": p.relation,
                    })).collect::<Vec<_>>(),
                    "tokenizers": c.tokenizers,
                })
            }),
            validation: serde_json::to_value(&validation).map_err(|e| NanoError::Internal(e.to_string()))?,
            stats: serde_json::json!({
                "tensors": run.stats.len(),
                "num_hidden_layers": num_layers,
                "working_set_bytes": run.working_set,
                "slerp_linear_fallbacks": run.slerp_fallbacks,
                "timings": timings,
            }),
            extra: opts.extra_provenance.clone(),
        };
        let text = serde_json::to_vec_pretty(&provenance).map_err(|e| NanoError::Internal(e.to_string()))?;
        std::fs::write(staging.join(PROVENANCE_FILE), text)?;
        Ok(MergeOutcome {
            out_dir: out_dir.to_path_buf(),
            method: kind,
            files,
            tensors: std::mem::take(&mut run.stats),
            validation,
            compatibility: compatibility.clone(),
            timings,
            working_set_bytes: run.working_set,
            slerp_linear_fallbacks: run.slerp_fallbacks,
            num_hidden_layers: num_layers,
        })
    })();
    match result {
        Ok(outcome) => {
            std::fs::remove_file(staging.join(STAGING_MARKER))?;
            if out_dir.exists() {
                std::fs::remove_dir(out_dir)?; // checked empty in prepare_staging
            }
            std::fs::rename(&staging, out_dir)?;
            Ok(outcome)
        }
        Err(e) => {
            let _ = std::fs::remove_dir_all(&staging);
            Err(e)
        }
    }
}

fn prepare_staging(out_dir: &Path) -> NanoResult<PathBuf> {
    if out_dir.exists() {
        let empty = out_dir.is_dir() && std::fs::read_dir(out_dir)?.next().is_none();
        if !empty {
            return Err(NanoError::InvalidInput(format!("{} exists and is not an empty directory", out_dir.display())));
        }
    }
    let name = out_dir
        .file_name()
        .ok_or_else(|| NanoError::InvalidInput(format!("{} has no directory name", out_dir.display())))?;
    let staging = out_dir.with_file_name(format!("{}.partial", name.to_string_lossy()));
    if staging.exists() {
        if staging.join(STAGING_MARKER).is_file() {
            std::fs::remove_dir_all(&staging)?;
        } else {
            return Err(NanoError::InvalidInput(format!(
                "{} exists and is not a fusion staging dir",
                staging.display()
            )));
        }
    }
    std::fs::create_dir_all(&staging)?;
    std::fs::write(staging.join(STAGING_MARKER), b"")?;
    Ok(staging)
}

struct Ctx<'a> {
    spec: &'a MergeSpec,
    models: &'a [FusionModel],
    /// `inputs[i]` → index into `models`.
    input_model: &'a [usize],
}

struct Run {
    stats: Vec<TensorMergeStat>,
    files: Vec<String>,
    working_set: u64,
    slerp_fallbacks: usize,
}

impl Ctx<'_> {
    /// Model that provides config.json (architecture, dims).
    fn config_donor(&self) -> usize {
        match &self.spec.method {
            MergeMethod::Passthrough { non_layer_from, .. } => self.input_model[*non_layer_from],
            _ => 0,
        }
    }

    fn tokenizer_donor(&self) -> usize {
        match self.spec.tokenizer_donor {
            TokenizerDonor::Auto => self.config_donor(),
            TokenizerDonor::Base => 0,
            TokenizerDonor::Input(i) => self.input_model[i],
        }
    }

    fn out_dtype(&self, d: DType) -> DType {
        if d.is_float() { self.spec.output_dtype.unwrap_or(d) } else { d }
    }

    fn plan(&self) -> NanoResult<(Vec<Planned>, u64)> {
        let mut plan = Vec::new();
        match &self.spec.method {
            MergeMethod::Passthrough { slices, .. } => {
                let donor = &self.models[self.config_donor()];
                let non_layer: Vec<_> =
                    donor.weights.tensors().iter().filter(|t| layer_index(&t.name).is_none()).collect();
                let push_copy = |plan: &mut Vec<Planned>, m: usize, t: &nano_tensor::TensorInfo, out_name: String| {
                    plan.push(Planned {
                        out_name,
                        dtype: self.out_dtype(t.dtype),
                        shape: t.shape.clone(),
                        source: Source::Copy(m, t.name.clone()),
                    });
                };
                for t in non_layer.iter().filter(|t| family(&t.name) == Family::Embedding) {
                    push_copy(&mut plan, self.config_donor(), t, t.name.clone());
                }
                let mut out_layer = 0u64;
                for s in slices {
                    let mi = self.input_model[s.model];
                    let m = &self.models[mi];
                    let layers = m.num_layers();
                    if s.end > layers {
                        return Err(NanoError::InvalidInput(format!("slice {s:?}: {} has {layers} layers", m.name)));
                    }
                    for l in s.start..s.end {
                        let mut any = false;
                        for t in m.weights.tensors().iter().filter(|t| layer_index(&t.name) == Some(l)) {
                            let name = with_layer_index(&t.name, out_layer)
                                .ok_or_else(|| NanoError::Internal(format!("no layer index in {}", t.name)))?;
                            push_copy(&mut plan, mi, t, name);
                            any = true;
                        }
                        if !any {
                            return Err(NanoError::Integrity(format!("{}: block {l} has no tensors", m.name)));
                        }
                        out_layer += 1;
                    }
                }
                for t in non_layer.iter().filter(|t| family(&t.name) != Family::Embedding) {
                    push_copy(&mut plan, self.config_donor(), t, t.name.clone());
                }
                Ok((plan, out_layer))
            }
            _ => {
                let reference = &self.models[0];
                for t in reference.weights.tensors() {
                    let source = if t.dtype.is_float() {
                        Source::Merge(t.name.clone())
                    } else {
                        // Integer tensors (rare: position ids, masks) cannot be averaged;
                        // they must agree, and are copied.
                        let bytes = reference.weights.read_bytes(&t.name)?;
                        for m in &self.models[1..] {
                            if m.weights.read_bytes(&t.name)? != bytes {
                                return Err(NanoError::Unsupported(format!(
                                    "non-float tensor {} differs between inputs",
                                    t.name
                                )));
                            }
                        }
                        Source::Copy(0, t.name.clone())
                    };
                    plan.push(Planned {
                        out_name: t.name.clone(),
                        dtype: self.out_dtype(t.dtype),
                        shape: t.shape.clone(),
                        source,
                    });
                }
                Ok((plan, reference.num_layers()))
            }
        }
    }

    fn write_weights(&self, plan: &[Planned], num_layers: u64, dir: &Path) -> NanoResult<Run> {
        // Shard assignment: consecutive tensors up to max_shard_bytes (an oversized tensor
        // gets a shard of its own).
        let mut shards: Vec<Vec<usize>> = vec![Vec::new()];
        let mut size = 0u64;
        for (i, p) in plan.iter().enumerate() {
            let bytes = nano_tensor::numel(&p.shape) * p.dtype.size() as u64;
            if !shards.last().is_some_and(Vec::is_empty) && size + bytes > self.spec.max_shard_bytes {
                shards.push(Vec::new());
                size = 0;
            }
            shards.last_mut().ok_or_else(|| NanoError::Internal("no shard".into()))?.push(i);
            size += bytes;
        }
        let count = shards.len();
        let file_name = |i: usize| {
            if count == 1 {
                "model.safetensors".to_string()
            } else {
                format!("model-{:05}-of-{count:05}.safetensors", i + 1)
            }
        };
        let mut meta = BTreeMap::new();
        meta.insert("format".to_string(), "pt".to_string());
        meta.insert("jafari_fusion".to_string(), self.spec.method.kind().as_str().to_string());
        let mut run =
            Run { stats: Vec::with_capacity(plan.len()), files: Vec::new(), working_set: 0, slerp_fallbacks: 0 };
        let mut weight_map = serde_json::Map::new();
        let mut total = 0u64;
        for (si, members) in shards.iter().enumerate() {
            let fname = file_name(si);
            let decl: Vec<(String, DType, Vec<u64>)> =
                members.iter().map(|&i| (plan[i].out_name.clone(), plan[i].dtype, plan[i].shape.clone())).collect();
            let mut w = SafetensorsWriter::create(&dir.join(&fname), &decl, &meta)?;
            for &i in members {
                let p = &plan[i];
                let (bytes, stat, ws) = self.produce(p, num_layers, &mut run.slerp_fallbacks)?;
                run.working_set = run.working_set.max(ws);
                total += bytes.len() as u64;
                w.write_bytes(&p.out_name, &bytes)?;
                weight_map.insert(p.out_name.clone(), serde_json::Value::String(fname.clone()));
                run.stats.push(stat);
            }
            w.finish()?;
            run.files.push(fname);
        }
        if count > 1 {
            let index = serde_json::json!({"metadata": {"total_size": total}, "weight_map": weight_map});
            let text = serde_json::to_vec_pretty(&index).map_err(|e| NanoError::Internal(e.to_string()))?;
            std::fs::write(dir.join("model.safetensors.index.json"), text)?;
            run.files.push("model.safetensors.index.json".into());
        }
        Ok(run)
    }

    /// Compute one output tensor: `(stored bytes, record, working-set bytes)`.
    fn produce(
        &self,
        p: &Planned,
        num_layers: u64,
        fallbacks: &mut usize,
    ) -> NanoResult<(Vec<u8>, TensorMergeStat, u64)> {
        let (values, input_norms, note, ws) = match &p.source {
            Source::Copy(m, name) => {
                let src = &self.models[*m].weights;
                let info = src.info(name)?;
                if !info.dtype.is_float() || info.dtype == p.dtype {
                    let bytes = src.read_bytes(name)?;
                    let stat_norm = if info.dtype.is_float() {
                        let v = to_f32_vec(info.dtype, &bytes)?;
                        require_finite(name, &self.models[*m].name, &v)?;
                        norm(&v)
                    } else {
                        0.0
                    };
                    let stat = TensorMergeStat {
                        name: p.out_name.clone(),
                        shape: p.shape.clone(),
                        out_norm: stat_norm,
                        input_norms: vec![stat_norm],
                        note: (p.out_name != *name).then(|| format!("from {} {name}", self.models[*m].name)),
                    };
                    let ws = bytes.len() as u64 * 3;
                    return Ok((bytes, stat, ws));
                }
                let v = src.read_f32(name)?;
                require_finite(name, &self.models[*m].name, &v)?;
                let n = norm(&v);
                let ws = v.len() as u64 * 4 * 2;
                (v, vec![n], Some(format!("from {} {name}", self.models[*m].name)), ws)
            }
            Source::Merge(name) => self.merge_tensor(name, num_layers, fallbacks)?,
        };
        let bytes = from_f32_slice(p.dtype, &values)?;
        drop(values);
        let stored = to_f32_vec(p.dtype, &bytes)?;
        if stored.iter().any(|x| !x.is_finite()) {
            return Err(NanoError::Integrity(format!(
                "{}: merged values overflow {:?} (NaN/Inf) — refusing to write a broken model",
                p.out_name, p.dtype
            )));
        }
        let stat = TensorMergeStat {
            name: p.out_name.clone(),
            shape: p.shape.clone(),
            out_norm: norm(&stored),
            input_norms,
            note,
        };
        Ok((bytes, stat, ws + stored.len() as u64 * 4))
    }

    #[allow(clippy::type_complexity)]
    fn merge_tensor(
        &self,
        name: &str,
        num_layers: u64,
        fallbacks: &mut usize,
    ) -> NanoResult<(Vec<f32>, Vec<f64>, Option<String>, u64)> {
        let mut all: Vec<Vec<f32>> = Vec::with_capacity(self.models.len());
        for m in self.models {
            let info = m.weights.info(name)?;
            if !info.dtype.is_float() {
                return Err(NanoError::Unsupported(format!("{name} is not a float tensor in {}", m.name)));
            }
            let v = m.weights.read_f32(name)?;
            require_finite(name, &m.name, &v)?;
            all.push(v);
        }
        let input_norms: Vec<f64> = all.iter().map(|v| norm(v)).collect();
        let numel = all[0].len() as u64;
        // inputs + output (+ one scratch buffer for trimming/masks).
        let ws = numel * 4 * (all.len() as u64 + 2);
        let res = |s: &Scheduled| s.resolve(name, num_layers);
        let resolve_all = |v: &[Scheduled]| v.iter().map(res).collect::<Vec<f64>>();
        let mut note = None;
        let out = match &self.spec.method {
            MergeMethod::Linear { weights, normalize } => {
                let refs: Vec<&[f32]> = all.iter().map(Vec::as_slice).collect();
                linear(&refs, &resolve_all(weights), *normalize)?
            }
            MergeMethod::Slerp { t } => {
                let r = slerp(&all[0], &all[1], res(t))?;
                if r.linear_fallback {
                    *fallbacks += 1;
                    note = Some(format!("slerp: linear fallback (cosine {:?})", r.cosine));
                }
                r.values
            }
            MergeMethod::TaskArithmetic { lambdas } => {
                let (base, rest) = all.split_first_mut().ok_or_else(|| NanoError::Internal("no base".into()))?;
                to_task_vectors(base, rest)?;
                add_scaled(base, rest, &resolve_all(lambdas))?
            }
            MergeMethod::Ties { weights, density, lambda } => {
                let (base, rest) = all.split_first_mut().ok_or_else(|| NanoError::Internal("no base".into()))?;
                to_task_vectors(base, rest)?;
                let d = res(density);
                for t in rest.iter_mut() {
                    trim_to_density(t, d);
                }
                sign_consensus(base, rest, &resolve_all(weights), res(lambda))?
            }
            MergeMethod::Dare { weights, drop, lambda, ties } => {
                let (base, rest) = all.split_first_mut().ok_or_else(|| NanoError::Internal("no base".into()))?;
                to_task_vectors(base, rest)?;
                let p = res(drop);
                for (i, t) in rest.iter_mut().enumerate() {
                    dare_drop(t, p, &mut Rng::new(tensor_seed(self.spec.seed, name, i)))?;
                }
                let w = resolve_all(weights);
                let l = res(lambda);
                if *ties {
                    sign_consensus(base, rest, &w, l)?
                } else {
                    let wl: Vec<f64> = w.iter().map(|x| x * l).collect();
                    add_scaled(base, rest, &wl)?
                }
            }
            MergeMethod::Passthrough { .. } => {
                return Err(NanoError::Internal("passthrough tensors are copied, not merged".into()));
            }
        };
        Ok((out, input_norms, note, ws))
    }

    fn write_config(&self, dir: &Path, num_layers: u64) -> NanoResult<()> {
        let donor = &self.models[self.config_donor()];
        let mut cfg = donor.config.raw.clone();
        let obj = cfg.as_object_mut().ok_or_else(|| NanoError::Integrity("config.json is not an object".into()))?;
        if let MergeMethod::Passthrough { slices, .. } = &self.spec.method {
            let old = donor.num_layers();
            obj.insert("num_hidden_layers".into(), num_layers.into());
            if obj.get("max_window_layers").and_then(serde_json::Value::as_u64) == Some(old) {
                obj.insert("max_window_layers".into(), num_layers.into());
            }
            // Per-layer arrays (Qwen3 `layer_types`): rebuild from the slices when every
            // source model has one, otherwise drop it so loaders use their default.
            if obj.contains_key("layer_types") {
                let mut rebuilt = Vec::new();
                let mut ok = true;
                for s in slices {
                    let m = &self.models[self.input_model[s.model]];
                    match m.config.raw.get("layer_types").and_then(serde_json::Value::as_array) {
                        Some(a) if a.len() as u64 == m.num_layers() => {
                            rebuilt.extend(a[s.start as usize..s.end as usize].iter().cloned())
                        }
                        _ => ok = false,
                    }
                }
                if ok {
                    obj.insert("layer_types".into(), serde_json::Value::Array(rebuilt));
                } else {
                    obj.remove("layer_types");
                }
            }
        }
        let tok = self.tokenizer_donor();
        if tok != self.config_donor() {
            let raw = &self.models[tok].config.raw;
            for key in ["bos_token_id", "eos_token_id", "pad_token_id"] {
                match raw.get(key) {
                    Some(v) => obj.insert(key.into(), v.clone()),
                    None => obj.remove(key),
                };
            }
        }
        if let Some(d) = self.spec.output_dtype {
            let name = match d {
                DType::BF16 => "bfloat16",
                DType::F16 => "float16",
                DType::F64 => "float64",
                _ => "float32",
            };
            obj.insert("torch_dtype".into(), name.into());
        }
        let text = serde_json::to_vec_pretty(&cfg).map_err(|e| NanoError::Internal(e.to_string()))?;
        std::fs::write(dir.join("config.json"), text)?;
        Ok(())
    }

    /// Tokenizer files from the donor; licence files of every input under `licenses/`.
    fn copy_aux(&self, dir: &Path) -> NanoResult<()> {
        let donor = &self.models[self.tokenizer_donor()];
        for f in TOKENIZER_FILES {
            copy_regular(&donor.dir.join(f), &dir.join(f))?;
        }
        for (i, m) in self.models.iter().enumerate() {
            for entry in std::fs::read_dir(&m.dir)? {
                let path = entry?.path();
                let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                if name.to_ascii_uppercase().starts_with("LICENSE") || name.to_ascii_uppercase().starts_with("NOTICE") {
                    let target = dir.join("licenses").join(format!("{i}-{}", m.name));
                    std::fs::create_dir_all(&target)?;
                    copy_regular(&path, &target.join(&name))?;
                }
            }
        }
        Ok(())
    }
}

/// Copy a regular file if it exists (symlinks followed only to regular files), bounded.
fn copy_regular(from: &Path, to: &Path) -> NanoResult<()> {
    match std::fs::metadata(from) {
        Ok(m) if m.is_file() => {
            if m.len() > MAX_AUX_FILE_BYTES {
                return Err(NanoError::ResourceExhausted(format!("{} is {} bytes", from.display(), m.len())));
            }
            std::fs::copy(from, to)?;
            Ok(())
        }
        _ => Ok(()),
    }
}
