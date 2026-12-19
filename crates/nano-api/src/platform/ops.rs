//! Blocking platform operations shared by the daemon routes and the CLI in-process mode:
//! license evaluation and decisions, `.jng` inspection / verification / conversion,
//! fusion analysis and merge, hardware report and recommendation.
//!
//! Every operation reads the original weights and writes a *new* model next to them
//! (staged, then renamed into place); nothing here modifies registered files.

use nano_core::{CancellationToken, License, ModelFormat, ModelId, NanoError, NanoResult};
use nano_genome::{EncodeCtx, Encoded, TensorCodec, TensorView};
use nano_infer::{ModelRecord, ModelRegistry};
use nano_license::{
    Acceptance, CombinationInput, Combined, Identified, LicenseRecord, Operation, OperationRecord, Provenance, Source,
    UseContext, Verdict,
};
use nano_tensor::{DType, SafetensorsModel, TensorInfo};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

pub fn unix_now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

fn tool_version() -> String {
    format!("jafari-nano {}", env!("CARGO_PKG_VERSION"))
}

// ------------------------------------------------------------------ license

/// One model in a license decision.
#[derive(Debug, Clone)]
pub struct LicenseInput {
    pub label: String,
    pub identified: Identified,
    /// Key of stored decisions ([`ModelRegistry::license_key`]).
    pub key: String,
    pub model: Option<ModelId>,
}

impl LicenseInput {
    pub fn of_model(registry: &ModelRegistry, rec: &ModelRecord) -> NanoResult<LicenseInput> {
        Ok(LicenseInput {
            label: rec.spec.id.to_string(),
            identified: registry.identified(rec)?,
            key: registry.license_key(rec)?,
            model: Some(rec.spec.id.clone()),
        })
    }
}

/// Why an operation cannot start yet.
#[derive(Debug, Clone, Serialize)]
pub struct LicenseBlock {
    /// `true`: no acceptance can allow it.
    pub forbidden: bool,
    pub combined: Combined,
}

impl LicenseBlock {
    pub fn message(&self) -> String {
        let reasons: Vec<String> = self.combined.verdict.reasons().iter().map(|r| r.message.to_string()).collect();
        let op = self.combined.operation.key();
        if self.forbidden {
            format!("license forbids `{op}`: {}", reasons.join("; "))
        } else {
            format!(
                "license requires confirmation for `{op}`: {} (repeat with accept_license = true / --accept-license)",
                reasons.join("; ")
            )
        }
    }
}

/// Check `op` over `inputs`. With `accept`, a confirmation is recorded per input (by
/// `by`) and the operation proceeds; `Forbidden` always blocks.
pub fn license_gate(
    registry: &ModelRegistry,
    inputs: &[LicenseInput],
    op: Operation,
    ctx: UseContext,
    accept: bool,
    by: &str,
) -> NanoResult<Result<Combined, LicenseBlock>> {
    let acceptances = registry.acceptances()?;
    let combined = check(inputs, op, ctx, &acceptances)?;
    if combined.verdict.is_forbidden() {
        return Ok(Err(LicenseBlock { forbidden: true, combined }));
    }
    if !combined.verdict.needs_confirmation() {
        return Ok(Ok(combined));
    }
    if !accept {
        return Ok(Err(LicenseBlock { forbidden: false, combined }));
    }
    for (i, input) in inputs.iter().enumerate() {
        let needs = combined.inputs.get(i).is_none_or(|v| v.verdict.needs_confirmation());
        if needs || !combined.conflicts.is_empty() {
            let a = Acceptance {
                license_hash: input.key.clone(),
                operation: op,
                context: ctx,
                accepted_at: unix_now(),
                by: by.to_string(),
            };
            registry.add_acceptance(input.model.as_ref(), &a)?;
        }
    }
    Ok(Ok(check(inputs, op, ctx, &registry.acceptances()?)?))
}

fn check(inputs: &[LicenseInput], op: Operation, ctx: UseContext, acc: &[Acceptance]) -> NanoResult<Combined> {
    let c: Vec<CombinationInput<'_>> = inputs
        .iter()
        .map(|i| CombinationInput { label: &i.label, identified: &i.identified, license_hash: &i.key })
        .collect();
    nano_license::check_combination(&c, op, ctx, acc)
}

/// `POST /api/v1/license/evaluate`: the combined verdict and the identification of each
/// model. Read-only (stored decisions are taken into account).
pub fn evaluate_license(
    registry: &ModelRegistry,
    models: &[String],
    op: Operation,
    ctx: UseContext,
) -> NanoResult<serde_json::Value> {
    if models.is_empty() || models.len() > 16 {
        return Err(NanoError::InvalidInput("give 1..=16 models".into()));
    }
    let mut inputs = Vec::new();
    let mut licenses = Vec::new();
    for m in models {
        let rec = registry.get(&ModelId::new(m.clone()))?;
        let input = LicenseInput::of_model(registry, &rec)?;
        licenses.push(serde_json::json!({
            "model": m,
            "license": input.identified.display_name(),
            "identification": &input.identified,
            "license_key": &input.key,
        }));
        inputs.push(input);
    }
    let combined = check(&inputs, op, ctx, &registry.acceptances()?)?;
    Ok(serde_json::json!({
        "operation": op,
        "context": ctx,
        "allowed": combined.verdict.is_allowed(),
        "needs_confirmation": combined.verdict.needs_confirmation(),
        "forbidden": combined.verdict.is_forbidden(),
        "combined": combined,
        "models": licenses,
    }))
}

/// Record the user's acceptance of `op` for each model (`POST /api/v1/license/accept`).
/// Refuses a `Forbidden` operation.
pub fn accept_license(
    registry: &ModelRegistry,
    models: &[String],
    op: Operation,
    ctx: UseContext,
    by: &str,
) -> NanoResult<Vec<Acceptance>> {
    if models.is_empty() || models.len() > 16 {
        return Err(NanoError::InvalidInput("give 1..=16 models".into()));
    }
    let mut out = Vec::new();
    for m in models {
        let rec = registry.get(&ModelId::new(m.clone()))?;
        let input = LicenseInput::of_model(registry, &rec)?;
        let v = nano_license::check(&input.identified, op, ctx, &input.key, &[]);
        if let Verdict::Forbidden { reasons } = &v {
            let r: Vec<String> = reasons.iter().map(|r| r.message.to_string()).collect();
            return Err(NanoError::PermissionDenied(format!(
                "`{m}`: license forbids `{}`: {}",
                op.key(),
                r.join("; ")
            )));
        }
        let a = Acceptance {
            license_hash: input.key,
            operation: op,
            context: ctx,
            accepted_at: unix_now(),
            by: by.to_string(),
        };
        registry.add_acceptance(Some(&rec.spec.id), &a)?;
        out.push(a);
    }
    Ok(out)
}

pub fn parse_operation(s: &str) -> NanoResult<Operation> {
    let k = s.trim().replace('-', "_").to_ascii_lowercase();
    Operation::ALL.into_iter().find(|o| o.key() == k).ok_or_else(|| {
        let all: Vec<&str> = Operation::ALL.iter().map(|o| o.key()).collect();
        NanoError::InvalidInput(format!("unknown operation `{s}`; one of: {}", all.join(", ")))
    })
}

// ------------------------------------------------------------------ JNG

fn local_path(registry: &ModelRegistry, rec: &ModelRecord) -> NanoResult<PathBuf> {
    registry.resolve_local_path(rec)
}

fn jng_reader(registry: &ModelRegistry, id: &ModelId) -> NanoResult<(ModelRecord, nano_jng::JngReader)> {
    let rec = registry.get(id)?;
    if rec.spec.format != ModelFormat::Jng {
        return Err(NanoError::InvalidInput(format!("`{id}` is {}, not a .jng model", rec.spec.format.as_str())));
    }
    let path = local_path(registry, &rec)?;
    Ok((rec, nano_jng::JngReader::open(&path)?))
}

/// Tensors listed by `inspect`, at most (the rest is summarized by codec).
pub const INSPECT_MAX_TENSORS: usize = 4096;

/// Container facts of a `.jng` model: version, volumes, digest, codecs, sections,
/// tensors (bounded).
pub fn inspect_jng(registry: &ModelRegistry, id: &ModelId) -> NanoResult<serde_json::Value> {
    let (rec, r) = jng_reader(registry, id)?;
    let tensors = r.tensors();
    let mut codecs: std::collections::BTreeMap<String, (u64, u64, u64)> = Default::default();
    for t in &tensors {
        let e = codecs.entry(t.codec.clone()).or_default();
        e.0 += 1;
        e.1 += t.shape.iter().product::<u64>();
        e.2 += t.stored_bytes;
    }
    let codecs: Vec<serde_json::Value> = codecs
        .into_iter()
        .map(|(c, (n, params, bytes))| {
            serde_json::json!({
                "codec": c, "tensors": n, "params": params, "stored_bytes": bytes,
                "bits_per_param": if params > 0 { bytes as f64 * 8.0 / params as f64 } else { 0.0 },
            })
        })
        .collect();
    let (major, minor) = r.version();
    let listed: Vec<&nano_jng::TensorMeta> = tensors.iter().take(INSPECT_MAX_TENSORS).collect();
    let runtime = match nano_runtime::jng::plan_reader(&r, &nano_runtime::jng::JngRunOptions::default()) {
        Ok((_, plan)) => runtime_plan_json(&plan),
        Err(e) => serde_json::json!({ "error": e.to_string() }),
    };
    Ok(serde_json::json!({
        "model": rec.spec.id,
        "path": rec.path,
        "version": format!("{major}.{minor}"),
        "set_uuid": r.set_uuid(),
        "set_digest": r.set_digest(),
        "writer": r.writer(),
        "volumes": r.volume_paths(),
        "total_bytes": r.total_bytes(),
        "tensor_count": r.tensor_count(),
        "logical_params": r.logical_params(),
        "effective_bits_per_param": r.effective_bits_per_param(),
        "codecs": codecs,
        "sections": r.sections(),
        "tensors": listed,
        "tensors_truncated": tensors.len() > INSPECT_MAX_TENSORS,
        "runtime": runtime,
    }))
}

/// How the Jafari runtime would hold a `.jng` set (no tensor data read): per run-time
/// format the tensor count and bytes, and per tensor its representation (native
/// `q4gN`/`q8gN` repack or decoded `bf16`/`f32`, with the reason), bounded like `tensors`.
pub fn runtime_plan_json(plan: &nano_runtime::jng::JngRunReport) -> serde_json::Value {
    let mut formats: std::collections::BTreeMap<String, (u64, u64)> = Default::default();
    for t in plan.tensors.iter().filter(|t| t.runtime_bytes > 0) {
        let e = formats.entry(t.runtime.clone()).or_default();
        e.0 += 1;
        e.1 += t.runtime_bytes;
    }
    let formats: Vec<serde_json::Value> =
        formats.into_iter().map(|(f, (n, b))| serde_json::json!({ "format": f, "tensors": n, "bytes": b })).collect();
    serde_json::json!({
        "native_tensors": plan.native_tensors,
        "decoded_tensors": plan.decoded_tensors,
        "runtime_weight_bytes": plan.runtime_weight_bytes,
        "peak_load_bytes": plan.peak_bytes,
        "file_bytes": plan.file_bytes,
        "formats": formats,
        "tensors": plan.tensors.iter().take(INSPECT_MAX_TENSORS).collect::<Vec<_>>(),
        "tensors_truncated": plan.tensors.len() > INSPECT_MAX_TENSORS,
    })
}

/// Full verification: every blob checksum and the set digest of a `.jng` model; the
/// registered SHA-256 of any other local model.
pub fn verify_model(registry: &ModelRegistry, id: &ModelId) -> NanoResult<serde_json::Value> {
    let rec = registry.get(id)?;
    if rec.spec.format == ModelFormat::Jng {
        let (_, r) = jng_reader(registry, id)?;
        let report = r.verify()?;
        return Ok(serde_json::json!({
            "model": id, "format": "jng", "ok": report.is_ok(), "report": report,
        }));
    }
    match registry.verify(id, nano_infer::VerifyPolicy::Full) {
        Ok(()) => Ok(serde_json::json!({ "model": id, "format": rec.spec.format, "ok": true })),
        Err(NanoError::Integrity(m)) => {
            Ok(serde_json::json!({ "model": id, "format": rec.spec.format, "ok": false, "error": m }))
        }
        Err(e) => Err(e),
    }
}

/// Codec policy of `genome convert` (a format conversion with a fixed codec — not the
/// G1 optimization pipeline, which also searches per-tensor precision).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "policy", rename_all = "kebab-case", deny_unknown_fields)]
pub enum CodecPolicy {
    /// Every float tensor stored as raw bf16 (exact for bf16 sources, rounds f32/f16).
    RawBf16,
    /// Bit-exact: lossless bf16/f16 packing, raw for f32.
    Lossless,
    /// Round-to-nearest scalar quantization of matrices; vectors stay raw.
    Rtn {
        bits: u8,
        #[serde(default = "default_group")]
        group: usize,
        #[serde(default)]
        symmetric: bool,
        /// Scale search steps (0 = plain RTN).
        #[serde(default)]
        search: u32,
    },
    /// RTN in a randomized Hadamard basis (incoherence processing).
    HadamardRtn {
        bits: u8,
        #[serde(default = "default_group")]
        group: usize,
        #[serde(default)]
        symmetric: bool,
        #[serde(default)]
        search: u32,
    },
}

fn default_group() -> usize {
    128
}

impl CodecPolicy {
    pub fn lossy(&self) -> bool {
        matches!(self, CodecPolicy::Rtn { .. } | CodecPolicy::HadamardRtn { .. } | CodecPolicy::RawBf16)
    }

    fn validate(&self) -> NanoResult<()> {
        if let CodecPolicy::Rtn { bits, group, search, .. } | CodecPolicy::HadamardRtn { bits, group, search, .. } =
            self
        {
            if !(2..=8).contains(bits) {
                return Err(NanoError::InvalidInput(format!("bits must be 2..=8, got {bits}")));
            }
            if *group > 1 << 16 {
                return Err(NanoError::InvalidInput("group must be ≤ 65536 (0 = per row)".into()));
            }
            if *search > 64 {
                return Err(NanoError::InvalidInput("search must be ≤ 64".into()));
            }
        }
        Ok(())
    }

    fn codec_for(&self, info: &TensorInfo) -> Box<dyn TensorCodec> {
        use nano_genome::lossless::{Half, Lossless};
        use nano_genome::raw::Raw;
        let matrix = info.shape.len() >= 2;
        match self {
            CodecPolicy::RawBf16 => Box::new(Raw { dtype: DType::BF16 }),
            CodecPolicy::Lossless => match info.dtype {
                DType::BF16 => Box::new(Lossless { kind: Half::Bf16 }),
                DType::F16 => Box::new(Lossless { kind: Half::F16 }),
                d => Box::new(Raw { dtype: d }),
            },
            CodecPolicy::Rtn { bits, group, symmetric, search } if matrix => {
                let cfg = nano_genome::scalar::RtnConfig::new(*bits, *group, *symmetric).with_search(*search);
                Box::new(nano_genome::scalar::Rtn { cfg })
            }
            CodecPolicy::HadamardRtn { bits, group, symmetric, search } if matrix => {
                let cfg = nano_genome::scalar::RtnConfig::new(*bits, *group, *symmetric).with_search(*search);
                Box::new(nano_genome::rotate::HadamardRtn { cfg })
            }
            // Norms and biases: exact.
            _ => Box::new(Raw { dtype: info.dtype }),
        }
    }
}

/// Wraps a codec with progress reporting and cancellation between tensors.
struct Tracked {
    inner: Box<dyn TensorCodec>,
    done: Arc<AtomicU64>,
    total: u64,
    cancel: CancellationToken,
    progress: Arc<dyn Fn(f32, String) + Send + Sync>,
}

impl TensorCodec for Tracked {
    fn id(&self) -> String {
        self.inner.id()
    }
    fn lossless(&self) -> bool {
        self.inner.lossless()
    }
    fn encode(&self, t: &TensorView<'_>, ctx: &EncodeCtx<'_>) -> NanoResult<Encoded> {
        if self.cancel.is_cancelled() {
            return Err(NanoError::Cancelled);
        }
        let e = self.inner.encode(t, ctx)?;
        let n = self.done.fetch_add(t.data.len() as u64, Ordering::Relaxed) + t.data.len() as u64;
        (self.progress)(n as f32 / self.total.max(1) as f32, format!("encoded {}", t.name));
        Ok(e)
    }
}

/// Where a new model goes: `<root>/<name>`.
pub(crate) fn output_dir(
    registry: &ModelRegistry,
    destination: Option<&Path>,
    name: &str,
) -> NanoResult<(PathBuf, PathBuf)> {
    super::paths::plain_name(name)?;
    nano_infer::registry::validate_id(name, false)?;
    if registry.get(&ModelId::new(name)).is_ok() {
        return Err(NanoError::InvalidInput(format!("model `{name}` is already registered")));
    }
    let root = match destination {
        Some(d) => super::paths::allowed_path(registry, d)?,
        None => registry.models_dir().to_path_buf(),
    };
    let out = root.join(name);
    if out.exists() {
        return Err(NanoError::InvalidInput(format!("{} already exists", out.display())));
    }
    Ok((root, out))
}

#[derive(Debug, Clone, Deserialize)]
pub struct ConvertRequest {
    pub model: String,
    pub codec: CodecPolicy,
    /// Id (and directory name) of the new model.
    pub name: String,
    #[serde(default)]
    pub display_name: Option<String>,
    /// Server directory (inside the allowed dirs) to create `<name>/` in; default: the
    /// models directory.
    #[serde(default)]
    pub destination: Option<PathBuf>,
    #[serde(default)]
    pub accept_license: bool,
    #[serde(default)]
    pub commercial: bool,
}

/// Preflight of a conversion: the source and license checks. Returns the source record
/// and the license operation used.
pub fn convert_preflight(
    registry: &ModelRegistry,
    req: &ConvertRequest,
    by: &str,
) -> NanoResult<Result<(ModelRecord, Operation), LicenseBlock>> {
    req.codec.validate()?;
    let rec = registry.get(&ModelId::new(req.model.clone()))?;
    if rec.spec.format != ModelFormat::Safetensors {
        return Err(NanoError::InvalidInput(format!(
            "`{}` is {}; conversion to .jng reads a safetensors model",
            req.model,
            rec.spec.format.as_str()
        )));
    }
    output_dir(registry, req.destination.as_deref(), &req.name)?;
    let op = if req.codec.lossy() { Operation::Quantize } else { Operation::LocalUse };
    let ctx = UseContext { commercial: req.commercial, will_distribute: false };
    let input = LicenseInput::of_model(registry, &rec)?;
    Ok(license_gate(registry, &[input], op, ctx, req.accept_license, by)?.map(|_| (rec, op)))
}

/// Convert a safetensors model to a new `.jng` model (registered as `req.name`).
pub fn convert_to_jng(
    registry: &ModelRegistry,
    req: &ConvertRequest,
    rec: &ModelRecord,
    op: Operation,
    cancel: &CancellationToken,
    progress: Arc<dyn Fn(f32, String) + Send + Sync>,
) -> NanoResult<ModelRecord> {
    let (root, out) = output_dir(registry, req.destination.as_deref(), &req.name)?;
    let src_dir = local_path(registry, rec)?;
    let model = SafetensorsModel::open(&src_dir)?;
    let total: u64 = model.tensors().iter().filter(|t| t.dtype.is_float()).map(|t| t.numel()).sum();
    let done = Arc::new(AtomicU64::new(0));
    let policy = |info: &TensorInfo| -> Box<dyn TensorCodec> {
        Box::new(Tracked {
            inner: req.codec.codec_for(info),
            done: done.clone(),
            total,
            cancel: cancel.clone(),
            progress: progress.clone(),
        })
    };
    let staging = root.join(format!(".partial-{}", uuid::Uuid::new_v4().simple()));
    std::fs::create_dir_all(&staging)?;
    let file = format!("{}.jng", req.name);
    let opts = nano_jng::ConvertOptions { model_dir: Some(src_dir.clone()), ..Default::default() };
    let result = nano_jng::safetensors_to_jng(&model, &policy, &staging.join(&file), &opts).and_then(|summary| {
        if cancel.is_cancelled() {
            return Err(NanoError::Cancelled);
        }
        std::fs::rename(&staging, &out)?;
        Ok(summary)
    });
    let summary = match result {
        Ok(s) => s,
        Err(e) => {
            let _ = std::fs::remove_dir_all(&staging);
            return Err(e);
        }
    };
    let parent = registry.extra(&rec.spec.id)?.and_then(|e| e.provenance);
    let identified = registry.identified(rec)?;
    let text = parent.as_ref().and_then(|p| p.license.text.clone());
    let provenance = Provenance {
        source: Source::Derived,
        repo: None,
        revision: None,
        files: Vec::new(),
        license: LicenseRecord::from_identified(&identified, text),
        parents: parent.into_iter().collect(),
        operations: vec![OperationRecord {
            kind: op,
            tool_version: tool_version(),
            params_json: serde_json::json!({
                "conversion": "safetensors-to-jng",
                "source_model": rec.spec.id,
                "source_sha256": rec.spec.sha256,
                "codec": req.codec,
                "total_bytes": summary.total_bytes,
            }),
            at: unix_now(),
        }],
    };
    let main = out.join(&file);
    match registry.add_derived(&main, &ModelId::new(req.name.clone()), req.display_name.clone(), provenance, None) {
        Ok(r) => Ok(r),
        Err(e) => {
            let _ = std::fs::remove_dir_all(&out);
            Err(e)
        }
    }
}

// ------------------------------------------------------------------ fusion

fn fusion_dir(registry: &ModelRegistry, id: &str) -> NanoResult<(ModelRecord, PathBuf)> {
    let rec = registry.get(&ModelId::new(id))?;
    if rec.spec.format != ModelFormat::Safetensors {
        return Err(NanoError::InvalidInput(format!(
            "`{id}` is {}; fusion works on safetensors models",
            rec.spec.format.as_str()
        )));
    }
    let p = local_path(registry, &rec)?;
    Ok((rec, p))
}

/// Merge compatibility of registered safetensors models (nano-fusion report).
pub fn fusion_analyze(
    registry: &ModelRegistry,
    models: &[String],
    base: Option<&str>,
    similarity: bool,
) -> NanoResult<nano_fusion::CompatibilityReport> {
    if models.len() < 2 || models.len() > 8 {
        return Err(NanoError::InvalidInput("give 2..=8 models".into()));
    }
    let mut opened = Vec::new();
    for m in models {
        let (_, dir) = fusion_dir(registry, m)?;
        opened.push(nano_fusion::FusionModel::open(&dir)?);
    }
    let base = match base {
        Some(b) => Some(
            models
                .iter()
                .position(|m| m == b)
                .ok_or_else(|| NanoError::InvalidInput(format!("base `{b}` must be one of the models")))?,
        ),
        None => None,
    };
    let opts =
        nano_fusion::AnalyzeOptions { base, similarity, max_elements_per_tensor: 1 << 16, keep_per_tensor: false };
    nano_fusion::analyze_with(&opened, &opts)
}

#[derive(Debug, Clone, Deserialize)]
pub struct MergeRequest {
    /// Registered safetensors models, in merge order.
    pub models: Vec<String>,
    /// Base model (task arithmetic, TIES, DARE).
    #[serde(default)]
    pub base: Option<String>,
    /// nano-fusion method object: `{"method": "linear", "weights": [0.5, 0.5]}`, ...
    pub method: nano_fusion::MergeMethod,
    #[serde(default)]
    pub seed: u64,
    pub name: String,
    #[serde(default)]
    pub display_name: Option<String>,
    #[serde(default)]
    pub destination: Option<PathBuf>,
    #[serde(default)]
    pub accept_license: bool,
    #[serde(default)]
    pub commercial: bool,
}

pub struct MergePlan {
    pub spec: nano_fusion::MergeSpec,
    pub inputs: Vec<ModelRecord>,
    pub combined: Combined,
}

impl std::fmt::Debug for MergePlan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MergePlan").field("spec", &self.spec).finish_non_exhaustive()
    }
}

/// Preflight of a merge: inputs, output location, license (Merge, then CreateDerivative).
pub fn merge_preflight(
    registry: &ModelRegistry,
    req: &MergeRequest,
    by: &str,
) -> NanoResult<Result<MergePlan, LicenseBlock>> {
    if req.models.is_empty() || req.models.len() > 8 {
        return Err(NanoError::InvalidInput("give 1..=8 input models".into()));
    }
    output_dir(registry, req.destination.as_deref(), &req.name)?;
    let mut inputs = Vec::new();
    let mut dirs = Vec::new();
    for m in &req.models {
        let (rec, dir) = fusion_dir(registry, m)?;
        inputs.push(rec);
        dirs.push(dir);
    }
    let base = match &req.base {
        Some(b) => {
            let (rec, dir) = fusion_dir(registry, b)?;
            inputs.push(rec);
            Some(dir)
        }
        None => None,
    };
    let mut spec = nano_fusion::MergeSpec::new(dirs, base, req.method.clone());
    spec.seed = req.seed;
    spec.validate()?;
    let lic: Vec<LicenseInput> =
        inputs.iter().map(|r| LicenseInput::of_model(registry, r)).collect::<NanoResult<_>>()?;
    let ctx = UseContext { commercial: req.commercial, will_distribute: false };
    let combined = match license_gate(registry, &lic, Operation::Merge, ctx, req.accept_license, by)? {
        Ok(c) => c,
        Err(b) => return Ok(Err(b)),
    };
    if let Err(b) = license_gate(registry, &lic, Operation::CreateDerivative, ctx, req.accept_license, by)? {
        return Ok(Err(b));
    }
    Ok(Ok(MergePlan { spec, inputs, combined }))
}

/// Run a merge and register the output. Cancellation is checked before and after the
/// merge pass (nano-fusion has no mid-pass hook): a cancelled merge's output is deleted.
pub fn merge_models(
    registry: &ModelRegistry,
    req: &MergeRequest,
    plan: &MergePlan,
    cancel: &CancellationToken,
) -> NanoResult<(ModelRecord, serde_json::Value)> {
    let (_, out) = output_dir(registry, req.destination.as_deref(), &req.name)?;
    if cancel.is_cancelled() {
        return Err(NanoError::Cancelled);
    }
    let outcome = nano_fusion::merge_with(&plan.spec, &out, &nano_fusion::MergeOptions::default())?;
    let cleanup = |e: NanoError| {
        let _ = std::fs::remove_dir_all(&out);
        e
    };
    if cancel.is_cancelled() {
        return Err(cleanup(NanoError::Cancelled));
    }
    let notice = nano_license::notice_text(&req.name, &plan.combined).map_err(cleanup)?;
    std::fs::write(out.join("NOTICE"), notice).map_err(|e| cleanup(e.into()))?;
    // Parent provenance and license texts.
    let mut parents = Vec::new();
    let mut texts: Vec<String> = Vec::new();
    for r in &plan.inputs {
        let p = registry.extra(&r.spec.id)?.and_then(|e| e.provenance);
        if let Some(t) = p.as_ref().and_then(|p| p.license.text.clone())
            && !texts.contains(&t)
        {
            texts.push(t);
        }
        parents.extend(p);
    }
    if nano_infer::license::read_license_file(&out).is_none() && texts.len() == 1 {
        std::fs::write(out.join("LICENSE"), &texts[0]).map_err(|e| cleanup(e.into()))?;
    }
    let keys: std::collections::BTreeSet<String> =
        plan.inputs.iter().map(|r| registry.license_key(r)).collect::<NanoResult<_>>()?;
    let license = (keys.len() > 1).then(|| {
        let names: Vec<String> = plan.combined.inputs.iter().map(|i| i.license.clone()).collect();
        License { spdx: None, name: format!("combination: {}", names.join(" + ")), requires_acceptance: true }
    });
    let identified_first = registry.identified(&plan.inputs[0])?;
    let provenance = Provenance {
        source: Source::Derived,
        repo: None,
        revision: None,
        files: Vec::new(),
        license: LicenseRecord::from_identified(&identified_first, texts.first().cloned()),
        parents,
        operations: vec![OperationRecord {
            kind: Operation::Merge,
            tool_version: tool_version(),
            params_json: serde_json::json!({
                "inputs": req.models, "base": req.base, "method": req.method, "seed": req.seed,
            }),
            at: unix_now(),
        }],
    };
    let rec = registry
        .add_derived(&out, &ModelId::new(req.name.clone()), req.display_name.clone(), provenance, license)
        .map_err(cleanup)?;
    let summary = serde_json::json!({
        "method": outcome.method,
        "validation": outcome.validation,
        "files": outcome.files,
        "timings": outcome.timings,
        "license": plan.combined,
    });
    Ok((rec, summary))
}

// ------------------------------------------------------------------ hardware

/// Hardware report; the memory-bandwidth and disk-read tests run only when asked.
pub fn hardware_report(bandwidth: bool, disk: Option<PathBuf>) -> nano_resources::HardwareReport {
    let opts = nano_resources::HardwareOptions {
        measure_memory_bandwidth: bandwidth,
        read_test: disk.map(nano_resources::ReadTestOptions::new),
        ..Default::default()
    };
    nano_resources::detect_hardware(&opts)
}

/// Can this machine run `model`, and with which settings? For formats without a runtime
/// yet, the answer is about memory only (noted).
pub fn recommend_for(
    registry: &ModelRegistry,
    id: &ModelId,
    context: Option<u32>,
    vision_max_side_px: u32,
) -> NanoResult<serde_json::Value> {
    let rec = registry.get(id)?;
    let s = &rec.spec;
    let weight_bytes = s.size_bytes.unwrap_or(0);
    if weight_bytes == 0 && s.parameters.is_none() {
        return Err(NanoError::InvalidInput(format!("`{id}` has no local weights to size")));
    }
    let max_context = context.or(s.context_length).unwrap_or(4096).max(256);
    // A model the Jafari runtime runs: weights and KV as that runtime holds them (its probe:
    // int4/int8 repacks at kernel size, f32 KV cache), not the file size and llama.cpp's f16.
    let runtime = (s.format.runtime_pending() && !s.runtime_pending())
        .then_some(rec.path.as_deref())
        .flatten()
        .and_then(|p| nano_infer::neural::probe::Container::open(s.format, p).ok())
        .and_then(|c| nano_infer::neural::probe::Probe::run(&c).ok());
    let (weight_bytes, kv_bytes_per_token) = match &runtime {
        Some(p) => (p.weights_bytes, Some(p.kv_bytes_per_token())),
        None => (weight_bytes, s.kv_bytes_per_token),
    };
    // An enabled vision projector is loaded with the model: its weights and the image
    // encoder's compute buffer (docs/platform/vision.md) count as weights here.
    let est = nano_infer::EstimatorParams { vision_max_side_px, ..Default::default() };
    let projector = s.projector.as_ref().filter(|_| s.vision_ready());
    let projector_bytes = projector.map_or(0, |p| p.size_bytes + est.projector_compute_bytes(p.pixels_per_token));
    let weight_bytes = weight_bytes + projector_bytes;
    let req = nano_resources::ModelRequirements {
        params: s.parameters.unwrap_or(0),
        active_params: None,
        weight_bytes,
        kv_bytes_per_token: kv_bytes_per_token.unwrap_or(0),
        max_context,
    };
    let report = hardware_report(false, None);
    let facts = report.facts(rec.path.as_deref());
    let r = nano_resources::recommend(&facts, &req, &nano_resources::RecommendOptions::default());
    let mut notes = Vec::new();
    if s.runtime_pending() {
        notes.push(format!(
            "this {} model does not run on the Jafari runtime (see its compatibility report); figures are for memory only",
            s.format.as_str()
        ));
    } else if s.format.runtime_pending() {
        notes.push(format!(
            "{} models run on the Jafari runtime (CPU): weights in their stored precision, f32 KV cache",
            s.format.as_str()
        ));
    }
    if kv_bytes_per_token.is_none() {
        notes.push("KV cache size unknown (no config); context estimate ignores it".to_string());
    }
    if let Some(p) = projector {
        notes.push(format!(
            "includes the vision projector {} ({} MiB + {} MiB image encoder buffer); switch vision off for this \
             model to save it",
            p.file,
            p.size_bytes >> 20,
            (projector_bytes - p.size_bytes) >> 20
        ));
    }
    Ok(serde_json::json!({
        "model": id,
        "format": s.format,
        "requirements": req,
        "kv_dtype": if runtime.is_some() { "f32" } else { "f16" },
        "vision": s.projector.as_ref().map(|p| serde_json::json!({
            "projector": p.file,
            "enabled": p.enabled,
            "projector_bytes": p.size_bytes,
            "included_bytes": projector_bytes,
        })),
        "recommendation": r,
        "notes": notes,
    }))
}
