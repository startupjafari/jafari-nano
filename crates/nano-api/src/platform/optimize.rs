//! `genome optimize` (ТЗ-3 §9, §17, §18): the Jafari Nano Optimization pipeline
//! (`nano-pipeline`) as a daemon job and a CLI command.
//!
//! - **Inputs** are server paths: the source is a registered safetensors model; the
//!   calibration and evaluation texts are files inside the models directory /
//!   `inference.allowed_dirs`, or — when omitted — the documented defaults
//!   `<data_dir>/optimize/texts/{calibration,evaluation}.txt` (nothing is bundled: the user
//!   puts texts there). The two texts must be different files: the evaluation is held out.
//! - **License**: `quantize`, `modify_weights`, `create_derivative` are checked like
//!   convert/merge (`Forbidden` → refused, `RequiresConfirmation` → 409 until accepted).
//!   The pipeline's own license stage then sees the registry's decision as acceptances.
//! - **Resumable**: the work directory `<data_dir>/optimize/work/<model>-<sha>` keeps the
//!   statistics, baseline, Hessians, candidate menus and sensitivities; a cancelled or
//!   interrupted run continues from there (any profile of the same model reuses it).
//!   One run per work directory at a time.
//! - **Result**: a model that passed the Quality Guard is registered as a derived `.jng`
//!   with provenance (parent, pipeline summary, Quality Guard verdict). If no attempt
//!   passed, **nothing** is registered and the result carries the true numbers. The full
//!   report is embedded in the result and written to `<data_dir>/optimize/reports/`.

use super::ops::{LicenseBlock, LicenseInput, license_gate, output_dir, unix_now};
use nano_core::{ModelFormat, ModelId, NanoError, NanoResult};
use nano_infer::{ModelRecord, ModelRegistry};
use nano_license::{Acceptance, LicenseRecord, Operation, OperationRecord, Provenance, Source, UseContext};
use nano_pipeline::data::TextSpec;
/// Pipeline types callers of [`run_optimize`] need (the CLI's in-process mode).
pub use nano_pipeline::{CancelToken, ProfileKind, ProgressEvent, Stage};
use nano_pipeline::{CustomProfile, EmbeddingPolicy, Family, PipelineConfig, Reporter};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// The operations local optimization performs (as `nano_pipeline::license::OPERATIONS`).
pub const OPERATIONS: [Operation; 3] = nano_pipeline::license::OPERATIONS;

/// Bounds of the request's numeric knobs.
const TOKENS: std::ops::RangeInclusive<usize> = 128..=65_536;
const SENSITIVITY_TOKENS: std::ops::RangeInclusive<usize> = 32..=4_096;
const CONTEXT: std::ops::RangeInclusive<usize> = 32..=4_096;

/// Targets of the `custom` profile.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CustomTargets {
    /// Bits per weight of the decoder's linear weights (true stored size).
    pub target_bits: f64,
    /// Mean KL(source ‖ optimized) per token on the evaluation text, nats.
    pub max_kl: f64,
    pub max_ppl_ratio: f64,
    #[serde(default)]
    pub min_top1: f64,
    /// Only encodings the runtime executes natively (int4/int8 kernels).
    #[serde(default)]
    pub native_only: bool,
    /// Embeddings / `lm_head` storage; default `int8`.
    #[serde(default)]
    pub embeddings: Option<EmbeddingPolicy>,
    /// Codec families the allocator may use; default all lossy families.
    #[serde(default)]
    pub families: Option<Vec<Family>>,
}

impl CustomTargets {
    fn to_profile(&self) -> NanoResult<CustomProfile> {
        let finite = [self.target_bits, self.max_kl, self.max_ppl_ratio, self.min_top1].iter().all(|v| v.is_finite());
        if !finite
            || self.max_kl < 0.0
            || self.max_ppl_ratio < 1.0
            || !(0.0..=1.0).contains(&self.min_top1)
            || !(0.5..=32.0).contains(&self.target_bits)
        {
            return Err(NanoError::InvalidInput(
                "custom targets: target_bits 0.5..=32, max_kl ≥ 0, max_ppl_ratio ≥ 1, min_top1 0..=1".into(),
            ));
        }
        let families = match &self.families {
            Some(f) if f.is_empty() => {
                return Err(NanoError::InvalidInput("custom targets: give at least one codec family".into()));
            }
            Some(f) => f.iter().copied().collect(),
            None => Family::ALL.into_iter().filter(|f| *f != Family::Lossless).collect(),
        };
        Ok(CustomProfile {
            body_bits: self.target_bits,
            max_kl: self.max_kl,
            max_ppl_ratio: self.max_ppl_ratio,
            min_top1: self.min_top1,
            families,
            native_only: self.native_only,
            embeddings: self.embeddings.unwrap_or(EmbeddingPolicy::Int8),
        })
    }
}

/// `POST /api/v1/genome/optimize`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OptimizeRequest {
    /// Registered safetensors model.
    pub model: String,
    pub profile: ProfileKind,
    /// Required for (and only for) `profile = custom`.
    #[serde(default)]
    pub custom: Option<CustomTargets>,
    /// Calibration text (server path inside the allowed dirs); default
    /// `<data_dir>/optimize/texts/calibration.txt`.
    #[serde(default)]
    pub calibration: Option<PathBuf>,
    /// Held-out evaluation text for the baseline and the Quality Guard; default
    /// `<data_dir>/optimize/texts/evaluation.txt`.
    #[serde(default)]
    pub evaluation: Option<PathBuf>,
    /// Tokens of the calibration text (default 8192).
    #[serde(default)]
    pub calibration_tokens: Option<usize>,
    /// Tokens of the evaluation text (default 8192).
    #[serde(default)]
    pub evaluation_tokens: Option<usize>,
    /// Tokens for the sensitivity probes, taken from the calibration text after the
    /// calibration tokens (default 256).
    #[serde(default)]
    pub sensitivity_tokens: Option<usize>,
    /// Window length for calibration and evaluation (default 512).
    #[serde(default)]
    pub context: Option<usize>,
    /// Id (and directory name) of the new model; default `<model>-<profile>`.
    #[serde(default)]
    pub name: Option<String>,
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

impl OptimizeRequest {
    pub fn name(&self) -> String {
        self.name.clone().unwrap_or_else(|| format!("{}-{}", self.model, self.profile.name()))
    }
}

/// Everything checked before the job starts.
#[derive(Debug, Clone)]
pub struct OptimizePlan {
    pub source: ModelRecord,
    pub model_dir: PathBuf,
    pub name: String,
    pub custom: Option<CustomProfile>,
    pub calibration: PathBuf,
    pub evaluation: PathBuf,
    pub work_dir: PathBuf,
    pub reports_dir: PathBuf,
    /// The registry's license decisions, in the form the pipeline's license stage reads.
    pub acceptances: Vec<Acceptance>,
}

/// Default text locations (documented in docs/platform/optimize-wiring.md).
pub fn default_text(data_dir: &Path, which: &str) -> PathBuf {
    data_dir.join("optimize").join("texts").join(format!("{which}.txt"))
}

fn text_path(
    registry: &ModelRegistry,
    data_dir: &Path,
    given: Option<&Path>,
    which: &str,
    field: &str,
) -> NanoResult<PathBuf> {
    let p = match given {
        Some(p) => super::paths::allowed_path(registry, p)?,
        None => {
            let d = default_text(data_dir, which);
            if !d.is_file() {
                return Err(NanoError::InvalidInput(format!(
                    "no {which} text: give `{field}` (a text file on the server, inside the models directory or \
                     inference.allowed_dirs) or put one at {}",
                    d.display()
                )));
            }
            d
        }
    };
    let meta =
        std::fs::metadata(&p).map_err(|e| NanoError::InvalidInput(format!("{which} text {}: {e}", p.display())))?;
    if !meta.is_file() {
        return Err(NanoError::InvalidInput(format!("{which} text {} is not a file", p.display())));
    }
    Ok(p.canonicalize()?)
}

fn bounded(v: Option<usize>, default: usize, range: std::ops::RangeInclusive<usize>, what: &str) -> NanoResult<usize> {
    let v = v.unwrap_or(default);
    if range.contains(&v) {
        Ok(v)
    } else {
        Err(NanoError::InvalidInput(format!("{what} must be in {}..={}, got {v}", range.start(), range.end())))
    }
}

/// File-name-safe form of a model id.
fn slug(id: &str) -> String {
    id.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' }).take(64).collect()
}

/// Preflight: request, source, output location, texts and the license (three operations).
pub fn optimize_preflight(
    registry: &ModelRegistry,
    data_dir: &Path,
    req: &OptimizeRequest,
    by: &str,
) -> NanoResult<Result<OptimizePlan, LicenseBlock>> {
    let custom = match (req.profile, &req.custom) {
        (ProfileKind::Custom, Some(c)) => Some(c.to_profile()?),
        (ProfileKind::Custom, None) => {
            return Err(NanoError::InvalidInput("profile `custom` needs `custom` targets".into()));
        }
        (p, Some(_)) => {
            return Err(NanoError::InvalidInput(format!(
                "`custom` targets apply to profile `custom` only, not `{}`",
                p.name()
            )));
        }
        (_, None) => None,
    };
    bounded(req.calibration_tokens, 8192, TOKENS, "calibration_tokens")?;
    bounded(req.evaluation_tokens, 8192, TOKENS, "evaluation_tokens")?;
    bounded(req.sensitivity_tokens, 256, SENSITIVITY_TOKENS, "sensitivity_tokens")?;
    bounded(req.context, 512, CONTEXT, "context")?;
    let source = registry.get(&ModelId::new(req.model.clone()))?;
    if source.spec.format != ModelFormat::Safetensors {
        return Err(NanoError::InvalidInput(format!(
            "`{}` is {}; optimization reads a safetensors model",
            req.model,
            source.spec.format.as_str()
        )));
    }
    let model_dir = registry.resolve_local_path(&source)?;
    let model_dir = if model_dir.is_dir() { model_dir } else { model_dir.parent().unwrap_or(&model_dir).to_path_buf() };
    let name = req.name();
    output_dir(registry, req.destination.as_deref(), &name)?;
    let calibration = text_path(registry, data_dir, req.calibration.as_deref(), "calibration", "calibration")?;
    let evaluation = text_path(registry, data_dir, req.evaluation.as_deref(), "evaluation", "evaluation")?;
    if calibration == evaluation {
        return Err(NanoError::InvalidInput(
            "calibration and evaluation must be different texts: the evaluation is held out".into(),
        ));
    }

    // License: the three operations, like merge checks two.
    let ctx = UseContext { commercial: req.commercial, will_distribute: false };
    let input = LicenseInput::of_model(registry, &source)?;
    for op in OPERATIONS {
        if let Err(b) = license_gate(registry, std::slice::from_ref(&input), op, ctx, req.accept_license, by)? {
            return Ok(Err(b));
        }
    }
    // The pipeline identifies the license from the model directory and keys its
    // questions by its own hash. The registry (which also knows the hub's license and the
    // user's stored decisions) has just allowed all three operations; hand that decision
    // over, so the pipeline does not ask again. `Forbidden` there still stops the run.
    let own = nano_pipeline::license::check_model(&model_dir, &[])?;
    let acceptances = OPERATIONS
        .iter()
        .map(|&operation| Acceptance {
            license_hash: own.license_hash.clone(),
            operation,
            context: UseContext::PERSONAL,
            accepted_at: unix_now(),
            by: by.to_string(),
        })
        .collect();

    let sha = source.spec.sha256.as_deref().unwrap_or("nosha");
    let work_dir =
        data_dir.join("optimize").join("work").join(format!("{}-{}", slug(&req.model), &sha[..sha.len().min(16)]));
    let reports_dir = data_dir.join("optimize").join("reports");
    Ok(Ok(OptimizePlan {
        source,
        model_dir,
        name,
        custom,
        calibration,
        evaluation,
        work_dir,
        reports_dir,
        acceptances,
    }))
}

/// Work directories with a run in progress (one run per directory).
static RUNNING: Mutex<Option<HashSet<PathBuf>>> = Mutex::new(None);

struct WorkLock(PathBuf);

impl WorkLock {
    fn take(dir: &Path) -> NanoResult<WorkLock> {
        let mut g = RUNNING.lock().unwrap_or_else(|e| e.into_inner());
        let set = g.get_or_insert_with(HashSet::new);
        if !set.insert(dir.to_path_buf()) {
            return Err(NanoError::ResourceExhausted(format!(
                "an optimization of this model is already running (work directory {})",
                dir.display()
            )));
        }
        Ok(WorkLock(dir.to_path_buf()))
    }
}

impl Drop for WorkLock {
    fn drop(&mut self) {
        let mut g = RUNNING.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(set) = g.as_mut() {
            set.remove(&self.0);
        }
    }
}

/// The pipeline configuration of a request.
pub fn pipeline_config(req: &OptimizeRequest, plan: &OptimizePlan, out: &Path) -> NanoResult<PipelineConfig> {
    let mut cfg = PipelineConfig::new(&plan.model_dir, &plan.reports_dir, &plan.work_dir, out, req.profile);
    cfg.custom = plan.custom.clone();
    cfg.acceptances = plan.acceptances.clone();
    cfg.calibration = TextSpec {
        path: plan.calibration.clone(),
        skip: 0,
        tokens: bounded(req.calibration_tokens, 8192, TOKENS, "")?,
    };
    cfg.heldout =
        TextSpec { path: plan.evaluation.clone(), skip: 0, tokens: bounded(req.evaluation_tokens, 8192, TOKENS, "")? };
    cfg.sensitivity_tokens = bounded(req.sensitivity_tokens, 256, SENSITIVITY_TOKENS, "")?;
    cfg.ctx = bounded(req.context, 512, CONTEXT, "")?;
    cfg.validate()?;
    Ok(cfg)
}

fn move_file(from: &Path, to: &Path) -> NanoResult<()> {
    if std::fs::rename(from, to).is_err() {
        std::fs::copy(from, to)?;
        std::fs::remove_file(from)?;
    }
    Ok(())
}

/// What a finished run produced (the job result).
#[derive(Debug, Clone, Serialize)]
pub struct OptimizeResult {
    /// The Quality Guard accepted an attempt and the model is registered.
    pub passed: bool,
    /// `passed` or `failed-quality-guard`.
    pub status: String,
    pub model: Option<ModelRecord>,
    pub report_json: PathBuf,
    pub report_md: PathBuf,
    pub work_dir: PathBuf,
    /// The full pipeline report (`nano_pipeline::report::Report`).
    pub report: serde_json::Value,
}

/// The report without the per-tensor table, for provenance.
fn report_summary(report: &serde_json::Value) -> serde_json::Value {
    let mut r = report.clone();
    if let Some(o) = r.as_object_mut() {
        o.remove("tensors");
        o.remove("statistics");
    }
    r
}

/// Run the pipeline for a preflighted request; register the result if it passed.
/// `cancel` stops the run at the next unit of work (the work directory stays resumable).
pub fn run_optimize(
    registry: &ModelRegistry,
    req: &OptimizeRequest,
    plan: &OptimizePlan,
    cancel: &CancelToken,
    progress: &(dyn Fn(&nano_pipeline::ProgressEvent) + Sync),
) -> NanoResult<OptimizeResult> {
    let _lock = WorkLock::take(&plan.work_dir)?;
    let (root, out) = output_dir(registry, req.destination.as_deref(), &plan.name)?;
    std::fs::create_dir_all(&plan.reports_dir)?;
    let staging = root.join(format!(".partial-{}", uuid::Uuid::new_v4().simple()));
    std::fs::create_dir_all(&staging)?;
    let file = format!("{}.jng", plan.name);
    let result = (|| {
        let cfg = pipeline_config(req, plan, &staging.join(&file))?;
        let rep = Reporter::new(progress, cancel.clone());
        nano_pipeline::run(&cfg, &rep)
    })();
    let outcome = match result {
        Ok(o) => o,
        Err(e) => {
            let _ = std::fs::remove_dir_all(&staging);
            return Err(e);
        }
    };
    // Reports go to the data directory (kept for passed and failed runs alike).
    let stamp = format!("{}-{}", plan.name, unix_now());
    let report_json = plan.reports_dir.join(format!("{stamp}.report.json"));
    let report_md = plan.reports_dir.join(format!("{stamp}.report.md"));
    let moved = move_file(&outcome.report_json, &report_json).and_then(|_| move_file(&outcome.report_md, &report_md));
    let report = match moved.and(serde_json::to_value(&outcome.report).map_err(|e| NanoError::Internal(e.to_string())))
    {
        Ok(r) => r,
        Err(e) => {
            let _ = std::fs::remove_dir_all(&staging);
            return Err(e);
        }
    };
    let Some(main_staged) = outcome.output else {
        let _ = std::fs::remove_dir_all(&staging);
        return Ok(OptimizeResult {
            passed: false,
            status: outcome.report.status.clone(),
            model: None,
            report_json,
            report_md,
            work_dir: plan.work_dir.clone(),
            report,
        });
    };
    if cancel.is_cancelled() {
        let _ = std::fs::remove_dir_all(&staging);
        return Err(NanoError::Cancelled);
    }
    let staged_name = main_staged.file_name().map(|n| n.to_os_string());
    if let Err(e) = std::fs::rename(&staging, &out) {
        let _ = std::fs::remove_dir_all(&staging);
        return Err(e.into());
    }
    let main = out.join(staged_name.unwrap_or_else(|| file.clone().into()));

    let parent = registry.extra(&plan.source.spec.id)?.and_then(|e| e.provenance);
    let identified = registry.identified(&plan.source)?;
    let text = parent.as_ref().and_then(|p| p.license.text.clone());
    let provenance = Provenance {
        source: Source::Derived,
        repo: None,
        revision: None,
        files: Vec::new(),
        license: LicenseRecord::from_identified(&identified, text),
        parents: parent.into_iter().collect(),
        operations: vec![OperationRecord {
            kind: Operation::Quantize,
            tool_version: format!("jafari-nano {}", env!("CARGO_PKG_VERSION")),
            params_json: serde_json::json!({
                "pipeline": "jafari-nano-optimization",
                "operations": OPERATIONS.iter().map(|o| o.key()).collect::<Vec<_>>(),
                "source_model": plan.source.spec.id,
                "source_sha256": plan.source.spec.sha256,
                "profile": req.profile.name(),
                "custom": req.custom,
                "report_json": report_json,
                "report": report_summary(&report),
            }),
            at: unix_now(),
        }],
    };
    let rec =
        match registry.add_derived(&main, &ModelId::new(plan.name.clone()), req.display_name.clone(), provenance, None)
        {
            Ok(r) => r,
            Err(e) => {
                let _ = std::fs::remove_dir_all(&out);
                return Err(e);
            }
        };
    Ok(OptimizeResult {
        passed: true,
        status: outcome.report.status.clone(),
        model: Some(rec),
        report_json,
        report_md,
        work_dir: plan.work_dir.clone(),
        report,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requests_parse_and_custom_is_validated() {
        let r: OptimizeRequest = serde_json::from_value(serde_json::json!({
            "model": "m", "profile": "maximum-performance"
        }))
        .unwrap();
        assert_eq!((r.profile, r.name()), (ProfileKind::MaximumPerformance, "m-maximum-performance".to_string()));
        assert!(
            serde_json::from_value::<OptimizeRequest>(serde_json::json!({"model": "m", "profile": "fast"})).is_err()
        );
        assert!(
            serde_json::from_value::<OptimizeRequest>(serde_json::json!({"model": "m", "profile": "auto", "x": 1}))
                .is_err()
        );
        let c = CustomTargets {
            target_bits: 4.0,
            max_kl: 0.1,
            max_ppl_ratio: 1.1,
            min_top1: 0.8,
            native_only: true,
            embeddings: None,
            families: None,
        };
        let p = c.to_profile().unwrap();
        assert_eq!(p.embeddings, EmbeddingPolicy::Int8);
        assert!(!p.families.contains(&Family::Lossless) && p.families.contains(&Family::Gptq));
        for bad in [
            CustomTargets { target_bits: 0.1, ..c.clone() },
            CustomTargets { max_ppl_ratio: 0.9, ..c.clone() },
            CustomTargets { max_kl: f64::NAN, ..c.clone() },
            CustomTargets { min_top1: 2.0, ..c.clone() },
            CustomTargets { families: Some(Vec::new()), ..c.clone() },
        ] {
            assert!(bad.to_profile().is_err(), "{bad:?}");
        }
    }

    #[test]
    fn one_run_per_work_directory() {
        let a = WorkLock::take(Path::new("/w/a")).unwrap();
        assert!(WorkLock::take(Path::new("/w/a")).is_err());
        let b = WorkLock::take(Path::new("/w/b")).unwrap();
        drop(a);
        let _a2 = WorkLock::take(Path::new("/w/a")).unwrap();
        drop(b);
        assert_eq!(slug("org/Model:v1"), "org_Model_v1");
    }
}
