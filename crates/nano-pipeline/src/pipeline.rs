//! The Jafari Nano Optimization pipeline (ТЗ-3 §9): orchestration of the stages.
//!
//! [`prepare`] runs everything that does not depend on the final choice (license, analysis,
//! statistics, baseline, calibration, candidate menus, sensitivity) and leaves the results
//! in the work directory, so an interrupted run resumes and the experiments reuse one
//! preparation for many configurations. [`optimize`] allocates bits for the profile, writes
//! the `.jng`, runs the Quality Guard with repairs, benchmarks the result and writes the
//! report.

use crate::allocation::{self, Plan};
use crate::analyze::{self, EMBED, HEAD, ModelInfo, TensorStats};
use crate::assemble::{self, Precision, Sections};
use crate::bench::{self, Speed};
use crate::calib::{self, CalibSummary};
use crate::candidates::{self, TensorMenu};
use crate::data::{self, TextId, TextSpec};
use crate::guard::{self, Evaluator, Quality, Reference, RuntimeEvaluator};
use crate::hw::{self, Hardware};
use crate::license::{self, LicenseOutcome};
use crate::profile::{self, CustomProfile, EmbeddingPolicy, ProfileKind, Targets};
use crate::progress::{Reporter, Stage};
use crate::report::{self, Report, StageTiming};
use crate::sensitivity::{self, Sensitivities, SensitivityTable};
use crate::spec::{Family, Spec, research_menu};
use crate::work::{StageRecord, WorkDir, fingerprint, read_json, sha256_file, write_json};
use nano_core::{NanoError, NanoResult};
use nano_kernels::Exec;
use nano_license::Acceptance;
use nano_runtime::mem::cpu_seconds;
use nano_runtime::{LoadOptions, Model, Tokenizer};
use nano_tensor::{SafetensorsModel, TensorSource};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// Benchmark settings (prompt taken from the held-out text).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BenchSpec {
    pub prompt_tokens: usize,
    pub decode_tokens: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineConfig {
    pub model_dir: PathBuf,
    pub work_dir: PathBuf,
    /// The optimized model (`.jng`); the report goes next to it (`.report.json` / `.md`).
    pub out: PathBuf,
    pub profile: ProfileKind,
    pub custom: Option<CustomProfile>,
    /// Stored license answers of the user (RequiresConfirmation passes only with these).
    #[serde(skip)]
    pub acceptances: Vec<Acceptance>,
    /// Calibration text — must not overlap the held-out text.
    pub calibration: TextSpec,
    /// Evaluation text for the baseline and the Quality Guard.
    pub heldout: TextSpec,
    /// Tokens for the sensitivity probes, taken from the calibration file right after the
    /// calibration tokens.
    pub sensitivity_tokens: usize,
    pub ctx: usize,
    pub threads: usize,
    pub seed: u64,
    /// Candidate menu; `None` = derived from the profile.
    pub menu: Option<Vec<Spec>>,
    pub probe: Spec,
    /// Extra probes, one per codec family, whose sensitivities replace the primary probe's
    /// for candidates of that family. Probes of families the profile does not allow are
    /// skipped. Default: GPTQ, Hadamard+GPTQ and VQ at ≈3 bits — measured on SmolLM2-135M,
    /// they cut the KL of the allocated mix by 13–16 % at equal size
    /// (docs/research/JNG_RESEARCH.md).
    #[serde(default)]
    pub family_probes: Vec<Spec>,
    pub bench: Option<BenchSpec>,
}

impl PipelineConfig {
    /// Defaults for a model and the wikitext-2 files in `data_dir`.
    pub fn new(model_dir: &Path, data_dir: &Path, work_dir: &Path, out: &Path, profile: ProfileKind) -> Self {
        Self {
            model_dir: model_dir.to_path_buf(),
            work_dir: work_dir.to_path_buf(),
            out: out.to_path_buf(),
            profile,
            custom: None,
            acceptances: Vec::new(),
            calibration: TextSpec { path: data_dir.join("wikitext2-train.txt"), skip: 0, tokens: 8192 },
            heldout: TextSpec { path: data_dir.join("wikitext2-test.txt"), skip: 0, tokens: 8192 },
            sensitivity_tokens: 256,
            ctx: 512,
            threads: 0,
            seed: 0x4a4e47,
            menu: None,
            probe: Spec::Rtn { bits: 3, group: 128, sym: false },
            family_probes: vec![
                Spec::Gptq { bits: 3, group: 128, sym: false, rotate: false },
                Spec::Gptq { bits: 3, group: 128, sym: false, rotate: true },
                Spec::Vq { dim: 3, bits: 9 },
            ],
            bench: Some(BenchSpec { prompt_tokens: 128, decode_tokens: 32 }),
        }
    }

    pub fn validate(&self) -> NanoResult<()> {
        if self.ctx < 2 || self.calibration.tokens < 2 || self.heldout.tokens < 2 {
            return Err(NanoError::InvalidInput("ctx and token counts must be ≥ 2".into()));
        }
        let same = std::fs::canonicalize(&self.calibration.path).ok() == std::fs::canonicalize(&self.heldout.path).ok();
        if same {
            let (a, b) = (&self.calibration, &self.heldout);
            let calib_end = a.skip + a.tokens + self.sensitivity_tokens;
            if a.skip < b.skip + b.tokens && b.skip < calib_end {
                return Err(NanoError::InvalidInput(
                    "calibration/sensitivity tokens overlap the held-out tokens: evaluation must be held out".into(),
                ));
            }
        }
        Ok(())
    }
}

/// The menu a profile needs (always with lossless and the sensitivity probe).
pub fn menu_for(t: &Targets, probe: &Spec) -> Vec<Spec> {
    let mut m: Vec<Spec> = research_menu()
        .into_iter()
        .filter(|s| t.families.contains(&s.family()) || *s == Spec::Lossless || s == probe)
        .collect();
    if !m.contains(probe) {
        m.push(probe.clone());
    }
    m
}

/// Everything before allocation.
pub struct Prepared {
    pub cfg: PipelineConfig,
    pub work: WorkDir,
    pub src: Arc<SafetensorsModel>,
    pub info: ModelInfo,
    pub hardware: Hardware,
    pub targets: Targets,
    pub license: LicenseOutcome,
    pub source_files: Vec<nano_license::FileRecord>,
    pub reference_model: Model,
    pub tokenizer: Tokenizer,
    pub reference: Reference,
    pub heldout_id: TextId,
    pub calibration_id: Option<TextId>,
    pub sensitivity_id: Option<TextId>,
    pub calib: Option<CalibSummary>,
    pub menus: Vec<TensorMenu>,
    pub sensitivity: Option<SensitivityTable>,
    /// Tables of `cfg.family_probes`, in that order.
    pub family_sensitivity: Vec<SensitivityTable>,
    pub stats_summary: StatsSummary,
    pub timings: Vec<StageTiming>,
}

impl std::fmt::Debug for Prepared {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Prepared").field("model", &self.cfg.model_dir).finish_non_exhaustive()
    }
}

/// Aggregate of the per-tensor statistics (the full table is in `work/stats.json`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StatsSummary {
    pub tensors: usize,
    pub bf16_exact: usize,
    pub max_excess_kurtosis: Option<(String, f64)>,
    pub max_outliers_6sigma: Option<(String, f64)>,
}

struct Timer {
    stage: Stage,
    wall: Instant,
    cpu: Option<f64>,
}

impl Timer {
    fn start(stage: Stage) -> Self {
        Self { stage, wall: Instant::now(), cpu: cpu_seconds() }
    }

    fn stop(self, resumed: bool) -> StageTiming {
        StageTiming {
            stage: self.stage.name().to_string(),
            seconds: self.wall.elapsed().as_secs_f64(),
            cpu_seconds: match (self.cpu, cpu_seconds()) {
                (Some(a), Some(b)) => Some(b - a),
                _ => None,
            },
            resumed,
        }
    }
}

fn source_files(src: &SafetensorsModel, work: &WorkDir) -> NanoResult<Vec<nano_license::FileRecord>> {
    let cache = work.path("source_files.json");
    let mut out: Vec<nano_license::FileRecord> = Vec::new();
    let cached: Vec<nano_license::FileRecord> = read_json(&cache).unwrap_or_default();
    for p in src.files() {
        let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let size = std::fs::metadata(p)?.len();
        let rec = match cached.iter().find(|f| f.path == name && f.size == size) {
            Some(r) => r.clone(),
            None => nano_license::FileRecord { path: name, size, sha256: sha256_file(p)? },
        };
        out.push(rec);
    }
    write_json(&cache, &out)?;
    Ok(out)
}

/// Run every preparation stage (resuming from the work directory).
pub fn prepare(cfg: &PipelineConfig, rep: &Reporter<'_>) -> NanoResult<Prepared> {
    cfg.validate()?;
    let work = WorkDir::open(&cfg.work_dir)?;
    let mut timings = Vec::new();

    // 1. License.
    let t = Timer::start(Stage::License);
    rep.step(Stage::License, 0.0, "identify the license; check quantize / modify weights / derivative")?;
    let lic = license::check_model(&cfg.model_dir, &cfg.acceptances)?;
    license::require_allowed(&lic)?;
    timings.push(t.stop(false));

    // 2. Architecture.
    let t = Timer::start(Stage::Analyze);
    rep.step(Stage::Analyze, 0.0, "architecture and runtime support")?;
    let src = Arc::new(SafetensorsModel::open(&cfg.model_dir)?);
    let (info, _) = analyze::analyze(&cfg.model_dir, src.as_ref())?;
    if let Err(why) = &info.runtime_support {
        return Err(NanoError::Unsupported(format!("the Jafari runtime cannot run this model: {why}")));
    }
    let hardware = hw::snapshot();
    let targets = profile::resolve(cfg.profile, cfg.custom.as_ref(), &hardware, info.bf16_bytes)?;
    let files = source_files(&src, &work)?;
    timings.push(t.stop(false));

    // 3. Statistics.
    let t = Timer::start(Stage::Statistics);
    let stats_p = work.path("stats.json");
    let resumed = stats_p.exists();
    let stats: Vec<TensorStats> = match read_json(&stats_p) {
        Ok(s) => s,
        Err(_) => {
            let mut v = Vec::new();
            let all = src.tensors();
            for (i, ti) in all.iter().enumerate() {
                if !ti.dtype.is_float() {
                    continue;
                }
                rep.step(Stage::Statistics, i as f64 / all.len() as f64, ti.name.clone())?;
                v.push(analyze::tensor_stats(&ti.name, &src.read_f32(&ti.name)?));
            }
            write_json(&stats_p, &v)?;
            v
        }
    };
    let pick = |f: &dyn Fn(&TensorStats) -> f64| {
        stats.iter().max_by(|a, b| f(a).total_cmp(&f(b))).map(|s| (s.name.clone(), f(s)))
    };
    let stats_summary = StatsSummary {
        tensors: stats.len(),
        bf16_exact: stats.iter().filter(|s| s.bf16_exact).count(),
        max_excess_kurtosis: pick(&|s| s.excess_kurtosis),
        max_outliers_6sigma: pick(&|s| s.outliers_6sigma),
    };
    timings.push(t.stop(resumed));

    // 4. Baseline on held-out text.
    let t = Timer::start(Stage::Baseline);
    let reference_model = Model::load(
        nano_runtime::ModelConfig::from_dir(&cfg.model_dir)?,
        src.clone() as Arc<dyn TensorSource>,
        &LoadOptions { threads: cfg.threads, ..Default::default() },
    )?;
    let tokenizer = Tokenizer::from_path(&cfg.model_dir.join("tokenizer.json"))?;
    let (heldout, heldout_id) = data::load(&cfg.heldout, &tokenizer)?;
    let resumed = work.path("ref_heldout.json").exists();
    let reference = guard::baseline(&reference_model, &heldout, cfg.ctx, &heldout_id.sha256, &work, rep)?;
    timings.push(t.stop(resumed));

    let mut prepared = Prepared {
        cfg: cfg.clone(),
        work,
        src,
        info,
        hardware,
        targets,
        license: lic,
        source_files: files,
        reference_model,
        tokenizer,
        reference,
        heldout_id,
        calibration_id: None,
        sensitivity_id: None,
        calib: None,
        menus: Vec::new(),
        sensitivity: None,
        family_sensitivity: Vec::new(),
        stats_summary,
        timings,
    };
    if prepared.targets.body_bits.is_none() {
        return Ok(prepared); // lossless: nothing to calibrate
    }
    let work = &prepared.work;

    // 5. Calibration (different text).
    let t = Timer::start(Stage::Calibrate);
    let (ctoks, cid) = data::load(&cfg.calibration, &prepared.tokenizer)?;
    let cfp = fingerprint(&(&cid, cfg.ctx));
    let resumed = work.done(Stage::Calibrate, &cfp)?.is_some();
    if !resumed {
        let prev = work.state()?.stages.get(Stage::Calibrate.name()).map(|r| r.fingerprint.clone());
        if prev.is_some() {
            // Other calibration data: everything downstream is stale.
            for d in ["calib", "menu"] {
                let p = work.path(d);
                std::fs::remove_dir_all(&p)?;
                std::fs::create_dir_all(&p)?;
            }
            for e in std::fs::read_dir(&work.root)? {
                let e = e?;
                if e.file_name().to_string_lossy().starts_with("sensitivity") {
                    std::fs::remove_file(e.path())?;
                }
            }
        }
    }
    let summary = calib::run(&prepared.reference_model, &prepared.info, &ctoks, cfg.ctx, work, rep)?;
    let timing = t.stop(resumed);
    work.record(
        Stage::Calibrate,
        StageRecord {
            fingerprint: cfp,
            seconds: timing.seconds,
            cpu_seconds: timing.cpu_seconds,
            output: serde_json::to_value(&summary).unwrap_or_default(),
        },
    )?;
    prepared.timings.push(timing);
    prepared.calibration_id = Some(cid);
    prepared.calib = Some(summary);

    // 6. Candidate menus.
    let t = Timer::start(Stage::Candidates);
    let probes: Vec<Spec> =
        cfg.family_probes.iter().filter(|p| prepared.targets.families.contains(&p.family())).cloned().collect();
    let mut specs = cfg.menu.clone().unwrap_or_else(|| menu_for(&prepared.targets, &cfg.probe));
    if cfg.menu.is_none() {
        for p in &probes {
            if !specs.contains(p) {
                specs.push(p.clone());
            }
        }
    }
    let exec = Exec::new(cfg.threads)?;
    let resumed = (0..prepared.info.layers).all(|l| work.path(&format!("menu/layer_{l:03}.json")).exists());
    let menus = candidates::run(prepared.src.as_ref(), &prepared.info, &specs, work, &exec, cfg.seed, rep)?;
    prepared.timings.push(t.stop(resumed));
    prepared.menus = menus;

    // 7. Sensitivity (calibration file, tokens after the calibration slice).
    let t = Timer::start(Stage::Sensitivity);
    let sspec = TextSpec {
        path: cfg.calibration.path.clone(),
        skip: cfg.calibration.skip + cfg.calibration.tokens,
        tokens: cfg.sensitivity_tokens,
    };
    let (stoks, sid) = data::load(&sspec, &prepared.tokenizer)?;
    let complete = |probe: &Spec, primary: bool| {
        read_json::<SensitivityTable>(&sensitivity::table_path(work, probe, primary))
            .is_ok_and(|t| t.tensors.len() == prepared.info.linears.len() && t.sample_tokens == stoks.len())
    };
    let resumed = complete(&cfg.probe, true) && probes.iter().all(|p| complete(p, false));
    let table = sensitivity::run(
        &prepared.reference_model,
        &prepared.info,
        &prepared.menus,
        &cfg.probe,
        true,
        &stoks,
        work,
        rep,
    )?;
    let mut by_family = Vec::new();
    for probe in &probes {
        if !specs.contains(probe) {
            return Err(NanoError::InvalidInput(format!("family probe {} is not in the candidate menu", probe.id())));
        }
        by_family.push(sensitivity::run(
            &prepared.reference_model,
            &prepared.info,
            &prepared.menus,
            probe,
            false,
            &stoks,
            work,
            rep,
        )?);
    }
    prepared.timings.push(t.stop(resumed));
    prepared.sensitivity = Some(table);
    prepared.family_sensitivity = by_family;
    prepared.sensitivity_id = Some(sid);
    Ok(prepared)
}

/// A written candidate model and what it holds.
#[derive(Debug, Clone)]
pub struct Built {
    pub path: PathBuf,
    pub file_bytes: u64,
    pub precision: BTreeMap<String, Precision>,
    pub plan: Plan,
    pub embeddings: EmbeddingPolicy,
}

impl Prepared {
    /// Sensitivities for the allocator: primary probe, refined by the family probes.
    pub fn sensitivities(&self) -> Sensitivities {
        self.sensitivities_with(true)
    }

    /// `family = false` ignores the family probes (primary probe only).
    pub fn sensitivities_with(&self, family: bool) -> Sensitivities {
        let mut s = self.sensitivity.as_ref().map(Sensitivities::new).unwrap_or_default();
        if family {
            for t in &self.family_sensitivity {
                if let Some(spec) = self.cfg.family_probes.iter().find(|p| p.id() == t.probe) {
                    s.by_family.insert(spec.family(), t.map());
                }
            }
        }
        s
    }

    /// The plan for the profile's targets.
    pub fn plan(&self) -> NanoResult<Plan> {
        match self.targets.body_bits {
            None => self.lossless_plan(),
            Some(b) => allocation::allocate_plan(
                &self.menus,
                &self.sensitivities(),
                &self.targets.families,
                self.targets.native_only,
                b,
            ),
        }
    }

    fn lossless_plan(&self) -> NanoResult<Plan> {
        let choice: BTreeMap<String, String> =
            self.info.linears.iter().map(|l| (l.name.clone(), "lossless".to_string())).collect();
        Ok(Plan { method: "lossless".into(), choice, body_bits: f64::NAN, body_bytes: 0, predicted_kl: Some(0.0) })
    }

    fn sections(&self, history: serde_json::Value, bench: Option<serde_json::Value>) -> Sections {
        let prov = license::provenance(
            &self.license,
            self.source_files.clone(),
            &self.cfg.model_dir,
            serde_json::json!({ "profile": self.targets.profile.name(), "seed": self.cfg.seed }),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs()),
        );
        Sections {
            license_manifest: serde_json::json!({
                "license": self.license.license,
                "spdx": self.license.spdx,
                "license_hash": self.license.license_hash,
                "conditions": self.license.conditions,
                "verdicts": self.license.verdicts,
                "provenance": prov,
            }),
            source_references: serde_json::json!({
                "format": "safetensors",
                "model_dir": self.cfg.model_dir.display().to_string(),
                "files": self.source_files,
            }),
            optimization_history: history,
            benchmark_results: bench,
            manifest: serde_json::json!({
                "name": self.cfg.model_dir.file_name().map(|n| n.to_string_lossy().into_owned()),
                "architectures": [self.info.architecture],
                "model_type": self.info.model_type,
                "logical_params": self.info.total_params,
                "profile": self.targets.profile.name(),
                "tool": concat!("nano-pipeline ", env!("CARGO_PKG_VERSION")),
            }),
        }
    }

    /// Write the model for `plan` to `out`.
    pub fn build(
        &self,
        plan: &Plan,
        embeddings: EmbeddingPolicy,
        out: &Path,
        history: serde_json::Value,
    ) -> NanoResult<Built> {
        let (summary, precision) = assemble::write(
            self.src.as_ref(),
            &self.info,
            &self.cfg.model_dir,
            &self.work,
            &self.menus,
            &plan.choice,
            embeddings,
            &self.sections(history, None),
            out,
            self.cfg.seed,
        )?;
        Ok(Built {
            path: out.to_path_buf(),
            file_bytes: summary.total_bytes,
            precision,
            plan: plan.clone(),
            embeddings,
        })
    }

    pub fn evaluate(&self, path: &Path, rep: &Reporter<'_>) -> NanoResult<Quality> {
        let mut ev = RuntimeEvaluator {
            reference_model: &self.reference_model,
            reference: &self.reference,
            threads: self.cfg.threads,
            rep,
        };
        ev.evaluate(path)
    }

    /// [`Self::evaluate`] with native execution on or off: `native = false` decodes every
    /// tensor at load into `decoded` (`Auto`: bf16 for bf16 sources; `Uniform(F32)`: exactly
    /// the decoder's values) — the reference for checking that native execution of an
    /// encoding changes nothing but rounding.
    pub fn evaluate_with(
        &self,
        path: &Path,
        rep: &Reporter<'_>,
        native: bool,
        decoded: nano_runtime::WeightMode,
    ) -> NanoResult<Quality> {
        let opts =
            nano_runtime::jng::JngRunOptions { threads: self.cfg.threads, native, decoded, ..Default::default() };
        let (m, _) = nano_runtime::jng::open(path, &opts)?;
        guard::compare(&self.reference_model, &self.reference, &m, rep)
    }

    /// Prompt for speed measurements: the first held-out tokens.
    pub fn bench_prompt(&self, n: usize) -> Vec<u32> {
        self.reference.tokens[..n.min(self.reference.tokens.len())].to_vec()
    }
}

/// Result of [`optimize`].
#[derive(Debug)]
pub struct Outcome {
    pub report: Report,
    /// The kept model; `None` when no attempt passed the Quality Guard.
    pub output: Option<PathBuf>,
    pub report_json: PathBuf,
    pub report_md: PathBuf,
}

/// Run the whole pipeline for `cfg`.
pub fn run(cfg: &PipelineConfig, rep: &Reporter<'_>) -> NanoResult<Outcome> {
    let started = Instant::now();
    let cpu0 = cpu_seconds();
    let p = prepare(cfg, rep)?;
    optimize(&p, rep, started, cpu0)
}

/// Allocation → encoding → Quality Guard (with repairs) → benchmark → report.
pub fn optimize(p: &Prepared, rep: &Reporter<'_>, started: Instant, cpu0: Option<f64>) -> NanoResult<Outcome> {
    let mut timings = p.timings.clone();
    let t = Timer::start(Stage::Allocate);
    rep.step(Stage::Allocate, 0.0, "bit allocation")?;
    let plan = p.plan()?;
    timings.push(t.stop(false));

    let sens = p.sensitivities();
    let lossless = p.targets.body_bits.is_none();
    let k = (p.info.linears.len() / 12).max(1);
    let t = Timer::start(Stage::QualityGuard);
    let mut built: BTreeMap<usize, Built> = BTreeMap::new();
    let mut ev =
        RuntimeEvaluator { reference_model: &p.reference_model, reference: &p.reference, threads: p.cfg.threads, rep };
    let (guard, _kept) = guard::run_loop(
        plan.clone(),
        p.targets.thresholds,
        p.targets.max_repairs,
        &mut ev,
        &|pl: &Plan| pl.body_bits,
        &|pl: &Plan| pl.method.clone(),
        &mut |pl: &Plan, it| {
            rep.step(Stage::Encode, 0.0, format!("write attempt {it}"))?;
            let path = p.work.path(&format!("out/attempt_{it}.jng"));
            let b =
                p.build(pl, p.targets.embeddings, &path, serde_json::json!({ "attempt": it, "plan": pl.method }))?;
            let bytes = b.file_bytes;
            built.insert(it, b);
            Ok((path, bytes))
        },
        &|pl: &Plan, it| allocation::repair(pl, &p.menus, &sens, &p.targets.families, p.targets.native_only, k, it),
        rep,
    )?;
    timings.push(t.stop(false));

    // Lossless: also verify bit-exactness of every tensor.
    let mut bit_exact = None;
    if lossless && let Some(b) = built.get(&0) {
        bit_exact = Some(assemble::verify_bit_exact(&p.src, &b.path)?);
    }

    // Benchmark the kept model (and the source for comparison).
    let mut speed_after: Option<Speed> = None;
    let mut speed_before: Option<Speed> = None;
    let mut runtime = None;
    let kept_attempt = guard.kept.map(|i| guard.attempts[i].iteration);
    if let (Some(bs), Some(it)) = (p.cfg.bench, kept_attempt) {
        let t = Timer::start(Stage::Report);
        rep.step(Stage::Report, 0.0, "benchmark")?;
        let prompt = p.bench_prompt(bs.prompt_tokens);
        let opts = nano_runtime::jng::JngRunOptions { threads: p.cfg.threads, ..Default::default() };
        let (m, rr) = nano_runtime::jng::open(&built[&it].path, &opts)?;
        speed_after = Some(bench::measure(&m, rr.open_seconds, &prompt, bs.decode_tokens)?);
        runtime = Some(report::RuntimeSummary::from(&rr));
        drop(m);
        speed_before = Some(bench::measure(&p.reference_model, 0.0, &prompt, bs.decode_tokens)?);
        timings.push(t.stop(false));
    }

    let total_seconds = started.elapsed().as_secs_f64();
    let total_cpu = match (cpu0, cpu_seconds()) {
        (Some(a), Some(b)) => Some(b - a),
        _ => None,
    };
    let report = report::build(
        p,
        &guard,
        kept_attempt.and_then(|i| built.get(&i)),
        built.values().last(),
        runtime,
        speed_before,
        speed_after,
        bit_exact,
        timings,
        total_seconds,
        total_cpu,
    );
    let report_json = p.cfg.out.with_extension("report.json");
    let report_md = p.cfg.out.with_extension("report.md");
    let output = match kept_attempt {
        Some(it) => {
            let history = serde_json::json!({ "guard": guard, "stages": report.stages, "plan": built[&it].plan });
            let bench_json = serde_json::json!({ "before": report.speed_before, "after": report.speed_after, "quality": report.quality_after, "hardware": report.hardware });
            if let Some(parent) = p.cfg.out.parent() {
                std::fs::create_dir_all(parent)?;
            }
            assemble::reseal(&built[&it].path, &p.cfg.model_dir, &p.sections(history, Some(bench_json)), &p.cfg.out)?;
            Some(p.cfg.out.clone())
        }
        None => None,
    };
    let mut report = report;
    if let Some(o) = &output {
        report.output_bytes = Some(std::fs::metadata(o)?.len());
        report.effective_bits_file = report.output_bytes.map(|b| b as f64 * 8.0 / p.info.total_params as f64);
    }
    write_json(&report_json, &report)?;
    crate::work::write_atomic(&report_md, report::markdown(&report).as_bytes())?;
    for b in built.values() {
        let _ = std::fs::remove_file(&b.path);
    }
    Ok(Outcome { report, output, report_json, report_md })
}

/// Names of tensors that are embeddings or the output head.
pub fn is_embedding(name: &str) -> bool {
    name == EMBED || name == HEAD
}

/// Families of a profile, readable.
pub fn families_text(f: &std::collections::BTreeSet<Family>) -> String {
    f.iter().map(|x| x.name()).collect::<Vec<_>>().join(", ")
}
