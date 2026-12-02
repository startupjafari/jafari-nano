//! Recommendation engine (ARCHITECTURE §6.10).
//!
//! Every rule below names the measurement that justifies it ([`crate::evidence`]). A
//! recommendation is [`Status::Verified`] only when an A/B measurement **on this machine
//! and model** (autotune record or benchmark files) confirms the expected direction with a
//! significant difference; otherwise it is [`Status::Unverified`] and is never applied
//! automatically ([`crate::apply`]). Thread count and context depend on the hardware and the
//! workload: nothing is "minimal everywhere".

use crate::autotune::{self, AutotuneRecord, Choice, PairAnalysis, Series};
use crate::energy::EnergyStatus;
use crate::evidence::{self, Evidence, ids};
use crate::machine::MachineId;
use crate::model::ModelProfile;
use crate::quality_gate::{self, GatePolicy, QualityGateRecord};
use nano_bench::compare::{CompareConfig, Verdict};
use nano_bench::schema::{BenchResult, Status as BenchStatus, Suite};
use nano_core::{
    DevicePreference, HardwareProfile, NanoConfig, NeuralTier, ProfileLimits, ResourceSnapshot, RuntimeLimits,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::PathBuf;

const MIB: u64 = 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Param {
    Threads,
    ThreadsBatch,
    BatchSize,
    NoRepack,
    KvCacheType,
    ContextTokens,
    CacheRamMb,
    Model,
    ParallelSlots,
}

impl Param {
    /// Changes that can alter answers (R-07): they need a passing quality A/B.
    pub fn quality_relevant(self) -> bool {
        matches!(self, Param::KvCacheType | Param::ContextTokens | Param::Model)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum Level {
    Low,
    Medium,
    High,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    /// Confirmed by a significant A/B on this machine and model.
    Verified,
    /// Explained by measurements elsewhere or by arithmetic; never auto-applied.
    Unverified,
}

/// Prompt-length profile of the workload (KV type and context depend on it).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum Workload {
    /// Mostly short prompts (chat, classification).
    Short,
    /// Long prompts dominate (documents, RAG, summarization).
    Long,
    #[default]
    Mixed,
}

/// Expected effect of a change.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Effect {
    pub metric: String,
    /// Relative change (+0.12 = +12 %), when known.
    pub delta_rel: Option<f64>,
    /// Absolute change in `unit`, when known.
    pub delta_abs: Option<f64>,
    pub unit: String,
    /// `measured` (A/B here), `reference` (built-in measurement elsewhere) or `estimate`.
    pub basis: String,
}

impl Effect {
    fn new(metric: &str, rel: Option<f64>, abs: Option<f64>, unit: &str, basis: &str) -> Effect {
        Effect { metric: metric.into(), delta_rel: rel, delta_abs: abs, unit: unit.into(), basis: basis.into() }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Recommendation {
    /// Stable id: `threads`, `threads_batch`, `batch`, `no_repack`, `kv_cache_type`,
    /// `context`, `cache_ram`, `model:<tier>`, `parallel_slots`.
    pub id: String,
    pub param: Param,
    /// Overlay key (`resources.threads`); `None` = advisory, no config key exists yet.
    pub config_key: Option<String>,
    pub current: Value,
    pub proposed: Value,
    pub expected: Vec<Effect>,
    pub evidence: Vec<Evidence>,
    pub confidence: Level,
    pub risk: Level,
    pub status: Status,
    /// The verifying measurement was taken on a loaded host or had a noisy series.
    pub evidence_noisy: bool,
    pub quality_relevant: bool,
    pub quality_gate: Option<QualityGateRecord>,
    pub rationale: String,
    pub warnings: Vec<String>,
}

/// Everything the engine looks at.
#[derive(Debug, Clone)]
pub struct Input<'a> {
    pub snapshot: &'a ResourceSnapshot,
    pub machine: &'a MachineId,
    pub config: &'a NanoConfig,
    pub hardware: HardwareProfile,
    pub limits: ProfileLimits,
    pub model: Option<&'a ModelProfile>,
    pub autotune: Option<(&'a str, &'a AutotuneRecord)>,
    /// `(path, result)` pairs of nano-bench schema v1 files.
    pub bench: &'a [(String, BenchResult)],
    /// Models found in the models dir (tier lookup for quality tables).
    pub catalog: &'a [ModelProfile],
    pub workload: Workload,
    pub gate_policy: GatePolicy,
    pub energy: EnergyStatus,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Report {
    pub created_utc: String,
    pub machine: MachineId,
    pub hardware_profile: HardwareProfile,
    pub limits: ProfileLimits,
    pub workload: Workload,
    pub model: Option<ModelProfile>,
    pub autotune: Option<String>,
    pub recommendations: Vec<Recommendation>,
    /// Findings without a change (e.g. "threads: current value is best").
    pub notes: Vec<String>,
    pub energy: EnergyStatus,
}

/// Run all rules.
pub fn recommend(input: &Input<'_>) -> Report {
    let mut ctx = Ctx { input, recs: Vec::new(), notes: Vec::new() };
    let tune = ctx.valid_autotune();
    ctx.rule_threads(tune);
    ctx.rule_threads_batch(tune);
    ctx.rule_batch(tune);
    ctx.rule_no_repack(tune);
    ctx.rule_kv(tune);
    ctx.rule_context();
    ctx.rule_cache_ram();
    ctx.rule_model_per_tier();
    ctx.rule_parallel_slots();
    for r in &mut ctx.recs {
        r.quality_relevant = r.param.quality_relevant();
        debug_assert!(!r.evidence.is_empty(), "recommendation {} without evidence", r.id);
    }
    Report {
        created_utc: crate::utc_now(),
        machine: input.machine.clone(),
        hardware_profile: input.hardware,
        limits: input.limits,
        workload: input.workload,
        model: input.model.cloned(),
        autotune: tune.map(|(p, _)| p.to_string()),
        recommendations: ctx.recs,
        notes: ctx.notes,
        energy: input.energy.clone(),
    }
}

struct Ctx<'a, 'b> {
    input: &'b Input<'a>,
    recs: Vec<Recommendation>,
    notes: Vec<String>,
}

type Tune<'a> = Option<(&'a str, &'a AutotuneRecord)>;

impl<'a> Ctx<'a, '_> {
    fn fp(&self) -> &str {
        &self.input.machine.fingerprint
    }

    /// The autotune record, only if it belongs to this machine and model.
    fn valid_autotune(&mut self) -> Tune<'a> {
        let (path, rec) = self.input.autotune?;
        let sha = self.input.model.and_then(|m| m.sha256.as_deref()).unwrap_or("");
        if rec.matches(self.fp(), sha) {
            Some((path, rec))
        } else {
            self.notes.push(format!(
                "autotune record {path} ignored: measured on machine {} / model {}, not on {} / {}",
                rec.machine.fingerprint,
                &rec.model.sha256[..rec.model.sha256.len().min(16)],
                self.fp(),
                &sha[..sha.len().min(16)]
            ));
            None
        }
    }

    fn current_threads(&self) -> u32 {
        self.input.config.resources.threads.unwrap_or_else(|| self.input.snapshot.default_threads()).max(1)
    }

    fn planned_ctx(&self) -> u32 {
        let max = self.input.limits.max_context_tokens.max(256);
        let max = self.input.config.inference.context_tokens.map_or(max, |c| c.min(max));
        self.input.model.and_then(|m| m.context_length).map_or(max, |c| c.min(max)).max(256)
    }

    fn runtime_limits(&self, ctx: u32, kv: &str, no_repack: bool, cache_ram_mb: u64) -> RuntimeLimits {
        let t = self.current_threads();
        RuntimeLimits {
            threads: t,
            threads_batch: t,
            context_tokens: ctx,
            parallel_slots: 1,
            cache_ram_mb,
            device: DevicePreference::Cpu,
            gpu_layers: Some(0),
            no_repack,
            kv_cache_type: Some(kv.to_string()),
            ram_limit_bytes: None,
            load_timeout_ms: 120_000,
        }
    }

    /// Footprint estimate (Phase 5 estimator) in bytes, `None` without a model spec.
    fn footprint(&self, ctx: u32, kv: &str, no_repack: bool, cache_ram_mb: u64) -> Option<u64> {
        let spec = self.input.model?.spec.as_ref()?;
        let l = self.runtime_limits(ctx, kv, no_repack, cache_ram_mb);
        Some(nano_infer::footprint::estimate(spec, &l, 0, &nano_infer::EstimatorParams::default()).ram_bytes())
    }

    fn budget(&self) -> u64 {
        self.input.limits.ram_budget_mb * MIB
    }

    fn ram_tight(&self) -> bool {
        let with_repack =
            self.footprint(self.planned_ctx(), &self.input.config.inference.kv_cache_type, false, 0).unwrap_or(0);
        self.input.hardware <= HardwareProfile::B || with_repack > self.budget() * 6 / 10
    }

    fn tune_evidence(
        &self,
        id: &str,
        path: &str,
        summary: String,
        rec: &AutotuneRecord,
        cv: f64,
        sig: bool,
    ) -> Evidence {
        Evidence::from_ab(
            format!("autotune:{id}:{}:{}", self.fp(), &rec.model.sha256[..rec.model.sha256.len().min(16)]),
            path,
            summary,
            self.fp(),
            Some(rec.loadavg_range()),
            Some(cv),
            rec.noisy,
            sig,
        )
    }

    // ---- threads (TD-014) -------------------------------------------------------------

    fn rule_threads(&mut self, tune: Tune<'_>) {
        let current = self.current_threads();
        let snap = self.input.snapshot;
        let Some((path, rec)) = tune.filter(|(_, r)| r.threads.is_some()) else {
            if snap.physical_cores > 0 && current > snap.physical_cores {
                self.recs.push(Recommendation {
                    id: "threads".into(),
                    param: Param::Threads,
                    config_key: Some("resources.threads".into()),
                    current: json!(current),
                    proposed: json!(snap.default_threads()),
                    expected: vec![Effect::new("decode_tps", Some(0.97), None, "rel", "reference")],
                    evidence: evidence::many(&[ids::P0_THREADS_LB, ids::P9_THREADS_SMOKE]),
                    confidence: Level::Low,
                    risk: Level::Low,
                    status: Status::Unverified,
                    evidence_noisy: true,
                    quality_relevant: false,
                    quality_gate: None,
                    rationale: format!(
                        "{current} threads > {} physical cores. Under background load Phase 0 measured all-logical as the \
                         worst choice on 12/12 models (decode ≈ ×0.5); on a quiet host Phase 9 measured it fastest. \
                         Run `optimize autotune` to decide for this machine (TD-014).",
                        snap.physical_cores
                    ),
                    warnings: vec![],
                });
            } else {
                self.notes.push(format!(
                    "threads: {current} (TD-014 default: physical cores). Not verified on this machine: run `optimize \
                     autotune --model <gguf>` to measure {{phys, phys+1, all logical}}."
                ));
            }
            return;
        };
        let t = rec.threads.as_ref().expect("filtered");
        let cfg = CompareConfig::default();
        let Some(choice) = choose_with_fallback(&t.decode, current, t.physical) else {
            self.notes.push(format!("threads: autotune {path} has no decode samples for {current} threads"));
            return;
        };
        if choice.value == current || !choice.significant {
            self.notes.push(format!(
                "threads: keep {current} — {} (autotune {path}, loadavg {:.2}–{:.2}{})",
                choice.reason,
                rec.loadavg_range().0,
                rec.loadavg_range().1,
                if rec.noisy { ", noisy" } else { "" }
            ));
            return;
        }
        let test = choice.test.expect("significant choice has a test");
        let prefill = series_of(&t.prefill, choice.value)
            .zip(series_of(&t.prefill, current))
            .map(|(new, old)| autotune::ab_test(old, new, &cfg).delta_rel);
        let summary = format!("llama-bench tg{}: {} — {}", t.tg, fmt_series(&t.decode), choice.reason);
        let mut warnings = Vec::new();
        if choice.value > t.physical {
            warnings.push(format!(
                "{} threads > {} physical cores: valid for the load measured (loadavg {:.2}–{:.2}). Under contention \
                 Phase 0 measured all-logical ≈ ×2 slower (P0-THREADS-LB); re-run autotune if the background load changes.",
                choice.value,
                t.physical,
                rec.loadavg_range().0,
                rec.loadavg_range().1
            ));
        }
        let noisy = rec.noisy || choice.max_cv > cfg_cv();
        let mut expected = vec![Effect::new("decode_tps", Some(test.delta_rel), None, "rel", "measured")];
        if let Some(p) = prefill {
            expected.push(Effect::new("prefill_tps (if -tb follows -t)", Some(p), None, "rel", "measured"));
        }
        self.recs.push(Recommendation {
            id: "threads".into(),
            param: Param::Threads,
            config_key: Some("resources.threads".into()),
            current: json!(current),
            proposed: json!(choice.value),
            expected,
            evidence: vec![
                self.tune_evidence("threads", path, summary, rec, choice.max_cv, true),
                evidence::get(ids::P0_THREADS_LB).expect("catalog"),
                evidence::get(ids::P9_THREADS_SMOKE).expect("catalog"),
            ],
            confidence: if noisy { Level::Medium } else { Level::High },
            risk: Level::Low,
            status: Status::Verified,
            evidence_noisy: noisy,
            quality_relevant: false,
            quality_gate: None,
            rationale: format!(
                "TD-014 on-site A/B over {:?}: {} ({:+.1} % decode, band {:.1} %).",
                t.candidates,
                choice.reason,
                test.delta_rel * 100.0,
                test.band_rel * 100.0
            ),
            warnings,
        });
    }

    fn rule_threads_batch(&mut self, tune: Tune<'_>) {
        let Some((path, rec)) = tune.filter(|(_, r)| r.threads.is_some()) else { return };
        let t = rec.threads.as_ref().expect("filtered");
        // `-tb` = `resources.threads_batch`, or `-t` when unset (nano-infer).
        let current = self.input.config.resources.threads_batch.unwrap_or_else(|| self.current_threads()).max(1);
        let Some(choice) = choose_with_fallback(&t.prefill, current, t.physical) else { return };
        if choice.value == current || !choice.significant {
            self.notes.push(format!("threads_batch: keep {current} — {} (prefill, autotune {path})", choice.reason));
            return;
        }
        let test = choice.test.expect("significant");
        let noisy = rec.noisy || choice.max_cv > cfg_cv();
        let summary = format!("llama-bench pp{}: {} — {}", t.pp, fmt_series(&t.prefill), choice.reason);
        self.recs.push(Recommendation {
            id: "threads_batch".into(),
            param: Param::ThreadsBatch,
            config_key: Some("resources.threads_batch".into()),
            current: json!(current),
            proposed: json!(choice.value),
            expected: vec![
                Effect::new("prefill_tps", Some(test.delta_rel), None, "rel", "measured"),
                Effect::new("ttft_long_prompt", Some(1.0 / (1.0 + test.delta_rel) - 1.0), None, "rel", "measured"),
            ],
            evidence: vec![self.tune_evidence("threads_batch", path, summary, rec, choice.max_cv, true)],
            confidence: if noisy { Level::Medium } else { Level::High },
            risk: Level::Low,
            status: Status::Verified,
            evidence_noisy: noisy,
            quality_relevant: false,
            quality_gate: None,
            rationale: format!(
                "Prefill scales differently from decode (PERFORMANCE_STRATEGY C13): {} ({:+.1} % pp t/s).",
                choice.reason,
                test.delta_rel * 100.0
            ),
            warnings: Vec::new(),
        });
    }

    fn rule_batch(&mut self, tune: Tune<'_>) {
        let Some((path, rec)) = tune else { return };
        let Some(b) = rec.batch.as_ref() else { return };
        // `inference.ubatch_size`, default 512 (nano-infer `LlamaServerConfig`).
        let current = self.input.config.inference.ubatch_size.unwrap_or(512);
        let Some(choice) = autotune::choose(&b.prefill, current, &CompareConfig::default()) else { return };
        if !choice.significant || choice.value == current {
            self.notes.push(format!("batch: keep ubatch {current} — {}", choice.reason));
            return;
        }
        let batch = self.input.config.inference.batch_size.unwrap_or(2048);
        let warnings = if choice.value > batch {
            vec![format!("ubatch {} > batch {batch}: the runtime uses min(ubatch, batch)", choice.value)]
        } else {
            Vec::new()
        };
        let test = choice.test.expect("significant");
        let summary = format!("llama-bench pp{} at -t {}: {}", b.pp, b.threads, fmt_series(&b.prefill));
        self.recs.push(Recommendation {
            id: "batch".into(),
            param: Param::BatchSize,
            config_key: Some("inference.ubatch_size".into()),
            current: json!(current),
            proposed: json!(choice.value),
            expected: vec![Effect::new("prefill_tps", Some(test.delta_rel), None, "rel", "measured")],
            evidence: vec![self.tune_evidence("batch", path, summary, rec, choice.max_cv, true)],
            confidence: if rec.noisy { Level::Medium } else { Level::High },
            risk: Level::Low,
            status: Status::Verified,
            evidence_noisy: rec.noisy,
            quality_relevant: false,
            quality_gate: None,
            rationale: format!("ubatch A/B: {}", choice.reason),
            warnings,
        });
    }

    // ---- repack (TD-015, R11) ---------------------------------------------------------

    fn rule_no_repack(&mut self, tune: Tune<'_>) {
        let current = self.input.config.inference.no_repack;
        let tight = self.ram_tight();
        if let Some((path, rec)) = tune
            && let Some(pair) = rec.repack.as_ref()
        {
            // A = repack on, B = --no-repack.
            let saving = pair.anon_saving_mib().unwrap_or(0.0);
            let tg = pair.verdict("server.tg_tps");
            let proposed = tight || tg != Verdict::Regressed;
            // What decides, and is it significant?
            let (deciding_ok, why) = if proposed {
                if tight && pair.anon_significant() && saving > 0.0 {
                    (true, format!("RAM-limited ({:?}): --no-repack saves {saving:.0} MiB anon", self.input.hardware))
                } else if tg == Verdict::Improved {
                    (true, "--no-repack decodes significantly faster".to_string())
                } else if pair.anon_significant() && saving > 0.0 {
                    (true, format!("--no-repack saves {saving:.0} MiB anon without a significant decode loss"))
                } else {
                    (false, "no significant difference".to_string())
                }
            } else {
                (true, "repack decodes significantly faster and RAM is ample".to_string())
            };
            if proposed == current {
                self.notes.push(format!("no_repack: keep {current} — {why} (autotune {path})"));
                return;
            }
            let summary = pair_summary(pair);
            let tg_delta = pair.metric("server.tg_tps").map(|m| if proposed { m.delta_rel } else { -m.delta_rel });
            self.recs.push(Recommendation {
                id: "no_repack".into(),
                param: Param::NoRepack,
                config_key: Some("inference.no_repack".into()),
                current: json!(current),
                proposed: json!(proposed),
                expected: vec![
                    Effect::new("anon_ram", None, Some(if proposed { -saving } else { saving }), "MiB", "measured"),
                    Effect::new(
                        "decode_tps",
                        tg_delta,
                        None,
                        "rel",
                        if matches!(tg, Verdict::Improved | Verdict::Regressed) {
                            "measured"
                        } else {
                            "measured, not significant"
                        },
                    ),
                ],
                evidence: vec![
                    self.tune_evidence("repack", path, summary, rec, pair.max_cv, deciding_ok),
                    evidence::get(ids::P9_REPACK_SMOKE).expect("catalog"),
                    evidence::get(ids::P0_DIAG_NOREPACK).expect("catalog"),
                ],
                confidence: if !deciding_ok {
                    Level::Low
                } else if pair.noisy {
                    Level::Medium
                } else {
                    Level::High
                },
                risk: Level::Low,
                status: if deciding_ok { Status::Verified } else { Status::Unverified },
                evidence_noisy: pair.noisy,
                quality_relevant: false,
                quality_gate: None,
                rationale: format!("Repack A/B on this machine: {why}."),
                warnings: vec![],
            });
            return;
        }
        if !current && tight {
            self.recs.push(Recommendation {
                id: "no_repack".into(),
                param: Param::NoRepack,
                config_key: Some("inference.no_repack".into()),
                current: json!(false),
                proposed: json!(true),
                expected: vec![Effect::new("anon_ram", None, Some(-161.0), "MiB (0.8B; 4B: −1298)", "reference")],
                evidence: evidence::many(&[ids::P9_REPACK_SMOKE, ids::P0_DIAG_NOREPACK]),
                confidence: Level::Low,
                risk: Level::Low,
                status: Status::Unverified,
                evidence_noisy: true,
                quality_relevant: false,
                quality_gate: None,
                rationale: "Repack keeps a second copy of the weights in anon memory (Phase 0). RAM is the binding \
                            limit here; run `optimize autotune` to verify on this machine."
                    .into(),
                warnings: vec![],
            });
        }
    }

    // ---- KV cache type (TD-015, R5) ---------------------------------------------------

    fn rule_kv(&mut self, tune: Tune<'_>) {
        let current = self.input.config.inference.kv_cache_type.clone();
        let Some(model) = self.input.model else { return };
        let ctx = self.planned_ctx();
        let no_repack = self.input.config.inference.no_repack;
        let (Some(f16), Some(q8)) =
            (self.footprint(ctx, "f16", no_repack, 0), self.footprint(ctx, "q8_0", no_repack, 0))
        else {
            return;
        };
        let budget = self.budget();
        let saving = f16.saturating_sub(q8);
        let need_to_fit = f16 > budget && q8 <= budget;
        let tight = f16 > budget * 85 / 100;
        let material = saving >= (32 * MIB).max(budget * 3 / 100);
        let want_q8 = need_to_fit || (tight && material && self.input.workload != Workload::Long);
        let proposed = if want_q8 { "q8_0" } else { "f16" };
        let why = if need_to_fit {
            format!("f16 KV does not fit the {} MiB budget at ctx {ctx}, q8_0 does", budget / MIB)
        } else if want_q8 {
            format!("RAM is tight ({} of {} MiB) and q8_0 saves ~{} MiB", f16 / MIB, budget / MIB, saving / MIB)
        } else {
            format!(
                "RAM is not binding ({} of {} MiB at ctx {ctx}); q8_0 would save ~{} MiB but costs CPU on long \
                 prompts (P9-KV-SMOKE: Qwen3-0.6B pp1536 CPU/request +93 %, P9-PROFILE-A-KV: +123 %)",
                f16 / MIB,
                budget / MIB,
                saving / MIB
            )
        };
        if proposed == current {
            self.notes.push(format!("kv_cache_type: keep {current} — {why}"));
            return;
        }
        let measured = tune.and_then(|(p, r)| r.kv.as_ref().map(|k| (p, r, k)));
        let mut evidence_list = evidence::many(&[
            ids::P9_KV_SMOKE,
            ids::P9_PROFILE_A_KV,
            ids::P0_DIAG_KVQ8,
            ids::LIT_KVQ8_PPL,
            ids::P5_FOOTPRINT,
        ]);
        let mut expected = vec![Effect::new(
            "ram",
            None,
            Some(if want_q8 { -((saving / MIB) as f64) } else { (saving / MIB) as f64 }),
            "MiB",
            "estimate",
        )];
        let (mut status, mut noisy, mut confidence) = (Status::Unverified, true, Level::Low);
        if let Some((path, rec, kv)) = measured {
            // A = f16, B = q8_0.
            let long = kv.long.as_ref();
            let short = kv.short.as_ref();
            let ram_pair = long.or(short);
            let ram_ok = ram_pair.is_some_and(|p| p.anon_significant() && p.anon_saving_mib().unwrap_or(0.0) > 0.0);
            let cpu_long = long.map(|p| p.verdict("server.cpu_s_per_request"));
            // q8_0 is justified by measured RAM saving; f16 by a measured long-prompt CPU or speed cost of q8_0.
            let confirmed = if want_q8 {
                ram_ok
            } else {
                matches!(cpu_long, Some(Verdict::Regressed))
                    || long.is_some_and(|p| p.verdict("server.pp_tps") == Verdict::Regressed)
            };
            if let Some(p) = ram_pair {
                expected.push(Effect::new(
                    "anon_ram",
                    None,
                    p.anon_saving_mib().map(|s| if want_q8 { -s } else { s }),
                    "MiB",
                    "measured",
                ));
            }
            for (label, pair) in [("long", long), ("short", short)] {
                let Some(pair) = pair else { continue };
                for m in ["server.cpu_s_per_request", "server.tg_tps", "server.pp_tps"] {
                    if let Some(d) = pair.metric(m) {
                        let rel = if want_q8 { d.delta_rel } else { 1.0 / (1.0 + d.delta_rel) - 1.0 };
                        expected.push(Effect::new(&format!("{label}.{m}"), Some(rel), None, "rel", "measured"));
                    }
                }
                evidence_list.insert(
                    0,
                    self.tune_evidence(&format!("kv-{label}"), path, pair_summary(pair), rec, pair.max_cv, confirmed),
                );
            }
            noisy = rec.noisy || long.is_some_and(|p| p.noisy) || short.is_some_and(|p| p.noisy);
            if confirmed {
                status = Status::Verified;
                confidence = if noisy { Level::Medium } else { Level::High };
            }
        }
        let key = "inference.kv_cache_type";
        let gate = self.find_gate(tune, key, &json!(proposed));
        self.recs.push(Recommendation {
            id: "kv_cache_type".into(),
            param: Param::KvCacheType,
            config_key: Some(key.into()),
            current: json!(current),
            proposed: json!(proposed),
            expected,
            evidence: evidence_list,
            confidence,
            risk: Level::Medium,
            status,
            evidence_noisy: noisy,
            quality_relevant: true,
            quality_gate: gate,
            rationale: format!(
                "{why}. Workload {:?}. Model {} KV {} B/token (f16).",
                self.input.workload,
                model.id,
                model.kv_bytes_per_token.unwrap_or(0)
            ),
            warnings: vec![],
        });
    }

    fn find_gate(&self, tune: Tune<'_>, key: &str, candidate: &Value) -> Option<QualityGateRecord> {
        let sha = self.input.model.and_then(|m| m.sha256.clone());
        tune.into_iter()
            .flat_map(|(_, r)| r.quality.iter())
            .rfind(|g| g.covers(key, candidate) && (sha.is_none() || g.candidate_model_sha256 == sha))
            .cloned()
    }

    // ---- context vs RAM (R3) ------------------------------------------------------------

    fn rule_context(&mut self) {
        let Some(model) = self.input.model else { return };
        let ctx = self.planned_ctx();
        let kv = self.input.config.inference.kv_cache_type.clone();
        let no_repack = self.input.config.inference.no_repack;
        let Some(fp) = self.footprint(ctx, &kv, no_repack, 0) else { return };
        let budget = self.budget();
        let trained = model.context_length.unwrap_or(ctx);
        let (proposed, why) = if fp > budget {
            let mut fit = ctx;
            while fit > 256 && self.footprint(fit, &kv, no_repack, 0).is_some_and(|f| f > budget) {
                fit = (fit / 2).max(256);
            }
            if let Some(min_fp) = self.footprint(fit, &kv, no_repack, 0).filter(|f| *f > budget) {
                self.notes.push(format!(
                    "context: model {} does not fit the {} MiB budget even at ctx {fit} (~{} MiB); choose a smaller model",
                    model.id,
                    budget / MIB,
                    min_fp / MIB
                ));
                return;
            }
            (fit, format!("~{} MiB at ctx {ctx} exceeds the {} MiB budget", fp / MIB, budget / MIB))
        } else if self.input.workload == Workload::Long && trained > ctx {
            let bigger = (ctx * 2).min(trained).min(32768);
            match self.footprint(bigger, &kv, no_repack, 0) {
                Some(f) if f <= budget * 8 / 10 => (
                    bigger,
                    format!("long-prompt workload and ctx {bigger} still fits (~{} of {} MiB)", f / MIB, budget / MIB),
                ),
                _ => {
                    self.notes.push(format!("context: keep {ctx} — a larger context would exceed 80 % of the budget"));
                    return;
                }
            }
        } else {
            self.notes.push(format!(
                "context: {ctx} fits (~{} of {} MiB, model trained for {trained})",
                fp / MIB,
                budget / MIB
            ));
            return;
        };
        let new_fp = self.footprint(proposed, &kv, no_repack, 0).unwrap_or(fp);
        let mut warnings = Vec::new();
        if proposed < ctx && kv != "q8_0" && self.footprint(ctx, "q8_0", no_repack, 0).is_some_and(|f| f <= budget) {
            warnings.push(format!(
                "alternative: q8_0 KV fits at ctx {ctx} without shrinking the context (see kv_cache_type)"
            ));
        }
        self.recs.push(Recommendation {
            id: "context".into(),
            param: Param::ContextTokens,
            config_key: Some("inference.context_tokens".into()),
            current: json!(ctx),
            proposed: json!(proposed),
            expected: vec![Effect::new(
                "ram",
                None,
                Some(new_fp as f64 / MIB as f64 - fp as f64 / MIB as f64),
                "MiB",
                "estimate",
            )],
            evidence: evidence::many(&[ids::P5_FOOTPRINT, ids::P0_CTX_ANON]),
            confidence: Level::Medium,
            risk: Level::High,
            status: Status::Unverified,
            evidence_noisy: true,
            quality_relevant: true,
            quality_gate: None,
            rationale: format!("{why}. Context changes what the model can see: quality-relevant, never auto-applied."),
            warnings,
        });
    }

    // ---- --cache-ram from the budget (TD-015) -------------------------------------------

    fn rule_cache_ram(&mut self) {
        let cache = self.input.config.inference.cache_ram_mb.unwrap_or(self.input.limits.runtime_cache_ram_mb);
        let ctx = self.planned_ctx();
        let kv = self.input.config.inference.kv_cache_type.clone();
        let Some(fp) = self.footprint(ctx, &kv, self.input.config.inference.no_repack, 0) else { return };
        let min_free = self.input.config.resources.min_free_ram_mb * MIB;
        let headroom = self.budget().saturating_sub(fp).saturating_sub(min_free) / MIB;
        let fit = headroom / 32 * 32;
        if cache <= headroom {
            self.notes.push(format!("cache_ram: {cache} MiB fits the headroom (~{headroom} MiB after the model)"));
            return;
        }
        self.recs.push(Recommendation {
            id: "cache_ram".into(),
            param: Param::CacheRamMb,
            config_key: Some("inference.cache_ram_mb".into()),
            current: json!(cache),
            proposed: json!(fit),
            expected: vec![Effect::new("peak_ram_bound", None, Some(fit as f64 - cache as f64), "MiB", "estimate")],
            evidence: evidence::many(&[ids::P0_CACHE_RAM_DEFAULT, ids::P5_FOOTPRINT]),
            confidence: Level::Medium,
            risk: Level::Low,
            status: Status::Unverified,
            evidence_noisy: true,
            quality_relevant: false,
            quality_gate: None,
            rationale: format!(
                "prompt cache {cache} MiB + model ~{} MiB + min free {} MiB exceed the {} MiB budget",
                fp / MIB,
                min_free / MIB,
                self.budget() / MIB
            ),
            warnings: Vec::new(),
        });
    }

    // ---- model / quantization per tier (quality × cost tables) ------------------------

    fn rule_model_per_tier(&mut self) {
        let budget_mib = self.input.limits.ram_budget_mb as f64;
        // Quality results grouped by dataset sha256.
        let mut by_ds: BTreeMap<String, Vec<(&str, &BenchResult)>> = BTreeMap::new();
        for (path, r) in self.input.bench {
            if r.suite != Suite::Quality || r.status == BenchStatus::Failed {
                continue;
            }
            if let Some(q) = &r.quality {
                by_ds.entry(q.dataset.sha256.clone()).or_default().push((path.as_str(), r));
            }
        }
        for rows in by_ds.values() {
            let mut by_tier: BTreeMap<NeuralTier, Vec<Row<'_>>> = BTreeMap::new();
            for (path, r) in rows {
                let Some(row) = self.row(path, r) else { continue };
                if let Some(t) = row.tier {
                    by_tier.entry(t).or_default().push(row);
                }
            }
            for (tier, cands) in by_tier {
                self.model_for_tier(tier, &cands, budget_mib);
            }
        }
    }

    fn row<'r>(&self, path: &'r str, r: &'r BenchResult) -> Option<Row<'r>> {
        let m = r.model.as_ref()?;
        let q = r.quality.as_ref()?;
        let id = nano_infer::registry::id_from_file_name(std::path::Path::new(&m.file));
        let tier = self
            .input
            .catalog
            .iter()
            .find(|c| c.sha256.is_some() && c.sha256 == m.sha256 || c.id == id)
            .and_then(|c| c.tier);
        let peak = q.cost.vm_hwm_mib.or(q.cost.peak_rss_mib);
        Some(Row { path, result: r, id, tier, accuracy: q.overall.accuracy, cpc: q.overall.cpu_s_per_correct, peak })
    }

    fn model_for_tier(&mut self, tier: NeuralTier, cands: &[Row<'_>], budget_mib: f64) {
        let tier_name =
            serde_json::to_value(tier).ok().and_then(|v| v.as_str().map(str::to_string)).unwrap_or_default();
        let key = format!("inference.models_by_tier.{tier_name}");
        let cfg = &self.input.config.inference;
        let current = cfg.models_by_tier.get(&tier).cloned().or_else(|| cfg.default_model.clone());
        let fitting: Vec<&Row<'_>> = cands.iter().filter(|r| r.peak.is_none_or(|p| p <= budget_mib)).collect();
        let Some(best) = fitting.iter().max_by(|a, b| a.accuracy.total_cmp(&b.accuracy)) else { return };
        // Cheapest (CPU-s per correct answer) among those that pass the gate against the best.
        let pick = fitting
            .iter()
            .filter(|r| {
                r.id == best.id
                    || quality_gate::evaluate(
                        &key,
                        json!(best.id),
                        json!(r.id),
                        best.result,
                        r.result,
                        self.input.gate_policy,
                    )
                    .passed
            })
            .min_by(|a, b| a.cpc.unwrap_or(f64::MAX).total_cmp(&b.cpc.unwrap_or(f64::MAX)))
            .copied()
            .unwrap_or(best);
        if current.as_deref() == Some(pick.id.as_str()) {
            self.notes.push(format!(
                "model[{tier_name}]: keep {} — best quality/cost among {} measured",
                pick.id,
                cands.len()
            ));
            return;
        }
        let base = current.as_deref().and_then(|c| cands.iter().find(|r| r.id == c));
        let gate = base.map(|b| {
            let mut g = quality_gate::evaluate(
                &key,
                json!(b.id),
                json!(pick.id),
                b.result,
                pick.result,
                self.input.gate_policy,
            );
            g.baseline_file = Some(b.path.to_string());
            g.candidate_file = Some(pick.path.to_string());
            g
        });
        let noisy = pick.result.noisy || base.is_some_and(|b| b.result.noisy);
        let mut expected = vec![Effect::new("accuracy", None, Some(pick.accuracy), "fraction", "measured")];
        if let (Some(b), Some(pc), Some(bc)) = (base, pick.cpc, base.and_then(|b| b.cpc)) {
            expected.push(Effect::new("cpu_s_per_correct", Some(pc / bc - 1.0), Some(pc - bc), "s", "measured"));
            expected.push(Effect::new(
                "accuracy_delta",
                None,
                Some(pick.accuracy - b.accuracy),
                "fraction",
                "measured",
            ));
        }
        let mut ev = vec![Evidence::from_ab(
            format!("bench:quality:{}", pick.id),
            pick.path,
            format!(
                "{}: accuracy {:.1} %, {} CPU-s/correct, peak {} MiB; best {} {:.1} %",
                pick.id,
                pick.accuracy * 100.0,
                pick.cpc.map_or("n/a".into(), |c| format!("{c:.2}")),
                pick.peak.map_or("n/a".into(), |p| format!("{p:.0}")),
                best.id,
                best.accuracy * 100.0
            ),
            self.fp(),
            None,
            None,
            noisy,
            gate.as_ref().is_some_and(|g| g.passed),
        )];
        ev.push(evidence::get(ids::P2_B0_DEV).expect("catalog"));
        let verified = base.is_some() && pick.cpc.is_some();
        self.recs.push(Recommendation {
            id: format!("model:{tier_name}"),
            param: Param::Model,
            config_key: Some(key),
            current: current.map_or(Value::Null, Value::String),
            proposed: json!(pick.id),
            expected,
            evidence: ev,
            confidence: if verified { Level::Medium } else { Level::Low },
            risk: Level::High,
            status: if verified { Status::Verified } else { Status::Unverified },
            evidence_noisy: noisy,
            quality_relevant: true,
            quality_gate: gate,
            rationale: format!(
                "Best CPU-s per correct answer among models within {:.1} pp of the best accuracy that fit the {} MiB \
                 budget (same dataset, paired gate).",
                self.input.gate_policy.tolerance * 100.0,
                budget_mib
            ),
            warnings: if base.is_none() {
                vec!["the current model has no result on this dataset: no paired quality A/B".into()]
            } else {
                vec![]
            },
        });
    }

    // ---- parallel slots (C/D) -----------------------------------------------------------

    fn rule_parallel_slots(&mut self) {
        let hw = self.input.hardware;
        let phys = self.input.snapshot.physical_cores;
        if hw < HardwareProfile::C {
            self.notes.push(format!("parallel_slots: 1 on {hw:?} (one request per model, PERFORMANCE_STRATEGY §4)"));
            return;
        }
        let Some(model) = self.input.model else { return };
        let ctx = self.planned_ctx();
        let slots = self.input.limits.max_parallel_inference.min((phys / 2).max(1));
        if slots <= 1 {
            self.notes.push(format!("parallel_slots: 1 — {phys} physical cores cannot serve two decodes in parallel"));
            return;
        }
        let kv_per_slot = model.kv_bytes_per_token.unwrap_or(0) * u64::from(ctx);
        let kv = self.input.config.inference.kv_cache_type.clone();
        let fp = self.footprint(ctx, &kv, self.input.config.inference.no_repack, 0).unwrap_or(0);
        if fp + kv_per_slot * u64::from(slots - 1) > self.budget() {
            self.notes.push("parallel_slots: extra slots would not fit the RAM budget".into());
            return;
        }
        let current = self.input.config.inference.parallel_slots.unwrap_or(1);
        if slots <= current {
            self.notes.push(format!("parallel_slots: keep {current}"));
            return;
        }
        self.recs.push(Recommendation {
            id: "parallel_slots".into(),
            param: Param::ParallelSlots,
            config_key: Some("inference.parallel_slots".into()),
            current: json!(current),
            proposed: json!(slots),
            expected: vec![Effect::new("ram", None, Some((kv_per_slot * u64::from(slots - 1) / MIB) as f64), "MiB", "estimate")],
            evidence: evidence::many(&[ids::LIT_PARALLEL_SLOTS, ids::P5_FOOTPRINT]),
            confidence: Level::Low,
            risk: Level::Medium,
            status: Status::Unverified,
            evidence_noisy: true,
            quality_relevant: false,
            quality_gate: None,
            rationale: format!(
                "{hw:?} with {phys} physical cores: {slots} slots for throughput under concurrent requests. Not measured: \
                 no C/D hardware was available in Phase 9."
            ),
            warnings: vec!["unverified: needs a throughput A/B on C/D hardware before it can be applied".into()],
        });
    }
}

struct Row<'r> {
    path: &'r str,
    result: &'r BenchResult,
    id: String,
    tier: Option<NeuralTier>,
    accuracy: f64,
    cpc: Option<f64>,
    peak: Option<f64>,
}

fn cfg_cv() -> f64 {
    0.05
}

fn series_of(s: &[Series], value: u32) -> Option<&Series> {
    s.iter().find(|x| x.value == value)
}

/// Choose against `current`; when it was not measured, against the physical-core default.
fn choose_with_fallback(series: &[Series], current: u32, physical: u32) -> Option<Choice> {
    let cfg = CompareConfig::default();
    autotune::choose(series, current, &cfg).or_else(|| autotune::choose(series, physical, &cfg))
}

fn fmt_series(s: &[Series]) -> String {
    s.iter()
        .map(|x| format!("{}→{:.1} (CV {:.1} %, n {})", x.value, x.summary.median, x.summary.cv * 100.0, x.summary.n))
        .collect::<Vec<_>>()
        .join(", ")
}

fn pair_summary(p: &PairAnalysis) -> String {
    let mut parts = vec![format!("{} vs {}", p.label_a, p.label_b)];
    if let (Some(a), Some(b)) = (p.anon_a_mib, p.anon_b_mib) {
        parts.push(format!("anon {a:.0}→{b:.0} MiB"));
    }
    for m in &p.metrics {
        parts.push(format!(
            "{} {:.2}→{:.2} ({:+.1} %, band {:.1} %, {:?})",
            m.metric,
            m.a_median,
            m.b_median,
            m.delta_rel * 100.0,
            m.band_rel * 100.0,
            m.verdict
        ));
    }
    parts.push(format!("loadavg {:.2}–{:.2}", p.loadavg.0, p.loadavg.1));
    parts.join("; ")
}

/// Human rendering.
pub fn render(r: &Report) -> String {
    let mut s = format!(
        "machine {} — {}\nprofile {:?}, budget {} MiB, ctx ≤ {}, workload {:?}\n",
        r.machine.fingerprint,
        r.machine.summary,
        r.hardware_profile,
        r.limits.ram_budget_mb,
        r.limits.max_context_tokens,
        r.workload
    );
    if let Some(m) = &r.model {
        s.push_str(&format!("model {} ({})\n", m.id, m.sha256.as_deref().map_or("no sha256", |x| &x[..16])));
    }
    match &r.autotune {
        Some(p) => s.push_str(&format!("autotune record: {p}\n")),
        None => s.push_str("autotune record: none for this machine/model\n"),
    }
    if r.recommendations.is_empty() {
        s.push_str("\nno recommendations\n");
    }
    for rec in &r.recommendations {
        s.push_str(&format!(
            "\n[{}] {} : {} → {}   status {:?}{}, confidence {:?}, risk {:?}{}\n",
            rec.id,
            rec.config_key.as_deref().unwrap_or("(advisory)"),
            rec.current,
            rec.proposed,
            rec.status,
            if rec.evidence_noisy { " (noisy)" } else { "" },
            rec.confidence,
            rec.risk,
            if rec.quality_relevant {
                match &rec.quality_gate {
                    Some(g) if g.passed => ", quality gate passed".to_string(),
                    Some(_) => ", quality gate FAILED".to_string(),
                    None => ", quality gate missing".to_string(),
                }
            } else {
                String::new()
            }
        ));
        s.push_str(&format!("  why: {}\n", rec.rationale));
        for e in &rec.expected {
            let v = match (e.delta_rel, e.delta_abs) {
                (Some(r), _) => format!("{:+.1} %", r * 100.0),
                (None, Some(a)) => format!("{a:+.1} {}", e.unit),
                _ => "?".into(),
            };
            s.push_str(&format!("  effect: {} {v} ({})\n", e.metric, e.basis));
        }
        for e in &rec.evidence {
            s.push_str(&format!("  evidence: {} [{:?}] {}\n", e.id, e.kind, e.source));
        }
        for w in &rec.warnings {
            s.push_str(&format!("  ! {w}\n"));
        }
    }
    if !r.notes.is_empty() {
        s.push_str("\nnotes:\n");
        for n in &r.notes {
            s.push_str(&format!("  - {n}\n"));
        }
    }
    match &r.energy {
        EnergyStatus::Available { source, zones } => s.push_str(&format!("energy: {source} ({} zones)\n", zones.len())),
        EnergyStatus::NotMeasured { reason } => s.push_str(&format!("energy: not measured — {reason}\n")),
    }
    s
}

/// Paths of the GGUF files in a directory, as profiles without sha256 (tier lookup).
pub fn scan_models(dir: &std::path::Path) -> Vec<ModelProfile> {
    let Ok(rd) = std::fs::read_dir(dir) else { return Vec::new() };
    let mut paths: Vec<PathBuf> = rd
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("gguf")))
        .collect();
    paths.sort();
    paths.iter().filter_map(|p| ModelProfile::from_gguf(p, false).ok()).collect()
}

#[cfg(test)]
mod tests;
