//! Rule tests on synthetic snapshots, autotune records and benchmark results.

use super::*;
use crate::autotune::tests::{series, smoke_06b_decode};
use crate::autotune::{AutotuneRecord, KvTune, ModelRef, PairAnalysis, ThreadsTune};
use crate::machine::fingerprint;
use crate::model::tests::dense_06b;
use nano_bench::compare::MetricDelta;
use nano_core::{CpuInfo, ModelId, ModelSource, ModelSpec};

const GIB: u64 = 1024 * MIB;

fn snap(ram_gib: u64, logical: u32, physical: u32) -> ResourceSnapshot {
    ResourceSnapshot {
        host_ram_total_bytes: ram_gib * GIB,
        ram_available_bytes: ram_gib * GIB / 2,
        logical_cores: logical,
        physical_cores: physical,
        affinity_cores: logical,
        cpu: CpuInfo { arch: "x86_64".into(), model_name: Some("test".into()), features: vec![] },
        ..Default::default()
    }
}

/// Model profile with a spec, so the footprint estimator runs.
fn model(p: ModelProfile) -> ModelProfile {
    let spec = ModelSpec {
        id: ModelId::new(p.id.clone()),
        display_name: p.id.clone(),
        format: nano_core::ModelFormat::Gguf,
        source: ModelSource::Local { path: p.file.clone().unwrap() },
        sha256: p.sha256.clone(),
        size_bytes: Some(p.size_bytes),
        architecture: p.architecture.clone(),
        quantization: p.quantization.clone(),
        parameters: p.parameters,
        context_length: p.context_length,
        n_layers: Some(28),
        kv_bytes_per_token: p.kv_bytes_per_token,
        tier: p.tier,
        capabilities: vec![],
        license: None,
        projector: None,
    };
    ModelProfile { spec: Some(spec), ..p }
}

fn delta(metric: &str, a: f64, b: f64, verdict: Verdict) -> MetricDelta {
    MetricDelta {
        metric: metric.into(),
        unit: String::new(),
        a_median: a,
        b_median: b,
        delta_rel: (b - a) / a,
        band_rel: 0.04,
        ci95_abs: None,
        verdict,
    }
}

fn pair(a: &str, b: &str, anon: (f64, f64), metrics: Vec<MetricDelta>) -> PairAnalysis {
    PairAnalysis {
        label_a: a.into(),
        label_b: b.into(),
        file_a: "a.json".into(),
        file_b: "b.json".into(),
        comparable: true,
        warnings: vec![],
        metrics,
        anon_a_mib: Some(anon.0),
        anon_b_mib: Some(anon.1),
        rss_a_mib: None,
        rss_b_mib: None,
        loadavg: (0.2, 0.3),
        noisy: false,
        max_cv: 0.02,
        energy_j: None,
    }
}

fn record(machine: &MachineId, m: &ModelProfile) -> AutotuneRecord {
    AutotuneRecord {
        schema: crate::AUTOTUNE_SCHEMA.into(),
        created_utc: "2026-12-02T00:00:00Z".into(),
        machine: machine.clone(),
        model: ModelRef { id: m.id.clone(), sha256: m.sha256.clone().unwrap(), ..Default::default() },
        runtime_build: Some("b12859".into()),
        baseline_threads: 2,
        loadavg_before: [0.2, 0.2, 0.2],
        loadavg_after: [0.3, 0.2, 0.2],
        top_cpu_before: vec![],
        max_quiet_load: 0.5,
        threads: Some(ThreadsTune {
            physical: 2,
            logical: 4,
            affinity: 4,
            candidates: vec![2, 3, 4],
            decode: smoke_06b_decode(),
            prefill: vec![series(2, 273.5, 0.05, 9), series(3, 339.2, 0.04, 9), series(4, 411.2, 0.03, 9)],
            pp: 256,
            tg: 64,
            rounds: 3,
            reps: 3,
            repack: false,
            args: vec![],
        }),
        batch: None,
        kv: None,
        repack: None,
        lifecycle: None,
        quality: vec![],
        energy: EnergyStatus::NotMeasured { reason: "test".into() },
        noisy: false,
        noisy_reasons: vec![],
        errors: vec![],
        raw_dir: String::new(),
        carried: vec![],
    }
}

struct Fixture {
    snap: ResourceSnapshot,
    machine: MachineId,
    config: NanoConfig,
    model: ModelProfile,
    hw: HardwareProfile,
}

impl Fixture {
    fn new(ram_gib: u64, logical: u32, physical: u32) -> Fixture {
        let snap = snap(ram_gib, logical, physical);
        let machine = fingerprint(&snap, Some("b12859"));
        let hw = snap.hardware_profile();
        Fixture { snap, machine, config: NanoConfig::default(), model: model(dense_06b()), hw }
    }

    fn run(&self, tune: Option<&AutotuneRecord>, bench: &[(String, BenchResult)], catalog: &[ModelProfile]) -> Report {
        self.run_with(tune, bench, catalog, Workload::Mixed)
    }

    fn run_with(
        &self,
        tune: Option<&AutotuneRecord>,
        bench: &[(String, BenchResult)],
        catalog: &[ModelProfile],
        workload: Workload,
    ) -> Report {
        let (_, limits) = self.config.effective_limits(self.hw);
        let input = Input {
            snapshot: &self.snap,
            machine: &self.machine,
            config: &self.config,
            hardware: self.hw,
            limits,
            model: Some(&self.model),
            autotune: tune.map(|t| ("autotune.json", t)),
            bench,
            catalog,
            workload,
            gate_policy: GatePolicy::default(),
            energy: EnergyStatus::NotMeasured { reason: "test".into() },
        };
        let r = recommend(&input);
        assert_exit_criterion(&r);
        r
    }
}

/// Phase 9 exit criterion: every recommendation names its evidence; `verified` ones are
/// backed by a significant A/B on this machine.
fn assert_exit_criterion(r: &Report) {
    for rec in &r.recommendations {
        assert!(!rec.evidence.is_empty(), "{} has no evidence", rec.id);
        for e in &rec.evidence {
            if e.id.starts_with("P") || e.id.starts_with("LIT") {
                assert!(evidence::get(&e.id).is_some(), "unknown evidence id {}", e.id);
            }
        }
        if rec.status == Status::Verified {
            assert!(
                rec.evidence.iter().any(|e| e.verifies_on(&r.machine.fingerprint)),
                "{} is verified without an A/B on this machine",
                rec.id
            );
        }
        assert_eq!(rec.quality_relevant, rec.param.quality_relevant());
    }
}

fn find<'r>(r: &'r Report, id: &str) -> Option<&'r Recommendation> {
    r.recommendations.iter().find(|x| x.id == id)
}

#[test]
fn default_threads_without_autotune_is_only_a_note() {
    let f = Fixture::new(11, 4, 2);
    let r = f.run(None, &[], &[]);
    assert!(find(&r, "threads").is_none());
    assert!(r.notes.iter().any(|n| n.starts_with("threads:") && n.contains("autotune")));
}

#[test]
fn all_logical_threads_without_autotune_is_unverified() {
    let mut f = Fixture::new(11, 4, 2);
    f.config.resources.threads = Some(4);
    let r = f.run(None, &[], &[]);
    let t = find(&r, "threads").expect("threads rec");
    assert_eq!(t.status, Status::Unverified);
    assert_eq!(t.proposed, json!(2));
    assert!(t.evidence.iter().any(|e| e.id == ids::P0_THREADS_LB));
}

#[test]
fn autotune_threads_is_verified_and_conservative() {
    let f = Fixture::new(11, 4, 2);
    let rec = record(&f.machine, &f.model);
    let r = f.run(Some(&rec), &[], &[]);
    let t = find(&r, "threads").expect("threads rec");
    assert_eq!(t.status, Status::Verified);
    assert_eq!((t.current.clone(), t.proposed.clone()), (json!(2), json!(3)));
    assert_eq!(t.config_key.as_deref(), Some("resources.threads"));
    // The Phase 9 smoke has t=4 at CV 6.2 % (> 5 %): honest verdict is noisy, medium confidence.
    assert!(t.evidence_noisy);
    assert_eq!(t.confidence, Level::Medium);
    assert!(t.expected[0].delta_rel.unwrap() > 0.2);
    assert!(!t.warnings.is_empty(), "3 > 2 physical cores must warn about contention");
    // Prefill: 4 threads is clearly best → threads_batch, written to `resources.threads_batch`.
    let tb = find(&r, "threads_batch").expect("threads_batch rec");
    assert_eq!(tb.proposed, json!(4));
    assert_eq!(tb.config_key.as_deref(), Some("resources.threads_batch"));
}

#[test]
fn quiet_autotune_threads_has_high_confidence() {
    let f = Fixture::new(11, 4, 2);
    let mut rec = record(&f.machine, &f.model);
    rec.threads.as_mut().unwrap().decode =
        vec![series(2, 44.1, 0.02, 9), series(3, 55.8, 0.016, 9), series(4, 57.0, 0.03, 9)];
    let r = f.run(Some(&rec), &[], &[]);
    let t = find(&r, "threads").expect("threads rec");
    assert_eq!(t.proposed, json!(3));
    assert!(!t.evidence_noisy);
    assert_eq!(t.confidence, Level::High);
}

#[test]
fn autotune_of_another_machine_is_ignored() {
    let f = Fixture::new(11, 4, 2);
    let other = fingerprint(&snap(11, 8, 4), Some("b12859"));
    let rec = record(&other, &f.model);
    let r = f.run(Some(&rec), &[], &[]);
    assert!(find(&r, "threads").is_none());
    assert!(r.notes.iter().any(|n| n.contains("ignored")));
    assert!(r.autotune.is_none());
}

#[test]
fn kv_q8_when_f16_does_not_fit_and_verified_only_by_measured_saving() {
    // Profile A (2 GiB, 2 cores): budget 1400 MiB. A 1.1 GB dense model at ctx 2048 with
    // ~0.5 MiB/token f16 KV (1 GiB) does not fit; q8_0 (~0.53 GiB) does.
    let mut f = Fixture::new(2, 2, 2);
    f.model = model(ModelProfile {
        size_bytes: 300 * MIB,
        kv_bytes_per_token: Some(512 * 1024),
        context_length: Some(2048),
        ..dense_06b()
    });
    let r = f.run(None, &[], &[]);
    let kv = find(&r, "kv_cache_type").expect("kv rec");
    assert_eq!(kv.proposed, json!("q8_0"));
    assert_eq!(kv.status, Status::Unverified);
    assert!(kv.quality_relevant);
    assert!(kv.quality_gate.is_none());

    let mut rec = record(&f.machine, &f.model);
    rec.kv = Some(KvTune {
        ctx: 2048,
        short: None,
        long: Some(pair(
            "kv=f16",
            "kv=q8_0",
            (1300.0, 760.0),
            vec![delta("server.cpu_s_per_request", 18.4, 35.6, Verdict::Regressed)],
        )),
    });
    let r = f.run(Some(&rec), &[], &[]);
    let kv = find(&r, "kv_cache_type").unwrap();
    assert_eq!(kv.status, Status::Verified);
    assert!(kv.expected.iter().any(|e| e.metric == "anon_ram" && e.delta_abs == Some(-540.0)));
}

#[test]
fn kv_f16_when_ram_is_ample_verified_by_long_prompt_cpu() {
    let mut f = Fixture::new(11, 4, 2);
    f.config.inference.kv_cache_type = "q8_0".into();
    let mut rec = record(&f.machine, &f.model);
    rec.kv = Some(KvTune {
        ctx: 8192,
        short: Some(pair(
            "kv=f16",
            "kv=q8_0",
            (286.8, 182.1),
            vec![delta("server.tg_tps", 39.9, 38.0, Verdict::NoSignificantChange)],
        )),
        long: Some(pair(
            "kv=f16",
            "kv=q8_0",
            (310.7, 206.5),
            vec![
                delta("server.cpu_s_per_request", 18.44, 35.59, Verdict::Regressed),
                delta("server.pp_tps", 200.7, 93.8, Verdict::Regressed),
            ],
        )),
    });
    let r = f.run(Some(&rec), &[], &[]);
    let kv = find(&r, "kv_cache_type").expect("kv rec");
    assert_eq!(kv.proposed, json!("f16"));
    assert_eq!(kv.status, Status::Verified);
    let cpu = kv.expected.iter().find(|e| e.metric == "long.server.cpu_s_per_request").unwrap();
    assert!(cpu.delta_rel.unwrap() < -0.4, "f16 halves long-prompt CPU: {cpu:?}");
}

#[test]
fn repack_rule_depends_on_ram_pressure() {
    // Profile C (11 GiB): RAM ample, no-repack decodes 7.6 % slower (significant) → repack on.
    let f = Fixture::new(11, 4, 2);
    let mut rec = record(&f.machine, &f.model);
    rec.repack = Some(pair(
        "repack=on",
        "repack=off",
        (502.2, 297.7),
        vec![delta("server.tg_tps", 36.57, 33.80, Verdict::Regressed)],
    ));
    let r = f.run(Some(&rec), &[], &[]);
    let rp = find(&r, "no_repack").expect("no_repack rec");
    assert_eq!((rp.current.clone(), rp.proposed.clone()), (json!(true), json!(false)));
    assert_eq!(rp.status, Status::Verified);
    // Profile A: same measurement, but RAM binds → keep --no-repack (note, no change).
    let a = Fixture::new(2, 2, 2);
    let mut rec = record(&a.machine, &a.model);
    rec.repack = Some(pair(
        "repack=on",
        "repack=off",
        (502.2, 297.7),
        vec![delta("server.tg_tps", 36.57, 33.80, Verdict::Regressed)],
    ));
    let r = a.run(Some(&rec), &[], &[]);
    assert!(find(&r, "no_repack").is_none());
    assert!(r.notes.iter().any(|n| n.starts_with("no_repack: keep true")));
}

#[test]
fn repack_on_ram_limited_box_without_autotune_is_unverified() {
    let mut f = Fixture::new(2, 2, 2);
    f.config.inference.no_repack = false;
    let r = f.run(None, &[], &[]);
    let rp = find(&r, "no_repack").expect("rec");
    assert_eq!(rp.status, Status::Unverified);
    assert!(rp.evidence.iter().any(|e| e.id == ids::P0_DIAG_NOREPACK));
}

#[test]
fn context_is_reduced_when_the_model_does_not_fit() {
    let mut f = Fixture::new(2, 2, 2);
    // KV-heavy model: 512 KiB/token makes the context, not the weights, the binding term.
    f.model = model(ModelProfile { size_bytes: 800 * MIB, kv_bytes_per_token: Some(512 * 1024), ..dense_06b() });
    let r = f.run(None, &[], &[]);
    let c = find(&r, "context").unwrap_or_else(|| panic!("context rec; notes: {:#?}", r.notes));
    assert!(c.proposed.as_u64().unwrap() < c.current.as_u64().unwrap());
    assert_eq!(c.status, Status::Unverified);
    assert!(c.quality_relevant && c.config_key.as_deref() == Some("inference.context_tokens"));
}

#[test]
fn context_grows_for_long_workloads_when_ram_allows() {
    let f = Fixture::new(11, 4, 2);
    let r = f.run_with(None, &[], &[], Workload::Long);
    let c = find(&r, "context").expect("context rec");
    assert_eq!((c.current.clone(), c.proposed.clone()), (json!(8192), json!(16384)));
    let short = f.run_with(None, &[], &[], Workload::Short);
    assert!(find(&short, "context").is_none(), "context is not maximal everywhere");
}

#[test]
fn cache_ram_is_capped_by_headroom() {
    let mut f = Fixture::new(4, 4, 2); // Profile B: budget 3000, cache 128
    f.model = model(ModelProfile { size_bytes: 2500 * MIB, kv_bytes_per_token: Some(16 * 1024), ..dense_06b() });
    let r = f.run(None, &[], &[]);
    let c = find(&r, "cache_ram").expect("cache_ram rec");
    assert!(c.proposed.as_u64().unwrap() < 128);
    assert_eq!(c.status, Status::Unverified);
    assert_eq!(c.config_key.as_deref(), Some("inference.cache_ram_mb"));
}

#[test]
fn model_per_tier_from_quality_tables() {
    use crate::quality_gate::tests::quality_result;
    let f = {
        let mut f = Fixture::new(11, 4, 2);
        f.config.inference.models_by_tier.insert(NeuralTier::Small, "big-small-q8_0".into());
        f
    };
    // Two Small-tier models on the same 52 tasks: the Q4 one loses nothing and costs less.
    let mut q8 = quality_result(52, |i| i % 4 != 0);
    let mut q4 = quality_result(52, |i| i % 4 != 0);
    for (r, file, sha, cpu) in
        [(&mut q8, "big-small-Q8_0.gguf", "8", 0.2), (&mut q4, "big-small-Q4_K_M.gguf", "4", 0.1)]
    {
        r.model = Some(nano_bench::schema::ModelInfo {
            id: file.into(),
            file: file.into(),
            sha256: Some(sha.repeat(64)),
            size_bytes: None,
            quant: None,
        });
        let q = r.quality.as_mut().unwrap();
        q.overall.cpu_s_per_correct = Some(cpu);
        q.cost.vm_hwm_mib = Some(900.0);
    }
    let catalog: Vec<ModelProfile> = [("big-small-q8_0", "8"), ("big-small-q4_k_m", "4")]
        .iter()
        .map(|(id, sha)| ModelProfile {
            id: id.to_string(),
            sha256: Some(sha.repeat(64)),
            tier: Some(NeuralTier::Small),
            ..dense_06b()
        })
        .collect();
    let bench = vec![("q8.json".to_string(), q8), ("q4.json".to_string(), q4)];
    let r = f.run(None, &bench, &catalog);
    let m = find(&r, "model:small").expect("model rec");
    assert_eq!(m.proposed, json!("big-small-q4_k_m"));
    assert_eq!(m.config_key.as_deref(), Some("inference.models_by_tier.small"));
    assert_eq!(m.status, Status::Verified);
    assert!(m.quality_gate.as_ref().unwrap().passed);
    assert_eq!(m.risk, Level::High);
}

#[test]
fn parallel_slots_only_on_c_d_and_unverified() {
    let f = Fixture::new(16, 8, 8);
    let r = f.run(None, &[], &[]);
    let p = find(&r, "parallel_slots").expect("slots rec on D with 8 cores");
    assert_eq!(p.status, Status::Unverified);
    let a = Fixture::new(2, 2, 2);
    assert!(find(&a.run(None, &[], &[]), "parallel_slots").is_none());
}

#[test]
fn report_renders_and_serializes() {
    let f = Fixture::new(11, 4, 2);
    let rec = record(&f.machine, &f.model);
    let r = f.run(Some(&rec), &[], &[]);
    let text = render(&r);
    assert!(text.contains("[threads]") && text.contains("energy: not measured"));
    let back: Report = serde_json::from_str(&serde_json::to_string(&r).unwrap()).unwrap();
    assert_eq!(back.recommendations.len(), r.recommendations.len());
}

#[test]
fn partial_autotune_run_keeps_earlier_sections_and_their_noise() {
    let f = Fixture::new(11, 4, 2);
    let mut old = record(&f.machine, &f.model);
    old.noisy = true;
    old.noisy_reasons = vec!["host loadavg(1m) before 1.55 ≥ quiet threshold 0.50".into()];
    // A later quiet run that measured only the lifecycle.
    let mut new = record(&f.machine, &f.model);
    new.created_utc = "2026-12-03T00:00:00Z".into();
    new.threads = None;
    new.lifecycle = Some(Default::default());
    new.carry_over(old.clone());
    assert!(new.threads.is_some() && new.lifecycle.is_some());
    assert_eq!(new.carried.len(), 1);
    assert!(new.carried[0].starts_with("threads from 2026-12-02"), "{:?}", new.carried);
    assert!(new.noisy && new.noisy_reasons.iter().any(|r| r.starts_with("carried: ")));
    // A section this run measured is never replaced by the old one.
    let mut fresh = record(&f.machine, &f.model);
    fresh.threads.as_mut().unwrap().candidates = vec![2, 3];
    fresh.carry_over(old.clone());
    assert_eq!(fresh.threads.unwrap().candidates, vec![2, 3]);
    assert!(fresh.carried.is_empty() && !fresh.noisy);
    // Another machine's record is ignored.
    let mut other = record(&fingerprint(&snap(11, 8, 4), Some("b12859")), &f.model);
    other.threads = None;
    other.carry_over(old);
    assert!(other.threads.is_none() && other.carried.is_empty());
}
