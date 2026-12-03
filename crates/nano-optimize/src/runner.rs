//! Measuring side of autotune: runs the pinned `llama-bench` and `nano-bench` scenarios
//! (llama-server, schema v1) and builds an [`AutotuneRecord`].
//!
//! Noise policy: the host is "quiet" when loadavg(1m) **before** the run is below
//! `max_quiet_load` (BENCHMARK_PLAN §5.2). loadavg *after* is recorded but not used for the
//! verdict, because the benchmark itself raises it (4 llama threads ≈ +3 on a 4-vCPU host).
//! Interference that starts mid-run shows up as CV above the threshold, which also marks
//! the result noisy.

use crate::autotune::{
    self, AutotuneRecord, BatchTune, KvTune, LifecycleTune, ModelRef, PairAnalysis, Series, ThreadsTune,
};
use crate::energy::{self, EnergyMeter, EnergyStatus};
use crate::machine;
use crate::model::ModelProfile;
use crate::quality_gate::{self, GatePolicy};
use nano_bench::env::NoisePoint;
use nano_bench::llama::{LlamaServer, Runtime, ServerConfig};
use nano_bench::scenarios::{CommonOpts, ServerOpts, cold_start, quality, runtime};
use nano_bench::schema::{BenchResult, Status as BenchStatus};
use nano_bench::stats::Summary;
use nano_core::{NanoError, NanoResult};
use serde_json::json;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

/// What to measure. Defaults: threads + KV + repack + lifecycle, no quality, no ubatch.
#[derive(Debug, Clone)]
pub struct AutotuneOptions {
    pub model: PathBuf,
    pub runtime_dir: PathBuf,
    pub data_dir: PathBuf,
    /// Threads in use (config or TD-014 default); always among the candidates.
    pub baseline_threads: u32,
    /// Override of the TD-014 candidate set.
    pub threads: Option<Vec<u32>>,
    pub rounds: u32,
    pub reps: u32,
    pub pp: u32,
    pub tg: u32,
    /// Repack setting for llama-bench rounds (match the engine: `false` = `--no-repack`).
    pub bench_repack: bool,
    pub skip_threads: bool,
    pub ubatch: Option<Vec<u32>>,
    pub kv: bool,
    pub kv_ctx: u32,
    pub kv_short_pp: u32,
    pub kv_long_pp: u32,
    pub kv_tg: u32,
    pub server_repeats: u32,
    pub repack_ab: bool,
    pub lifecycle: bool,
    pub lifecycle_repeats: u32,
    /// Quality A/B of the KV type on a dev slice (`limit_per_class` tasks per class).
    pub quality: Option<QualityAb>,
    pub max_quiet_load: f64,
    /// Refuse to start when the host is already loaded.
    pub require_quiet: bool,
    pub current_kv: String,
}

#[derive(Debug, Clone)]
pub struct QualityAb {
    pub datasets: Vec<PathBuf>,
    pub limit_per_class: usize,
    pub policy: GatePolicy,
}

impl AutotuneOptions {
    pub fn new(model: PathBuf, runtime_dir: PathBuf, data_dir: PathBuf, baseline_threads: u32) -> AutotuneOptions {
        AutotuneOptions {
            model,
            runtime_dir,
            data_dir,
            baseline_threads,
            threads: None,
            rounds: 3,
            reps: 3,
            pp: 256,
            tg: 64,
            bench_repack: false,
            skip_threads: false,
            ubatch: None,
            kv: true,
            kv_ctx: 2048,
            kv_short_pp: 64,
            kv_long_pp: 1536,
            kv_tg: 32,
            server_repeats: 5,
            repack_ab: true,
            lifecycle: true,
            lifecycle_repeats: 3,
            quality: None,
            max_quiet_load: 0.5,
            require_quiet: false,
            current_kv: "f16".into(),
        }
    }
}

fn bench_err(e: impl std::fmt::Display) -> NanoError {
    NanoError::Backend { backend: "nano-bench".into(), message: e.to_string() }
}

/// nano-bench `quality` options with the defaults of its CLI.
fn quality_defaults() -> NanoResult<quality::QualityOpts> {
    #[derive(clap::Parser)]
    struct Defaults {
        #[command(flatten)]
        q: quality::QualityOpts,
    }
    <Defaults as clap::Parser>::try_parse_from(["quality"])
        .map(|d| d.q)
        .map_err(|e| NanoError::Internal(format!("nano-bench quality defaults: {e}")))
}

/// nano-bench talks plain HTTP to llama-server, but in any binary that also links
/// nano-infer (default feature `tls`), reqwest is unified with `rustls-no-provider` and
/// building a client panics unless a process-wide crypto provider exists. Install `ring`
/// (same provider and features as nano-infer/nano-client) unless one is installed already.
pub fn ensure_tls_provider() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if rustls::crypto::CryptoProvider::get_default().is_none() {
            // Err means another thread won the race; a provider exists either way.
            let _ = rustls::crypto::ring::default_provider().install_default();
        }
    });
}

/// Run the autotune and store the record. Returns the record path.
pub fn run(o: &AutotuneOptions) -> NanoResult<(PathBuf, AutotuneRecord)> {
    ensure_tls_provider();
    let rt = Runtime::new(o.runtime_dir.clone()).map_err(bench_err)?;
    let snap = nano_resources::detect();
    let machine = machine::fingerprint(&snap, rt.build().as_deref());
    let model = ModelProfile::from_gguf(&o.model, true)?;
    let sha = model.sha256.clone().unwrap_or_default();
    let stamp: String = crate::utc_now().chars().filter(char::is_ascii_alphanumeric).collect();
    let raw_dir = autotune::autotune_dir(&o.data_dir).join("raw").join(format!(
        "{}-{}-{stamp}",
        machine.fingerprint,
        &sha[..sha.len().min(16)]
    ));
    std::fs::create_dir_all(&raw_dir)?;
    let before = NoisePoint::capture();
    if o.require_quiet && !autotune::is_quiet(before.loadavg[0], o.max_quiet_load) {
        return Err(NanoError::NotReady(format!(
            "host loadavg(1m) {:.2} ≥ quiet threshold {:.2} (top: {}); run in a quiet window or drop --require-quiet",
            before.loadavg[0],
            o.max_quiet_load,
            before.top_cpu.join("; ")
        )));
    }
    let tokio = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
    let energy = energy::probe();
    let mut rec = AutotuneRecord {
        schema: crate::AUTOTUNE_SCHEMA.into(),
        created_utc: crate::utc_now(),
        machine,
        model: ModelRef {
            id: model.id.clone(),
            file: model.file_name().unwrap_or_default(),
            sha256: sha,
            size_bytes: model.size_bytes,
            quantization: model.quantization.clone(),
            architecture: model.architecture.clone(),
        },
        runtime_build: rt.build(),
        baseline_threads: o.baseline_threads,
        loadavg_before: before.loadavg,
        loadavg_after: before.loadavg,
        top_cpu_before: before.top_cpu.clone(),
        max_quiet_load: o.max_quiet_load,
        threads: None,
        batch: None,
        kv: None,
        repack: None,
        lifecycle: None,
        quality: Vec::new(),
        energy: energy.clone(),
        noisy: false,
        noisy_reasons: Vec::new(),
        errors: Vec::new(),
        raw_dir: raw_dir.display().to_string(),
        carried: Vec::new(),
    };
    let ctx = Ctx { o, rt: &rt, raw_dir: &raw_dir, tokio: &tokio, energy: &energy };

    if !o.skip_threads {
        let cands = o.threads.clone().unwrap_or_else(|| autotune::td014_candidates(&snap, o.baseline_threads));
        eprintln!("[optimize] threads A/B over {cands:?} ({} rounds × {} reps)", o.rounds, o.reps);
        match ctx.threads_ab(&cands, &snap) {
            Ok(t) => rec.threads = Some(t),
            Err(e) => rec.errors.push(format!("threads: {e}")),
        }
    }
    if let Some(ub) = &o.ubatch {
        eprintln!("[optimize] ubatch A/B over {ub:?}");
        match ctx.batch_ab(ub) {
            Ok(b) => rec.batch = Some(b),
            Err(e) => rec.errors.push(format!("batch: {e}")),
        }
    }
    if o.kv {
        eprintln!(
            "[optimize] KV f16 vs q8_0 at ctx {} (short pp{} / long pp{})",
            o.kv_ctx, o.kv_short_pp, o.kv_long_pp
        );
        rec.kv = Some(ctx.kv_ab(&mut rec.errors));
    }
    if o.repack_ab {
        eprintln!("[optimize] repack on vs --no-repack");
        match ctx.pair("repack", ("repack=on", "repack=off"), (vec![], true), (vec![], false), o.pp, o.tg, o.kv_ctx) {
            Ok(p) => rec.repack = Some(p),
            Err(e) => rec.errors.push(format!("repack: {e}")),
        }
    }
    if o.lifecycle {
        eprintln!("[optimize] cold/warm start and unload ({} repeats)", o.lifecycle_repeats);
        rec.lifecycle = Some(ctx.lifecycle());
    }
    if let Some(q) = &o.quality {
        eprintln!("[optimize] quality A/B of the KV type ({} tasks/class)", q.limit_per_class);
        match ctx.quality_ab(q, &rec.model.sha256) {
            Ok(g) => rec.quality.push(g),
            Err(e) => rec.errors.push(format!("quality: {e}")),
        }
    }

    let after = NoisePoint::capture();
    rec.loadavg_after = after.loadavg;
    finalize_noise(&mut rec);
    // An unreadable older record is replaced, not fatal: this run's numbers are kept.
    if let Ok(Some((_, old))) = autotune::load(&o.data_dir, &rec.machine.fingerprint, &rec.model.sha256) {
        rec.carry_over(old);
    }
    let path = autotune::save(&o.data_dir, &rec)?;
    Ok((path, rec))
}

fn finalize_noise(rec: &mut AutotuneRecord) {
    let mut reasons = Vec::new();
    if !autotune::is_quiet(rec.loadavg_before[0], rec.max_quiet_load) {
        reasons.push(format!(
            "host loadavg(1m) before {:.2} ≥ quiet threshold {:.2}",
            rec.loadavg_before[0], rec.max_quiet_load
        ));
    }
    if let Some(t) = &rec.threads {
        for (what, s) in [("decode", &t.decode), ("prefill", &t.prefill)] {
            for x in s.iter().filter(|x| x.summary.cv > 0.05) {
                reasons.push(format!("threads {what} t={}: CV {:.1} % > 5 %", x.value, x.summary.cv * 100.0));
            }
        }
    }
    let pairs = rec.kv.iter().flat_map(|k| [k.short.as_ref(), k.long.as_ref()]).flatten().chain(rec.repack.as_ref());
    for p in pairs {
        if p.noisy {
            reasons.push(format!(
                "{} vs {}: noisy (loadavg {:.2}–{:.2}, max CV {:.1} %)",
                p.label_a,
                p.label_b,
                p.loadavg.0,
                p.loadavg.1,
                p.max_cv * 100.0
            ));
        }
    }
    rec.noisy = !reasons.is_empty();
    rec.noisy_reasons = reasons;
}

struct Ctx<'a> {
    o: &'a AutotuneOptions,
    rt: &'a Runtime,
    raw_dir: &'a Path,
    tokio: &'a tokio::runtime::Runtime,
    energy: &'a EnergyStatus,
}

/// One row of `llama-bench -o json`.
#[derive(Debug, Clone, PartialEq)]
pub struct LbRow {
    pub n_threads: u32,
    pub n_prompt: u32,
    pub n_gen: u32,
    pub n_ubatch: u32,
    pub samples_ts: Vec<f64>,
}

/// Parse `llama-bench -o json` output.
pub fn parse_llama_bench(json: &[u8]) -> NanoResult<Vec<LbRow>> {
    let rows: Vec<serde_json::Value> =
        serde_json::from_slice(json).map_err(|e| bench_err(format!("llama-bench JSON: {e}")))?;
    let u = |v: &serde_json::Value, k: &str| v[k].as_u64().unwrap_or(0) as u32;
    Ok(rows
        .iter()
        .map(|r| LbRow {
            n_threads: u(r, "n_threads"),
            n_prompt: u(r, "n_prompt"),
            n_gen: u(r, "n_gen"),
            n_ubatch: u(r, "n_ubatch"),
            samples_ts: r["samples_ts"]
                .as_array()
                .map(|a| a.iter().filter_map(|x| x.as_f64()).collect())
                .unwrap_or_default(),
        })
        .collect())
}

/// Rotate `cands` by `round` (round-robin order spreads slow drift over all candidates).
pub fn rotated(cands: &[u32], round: u32) -> Vec<u32> {
    if cands.is_empty() {
        return Vec::new();
    }
    let k = round as usize % cands.len();
    cands[k..].iter().chain(cands[..k].iter()).copied().collect()
}

fn join(v: &[u32]) -> String {
    v.iter().map(u32::to_string).collect::<Vec<_>>().join(",")
}

impl Ctx<'_> {
    fn llama_bench(&self, args: &[String]) -> NanoResult<(Vec<String>, Vec<LbRow>)> {
        let out = Command::new(self.rt.bench_bin())
            .args(args)
            .output()
            .map_err(|e| bench_err(format!("spawn {}: {e}", self.rt.bench_bin().display())))?;
        if !out.status.success() {
            let err = String::from_utf8_lossy(&out.stderr);
            let tail: String = err.chars().rev().take(800).collect::<Vec<_>>().into_iter().rev().collect();
            return Err(bench_err(format!("llama-bench failed ({}): {tail}", out.status)));
        }
        let mut recorded = vec![self.rt.bench_bin().display().to_string()];
        recorded.extend(args.iter().cloned());
        Ok((recorded, parse_llama_bench(&out.stdout)?))
    }

    fn base_args(&self) -> Vec<String> {
        vec![
            "-m".into(),
            self.o.model.display().to_string(),
            "-r".into(),
            self.o.reps.to_string(),
            "--repack".into(),
            if self.o.bench_repack { "1" } else { "0" }.into(),
            "-o".into(),
            "json".into(),
        ]
    }

    fn threads_ab(&self, cands: &[u32], snap: &nano_core::ResourceSnapshot) -> NanoResult<ThreadsTune> {
        let (mut decode, mut prefill): (BTreeMap<u32, Vec<f64>>, BTreeMap<u32, Vec<f64>>) = Default::default();
        let mut all_args = Vec::new();
        for round in 0..self.o.rounds.max(1) {
            let mut args = self.base_args();
            args.extend([
                "-t".into(),
                join(&rotated(cands, round)),
                "-p".into(),
                self.o.pp.to_string(),
                "-n".into(),
                self.o.tg.to_string(),
            ]);
            let (recorded, rows) = self.llama_bench(&args)?;
            for row in rows {
                let target = if row.n_prompt > 0 { &mut prefill } else { &mut decode };
                target.entry(row.n_threads).or_default().extend(row.samples_ts);
            }
            all_args.push(recorded);
        }
        let to_series = |m: BTreeMap<u32, Vec<f64>>| m.into_iter().map(|(t, s)| Series::new(t, s)).collect();
        Ok(ThreadsTune {
            physical: snap.default_threads(),
            logical: snap.logical_cores,
            affinity: snap.affinity_cores,
            candidates: cands.to_vec(),
            decode: to_series(decode),
            prefill: to_series(prefill),
            pp: self.o.pp,
            tg: self.o.tg,
            rounds: self.o.rounds.max(1),
            reps: self.o.reps,
            repack: self.o.bench_repack,
            args: all_args,
        })
    }

    fn batch_ab(&self, ubatch: &[u32]) -> NanoResult<BatchTune> {
        let mut prefill: BTreeMap<u32, Vec<f64>> = BTreeMap::new();
        let mut all_args = Vec::new();
        let pp = self.o.pp.max(512);
        for round in 0..self.o.rounds.max(1) {
            let mut args = self.base_args();
            args.extend([
                "-t".into(),
                self.o.baseline_threads.to_string(),
                "-p".into(),
                pp.to_string(),
                "-n".into(),
                "0".into(),
                "-ub".into(),
                join(&rotated(ubatch, round)),
            ]);
            let (recorded, rows) = self.llama_bench(&args)?;
            for row in rows.into_iter().filter(|r| r.n_prompt > 0) {
                prefill.entry(row.n_ubatch).or_default().extend(row.samples_ts);
            }
            all_args.push(recorded);
        }
        Ok(BatchTune {
            threads: self.o.baseline_threads,
            prefill: prefill.into_iter().map(|(u, s)| Series::new(u, s)).collect(),
            pp,
            args: all_args,
        })
    }

    fn server_opts(&self, extra: Vec<String>, repack: bool, ctx: u32) -> ServerOpts {
        ServerOpts {
            model: Some(self.o.model.display().to_string()),
            endpoint: None,
            api_key: None,
            runtime_dir: Some(self.rt.dir.clone()),
            models_dir: None,
            threads: Some(self.o.baseline_threads),
            threads_batch: Some(self.o.baseline_threads),
            ctx: Some(ctx),
            repack,
            cache_ram_mib: 0,
            reasoning: "off".into(),
            server_args: extra,
            ready_timeout_s: 300,
            no_hash: false,
        }
    }

    fn common(&self, label: &str) -> CommonOpts {
        CommonOpts {
            profile: None,
            out_dir: self.raw_dir.to_path_buf(),
            out: Some(self.raw_dir.join(format!("{label}.json"))),
            label: Some(label.to_string()),
            max_quiet_load: self.o.max_quiet_load,
            cv_threshold: 0.05,
            max_series: 300,
        }
    }

    /// One `nano-bench runtime` run (schema v1 result written to the raw dir).
    fn runtime_run(
        &self,
        label: &str,
        extra: Vec<String>,
        repack: bool,
        pp: u32,
        tg: u32,
        ctx: u32,
    ) -> NanoResult<(String, BenchResult, Option<f64>)> {
        let opts = runtime::RuntimeOpts {
            common: self.common(label),
            server: self.server_opts(extra, repack, ctx),
            pp,
            tg,
            repeats: self.o.server_repeats,
            max_repeats: self.o.server_repeats + 2,
            no_llama_bench: true,
            bench_reps: 3,
        };
        let meter = EnergyMeter::start(self.energy);
        let r = self.tokio.block_on(runtime::run(&opts)).map_err(bench_err)?;
        let joules = meter.and_then(|m| m.joules());
        if r.status == BenchStatus::Failed {
            return Err(bench_err(format!("{label}: {}", r.error.clone().unwrap_or_default())));
        }
        let path = opts.common.out.expect("set").display().to_string();
        Ok((path, r, joules))
    }

    /// Baseline (A) then candidate (B), or B then A when `swap` (ABBA across pairs).
    #[allow(clippy::too_many_arguments)]
    fn pair(
        &self,
        name: &str,
        labels: (&str, &str),
        a: (Vec<String>, bool),
        b: (Vec<String>, bool),
        pp: u32,
        tg: u32,
        ctx: u32,
    ) -> NanoResult<PairAnalysis> {
        self.pair_ordered(name, labels, a, b, pp, tg, ctx, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn pair_ordered(
        &self,
        name: &str,
        labels: (&str, &str),
        a: (Vec<String>, bool),
        b: (Vec<String>, bool),
        pp: u32,
        tg: u32,
        ctx: u32,
        swap: bool,
    ) -> NanoResult<PairAnalysis> {
        let la = format!("{name}-{}", labels.0.replace('=', "-"));
        let lb = format!("{name}-{}", labels.1.replace('=', "-"));
        let (ra, rb) = if swap {
            let rb = self.runtime_run(&lb, b.0, b.1, pp, tg, ctx)?;
            let ra = self.runtime_run(&la, a.0, a.1, pp, tg, ctx)?;
            (ra, rb)
        } else {
            let ra = self.runtime_run(&la, a.0, a.1, pp, tg, ctx)?;
            let rb = self.runtime_run(&lb, b.0, b.1, pp, tg, ctx)?;
            (ra, rb)
        };
        let mut p = autotune::analyze_pair(&ra.1, &rb.1, labels, (&ra.0, &rb.0), self.o.max_quiet_load);
        if let (Some(ja), Some(jb)) = (ra.2, rb.2) {
            p.energy_j = Some((ja, jb));
        }
        Ok(p)
    }

    fn kv_ab(&self, errors: &mut Vec<String>) -> KvTune {
        let kv = |t: &str| vec!["-ctk".to_string(), t.to_string(), "-ctv".to_string(), t.to_string()];
        let o = self.o;
        let mut tune = KvTune { ctx: o.kv_ctx, short: None, long: None };
        let labels = ("kv=f16", "kv=q8_0");
        match self.pair_ordered(
            "kv-short",
            labels,
            (kv("f16"), false),
            (kv("q8_0"), false),
            o.kv_short_pp,
            o.kv_tg * 2,
            o.kv_ctx,
            false,
        ) {
            Ok(p) => tune.short = Some(p),
            Err(e) => errors.push(format!("kv short: {e}")),
        }
        match self.pair_ordered(
            "kv-long",
            labels,
            (kv("f16"), false),
            (kv("q8_0"), false),
            o.kv_long_pp,
            o.kv_tg,
            o.kv_ctx,
            true,
        ) {
            Ok(p) => tune.long = Some(p),
            Err(e) => errors.push(format!("kv long: {e}")),
        }
        tune
    }

    fn lifecycle(&self) -> LifecycleTune {
        let mut out = LifecycleTune::default();
        let opts = cold_start::ColdStartOpts {
            common: self.common("lifecycle-cold-start"),
            server: self.server_opts(vec![], false, self.o.kv_ctx),
            repeats: self.o.lifecycle_repeats,
        };
        match self.tokio.block_on(cold_start::run(&opts)) {
            Ok(r) => {
                let m = |k: &str| r.metrics.get(k).map(|x| x.summary.clone());
                out.cold_ready_ms = m("cold.ready_ms");
                out.warm_ready_ms = m("warm.ready_ms");
                out.cold_model_load_ms = m("cold.model_load_ms");
                out.warm_model_load_ms = m("warm.model_load_ms");
                out.cold_start_file = opts.common.out.as_ref().map(|p| p.display().to_string());
                if r.status != BenchStatus::Ok {
                    out.notes.push(format!("cold-start status {:?}: {}", r.status, r.error.unwrap_or_default()));
                }
                out.notes.extend(r.notes);
            }
            Err(e) => out.notes.push(format!("cold-start failed: {e}")),
        }
        let (mut unload, mut rss) = (Vec::new(), Vec::new());
        for i in 0..self.o.lifecycle_repeats {
            match self.unload_once() {
                Ok((ms, r)) => {
                    unload.push(ms);
                    if let Some(r) = r {
                        rss.push(r);
                    }
                }
                Err(e) => out.notes.push(format!("unload rep {i}: {e}")),
            }
        }
        if !unload.is_empty() {
            out.unload_ms = Some(Series::new(0, unload));
        }
        if !rss.is_empty() {
            out.rss_before_unload_mib = Some(Summary::of(&rss));
        }
        out
    }

    /// Spawn → ready → SIGTERM → exit; returns (ms, RSS MiB before SIGTERM).
    fn unload_once(&self) -> NanoResult<(f64, Option<f64>)> {
        let cfg = ServerConfig {
            model: self.o.model.clone(),
            threads: self.o.baseline_threads,
            threads_batch: self.o.baseline_threads,
            ctx: self.o.kv_ctx,
            parallel: 1,
            cache_ram_mib: 0,
            no_repack: true,
            reasoning: "off".into(),
            port: nano_bench::llama::free_port().map_err(bench_err)?,
            api_key: nano_bench::llama::random_token(),
            extra: vec![],
        };
        let mut srv = LlamaServer::spawn(self.rt, &cfg, &self.raw_dir.join("unload.server.log")).map_err(bench_err)?;
        let http = srv.client().map_err(bench_err)?;
        self.tokio.block_on(srv.wait_ready(&http, Duration::from_secs(300))).map_err(bench_err)?;
        let rss = nano_bench::procfs::read_mem(srv.pid).map(|m| m.vm_rss_kib as f64 / 1024.0);
        let t0 = Instant::now();
        let status = Command::new("kill").args(["-TERM", &srv.pid.to_string()]).status()?;
        if !status.success() {
            srv.kill();
            return Err(NanoError::Internal(format!("kill -TERM {} failed: {status}", srv.pid)));
        }
        while srv.is_running() {
            if t0.elapsed() > Duration::from_secs(15) {
                srv.kill();
                return Err(NanoError::Timeout(15_000));
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        Ok((t0.elapsed().as_secs_f64() * 1000.0, rss))
    }

    fn quality_ab(&self, q: &QualityAb, sha: &str) -> NanoResult<crate::quality_gate::QualityGateRecord> {
        let base = self.o.current_kv.clone();
        let cand = if base == "q8_0" { "f16" } else { "q8_0" };
        let run = |kv: &str| -> NanoResult<(String, BenchResult)> {
            let label = format!("quality-kv-{kv}");
            // Start from nano-bench's own CLI defaults so options it adds later keep
            // their documented default, then pin what the A/B depends on.
            let mut opts = quality_defaults()?;
            opts.common = self.common(&label);
            opts.server = self.server_opts(
                vec!["-ctk".into(), kv.into(), "-ctv".into(), kv.into()],
                false,
                self.o.kv_ctx.max(2048),
            );
            opts.datasets = q.datasets.clone();
            opts.splits = vec!["dev".into()];
            opts.classes = vec![];
            opts.langs = vec![];
            opts.limit_per_class = Some(q.limit_per_class);
            opts.max_tokens = 256;
            opts.temperature = 0.0;
            opts.thinking = "off".into();
            opts.system_prompt = None;
            opts.model_alias = "local".into();
            opts.verbose = false;
            let r = self.tokio.block_on(quality::run(&opts)).map_err(bench_err)?;
            if r.status == BenchStatus::Failed {
                return Err(bench_err(format!("{label}: {}", r.error.clone().unwrap_or_default())));
            }
            Ok((opts.common.out.expect("set").display().to_string(), r))
        };
        let (pa, a) = run(&base)?;
        let (pb, b) = run(cand)?;
        let mut g = quality_gate::evaluate("inference.kv_cache_type", json!(base), json!(cand), &a, &b, q.policy);
        g.baseline_file = Some(pa);
        g.candidate_file = Some(pb);
        if g.candidate_model_sha256.is_none() {
            g.candidate_model_sha256 = Some(sha.to_string());
            g.baseline_model_sha256 = Some(sha.to_string());
        }
        Ok(g)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_llama_bench_json() {
        let raw = br#"[{"n_threads":3,"n_prompt":256,"n_gen":0,"n_ubatch":512,"samples_ts":[250.1,251.2]},
                       {"n_threads":3,"n_prompt":0,"n_gen":64,"n_ubatch":512,"samples_ts":[36.0,36.5,35.9]}]"#;
        let rows = parse_llama_bench(raw).unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!((rows[0].n_threads, rows[0].n_prompt, rows[0].samples_ts.len()), (3, 256, 2));
        assert_eq!(rows[1].n_gen, 64);
        assert!(parse_llama_bench(b"not json").is_err());
    }

    #[test]
    fn nano_bench_quality_defaults_parse() {
        let q = quality_defaults().unwrap();
        assert_eq!(q.splits, vec!["dev".to_string()]);
        assert!(q.limit_per_class.is_none());
    }

    #[test]
    fn rotation_covers_every_position() {
        assert_eq!(rotated(&[2, 3, 4], 0), vec![2, 3, 4]);
        assert_eq!(rotated(&[2, 3, 4], 1), vec![3, 4, 2]);
        assert_eq!(rotated(&[2, 3, 4], 2), vec![4, 2, 3]);
        assert_eq!(rotated(&[2, 3, 4], 3), vec![2, 3, 4]);
        assert!(rotated(&[], 1).is_empty());
    }

    #[test]
    fn noise_verdict_uses_load_before_and_cv() {
        let snap = nano_core::ResourceSnapshot::default();
        let mut rec = AutotuneRecord {
            schema: crate::AUTOTUNE_SCHEMA.into(),
            created_utc: String::new(),
            machine: machine::fingerprint(&snap, None),
            model: ModelRef::default(),
            runtime_build: None,
            baseline_threads: 2,
            loadavg_before: [0.2, 0.2, 0.2],
            loadavg_after: [3.5, 1.0, 0.5], // raised by the benchmark itself: ignored
            top_cpu_before: vec![],
            max_quiet_load: 0.5,
            threads: None,
            batch: None,
            kv: None,
            repack: None,
            lifecycle: None,
            quality: vec![],
            energy: EnergyStatus::NotMeasured { reason: String::new() },
            noisy: false,
            noisy_reasons: vec![],
            errors: vec![],
            raw_dir: String::new(),
            carried: vec![],
        };
        finalize_noise(&mut rec);
        assert!(!rec.noisy, "{:?}", rec.noisy_reasons);
        rec.loadavg_before[0] = 0.9;
        finalize_noise(&mut rec);
        assert!(rec.noisy);
        rec.loadavg_before[0] = 0.1;
        rec.threads = Some(ThreadsTune {
            physical: 2,
            logical: 4,
            affinity: 4,
            candidates: vec![2, 4],
            decode: vec![crate::autotune::tests::series(4, 59.8, 0.09, 9)],
            prefill: vec![],
            pp: 256,
            tg: 64,
            rounds: 3,
            reps: 3,
            repack: false,
            args: vec![],
        });
        finalize_noise(&mut rec);
        assert!(rec.noisy && rec.noisy_reasons[0].contains("t=4"));
    }
}
