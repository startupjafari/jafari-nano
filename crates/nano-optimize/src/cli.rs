//! `jafari-nano optimize …` subcommands ([`OptimizeCommand`]).
//!
//! `--config` and `--json` are **global flags of the host CLI** (`jafari-nano`); the
//! subcommands do not redefine them (clap rejects duplicate global args). The host passes
//! them in a [`RunContext`]; the `nano-optimize` binary defines them itself.

use crate::apply::{self, ApplyPolicy};
use crate::autotune;
use crate::energy;
use crate::machine::{self, MachineId};
use crate::model::ModelProfile;
use crate::quality_gate::GatePolicy;
use crate::recommend::{self, Input, Level, Report, Workload};
use crate::runner::{self, AutotuneOptions, QualityAb};
use crate::store::{JournalEntry, Store};
use clap::{Args, Subcommand};
use nano_bench::schema::BenchResult;
use nano_core::config::ValueSource;
use nano_core::{LoadedConfig, NanoConfig, NanoError, NanoResult, ResourceSnapshot};
use serde_json::json;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Subcommand)]
pub enum OptimizeCommand {
    /// Recommendations with expected effect, evidence, confidence and risk.
    Recommend(RecommendArgs),
    /// Short measured A/B on this machine for one model (threads, KV, repack, start/unload).
    Autotune(AutotuneArgs),
    /// Write verified recommendations to the config overlay (dry run unless --yes).
    Apply(ApplyArgs),
    /// Restore the overlay as it was before the last apply (one command).
    Rollback(RollbackArgs),
    /// Show the change journal and verify its hash chain.
    Journal(JournalArgs),
}

/// Inputs shared by `recommend` and `apply`.
#[derive(Debug, Clone, Args)]
pub struct InputArgs {
    /// GGUF model (path, or file name in --models-dir). Default: `inference.default_model`.
    #[arg(long)]
    pub model: Option<String>,
    /// Models directory (default: `inference.models_dir`, else ~/.cache/jafari-nano/models).
    #[arg(long, env = "JN_MODELS_DIR")]
    pub models_dir: Option<PathBuf>,
    /// llama.cpp build directory (its name is part of the machine fingerprint).
    #[arg(long, env = "JN_RUNTIME_DIR")]
    pub runtime_dir: Option<PathBuf>,
    /// nano-bench schema v1 results (quality results feed the model-per-tier table). Repeatable.
    #[arg(long = "bench")]
    pub bench: Vec<PathBuf>,
    /// Prompt-length profile of the workload.
    #[arg(long, value_enum, default_value_t = Workload::Mixed)]
    pub workload: Workload,
    /// Data directory override (default: `engine.data_dir`). The overlay is only read by
    /// nano-core from the configured data dir.
    #[arg(long)]
    pub data_dir: Option<PathBuf>,
    /// Allowed accuracy drop for quality gates (absolute, 0.02 = 2 pp).
    #[arg(long, default_value_t = 0.02)]
    pub tolerance: f64,
}

#[derive(Debug, Clone, Args)]
pub struct RecommendArgs {
    #[command(flatten)]
    pub input: InputArgs,
}

#[derive(Debug, Clone, Args)]
pub struct AutotuneArgs {
    /// GGUF model (path or file name in --models-dir).
    #[arg(long)]
    pub model: String,
    #[arg(long, env = "JN_MODELS_DIR")]
    pub models_dir: Option<PathBuf>,
    #[arg(long, env = "JN_RUNTIME_DIR")]
    pub runtime_dir: Option<PathBuf>,
    #[arg(long)]
    pub data_dir: Option<PathBuf>,
    /// Thread candidates (default TD-014: physical, physical+1, all logical, current).
    #[arg(long, value_delimiter = ',')]
    pub threads: Option<Vec<u32>>,
    /// llama-bench rounds (candidate order rotates every round).
    #[arg(long, default_value_t = 3)]
    pub rounds: u32,
    /// llama-bench repetitions per round.
    #[arg(long, default_value_t = 3)]
    pub reps: u32,
    #[arg(long, default_value_t = 256)]
    pub pp: u32,
    #[arg(long, default_value_t = 64)]
    pub tg: u32,
    #[arg(long)]
    pub skip_threads: bool,
    /// ubatch candidates for a prefill A/B, e.g. `256,512` (off by default).
    #[arg(long, value_delimiter = ',')]
    pub ubatch: Option<Vec<u32>>,
    #[arg(long)]
    pub skip_kv: bool,
    /// Context of the KV, repack and lifecycle runs.
    #[arg(long, default_value_t = 2048)]
    pub kv_ctx: u32,
    #[arg(long, default_value_t = 64)]
    pub kv_short_pp: u32,
    #[arg(long, default_value_t = 1536)]
    pub kv_long_pp: u32,
    #[arg(long, default_value_t = 32)]
    pub kv_tg: u32,
    /// Measured requests per llama-server run (extra repeats up to +2 while CV > 5 %).
    #[arg(long, default_value_t = 5)]
    pub server_repeats: u32,
    #[arg(long)]
    pub skip_repack: bool,
    #[arg(long)]
    pub skip_lifecycle: bool,
    #[arg(long, default_value_t = 3)]
    pub lifecycle_repeats: u32,
    /// Also run the quality A/B of the KV type on a dev slice (needed to auto-apply it).
    #[arg(long)]
    pub quality: bool,
    #[arg(long, default_value_t = 3)]
    pub quality_limit_per_class: usize,
    #[arg(long = "dataset", default_value = "datasets/quality")]
    pub datasets: Vec<PathBuf>,
    #[arg(long, default_value_t = 0.02)]
    pub tolerance: f64,
    /// loadavg(1m) at or above this before the run marks the record noisy.
    #[arg(long, default_value_t = 0.5)]
    pub max_quiet_load: f64,
    /// Refuse to run on a loaded host (official runs).
    #[arg(long)]
    pub require_quiet: bool,
}

#[derive(Debug, Clone, Args)]
pub struct ApplyArgs {
    #[command(flatten)]
    pub input: InputArgs,
    /// Only these recommendation ids (repeatable). Default: every eligible one.
    #[arg(long = "id")]
    pub ids: Vec<String>,
    /// Actually write the overlay. Without it, `apply` only prints the plan.
    #[arg(long)]
    pub yes: bool,
    /// Accept verified evidence from a noisy host (smoke).
    #[arg(long)]
    pub allow_noisy: bool,
    #[arg(long, value_enum, default_value_t = Level::Medium)]
    pub max_risk: Level,
    /// Free-form note stored in the journal entry.
    #[arg(long)]
    pub note: Option<String>,
}

#[derive(Debug, Clone, Args)]
pub struct RollbackArgs {
    #[arg(long)]
    pub data_dir: Option<PathBuf>,
    /// Replace an overlay that was edited by hand after the last apply (it is backed up).
    #[arg(long)]
    pub force: bool,
}

#[derive(Debug, Clone, Args)]
pub struct JournalArgs {
    #[arg(long)]
    pub data_dir: Option<PathBuf>,
    /// Show at most the last N entries.
    #[arg(long)]
    pub limit: Option<usize>,
}

/// What the host CLI hands over: the effective config (file → overlay → env), where each
/// value came from, and the `--json` flag.
#[derive(Debug, Clone)]
pub struct RunContext {
    pub config: NanoConfig,
    pub sources: BTreeMap<String, ValueSource>,
    pub json: bool,
}

impl RunContext {
    pub fn from_loaded(loaded: &LoadedConfig, json: bool) -> RunContext {
        RunContext { config: loaded.config.clone(), sources: loaded.sources.clone(), json }
    }

    /// Load like `jafari-nano` does: `--config`, else the default path if it exists.
    pub fn load(config: Option<&Path>, json: bool) -> NanoResult<RunContext> {
        let path = match config {
            Some(p) => Some(p.to_path_buf()),
            None => Some(nano_core::config::default_config_path()).filter(|p| p.is_file()),
        };
        Ok(RunContext::from_loaded(&NanoConfig::load(path.as_deref())?, json))
    }
}

/// Result of a command: JSON document, human text and exit code.
#[derive(Debug, Clone)]
pub struct Output {
    pub json: serde_json::Value,
    pub human: String,
    pub code: i32,
}

/// Execute and print (`--json` → one JSON document on stdout). Returns the exit code.
pub fn run(cmd: &OptimizeCommand, ctx: &RunContext) -> i32 {
    match execute(cmd, ctx) {
        Ok(out) => {
            if ctx.json {
                println!("{}", serde_json::to_string_pretty(&out.json).unwrap_or_default());
            } else {
                print!("{}", out.human);
            }
            out.code
        }
        Err(e) => {
            if ctx.json {
                println!("{}", serde_json::to_string_pretty(&json!({ "error": e.to_body() })).unwrap_or_default());
            } else {
                eprintln!("optimize: {e}");
            }
            e.exit_code()
        }
    }
}

pub fn execute(cmd: &OptimizeCommand, ctx: &RunContext) -> NanoResult<Output> {
    match cmd {
        OptimizeCommand::Recommend(a) => {
            let (report, _) = build_report(&a.input, ctx)?;
            Ok(Output { human: recommend::render(&report), json: to_json(&report)?, code: 0 })
        }
        OptimizeCommand::Autotune(a) => cmd_autotune(a, ctx),
        OptimizeCommand::Apply(a) => cmd_apply(a, ctx),
        OptimizeCommand::Rollback(a) => {
            let data_dir = a.data_dir.clone().unwrap_or_else(|| ctx.config.data_dir());
            let store = Store::new(&data_dir);
            // Same fingerprint as `apply` (includes the runtime build).
            let fp = this_machine(None).fingerprint;
            let e = store.rollback(&fp, a.force)?;
            let human = format!(
                "rolled back journal entry {} → overlay {}\n{}",
                e.reverts.unwrap_or(0),
                if e.overlay_after_sha256.is_some() {
                    store.overlay_path().display().to_string()
                } else {
                    "removed".into()
                },
                render_entry(&e)
            );
            Ok(Output { human, json: to_json(&e)?, code: 0 })
        }
        OptimizeCommand::Journal(a) => {
            let data_dir = a.data_dir.clone().unwrap_or_else(|| ctx.config.data_dir());
            let store = Store::new(&data_dir);
            let entries = store.journal()?;
            let check = store.verify();
            let shown: Vec<&JournalEntry> =
                entries.iter().skip(a.limit.map_or(0, |n| entries.len().saturating_sub(n))).collect();
            let mut human = format!(
                "journal {} — {} entries, chain {}{}\n",
                store.journal_path().display(),
                check.entries,
                if check.ok { "OK" } else { "BROKEN" },
                if check.rollback_stack.is_empty() {
                    String::new()
                } else {
                    format!(", rollback would revert entry {}", check.rollback_stack.last().unwrap_or(&0))
                }
            );
            for p in &check.problems {
                human.push_str(&format!("  ! {p}\n"));
            }
            for e in &shown {
                human.push_str(&render_entry(e));
            }
            Ok(Output { human, json: json!({ "check": check, "entries": shown }), code: if check.ok { 0 } else { 1 } })
        }
    }
}

fn to_json<T: serde::Serialize>(v: &T) -> NanoResult<serde_json::Value> {
    serde_json::to_value(v).map_err(|e| NanoError::Internal(e.to_string()))
}

fn render_entry(e: &JournalEntry) -> String {
    let mut s = format!("#{} {} {:?} machine {}", e.seq, e.ts_utc, e.action, e.machine);
    if let Some(r) = e.reverts {
        s.push_str(&format!(" (reverts #{r})"));
    }
    s.push('\n');
    for c in &e.changes {
        s.push_str(&format!("  {} : {} → {}  [{}; {:?}]\n", c.key, c.before, c.after, c.recommendation, c.status));
        for ev in &c.evidence {
            s.push_str(&format!("    evidence: {ev}\n"));
        }
        for w in &c.warnings {
            s.push_str(&format!("    warning: {w}\n"));
        }
    }
    if let Some(n) = &e.note {
        s.push_str(&format!("  note: {n}\n"));
    }
    s
}

fn models_dir(arg: Option<&PathBuf>, cfg: &NanoConfig) -> PathBuf {
    arg.cloned().unwrap_or_else(|| {
        let m = cfg.models_dir();
        if m.is_dir() { m } else { nano_bench::llama::default_models_dir() }
    })
}

fn runtime_dir(arg: Option<&PathBuf>) -> PathBuf {
    arg.cloned().unwrap_or_else(nano_bench::llama::default_runtime_dir)
}

fn runtime_build(dir: &Path) -> Option<String> {
    nano_bench::llama::Runtime { dir: dir.to_path_buf() }.build()
}

fn resolve_model(arg: Option<&str>, models: &Path, cfg: &NanoConfig) -> NanoResult<Option<PathBuf>> {
    if let Some(a) = arg {
        return nano_bench::llama::resolve_model(a, models)
            .map(Some)
            .map_err(|e| NanoError::config("--model", e.to_string()));
    }
    let Some(id) = &cfg.inference.default_model else { return Ok(None) };
    let found = std::fs::read_dir(models).ok().and_then(|rd| {
        rd.filter_map(Result::ok)
            .map(|e| e.path())
            .find(|p| p.extension().is_some_and(|x| x == "gguf") && &nano_infer::registry::id_from_file_name(p) == id)
    });
    Ok(found)
}

/// Inputs → report (shared by `recommend` and `apply`).
pub fn build_report(a: &InputArgs, ctx: &RunContext) -> NanoResult<(Report, ResourceSnapshot)> {
    let cfg = &ctx.config;
    let data_dir = a.data_dir.clone().unwrap_or_else(|| cfg.data_dir());
    let snap = nano_resources::detect();
    let rt_dir = runtime_dir(a.runtime_dir.as_ref());
    let machine = machine::fingerprint(&snap, runtime_build(&rt_dir).as_deref());
    let (hw, limits) = cfg.effective_limits(snap.hardware_profile());
    let models = models_dir(a.models_dir.as_ref(), cfg);
    let model = match resolve_model(a.model.as_deref(), &models, cfg)? {
        Some(p) => Some(ModelProfile::from_gguf(&p, true)?),
        None => None,
    };
    let tune = match model.as_ref().and_then(|m| m.sha256.as_deref()) {
        Some(sha) => autotune::load(&data_dir, &machine.fingerprint, sha)?,
        None => None,
    };
    let mut bench = Vec::new();
    for p in &a.bench {
        let r = BenchResult::read(p).map_err(|e| NanoError::config("--bench", e))?;
        bench.push((p.display().to_string(), r));
    }
    let catalog =
        if bench.iter().any(|(_, r)| r.quality.is_some()) { recommend::scan_models(&models) } else { Vec::new() };
    let tune_path = tune.as_ref().map(|(p, _)| p.display().to_string());
    let input = Input {
        snapshot: &snap,
        machine: &machine,
        config: cfg,
        hardware: hw,
        limits,
        model: model.as_ref(),
        autotune: tune.as_ref().map(|(_, r)| (tune_path.as_deref().unwrap_or(""), r)),
        bench: &bench,
        catalog: &catalog,
        workload: a.workload,
        gate_policy: GatePolicy { tolerance: a.tolerance, ..GatePolicy::default() },
        energy: energy::probe(),
    };
    let mut report = recommend::recommend(&input);
    // Env beats the overlay: say so instead of writing a change that cannot take effect.
    for r in &mut report.recommendations {
        if let Some(k) = &r.config_key
            && let Some(ValueSource::Env(var)) = ctx.sources.get(k)
        {
            r.warnings.push(format!("{var} is set: the environment overrides the overlay for {k}"));
        }
    }
    Ok((report, snap))
}

fn cmd_apply(a: &ApplyArgs, ctx: &RunContext) -> NanoResult<Output> {
    let (report, _) = build_report(&a.input, ctx)?;
    let policy = ApplyPolicy { ids: a.ids.clone(), allow_noisy: a.allow_noisy, max_risk: a.max_risk };
    let plan = apply::plan(&report.recommendations, &policy);
    let mut human = String::new();
    for r in &plan.accepted {
        human.push_str(&format!(
            "  + {} {} : {} → {}\n",
            r.id,
            r.config_key.as_deref().unwrap_or_default(),
            r.current,
            r.proposed
        ));
    }
    for r in &plan.rejected {
        human.push_str(&format!("  - {}: {}\n", r.id, r.rejection));
    }
    let data_dir = a.input.data_dir.clone().unwrap_or_else(|| ctx.config.data_dir());
    let store = Store::new(&data_dir);
    if plan.accepted.is_empty() {
        human.insert_str(0, "nothing to apply:\n");
        return Ok(Output { human, json: json!({ "applied": false, "plan": plan }), code: 0 });
    }
    if !a.yes {
        human.insert_str(0, "dry run (pass --yes to write the overlay):\n");
        return Ok(Output { human, json: json!({ "applied": false, "dry_run": true, "plan": plan }), code: 0 });
    }
    // The journal must show that smoke evidence was accepted on purpose.
    let accepted: Vec<_> = plan
        .accepted
        .iter()
        .cloned()
        .map(|mut r| {
            if r.evidence_noisy {
                r.warnings.push("noisy evidence accepted with --allow-noisy (smoke)".into());
            }
            r
        })
        .collect();
    let entry = store.apply(&accepted, &ctx.config, &report.machine.fingerprint, a.note.clone())?;
    human.insert_str(0, &format!("applied → {}\n", store.overlay_path().display()));
    human.push_str(&render_entry(&entry));
    human.push_str("undo: jafari-nano optimize rollback\n");
    Ok(Output { human, json: json!({ "applied": true, "plan": plan, "journal_entry": entry }), code: 0 })
}

fn cmd_autotune(a: &AutotuneArgs, ctx: &RunContext) -> NanoResult<Output> {
    let cfg = &ctx.config;
    let models = models_dir(a.models_dir.as_ref(), cfg);
    let model =
        nano_bench::llama::resolve_model(&a.model, &models).map_err(|e| NanoError::config("--model", e.to_string()))?;
    let snap = nano_resources::detect();
    let baseline = cfg.resources.threads.unwrap_or_else(|| snap.default_threads()).max(1);
    let data_dir = a.data_dir.clone().unwrap_or_else(|| cfg.data_dir());
    let mut o = AutotuneOptions::new(model, runtime_dir(a.runtime_dir.as_ref()), data_dir, baseline);
    o.threads = a.threads.clone();
    o.rounds = a.rounds;
    o.reps = a.reps;
    o.pp = a.pp;
    o.tg = a.tg;
    o.bench_repack = !cfg.inference.no_repack;
    o.skip_threads = a.skip_threads;
    o.ubatch = a.ubatch.clone();
    o.kv = !a.skip_kv;
    o.kv_ctx = a.kv_ctx;
    o.kv_short_pp = a.kv_short_pp;
    o.kv_long_pp = a.kv_long_pp;
    o.kv_tg = a.kv_tg;
    o.server_repeats = a.server_repeats;
    o.repack_ab = !a.skip_repack;
    o.lifecycle = !a.skip_lifecycle;
    o.lifecycle_repeats = a.lifecycle_repeats;
    o.max_quiet_load = a.max_quiet_load;
    o.require_quiet = a.require_quiet;
    o.current_kv = cfg.inference.kv_cache_type.clone();
    if a.quality {
        o.quality = Some(QualityAb {
            datasets: a.datasets.clone(),
            limit_per_class: a.quality_limit_per_class,
            policy: GatePolicy { tolerance: a.tolerance, ..GatePolicy::default() },
        });
    }
    let (path, rec) = runner::run(&o)?;
    Ok(Output { human: render_autotune(&path, &rec), json: json!({ "record_path": path, "record": rec }), code: 0 })
}

fn render_autotune(path: &Path, r: &autotune::AutotuneRecord) -> String {
    let mut s = format!(
        "autotune → {}\nmachine {} — {}\nmodel {} ({})\nloadavg before {:.2} after {:.2}{}\n",
        path.display(),
        r.machine.fingerprint,
        r.machine.summary,
        r.model.id,
        &r.model.sha256[..r.model.sha256.len().min(16)],
        r.loadavg_before[0],
        r.loadavg_after[0],
        if r.noisy { format!("  NOISY: {}", r.noisy_reasons.join("; ")) } else { String::new() }
    );
    if let Some(t) = &r.threads {
        for (what, ser) in [("decode tg", &t.decode), ("prefill pp", &t.prefill)] {
            s.push_str(&format!("threads {what}:"));
            for x in ser.iter() {
                s.push_str(&format!(
                    "  t={} {:.1} (CV {:.1} %, n {})",
                    x.value,
                    x.summary.median,
                    x.summary.cv * 100.0,
                    x.summary.n
                ));
            }
            s.push('\n');
        }
    }
    if let Some(b) = &r.batch {
        s.push_str("ubatch prefill:");
        for x in &b.prefill {
            s.push_str(&format!("  ub={} {:.1} (CV {:.1} %)", x.value, x.summary.median, x.summary.cv * 100.0));
        }
        s.push('\n');
    }
    let pair_line = |p: &autotune::PairAnalysis| {
        let mut l = format!("{} → {}:", p.label_a, p.label_b);
        if let (Some(a), Some(b)) = (p.anon_a_mib, p.anon_b_mib) {
            l.push_str(&format!(" anon {a:.0}→{b:.0} MiB;"));
        }
        for m in &p.metrics {
            l.push_str(&format!(
                " {} {:+.1} % ({:?});",
                m.metric.trim_start_matches("server."),
                m.delta_rel * 100.0,
                m.verdict
            ));
        }
        l.push('\n');
        l
    };
    if let Some(k) = &r.kv {
        for (n, p) in [("short", &k.short), ("long", &k.long)] {
            if let Some(p) = p {
                s.push_str(&format!("kv {n} (ctx {}): {}", k.ctx, pair_line(p)));
            }
        }
    }
    if let Some(p) = &r.repack {
        s.push_str(&format!("repack: {}", pair_line(p)));
    }
    if let Some(l) = &r.lifecycle {
        let f = |x: &Option<nano_bench::stats::Summary>| {
            x.as_ref().map_or("n/a".into(), |v| format!("{:.0} ms (CV {:.1} %)", v.median, v.cv * 100.0))
        };
        s.push_str(&format!(
            "lifecycle: cold ready {}, warm ready {}, cold load {}, warm load {}, unload {}\n",
            f(&l.cold_ready_ms),
            f(&l.warm_ready_ms),
            f(&l.cold_model_load_ms),
            f(&l.warm_model_load_ms),
            l.unload_ms.as_ref().map_or("n/a".into(), |u| format!(
                "{:.0} ms (CV {:.1} %)",
                u.summary.median,
                u.summary.cv * 100.0
            ))
        ));
    }
    for g in &r.quality {
        s.push_str(&format!(
            "quality gate {} {}→{}: {} ({}/{} → {}/{}, lost {}, gained {}){}\n",
            g.param,
            g.baseline_value,
            g.candidate_value,
            if g.passed { "PASSED" } else { "FAILED" },
            g.baseline_correct,
            g.n,
            g.candidate_correct,
            g.n,
            g.lost,
            g.gained,
            if g.reasons.is_empty() { String::new() } else { format!(": {}", g.reasons.join("; ")) }
        ));
    }
    match &r.energy {
        energy::EnergyStatus::Available { source, .. } => s.push_str(&format!("energy: {source}\n")),
        energy::EnergyStatus::NotMeasured { reason } => s.push_str(&format!("energy: not measured — {reason}\n")),
    }
    for e in &r.errors {
        s.push_str(&format!("error: {e}\n"));
    }
    s.push_str("next: jafari-nano optimize recommend --model <same gguf>\n");
    s
}

/// For tests and the binary: fingerprint of this machine with a runtime dir.
pub fn this_machine(runtime: Option<&PathBuf>) -> MachineId {
    let snap = nano_resources::detect();
    machine::fingerprint(&snap, runtime_build(&runtime_dir(runtime)).as_deref())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::{CommandFactory, Parser};

    /// Host-like CLI with the global flags `jafari-nano` defines.
    #[derive(Debug, Parser)]
    struct Host {
        #[arg(long, global = true)]
        config: Option<PathBuf>,
        #[arg(long, global = true)]
        json: bool,
        #[command(subcommand)]
        cmd: HostCmd,
    }

    #[derive(Debug, Subcommand)]
    enum HostCmd {
        #[command(subcommand)]
        Optimize(OptimizeCommand),
    }

    #[test]
    fn embeds_under_a_host_with_global_json_and_config() {
        Host::command().debug_assert();
        let h = Host::try_parse_from(["jn", "optimize", "apply", "--id", "threads", "--yes", "--json"]).unwrap();
        assert!(h.json);
        let HostCmd::Optimize(OptimizeCommand::Apply(a)) = h.cmd else { panic!() };
        assert_eq!(a.ids, vec!["threads".to_string()]);
        assert!(a.yes && !a.allow_noisy);
        assert_eq!(a.max_risk, Level::Medium);
        let h =
            Host::try_parse_from(["jn", "optimize", "autotune", "--model", "m.gguf", "--threads", "2,3,4"]).unwrap();
        let HostCmd::Optimize(OptimizeCommand::Autotune(t)) = h.cmd else { panic!() };
        assert_eq!(t.threads, Some(vec![2, 3, 4]));
        assert!(Host::try_parse_from(["jn", "optimize", "rollback", "--config", "c.toml"]).is_ok());
    }

    #[test]
    fn journal_and_rollback_commands_on_an_empty_data_dir() {
        let d = tempfile::tempdir().unwrap();
        let ctx = RunContext { config: NanoConfig::default(), sources: BTreeMap::new(), json: true };
        let out =
            execute(&OptimizeCommand::Journal(JournalArgs { data_dir: Some(d.path().into()), limit: None }), &ctx)
                .unwrap();
        assert_eq!(out.code, 0);
        assert_eq!(out.json["check"]["entries"], 0);
        let err =
            execute(&OptimizeCommand::Rollback(RollbackArgs { data_dir: Some(d.path().into()), force: false }), &ctx);
        assert!(err.is_err());
    }
}
