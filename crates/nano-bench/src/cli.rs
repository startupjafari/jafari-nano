//! Command-line interface. `jafari-nano benchmark ...` can embed [`BenchCommand`] as a
//! subcommand; the `nano-bench` binary is a thin wrapper around [`run`].

use crate::compare::{CompareConfig, compare};
use crate::dataset;
use crate::env::{Environment, NoisePoint};
use crate::scenarios::{self, PROFILES, cold_start, micro, quality, runtime, service};
use crate::schema::{BenchResult, Status};
use clap::{Parser, Subcommand};
use std::path::PathBuf;
use std::time::Duration;

#[derive(Debug, Parser)]
#[command(name = "nano-bench", version, about = "Jafari Nano benchmark engine (Phase 2)")]
pub struct Cli {
    #[command(subcommand)]
    pub command: BenchCommand,
}

#[derive(Debug, Subcommand)]
pub enum BenchCommand {
    /// In-process micro benchmarks (p50/p95/p99).
    Micro(micro::MicroOpts),
    /// Prefill/decode through llama-server + llama-bench (B-runtime).
    Runtime(runtime::RuntimeOpts),
    /// End-to-end short/long requests against an endpoint.
    Service(service::ServiceOpts),
    /// Cold vs warm start: exec → ready, model load, first token.
    ColdStart(cold_start::ColdStartOpts),
    /// Quality runner; with one spawned model this is baseline B-0.
    Quality(Box<quality::QualityOpts>),
    /// Compare two result files with noise bands.
    Compare {
        baseline: PathBuf,
        candidate: PathBuf,
        #[arg(long, default_value_t = 0.03)]
        min_effect: f64,
        #[arg(long, default_value_t = 2.0)]
        cv_k: f64,
        /// Print JSON instead of a table.
        #[arg(long)]
        json: bool,
        /// Exit with status 1 if any metric or quality group regressed.
        #[arg(long)]
        fail_on_regression: bool,
    },
    /// LLM judge: calibrate against hand labels, or judge a stored quality result.
    Judge {
        #[command(subcommand)]
        cmd: JudgeCmd,
    },
    /// Product hypothesis: B-0 vs the Nano pipeline (HTTP API) on the frozen test split.
    Hypothesis(Box<crate::hypothesis::HypothesisOpts>),
    /// Regression gates from `datasets/gates.toml` (exit 1 on a failed or errored gate).
    Gate {
        #[arg(long, default_value = "datasets/gates.toml")]
        file: PathBuf,
        /// Profile: `ci` (deterministic, no models) or `nightly` (adds model-backed gates).
        #[arg(long, default_value = "ci")]
        profile: String,
        /// Treat pending/skipped gates as failures.
        #[arg(long)]
        strict: bool,
        /// Run only these gate ids (repeatable).
        #[arg(long)]
        only: Vec<String>,
        #[arg(long, default_value = "target/nano-bench/gates")]
        out_dir: PathBuf,
        /// Report file (default: `<out-dir>/gate-<profile>.json`).
        #[arg(long)]
        json: Option<PathBuf>,
        /// List gates and profiles, run nothing.
        #[arg(long)]
        list: bool,
        #[arg(long)]
        verbose: bool,
    },
    /// Store a quality result as the model-backed gate baseline (per-task verdicts).
    Baseline {
        #[arg(long)]
        from: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Dataset tools.
    Dataset {
        #[command(subcommand)]
        cmd: DatasetCmd,
    },
    /// Print the profile emulation table, or one field (`--get B --field cpuset`).
    Profiles {
        #[arg(long)]
        get: Option<String>,
        #[arg(long)]
        field: Option<String>,
    },
    /// Print the captured environment and current noise as JSON.
    Env,
    /// Spawn a command and sample its process tree until it exits.
    Sample {
        #[arg(long, default_value_t = 100)]
        interval_ms: u64,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(trailing_var_arg = true, required = true)]
        cmd: Vec<String>,
    },
    /// Summarize a result file.
    Show { file: PathBuf },
    /// Re-grade the stored answers of a quality result with the current checker (no model
    /// run). Writes `<file>.rescored.json` unless `--out` is given.
    Rescore {
        file: PathBuf,
        #[arg(long = "dataset", default_value = "datasets/quality")]
        datasets: Vec<PathBuf>,
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

#[derive(Debug, Subcommand)]
pub enum JudgeCmd {
    /// Judge the hand-labelled dev items; report accuracy and Cohen's κ per class.
    Calibrate(Box<crate::judge::CalibrateOpts>),
    /// Judge the answers of a quality result for the classes the calibration accepted.
    Run(Box<crate::judge::RunOpts>),
}

#[derive(Debug, Subcommand)]
pub enum DatasetCmd {
    /// Validate format, ids, check params and expected-answer self-consistency.
    Validate {
        #[arg(required = true)]
        paths: Vec<PathBuf>,
    },
    /// Freeze a split directory: write `MANIFEST.sha256` (sha256sum format) over its
    /// `*.jsonl` files (R-06). Refuses to overwrite an existing manifest without `--force`.
    Freeze {
        #[arg(default_value = "datasets/quality/jafari-mix/test")]
        dir: PathBuf,
        #[arg(long)]
        force: bool,
    },
    /// Verify a frozen split against its `MANIFEST.sha256` (exit 1 on any difference).
    Verify {
        #[arg(default_value = "datasets/quality/jafari-mix/test")]
        dir: PathBuf,
    },
}

/// Exit code of a finished scenario: 0 ok/partial/skipped, 2 failed.
fn code(r: &BenchResult) -> i32 {
    if r.status == Status::Failed { 2 } else { 0 }
}

fn runtime() -> tokio::runtime::Runtime {
    // Current-thread: no extra worker threads competing with the measured process.
    tokio::runtime::Builder::new_current_thread().enable_all().build().expect("tokio runtime")
}

/// Run a parsed command; returns the process exit code.
pub fn run(cmd: BenchCommand) -> i32 {
    let res: Result<i32, String> = match cmd {
        BenchCommand::Micro(o) => {
            if o.list {
                for c in crate::micro::builtin() {
                    println!("{}", c.name);
                }
                Ok(0)
            } else {
                micro::run(&o).map(|r| code(&r)).map_err(|e| e.to_string())
            }
        }
        BenchCommand::Runtime(o) => runtime().block_on(runtime::run(&o)).map(|r| code(&r)).map_err(|e| e.to_string()),
        BenchCommand::Service(o) => runtime().block_on(service::run(&o)).map(|r| code(&r)).map_err(|e| e.to_string()),
        BenchCommand::ColdStart(o) => {
            runtime().block_on(cold_start::run(&o)).map(|r| code(&r)).map_err(|e| e.to_string())
        }
        BenchCommand::Quality(o) => runtime().block_on(quality::run(&o)).map(|r| code(&r)).map_err(|e| e.to_string()),
        BenchCommand::Compare { baseline, candidate, min_effect, cv_k, json, fail_on_regression } => cmd_compare(
            &baseline,
            &candidate,
            CompareConfig { min_effect, cv_k, ..Default::default() },
            json,
            fail_on_regression,
        ),
        BenchCommand::Judge { cmd: JudgeCmd::Calibrate(o) } => {
            runtime().block_on(crate::judge::calibrate(&o)).map(|_| 0).map_err(|e| e.to_string())
        }
        BenchCommand::Judge { cmd: JudgeCmd::Run(o) } => {
            runtime().block_on(crate::judge::run(&o)).map(|_| 0).map_err(|e| e.to_string())
        }
        BenchCommand::Hypothesis(o) => {
            runtime().block_on(crate::hypothesis::run(&o)).map(|_| 0).map_err(|e| e.to_string())
        }
        BenchCommand::Gate { file, profile, strict, only, out_dir, json, list, verbose } => {
            cmd_gate(&file, &profile, strict, only, out_dir, json, list, verbose)
        }
        BenchCommand::Baseline { from, out } => crate::gate::baseline_from_result(&from).and_then(|b| {
            let text = serde_json::to_string_pretty(&b).map_err(|e| e.to_string())?;
            std::fs::write(&out, text + "\n").map_err(|e| format!("{}: {e}", out.display()))?;
            eprintln!("{} tasks → {}", b.tasks.len(), out.display());
            Ok(0)
        }),
        BenchCommand::Dataset { cmd: DatasetCmd::Validate { paths } } => cmd_validate(&paths),
        BenchCommand::Dataset { cmd: DatasetCmd::Freeze { dir, force } } => cmd_freeze(&dir, force),
        BenchCommand::Dataset { cmd: DatasetCmd::Verify { dir } } => cmd_verify(&dir),
        BenchCommand::Profiles { get, field } => match get {
            None => {
                println!("id\tcpuset\tmem\tthreads\tctx\tb0_model");
                for p in PROFILES {
                    println!("{}\t{}\t{}\t{}\t{}\t{}", p.id, p.cpuset, p.mem, p.threads, p.ctx, p.b0_model);
                }
                Ok(0)
            }
            Some(id) => match scenarios::profile_spec(&id) {
                None => Err(format!("unknown profile `{id}`")),
                Some(p) => {
                    let v = match field.as_deref() {
                        Some("cpuset") => p.cpuset.to_string(),
                        Some("mem") => p.mem.to_string(),
                        Some("threads") => p.threads.to_string(),
                        Some("ctx") => p.ctx.to_string(),
                        Some("model") | Some("b0_model") => p.b0_model.to_string(),
                        Some(f) => return fail(format!("unknown field `{f}`")),
                        None => format!("{} {} {} {} {}", p.cpuset, p.mem, p.threads, p.ctx, p.b0_model),
                    };
                    println!("{v}");
                    Ok(0)
                }
            },
        },
        BenchCommand::Env => {
            let v = serde_json::json!({ "env": Environment::capture(), "noise": NoisePoint::capture() });
            println!("{}", serde_json::to_string_pretty(&v).unwrap_or_default());
            Ok(0)
        }
        BenchCommand::Sample { interval_ms, out, cmd } => sample_command(&cmd, interval_ms, out),
        BenchCommand::Show { file } => BenchResult::read(&file).map(|r| {
            print!("{}", show(&r));
            0
        }),
        BenchCommand::Rescore { file, datasets, out } => cmd_rescore(&file, &datasets, out),
    };
    match res {
        Ok(c) => c,
        Err(e) => {
            eprintln!("nano-bench: {e}");
            2
        }
    }
}

fn cmd_compare(
    baseline: &std::path::Path,
    candidate: &std::path::Path,
    cfg: CompareConfig,
    json: bool,
    fail_on_regression: bool,
) -> Result<i32, String> {
    let a = BenchResult::read(baseline)?;
    let b = BenchResult::read(candidate)?;
    let c = compare(&a, &b, &cfg);
    if json {
        println!("{}", serde_json::to_string_pretty(&c).map_err(|e| e.to_string())?);
    } else {
        print!("{}", c.render());
    }
    let regressed = c.metrics.iter().any(|m| m.verdict == crate::compare::Verdict::Regressed)
        || c.quality.iter().any(|q| q.verdict == crate::compare::Verdict::Regressed);
    Ok(if fail_on_regression && regressed { 1 } else { 0 })
}

fn cmd_rescore(file: &std::path::Path, datasets: &[PathBuf], out: Option<PathBuf>) -> Result<i32, String> {
    let mut r = BenchResult::read(file)?;
    let ds = dataset::load(datasets)?;
    let msg = quality::rescore(&mut r, &ds)?;
    let out = out.unwrap_or_else(|| file.with_extension("rescored.json"));
    r.write(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    if let Some(q) = &r.quality {
        eprint!("{}", quality::render_summary(q));
    }
    println!("{msg}\n→ {}", out.display());
    Ok(0)
}

fn cmd_validate(paths: &[PathBuf]) -> Result<i32, String> {
    let ds = dataset::load(paths)?;
    let rep = dataset::validate(&ds);
    println!("{}", serde_json::to_string_pretty(&rep).map_err(|e| e.to_string())?);
    eprintln!(
        "{} tasks, {} errors, {} warnings, sha256 {}",
        rep.n_tasks,
        rep.errors.len(),
        rep.warnings.len(),
        ds.sha256
    );
    Ok(if rep.errors.is_empty() { 0 } else { 1 })
}

#[allow(clippy::too_many_arguments)]
fn cmd_gate(
    file: &std::path::Path,
    profile: &str,
    strict: bool,
    only: Vec<String>,
    out_dir: PathBuf,
    json: Option<PathBuf>,
    list: bool,
    verbose: bool,
) -> Result<i32, String> {
    use crate::gate;
    let gf = gate::load(file)?;
    if list {
        for (name, p) in &gf.profile {
            println!("profile {name}: {} — {}", p.gates.join(", "), p.description);
        }
        for g in &gf.gate {
            println!(
                "{:28} phase {:>2}  {:?}  {}",
                g.id,
                g.phase.map_or("-".into(), |p| p.to_string()),
                g.kind,
                g.title
            );
        }
        return Ok(0);
    }
    let repo = std::env::current_dir().map_err(|e| e.to_string())?;
    let o = gate::RunOpts { repo, out_dir: out_dir.clone(), strict, only, verbose };
    let r = gate::run(file, &gf, profile, &o)?;
    let path = json.unwrap_or_else(|| out_dir.join(format!("gate-{profile}.json")));
    std::fs::write(&path, serde_json::to_string_pretty(&r).map_err(|e| e.to_string())? + "\n")
        .map_err(|e| format!("{}: {e}", path.display()))?;
    println!("{:28} {:8} {:>8}  reason", "gate", "status", "time");
    for g in &r.gates {
        println!("{:28} {:8} {:>7.1}s  {}", g.id, gate::status_str(g.status), g.duration_s, g.reason);
    }
    println!("summary {:?} ok={} → {}", r.summary, r.ok, path.display());
    Ok(if r.ok { 0 } else { 1 })
}

fn cmd_freeze(dir: &std::path::Path, force: bool) -> Result<i32, String> {
    let path = dir.join(dataset::MANIFEST_NAME);
    if path.exists() && !force {
        return Err(format!("{} exists; a frozen split is not re-frozen without --force", path.display()));
    }
    let m = dataset::manifest(dir)?;
    std::fs::write(&path, &m).map_err(|e| format!("{}: {e}", path.display()))?;
    eprintln!("{} files → {}", m.lines().count(), path.display());
    Ok(0)
}

fn cmd_verify(dir: &std::path::Path) -> Result<i32, String> {
    let r = dataset::verify_manifest(dir)?;
    println!("{}", serde_json::to_string_pretty(&r).map_err(|e| e.to_string())?);
    if r.passed() {
        eprintln!("{}: {} files match {}", dir.display(), r.ok.len(), dataset::MANIFEST_NAME);
        Ok(0)
    } else {
        eprintln!(
            "{}: manifest mismatch (changed {:?}, missing {:?}, extra {:?})",
            dir.display(),
            r.changed,
            r.missing,
            r.extra
        );
        Ok(1)
    }
}

fn fail(msg: String) -> i32 {
    eprintln!("nano-bench: {msg}");
    2
}

fn sample_command(cmd: &[String], interval_ms: u64, out: Option<PathBuf>) -> Result<i32, String> {
    let mut child =
        std::process::Command::new(&cmd[0]).args(&cmd[1..]).spawn().map_err(|e| format!("{}: {e}", cmd[0]))?;
    let h = crate::sampler::start(child.id(), Duration::from_millis(interval_ms.max(1)));
    let status = child.wait().map_err(|e| e.to_string())?;
    let mut rep = h.stop();
    rep.downsample(600);
    let json = serde_json::to_string_pretty(&rep).map_err(|e| e.to_string())?;
    match out {
        Some(p) => std::fs::write(&p, json + "\n").map_err(|e| format!("{}: {e}", p.display()))?,
        None => println!("{json}"),
    }
    eprintln!(
        "peak RSS {:.1} MiB (VmHWM sum {:.1}), avg {:.1} MiB, CPU {:.2} s over {:.2} s, exit {status}",
        rep.peak_rss_mib, rep.vm_hwm_sum_mib, rep.avg_rss_mib, rep.cpu_s, rep.wall_s
    );
    Ok(status.code().unwrap_or(1))
}

/// Human summary of a result file.
pub fn show(r: &BenchResult) -> String {
    let mut s = format!(
        "{} / {}  status {:?}  noisy {}  created {}\n",
        r.suite.as_str(),
        r.name,
        r.status,
        r.noisy,
        r.created_utc
    );
    if let Some(m) = &r.model {
        s.push_str(&format!("model {} ({}), sha256 {}\n", m.id, m.file, m.sha256.as_deref().unwrap_or("n/a")));
    }
    s.push_str(&format!(
        "profile {:?} emulated {} cpuset {:?} mem {:?} MiB threads {:?} ctx {:?}\n",
        r.profile.id, r.profile.emulated, r.profile.cpuset, r.profile.mem_limit_mib, r.profile.threads, r.profile.ctx
    ));
    s.push_str(&format!(
        "loadavg before {:?} after {:?}\n",
        r.noise.before.loadavg,
        r.noise.after.as_ref().map(|a| a.loadavg)
    ));
    for reason in &r.noisy_reasons {
        s.push_str(&format!("  noisy: {reason}\n"));
    }
    s.push_str(&format!("{:<34} {:>5} {:>12} {:>10} {:>7}\n", "metric", "n", "median", "IQR", "CV%"));
    for (k, m) in &r.metrics {
        s.push_str(&format!(
            "{:<34} {:>5} {:>12.3} {:>10.3} {:>7.2}{}\n",
            format!("{k} [{}]", m.unit),
            m.summary.n,
            m.summary.median,
            m.summary.iqr,
            m.summary.cv * 100.0,
            if m.noisy { "  NOISY" } else { "" }
        ));
    }
    if let Some(q) = &r.quality {
        s.push_str(&quality::render_summary(q));
    }
    if let Some(e) = &r.error {
        s.push_str(&format!("error: {e}\n"));
    }
    s
}
