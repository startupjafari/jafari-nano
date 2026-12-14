//! Regression gates (Phase 10, BENCHMARK_PLAN §9): a versioned list of checks in
//! `datasets/gates.toml`, grouped into profiles (`ci`: deterministic, no models; `nightly`:
//! adds model-backed checks against a stored baseline).
//!
//! A gate is one of
//! - `command`: run a program (usually another phase's eval binary via `cargo run -p …`)
//!   that writes a JSON report to `{out}`, then compare JSON-pointer metrics with thresholds;
//! - `exit`: run a program, pass on exit status 0 (e.g. a `cargo test` of a calibration);
//! - `builtin`: a check implemented here (`dataset_integrity`, `test_manifest`,
//!   `quality_baseline`).
//!
//! A gate whose `requires` paths do not exist yet (a crate or dataset of an unfinished
//! phase) is **pending**; one whose `resources` (model files, embedders outside the repo)
//! are missing is **skipped**. Neither is ever reported as a pass; `--strict` turns both
//! into failures. The process exits 1 when any gate fails or errors.

use crate::dataset;
use crate::stats::newcombe_diff;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

pub const SCHEMA: &str = "jafari-nano.gate.v1";
pub const BASELINE_SCHEMA: &str = "jafari-nano.quality-baseline.v1";

// ------------------------------------------------------------------ gates.toml

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GateFile {
    pub schema: String,
    pub version: u32,
    /// loadavg(1m) at or above which `noise_sensitive` checks (latency) are not evaluated:
    /// a failing one makes the gate `skipped` (noisy host), never a pass.
    #[serde(default = "default_quiet_load")]
    pub quiet_load: f64,
    #[serde(default)]
    pub profile: BTreeMap<String, Profile>,
    #[serde(default)]
    pub gate: Vec<GateDef>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    #[serde(default)]
    pub description: String,
    pub gates: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GateKind {
    Command,
    Exit,
    Builtin,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GateDef {
    pub id: String,
    pub title: String,
    #[serde(default)]
    pub phase: Option<u32>,
    pub kind: GateKind,
    /// argv; `{out}` = this gate's JSON output path, `{repo}` = repository root, `{home}` = $HOME.
    #[serde(default)]
    pub command: Vec<String>,
    #[serde(default)]
    pub builtin: Option<String>,
    /// Repository paths that must exist (else: pending — the phase is not delivered yet).
    #[serde(default)]
    pub requires: Vec<String>,
    /// Paths outside the repository (`~` allowed) that must exist (else: skipped).
    #[serde(default)]
    pub resources: Vec<String>,
    /// The command's exit status does not decide the gate (the checks do).
    #[serde(default)]
    pub allow_nonzero_exit: bool,
    #[serde(default = "default_timeout")]
    pub timeout_s: u64,
    #[serde(default, rename = "check")]
    pub checks: Vec<CheckDef>,
    /// Parameters of a builtin.
    #[serde(default)]
    pub params: toml::Table,
    #[serde(default)]
    pub note: Option<String>,
}

fn default_timeout() -> u64 {
    1800
}

fn default_quiet_load() -> f64 {
    2.0
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CheckDef {
    /// JSON pointer into the gate's report (`/splits/test/accuracy_answered`; `~1` = `/`).
    pub metric: String,
    /// `>=`, `<=`, `>`, `<`, `==`, `!=`.
    pub op: String,
    pub value: f64,
    /// Where the threshold comes from (phase document, measured value).
    #[serde(default)]
    pub source: Option<String>,
    /// Timing check: on a loaded host (loadavg ≥ `quiet_load`) a failure is inconclusive.
    #[serde(default)]
    pub noise_sensitive: bool,
}

pub fn load(path: &Path) -> Result<GateFile, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let f: GateFile = toml::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    if f.schema != "jafari-nano.gates.v1" {
        return Err(format!("{}: unsupported schema `{}`", path.display(), f.schema));
    }
    let mut ids = std::collections::BTreeSet::new();
    for g in &f.gate {
        if !ids.insert(g.id.as_str()) {
            return Err(format!("duplicate gate id `{}`", g.id));
        }
        match g.kind {
            GateKind::Command | GateKind::Exit if g.command.is_empty() => {
                return Err(format!("gate `{}`: kind {:?} needs `command`", g.id, g.kind));
            }
            GateKind::Builtin if g.builtin.is_none() => return Err(format!("gate `{}`: needs `builtin`", g.id)),
            _ => {}
        }
        if g.kind == GateKind::Command && g.checks.is_empty() {
            return Err(format!("gate `{}`: a command gate needs at least one [[gate.check]]", g.id));
        }
        for c in &g.checks {
            if !matches!(c.op.as_str(), ">=" | "<=" | ">" | "<" | "==" | "!=") {
                return Err(format!("gate `{}`: unknown op `{}`", g.id, c.op));
            }
        }
    }
    for (name, p) in &f.profile {
        for id in &p.gates {
            if !ids.contains(id.as_str()) {
                return Err(format!("profile `{name}` names unknown gate `{id}`"));
            }
        }
    }
    Ok(f)
}

// ------------------------------------------------------------------ report

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GateStatus {
    Pass,
    Fail,
    /// The checked component does not exist yet.
    Pending,
    /// A resource outside the repository (model, embedder) is missing.
    Skipped,
    /// The gate could not be evaluated (command crashed, report unreadable).
    Error,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckOutcome {
    pub metric: String,
    pub op: String,
    pub threshold: f64,
    pub value: Option<f64>,
    pub pass: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// Failed on a noisy host and was not evaluated.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub noisy: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateOutcome {
    pub id: String,
    pub title: String,
    pub phase: Option<u32>,
    pub status: GateStatus,
    pub reason: String,
    pub duration_s: f64,
    pub checks: Vec<CheckOutcome>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub log: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateReport {
    pub schema: String,
    pub gates_file: String,
    pub gates_version: u32,
    pub profile: String,
    pub created_utc: String,
    pub git_sha: Option<String>,
    pub strict: bool,
    pub loadavg_before: [f64; 3],
    pub loadavg_after: [f64; 3],
    pub summary: BTreeMap<String, usize>,
    /// False when a gate failed or errored (or, with `strict`, was pending/skipped).
    pub ok: bool,
    pub gates: Vec<GateOutcome>,
}

// ------------------------------------------------------------------ running

#[derive(Debug, Clone)]
pub struct RunOpts {
    pub repo: PathBuf,
    pub out_dir: PathBuf,
    pub strict: bool,
    /// Only these gate ids (empty: the whole profile).
    pub only: Vec<String>,
    pub verbose: bool,
}

pub fn run(file: &Path, gf: &GateFile, profile: &str, o: &RunOpts) -> Result<GateReport, String> {
    let p = gf
        .profile
        .get(profile)
        .ok_or_else(|| format!("unknown profile `{profile}` (have: {:?})", gf.profile.keys().collect::<Vec<_>>()))?;
    std::fs::create_dir_all(&o.out_dir).map_err(|e| format!("{}: {e}", o.out_dir.display()))?;
    let load0 = crate::procfs::loadavg().unwrap_or([f64::NAN; 3]);
    let mut outcomes = Vec::new();
    for id in &p.gates {
        if !o.only.is_empty() && !o.only.contains(id) {
            continue;
        }
        let Some(g) = gf.gate.iter().find(|g| &g.id == id) else { continue };
        eprintln!("[gate] {} …", g.id);
        let out = run_gate(g, o, gf.quiet_load);
        eprintln!("[gate] {} → {:?} ({:.1} s) {}", g.id, out.status, out.duration_s, out.reason);
        outcomes.push(out);
    }
    let mut summary: BTreeMap<String, usize> = BTreeMap::new();
    for s in ["pass", "fail", "pending", "skipped", "error"] {
        summary.insert(s.into(), 0);
    }
    for g in &outcomes {
        *summary.entry(status_str(g.status).into()).or_default() += 1;
    }
    let ok = outcomes.iter().all(|g| match g.status {
        GateStatus::Pass => true,
        GateStatus::Pending | GateStatus::Skipped => !o.strict,
        GateStatus::Fail | GateStatus::Error => false,
    });
    Ok(GateReport {
        schema: SCHEMA.into(),
        gates_file: file.display().to_string(),
        gates_version: gf.version,
        profile: profile.into(),
        created_utc: crate::env::utc_now(),
        git_sha: crate::env::EngineInfo::capture().git_sha,
        strict: o.strict,
        loadavg_before: load0,
        loadavg_after: crate::procfs::loadavg().unwrap_or([f64::NAN; 3]),
        summary,
        ok,
        gates: outcomes,
    })
}

pub fn status_str(s: GateStatus) -> &'static str {
    match s {
        GateStatus::Pass => "pass",
        GateStatus::Fail => "fail",
        GateStatus::Pending => "pending",
        GateStatus::Skipped => "skipped",
        GateStatus::Error => "error",
    }
}

fn expand_home(p: &str) -> PathBuf {
    match (p.strip_prefix("~/"), std::env::var_os("HOME")) {
        (Some(rest), Some(h)) => PathBuf::from(h).join(rest),
        _ => PathBuf::from(p),
    }
}

fn outcome(g: &GateDef, status: GateStatus, reason: impl Into<String>, t0: Instant) -> GateOutcome {
    GateOutcome {
        id: g.id.clone(),
        title: g.title.clone(),
        phase: g.phase,
        status,
        reason: reason.into(),
        duration_s: t0.elapsed().as_secs_f64(),
        checks: Vec::new(),
        exit_code: None,
        output: None,
        log: None,
    }
}

fn run_gate(g: &GateDef, o: &RunOpts, quiet_load: f64) -> GateOutcome {
    let t0 = Instant::now();
    let missing: Vec<&String> = g.requires.iter().filter(|r| !o.repo.join(r).exists()).collect();
    if !missing.is_empty() {
        return outcome(g, GateStatus::Pending, format!("not delivered yet: missing {missing:?}"), t0);
    }
    let absent: Vec<&String> = g.resources.iter().filter(|r| !expand_home(r).exists()).collect();
    if !absent.is_empty() {
        return outcome(g, GateStatus::Skipped, format!("resource missing: {absent:?}"), t0);
    }
    let out_path = o.out_dir.join(format!("{}.json", g.id));
    let log_path = o.out_dir.join(format!("{}.log", g.id));
    let _ = std::fs::remove_file(&out_path);
    let mut res = match g.kind {
        GateKind::Builtin => run_builtin(g, o, &out_path),
        GateKind::Command | GateKind::Exit => run_command(g, o, &out_path, &log_path).map(|mut r| {
            r.log = Some(log_path.display().to_string());
            r
        }),
    }
    .unwrap_or_else(|e| outcome(g, GateStatus::Error, e, t0));
    // Noise-sensitive checks are re-judged with the load seen at the end of the gate.
    let load = crate::procfs::loadavg().map_or(f64::NAN, |l| l[0]);
    if (load.is_nan() || load >= quiet_load) && res.checks.iter().any(|c| !c.pass) {
        downgrade_noisy(&mut res, g, load, quiet_load);
    }
    res.duration_s = t0.elapsed().as_secs_f64();
    res
}

/// On a noisy host, failing noise-sensitive checks are inconclusive: if nothing else failed
/// the gate becomes `skipped` instead of `fail`.
fn downgrade_noisy(r: &mut GateOutcome, g: &GateDef, load: f64, quiet_load: f64) {
    if r.status != GateStatus::Fail {
        return;
    }
    let mut hard = Vec::new();
    let mut soft = Vec::new();
    for c in r.checks.iter_mut().filter(|c| !c.pass) {
        let sensitive = g.checks.iter().any(|d| d.metric == c.metric && d.noise_sensitive);
        if sensitive {
            c.noisy = true;
            soft.push(format!("{} = {}", c.metric, c.value.map_or("n/a".into(), |v| v.to_string())));
        } else {
            hard.push(c.metric.clone());
        }
    }
    if hard.is_empty() && !soft.is_empty() && r.exit_code.is_none_or(|c| c == 0 || g.allow_nonzero_exit) {
        r.status = GateStatus::Skipped;
        r.reason = format!(
            "noisy host (loadavg {load:.2} ≥ {quiet_load}): timing checks not evaluated ({}); all other checks passed",
            soft.join("; ")
        );
    } else if !soft.is_empty() {
        r.reason.push_str(&format!(" [noisy host, loadavg {load:.2}: timing results inconclusive]"));
    }
}

fn substitute(arg: &str, out: &Path, repo: &Path) -> String {
    let home = std::env::var("HOME").unwrap_or_default();
    arg.replace("{out}", &out.display().to_string())
        .replace("{repo}", &repo.display().to_string())
        .replace("{home}", &home)
}

/// Run a child with a wall-clock timeout; stdout+stderr go to `log`.
fn spawn_logged(argv: &[String], cwd: &Path, log: &Path, timeout: Duration) -> Result<(Option<i32>, bool), String> {
    let logf = std::fs::File::create(log).map_err(|e| format!("{}: {e}", log.display()))?;
    let errf = logf.try_clone().map_err(|e| e.to_string())?;
    let mut child = Command::new(&argv[0])
        .args(&argv[1..])
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::from(logf))
        .stderr(Stdio::from(errf))
        .spawn()
        .map_err(|e| format!("spawn `{}`: {e}", argv[0]))?;
    let t0 = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(s)) => return Ok((s.code(), false)),
            Ok(None) if t0.elapsed() > timeout => {
                let _ = child.kill();
                let _ = child.wait();
                return Ok((None, true));
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(50)),
            Err(e) => return Err(format!("wait: {e}")),
        }
    }
}

fn log_tail(log: &Path, n: usize) -> String {
    let mut s = String::new();
    if let Ok(mut f) = std::fs::File::open(log) {
        let _ = f.read_to_string(&mut s);
    }
    let lines: Vec<&str> = s.lines().filter(|l| !l.trim().is_empty()).collect();
    lines[lines.len().saturating_sub(n)..].join(" | ")
}

fn run_command(g: &GateDef, o: &RunOpts, out: &Path, log: &Path) -> Result<GateOutcome, String> {
    let t0 = Instant::now();
    let argv: Vec<String> = g.command.iter().map(|a| substitute(a, out, &o.repo)).collect();
    if o.verbose {
        eprintln!("[gate] {}: {}", g.id, argv.join(" "));
    }
    let (code, timed_out) = spawn_logged(&argv, &o.repo, log, Duration::from_secs(g.timeout_s))?;
    let mut r = outcome(g, GateStatus::Error, "", t0);
    r.exit_code = code;
    if timed_out {
        r.reason = format!("timeout after {} s", g.timeout_s);
        return Ok(r);
    }
    if g.kind == GateKind::Exit {
        r.status = if code == Some(0) { GateStatus::Pass } else { GateStatus::Fail };
        r.reason = match code {
            Some(0) => "exit 0".into(),
            c => format!("exit {c:?}: {}", log_tail(log, 3)),
        };
        return Ok(r);
    }
    let report: Value = match std::fs::read_to_string(out).ok().and_then(|t| serde_json::from_str(&t).ok()) {
        Some(v) => v,
        None => {
            r.reason = format!("no JSON report at {} (exit {code:?}): {}", out.display(), log_tail(log, 3));
            return Ok(r);
        }
    };
    r.output = Some(out.display().to_string());
    if code != Some(0) && !g.allow_nonzero_exit {
        r.status = GateStatus::Fail;
        r.reason = format!("exit {code:?}");
    }
    apply_checks(&mut r, &g.checks, &report);
    Ok(r)
}

/// Numeric view of a JSON value: numbers, booleans (1/0), arrays/objects (length),
/// numeric strings.
pub fn metric_value(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::Bool(b) => Some(f64::from(u8::from(*b))),
        Value::Array(a) => Some(a.len() as f64),
        Value::Object(m) => Some(m.len() as f64),
        Value::String(s) => s.trim().parse().ok(),
        Value::Null => None,
    }
}

pub fn compare(value: f64, op: &str, threshold: f64) -> bool {
    match op {
        ">=" => value >= threshold,
        "<=" => value <= threshold,
        ">" => value > threshold,
        "<" => value < threshold,
        "==" => (value - threshold).abs() <= 1e-12,
        "!=" => (value - threshold).abs() > 1e-12,
        _ => false,
    }
}

/// Evaluate the checks; a missing metric is an error, any failing check a failure.
fn apply_checks(r: &mut GateOutcome, checks: &[CheckDef], report: &Value) {
    let mut failed = Vec::new();
    let mut missing = Vec::new();
    for c in checks {
        let value = report.pointer(&c.metric).and_then(metric_value);
        let pass = value.is_some_and(|v| compare(v, &c.op, c.value));
        match value {
            None => missing.push(c.metric.clone()),
            Some(v) if !pass => failed.push(format!("{} = {v} (need {} {})", c.metric, c.op, c.value)),
            _ => {}
        }
        r.checks.push(CheckOutcome {
            metric: c.metric.clone(),
            op: c.op.clone(),
            threshold: c.value,
            value,
            pass,
            source: c.source.clone(),
            noisy: false,
        });
    }
    if !missing.is_empty() {
        r.status = GateStatus::Error;
        r.reason = format!("metric missing from report: {missing:?}");
    } else if !failed.is_empty() {
        r.status = GateStatus::Fail;
        r.reason = failed.join("; ");
    } else if r.status != GateStatus::Fail {
        r.status = GateStatus::Pass;
        r.reason = format!("{} checks passed", checks.len());
    }
}

// ------------------------------------------------------------------ builtins

fn param_str(g: &GateDef, key: &str) -> Option<String> {
    g.params.get(key).and_then(|v| v.as_str()).map(str::to_string)
}

fn param_list(g: &GateDef, key: &str) -> Vec<String> {
    g.params
        .get(key)
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect())
        .unwrap_or_default()
}

fn param_f64(g: &GateDef, key: &str, default: f64) -> f64 {
    g.params.get(key).and_then(|v| v.as_float().or_else(|| v.as_integer().map(|i| i as f64))).unwrap_or(default)
}

fn write_json(path: &Path, v: &Value) -> Result<(), String> {
    std::fs::write(path, serde_json::to_string_pretty(v).map_err(|e| e.to_string())? + "\n")
        .map_err(|e| format!("{}: {e}", path.display()))
}

fn run_builtin(g: &GateDef, o: &RunOpts, out: &Path) -> Result<GateOutcome, String> {
    let t0 = Instant::now();
    let report = match g.builtin.as_deref() {
        Some("dataset_integrity") => builtin_dataset_integrity(g, o)?,
        Some("test_manifest") => builtin_test_manifest(g, o)?,
        Some("quality_baseline") => builtin_quality_baseline(g, o, out)?,
        other => return Err(format!("unknown builtin {other:?}")),
    };
    write_json(out, &report)?;
    let mut r = outcome(g, GateStatus::Error, "", t0);
    r.output = Some(out.display().to_string());
    apply_checks(&mut r, &g.checks, &report);
    if g.checks.is_empty() {
        r.status = GateStatus::Error;
        r.reason = "builtin gate without checks".into();
    }
    Ok(r)
}

/// Validate every dataset path (format, ids, check parameters, expected-answer self-check)
/// and count classes/splits of the quality suite.
fn builtin_dataset_integrity(g: &GateDef, o: &RunOpts) -> Result<Value, String> {
    let mut per_path = serde_json::Map::new();
    let (mut errors, mut warnings, mut n_tasks) = (0usize, 0usize, 0usize);
    let mut min_class: Option<(String, usize)> = None;
    let mut classes = 0usize;
    for p in param_list(g, "paths") {
        let ds = dataset::load(&[o.repo.join(&p)])?;
        let v = dataset::validate(&ds);
        errors += v.errors.len();
        warnings += v.warnings.len();
        n_tasks += v.n_tasks;
        per_path.insert(
            p.clone(),
            serde_json::json!({"n_tasks": v.n_tasks, "errors": v.errors.iter().take(20).collect::<Vec<_>>(),
                "n_errors": v.errors.len(), "n_warnings": v.warnings.len(), "sha256": ds.sha256}),
        );
        if param_str(g, "classes_of").as_deref() == Some(p.as_str()) {
            let mut counts: BTreeMap<String, usize> = BTreeMap::new();
            for t in &ds.tasks {
                *counts.entry(t.class.as_str().to_string()).or_default() += 1;
            }
            classes = counts.len();
            min_class = counts.into_iter().min_by_key(|(_, n)| *n);
        }
    }
    Ok(serde_json::json!({
        "n_tasks": n_tasks, "errors": errors, "warnings": warnings, "paths": per_path,
        "quality_classes": classes,
        "min_class_tasks": min_class.as_ref().map(|(_, n)| *n),
        "min_class": min_class.map(|(c, _)| c),
    }))
}

fn builtin_test_manifest(g: &GateDef, o: &RunOpts) -> Result<Value, String> {
    let dir = o.repo.join(param_str(g, "dir").ok_or("param `dir` missing")?);
    let r = dataset::verify_manifest(&dir)?;
    Ok(serde_json::json!({
        "passed": r.passed(), "ok": r.ok.len(), "changed": r.changed, "missing": r.missing, "extra": r.extra,
    }))
}

// ------------------------------------------------------------------ quality baseline

/// Stored model-backed baseline: per-task verdicts of one B-0 configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QualityBaseline {
    pub schema: String,
    pub created_utc: String,
    /// Result file the baseline was made from.
    pub source: String,
    pub model: Option<String>,
    pub profile: Option<String>,
    pub dataset_sha256: String,
    pub tasks: Vec<BaselineTask>,
    pub cpu_s_per_correct: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BaselineTask {
    pub id: String,
    pub class: String,
    pub pass: bool,
}

/// Make a baseline from a quality result (after `rescore`, so the current checker applies).
pub fn baseline_from_result(path: &Path) -> Result<QualityBaseline, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let r: crate::schema::BenchResult = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let q = r.quality.as_ref().ok_or("result has no quality section")?;
    Ok(QualityBaseline {
        schema: BASELINE_SCHEMA.into(),
        created_utc: crate::env::utc_now(),
        source: path.display().to_string(),
        model: r.model.as_ref().map(|m| m.file.clone()),
        profile: r.profile.id.clone(),
        dataset_sha256: q.dataset.sha256.clone(),
        tasks: q
            .tasks
            .iter()
            .map(|t| BaselineTask { id: t.id.clone(), class: t.class.clone(), pass: t.pass })
            .collect(),
        cpu_s_per_correct: q.cost.cpu_s_per_correct,
    })
}

/// Compare per-class pass counts of a candidate with the baseline. A class (or the total)
/// regresses only when the 95 % Newcombe interval of the difference lies entirely below
/// zero **and** the point drop exceeds `min_effect` (BENCHMARK_PLAN §5 noise bands).
pub fn compare_with_baseline(
    base: &QualityBaseline,
    cand: &BTreeMap<String, bool>,
    min_effect: f64,
) -> (Value, Vec<String>) {
    let mut per: BTreeMap<String, (u64, u64, u64, u64)> = BTreeMap::new();
    let mut tot = (0, 0, 0, 0);
    for t in &base.tasks {
        let Some(&c) = cand.get(&t.id) else { continue };
        let e = per.entry(t.class.clone()).or_default();
        e.0 += u64::from(t.pass);
        e.1 += 1;
        e.2 += u64::from(c);
        e.3 += 1;
        tot.0 += u64::from(t.pass);
        tot.1 += 1;
        tot.2 += u64::from(c);
        tot.3 += 1;
    }
    let mut regressions = Vec::new();
    let mut classes = serde_json::Map::new();
    let mut judge = |name: &str, (kb, nb, kc, nc): (u64, u64, u64, u64)| -> Value {
        let (ab, ac) = (kb as f64 / nb.max(1) as f64, kc as f64 / nc.max(1) as f64);
        let (lo, hi) = newcombe_diff(kb, nb, kc, nc, 1.96);
        let regressed = hi < 0.0 && ab - ac > min_effect;
        if regressed {
            regressions.push(format!("{name}: {ab:.3} → {ac:.3} (Δ CI [{lo:.3}, {hi:.3}])"));
        }
        serde_json::json!({"baseline": ab, "candidate": ac, "n": nc, "diff": ac - ab, "diff_ci95": [lo, hi],
            "regressed": regressed})
    };
    for (c, v) in &per {
        classes.insert(c.clone(), judge(c, *v));
    }
    let total = judge("total", tot);
    let missing = base.tasks.iter().filter(|t| !cand.contains_key(&t.id)).count();
    (serde_json::json!({"total": total, "classes": classes, "missing_tasks": missing}), regressions)
}

/// Run the quality runner (this binary) on the baseline's task ids, then compare.
fn builtin_quality_baseline(g: &GateDef, o: &RunOpts, out: &Path) -> Result<Value, String> {
    let bpath = o.repo.join(param_str(g, "baseline").ok_or("param `baseline` missing")?);
    let base: QualityBaseline =
        serde_json::from_str(&std::fs::read_to_string(&bpath).map_err(|e| format!("{}: {e}", bpath.display()))?)
            .map_err(|e| format!("{}: {e}", bpath.display()))?;
    let model = param_str(g, "model").or_else(|| base.model.clone()).ok_or("no model for the baseline run")?;
    let profile = param_str(g, "profile").or_else(|| base.profile.clone()).unwrap_or_else(|| "B".into());
    let ids_path = o.out_dir.join(format!("{}.ids.txt", g.id));
    std::fs::write(&ids_path, base.tasks.iter().map(|t| t.id.as_str()).collect::<Vec<_>>().join("\n"))
        .map_err(|e| e.to_string())?;
    let result_path = o.out_dir.join(format!("{}.quality.json", g.id));
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let mut argv = vec![
        exe.display().to_string(),
        "quality".into(),
        "--profile".into(),
        profile,
        "--model".into(),
        model,
        "--split".into(),
        "dev".into(),
        "--split".into(),
        "test".into(),
        "--ids-file".into(),
        ids_path.display().to_string(),
        "--out".into(),
        result_path.display().to_string(),
        "--no-hash".into(),
    ];
    argv.extend(param_list(g, "extra_args"));
    let log = out.with_extension("quality.log");
    let (code, timed_out) = spawn_logged(&argv, &o.repo, &log, Duration::from_secs(g.timeout_s))?;
    if timed_out {
        return Err(format!("quality run timed out after {} s", g.timeout_s));
    }
    let text = std::fs::read_to_string(&result_path)
        .map_err(|e| format!("quality run produced no result (exit {code:?}): {e}; {}", log_tail(&log, 3)))?;
    let r: crate::schema::BenchResult = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    let q = r.quality.as_ref().ok_or("quality result without quality section")?;
    let cand: BTreeMap<String, bool> = q.tasks.iter().map(|t| (t.id.clone(), t.pass)).collect();
    let min_effect = param_f64(g, "min_effect", 0.03);
    let (mut cmp, regressions) = compare_with_baseline(&base, &cand, min_effect);
    let cpu_ratio = match (q.cost.cpu_s_per_correct, base.cpu_s_per_correct) {
        (Some(c), Some(b)) if b > 0.0 => Some(c / b),
        _ => None,
    };
    cmp["regressions"] = serde_json::json!(regressions.len());
    cmp["regression_list"] = serde_json::json!(regressions);
    cmp["cpu_s_per_correct_ratio"] = serde_json::json!(cpu_ratio);
    cmp["noisy_host"] = serde_json::json!(r.noise.noisy_host);
    cmp["result"] = serde_json::json!(result_path.display().to_string());
    Ok(cmp)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gate_toml() -> &'static str {
        r#"
schema = "jafari-nano.gates.v1"
version = 1
[profile.ci]
gates = ["ok", "bad", "later", "nomodel", "exit0"]
[[gate]]
id = "ok"
title = "passes"
kind = "command"
command = ["sh", "-c", "echo '{\"a\": {\"b/c\": 0.97}, \"errs\": []}' > '{out}'"]
[[gate.check]]
metric = "/a/b~1c"
op = ">="
value = 0.95
[[gate.check]]
metric = "/errs"
op = "=="
value = 0
[[gate]]
id = "bad"
title = "fails"
kind = "command"
command = ["sh", "-c", "echo '{\"x\": 0.5}' > '{out}'; exit 1"]
allow_nonzero_exit = true
[[gate.check]]
metric = "/x"
op = ">="
value = 0.9
[[gate]]
id = "later"
title = "pending"
kind = "exit"
command = ["true"]
requires = ["crates/does-not-exist"]
[[gate]]
id = "nomodel"
title = "skipped"
kind = "exit"
command = ["true"]
resources = ["/nonexistent/model.gguf"]
[[gate]]
id = "exit0"
title = "exit status"
kind = "exit"
command = ["true"]
"#
    }

    #[test]
    fn statuses_and_strictness() {
        let d = tempfile::tempdir().unwrap();
        let f = d.path().join("gates.toml");
        std::fs::write(&f, gate_toml()).unwrap();
        let gf = load(&f).unwrap();
        let o = RunOpts {
            repo: d.path().to_path_buf(),
            out_dir: d.path().join("out"),
            strict: false,
            only: vec![],
            verbose: false,
        };
        let r = run(&f, &gf, "ci", &o).unwrap();
        let st: Vec<GateStatus> = r.gates.iter().map(|g| g.status).collect();
        assert_eq!(
            st,
            [GateStatus::Pass, GateStatus::Fail, GateStatus::Pending, GateStatus::Skipped, GateStatus::Pass]
        );
        assert!(!r.ok);
        assert_eq!(r.gates[0].checks[0].value, Some(0.97));
        let only = RunOpts { only: vec!["ok".into(), "later".into()], ..o };
        assert!(run(&f, &gf, "ci", &only).unwrap().ok);
        let strict = RunOpts { strict: true, ..only };
        assert!(!run(&f, &gf, "ci", &strict).unwrap().ok, "pending must not pass under --strict");
    }

    #[test]
    fn timing_checks_on_a_noisy_host_are_inconclusive() {
        let d = tempfile::tempdir().unwrap();
        let f = d.path().join("gates.toml");
        let body = |quiet: &str| {
            format!(
                "schema = \"jafari-nano.gates.v1\"\nversion = 1\nquiet_load = {quiet}\n[profile.ci]\ngates = [\"lat\"]\n\
                 [[gate]]\nid = \"lat\"\ntitle = \"t\"\nkind = \"command\"\n\
                 command = [\"sh\", \"-c\", \"echo '{{\\\"acc\\\": 1.0, \\\"p99\\\": 5.0}}' > '{{out}}'\"]\n\
                 [[gate.check]]\nmetric = \"/acc\"\nop = \">=\"\nvalue = 0.9\n\
                 [[gate.check]]\nmetric = \"/p99\"\nop = \"<\"\nvalue = 1.0\nnoise_sensitive = true\n"
            )
        };
        let o = RunOpts {
            repo: d.path().to_path_buf(),
            out_dir: d.path().join("out"),
            strict: false,
            only: vec![],
            verbose: false,
        };
        // quiet_load 0: every host is "noisy" → skipped, not fail, not pass.
        std::fs::write(&f, body("0.0")).unwrap();
        let r = run(&f, &load(&f).unwrap(), "ci", &o).unwrap();
        assert_eq!(r.gates[0].status, GateStatus::Skipped, "{:?}", r.gates[0]);
        assert!(r.gates[0].checks[1].noisy);
        // Huge quiet_load: the host counts as quiet → the timing failure is a failure.
        // Without /proc/loadavg (non-Linux) the load is unknown and the host stays noisy.
        std::fs::write(&f, body("1e9")).unwrap();
        let r = run(&f, &load(&f).unwrap(), "ci", &o).unwrap();
        let quiet = if cfg!(target_os = "linux") { GateStatus::Fail } else { GateStatus::Skipped };
        assert_eq!(r.gates[0].status, quiet);
    }

    #[test]
    fn missing_metric_is_an_error_not_a_pass() {
        let mut r = GateOutcome {
            id: "g".into(),
            title: "t".into(),
            phase: None,
            status: GateStatus::Error,
            reason: String::new(),
            duration_s: 0.0,
            checks: vec![],
            exit_code: Some(0),
            output: None,
            log: None,
        };
        let c = CheckDef { metric: "/nope".into(), op: ">=".into(), value: 1.0, source: None, noise_sensitive: false };
        apply_checks(&mut r, &[c], &serde_json::json!({"x": 1}));
        assert_eq!(r.status, GateStatus::Error);
    }

    #[test]
    fn rejects_bad_files() {
        let d = tempfile::tempdir().unwrap();
        let f = d.path().join("g.toml");
        std::fs::write(&f, "schema = \"jafari-nano.gates.v1\"\nversion = 1\n[profile.ci]\ngates = [\"x\"]\n").unwrap();
        assert!(load(&f).unwrap_err().contains("unknown gate"));
        let bad_op = "schema = \"jafari-nano.gates.v1\"\nversion = 1\n[[gate]]\nid = \"a\"\ntitle = \"a\"\nkind = \"command\"\ncommand = [\"true\"]\n[[gate.check]]\nmetric = \"/a\"\nop = \"~\"\nvalue = 1\n";
        std::fs::write(&f, bad_op).unwrap();
        assert!(load(&f).unwrap_err().contains("unknown op"));
    }

    #[test]
    fn baseline_noise_band() {
        let base = QualityBaseline {
            schema: BASELINE_SCHEMA.into(),
            created_utc: String::new(),
            source: String::new(),
            model: None,
            profile: None,
            dataset_sha256: String::new(),
            tasks: (0..200)
                .map(|i| BaselineTask { id: format!("t{i}"), class: "arith".into(), pass: i % 10 < 8 })
                .collect(),
            cpu_s_per_correct: None,
        };
        // Same verdicts: no regression.
        let same: BTreeMap<String, bool> = base.tasks.iter().map(|t| (t.id.clone(), t.pass)).collect();
        assert!(compare_with_baseline(&base, &same, 0.03).1.is_empty());
        // One flipped task: inside the noise band.
        let mut one = same.clone();
        one.insert("t0".into(), false);
        assert!(compare_with_baseline(&base, &one, 0.03).1.is_empty());
        // 80 % → 50 %: a regression.
        let worse: BTreeMap<String, bool> =
            base.tasks.iter().enumerate().map(|(i, t)| (t.id.clone(), i % 10 < 5)).collect();
        let (_, reg) = compare_with_baseline(&base, &worse, 0.03);
        assert_eq!(reg.len(), 2, "{reg:?}"); // class + total
    }
}
