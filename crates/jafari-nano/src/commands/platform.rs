//! Platform commands (ТЗ-3 §22 mapped per TD-049, see docs/api/CLI_MAP.md): `search`,
//! `pull`, `import`, `downloads`, `license`, `genome`, `hardware analyze|recommend` and the
//! library operations of `models`.
//!
//! Through the daemon when it runs (downloads always: they outlive the command), in this
//! process otherwise — with the same blocking operations the daemon uses
//! (`nano_api::platform::ops`), so results and errors are identical.

use crate::cli::{
    CodecArg, DownloadsCommand, GenomeCommand, HardwareCommand, LicenseCommand, LicenseOpArgs, MergeMethodArg,
    MergeMethodArgs, ModelsCommand, OptimizeArgs, OutputArgs, PullArgs, SearchArgs,
};
use crate::context::Context;
use crate::daemon::{self, from_client};
use crate::i18n::catalog::{daemon as dm, info as hm, platform as m, ui};
use crate::local;
use crate::output::{Report, Text, bytes, opt_bytes};
use crate::rt;
use crate::{err, tr};
use futures_util::StreamExt;
use nano_api::platform::ops::{self, CodecPolicy, ConvertRequest, LicenseBlock, MergeRequest};
use nano_client::{ClientError, Job, NanoClient};
use nano_core::{CancellationToken, ModelId, NanoConfig, NanoError, NanoResult};
use nano_infer::ModelRegistry;
use nano_license::UseContext;
use serde_json::{Value, json};
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

fn registry(cfg: &NanoConfig) -> NanoResult<Arc<ModelRegistry>> {
    Ok(local::registry_manager(cfg)?.registry().clone())
}

fn blocked(b: &LicenseBlock) -> NanoError {
    NanoError::PermissionDenied(b.message())
}

fn need_daemon(d: Option<NanoClient>, what: &str) -> NanoResult<NanoClient> {
    d.ok_or_else(|| NanoError::NotReady(err!(dm::NEED_DAEMON, what = what)))
}

async fn client(cfg: &NanoConfig) -> NanoResult<Option<NanoClient>> {
    Ok(daemon::connect(cfg).await?.map(|(c, _)| c))
}

/// Absolute form of a path given on the command line (the daemon needs absolute paths).
fn absolute(p: &Path) -> NanoResult<PathBuf> {
    Ok(std::path::absolute(p)?)
}

fn to_value<T: serde::Serialize>(v: &T) -> NanoResult<Value> {
    local::to_json(v)
}

/// When the last plain progress line was printed (stderr not a terminal).
static LAST_PLAIN_STATUS: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);

/// Progress on stderr: one line redrawn in place on a terminal; in a log or a pipe, plain
/// lines at most every 5 s (no escape codes, no flood).
pub(crate) fn status_line(json: bool, line: &str) {
    if json {
        return;
    }
    let mut e = std::io::stderr();
    if e.is_terminal() {
        let _ = write!(e, "\r\x1b[2K{line}");
        let _ = e.flush();
        return;
    }
    let mut last = LAST_PLAIN_STATUS.lock().unwrap_or_else(|p| p.into_inner());
    if last.is_none_or(|t| t.elapsed() >= Duration::from_secs(5)) {
        *last = Some(std::time::Instant::now());
        let _ = writeln!(e, "{line}");
    }
}

pub(crate) fn end_status(json: bool) {
    if !json && std::io::stderr().is_terminal() {
        eprintln!();
    }
}

/// Follow a daemon job, showing its progress on stderr; its result, or its error mapped
/// like any other daemon error (same exit codes as in-process). The job is followed over
/// its event stream (`/api/v1/jobs/{id}/events`); polling (with `Retry-After` on rate
/// limits) only when the stream is unavailable.
async fn follow(c: &NanoClient, job: Job, json: bool) -> NanoResult<Value> {
    let show = |j: &Job| {
        if j.is_final() {
            return;
        }
        let pct = j.progress.map_or(String::new(), |p| format!("{:>3.0}% ", p * 100.0));
        let stage = j.stage.as_ref().map_or(String::new(), |s| format!("[{}/{} {}] ", s.index + 1, s.count, s.name));
        status_line(json, &format!("{} {pct}{stage}{}", j.kind, j.message.as_deref().unwrap_or(&j.state)));
    };
    // Long jobs are polled for minutes in the fallback: 600 ms stays under the daemon's
    // request rate limit (120/min by default).
    let j = c.follow_job(job, Duration::from_millis(600), show).await.map_err(from_client)?;
    end_status(json);
    if j.succeeded() {
        return Ok(j.result.unwrap_or(Value::Null));
    }
    let (code, message) = j.error.map_or(("cancelled".to_string(), err!(m::JOB_CANCELLED)), |e| (e.code, e.message));
    Err(from_client(ClientError::Api {
        status: 0,
        code,
        message,
        retryable: false,
        request_id: None,
        retry_after_secs: None,
        reason: None,
    }))
}

// ------------------------------------------------------------------ search / pull

/// `[source:]id` → (source, id). A prefix counts only when it names a source, so
/// `owner/name` and `url:https://host/x` both work.
pub fn split_model_ref(s: &str) -> (String, String) {
    if let Some((pre, rest)) = s.split_once(':')
        && nano_api::routes::hub::parse_source(pre).is_ok()
        && !rest.is_empty()
    {
        let src = nano_api::routes::hub::parse_source(pre).map(|k| k.as_str().to_string()).unwrap_or_default();
        return (src, rest.to_string());
    }
    ("huggingface".to_string(), s.to_string())
}

fn render_search(v: &Value) -> String {
    let empty = Vec::new();
    let items = v["items"].as_array().unwrap_or(&empty);
    if items.is_empty() {
        return tr!(m::SEARCH_EMPTY);
    }
    let mut out = format!(
        "{:<48} {:>10} {:<14} {}\n",
        tr!(m::COL_ID),
        tr!(m::COL_DOWNLOADS),
        tr!(m::COL_LICENSE),
        tr!(m::COL_FORMATS)
    );
    for m in items {
        let formats: Vec<&str> =
            m["formats"].as_array().map(|a| a.iter().filter_map(Value::as_str).collect()).unwrap_or_default();
        out.push_str(&format!(
            "{:<48} {:>10} {:<14} {}\n",
            m["id"].as_str().unwrap_or("?"),
            m["downloads"].as_u64().map_or("-".into(), |d| d.to_string()),
            m["license"].as_str().unwrap_or("-"),
            formats.join(",")
        ));
    }
    if let Some(c) = v["next_cursor"].as_str() {
        out.push_str(&tr!(m::MORE, cursor = c));
        out.push('\n');
    }
    out
}

pub fn search(ctx: &Context, a: &SearchArgs) -> NanoResult<Report> {
    let cfg = ctx.config()?.config.clone();
    let lower = |v: &Option<String>| v.as_ref().map(|s| s.to_ascii_lowercase());
    let params = [
        ("source", Some(a.source.clone())),
        ("q", a.query.clone()),
        ("author", a.author.clone()),
        ("task", a.task.clone()),
        ("format", lower(&a.format)),
        ("sort", lower(&a.sort)),
        ("limit", Some(a.limit.to_string())),
        ("cursor", a.cursor.clone()),
    ];
    let pairs: Vec<(&str, String)> = params.into_iter().filter_map(|(k, v)| v.map(|v| (k, v))).collect();
    rt::block_on(async {
        let v = match client(&cfg).await? {
            Some(c) => c.hub_search(&pairs).await.map_err(from_client)?,
            None => {
                let mut obj = serde_json::Map::new();
                for (k, v) in &pairs {
                    let val = if *k == "limit" { json!(a.limit) } else { json!(v) };
                    obj.insert((*k).to_string(), val);
                }
                let p: nano_api::routes::hub::SearchParams = serde_json::from_value(Value::Object(obj))
                    .map_err(|e| NanoError::InvalidInput(format!("search: {e}")))?;
                let (kind, query) = p.into_query()?;
                let platform = nano_api::platform::Platform::new(Arc::new(cfg.clone()), registry(&cfg)?)?;
                to_value(&platform.hub().search(kind, &query).await?)?
            }
        };
        Report::new(&v, render_search(&v))
    })?
}

fn download_line(d: &Value) -> String {
    let done = d["bytes_done"].as_u64().unwrap_or(0);
    let total = d["total_bytes"].as_u64();
    let pct = total.filter(|t| *t > 0).map_or(String::new(), |t| format!("{:>3}% ", done * 100 / t));
    let speed =
        d["speed_bps"].as_f64().map_or(String::new(), |s| format!(" {}", tr!(m::PER_SECOND, value = bytes(s as u64))));
    let eta = d["eta_secs"].as_f64().map_or(String::new(), |e| tr!(m::ETA, secs = e.round()));
    format!(
        "{} {} {pct}{} / {}{speed}{eta}",
        d["name"].as_str().unwrap_or("?"),
        download_state(d["state"].as_str().unwrap_or("?")),
        bytes(done),
        opt_bytes(total, "?")
    )
}

/// A download is over when it failed or was cancelled, or completed with its registration
/// result. The registration is recorded before the record turns `completed`, so a record
/// that is still running can already show `registered`: that is not the end.
fn download_done(d: &Value) -> bool {
    match d["state"].as_str().unwrap_or("") {
        "failed" | "cancelled" => true,
        "completed" => d["registration"].is_object(),
        _ => false,
    }
}

/// Follow one download until it is registered, failed or cancelled: over the download
/// event stream (progress folded into the record; the record is re-read when the state
/// changes), polling every 500 ms when the stream is unavailable.
async fn follow_download(c: &NanoClient, id: &str, mut d: Value, json: bool) -> NanoResult<Value> {
    status_line(json, &download_line(&d));
    if download_done(&d) {
        return Ok(d);
    }
    if let Ok(mut events) = c.download_events().await {
        while let Some(Ok(ev)) = events.next().await {
            match ev["type"].as_str().unwrap_or("") {
                "snapshot" => {
                    if let Some(x) = ev["downloads"].as_array().and_then(|l| l.iter().find(|x| x["id"] == id)) {
                        d = x.clone();
                    }
                }
                "progress" if ev["job"] == id => {
                    d["bytes_done"] = ev["bytes_done"].clone();
                    d["total_bytes"] = ev["total"].clone();
                    d["speed_bps"] = ev["speed_bps"].clone();
                    d["eta_secs"] = ev["eta_secs"].clone();
                }
                // A state change (and `completed`, sent after the registration ran):
                // read the whole record, with its registration result.
                "state" if ev["job"] == id => {
                    d = c.download(id).await.map_err(from_client)?;
                    // `completed` is published after the completion hook ran: the record
                    // now carries the registration result (or none, when it had no model).
                    if d["state"] == "completed" {
                        status_line(json, &download_line(&d));
                        return Ok(d);
                    }
                }
                "removed" if ev["job"] == id => return Err(NanoError::Cancelled),
                _ => continue,
            }
            status_line(json, &download_line(&d));
            if download_done(&d) {
                return Ok(d);
            }
        }
    }
    // Polling: a `completed` record without a registration result gets a few more reads
    // (the hook may still run), then it is what it is.
    let mut completed_reads = 0;
    loop {
        if download_done(&d) || (d["state"] == "completed" && completed_reads >= 10) {
            return Ok(d);
        }
        completed_reads += u32::from(d["state"] == "completed");
        tokio::time::sleep(Duration::from_millis(500)).await;
        match c.download(id).await {
            Ok(x) => d = x,
            Err(ClientError::Api { code, retry_after_secs, .. }) if code == "rate_limited" => {
                tokio::time::sleep(Duration::from_secs(retry_after_secs.unwrap_or(1).max(1))).await;
            }
            Err(e) => return Err(from_client(e)),
        }
        status_line(json, &download_line(&d));
    }
}

/// Download states in the current language (unknown states as they are).
fn download_state(s: &str) -> String {
    let msg = match s {
        "queued" => m::DL_STATE_QUEUED,
        "downloading" => m::DL_STATE_DOWNLOADING,
        "paused" => m::DL_STATE_PAUSED,
        "verifying" => m::DL_STATE_VERIFYING,
        "completed" => m::DL_STATE_COMPLETED,
        "failed" => m::DL_STATE_FAILED,
        "cancelled" => m::DL_STATE_CANCELLED,
        other => return other.to_string(),
    };
    tr!(msg)
}

pub fn pull(ctx: &Context, a: &PullArgs) -> NanoResult<Report> {
    let cfg = ctx.config()?.config.clone();
    let json = ctx.json;
    rt::block_on(async {
        let c = need_daemon(client(&cfg).await?, &tr!(dm::WHAT_DOWNLOADS))?;
        let (source, id) = split_model_ref(&a.model);
        let destination = a.path.as_deref().map(absolute).transpose()?;
        let body = json!({
            "source": source, "id": id, "revision": a.revision, "variant": a.variant, "name": a.name,
            "display_name": a.display_name, "destination": destination,
            "accept_license": a.accept_license, "commercial": a.commercial,
        });
        let mut d = c.enqueue_download(&body).await.map_err(from_client)?;
        if a.no_wait {
            let human = tr!(m::QUEUED, id = d["id"].as_str().unwrap_or("?"), model = d["model_id"]);
            return Report::new(&d, human);
        }
        let dl = d["id"].as_str().unwrap_or_default().to_string();
        d = follow_download(&c, &dl, d, json).await?;
        end_status(json);
        match (d["state"].as_str(), d["registration"]["status"].as_str()) {
            (Some("completed"), Some("registered")) => {
                let id = d["registration"]["model_id"].as_str().unwrap_or("?");
                Report::new(&d, tr!(m::DOWNLOADED, id = id))
            }
            (_, Some("failed")) => Err(NanoError::Integrity(err!(
                m::NOT_REGISTERED,
                error = d["registration"]["error"].as_str().unwrap_or("?")
            ))),
            (Some("cancelled"), _) => Err(NanoError::Cancelled),
            _ => Err(NanoError::backend("download", download_error(&d))),
        }
    })?
}

fn render_downloads(v: &Value) -> String {
    let empty = Vec::new();
    let list = v["downloads"].as_array().unwrap_or(&empty);
    if list.is_empty() {
        return tr!(m::NO_DOWNLOADS);
    }
    let mut out = String::new();
    for d in list {
        out.push_str(&format!("{}  {}\n", d["id"].as_str().unwrap_or("?"), download_line(d)));
        if d["error"].is_string() {
            out.push_str(&tr!(m::DL_ERROR_LINE, error = download_error(d)));
            out.push('\n');
        }
    }
    out
}

/// The error of a failed download: by `error_code` when the daemon sent one, else its text.
/// The returned text is English for error values (remembered for the human renderer).
fn download_error(d: &Value) -> String {
    let en = d["error"].as_str().map_or_else(|| m::DOWNLOAD_FAILED.en.to_string(), str::to_string);
    let local = match d["error_code"].as_str() {
        Some(code) => crate::commands::reasons::from_code(code, &d["error_params"], &en),
        None if d["error"].is_string() => en.clone(),
        None => tr!(m::DOWNLOAD_FAILED),
    };
    crate::i18n::remember(en, local)
}

pub fn downloads(ctx: &Context, cmd: &DownloadsCommand) -> NanoResult<Report> {
    let cfg = ctx.config()?.config.clone();
    rt::block_on(async {
        let c = need_daemon(client(&cfg).await?, &tr!(dm::WHAT_DOWNLOADS))?;
        match cmd {
            DownloadsCommand::List => {
                let v = c.downloads().await.map_err(from_client)?;
                Report::new(&v, render_downloads(&v))
            }
            DownloadsCommand::Pause { id } => {
                let v = c.pause_download(id).await.map_err(from_client)?;
                Report::new(&v, tr!(m::PAUSED, line = download_line(&v)))
            }
            DownloadsCommand::Resume { id } => {
                let v = c.resume_download(id).await.map_err(from_client)?;
                Report::new(&v, tr!(m::RESUMED, line = download_line(&v)))
            }
            DownloadsCommand::Cancel { id } => {
                let v = c.remove_download(id).await.map_err(from_client)?;
                Report::new(&v, tr!(m::CANCELLED_REMOVED, id = id))
            }
            DownloadsCommand::Settings { rate_limit, max_files, max_files_per_download } => {
                let v = if rate_limit.is_none() && max_files.is_none() && max_files_per_download.is_none() {
                    c.download_settings().await.map_err(from_client)?
                } else {
                    let body = json!({ "rate_limit_bps": rate_limit, "max_concurrent_files": max_files,
                                       "max_files_per_download": max_files_per_download });
                    c.set_download_settings(&body).await.map_err(from_client)?
                };
                let human = tr!(
                    m::SETTINGS,
                    files = v["max_concurrent_files"],
                    per = v["max_files_per_download"],
                    rate = v["rate_limit_bps"]
                        .as_u64()
                        .map_or_else(|| tr!(m::UNLIMITED), |r| tr!(m::PER_SECOND, value = bytes(r)))
                );
                Report::new(&v, human)
            }
        }
    })?
}

// ------------------------------------------------------------------ license

fn license_human(v: &Value) -> String {
    let mut t = Text::new();
    let verdict = &v["combined"]["verdict"];
    let label = match verdict["verdict"].as_str().unwrap_or("?") {
        "allowed" => tr!(m::VERDICT_ALLOWED),
        "allowed_with_conditions" => tr!(m::VERDICT_CONDITIONS),
        "requires_confirmation" => tr!(m::VERDICT_CONFIRM),
        "forbidden" => tr!(m::VERDICT_FORBIDDEN),
        other => other.to_string(),
    };
    t.section(&format!("{} — {label}", v["operation"].as_str().unwrap_or("?")));
    if let Some(models) = v["models"].as_array() {
        for model in models {
            t.kv(model["model"].as_str().unwrap_or("?"), model["license"].as_str().unwrap_or("?"));
        }
    }
    for r in verdict["reasons"].as_array().into_iter().flatten() {
        t.line(tr!(m::REASON, text = crate::commands::reasons::text(r)));
    }
    for c in verdict["conditions"].as_array().into_iter().flatten() {
        t.line(tr!(m::CONDITION, text = crate::commands::reasons::condition(c)));
    }
    if v["needs_confirmation"] == true {
        t.line(tr!(m::CONFIRM_WITH));
    }
    t.finish()
}

fn op_body(a: &LicenseOpArgs) -> Value {
    json!({ "models": a.models, "operation": a.op, "commercial": a.commercial, "will_distribute": a.distribute })
}

pub fn license(ctx: &Context, cmd: &LicenseCommand) -> NanoResult<Report> {
    let cfg = ctx.config()?.config.clone();
    rt::block_on(async {
        let c = client(&cfg).await?;
        match cmd {
            LicenseCommand::Check(a) => {
                let v = match &c {
                    Some(c) => c.license_evaluate(&op_body(a)).await.map_err(from_client)?,
                    None => {
                        let op = ops::parse_operation(&a.op)?;
                        let ctx = UseContext { commercial: a.commercial, will_distribute: a.distribute };
                        ops::evaluate_license(&*registry(&cfg)?, &a.models, op, ctx)?
                    }
                };
                let code = if v["forbidden"] == true { 9 } else { 0 };
                Ok(Report::new(&v, license_human(&v))?.with_exit_code(code))
            }
            LicenseCommand::Accept(a) => {
                let v = match &c {
                    Some(c) => c.license_accept(&op_body(a)).await.map_err(from_client)?,
                    None => {
                        let op = ops::parse_operation(&a.op)?;
                        let ctx = UseContext { commercial: a.commercial, will_distribute: a.distribute };
                        json!({ "accepted": ops::accept_license(&*registry(&cfg)?, &a.models, op, ctx, "local")? })
                    }
                };
                Report::new(&v, tr!(m::ACCEPTED_OP, op = a.op, models = a.models.join(", ")))
            }
            LicenseCommand::List => {
                let v = match &c {
                    Some(c) => c.license_acceptances().await.map_err(from_client)?,
                    None => json!({ "acceptances": registry(&cfg)?.acceptances()? }),
                };
                let n = v["acceptances"].as_array().map_or(0, Vec::len);
                let mut out = tr!(m::DECISIONS, n = n);
                out.push('\n');
                for a in v["acceptances"].as_array().into_iter().flatten() {
                    out.push_str(&tr!(
                        m::DECISION_LINE,
                        op = a["operation"].as_str().unwrap_or("?"),
                        hash = a["license_hash"].as_str().unwrap_or("?"),
                        by = a["by"].as_str().unwrap_or("?")
                    ));
                    out.push('\n');
                }
                Report::new(&v, out)
            }
        }
    })?
}

// ------------------------------------------------------------------ hardware

pub fn hardware(_ctx: &Context, cmd: &HardwareCommand, cfg: &NanoConfig) -> NanoResult<Report> {
    match cmd {
        HardwareCommand::Analyze { bandwidth, disk } => {
            let r = ops::hardware_report(*bandwidth, disk.clone());
            let mut t = Text::new();
            t.section("CPU")
                .kv(&tr!(hm::MODEL), r.cpu.model_name.as_deref().unwrap_or("?"))
                .kv(
                    &tr!(hm::CORES),
                    tr!(hm::PHYS_LOGICAL, physical = r.cpu.physical_cores, logical = r.cpu.logical_threads),
                )
                .kv("ISA", r.cpu.isa.join(" "));
            t.section(&tr!(hm::SECTION_MEMORY))
                .kv(&tr!(hm::TOTAL), opt_bytes(r.memory.total_bytes, "?"))
                .kv(&tr!(hm::AVAILABLE), opt_bytes(r.memory.available_bytes, "?"))
                .kv(&tr!(hm::EFFECTIVE), opt_bytes(r.memory.effective_bytes, "?"));
            if let Some(b) = &r.memory.bandwidth {
                t.kv(&tr!(hm::BANDWIDTH), tr!(hm::GBPS_MEASURED, value = format!("{:.1}", b.read.best_gbps)));
            }
            t.section(&tr!(hm::SECTION_STORAGE));
            for vol in &r.storage {
                t.kv(&vol.mount_point, format!("{:?}", vol.kind).to_ascii_lowercase());
            }
            if let Some(rt) = &r.storage_read_test {
                t.kv(&tr!(hm::READ_TEST, dir = rt.dir), tr!(hm::MBPS, value = format!("{:.0}", rt.read_mb_per_s)));
            }
            for n in &r.notes {
                t.line(tr!(m::NOTE, text = n));
            }
            t.line(tr!(hm::FULL_REPORT));
            Report::new(&r, t.finish())
        }
        HardwareCommand::Recommend { model, context } => {
            let v =
                ops::recommend_for(&*registry(cfg)?, &ModelId::new(model.clone()), *context, cfg.vision.max_side_px)?;
            let r = &v["recommendation"];
            let mut t = Text::new();
            let reason = crate::commands::reasons::from_code(
                r["fit_reason_code"].as_str().unwrap_or(""),
                &r["fit_reason_params"],
                r["fit_reason"].as_str().unwrap_or(""),
            );
            t.section(model)
                .kv(&tr!(hm::FIT), format!("{} — {reason}", r["fit"].as_str().unwrap_or("?")))
                .kv(&tr!(hm::THREADS), r["threads"].to_string())
                .kv(&tr!(hm::CONTEXT), r["context"].to_string())
                .kv(&tr!(hm::MAX_CONTEXT_FITS), r["max_context_that_fits"].to_string())
                .kv(&tr!(hm::PARALLEL_REQUESTS), r["parallel_requests"].to_string());
            if let Some(w) = r["offload_warning"].as_str() {
                let text = crate::commands::reasons::from_code(
                    r["offload_warning_code"].as_str().unwrap_or(""),
                    &r["offload_warning_params"],
                    w,
                );
                t.line(tr!(m::WARNING, text = text));
            }
            for n in v["notes"].as_array().into_iter().flatten() {
                t.line(tr!(m::NOTE, text = n.as_str().unwrap_or("")));
            }
            Report::new(&v, t.finish())
        }
    }
}

// ------------------------------------------------------------------ genome & fusion

fn codec(c: CodecArg, bits: u8, group: usize, symmetric: bool, search: u32) -> CodecPolicy {
    match c {
        CodecArg::RawBf16 => CodecPolicy::RawBf16,
        CodecArg::Lossless => CodecPolicy::Lossless,
        CodecArg::Rtn => CodecPolicy::Rtn { bits, group, symmetric, search },
        CodecArg::HadamardRtn => CodecPolicy::HadamardRtn { bits, group, symmetric, search },
    }
}

/// The nano-fusion method object for the CLI flags (or the recipe file).
pub fn merge_method(m: &MergeMethodArgs, n_inputs: usize) -> NanoResult<Value> {
    let MergeMethodArgs { method, weights, t, lambdas, density, drop, recipe } = m;
    if let Some(p) = recipe {
        const MAX_RECIPE: u64 = 1 << 20;
        let mut bytes = Vec::new();
        std::io::Read::read_to_end(&mut std::io::Read::take(std::fs::File::open(p)?, MAX_RECIPE + 1), &mut bytes)?;
        if bytes.len() as u64 > MAX_RECIPE {
            return Err(NanoError::InvalidInput(err!(m::RECIPE_TOO_BIG, path = p.display())));
        }
        return serde_json::from_slice(&bytes).map_err(|e| NanoError::InvalidInput(format!("{}: {e}", p.display())));
    }
    let even = || vec![1.0 / n_inputs.max(1) as f64; n_inputs];
    let w = if weights.is_empty() { even() } else { weights.to_vec() };
    Ok(match *method {
        MergeMethodArg::Linear => json!({ "method": "linear", "weights": w }),
        MergeMethodArg::Slerp => json!({ "method": "slerp", "t": t.unwrap_or(0.5) }),
        MergeMethodArg::TaskArithmetic => {
            let l = if lambdas.is_empty() { vec![1.0; n_inputs] } else { lambdas.to_vec() };
            json!({ "method": "task_arithmetic", "lambdas": l })
        }
        MergeMethodArg::Ties => json!({ "method": "ties", "weights": w, "density": density.unwrap_or(0.5) }),
        MergeMethodArg::Dare => json!({ "method": "dare", "weights": w, "drop": drop.unwrap_or(0.5) }),
    })
}

fn out_fields(o: &OutputArgs) -> NanoResult<(Option<PathBuf>, Value)> {
    let dest = o.path.as_deref().map(absolute).transpose()?;
    Ok((
        dest.clone(),
        json!({ "name": o.name, "display_name": o.display_name, "destination": dest,
                "accept_license": o.accept_license, "commercial": o.commercial }),
    ))
}

fn merge_into(mut base: Value, extra: Value) -> Value {
    if let (Some(b), Some(e)) = (base.as_object_mut(), extra.as_object()) {
        for (k, v) in e {
            b.insert(k.clone(), v.clone());
        }
    }
    base
}

fn render_inspect(v: &Value) -> String {
    let mut t = Text::new();
    t.section(v["model"].as_str().unwrap_or("?"))
        .kv(&tr!(m::FORMAT), format!("JNG {}", v["version"].as_str().unwrap_or("?")))
        .kv(&tr!(m::VOLUMES), v["volumes"].as_array().map_or(0, Vec::len))
        .kv(&tr!(m::SIZE), opt_bytes(v["total_bytes"].as_u64(), "?"))
        .kv(&tr!(m::TENSORS), v["tensor_count"].to_string())
        .kv(&tr!(m::PARAMETERS), v["logical_params"].to_string())
        .kv(&tr!(m::BITS_PARAM), format!("{:.3}", v["effective_bits_per_param"].as_f64().unwrap_or(0.0)))
        .kv(&tr!(m::SET_DIGEST), v["set_digest"].as_str().unwrap_or("?"));
    t.section(&tr!(m::SECTION_CODECS));
    for c in v["codecs"].as_array().into_iter().flatten() {
        t.kv(
            c["codec"].as_str().unwrap_or("?"),
            tr!(m::CODEC_LINE, n = c["tensors"], bits = format!("{:.2}", c["bits_per_param"].as_f64().unwrap_or(0.0))),
        );
    }
    t.section(&tr!(m::SECTION_SECTIONS));
    for s in v["sections"].as_array().into_iter().flatten() {
        t.kv(
            &format!("{}/{}", s["kind_name"].as_str().unwrap_or("?"), s["name"].as_str().unwrap_or("-")),
            bytes(s["bytes"].as_u64().unwrap_or(0)),
        );
    }
    t.finish()
}

fn progress_fn(json: bool) -> Arc<dyn Fn(f32, String) + Send + Sync> {
    Arc::new(move |f, m| status_line(json, &format!("{:>3.0}% {m}", f * 100.0)))
}

pub fn genome(ctx: &Context, cmd: &GenomeCommand) -> NanoResult<Report> {
    let cfg = ctx.config()?.config.clone();
    let json_out = ctx.json;
    rt::block_on(async {
        let c = client(&cfg).await?;
        match cmd {
            GenomeCommand::Inspect { model } => {
                let v = match &c {
                    Some(c) => c.genome_inspect(model).await.map_err(from_client)?,
                    None => ops::inspect_jng(&*registry(&cfg)?, &ModelId::new(model.clone()))?,
                };
                Report::new(&v, render_inspect(&v))
            }
            GenomeCommand::Verify { model } => {
                let v = match &c {
                    Some(c) => follow(c, c.genome_verify(model).await.map_err(from_client)?, json_out).await?,
                    None => ops::verify_model(&*registry(&cfg)?, &ModelId::new(model.clone()))?,
                };
                let ok = v["ok"] == true;
                let human = if ok {
                    tr!(m::VERIFY_OK, model = model)
                } else {
                    let damage: Vec<String> = v["report"]["damaged"]
                        .as_array()
                        .map(|a| a.iter().map(|d| format!("{}: {}", d["item"], d["message"])).collect())
                        .unwrap_or_else(|| vec![v["error"].as_str().map_or_else(|| tr!(m::MISMATCH), str::to_string)]);
                    format!("{}\n  {}", tr!(m::VERIFY_DAMAGED, model = model), damage.join("\n  "))
                };
                Ok(Report::new(&v, human)?.with_exit_code(if ok { 0 } else { 9 }))
            }
            GenomeCommand::Convert { model, codec: k, bits, group, symmetric, search, out } => {
                let policy = codec(*k, *bits, *group, *symmetric, *search);
                let (dest, outv) = out_fields(out)?;
                let rec = match &c {
                    Some(c) => {
                        let body = merge_into(json!({ "model": model, "codec": policy }), outv);
                        follow(c, c.genome_convert(&body).await.map_err(from_client)?, json_out).await?
                    }
                    None => {
                        let reg = registry(&cfg)?;
                        let req = ConvertRequest {
                            model: model.clone(),
                            codec: policy,
                            name: out.name.clone(),
                            display_name: out.display_name.clone(),
                            destination: dest,
                            accept_license: out.accept_license,
                            commercial: out.commercial,
                        };
                        let (src, op) = ops::convert_preflight(&reg, &req, "local")?.map_err(|b| blocked(&b))?;
                        let r =
                            ops::convert_to_jng(&reg, &req, &src, op, &CancellationToken::new(), progress_fn(json_out));
                        end_status(json_out);
                        to_value(&r?)?
                    }
                };
                let human = tr!(
                    m::CONVERTED,
                    model = model,
                    id = rec["spec"]["id"].as_str().unwrap_or("?"),
                    quant = rec["spec"]["quantization"].as_str().unwrap_or("?"),
                    size = opt_bytes(rec["spec"]["size_bytes"].as_u64(), "?")
                );
                Report::new(&rec, human)
            }
            GenomeCommand::Optimize(a) => {
                let body = optimize_body(a)?;
                let v = match &c {
                    Some(c) => follow(c, c.genome_optimize(&body).await.map_err(from_client)?, json_out).await?,
                    None => optimize_in_process(&cfg, body, json_out).await?,
                };
                let passed = v["passed"] == true;
                Ok(Report::new(&v, render_optimize(&v))?.with_exit_code(if passed { 0 } else { OPTIMIZE_FAILED_EXIT }))
            }
            GenomeCommand::Compat { models, base } => {
                let v = match &c {
                    Some(c) => {
                        c.fusion_analyze(&json!({ "models": models, "base": base })).await.map_err(from_client)?
                    }
                    None => to_value(&ops::fusion_analyze(&*registry(&cfg)?, models, base.as_deref(), true)?)?,
                };
                let methods: Vec<&str> = v["compatible_methods"]
                    .as_array()
                    .map(|a| a.iter().filter_map(Value::as_str).collect())
                    .unwrap_or_default();
                let mut t = Text::new();
                t.section(&tr!(m::SECTION_MERGE_COMPAT))
                    .kv(&tr!(m::SAME_ARCH), ui::yes_no(v["architecture_equal"] == true))
                    .kv(&tr!(m::METHODS), if methods.is_empty() { tr!(ui::NONE) } else { methods.join(", ") });
                for b in v["blockers"].as_array().into_iter().flatten() {
                    t.line(tr!(m::BLOCKER, text = crate::commands::reasons::text(b)));
                }
                for w in v["warnings"].as_array().into_iter().flatten() {
                    t.line(tr!(m::WARNING, text = crate::commands::reasons::text(w)));
                }
                for sg in v["suggestions"].as_array().into_iter().flatten() {
                    let text = crate::commands::reasons::from_code(
                        sg["reason_code"].as_str().unwrap_or(""),
                        &sg["reason_params"],
                        sg["reason"].as_str().unwrap_or(""),
                    );
                    t.line(tr!(m::SUGGESTION, text = text));
                }
                Report::new(&v, t.finish())
            }
            GenomeCommand::Merge { models, base, method, seed, out } => {
                let m = merge_method(method, models.len())?;
                let (dest, outv) = out_fields(out)?;
                let v = match &c {
                    Some(c) => {
                        let body =
                            merge_into(json!({ "models": models, "base": base, "method": m, "seed": seed }), outv);
                        follow(c, c.fusion_merge(&body).await.map_err(from_client)?, json_out).await?
                    }
                    None => {
                        let reg = registry(&cfg)?;
                        let req = MergeRequest {
                            models: models.clone(),
                            base: base.clone(),
                            method: serde_json::from_value(m)
                                .map_err(|e| NanoError::InvalidInput(format!("merge method: {e}")))?,
                            seed: *seed,
                            name: out.name.clone(),
                            display_name: out.display_name.clone(),
                            destination: dest,
                            accept_license: out.accept_license,
                            commercial: out.commercial,
                        };
                        let plan = ops::merge_preflight(&reg, &req, "local")?.map_err(|b| blocked(&b))?;
                        status_line(json_out, &tr!(m::MERGING, n = req.models.len()));
                        let (rec, summary) = ops::merge_models(&reg, &req, &plan, &CancellationToken::new())?;
                        end_status(json_out);
                        json!({ "model": rec, "merge": summary })
                    }
                };
                let human = tr!(
                    m::MERGED,
                    models = models.join(" + "),
                    id = v["model"]["spec"]["id"].as_str().unwrap_or("?"),
                    size = opt_bytes(v["model"]["spec"]["size_bytes"].as_u64(), "?")
                );
                Report::new(&v, human)
            }
        }
    })?
}

// ------------------------------------------------------------------ genome optimize

/// Exit code of `genome optimize` when the Quality Guard rejected every attempt (nothing
/// registered; the report has the measured numbers).
pub const OPTIMIZE_FAILED_EXIT: i32 = 10;

/// The `POST /api/v1/genome/optimize` body for the flags.
pub fn optimize_body(a: &OptimizeArgs) -> NanoResult<Value> {
    use nano_api::platform::optimize::ProfileKind;
    let profile = ProfileKind::parse(&a.profile)?;
    let any_custom = a.target_bits.is_some()
        || a.max_kl.is_some()
        || a.max_ppl_ratio.is_some()
        || a.min_top1.is_some()
        || a.native_only
        || a.embeddings.is_some();
    let custom = match profile {
        ProfileKind::Custom => {
            let (Some(bits), Some(kl), Some(ppl)) = (a.target_bits, a.max_kl, a.max_ppl_ratio) else {
                return Err(NanoError::InvalidInput(err!(m::CUSTOM_NEEDS)));
            };
            json!({ "target_bits": bits, "max_kl": kl, "max_ppl_ratio": ppl, "min_top1": a.min_top1.unwrap_or(0.0),
                    "native_only": a.native_only, "embeddings": a.embeddings })
        }
        _ if any_custom => {
            return Err(NanoError::InvalidInput(err!(m::CUSTOM_ONLY, profile = profile.name())));
        }
        _ => Value::Null,
    };
    Ok(json!({
        "model": a.model,
        "profile": profile.name(),
        "custom": custom,
        "calibration": a.calib.as_deref().map(absolute).transpose()?,
        "evaluation": a.eval.as_deref().map(absolute).transpose()?,
        "calibration_tokens": a.calib_tokens,
        "evaluation_tokens": a.eval_tokens,
        "name": a.name,
        "display_name": a.display_name,
        "destination": a.out.as_deref().map(absolute).transpose()?,
        "accept_license": a.accept_license,
        "commercial": a.commercial,
    }))
}

/// No daemon: the same preflight and pipeline in this process; Ctrl-C cancels (the work
/// directory stays and the next run resumes).
async fn optimize_in_process(cfg: &NanoConfig, body: Value, json: bool) -> NanoResult<Value> {
    use nano_api::platform::optimize::{self, CancelToken, ProgressEvent, Stage};
    let req: optimize::OptimizeRequest =
        serde_json::from_value(body).map_err(|e| NanoError::InvalidInput(format!("optimize request: {e}")))?;
    let reg = registry(cfg)?;
    let data_dir = cfg.data_dir();
    let plan = optimize::optimize_preflight(&reg, &data_dir, &req, "local")?.map_err(|b| blocked(&b))?;
    let token = CancelToken::new();
    let t2 = token.clone();
    let task = tokio::task::spawn_blocking(move || {
        let sink = move |e: &ProgressEvent| {
            let i = Stage::ALL.iter().position(|s| *s == e.stage).unwrap_or(0);
            status_line(
                json,
                &format!(
                    "[{}/{} {}] {:>3.0}% {}",
                    i + 1,
                    Stage::ALL.len(),
                    e.stage.name(),
                    e.fraction * 100.0,
                    e.message
                ),
            );
        };
        optimize::run_optimize(&reg, &req, &plan, &t2, &sink)
    });
    tokio::pin!(task);
    let res = tokio::select! {
        r = &mut task => r,
        _ = tokio::signal::ctrl_c() => {
            token.cancel();
            status_line(json, &tr!(m::CANCELLING));
            task.await
        }
    };
    end_status(json);
    let out = res.map_err(|e| NanoError::Internal(format!("optimize task: {e}")))??;
    to_value(&out)
}

fn render_optimize(v: &Value) -> String {
    let r = &v["report"];
    let passed = v["passed"] == true;
    let f = |x: &Value, d: usize| x.as_f64().map_or("—".to_string(), |n| format!("{n:.d$}"));
    let mut t = Text::new();
    let profile = r["targets"]["profile"].as_str().unwrap_or("?").to_string();
    let resolved = r["targets"]["resolved_from"].as_str().map(|x| format!(" → {x}")).unwrap_or_default();
    t.section(&if passed { tr!(m::GUARD_PASSED) } else { tr!(m::GUARD_FAILED) })
        .kv(&tr!(m::PROFILE), format!("{profile}{resolved}"));
    if let Some(id) = v["model"]["spec"]["id"].as_str() {
        t.kv(&tr!(m::MODEL), id);
    }
    let th = &r["guard"]["thresholds"];
    let attempts = r["guard"]["attempts"].as_array().cloned().unwrap_or_default();
    let shown = match r["guard"]["kept"].as_u64() {
        Some(i) => attempts.get(i as usize).cloned(),
        None => attempts.last().cloned(),
    };
    if let Some(a) = &shown {
        let q = &a["quality"];
        t.kv(&tr!(m::MEAN_KL), tr!(m::MAX_OF, value = f(&q["mean_kl"], 4), limit = f(&th["max_kl"], 4)))
            .kv(&tr!(m::PPL_RATIO), tr!(m::MAX_OF, value = f(&q["ppl_ratio"], 4), limit = f(&th["max_ppl_ratio"], 4)))
            .kv(&tr!(m::TOP1), tr!(m::MIN_OF, value = f(&q["top1_agreement"], 3), limit = f(&th["min_top1"], 3)));
        for fail in a["failures"].as_array().into_iter().flatten() {
            t.line(tr!(m::FAILED_CHECK, text = fail.as_str().unwrap_or("?")));
        }
    }
    t.kv(&tr!(m::ATTEMPTS), attempts.len().to_string())
        .kv(&tr!(m::EFFECTIVE_BITS), f(&r["effective_bits_file"], 3))
        .kv(&tr!(m::BODY_BITS), f(&r["body_bits"], 3))
        .kv(
            &tr!(m::SIZE),
            tr!(
                m::SIZE_SOURCE,
                size = opt_bytes(r["output_bytes"].as_u64(), "?"),
                source = opt_bytes(r["source"]["bytes"].as_u64(), "?")
            ),
        );
    if r["runtime"].is_object() {
        t.kv(
            &tr!(m::RUNTIME),
            tr!(
                m::RUNTIME_LINE,
                native = r["runtime"]["native_tensors"],
                decoded = r["runtime"]["decoded_tensors"],
                weights = opt_bytes(r["runtime"]["runtime_weight_bytes"].as_u64(), "?")
            ),
        );
    }
    if let (Some(b), Some(a)) =
        (r["speed_before"]["decode_tokens_per_second"].as_f64(), r["speed_after"]["decode_tokens_per_second"].as_f64())
    {
        t.kv(&tr!(m::DECODE_SPEED), format!("{b:.1} → {a:.1}"));
    }
    t.kv(&tr!(m::TIME), tr!(ui::SECONDS, n = f(&r["optimization_seconds"], 1)))
        .kv(&tr!(m::REPORT), v["report_md"].as_str().unwrap_or("?"));
    t.finish()
}

// ------------------------------------------------------------------ models (library ops)

/// `models files|provenance|rename|clone|move|export`.
pub fn models(ctx: &Context, cmd: &ModelsCommand) -> NanoResult<Report> {
    let cfg = ctx.config()?.config.clone();
    let json_out = ctx.json;
    rt::block_on(async {
        let c = client(&cfg).await?;
        let reg = || registry(&cfg);
        match cmd {
            ModelsCommand::Files { id } => {
                let v = match &c {
                    Some(c) => c.model_files(id).await.map_err(from_client)?,
                    None => {
                        let r = reg()?;
                        let mid = ModelId::new(id.clone());
                        let rec = r.get(&mid)?;
                        let files = r.files(&mid)?;
                        json!({ "model": id, "format": rec.spec.format, "path": rec.path, "install": rec.install,
                                "total_bytes": files.iter().map(|f| f.size).sum::<u64>(), "files": files })
                    }
                };
                let mut out = format!(
                    "{} ({}), {}\n",
                    id,
                    v["format"].as_str().unwrap_or("?"),
                    opt_bytes(v["total_bytes"].as_u64(), "?")
                );
                for f in v["files"].as_array().into_iter().flatten() {
                    out.push_str(&format!(
                        "  {:<40} {:>10}  {}\n",
                        f["path"].as_str().unwrap_or("?"),
                        opt_bytes(f["size"].as_u64(), "?"),
                        f["sha256"].as_str().unwrap_or("-")
                    ));
                }
                Report::new(&v, out)
            }
            ModelsCommand::Provenance { id } => {
                let v = match &c {
                    Some(c) => c.model_provenance(id).await.map_err(from_client)?,
                    None => {
                        let r = reg()?;
                        let rec = r.get(&ModelId::new(id.clone()))?;
                        let extra = r.extra(&rec.spec.id)?.unwrap_or_default();
                        json!({ "model": id, "license": rec.spec.license, "license_key": r.license_key(&rec)?,
                                "identification": r.identified(&rec)?, "license_file": extra.license_file,
                                "provenance": extra.provenance })
                    }
                };
                let p = &v["provenance"];
                let mut t = Text::new();
                use crate::i18n::catalog::models as mm;
                let unknown = tr!(ui::UNKNOWN);
                t.section(id)
                    .kv(&tr!(mm::LICENSE), v["license"]["name"].as_str().unwrap_or(&unknown))
                    .kv(&tr!(mm::SOURCE), p["source"]["kind"].as_str().unwrap_or(&unknown))
                    .kv(&tr!(mm::REPO), p["repo"].as_str().unwrap_or("-"))
                    .kv(&tr!(mm::REVISION), p["revision"].as_str().unwrap_or("-"))
                    .kv(&tr!(mm::PARENTS), p["parents"].as_array().map_or(0, Vec::len))
                    .kv(&tr!(mm::OPERATIONS), p["operations"].as_array().map_or(0, Vec::len))
                    .kv(&tr!(mm::LICENSE_TEXT_KEPT), ui::yes_no(p["license"]["text"].is_string()));
                Report::new(&v, t.finish())
            }
            ModelsCommand::Rename { id, display_name } => {
                let v = match &c {
                    Some(c) => c.rename_model(id, display_name).await.map_err(from_client)?,
                    None => to_value(&reg()?.rename(&ModelId::new(id.clone()), display_name)?)?,
                };
                Report::new(&v, tr!(crate::i18n::catalog::models::RENAMED, id = id, name = display_name))
            }
            ModelsCommand::Clone { id, new_id, name } => {
                let v = match &c {
                    Some(c) => {
                        follow(c, c.clone_model(id, new_id, name.as_deref()).await.map_err(from_client)?, json_out)
                            .await?
                    }
                    None => to_value(&reg()?.clone_model(
                        &ModelId::new(id.clone()),
                        &ModelId::new(new_id.clone()),
                        name.as_deref(),
                    )?)?,
                };
                Report::new(&v, tr!(crate::i18n::catalog::models::CLONED, id = id, new_id = new_id))
            }
            ModelsCommand::Move { id, destination } => {
                let dest = absolute(destination)?;
                let v = match &c {
                    Some(c) => {
                        follow(c, c.move_model(id, &dest.to_string_lossy()).await.map_err(from_client)?, json_out)
                            .await?
                    }
                    None => to_value(&reg()?.move_model(&ModelId::new(id.clone()), &dest)?)?,
                };
                Report::new(
                    &v,
                    tr!(crate::i18n::catalog::models::MOVED, id = id, path = v["path"].as_str().unwrap_or("?")),
                )
            }
            ModelsCommand::Export { id, destination, safetensors } => {
                let dest = absolute(destination)?;
                let format = safetensors.then_some("safetensors");
                let v = match &c {
                    Some(c) => {
                        follow(
                            c,
                            c.export_model(id, &dest.to_string_lossy(), format).await.map_err(from_client)?,
                            json_out,
                        )
                        .await?
                    }
                    None => {
                        std::fs::create_dir_all(&dest)?;
                        json!({ "files": reg()?.export_model(&ModelId::new(id.clone()), &dest, *safetensors)? })
                    }
                };
                let n = v["files"].as_array().map_or(0, Vec::len);
                Report::new(&v, tr!(crate::i18n::catalog::models::EXPORTED, id = id, n = n, path = dest.display()))
            }
            _ => Err(NanoError::Internal("not a library command".into())),
        }
    })?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_refs_and_merge_methods() {
        assert_eq!(split_model_ref("owner/name"), ("huggingface".into(), "owner/name".into()));
        assert_eq!(split_model_ref("hf:owner/name"), ("huggingface".into(), "owner/name".into()));
        assert_eq!(split_model_ref("modelscope:qwen/x"), ("modelscope".into(), "qwen/x".into()));
        assert_eq!(split_model_ref("url:https://h/x.gguf"), ("url".into(), "https://h/x.gguf".into()));
        assert_eq!(split_model_ref("https://h/x.gguf").0, "huggingface", "no implicit URL source");
        let args = |method| MergeMethodArgs {
            method,
            weights: Vec::new(),
            t: Some(0.3),
            lambdas: Vec::new(),
            density: None,
            drop: None,
            recipe: None,
        };
        let m = merge_method(&args(MergeMethodArg::Linear), 4).unwrap();
        assert_eq!(m, json!({ "method": "linear", "weights": [0.25, 0.25, 0.25, 0.25] }));
        let dare = MergeMethodArgs { weights: vec![0.5, 0.5], drop: Some(0.9), ..args(MergeMethodArg::Dare) };
        let parsed: nano_fusion::MergeMethod = serde_json::from_value(merge_method(&dare, 2).unwrap()).unwrap();
        assert!(matches!(parsed, nano_fusion::MergeMethod::Dare { .. }));
        for k in [MergeMethodArg::Slerp, MergeMethodArg::TaskArithmetic, MergeMethodArg::Ties] {
            serde_json::from_value::<nano_fusion::MergeMethod>(merge_method(&args(k), 2).unwrap()).unwrap();
        }
        let dir = tempfile::tempdir().unwrap();
        let big = dir.path().join("r.json");
        std::fs::write(&big, vec![b' '; (1 << 20) + 2]).unwrap();
        let e = merge_method(&MergeMethodArgs { recipe: Some(big), ..args(MergeMethodArg::Linear) }, 2).unwrap_err();
        assert_eq!(e.code(), "invalid_input");
    }
}
