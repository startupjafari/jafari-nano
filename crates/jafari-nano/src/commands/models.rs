//! `models ...` and `runtimes ...`. Through the daemon when it runs (one registry view,
//! loads happen in the daemon), in-process otherwise. `models add` always imports in this
//! process: the file belongs to the invoking user, and the registry is shared (SQLite), so
//! a running daemon sees the new model at once.

use crate::cli::{ImportModeArg, ModelsAddArgs, ModelsCommand, OnOffArg, RuntimesCommand, TierArg};
use crate::context::Context;
use crate::daemon::{self, from_client};
use crate::i18n::catalog::{daemon as dm, models as m, ui};
use crate::local::{self, to_json};
use crate::output::{Report, Text, opt_bytes};
use crate::rt;
use crate::{err, tr};
use nano_core::{ModelId, NanoError, NanoResult, NeuralTier};
use nano_infer::{ImportMode, ImportOptions};
use serde_json::Value;
use std::time::Duration;

fn state_label(v: &Value) -> String {
    match v["state"].as_str() {
        Some("error") => tr!(m::STATE_ERROR, detail = v["detail"].as_str().unwrap_or("")),
        Some(s) => s.to_string(),
        None => "?".into(),
    }
}

fn render_list(models: &Value) -> String {
    let empty = Vec::new();
    let list = models["models"].as_array().unwrap_or(&empty);
    if list.is_empty() {
        return tr!(m::LIST_EMPTY);
    }
    let mut out = format!(
        "{:<32} {:<10} {:>10} {:<9} {}\n",
        tr!(m::COL_ID),
        tr!(m::COL_STATE),
        tr!(m::COL_SIZE),
        tr!(m::COL_TIER),
        tr!(m::COL_QUANT)
    );
    for m in list {
        let spec = &m["record"]["spec"];
        out.push_str(&format!(
            "{:<32} {:<10} {:>10} {:<9} {}\n",
            spec["id"].as_str().unwrap_or("?"),
            state_label(&m["state"]),
            opt_bytes(spec["size_bytes"].as_u64(), "-"),
            spec["tier"].as_str().unwrap_or("-"),
            spec["quantization"].as_str().unwrap_or("-"),
        ));
    }
    out
}

fn render_detail(d: &Value) -> String {
    let spec = &d["record"]["spec"];
    let mut t = Text::new();
    let unknown = tr!(ui::UNKNOWN);
    t.section(spec["id"].as_str().unwrap_or("?"))
        .kv(&tr!(m::NAME), spec["display_name"].as_str().unwrap_or(""))
        .kv(&tr!(m::STATE), state_label(&d["state"]))
        .kv(&tr!(m::PATH), d["record"]["path"].as_str().unwrap_or("-"))
        .kv(&tr!(m::SIZE), opt_bytes(spec["size_bytes"].as_u64(), "-"))
        .kv(&tr!(m::ARCHITECTURE), spec["architecture"].as_str().unwrap_or("-"))
        .kv(&tr!(m::QUANTIZATION), spec["quantization"].as_str().unwrap_or("-"))
        .kv(&tr!(m::CONTEXT_LENGTH), spec["context_length"].as_u64().map_or("-".into(), |v| v.to_string()))
        .kv(&tr!(m::TIER), spec["tier"].as_str().unwrap_or("-"))
        .kv(&tr!(m::LICENSE), spec["license"]["id"].as_str().or(spec["license"]["name"].as_str()).unwrap_or(&unknown))
        .kv(&tr!(m::LICENSE_ACCEPTED), ui::yes_no(d["record"]["license_accepted"].as_bool().unwrap_or(false)));
    if let Some(c) = d["compatibility"].as_object() {
        t.section(&tr!(m::SECTION_COMPAT));
        for (k, v) in c {
            if let Some(b) = v.as_bool() {
                t.kv(k, ui::yes_no(b));
            } else if v.is_string() || v.is_number() {
                t.kv(k, v.to_string().trim_matches('"'));
            }
        }
        for (msg, list, details) in
            [(&m::BLOCKER, "blockers", "blocker_details"), (&m::WARNING, "warnings", "warning_details")]
        {
            for text in crate::commands::reasons::texts(&d["compatibility"], list, details) {
                t.line(format!("  {}", msg.fmt(&[("text", &text)])));
            }
        }
    }
    if let Some(e) = d["compatibility_error"]["message"].as_str() {
        t.kv(&tr!(m::COMPATIBILITY), e);
    }
    t.finish()
}

fn import_mode(m: ImportModeArg) -> ImportMode {
    match m {
        ImportModeArg::Copy => ImportMode::Copy,
        ImportModeArg::Hardlink => ImportMode::Hardlink,
        ImportModeArg::Move => ImportMode::Move,
        ImportModeArg::InPlace => ImportMode::InPlace,
    }
}

fn tier(t: TierArg) -> NeuralTier {
    match t {
        TierArg::Small => NeuralTier::Small,
        TierArg::Standard => NeuralTier::Standard,
        TierArg::Deep => NeuralTier::Deep,
    }
}

fn add(ctx: &Context, a: &ModelsAddArgs) -> NanoResult<Report> {
    let cfg = &ctx.config()?.config;
    if let Some(id) = &a.id {
        nano_infer::registry::validate_id(id, false)?;
    }
    let mgr = local::registry_manager(cfg)?;
    let opts = ImportOptions {
        id: a.id.clone().map(ModelId::new),
        mode: import_mode(a.mode),
        expected_sha256: a.sha256.clone(),
        display_name: a.name.clone(),
        license: None,
        tier: a.tier.map(tier),
        restrict_sources: false,
        projector: a.mmproj.clone(),
        accept_projector_license: a.accept_projector_license,
        ..Default::default()
    };
    let rec = mgr.registry().add_local(&a.path, &opts)?;
    let mut human = tr!(
        m::ADDED,
        id = rec.spec.id,
        quant = rec.spec.quantization.as_deref().unwrap_or("?"),
        size = opt_bytes(rec.spec.size_bytes, "?")
    );
    if let Some(p) = &rec.spec.projector {
        human.push('\n');
        human.push_str(&tr!(m::VISION_PROJECTOR_LINKED, file = p.file));
    }
    if rec.check_license().is_err() {
        human.push('\n');
        human.push_str(&tr!(m::LICENSE_NEEDS_ACCEPTANCE, id = rec.spec.id));
    }
    Report::new(&rec, human)
}

/// `models add` / `import`.
pub fn add_cmd(ctx: &Context, a: &ModelsAddArgs) -> NanoResult<Report> {
    add(ctx, a)
}

pub fn run(ctx: &Context, cmd: &ModelsCommand) -> NanoResult<Report> {
    let cfg = ctx.config()?.config.clone();
    match cmd {
        ModelsCommand::Add(a) => add(ctx, a),
        ModelsCommand::Files { .. }
        | ModelsCommand::Provenance { .. }
        | ModelsCommand::Rename { .. }
        | ModelsCommand::Clone { .. }
        | ModelsCommand::Move { .. }
        | ModelsCommand::Export { .. } => super::platform::models(ctx, cmd),
        ModelsCommand::Vision { id, state, mmproj, accept_license, unlink, delete_file } => {
            let change = VisionChange {
                state: *state,
                mmproj: mmproj.as_deref(),
                accept_license: *accept_license,
                unlink: *unlink,
                delete_file: *delete_file,
            };
            vision(&cfg, id, &change)
        }
        ModelsCommand::AcceptLicense { id } => {
            let mgr = local::registry_manager(&cfg)?;
            let id = ModelId::new(id.clone());
            mgr.registry().accept_license(&id, true)?;
            Report::new(
                &serde_json::json!({ "id": id, "license_accepted": true }),
                tr!(m::LICENSE_ACCEPTED_ID, id = id),
            )
        }
        _ => rt::block_on(async {
            match daemon::connect(&cfg).await? {
                Some((c, _)) => remote(&c, cmd).await,
                None => local_cmd(&cfg, cmd),
            }
        })?,
    }
}

async fn remote(c: &nano_client::NanoClient, cmd: &ModelsCommand) -> NanoResult<Report> {
    match cmd {
        ModelsCommand::List => {
            let v = c.models().await.map_err(from_client)?;
            Report::new(&v, render_list(&v))
        }
        ModelsCommand::Inspect { id } => {
            let v = c.model(id).await.map_err(from_client)?;
            Report::new(&v, render_detail(&v))
        }
        ModelsCommand::Remove { id, delete_file } => {
            let v = c.remove_model(id, *delete_file).await.map_err(from_client)?;
            let human =
                if v["was_loaded"] == true { tr!(m::REMOVED_UNLOADED, id = id) } else { tr!(m::REMOVED, id = id) };
            Report::new(&v, human)
        }
        ModelsCommand::Load { id } => {
            let job = c.load_model(id).await.map_err(from_client)?;
            let job = c.follow_job(job, Duration::from_millis(500), |_| {}).await.map_err(from_client)?;
            if !job.succeeded() {
                let msg = job.error.as_ref().map_or_else(|| job.state.clone(), |e| e.message.clone());
                return Err(match job.error.as_ref().map(|e| e.code.as_str()) {
                    Some("resource_exhausted") => NanoError::ResourceExhausted(msg),
                    Some("not_found") => NanoError::NotFound { kind: "model", id: id.clone() },
                    Some("cancelled") => NanoError::Cancelled,
                    _ => NanoError::backend("daemon", msg),
                });
            }
            let r = job.result.clone().unwrap_or(Value::Null);
            let human = tr!(
                m::LOADED,
                id = id,
                ms = r["load_ms"].as_u64().unwrap_or(0),
                pid = r["pid"].as_u64().map_or("-".into(), |p| p.to_string())
            );
            Report::new(&r, human)
        }
        ModelsCommand::Unload { id } => {
            let v = c.unload_model(id).await.map_err(from_client)?;
            Report::new(&v, tr!(m::UNLOADED, id = id))
        }
        _ => unreachable_cmd(),
    }
}

struct VisionChange<'a> {
    state: Option<OnOffArg>,
    mmproj: Option<&'a std::path::Path>,
    accept_license: bool,
    unlink: bool,
    delete_file: bool,
}

/// `models vision`: changes the shared registry in this process (like `models add`: the
/// projector file belongs to the invoking user), then unloads the model from a running
/// daemon whose instance no longer matches.
fn vision(cfg: &nano_core::NanoConfig, id: &str, c: &VisionChange<'_>) -> NanoResult<Report> {
    let mgr = local::registry_manager(cfg)?;
    let id = ModelId::new(id);
    let reg = mgr.registry();
    reg.get(&id)?;
    let changed = c.unlink || c.mmproj.is_some() || c.state.is_some();
    let unloaded = rt::block_on(async {
        let daemon = if changed { daemon::connect(cfg).await? } else { None };
        let loaded_with_vision = match (&daemon, c.unlink) {
            (Some((client, _)), true) => {
                client.model(id.as_str()).await.map_err(from_client)?["loaded"]["vision"] == true
            }
            _ => false,
        };
        if c.unlink {
            reg.unlink_projector(&id, c.delete_file)?;
        }
        if let Some(p) = c.mmproj {
            let opts = nano_infer::projector::LinkOptions {
                mode: ImportMode::InPlace,
                restrict_sources: false,
                accept_license: c.accept_license,
                ..Default::default()
            };
            reg.link_projector(&id, p, &opts)?;
        }
        if let Some(s) = c.state {
            reg.set_vision_enabled(&id, s == OnOffArg::On)?;
        }
        let Some((client, _)) = daemon else { return Ok::<_, NanoError>(false) };
        let v = client.model(id.as_str()).await.map_err(from_client)?;
        if loaded_with_vision || v["vision"]["reload_required"] == true {
            client.unload_model(id.as_str()).await.map_err(from_client)?;
            return Ok(true);
        }
        Ok(false)
    })??;
    let status = mgr.status(&id)?;
    let mut human = match (&status.record.spec.projector, &status.vision) {
        (Some(p), Some(v)) => {
            let state = if status.capabilities.vision || (v.enabled && v.globally_enabled) {
                tr!(m::VISION_ON)
            } else if !v.globally_enabled {
                tr!(m::VISION_OFF_GLOBALLY)
            } else {
                tr!(m::VISION_OFF)
            };
            let mut s =
                tr!(m::VISION_STATE, id = id, state = state, file = p.file, size = opt_bytes(Some(p.size_bytes), "?"));
            if v.reload_required && !unloaded {
                s.push('\n');
                s.push_str(&tr!(m::VISION_RELOAD));
            }
            s
        }
        _ if c.unlink => tr!(m::VISION_UNLINKED, id = id),
        _ => tr!(m::VISION_NONE, id = id),
    };
    if unloaded {
        human.push('\n');
        human.push_str(&tr!(m::VISION_UNLOADED, id = id));
    }
    let v = serde_json::json!({
        "id": id,
        "capabilities": status.capabilities,
        "vision": status.vision,
        "unloaded": unloaded,
    });
    Report::new(&v, human)
}

fn unreachable_cmd() -> NanoResult<Report> {
    Err(NanoError::Internal("command handled in-process".into()))
}

fn local_cmd(cfg: &nano_core::NanoConfig, cmd: &ModelsCommand) -> NanoResult<Report> {
    match cmd {
        ModelsCommand::List => {
            let mgr = local::registry_manager(cfg)?;
            let v = serde_json::json!({ "models": mgr.list()? });
            Report::new(&v, render_list(&v))
        }
        ModelsCommand::Inspect { id } => {
            let mgr = local::registry_manager(cfg)?;
            let id = ModelId::new(id.clone());
            let record = mgr.registry().get(&id)?;
            let state = mgr.state(&id)?;
            let (compat, compat_err) = match mgr.compatibility(&id) {
                Ok(r) => (Some(r), None),
                Err(e) => (None, Some(e.to_body())),
            };
            let v = serde_json::json!({
                "record": record, "state": state, "loaded": null,
                "compatibility": compat, "compatibility_error": compat_err,
            });
            Report::new(&v, render_detail(&v))
        }
        ModelsCommand::Remove { id, delete_file } => {
            let mgr = local::registry_manager(cfg)?;
            let id = ModelId::new(id.clone());
            mgr.registry().remove(&id, *delete_file)?;
            Report::new(&serde_json::json!({ "removed": id, "was_loaded": false }), tr!(m::REMOVED, id = id))
        }
        ModelsCommand::Load { .. } | ModelsCommand::Unload { .. } => Err(NanoError::NotReady(err!(dm::NO_DAEMON_LOAD))),
        _ => unreachable_cmd(),
    }
}

pub fn runtimes(ctx: &Context, cmd: &RuntimesCommand) -> NanoResult<Report> {
    let cfg = ctx.config()?.config.clone();
    rt::block_on(async {
        let daemon = daemon::connect(&cfg).await?;
        let v = match (&daemon, cmd) {
            (Some((c, _)), RuntimesCommand::List) => c.runtimes().await.map_err(from_client)?,
            (Some((c, _)), RuntimesCommand::Status) => c.runtime_status().await.map_err(from_client)?,
            (None, RuntimesCommand::List) => {
                let dir = cfg.runtime_dir();
                let found = nano_infer::runtime::discover(&dir)?;
                serde_json::json!({ "runtime_dir": dir, "active": null, "runtimes": found })
            }
            (None, RuntimesCommand::Status) => {
                let lc = nano_infer::LlamaServerConfig::from_config(&cfg);
                let (runtime, note) = match nano_infer::LlamaServerBackend::new(lc) {
                    Ok(b) => (Some(to_json(b.runtime())?), None),
                    Err(e) => (None, Some(err!(m::NO_USABLE_RUNTIME, error = e))),
                };
                serde_json::json!({
                    "local_backend": runtime.as_ref().map(|_| "llama-server"),
                    "runtime": runtime, "note": note, "stats": null, "loaded": [],
                    "daemon_running": false,
                    "neural_backend": nano_infer::neural::BACKEND_ID,
                    "neural_runtime": nano_infer::neural::runtime_version(),
                })
            }
        };
        let human = match cmd {
            RuntimesCommand::List => {
                let mut out = tr!(m::RUNTIME_DIR, dir = v["runtime_dir"].as_str().unwrap_or("?"));
                out.push('\n');
                let empty = Vec::new();
                let list = v["runtimes"].as_array().unwrap_or(&empty);
                if list.is_empty() {
                    out.push_str(&tr!(m::NO_RUNTIME));
                    out.push('\n');
                }
                let active = tr!(m::ACTIVE);
                for r in list {
                    out.push_str(&format!(
                        "  {}{}  {}\n",
                        r["id"].as_str().unwrap_or("?"),
                        if v["active"] == r["id"] { active.as_str() } else { "" },
                        r["version"].as_str().unwrap_or("")
                    ));
                }
                out
            }
            RuntimesCommand::Status => {
                let mut t = Text::new();
                let none = tr!(ui::NONE);
                t.section(&tr!(m::SECTION_RUNTIME))
                    .kv(&tr!(m::BACKEND), v["local_backend"].as_str().unwrap_or(&none))
                    .kv(&tr!(m::RUNTIME), v["runtime"]["id"].as_str().unwrap_or("-"));
                // safetensors / .jng models: in-process, always available (no probe needed).
                t.kv(
                    "safetensors/.jng",
                    format!("{} ({})", nano_infer::neural::BACKEND_ID, nano_infer::neural::runtime_version()),
                );
                if let Some(n) = v["note"].as_str() {
                    t.kv(&tr!(m::NOTE), crate::i18n::localize_detail(n));
                }
                if v["daemon_running"] == false {
                    t.kv(&tr!(m::DAEMON), tr!(m::DAEMON_NOT_RUNNING));
                } else {
                    let loaded: Vec<&str> = v["loaded"]
                        .as_array()
                        .map(|a| a.iter().filter_map(|m| m["id"].as_str()).collect())
                        .unwrap_or_default();
                    t.kv(&tr!(m::LOADED_KEY), if loaded.is_empty() { tr!(ui::NONE) } else { loaded.join(", ") });
                    if let Some(s) = v["stats"].as_object() {
                        for (k, val) in s {
                            t.kv(k, val);
                        }
                    }
                }
                t.finish()
            }
        };
        Report::new(&v, human)
    })?
}
