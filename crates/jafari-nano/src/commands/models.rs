//! `models ...` and `runtimes ...`. Through the daemon when it runs (one registry view,
//! loads happen in the daemon), in-process otherwise. `models add` always imports in this
//! process: the file belongs to the invoking user, and the registry is shared (SQLite), so
//! a running daemon sees the new model at once.

use crate::cli::{ImportModeArg, ModelsAddArgs, ModelsCommand, RuntimesCommand, TierArg};
use crate::context::Context;
use crate::daemon::{self, from_client};
use crate::local::{self, to_json};
use crate::output::{Report, Text, opt_bytes};
use crate::rt;
use nano_core::{ModelId, NanoError, NanoResult, NeuralTier};
use nano_infer::{ImportMode, ImportOptions};
use serde_json::Value;
use std::time::Duration;

fn state_label(v: &Value) -> String {
    match v["state"].as_str() {
        Some("error") => format!("error: {}", v["detail"].as_str().unwrap_or("")),
        Some(s) => s.to_string(),
        None => "?".into(),
    }
}

fn render_list(models: &Value) -> String {
    let empty = Vec::new();
    let list = models["models"].as_array().unwrap_or(&empty);
    if list.is_empty() {
        return "no models registered (jafari-nano import <file.gguf | dir> or jafari-nano pull <model>)".into();
    }
    let mut out = format!("{:<32} {:<10} {:>10} {:<9} {}\n", "ID", "STATE", "SIZE", "TIER", "QUANT");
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
    t.section(spec["id"].as_str().unwrap_or("?"))
        .kv("name", spec["display_name"].as_str().unwrap_or(""))
        .kv("state", state_label(&d["state"]))
        .kv("path", d["record"]["path"].as_str().unwrap_or("-"))
        .kv("size", opt_bytes(spec["size_bytes"].as_u64(), "-"))
        .kv("architecture", spec["architecture"].as_str().unwrap_or("-"))
        .kv("quantization", spec["quantization"].as_str().unwrap_or("-"))
        .kv("context length", spec["context_length"].as_u64().map_or("-".into(), |v| v.to_string()))
        .kv("tier", spec["tier"].as_str().unwrap_or("-"))
        .kv("license", spec["license"]["id"].as_str().or(spec["license"]["name"].as_str()).unwrap_or("unknown"))
        .kv("license accepted", d["record"]["license_accepted"].as_bool().unwrap_or(false));
    if let Some(c) = d["compatibility"].as_object() {
        t.section("compatibility (estimate until measured)");
        for (k, v) in c {
            if v.is_string() || v.is_number() || v.is_boolean() {
                t.kv(k, v.to_string().trim_matches('"'));
            }
        }
    }
    if let Some(e) = d["compatibility_error"]["message"].as_str() {
        t.kv("compatibility", e);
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
        ..Default::default()
    };
    let rec = mgr.registry().add_local(&a.path, &opts)?;
    let mut human = format!(
        "added `{}` ({}, {})",
        rec.spec.id,
        rec.spec.quantization.as_deref().unwrap_or("?"),
        opt_bytes(rec.spec.size_bytes, "?")
    );
    if rec.check_license().is_err() {
        human.push_str(&format!("\nlicense needs acceptance: jafari-nano models accept-license {}", rec.spec.id));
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
        ModelsCommand::AcceptLicense { id } => {
            let mgr = local::registry_manager(&cfg)?;
            let id = ModelId::new(id.clone());
            mgr.registry().accept_license(&id, true)?;
            Report::new(
                &serde_json::json!({ "id": id, "license_accepted": true }),
                format!("license of `{id}` accepted"),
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
            let human = format!("removed `{id}`{}", if v["was_loaded"] == true { " (unloaded first)" } else { "" });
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
            let human = format!(
                "loaded `{id}` in {} ms (pid {})",
                r["load_ms"].as_u64().unwrap_or(0),
                r["pid"].as_u64().map_or("-".into(), |p| p.to_string())
            );
            Report::new(&r, human)
        }
        ModelsCommand::Unload { id } => {
            let v = c.unload_model(id).await.map_err(from_client)?;
            Report::new(&v, format!("unloaded `{id}`"))
        }
        _ => unreachable_cmd(),
    }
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
            Report::new(&serde_json::json!({ "removed": id, "was_loaded": false }), format!("removed `{id}`"))
        }
        ModelsCommand::Load { .. } | ModelsCommand::Unload { .. } => Err(NanoError::NotReady(
            "no daemon is running: start it with `jafari-nano serve` (a model loaded by a one-shot command \
             would be unloaded when the command exits; `run`/`chat` load models on demand)"
                .into(),
        )),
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
                    Err(e) => (None, Some(format!("no usable llama.cpp runtime: {e}"))),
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
                let mut out = format!("runtime dir: {}\n", v["runtime_dir"].as_str().unwrap_or("?"));
                let empty = Vec::new();
                let list = v["runtimes"].as_array().unwrap_or(&empty);
                if list.is_empty() {
                    out.push_str("no llama.cpp runtime found (see docs: install a pinned llama.cpp build)\n");
                }
                for r in list {
                    out.push_str(&format!(
                        "  {}{}  {}\n",
                        r["id"].as_str().unwrap_or("?"),
                        if v["active"] == r["id"] { " (active)" } else { "" },
                        r["version"].as_str().unwrap_or("")
                    ));
                }
                out
            }
            RuntimesCommand::Status => {
                let mut t = Text::new();
                t.section("runtime")
                    .kv("backend", v["local_backend"].as_str().unwrap_or("none"))
                    .kv("runtime", v["runtime"]["id"].as_str().unwrap_or("-"));
                // safetensors / .jng models: in-process, always available (no probe needed).
                t.kv(
                    "safetensors/.jng",
                    format!("{} ({})", nano_infer::neural::BACKEND_ID, nano_infer::neural::runtime_version()),
                );
                if let Some(n) = v["note"].as_str() {
                    t.kv("note", n);
                }
                if v["daemon_running"] == false {
                    t.kv("daemon", "not running (nothing loaded)");
                } else {
                    let loaded: Vec<&str> = v["loaded"]
                        .as_array()
                        .map(|a| a.iter().filter_map(|m| m["id"].as_str()).collect())
                        .unwrap_or_default();
                    t.kv("loaded", if loaded.is_empty() { "none".into() } else { loaded.join(", ") });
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
