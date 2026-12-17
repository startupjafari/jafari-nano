//! `logs`, `diagnose`, `api-keys`.

use crate::cli::{ApiKeysCommand, DiagnoseArgs, LogsArgs};
use crate::context::Context;
use crate::daemon;
use crate::i18n::catalog::{admin as m, ui};
use crate::local::to_json;
use crate::output::{Report, Text};
use crate::{err, tr};
use nano_api::KeyStore;
use nano_api::admin::{home_dir, log_path, redact, secret_name, tail};
use nano_core::{NanoError, NanoResult};
use serde_json::Value;
use std::io::{Read, Seek, SeekFrom, Write};
use std::time::Duration;

pub fn logs(ctx: &Context, args: &LogsArgs) -> NanoResult<Report> {
    let cfg = &ctx.config()?.config;
    let path = log_path(cfg);
    if !path.exists() {
        return Err(NanoError::NotFound { kind: "file", id: err!(m::LOG_OFF, path = path.display()) });
    }
    let (lines, mut pos) = tail(&path, args.lines)?;
    if !args.follow {
        let human = lines.join("\n");
        return Report::new(&serde_json::json!({ "file": path, "lines": lines }), human);
    }
    let mut out = std::io::stdout().lock();
    for l in &lines {
        let _ = writeln!(out, "{l}");
    }
    let _ = out.flush();
    drop(out);
    loop {
        std::thread::sleep(Duration::from_millis(500));
        let len = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        if len < pos {
            pos = 0; // rotated / truncated
        }
        if len > pos {
            let mut f = std::fs::File::open(&path)?;
            f.seek(SeekFrom::Start(pos))?;
            let mut buf = Vec::new();
            f.read_to_end(&mut buf)?;
            pos += buf.len() as u64;
            let mut out = std::io::stdout().lock();
            if out.write_all(&buf).and_then(|_| out.flush()).is_err() {
                return Ok(Report::empty());
            }
        }
    }
}

pub fn diagnose(ctx: &Context, args: &DiagnoseArgs) -> NanoResult<Report> {
    let cfg = ctx.config()?.config.clone();
    let home = home_dir();
    let doctor = crate::commands::doctor::run(ctx);
    let doctor = match &doctor {
        Ok(r) => serde_json::json!({ "exit_code": r.exit_code(), "report": r.json() }),
        Err(e) => serde_json::json!({ "error": e.to_body() }),
    };
    let status = crate::commands::serve::status(ctx);
    let daemon = match &status {
        Ok(r) => r.json().cloned().unwrap_or(Value::Null),
        Err(e) => serde_json::json!({ "error": e.to_body() }),
    };
    let env: serde_json::Map<String, Value> = std::env::vars()
        .filter(|(k, _)| k.starts_with("JAFARI_NANO_") || k.starts_with("JN_") || k.starts_with("NANO_"))
        .map(|(k, v)| {
            let v = if secret_name(&k) { "<redacted>".to_string() } else { v };
            (k, Value::String(v))
        })
        .collect();
    let log = log_path(&cfg);
    let recent_errors: Vec<String> = if log.exists() {
        tail(&log, 5000)?
            .0
            .into_iter()
            .filter(|l| l.contains("ERROR") || l.contains("WARN") || l.contains("\"level\":\"ERROR\""))
            .rev()
            .take(200)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect()
    } else {
        Vec::new()
    };
    let mut bundle = serde_json::json!({
        "generated_at": std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs()),
        "version": nano_core::VERSION,
        "config_file": ctx.config()?.file,
        "config": to_json(&cfg)?,
        "environment": env,
        "doctor": doctor,
        "daemon": daemon,
        "log_file": log.exists().then_some(&log),
        "recent_errors": recent_errors,
        "redaction": format!("{}; API keys are never read", nano_api::admin::REDACTION),
    });
    redact(&mut bundle, home.as_deref());
    let out = args.out.clone().unwrap_or_else(|| {
        cfg.data_dir().join(format!("diagnose-{}.json", bundle["generated_at"].as_u64().unwrap_or(0)))
    });
    if let Some(dir) = out.parent()
        && !dir.as_os_str().is_empty()
    {
        std::fs::create_dir_all(dir)?;
    }
    let body = serde_json::to_vec_pretty(&bundle).map_err(|e| NanoError::Internal(e.to_string()))?;
    daemon::write_private(&out, &body)?;
    let mut t = Text::new();
    t.section(&tr!(m::SECTION_BUNDLE))
        .kv(&tr!(m::FILE), out.display())
        .kv(&tr!(m::SIZE), crate::output::bytes(body.len() as u64))
        .kv(&tr!(m::DAEMON_RUNNING), ui::yes_no(bundle["daemon"]["running"].as_bool().unwrap_or(false)))
        .kv(&tr!(m::RECENT_ERRORS), bundle["recent_errors"].as_array().map_or(0, |a| a.len()))
        .line(tr!(m::REVIEW));
    Report::new(
        &serde_json::json!({ "file": out, "bytes": body.len(), "sections": ["config", "environment", "doctor", "daemon", "recent_errors"] }),
        t.finish(),
    )
}

pub fn api_keys(ctx: &Context, cmd: &ApiKeysCommand) -> NanoResult<Report> {
    let cfg = &ctx.config()?.config;
    let store = KeyStore::for_config(cfg);
    match cmd {
        ApiKeysCommand::Create { name, tenant, admin } => {
            let created = store.create_with(name, tenant.as_deref(), *admin)?;
            let mut t = Text::new();
            t.section(&tr!(m::KEY_CREATED))
                .kv("id", &created.info.id)
                .kv(&tr!(m::TENANT), &created.info.tenant)
                .kv(&tr!(m::ADMIN), ui::yes_no(created.info.admin))
                .kv(&tr!(m::KEY), &created.key)
                .line(format!("\n{}", tr!(m::USE_IT, env = daemon::KEY_ENV)));
            if !cfg.api.require_auth {
                t.line(tr!(m::AUTH_OFF));
            }
            Report::new(&created, t.finish())
        }
        ApiKeysCommand::List => {
            let keys = store.list()?;
            let mut human = String::new();
            if keys.is_empty() {
                human.push_str(&tr!(m::NO_KEYS));
                human.push('\n');
            }
            for k in &keys {
                human.push_str(&format!(
                    "{:<12} {:<20} tenant={:<12} {}{}\n",
                    k.id,
                    k.name,
                    k.tenant,
                    if k.revoked_at.is_some() { tr!(m::REVOKED_STATE) } else { tr!(m::ACTIVE_STATE) },
                    if k.admin { format!(" {}", tr!(m::ADMIN)) } else { String::new() }
                ));
            }
            Report::new(&serde_json::json!({ "file": store.path(), "keys": keys }), human)
        }
        ApiKeysCommand::Revoke { id } => {
            let k = store.revoke(id)?;
            Report::new(&k, tr!(m::REVOKED, id = k.id, name = k.name))
        }
    }
}
