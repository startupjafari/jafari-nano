//! `run` and `chat`. Through the daemon when one is running (the model stays loaded there
//! and is never loaded twice); otherwise in this process, unloading on exit. Ctrl-C cancels
//! the answer being generated (the daemon stops the runtime when the stream closes).

use crate::cli::{ChatArgs, GenArgs, ModeArg, RunArgs};
use crate::context::Context;
use crate::daemon::{self, from_client};
use crate::i18n::catalog::chat as m;
use crate::local;
use crate::output::{Report, emit_line};
use crate::rt;
use crate::{err, tr, tr_en};
use futures_util::StreamExt;
use nano_api::Services;
use nano_client::{ChatMessage, ChatRequest, NanoClient, NanoOptions};
use nano_core::{
    BudgetOverrides, CancellationToken, Message, Mode, ModelId, NanoConfig, NanoError, NanoResult, Request, RequestId,
    Role, TenantId,
};
use serde::Serialize;
use serde_json::Value;
use std::io::Write;
use std::sync::Arc;

enum Target {
    Daemon { client: NanoClient, address: String },
    Local(Arc<Services>),
}

impl Target {
    async fn open(cfg: &NanoConfig, args: &GenArgs) -> NanoResult<Target> {
        if !args.local
            && let Some((client, info)) = daemon::connect(cfg).await?
        {
            let address = info.map_or_else(|| client.base_url().to_string(), |i| i.address);
            return Ok(Target::Daemon { client, address });
        }
        Ok(Target::Local(local::services(cfg.clone())?))
    }

    fn via(&self) -> String {
        match self {
            Target::Daemon { address, .. } => tr!(m::VIA_DAEMON, address = address),
            Target::Local(_) => tr!(m::VIA_LOCAL),
        }
    }

    async fn close(self) {
        if let Target::Local(s) = self {
            s.shutdown().await;
        }
    }
}

/// What one answer produced (both modes).
#[derive(Debug, Serialize)]
struct Answer {
    text: String,
    model: Option<String>,
    request_id: String,
    via: String,
    finish_reason: Option<String>,
    provenance: Value,
    stats: Value,
    citations: Value,
}

fn mode_str(m: ModeArg) -> &'static str {
    match m {
        ModeArg::Fast => "fast",
        ModeArg::Standard => "standard",
        ModeArg::Deep => "deep",
    }
}

fn mode(m: ModeArg) -> Mode {
    match m {
        ModeArg::Fast => Mode::Fast,
        ModeArg::Standard => Mode::Standard,
        ModeArg::Deep => Mode::Deep,
    }
}

/// `data:` URLs of the `--image` files (format checked by signature here, everything else by
/// the server or [`nano_api::vision::prepare`]).
fn image_urls(paths: &[std::path::PathBuf]) -> NanoResult<Vec<String>> {
    paths
        .iter()
        .map(|p| {
            let path = p.display().to_string();
            let bytes = std::fs::read(p)
                .map_err(|e| NanoError::InvalidInput(err!(m::IMAGE_UNREADABLE, path = path, error = e)))?;
            nano_client::image_data_url(&bytes)
                .ok_or_else(|| NanoError::InvalidInput(err!(m::IMAGE_FORMAT, path = path)))
        })
        .collect()
}

/// An API error of the in-process path; a `vision.*` reason is shown in the user's language.
fn api_error(e: nano_api::error::ApiError) -> NanoError {
    match &e.reason {
        Some(r) => {
            let localized =
                serde_json::to_value(r).map_or_else(|_| r.message.clone(), |v| crate::commands::reasons::text(&v));
            NanoError::InvalidInput(crate::i18n::remember(r.message.clone(), localized))
        }
        None => e.error,
    }
}

/// Engine messages of the in-process path: images validated and re-encoded like the API does.
fn local_messages(cfg: &NanoConfig, messages: &[ChatMessage]) -> NanoResult<Vec<Message>> {
    let limits = nano_api::vision::ImageLimits::from(&cfg.vision);
    messages
        .iter()
        .map(|m| {
            let images = m
                .images
                .iter()
                .map(|url| {
                    let bytes = nano_api::vision::parse_data_url(url, limits.max_bytes).map_err(api_error)?;
                    nano_api::vision::prepare(&bytes, &limits).map(|(part, _)| part).map_err(api_error)
                })
                .collect::<NanoResult<Vec<_>>>()?;
            Ok(Message {
                role: match m.role.as_str() {
                    "system" => Role::System,
                    "assistant" => Role::Assistant,
                    _ => Role::User,
                },
                content: m.content.clone(),
                images,
            })
        })
        .collect()
}

fn new_request_id() -> String {
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.subsec_nanos());
    format!("cli-{}-{nanos:x}", std::process::id())
}

/// Prints deltas as they arrive (human: raw text; `--json`: NDJSON `{"delta": ...}`).
struct Printer {
    enabled: bool,
    json: bool,
}

impl Printer {
    fn delta(&self, t: &str) -> NanoResult<()> {
        if !self.enabled || t.is_empty() {
            return Ok(());
        }
        if self.json {
            emit_line(&serde_json::json!({ "delta": t }), "", true)
        } else {
            let mut out = std::io::stdout().lock();
            out.write_all(t.as_bytes()).and_then(|_| out.flush()).map_err(|_| NanoError::Cancelled)
        }
    }
}

/// Upload the `--attach` files as chat attachments; returns their ids. A failure deletes
/// the ones already uploaded.
async fn attach_files(target: &Target, cfg: &NanoConfig, args: &GenArgs, json: bool) -> NanoResult<Vec<String>> {
    let mut ids = Vec::new();
    for p in &args.attach {
        match attach_one(target, cfg, args, p, json).await {
            Ok(id) => ids.push(id),
            Err(e) => {
                detach(target, &ids).await;
                return Err(e);
            }
        }
    }
    Ok(ids)
}

async fn attach_one(
    target: &Target,
    cfg: &NanoConfig,
    args: &GenArgs,
    path: &std::path::Path,
    json: bool,
) -> NanoResult<String> {
    let shown = path.display().to_string();
    let meta = std::fs::metadata(path)
        .ok()
        .filter(|m| m.is_file())
        .ok_or_else(|| NanoError::InvalidInput(err!(m::ATTACH_NOT_FILE, path = shown)))?;
    let limit = cfg.knowledge.max_file_mb.saturating_mul(1024 * 1024);
    if meta.len() > limit {
        return Err(NanoError::ResourceExhausted(err!(
            m::ATTACH_TOO_LARGE,
            path = shown,
            size = meta.len(),
            limit = limit
        )));
    }
    let bytes = std::fs::read(path)?;
    let name = path.file_name().map_or_else(|| "file".to_string(), |n| n.to_string_lossy().into_owned());
    let info: Value = match target {
        Target::Daemon { client, .. } => {
            client.upload_attachment(&name, bytes, args.mode.map(mode_str)).await.map_err(from_client)?
        }
        Target::Local(services) => {
            let mode = args.mode.map(mode).unwrap_or(cfg.engine.default_mode);
            local::to_json(&nano_api::attachments::upload(services, &TenantId::local(), &name, bytes, mode).await?)?
        }
    };
    let id = info["id"].as_str().ok_or_else(|| NanoError::Internal("attachment upload returned no id".into()))?;
    if !json {
        let kind = if info["kind"] == "inline" { tr!(m::KIND_INLINE) } else { tr!(m::KIND_INDEXED) };
        let tokens = info["tokens"].as_u64().unwrap_or(0);
        eprintln!("{}", tr!(m::ATTACHED, name = info["name"].as_str().unwrap_or(&name), tokens = tokens, kind = kind));
    }
    Ok(id.to_string())
}

/// Delete the attachments of this run (best effort: they expire anyway).
async fn detach(target: &Target, ids: &[String]) {
    for id in ids {
        let r = match target {
            Target::Daemon { client, .. } => client.delete_attachment(id).await.map(|_| ()).map_err(from_client),
            Target::Local(services) => {
                nano_api::attachments::delete(services, &TenantId::local(), id).await.map(|_| ())
            }
        };
        if let Err(e) = r {
            tracing::debug!(error = %e, id, "attachment not deleted");
        }
    }
}

async fn ask(
    target: &Target,
    cfg: &NanoConfig,
    messages: &[ChatMessage],
    args: &GenArgs,
    attachments: &[String],
    printer: &Printer,
) -> NanoResult<Answer> {
    let request_id = new_request_id();
    let ctrl_c = tokio::signal::ctrl_c();
    tokio::pin!(ctrl_c);
    match target {
        Target::Daemon { client, address } => {
            let req = ChatRequest {
                model: args.model.clone().unwrap_or_else(|| "auto".into()),
                messages: messages.to_vec(),
                stream: true,
                stream_options: None,
                max_tokens: args.max_tokens,
                nano: NanoOptions {
                    mode: args.mode.map(|m| mode_str(m).to_string()),
                    collections: args.collections.clone(),
                    attachments: attachments.to_vec(),
                    ..Default::default()
                },
            };
            let mut stream = client.chat_stream(&req, Some(&request_id)).await.map_err(from_client)?;
            let mut text = String::new();
            let mut last = None;
            loop {
                tokio::select! {
                    ev = stream.next() => match ev {
                        None => break,
                        Some(Err(e)) => return Err(from_client(e)),
                        Some(Ok(chunk)) => {
                            if let Some(t) = chunk.delta_text() {
                                text.push_str(t);
                                printer.delta(t)?;
                            }
                            if chunk.finish_reason().is_some() {
                                last = Some(chunk);
                            }
                        }
                    },
                    _ = &mut ctrl_c => {
                        // Closing the stream cancels the generation in the daemon.
                        drop(stream);
                        return Err(NanoError::Cancelled);
                    }
                }
            }
            let last = last.ok_or_else(|| NanoError::Internal(err!(m::NO_FINAL_CHUNK)))?;
            let nano = last.nano.clone().unwrap_or(Value::Null);
            if let Some(final_text) = nano["final_output"].as_str() {
                text = final_text.to_string();
            }
            Ok(Answer {
                text,
                model: Some(last.model.clone()),
                request_id,
                via: tr_en!(m::VIA_DAEMON, address = address),
                finish_reason: last.finish_reason().map(str::to_string),
                provenance: nano["provenance"].clone(),
                stats: nano["stats"].clone(),
                citations: nano["citations"].clone(),
            })
        }
        Target::Local(services) => {
            let engine = services.engine().cloned().ok_or_else(|| NanoError::Unsupported(err!(m::NO_ENGINE)))?;
            let messages = local_messages(cfg, messages)?;
            let mode = args.mode.map(mode).unwrap_or(cfg.engine.default_mode);
            let mut model = args.model.clone().filter(|m| m != "auto").map(ModelId::new);
            if messages.iter().any(|m| !m.images.is_empty()) {
                model = Some(nano_api::vision::choose_model(&services.models, model, mode).map_err(api_error)?);
            }
            let mut req = Request {
                id: RequestId::new(request_id.clone()),
                tenant: TenantId::local(),
                session: None,
                messages,
                mode,
                overrides: BudgetOverrides { max_output_tokens: args.max_tokens, ..Default::default() },
                model,
                force_route: None,
                collections: args.collections.clone(),
                stream: true,
                use_memory: false,
                attachments: Vec::new(),
            };
            nano_api::attachments::resolve(services, &mut req, attachments).await?;
            let cancel = CancellationToken::new();
            let (tx, mut rx) = tokio::sync::mpsc::channel::<String>(64);
            let task = tokio::spawn({
                let cancel = cancel.clone();
                async move { engine.execute(req, Some(tx), cancel).await }
            });
            let mut streamed = String::new();
            loop {
                tokio::select! {
                    t = rx.recv() => match t {
                        Some(t) => {
                            streamed.push_str(&t);
                            printer.delta(&t)?;
                        }
                        None => break,
                    },
                    _ = &mut ctrl_c => {
                        cancel.cancel();
                        let _ = task.await;
                        return Err(NanoError::Cancelled);
                    }
                }
            }
            let resp = task.await.map_err(|e| NanoError::Internal(format!("engine task: {e}")))??;
            let full = resp.text();
            // Routes that do not stream deliver the answer at the end.
            if let Some(rest) = full.strip_prefix(streamed.as_str()) {
                printer.delta(rest)?;
            }
            Ok(Answer {
                text: full,
                model: resp.provenance.model.as_ref().map(|m| m.0.clone()),
                request_id,
                via: tr_en!(m::VIA_LOCAL),
                finish_reason: resp.finish_reason.map(|f| {
                    match f {
                        nano_core::FinishReason::Stop => "stop",
                        nano_core::FinishReason::Length => "length",
                        nano_core::FinishReason::Cancelled => "cancelled",
                    }
                    .to_string()
                }),
                provenance: local::to_json(&resp.provenance)?,
                stats: local::to_json(&resp.stats)?,
                citations: local::to_json(&resp.citations)?,
            })
        }
    }
}

fn explain(a: &Answer) -> String {
    let p = &a.provenance;
    let s = &a.stats;
    let mut rows: Vec<(String, String)> = Vec::new();
    rows.push((
        tr!(m::ROUTE),
        tr!(
            m::ROUTE_VALUE,
            route = p["route"].as_str().unwrap_or("?"),
            executor = p["executor"].as_str().unwrap_or("?"),
            model = p["model"].as_str().map(|x| tr!(m::ROUTE_MODEL, model = x)).unwrap_or_default()
        ),
    ));
    match p["decision"].as_object() {
        Some(d) => {
            rows.push((
                tr!(m::DECISION),
                tr!(
                    m::DECISION_VALUE,
                    route = d.get("route").and_then(|v| v.as_str()).unwrap_or("?"),
                    class = d.get("class").map(|v| v.to_string()).unwrap_or_default().trim_matches('"'),
                    confidence = d.get("confidence").and_then(|v| v.as_f64()).map_or("?".into(), |c| format!("{c:.2}")),
                    by = d.get("decided_by").and_then(|v| v.as_str()).unwrap_or("?")
                ),
            ));
            if let Some(reasons) = d.get("reasons").and_then(|r| r.as_array()) {
                for r in reasons {
                    rows.push((format!("  {}", tr!(m::REASON)), r.as_str().unwrap_or("").to_string()));
                }
            }
        }
        None if p["cache_layer"].is_string() => rows.push((tr!(m::DECISION), tr!(m::DECISION_CACHE))),
        None => rows.push((tr!(m::DECISION), tr!(m::DECISION_PINNED))),
    }
    if let Some(cl) = p["cache_layer"].as_str() {
        rows.push((tr!(m::CACHE), tr!(m::CACHE_HIT, layer = cl)));
    }
    for e in p["escalations"].as_array().into_iter().flatten() {
        rows.push((
            tr!(m::ESCALATION),
            format!(
                "{} -> {} ({})",
                e["from"].as_str().unwrap_or("?"),
                e["to"].as_str().unwrap_or("?"),
                e["reason"].as_str().unwrap_or("")
            ),
        ));
    }
    if p["degraded"] == true {
        rows.push((tr!(m::DEGRADED), tr!(m::DEGRADED_YES)));
    }
    let f =
        |v: &Value| v.as_f64().map_or("-".to_string(), |x| tr!(crate::i18n::catalog::ui::MS, n = format!("{x:.0}")));
    rows.push((
        tr!(m::STATS),
        tr!(
            m::STATS_VALUE,
            total = f(&s["total_ms"]),
            ttft = f(&s["ttft_ms"]),
            prompt = s["prompt_tokens"].as_u64().unwrap_or(0),
            completion = s["completion_tokens"].as_u64().unwrap_or(0),
            speed =
                s["decode_tokens_per_s"].as_f64().map(|t| tr!(m::SPEED, value = format!("{t:.1}"))).unwrap_or_default()
        ),
    ));
    rows.push((tr!(m::VIA), a.via.clone()));
    // Labels are aligned to the longest one (translations differ in length).
    let w = rows.iter().map(|(k, _)| k.chars().count() + 1).max().unwrap_or(0).max(12);
    let mut out = String::from("\n--\n");
    for (k, v) in rows {
        out.push_str(&format!("{:<w$} {v}\n", format!("{k}:")));
    }
    out
}

pub fn run(ctx: &Context, args: &RunArgs) -> NanoResult<Report> {
    let cfg = ctx.config()?.config.clone();
    if args.text.trim().is_empty() {
        return Err(NanoError::InvalidInput(err!(m::EMPTY_REQUEST)));
    }
    let json = ctx.json;
    let images = image_urls(&args.gen_args.images)?;
    rt::block_on(async move {
        let target = Target::open(&cfg, &args.gen_args).await?;
        let printer = Printer { enabled: args.stream, json };
        let res = match attach_files(&target, &cfg, &args.gen_args, json).await {
            Ok(ids) => {
                let msg = [ChatMessage::user_with_images(args.text.clone(), images)];
                let r = ask(&target, &cfg, &msg, &args.gen_args, &ids, &printer).await;
                detach(&target, &ids).await;
                r
            }
            Err(e) => Err(e),
        };
        target.close().await;
        let answer = res?;
        let mut human = if args.stream { String::new() } else { answer.text.clone() };
        if args.stream && !json {
            println!();
        }
        if args.explain {
            human.push_str(&explain(&answer));
        }
        if human.is_empty() {
            // Streamed answer already printed; keep stdout as it is.
            return Ok(Report::empty());
        }
        Report::new(&answer, human)
    })?
}

/// Read stdin lines on a thread (stdin is blocking) and hand them to the async loop.
fn stdin_lines() -> tokio::sync::mpsc::Receiver<String> {
    let (tx, rx) = tokio::sync::mpsc::channel(4);
    std::thread::spawn(move || {
        let stdin = std::io::stdin();
        let mut line = String::new();
        loop {
            line.clear();
            match stdin.read_line(&mut line) {
                Ok(0) | Err(_) => break,
                Ok(_) => {
                    if tx.blocking_send(line.trim_end_matches(['\n', '\r']).to_string()).is_err() {
                        break;
                    }
                }
            }
        }
    });
    rx
}

pub fn chat(ctx: &Context, args: &ChatArgs) -> NanoResult<Report> {
    let cfg = ctx.config()?.config.clone();
    let json = ctx.json;
    // `--image` files go with the first message (they stay in the history after it).
    let mut images = image_urls(&args.gen_args.images)?;
    rt::block_on(async move {
        let target = Target::open(&cfg, &args.gen_args).await?;
        let attachments = match attach_files(&target, &cfg, &args.gen_args, json).await {
            Ok(ids) => ids,
            Err(e) => {
                target.close().await;
                return Err(e);
            }
        };
        if !json {
            eprintln!(
                "{}",
                tr!(m::BANNER, via = target.via(), model = args.gen_args.model.as_deref().unwrap_or("auto"))
            );
        }
        let mut history: Vec<ChatMessage> = Vec::new();
        if let Some(s) = &args.system {
            history.push(ChatMessage::new("system", s.clone()));
        }
        let mut lines = stdin_lines();
        let printer = Printer { enabled: true, json };
        let mut turns = 0u32;
        let result: NanoResult<()> = async {
            loop {
                if !json {
                    print!("> ");
                    let _ = std::io::stdout().flush();
                }
                let line = tokio::select! {
                    l = lines.recv() => l,
                    _ = tokio::signal::ctrl_c() => None,
                };
                let Some(line) = line else { break };
                let text = line.trim();
                match text {
                    "" => continue,
                    "/exit" | "/quit" => break,
                    "/reset" => {
                        history.retain(|m| m.role == "system");
                        if !json {
                            println!("{}", tr!(m::HISTORY_CLEARED));
                        }
                        continue;
                    }
                    _ => {}
                }
                history.push(ChatMessage::user_with_images(text.to_string(), std::mem::take(&mut images)));
                match ask(&target, &cfg, &history, &args.gen_args, &attachments, &printer).await {
                    Ok(a) => {
                        turns += 1;
                        if json {
                            emit_line(&a, "", true)?;
                        } else {
                            println!();
                        }
                        history.push(ChatMessage::new("assistant", a.text));
                    }
                    Err(NanoError::Cancelled) => {
                        // The images go with the next message again.
                        images = history.pop().map(|m| m.images).unwrap_or_default();
                        if json {
                            emit_line(&serde_json::json!({ "cancelled": true }), "", true)?;
                        } else {
                            println!("\n{}", tr!(m::CANCELLED));
                        }
                    }
                    Err(e) => {
                        images = history.pop().map(|m| m.images).unwrap_or_default();
                        crate::output::print_error(&e, json);
                    }
                }
            }
            Ok(())
        }
        .await;
        detach(&target, &attachments).await;
        target.close().await;
        result?;
        if json {
            return Ok(Report::empty());
        }
        Report::new(&serde_json::json!({ "turns": turns }), String::new())
    })?
}
