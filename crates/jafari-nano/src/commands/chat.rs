//! `run` and `chat`. Through the daemon when one is running (the model stays loaded there
//! and is never loaded twice); otherwise in this process, unloading on exit. Ctrl-C cancels
//! the answer being generated (the daemon stops the runtime when the stream closes).

use crate::cli::{ChatArgs, GenArgs, ModeArg, RunArgs};
use crate::context::Context;
use crate::daemon::{self, from_client};
use crate::local;
use crate::output::{Report, emit_line};
use crate::rt;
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
            Target::Daemon { address, .. } => format!("daemon {address}"),
            Target::Local(_) => "in-process".into(),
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

async fn ask(
    target: &Target,
    cfg: &NanoConfig,
    messages: &[ChatMessage],
    args: &GenArgs,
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
            let last = last.ok_or_else(|| NanoError::Internal("stream ended without a final chunk".into()))?;
            let nano = last.nano.clone().unwrap_or(Value::Null);
            if let Some(final_text) = nano["final_output"].as_str() {
                text = final_text.to_string();
            }
            Ok(Answer {
                text,
                model: Some(last.model.clone()),
                request_id,
                via: format!("daemon {address}"),
                finish_reason: last.finish_reason().map(str::to_string),
                provenance: nano["provenance"].clone(),
                stats: nano["stats"].clone(),
                citations: nano["citations"].clone(),
            })
        }
        Target::Local(services) => {
            let engine = services.engine().cloned().ok_or_else(|| NanoError::Unsupported("no engine".into()))?;
            let req = Request {
                id: RequestId::new(request_id.clone()),
                tenant: TenantId::local(),
                session: None,
                messages: messages
                    .iter()
                    .map(|m| Message {
                        role: match m.role.as_str() {
                            "system" => Role::System,
                            "assistant" => Role::Assistant,
                            _ => Role::User,
                        },
                        content: m.content.clone(),
                    })
                    .collect(),
                mode: args.mode.map(mode).unwrap_or(cfg.engine.default_mode),
                overrides: BudgetOverrides { max_output_tokens: args.max_tokens, ..Default::default() },
                model: args.model.clone().map(ModelId::new),
                force_route: None,
                collections: args.collections.clone(),
                stream: true,
                use_memory: false,
            };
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
                via: "in-process".into(),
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
    let mut out = String::from("\n--\n");
    out.push_str(&format!(
        "route:       {} (executor {}{})\n",
        p["route"].as_str().unwrap_or("?"),
        p["executor"].as_str().unwrap_or("?"),
        p["model"].as_str().map(|m| format!(", model {m}")).unwrap_or_default()
    ));
    match p["decision"].as_object() {
        Some(d) => {
            out.push_str(&format!(
                "decision:    {} (class {}, confidence {}, by {})\n",
                d.get("route").and_then(|v| v.as_str()).unwrap_or("?"),
                d.get("class").map(|v| v.to_string()).unwrap_or_default().trim_matches('"'),
                d.get("confidence").and_then(|v| v.as_f64()).map_or("?".into(), |c| format!("{c:.2}")),
                d.get("decided_by").and_then(|v| v.as_str()).unwrap_or("?"),
            ));
            if let Some(reasons) = d.get("reasons").and_then(|r| r.as_array()) {
                for r in reasons {
                    out.push_str(&format!("  reason:    {}\n", r.as_str().unwrap_or("")));
                }
            }
        }
        None if p["cache_layer"].is_string() => {
            out.push_str("decision:    none (answered from the cache before routing)\n")
        }
        None => out.push_str("decision:    none (no router attached; model pinned)\n"),
    }
    if let Some(cl) = p["cache_layer"].as_str() {
        out.push_str(&format!("cache:       {cl} hit\n"));
    }
    for e in p["escalations"].as_array().into_iter().flatten() {
        out.push_str(&format!(
            "escalation:  {} -> {} ({})\n",
            e["from"].as_str().unwrap_or("?"),
            e["to"].as_str().unwrap_or("?"),
            e["reason"].as_str().unwrap_or("")
        ));
    }
    if p["degraded"] == true {
        out.push_str("degraded:    yes (resource pressure)\n");
    }
    let f = |v: &Value| v.as_f64().map_or("-".to_string(), |x| format!("{x:.0} ms"));
    out.push_str(&format!(
        "stats:       total {}, ttft {}, {} prompt + {} completion tokens{}\n",
        f(&s["total_ms"]),
        f(&s["ttft_ms"]),
        s["prompt_tokens"].as_u64().unwrap_or(0),
        s["completion_tokens"].as_u64().unwrap_or(0),
        s["decode_tokens_per_s"].as_f64().map(|t| format!(", {t:.1} tok/s")).unwrap_or_default()
    ));
    out.push_str(&format!("via:         {}\n", a.via));
    out
}

pub fn run(ctx: &Context, args: &RunArgs) -> NanoResult<Report> {
    let cfg = ctx.config()?.config.clone();
    if args.text.trim().is_empty() {
        return Err(NanoError::InvalidInput("the request text is empty".into()));
    }
    let json = ctx.json;
    rt::block_on(async move {
        let target = Target::open(&cfg, &args.gen_args).await?;
        let printer = Printer { enabled: args.stream, json };
        let res = ask(&target, &cfg, &[ChatMessage::new("user", args.text.clone())], &args.gen_args, &printer).await;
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
    rt::block_on(async move {
        let target = Target::open(&cfg, &args.gen_args).await?;
        if !json {
            eprintln!(
                "jafari-nano chat ({}, model {}). /reset clears the history, /exit or Ctrl-D quits, Ctrl-C cancels an answer.",
                target.via(),
                args.gen_args.model.as_deref().unwrap_or("auto")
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
                            println!("(history cleared)");
                        }
                        continue;
                    }
                    _ => {}
                }
                history.push(ChatMessage::new("user", text.to_string()));
                match ask(&target, &cfg, &history, &args.gen_args, &printer).await {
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
                        history.pop();
                        if json {
                            emit_line(&serde_json::json!({ "cancelled": true }), "", true)?;
                        } else {
                            println!("\n(cancelled)");
                        }
                    }
                    Err(e) => {
                        history.pop();
                        crate::output::print_error(&e, json);
                    }
                }
            }
            Ok(())
        }
        .await;
        target.close().await;
        result?;
        if json {
            return Ok(Report::empty());
        }
        Report::new(&serde_json::json!({ "turns": turns }), String::new())
    })?
}
