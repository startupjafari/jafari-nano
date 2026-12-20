//! `agents`: the agents of the running daemon (docs/platform/agents-mcp.md §3) — list, show,
//! run, runs; create/update/delete for an admin key (the daemon refuses other keys, the
//! error is passed through).
//!
//! Daemon only: agents, their tools and runs live in the daemon (`nano.db`), like
//! downloads. `agents run` streams the run (`POST /api/v1/agents/{id}/runs`, SSE): tool
//! calls, results and the footer go to stderr, the answer to stdout as it is generated, so
//! `ANSWER=$(jafari-nano agents run calculator "…")` captures only the answer. Ctrl-C
//! cancels the run (`POST …/runs/{run}/cancel`, then the stream is closed, which cancels it
//! as well). `--json` (and `--no-stream`) waits for the finished run instead.
//!
//! The API has no per-run model: a run uses the agent's model (or the daemon's pick when it
//! is `auto`); `agents update ID --model M` changes it.

use crate::cli::{AgentFields, AgentRunArgs, AgentsCommand};
use crate::context::Context;
use crate::daemon::{self, from_client};
use crate::i18n::catalog::{agents as m, daemon as dm, ui};
use crate::output::{Report, Text};
use crate::rt;
use crate::{err, tr};
use futures_util::{FutureExt, StreamExt};
use nano_client::{ClientError, NanoClient};
use nano_core::{NanoConfig, NanoError, NanoResult};
use serde_json::{Map, Value, json};
use std::io::Write;
use std::path::Path;
use std::time::Duration;

/// Tool arguments and results are shown up to this many characters.
const CLIP_CHARS: usize = 160;
/// Task previews in the run list.
const INPUT_PREVIEW_CHARS: usize = 48;
/// `--system-prompt-file` is read up to this size (the daemon allows 8000 characters).
const MAX_PROMPT_FILE_BYTES: u64 = 64 * 1024;

pub fn run(ctx: &Context, cmd: &AgentsCommand) -> NanoResult<Report> {
    let cfg = ctx.config()?.config.clone();
    let json = ctx.json;
    rt::block_on(async move {
        let c = connect(&cfg).await?;
        match cmd {
            AgentsCommand::List => {
                let v = c.agents().await.map_err(from_client)?;
                Report::new(&v, render_list(&v))
            }
            AgentsCommand::Show { id } => {
                let v = c.agent(id).await.map_err(from_client)?;
                Report::new(&v, render_agent(&v))
            }
            AgentsCommand::Run(a) => run_agent(&c, a, json).await,
            AgentsCommand::Runs { id, run: None, limit } => {
                let mut v = c.agent_runs(id).await.map_err(from_client)?;
                if let Some(list) = v["runs"].as_array_mut() {
                    list.truncate(*limit as usize);
                }
                Report::new(&v, render_runs(id, &v))
            }
            AgentsCommand::Runs { id, run: Some(run), .. } => {
                let v = c.agent_run(id, run).await.map_err(from_client)?;
                Report::new(&v, render_stored_run(&v))
            }
            AgentsCommand::Create(a) => {
                let mut body = fields_body(&a.fields)?;
                body.insert("name".into(), json!(a.name));
                if let Some(id) = &a.id {
                    body.insert("id".into(), json!(id));
                }
                let v = c.create_agent(&Value::Object(body)).await.map_err(from_client)?;
                let human =
                    format!("{}\n\n{}", tr!(m::CREATED, id = v["id"].as_str().unwrap_or("?")), render_agent(&v));
                Report::new(&v, human)
            }
            AgentsCommand::Update(a) => {
                let mut body = fields_body(&a.fields)?;
                if let Some(n) = &a.name {
                    body.insert("name".into(), json!(n));
                }
                if body.is_empty() {
                    return Err(NanoError::InvalidInput(err!(m::NOTHING_TO_CHANGE)));
                }
                let v = c.update_agent(&a.id, &Value::Object(body)).await.map_err(from_client)?;
                Report::new(&v, format!("{}\n\n{}", tr!(m::UPDATED, id = a.id), render_agent(&v)))
            }
            AgentsCommand::Delete { id } => {
                let v = c.delete_agent(id).await.map_err(from_client)?;
                Report::new(&v, tr!(m::DELETED, id = id))
            }
        }
    })?
}

async fn connect(cfg: &NanoConfig) -> NanoResult<NanoClient> {
    daemon::connect(cfg)
        .await?
        .map(|(c, _)| c)
        .ok_or_else(|| NanoError::NotReady(err!(dm::NEED_DAEMON, what = tr!(dm::WHAT_AGENTS))))
}

// ------------------------------------------------------------------ create / update

/// The JSON fields of `agents create|update` (only those given).
fn fields_body(f: &AgentFields) -> NanoResult<Map<String, Value>> {
    let mut b = Map::new();
    if let Some(d) = &f.description {
        b.insert("description".into(), json!(d));
    }
    if let Some(model) = &f.model {
        let model = model.trim();
        // `auto` (or empty) = the daemon picks a chat model when a run starts.
        let v = if model.is_empty() || model == "auto" { Value::Null } else { json!(model) };
        b.insert("model".into(), v);
    }
    let prompt = match (&f.system_prompt, &f.system_prompt_file) {
        (Some(p), _) => Some(p.clone()),
        (None, Some(path)) => Some(read_prompt(path)?),
        (None, None) => None,
    };
    if let Some(p) = prompt {
        b.insert("system_prompt".into(), json!(p));
    }
    if let Some(tools) = &f.tools {
        let tools: Vec<&str> = tools.iter().map(|t| t.trim()).filter(|t| !t.is_empty()).collect();
        b.insert("tools".into(), json!(tools));
    }
    if let Some(s) = f.max_steps {
        b.insert("max_steps".into(), json!(s));
    }
    if let Some(t) = f.temperature {
        b.insert("temperature".into(), json!(t));
    }
    Ok(b)
}

fn read_prompt(path: &Path) -> NanoResult<String> {
    let unreadable = |e: &dyn std::fmt::Display| {
        NanoError::InvalidInput(err!(m::PROMPT_FILE_UNREADABLE, path = path.display(), error = e))
    };
    let meta = std::fs::metadata(path).map_err(|e| unreadable(&e))?;
    if meta.len() > MAX_PROMPT_FILE_BYTES {
        return Err(NanoError::InvalidInput(err!(
            m::PROMPT_FILE_TOO_BIG,
            path = path.display(),
            max = MAX_PROMPT_FILE_BYTES
        )));
    }
    let bytes = std::fs::read(path).map_err(|e| unreadable(&e))?;
    String::from_utf8(bytes).map_err(|e| unreadable(&e))
}

// ------------------------------------------------------------------ list / show / runs

/// Columns aligned to their widest cell (header included); the last column is not padded.
fn table(headers: &[String], rows: &[Vec<String>]) -> String {
    let n = headers.len();
    let mut w = vec![0usize; n];
    for row in std::iter::once(headers).chain(rows.iter().map(Vec::as_slice)) {
        for (i, cell) in row.iter().enumerate().take(n) {
            w[i] = w[i].max(cell.chars().count());
        }
    }
    let mut out = String::new();
    for row in std::iter::once(headers).chain(rows.iter().map(Vec::as_slice)) {
        let mut line = String::new();
        for (i, cell) in row.iter().enumerate().take(n) {
            if i + 1 == n {
                line.push_str(cell);
            } else {
                let pad = w[i] - cell.chars().count();
                line.push_str(cell);
                line.push_str(&" ".repeat(pad + 2));
            }
        }
        out.push_str(line.trim_end());
        out.push('\n');
    }
    out
}

fn model_of(a: &Value) -> &str {
    a["model"].as_str().unwrap_or("auto")
}

fn tools_of(a: &Value) -> String {
    let tools: Vec<&str> =
        a["tools"].as_array().map(|t| t.iter().filter_map(Value::as_str).collect()).unwrap_or_default();
    if tools.is_empty() { tr!(m::NO_TOOLS) } else { tools.join(", ") }
}

fn render_list(v: &Value) -> String {
    let empty = Vec::new();
    let list = v["agents"].as_array().unwrap_or(&empty);
    if list.is_empty() {
        return tr!(m::NO_AGENTS);
    }
    let headers = [m::COL_ID, m::COL_NAME, m::COL_MODEL, m::COL_PRESET, m::COL_TOOLS].map(|h| tr!(h));
    let rows: Vec<Vec<String>> = list
        .iter()
        .map(|a| {
            vec![
                a["id"].as_str().unwrap_or("?").to_string(),
                a["name"].as_str().unwrap_or("").to_string(),
                model_of(a).to_string(),
                if a["preset"] == true { tr!(ui::YES) } else { String::new() },
                tools_of(a),
            ]
        })
        .collect();
    table(&headers, &rows)
}

fn render_agent(a: &Value) -> String {
    let mut t = Text::new();
    let preset = if a["preset"] == true { format!(" · {}", tr!(m::PRESET_MARK)) } else { String::new() };
    t.line(format!("{} ({}){preset}", a["name"].as_str().unwrap_or("?"), a["id"].as_str().unwrap_or("?")));
    if let Some(d) = a["description"].as_str().filter(|d| !d.trim().is_empty()) {
        t.kv(&tr!(m::DESCRIPTION), d);
    }
    t.kv(&tr!(m::MODEL), model_of(a))
        .kv(&tr!(m::TOOLS), tools_of(a))
        .kv(&tr!(m::MAX_STEPS), &a["max_steps"])
        .kv(&tr!(m::TEMPERATURE), &a["temperature"])
        .kv(&tr!(m::CREATED_AT), time(&a["created_at"]))
        .kv(&tr!(m::UPDATED_AT), time(&a["updated_at"]));
    t.section(&tr!(m::SYSTEM_PROMPT));
    match a["system_prompt"].as_str().filter(|p| !p.trim().is_empty()) {
        Some(p) => {
            for l in p.lines() {
                t.line(format!("  {l}"));
            }
        }
        None => {
            t.line(tr!(m::NO_SYSTEM_PROMPT));
        }
    }
    t.finish()
}

fn status_label(s: &str) -> String {
    let msg = match s {
        "running" => m::STATUS_RUNNING,
        "completed" => m::STATUS_COMPLETED,
        "failed" => m::STATUS_FAILED,
        "cancelled" => m::STATUS_CANCELLED,
        other => return other.to_string(),
    };
    tr!(msg)
}

fn finish_label(r: &str) -> String {
    let msg = match r {
        "stop" => m::FINISH_STOP,
        "max_steps" => m::FINISH_MAX_STEPS,
        "length" => m::FINISH_LENGTH,
        other => return other.to_string(),
    };
    tr!(msg)
}

fn render_runs(id: &str, v: &Value) -> String {
    let empty = Vec::new();
    let list = v["runs"].as_array().unwrap_or(&empty);
    if list.is_empty() {
        return tr!(m::NO_RUNS, id = id);
    }
    let headers = [m::COL_RUN, m::COL_STATUS, m::COL_STEPS, m::COL_STARTED, m::COL_INPUT].map(|h| tr!(h));
    let rows: Vec<Vec<String>> = list
        .iter()
        .map(|r| {
            vec![
                r["id"].as_str().unwrap_or("?").to_string(),
                status_label(r["status"].as_str().unwrap_or("?")),
                r["steps"].as_u64().unwrap_or(0).to_string(),
                time(&r["started_at"]),
                clip(r["input"].as_str().unwrap_or(""), INPUT_PREVIEW_CHARS),
            ]
        })
        .collect();
    table(&headers, &rows)
}

/// A stored run (`agents runs ID RUN`): its fields, the task, then the transcript.
fn render_stored_run(r: &Value) -> String {
    let mut t = Text::new();
    t.kv(&tr!(m::RUN), r["id"].as_str().unwrap_or("?"))
        .kv(&tr!(m::AGENT), r["agent_id"].as_str().unwrap_or("?"))
        .kv(&tr!(m::MODEL), r["model"].as_str().unwrap_or("auto"))
        .kv(&tr!(m::STATUS), status_label(r["status"].as_str().unwrap_or("?")))
        .kv(&tr!(m::STEPS), r["steps"].as_u64().unwrap_or(0))
        .kv(&tr!(m::STARTED), time(&r["started_at"]));
    if !r["finished_at"].is_null() {
        t.kv(&tr!(m::FINISHED), time(&r["finished_at"]));
    }
    t.section(&tr!(m::TASK));
    for l in r["input"].as_str().unwrap_or("").lines() {
        t.line(format!("  {l}"));
    }
    t.section(&tr!(m::TRANSCRIPT));
    let mut out = t.finish();
    let mut tr = Transcript { run_id: r["id"].as_str().map(str::to_string), ..Transcript::default() };
    for ev in r["events"].as_array().into_iter().flatten() {
        if ev["type"] == "run" {
            continue;
        }
        for p in tr.event(ev).0 {
            match p {
                Piece::Answer(s) => out.push_str(&s),
                Piece::Note(s) => {
                    out.push_str(&s);
                    out.push('\n');
                }
            }
        }
    }
    if !tr.at_line_start {
        out.push('\n');
    }
    out
}

/// Unix seconds as `YYYY-MM-DD HH:MM UTC` (the daemon may run on another machine, so no
/// local time zone is assumed).
fn time(v: &Value) -> String {
    let Some(secs) = v.as_i64() else { return "-".to_string() };
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let (y, mo, d) = civil_from_days(days);
    format!("{y:04}-{mo:02}-{d:02} {:02}:{:02} UTC", rem / 3600, rem % 3600 / 60)
}

/// Days since 1970-01-01 → (year, month, day) in the proleptic Gregorian calendar
/// (H. Hinnant's `civil_from_days`).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let y = yoe + era * 400 + i64::from(m <= 2);
    (y, m, d)
}

/// One line, at most `max` characters (`…` when cut).
fn clip(s: &str, max: usize) -> String {
    let flat: String = s.chars().map(|c| if c == '\n' || c == '\r' || c == '\t' { ' ' } else { c }).collect();
    let flat = flat.trim();
    if flat.chars().count() <= max {
        return flat.to_string();
    }
    let mut out: String = flat.chars().take(max.saturating_sub(1)).collect();
    out.push('…');
    out
}

/// A JSON value on one line: strings as they are, anything else as compact JSON.
fn compact(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

// ------------------------------------------------------------------ run

/// Human output of a run event: answer text (stdout, as it is) or a note (stderr, a line).
#[derive(Debug, Clone, PartialEq)]
enum Piece {
    Answer(String),
    Note(String),
}

/// How a run ended.
#[derive(Debug, Clone, PartialEq)]
enum Outcome {
    Final,
    Failed { code: String, message: String },
    Cancelled,
}

/// Turns run events (streamed, or the stored transcript, whose deltas are merged per step)
/// into [`Piece`]s.
#[derive(Debug)]
struct Transcript {
    run_id: Option<String>,
    /// Answer text of the current step so far.
    step_text: String,
    /// stdout ends with a newline (or nothing was written).
    at_line_start: bool,
}

impl Default for Transcript {
    fn default() -> Self {
        Transcript { run_id: None, step_text: String::new(), at_line_start: true }
    }
}

impl Transcript {
    fn answer(&mut self, text: &str, out: &mut Vec<Piece>) {
        if text.is_empty() {
            return;
        }
        self.at_line_start = text.ends_with('\n');
        out.push(Piece::Answer(text.to_string()));
    }

    /// End a half-written answer line before a note.
    fn break_line(&mut self, out: &mut Vec<Piece>) {
        if !self.at_line_start {
            self.answer("\n", out);
        }
    }

    fn run_ref(&self) -> &str {
        self.run_id.as_deref().unwrap_or("?")
    }

    fn event(&mut self, ev: &Value) -> (Vec<Piece>, Option<Outcome>) {
        let mut out = Vec::new();
        let outcome = match ev["type"].as_str().unwrap_or("") {
            "run" => {
                let r = &ev["run"];
                self.run_id = r["id"].as_str().map(str::to_string);
                out.push(Piece::Note(tr!(
                    m::RUN_STARTED,
                    agent = r["agent_id"].as_str().unwrap_or("?"),
                    model = r["model"].as_str().unwrap_or("auto"),
                    run = self.run_ref()
                )));
                None
            }
            "step" => {
                self.break_line(&mut out);
                self.step_text.clear();
                None
            }
            "delta" => {
                let t = ev["text"].as_str().unwrap_or("");
                self.step_text.push_str(t);
                self.answer(t, &mut out);
                None
            }
            "tool_call" => {
                self.break_line(&mut out);
                out.push(Piece::Note(format!(
                    "  → {} {}",
                    ev["name"].as_str().unwrap_or("?"),
                    clip(&compact(&ev["arguments"]), CLIP_CHARS)
                )));
                None
            }
            "tool_result" => {
                self.break_line(&mut out);
                let name = ev["name"].as_str().unwrap_or("?");
                let ms = tr!(ui::MS, n = ev["ms"].as_u64().unwrap_or(0));
                out.push(Piece::Note(if ev["ok"] == true {
                    tr!(m::TOOL_OK, name = name, ms = ms, result = clip(&compact(&ev["result"]), CLIP_CHARS))
                } else {
                    tr!(m::TOOL_FAILED, name = name, ms = ms, error = clip(&compact(&ev["error"]), CLIP_CHARS))
                }));
                None
            }
            "final" => {
                let content = ev["content"].as_str().unwrap_or("");
                // Deltas are the answer as generated; the final text wins where they differ
                // (routes that deliver the answer at the end).
                match content.strip_prefix(self.step_text.as_str()) {
                    Some(rest) => {
                        let rest = rest.to_string();
                        self.answer(&rest, &mut out);
                    }
                    None => {
                        self.break_line(&mut out);
                        self.answer(content, &mut out);
                    }
                }
                self.break_line(&mut out);
                out.push(Piece::Note(tr!(
                    m::FOOTER,
                    steps = ev["steps"].as_u64().unwrap_or(0),
                    reason = finish_label(ev["finish_reason"].as_str().unwrap_or("stop")),
                    run = self.run_ref()
                )));
                Some(Outcome::Final)
            }
            "error" => {
                self.break_line(&mut out);
                let code = ev["error"]["code"].as_str().unwrap_or("internal").to_string();
                let message = ev["error"]["message"].as_str().unwrap_or("").to_string();
                out.push(Piece::Note(tr!(m::RUN_ENDED, run = self.run_ref())));
                Some(Outcome::Failed { code, message })
            }
            "cancelled" => {
                self.break_line(&mut out);
                out.push(Piece::Note(tr!(m::RUN_ENDED, run = self.run_ref())));
                Some(Outcome::Cancelled)
            }
            _ => None,
        };
        (out, outcome)
    }
}

fn print_pieces(pieces: Vec<Piece>) -> NanoResult<()> {
    for p in pieces {
        match p {
            Piece::Answer(t) => {
                let mut out = std::io::stdout().lock();
                // A closed stdout ends the run like Ctrl-C would.
                out.write_all(t.as_bytes()).and_then(|_| out.flush()).map_err(|_| NanoError::Cancelled)?;
            }
            Piece::Note(t) => {
                let _ = writeln!(std::io::stderr().lock(), "{t}");
            }
        }
    }
    Ok(())
}

/// The error of a failed run, mapped like any daemon error (same codes and exit codes).
fn outcome_result(o: Outcome) -> NanoResult<()> {
    match o {
        Outcome::Final => Ok(()),
        Outcome::Cancelled => Err(NanoError::Cancelled),
        Outcome::Failed { code, message } => Err(from_client(ClientError::Api {
            status: 0,
            code,
            message,
            retryable: false,
            request_id: None,
            retry_after_secs: None,
            reason: None,
        })),
    }
}

/// How a finished run object ended (`--json`, `--no-stream`).
fn outcome_of(run: &Value) -> Outcome {
    match run["status"].as_str().unwrap_or("") {
        "completed" => Outcome::Final,
        "cancelled" => Outcome::Cancelled,
        _ => Outcome::Failed {
            code: run["error"]["code"].as_str().unwrap_or("internal").to_string(),
            message: run["error"]["message"].as_str().map_or_else(|| err!(m::NO_OUTCOME), str::to_string),
        },
    }
}

async fn run_agent(c: &NanoClient, a: &AgentRunArgs, json: bool) -> NanoResult<Report> {
    // Polled once now: the handler is installed before the run starts (a Ctrl-C right after
    // the run line must cancel the run, not kill the process).
    let mut ctrl_c = Box::pin(tokio::signal::ctrl_c());
    if (&mut ctrl_c).now_or_never().is_some() {
        return Err(NanoError::Cancelled);
    }
    if json || a.no_stream {
        // Leaving drops the request: the daemon sees the connection close and cancels the run.
        let run = tokio::select! {
            r = c.run_agent(&a.id, &a.input) => r.map_err(from_client)?,
            _ = &mut ctrl_c => return Err(NanoError::Cancelled),
        };
        let outcome = outcome_of(&run);
        if json {
            let code = outcome_result(outcome).err().map_or(0, |e| e.exit_code());
            return Ok(Report::new(&run, String::new())?.with_exit_code(code));
        }
        let mut t = Transcript::default();
        let mut seen_outcome = false;
        for ev in run["events"].as_array().into_iter().flatten() {
            let (pieces, o) = t.event(ev);
            print_pieces(pieces)?;
            seen_outcome |= o.is_some();
        }
        if !seen_outcome {
            // The transcript is capped (512 events): the run object still has the answer.
            if let Some(text) = run["output"].as_str() {
                let mut p = Vec::new();
                t.answer(text, &mut p);
                t.break_line(&mut p);
                print_pieces(p)?;
            }
        }
        outcome_result(outcome)?;
        return Ok(Report::empty());
    }

    let mut stream = c.run_agent_stream(&a.id, &a.input).await.map_err(from_client)?;
    let mut t = Transcript::default();
    let outcome = loop {
        tokio::select! {
            ev = stream.next() => match ev {
                None => break None,
                Some(Err(e)) => {
                    let mut p = Vec::new();
                    t.break_line(&mut p);
                    print_pieces(p)?;
                    return Err(from_client(e));
                }
                Some(Ok(ev)) => {
                    let (pieces, o) = t.event(&ev);
                    print_pieces(pieces)?;
                    if o.is_some() {
                        break o;
                    }
                }
            },
            _ = &mut ctrl_c => {
                if let Some(run) = &t.run_id {
                    let _ = tokio::time::timeout(Duration::from_secs(2), c.cancel_agent_run(&a.id, run)).await;
                }
                drop(stream);
                let mut p = Vec::new();
                t.break_line(&mut p);
                p.push(Piece::Note(tr!(m::RUN_ENDED, run = t.run_ref())));
                print_pieces(p)?;
                return Err(NanoError::Cancelled);
            }
        }
    };
    match outcome {
        Some(o) => outcome_result(o)?,
        None => return Err(NanoError::Internal(err!(m::NO_OUTCOME))),
    }
    Ok(Report::empty())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::i18n::{Lang, with_lang};

    fn render(events: &[Value]) -> (String, String, Option<Outcome>) {
        let mut t = Transcript::default();
        let (mut out, mut errs, mut last) = (String::new(), String::new(), None);
        for ev in events {
            let (pieces, o) = t.event(ev);
            for p in pieces {
                match p {
                    Piece::Answer(s) => out.push_str(&s),
                    Piece::Note(s) => {
                        errs.push_str(&s);
                        errs.push('\n');
                    }
                }
            }
            if o.is_some() {
                last = o;
            }
        }
        (out, errs, last)
    }

    fn calculator_run() -> Vec<Value> {
        vec![
            json!({"type": "run", "run": {"id": "run-1", "agent_id": "calculator", "model": "qwen", "started_at": 0}}),
            json!({"type": "step", "step": 1}),
            json!({"type": "delta", "step": 1, "text": "Let me compute."}),
            json!({"type": "tool_call", "step": 1, "id": "c1", "name": "calculate", "arguments": {"expression": "17% of 2350"}}),
            json!({"type": "tool_result", "step": 1, "id": "c1", "name": "calculate", "ok": true,
                   "result": {"value": "399.5", "zlog": ["x".repeat(400)]}, "error": null, "ms": 3}),
            json!({"type": "tool_result", "step": 1, "id": "c2", "name": "current_time", "ok": false,
                   "result": null, "error": "bad\nzone", "ms": 1}),
            json!({"type": "step", "step": 2}),
            json!({"type": "delta", "step": 2, "text": "17% of 2350 "}),
            json!({"type": "delta", "step": 2, "text": "is 399.5"}),
            json!({"type": "final", "content": "17% of 2350 is 399.5.", "steps": 2, "finish_reason": "stop"}),
        ]
    }

    #[test]
    fn run_events_render_compactly() {
        let (out, errs, outcome) = with_lang(Lang::En, || render(&calculator_run()));
        assert_eq!(outcome, Some(Outcome::Final));
        // Text before a tool call ends its line; the final text completes the streamed one.
        assert_eq!(out, "Let me compute.\n17% of 2350 is 399.5.\n");
        let lines: Vec<&str> = errs.lines().collect();
        assert_eq!(lines[0], "agent calculator · model qwen · run run-1");
        assert_eq!(lines[1], r#"  → calculate {"expression":"17% of 2350"}"#);
        assert!(lines[2].starts_with("  ← calculate: ok · 3 ms · {"), "{}", lines[2]);
        assert!(lines[2].contains(r#""value":"399.5""#), "{}", lines[2]);
        assert!(lines[2].ends_with('…'), "long results are cut: {}", lines[2]);
        assert!(lines[2].chars().count() < 200, "{}", lines[2]);
        assert_eq!(lines[3], "  ← current_time: error · 1 ms · bad zone");
        assert_eq!(lines[4], "-- steps: 2 · model finished the answer · run run-1");
        assert_eq!(lines.len(), 5);
    }

    #[test]
    fn run_notes_are_localized() {
        let (_, errs, _) = with_lang(Lang::Ru, || render(&calculator_run()));
        assert!(errs.contains("  ← calculate: успешно · 3 мс · "), "{errs}");
        assert!(errs.contains("-- шагов: 2 · модель завершила ответ · запуск run-1"), "{errs}");
        let (_, errs, _) = with_lang(Lang::Kk, || render(&calculator_run()));
        assert!(errs.contains("current_time: қате · 1 мс"), "{errs}");
        assert!(errs.contains("-- қадам: 2 · модель жауабын аяқтады · іске қосу run-1"), "{errs}");
    }

    #[test]
    fn failed_and_cancelled_runs() {
        let start = json!({"type": "run", "run": {"id": "run-2", "agent_id": "a", "model": null, "started_at": 0}});
        let (out, errs, o) = with_lang(Lang::En, || {
            render(&[
                start.clone(),
                json!({"type": "step", "step": 1}),
                json!({"type": "delta", "step": 1, "text": "par"}),
                json!({"type": "error", "error": {"code": "timeout", "message": "timed out after 600000 ms"}}),
            ])
        });
        assert_eq!(out, "par\n");
        assert!(errs.starts_with("agent a · model auto · run run-2\n"), "{errs}");
        assert!(errs.ends_with("-- run run-2\n"), "{errs}");
        let o = o.unwrap();
        assert_eq!(o, Outcome::Failed { code: "timeout".into(), message: "timed out after 600000 ms".into() });
        assert_eq!(outcome_result(o).unwrap_err().code(), "timeout");
        let (_, _, o) = render(&[start, json!({"type": "cancelled"})]);
        assert_eq!(outcome_result(o.unwrap()).unwrap_err().exit_code(), 130);
    }

    #[test]
    fn final_text_differing_from_the_stream_is_printed_whole() {
        let (out, _, _) = render(&[
            json!({"type": "step", "step": 1}),
            json!({"type": "delta", "step": 1, "text": "<tool"}),
            json!({"type": "final", "content": "Answer", "steps": 1, "finish_reason": "length"}),
        ]);
        assert_eq!(out, "<tool\nAnswer\n");
    }

    #[test]
    fn finished_run_objects() {
        assert_eq!(outcome_of(&json!({"status": "completed", "output": "x"})), Outcome::Final);
        assert_eq!(outcome_of(&json!({"status": "cancelled"})), Outcome::Cancelled);
        let o = outcome_of(&json!({"status": "failed", "error": {"code": "not_ready", "message": "no model"}}));
        assert_eq!(outcome_result(o).unwrap_err().exit_code(), 7);
        let o = outcome_of(&json!({"status": "failed", "error": "interrupted"}));
        assert!(matches!(o, Outcome::Failed { ref code, .. } if code == "internal"));
    }

    #[test]
    fn list_show_and_runs_tables() {
        let agents = json!({"agents": [
            {"id": "calculator", "name": "Calculator", "model": null, "tools": ["calculate", "current_time"], "preset": true},
            {"id": "mine", "name": "Mine", "model": "qwen2.5-0.5b", "tools": [], "preset": false},
        ]});
        let s = with_lang(Lang::En, || render_list(&agents));
        let lines: Vec<&str> = s.lines().collect();
        assert_eq!(lines[0], "ID          NAME        MODEL         PRESET  TOOLS");
        assert_eq!(lines[1], "calculator  Calculator  auto          yes     calculate, current_time");
        assert_eq!(lines[2], "mine        Mine        qwen2.5-0.5b          no tools");
        assert!(with_lang(Lang::Ru, || render_list(&agents)).starts_with("ID          НАЗВАНИЕ"));
        assert!(with_lang(Lang::En, || render_list(&json!({"agents": []}))).contains("agents create"));

        let a = json!({"id": "calculator", "name": "Calculator", "description": "Exact arithmetic.", "model": null,
            "system_prompt": "You are a precise calculator.\nCall the tool.", "tools": ["calculate"], "max_steps": 4,
            "temperature": 0.2, "preset": true, "created_at": 1_766_052_000, "updated_at": 1_766_052_060});
        let s = with_lang(Lang::En, || render_agent(&a));
        assert!(s.starts_with("Calculator (calculator) · preset\n"), "{s}");
        assert!(s.contains("Model:") && s.contains(" auto\n"), "{s}");
        assert!(s.contains("2025-12-18 10:00 UTC") && s.contains("2025-12-18 10:01 UTC"), "{s}");
        assert!(s.ends_with("System prompt:\n  You are a precise calculator.\n  Call the tool.\n"), "{s}");
        assert!(with_lang(Lang::Kk, || render_agent(&a)).contains("Жүйелік промпт:"));

        let runs = json!({"runs": [{"id": "run-1", "status": "completed", "steps": 2, "started_at": 0,
            "input": "How much is 17% of 2350?\nAnd more text that goes on and on and on"}]});
        let s = with_lang(Lang::En, || render_runs("calculator", &runs));
        assert!(s.starts_with("RUN    STATUS     STEPS  STARTED               TASK\n"), "{s}");
        assert!(
            s.contains(
                "run-1  completed  2      1970-01-01 00:00 UTC  How much is 17% of 2350? And more text that goe…"
            ),
            "{s}"
        );
        assert_eq!(with_lang(Lang::En, || render_runs("x", &json!({"runs": []}))), "no runs of `x` yet");
    }

    #[test]
    fn stored_run_shows_the_transcript() {
        let mut events = calculator_run();
        // Stored transcripts merge the deltas of a step.
        events.splice(7..9, [json!({"type": "delta", "step": 2, "text": "17% of 2350 is 399.5."})]);
        let r = json!({"id": "run-1", "agent_id": "calculator", "model": "qwen", "status": "completed", "steps": 2,
            "started_at": 0, "finished_at": 5, "input": "How much is 17% of 2350?", "events": events});
        let s = with_lang(Lang::En, || render_stored_run(&r));
        assert!(s.contains("Task:\n  How much is 17% of 2350?\n"), "{s}");
        assert!(!s.contains("agent calculator · model"), "the run line is in the header: {s}");
        assert!(s.contains("  → calculate {\"expression\":\"17% of 2350\"}\n"), "{s}");
        assert!(s.ends_with("17% of 2350 is 399.5.\n-- steps: 2 · model finished the answer · run run-1\n"), "{s}");
    }

    #[test]
    fn dates_and_clipping() {
        assert_eq!(time(&json!(0)), "1970-01-01 00:00 UTC");
        assert_eq!(time(&json!(951_782_400)), "2000-02-29 00:00 UTC");
        assert_eq!(time(&json!(1_798_761_599)), "2026-12-31 23:59 UTC");
        assert_eq!(time(&Value::Null), "-");
        assert_eq!(clip("a\nb", 10), "a b");
        assert_eq!(clip("абвгд", 3), "аб…");
        assert_eq!(compact(&json!("text")), "text");
        assert_eq!(compact(&json!({"a": 1})), r#"{"a":1}"#);
    }

    #[test]
    fn create_and_update_bodies() {
        use crate::cli::{AgentsCommand, Cli, Command};
        use clap::Parser;
        let fields = |argv: &[&str]| match Cli::try_parse_from(argv).unwrap().command {
            Command::Agents(AgentsCommand::Update(a)) => fields_body(&a.fields).unwrap(),
            Command::Agents(AgentsCommand::Create(a)) => fields_body(&a.fields).unwrap(),
            _ => panic!("agents create/update"),
        };
        let b =
            fields(&["jafari-nano", "agents", "update", "x", "--model", "auto", "--tools", "calculate,current_time"]);
        assert_eq!(Value::Object(b), json!({"model": null, "tools": ["calculate", "current_time"]}));
        let b = fields(&["jafari-nano", "agents", "update", "x", "--tools", ""]);
        assert_eq!(Value::Object(b), json!({"tools": []}), "`--tools \"\"` clears the tools");
        let b = fields(&[
            "jafari-nano",
            "agents",
            "create",
            "My agent",
            "--model",
            "qwen",
            "--system-prompt",
            "Be brief.",
            "--max-steps",
            "3",
            "--temperature",
            "0.5",
            "--description",
            "d",
        ]);
        assert_eq!(
            Value::Object(b),
            json!({"model": "qwen", "system_prompt": "Be brief.", "max_steps": 3, "temperature": 0.5, "description": "d"})
        );
        assert!(fields(&["jafari-nano", "agents", "update", "x"]).is_empty());

        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("prompt.txt");
        std::fs::write(&p, "From a file.").unwrap();
        let b = fields(&["jafari-nano", "agents", "update", "x", "--system-prompt-file", p.to_str().unwrap()]);
        assert_eq!(b["system_prompt"], "From a file.");
        std::fs::write(&p, vec![b'x'; MAX_PROMPT_FILE_BYTES as usize + 1]).unwrap();
        assert_eq!(read_prompt(&p).unwrap_err().code(), "invalid_input");
        std::fs::write(&p, [0xff, 0xfe]).unwrap();
        assert_eq!(read_prompt(&p).unwrap_err().code(), "invalid_input");
        assert_eq!(read_prompt(&dir.path().join("missing")).unwrap_err().code(), "invalid_input");
    }
}
