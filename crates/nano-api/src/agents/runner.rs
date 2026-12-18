//! The agent loop: the model answers or calls tools; tool results go back to the model;
//! repeat until it answers, the step budget is spent, the deadline passes or the run is
//! cancelled. Every step is an event (`run`, `step`, `delta`, `tool_call`, `tool_result`,
//! `final`, `error`, `cancelled`) streamed to the client and kept as the transcript.
//!
//! Limits: `max_steps` ≤ 16 model turns (the last allowed turn is generated with
//! `tool_choice: none`, so a run always ends with an answer), [`RUN_DEADLINE`] for the
//! whole run, [`TOOL_DEADLINE`] per tool call, [`MAX_TOOL_RESULT_BYTES`] of each tool
//! result shown to the model, [`MAX_STEP_TOKENS`] generated per step.

use super::store::{Agent, Run, RunStatus};
use super::toolgen::{self, ToolGenRequest};
use super::tools::{self, ToolCtx, ToolError};
use crate::auth::Caller;
use crate::state::AppState;
use nano_core::{CancellationToken, FinishReason, ModelId, NanoError, NanoResult};
use nano_infer::toolcall::{ToolChoice, ToolSpec, Turn, TurnRole};
use serde::Deserialize;
use serde_json::{Value, json};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::mpsc;

pub const RUN_DEADLINE: Duration = Duration::from_secs(600);
pub const TOOL_DEADLINE: Duration = Duration::from_secs(120);
pub const MAX_TOOL_RESULT_BYTES: usize = 6000;
pub const MAX_STEP_TOKENS: u32 = 1024;
pub const MAX_INPUT_CHARS: usize = 16_000;
pub const MAX_CONVERSATION: usize = 64;
/// Transcript events kept per run (deltas of a step are merged into one event).
pub const MAX_EVENTS: usize = 512;

/// A previous turn sent by the client for multi-turn runs.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConvTurn {
    pub role: String,
    pub content: String,
}

/// `POST /api/v1/agents/{id}/runs`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunRequest {
    pub input: String,
    #[serde(default)]
    pub conversation: Vec<ConvTurn>,
    #[serde(default = "yes")]
    pub stream: bool,
}

fn yes() -> bool {
    true
}

impl RunRequest {
    pub fn check(&self) -> NanoResult<()> {
        let n = self.input.chars().count();
        if n == 0 || n > MAX_INPUT_CHARS {
            return Err(NanoError::InvalidInput(format!("`input` must be 1-{MAX_INPUT_CHARS} characters")));
        }
        if self.conversation.len() > MAX_CONVERSATION {
            return Err(NanoError::InvalidInput(format!("at most {MAX_CONVERSATION} conversation turns")));
        }
        for t in &self.conversation {
            if !matches!(t.role.as_str(), "user" | "assistant") {
                return Err(NanoError::InvalidInput("conversation roles are `user` and `assistant`".into()));
            }
            if t.content.chars().count() > MAX_INPUT_CHARS {
                return Err(NanoError::InvalidInput(format!(
                    "conversation turns are limited to {MAX_INPUT_CHARS} characters"
                )));
            }
        }
        Ok(())
    }
}

/// Emits events to the client and into the transcript.
struct Emitter {
    run: Arc<Mutex<Run>>,
    tx: Option<mpsc::Sender<Value>>,
}

impl Emitter {
    async fn emit(&self, ev: Value) {
        {
            let mut r = self.run.lock().unwrap_or_else(|e| e.into_inner());
            let merged = match (r.events.last_mut(), ev["type"].as_str()) {
                (Some(last), Some("delta")) if last["type"] == "delta" && last["step"] == ev["step"] => {
                    let text = format!("{}{}", last["text"].as_str().unwrap_or(""), ev["text"].as_str().unwrap_or(""));
                    last["text"] = Value::String(text);
                    true
                }
                _ => false,
            };
            if !merged && r.events.len() < MAX_EVENTS {
                r.events.push(ev.clone());
            }
        }
        if let Some(tx) = &self.tx {
            // A gone client cancels the run through its guard; nothing to do here.
            let _ = tx.send(ev).await;
        }
    }
}

/// Everything a run needs.
#[derive(Debug)]
pub struct RunSpec {
    pub state: AppState,
    pub caller: Caller,
    pub agent: Agent,
    pub model: ModelId,
    pub request: RunRequest,
    pub run: Arc<Mutex<Run>>,
    pub request_id: String,
}

/// Run to the end. The transcript is in `spec.run`; the caller stores it.
pub async fn execute(spec: RunSpec, tx: Option<mpsc::Sender<Value>>, cancel: CancellationToken) {
    let em = Emitter { run: spec.run.clone(), tx };
    {
        let r = spec.run.lock().unwrap_or_else(|e| e.into_inner()).clone();
        em.emit(json!({"type": "run", "run": {"id": r.id, "agent_id": r.agent_id, "model": r.model, "started_at": r.started_at}}))
            .await;
    }
    let work = run_loop(&spec, &em, &cancel);
    let res = tokio::select! {
        r = tokio::time::timeout(RUN_DEADLINE, work) => r.unwrap_or(Err(NanoError::Timeout(RUN_DEADLINE.as_millis() as u64))),
        _ = cancel.cancelled() => Err(NanoError::Cancelled),
    };
    let (status, output, error) = match res {
        Ok((content, steps, reason)) => {
            em.emit(json!({"type": "final", "content": content, "steps": steps, "finish_reason": reason})).await;
            (RunStatus::Completed, Some(content), None)
        }
        Err(NanoError::Cancelled) => {
            em.emit(json!({"type": "cancelled"})).await;
            (RunStatus::Cancelled, None, None)
        }
        Err(e) => {
            let err = json!({"code": e.code(), "message": e.to_string()});
            em.emit(json!({"type": "error", "error": err})).await;
            (RunStatus::Failed, None, Some(err))
        }
    };
    let mut r = spec.run.lock().unwrap_or_else(|e| e.into_inner());
    r.status = status;
    r.output = output;
    r.error = error;
    r.finished_at = Some(super::now());
}

fn tool_specs(agent: &Agent) -> Vec<ToolSpec> {
    agent
        .tools
        .iter()
        .filter_map(|n| tools::find(n))
        .filter(|d| !d.mcp_only)
        .map(|d| ToolSpec { name: d.name.into(), description: d.description.into(), parameters: d.input_schema })
        .collect()
}

fn initial_turns(agent: &Agent, req: &RunRequest) -> Vec<Turn> {
    let mut turns = Vec::new();
    if !agent.system_prompt.trim().is_empty() {
        turns.push(Turn::system(agent.system_prompt.clone()));
    }
    for t in &req.conversation {
        let role = if t.role == "assistant" { TurnRole::Assistant } else { TurnRole::User };
        turns.push(Turn::new(role, t.content.clone()));
    }
    turns.push(Turn::user(req.input.clone()));
    turns
}

/// `(answer, steps, finish_reason)`.
async fn run_loop(spec: &RunSpec, em: &Emitter, cancel: &CancellationToken) -> NanoResult<(String, u32, &'static str)> {
    let agent = &spec.agent;
    let specs = tool_specs(agent);
    let mut turns = initial_turns(agent, &spec.request);
    let ctx = ToolCtx { state: spec.state.clone(), caller: spec.caller.clone(), request_id: spec.request_id.clone() };
    let mut step = 0u32;
    loop {
        step += 1;
        if cancel.is_cancelled() {
            return Err(NanoError::Cancelled);
        }
        spec.run.lock().unwrap_or_else(|e| e.into_inner()).steps = step;
        em.emit(json!({"type": "step", "step": step})).await;
        // The last allowed turn must answer: tools are withheld.
        let last = step >= agent.max_steps;
        let choice = if last || specs.is_empty() { ToolChoice::None } else { ToolChoice::Auto };
        let (dtx, mut drx) = mpsc::channel::<String>(64);
        let gen_req = ToolGenRequest {
            model: spec.model.clone(),
            turns: turns.clone(),
            tools: specs.clone(),
            choice: choice.clone(),
            max_tokens: MAX_STEP_TOKENS,
            temperature: Some(agent.temperature),
            top_p: None,
            seed: None,
            stop: Vec::new(),
        };
        let services = spec.state.services.clone();
        let state = spec.state.clone();
        let c2 = cancel.clone();
        let gen_task =
            tokio::spawn(
                async move { toolgen::generate(&services, &state.agents.formats, gen_req, Some(dtx), c2).await },
            );
        while let Some(d) = drx.recv().await {
            em.emit(json!({"type": "delta", "step": step, "text": d})).await;
        }
        let out = gen_task.await.map_err(|e| NanoError::Internal(format!("generation task failed: {e}")))??;
        if out.tool_calls.is_empty() {
            let reason = match (last && step > 1 && !specs.is_empty(), out.finish_reason) {
                (_, FinishReason::Length) => "length",
                (true, _) => "max_steps",
                _ => "stop",
            };
            return Ok((out.content, step, reason));
        }
        turns.push(Turn::assistant(out.content.clone(), out.tool_calls.clone()));
        for call in &out.tool_calls {
            em.emit(json!({"type": "tool_call", "step": step, "id": call.id, "name": call.name, "arguments": call.arguments}))
                .await;
            let t0 = std::time::Instant::now();
            let res = if !agent.tools.iter().any(|t| t == &call.name) {
                Err(ToolError::Denied(format!("tool `{}` is not enabled for this agent", call.name)))
            } else {
                tokio::select! {
                    r = tokio::time::timeout(TOOL_DEADLINE, tools::call(&ctx, &call.name, &call.arguments)) =>
                        r.unwrap_or_else(|_| Err(ToolError::Failed(format!("the tool did not finish in {} s", TOOL_DEADLINE.as_secs())))),
                    _ = cancel.cancelled() => return Err(NanoError::Cancelled),
                }
            };
            let ms = t0.elapsed().as_millis() as u64;
            let (ev, text) = match res {
                Ok(v) => {
                    let shown = tools::truncate_value(&v, MAX_TOOL_RESULT_BYTES);
                    let text = shown.to_string();
                    (
                        json!({"type": "tool_result", "step": step, "id": call.id, "name": call.name, "ok": true, "result": shown, "error": null, "ms": ms}),
                        text,
                    )
                }
                Err(e) => (
                    json!({"type": "tool_result", "step": step, "id": call.id, "name": call.name, "ok": false, "result": null, "error": e.message(), "ms": ms}),
                    json!({"error": e.message()}).to_string(),
                ),
            };
            em.emit(ev).await;
            turns.push(Turn::tool(call.id.clone(), call.name.clone(), text));
        }
    }
}
