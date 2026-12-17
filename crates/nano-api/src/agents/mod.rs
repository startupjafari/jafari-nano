//! Agents, tools and MCP (ТЗ-3 §23).
//!
//! - [`tools`]: the registry of built-in tools (wrappers of existing daemon capabilities)
//!   and their executor;
//! - [`toolgen`]: one generation step with tools on a pinned local model (also behind
//!   `/v1/chat/completions` with `tools`);
//! - [`store`]: agents and run transcripts in `nano.db`; [`presets`]: agents created on
//!   first start;
//! - [`runner`]: the agent loop (model ↔ tools, bounded steps and time, cancellation);
//! - [`mcp`]: the MCP server over Streamable HTTP (`/mcp`) on top of the same registry.

pub mod mcp;
pub mod presets;
pub mod runner;
pub mod store;
pub mod toolgen;
pub mod tools;

use crate::state::AppState;
use nano_core::{Capability, ModelId, NanoError, NanoResult};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use store::{AgentStore, Run};
use tokio::sync::OnceCell;

pub fn now() -> i64 {
    crate::routes::unix_now()
}

/// Shared agent state of one daemon (opened lazily: an idle daemon does not touch it).
#[derive(Debug, Default)]
pub struct AgentsHub {
    store: OnceCell<Arc<AgentStore>>,
    pub formats: toolgen::FormatCache,
    /// Runs in progress (their transcript grows here; stored when they end).
    live: Mutex<HashMap<String, Arc<Mutex<Run>>>>,
    pub mcp: mcp::Sessions,
}

impl AgentsHub {
    /// The store in `nano.db` (created with the presets on first use).
    pub async fn store(&self, state: &AppState) -> NanoResult<Arc<AgentStore>> {
        let path = state.services.config.db_path();
        self.store
            .get_or_try_init(
                || async move { crate::routes::blocking(move || AgentStore::open(&path).map(Arc::new)).await },
            )
            .await
            .cloned()
    }

    pub fn live_run(&self, id: &str) -> Option<Run> {
        let m = self.live.lock().unwrap_or_else(|e| e.into_inner());
        m.get(id).map(|r| r.lock().unwrap_or_else(|e| e.into_inner()).clone())
    }

    pub(crate) fn add_live(&self, run: Arc<Mutex<Run>>) {
        let id = run.lock().unwrap_or_else(|e| e.into_inner()).id.clone();
        self.live.lock().unwrap_or_else(|e| e.into_inner()).insert(id, run);
    }

    pub(crate) fn remove_live(&self, id: &str) {
        self.live.lock().unwrap_or_else(|e| e.into_inner()).remove(id);
    }

    pub fn live_runs_of(&self, agent_id: &str) -> Vec<Run> {
        let m = self.live.lock().unwrap_or_else(|e| e.into_inner());
        m.values()
            .map(|r| r.lock().unwrap_or_else(|e| e.into_inner()).clone())
            .filter(|r| r.agent_id == agent_id)
            .collect()
    }
}

/// A chat model for agents without a fixed model: a loaded one first, else the smallest
/// registered chat model that a local backend runs.
pub async fn pick_chat_model(state: &AppState) -> NanoResult<Option<ModelId>> {
    let mgr = state.services.models.clone();
    let list = crate::routes::blocking(move || mgr.list()).await?;
    let mut candidates: Vec<_> = list
        .into_iter()
        .filter(|m| m.record.spec.has(Capability::Chat) && !m.record.spec.runtime_pending())
        .filter(|m| m.record.spec.format != nano_core::ModelFormat::Remote)
        .collect();
    candidates.sort_by_key(|m| (m.loaded.is_none(), m.record.spec.size_bytes.unwrap_or(u64::MAX)));
    Ok(candidates.into_iter().next().map(|m| m.record.spec.id))
}

/// `[a-z0-9][a-z0-9_-]{0,63}`.
pub fn valid_agent_id(id: &str) -> bool {
    let b = id.as_bytes();
    !b.is_empty()
        && b.len() <= 64
        && (b[0].is_ascii_lowercase() || b[0].is_ascii_digit())
        && b.iter().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, b'_' | b'-'))
}

/// An id from a name: `My Agent!` → `my-agent` (plus a suffix when taken or empty).
pub fn slug(name: &str) -> String {
    let mut out = String::new();
    for c in name.chars().flat_map(char::to_lowercase) {
        if c.is_ascii_alphanumeric() {
            out.push(c);
        } else if !out.is_empty() && !out.ends_with('-') {
            out.push('-');
        }
        if out.len() >= 48 {
            break;
        }
    }
    let out = out.trim_end_matches('-').to_string();
    if out.is_empty() { format!("agent-{}", &uuid::Uuid::new_v4().simple().to_string()[..8]) } else { out }
}

/// Check an agent's fields (lengths, tools exist and are not MCP-only, steps, temperature).
pub fn check_agent(a: &store::Agent) -> NanoResult<()> {
    let bad = |m: String| Err(NanoError::InvalidInput(m));
    if !valid_agent_id(&a.id) {
        return bad(format!("agent id `{}` must match [a-z0-9][a-z0-9_-]{{0,63}}", a.id));
    }
    if a.name.trim().is_empty() || a.name.chars().count() > store::MAX_NAME {
        return bad(format!("`name` must be 1-{} characters", store::MAX_NAME));
    }
    if a.description.chars().count() > store::MAX_DESCRIPTION {
        return bad(format!("`description` is longer than {} characters", store::MAX_DESCRIPTION));
    }
    if a.system_prompt.chars().count() > store::MAX_SYSTEM_PROMPT {
        return bad(format!("`system_prompt` is longer than {} characters", store::MAX_SYSTEM_PROMPT));
    }
    if !(1..=store::MAX_STEPS).contains(&a.max_steps) {
        return bad(format!("`max_steps` must be 1-{}", store::MAX_STEPS));
    }
    if !(0.0..=2.0).contains(&a.temperature) || !a.temperature.is_finite() {
        return bad("`temperature` must be 0-2".into());
    }
    if a.tools.len() > store::MAX_TOOLS {
        return bad(format!("at most {} tools", store::MAX_TOOLS));
    }
    for t in &a.tools {
        match tools::find(t) {
            Some(d) if !d.mcp_only => {}
            Some(_) => return bad(format!("tool `{t}` is offered over MCP only")),
            None => return bad(format!("unknown tool `{t}` (GET /api/v1/tools)")),
        }
    }
    if let Some(m) = &a.model
        && (m.is_empty() || m.len() > 128)
    {
        return bad("`model` must be 1-128 characters or null".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_and_slugs() {
        assert!(valid_agent_id("model-scout"));
        assert!(valid_agent_id("a1_b"));
        assert!(!valid_agent_id("-a"));
        assert!(!valid_agent_id("A"));
        assert!(!valid_agent_id(&"a".repeat(65)));
        assert_eq!(slug("My  Agent!"), "my-agent");
        assert!(slug("Агент").starts_with("agent-"));
        for p in presets::presets(0) {
            check_agent(&p).unwrap();
        }
        let mut p = presets::presets(0).remove(0);
        p.tools.push("chat".into());
        assert!(check_agent(&p).unwrap_err().to_string().contains("MCP only"));
        p.tools = vec!["shell".into()];
        assert!(check_agent(&p).unwrap_err().to_string().contains("unknown tool"));
    }
}
