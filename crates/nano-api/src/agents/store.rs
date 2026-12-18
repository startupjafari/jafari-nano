//! Agents and their runs in the daemon's SQLite database (`nano.db`, tables `agent_*`,
//! versioned through `agent_meta.schema_version` like the other stores).

use nano_core::{NanoError, NanoResult};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::Path;
use std::sync::Mutex;

pub const SCHEMA_VERSION: i64 = 1;
/// Runs kept per agent (older ones are deleted when a run starts).
pub const KEEP_RUNS_PER_AGENT: i64 = 100;
pub const MAX_STEPS: u32 = 16;
pub const MAX_NAME: usize = 80;
pub const MAX_DESCRIPTION: usize = 500;
pub const MAX_SYSTEM_PROMPT: usize = 8000;
pub const MAX_TOOLS: usize = 32;

fn db_err(e: rusqlite::Error) -> NanoError {
    NanoError::Internal(format!("agents database: {e}"))
}

/// A stored agent.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Agent {
    pub id: String,
    pub name: String,
    pub description: String,
    /// `None`: the daemon picks a chat model when a run starts.
    pub model: Option<String>,
    pub system_prompt: String,
    pub tools: Vec<String>,
    pub max_steps: u32,
    pub temperature: f32,
    /// Created by the daemon on first start (editable and deletable like any other).
    pub preset: bool,
    pub created_at: i64,
    pub updated_at: i64,
}

/// Status of a run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RunStatus {
    Running,
    Completed,
    Failed,
    Cancelled,
}

impl RunStatus {
    fn as_str(self) -> &'static str {
        match self {
            RunStatus::Running => "running",
            RunStatus::Completed => "completed",
            RunStatus::Failed => "failed",
            RunStatus::Cancelled => "cancelled",
        }
    }
    fn parse(s: &str) -> RunStatus {
        match s {
            "running" => RunStatus::Running,
            "completed" => RunStatus::Completed,
            "cancelled" => RunStatus::Cancelled,
            _ => RunStatus::Failed,
        }
    }
}

/// A run with its transcript (`events` = the SSE events).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Run {
    pub id: String,
    pub agent_id: String,
    #[serde(skip)]
    pub tenant: String,
    pub model: Option<String>,
    pub status: RunStatus,
    pub input: String,
    pub output: Option<String>,
    pub error: Option<Value>,
    pub events: Vec<Value>,
    pub steps: u32,
    pub started_at: i64,
    pub finished_at: Option<i64>,
}

impl Run {
    /// The list form: no events, input shortened.
    pub fn summary(&self) -> Value {
        let input: String = self.input.chars().take(200).collect();
        serde_json::json!({
            "id": self.id, "agent_id": self.agent_id, "model": self.model, "status": self.status,
            "input": input, "started_at": self.started_at, "finished_at": self.finished_at, "steps": self.steps,
        })
    }
}

#[derive(Debug)]
pub struct AgentStore {
    conn: Mutex<Connection>,
}

impl AgentStore {
    pub fn open(path: &Path) -> NanoResult<AgentStore> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        Self::init(Connection::open(path).map_err(db_err)?)
    }

    pub fn open_in_memory() -> NanoResult<AgentStore> {
        Self::init(Connection::open_in_memory().map_err(db_err)?)
    }

    fn init(conn: Connection) -> NanoResult<AgentStore> {
        conn.busy_timeout(std::time::Duration::from_secs(5)).map_err(db_err)?;
        let _: Option<String> =
            conn.query_row("PRAGMA journal_mode=WAL", [], |r| r.get(0)).optional().map_err(db_err)?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS agent_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
             CREATE TABLE IF NOT EXISTS agent_agents (
                 id TEXT PRIMARY KEY,
                 name TEXT NOT NULL,
                 description TEXT NOT NULL,
                 model TEXT,
                 system_prompt TEXT NOT NULL,
                 tools_json TEXT NOT NULL,
                 max_steps INTEGER NOT NULL,
                 temperature REAL NOT NULL,
                 preset INTEGER NOT NULL DEFAULT 0,
                 created_at INTEGER NOT NULL,
                 updated_at INTEGER NOT NULL
             );
             CREATE TABLE IF NOT EXISTS agent_runs (
                 id TEXT PRIMARY KEY,
                 agent_id TEXT NOT NULL,
                 tenant TEXT NOT NULL,
                 model TEXT,
                 status TEXT NOT NULL,
                 input TEXT NOT NULL,
                 output TEXT,
                 error_json TEXT,
                 events_json TEXT NOT NULL,
                 steps INTEGER NOT NULL,
                 started_at INTEGER NOT NULL,
                 finished_at INTEGER
             );
             CREATE INDEX IF NOT EXISTS agent_runs_by_agent ON agent_runs (agent_id, started_at);",
        )
        .map_err(db_err)?;
        let version: Option<String> = conn
            .query_row("SELECT value FROM agent_meta WHERE key = 'schema_version'", [], |r| r.get(0))
            .optional()
            .map_err(db_err)?;
        let store = AgentStore { conn: Mutex::new(conn) };
        match version.as_deref().map(str::parse::<i64>) {
            None => {
                // First start: the schema is new, seed the presets once.
                let now = super::now();
                for a in super::presets::presets(now) {
                    store.insert(&a)?;
                }
                store
                    .lock()
                    .execute(
                        "INSERT INTO agent_meta (key, value) VALUES ('schema_version', ?1)",
                        params![SCHEMA_VERSION.to_string()],
                    )
                    .map_err(db_err)?;
            }
            Some(Ok(v)) if v == SCHEMA_VERSION => {}
            Some(v) => {
                return Err(NanoError::Internal(format!(
                    "agents schema version {v:?} is not supported (expected {SCHEMA_VERSION})"
                )));
            }
        }
        // Runs interrupted by a daemon exit.
        store
            .lock()
            .execute(
                "UPDATE agent_runs SET status = 'failed', finished_at = started_at,
                 error_json = '{\"code\":\"interrupted\",\"message\":\"the daemon stopped during the run\"}'
                 WHERE status = 'running'",
                [],
            )
            .map_err(db_err)?;
        Ok(store)
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Connection> {
        self.conn.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn list(&self) -> NanoResult<Vec<Agent>> {
        let c = self.lock();
        let mut st = c
            .prepare(
                "SELECT id, name, description, model, system_prompt, tools_json, max_steps, temperature, preset,
                 created_at, updated_at FROM agent_agents ORDER BY preset DESC, created_at, id",
            )
            .map_err(db_err)?;
        let rows = st.query_map([], row_agent).map_err(db_err)?;
        rows.collect::<Result<Vec<_>, _>>().map_err(db_err)
    }

    pub fn get(&self, id: &str) -> NanoResult<Agent> {
        let c = self.lock();
        c.query_row(
            "SELECT id, name, description, model, system_prompt, tools_json, max_steps, temperature, preset,
             created_at, updated_at FROM agent_agents WHERE id = ?1",
            params![id],
            row_agent,
        )
        .optional()
        .map_err(db_err)?
        .ok_or_else(|| NanoError::NotFound { kind: "agent", id: id.to_string() })
    }

    pub fn insert(&self, a: &Agent) -> NanoResult<()> {
        let tools = serde_json::to_string(&a.tools).map_err(|e| NanoError::Internal(e.to_string()))?;
        let n = self
            .lock()
            .execute(
                "INSERT OR IGNORE INTO agent_agents (id, name, description, model, system_prompt, tools_json, max_steps,
                 temperature, preset, created_at, updated_at) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
                params![
                    a.id,
                    a.name,
                    a.description,
                    a.model,
                    a.system_prompt,
                    tools,
                    a.max_steps,
                    f64::from(a.temperature),
                    a.preset,
                    a.created_at,
                    a.updated_at
                ],
            )
            .map_err(db_err)?;
        if n == 0 {
            return Err(NanoError::InvalidInput(format!("agent `{}` already exists", a.id)));
        }
        Ok(())
    }

    pub fn update(&self, a: &Agent) -> NanoResult<()> {
        let tools = serde_json::to_string(&a.tools).map_err(|e| NanoError::Internal(e.to_string()))?;
        let n = self
            .lock()
            .execute(
                "UPDATE agent_agents SET name = ?2, description = ?3, model = ?4, system_prompt = ?5, tools_json = ?6,
                 max_steps = ?7, temperature = ?8, updated_at = ?9 WHERE id = ?1",
                params![
                    a.id,
                    a.name,
                    a.description,
                    a.model,
                    a.system_prompt,
                    tools,
                    a.max_steps,
                    f64::from(a.temperature),
                    a.updated_at
                ],
            )
            .map_err(db_err)?;
        if n == 0 {
            return Err(NanoError::NotFound { kind: "agent", id: a.id.clone() });
        }
        Ok(())
    }

    /// Delete an agent and its runs.
    pub fn delete(&self, id: &str) -> NanoResult<()> {
        let c = self.lock();
        let n = c.execute("DELETE FROM agent_agents WHERE id = ?1", params![id]).map_err(db_err)?;
        if n == 0 {
            return Err(NanoError::NotFound { kind: "agent", id: id.to_string() });
        }
        c.execute("DELETE FROM agent_runs WHERE agent_id = ?1", params![id]).map_err(db_err)?;
        Ok(())
    }

    /// Store a run (insert or replace) and keep the newest runs of its agent.
    pub fn save_run(&self, r: &Run) -> NanoResult<()> {
        let events = serde_json::to_string(&r.events).map_err(|e| NanoError::Internal(e.to_string()))?;
        let error = r.error.as_ref().map(Value::to_string);
        let c = self.lock();
        c.execute(
            "INSERT OR REPLACE INTO agent_runs (id, agent_id, tenant, model, status, input, output, error_json,
             events_json, steps, started_at, finished_at) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
            params![
                r.id,
                r.agent_id,
                r.tenant,
                r.model,
                r.status.as_str(),
                r.input,
                r.output,
                error,
                events,
                r.steps,
                r.started_at,
                r.finished_at
            ],
        )
        .map_err(db_err)?;
        c.execute(
            "DELETE FROM agent_runs WHERE agent_id = ?1 AND id NOT IN
             (SELECT id FROM agent_runs WHERE agent_id = ?1 ORDER BY started_at DESC, rowid DESC LIMIT ?2)",
            params![r.agent_id, KEEP_RUNS_PER_AGENT],
        )
        .map_err(db_err)?;
        Ok(())
    }

    /// Runs of an agent, newest first; `tenant` = only that tenant's.
    pub fn runs(&self, agent_id: &str, tenant: Option<&str>, limit: usize) -> NanoResult<Vec<Run>> {
        let c = self.lock();
        let mut st = c
            .prepare(
                "SELECT id, agent_id, tenant, model, status, input, output, error_json, '[]', steps, started_at,
                 finished_at FROM agent_runs WHERE agent_id = ?1 AND (?2 IS NULL OR tenant = ?2)
                 ORDER BY started_at DESC, rowid DESC LIMIT ?3",
            )
            .map_err(db_err)?;
        let rows = st.query_map(params![agent_id, tenant, limit as i64], row_run).map_err(db_err)?;
        rows.collect::<Result<Vec<_>, _>>().map_err(db_err)
    }

    pub fn run(&self, agent_id: &str, run_id: &str) -> NanoResult<Run> {
        let c = self.lock();
        c.query_row(
            "SELECT id, agent_id, tenant, model, status, input, output, error_json, events_json, steps, started_at,
             finished_at FROM agent_runs WHERE agent_id = ?1 AND id = ?2",
            params![agent_id, run_id],
            row_run,
        )
        .optional()
        .map_err(db_err)?
        .ok_or_else(|| NanoError::NotFound { kind: "run", id: run_id.to_string() })
    }
}

fn row_agent(r: &rusqlite::Row<'_>) -> rusqlite::Result<Agent> {
    let tools: String = r.get(5)?;
    let temperature: f64 = r.get(7)?;
    Ok(Agent {
        id: r.get(0)?,
        name: r.get(1)?,
        description: r.get(2)?,
        model: r.get(3)?,
        system_prompt: r.get(4)?,
        tools: serde_json::from_str(&tools).unwrap_or_default(),
        max_steps: r.get(6)?,
        temperature: temperature as f32,
        preset: r.get(8)?,
        created_at: r.get(9)?,
        updated_at: r.get(10)?,
    })
}

fn row_run(r: &rusqlite::Row<'_>) -> rusqlite::Result<Run> {
    let status: String = r.get(4)?;
    let error: Option<String> = r.get(7)?;
    let events: String = r.get(8)?;
    Ok(Run {
        id: r.get(0)?,
        agent_id: r.get(1)?,
        tenant: r.get(2)?,
        model: r.get(3)?,
        status: RunStatus::parse(&status),
        input: r.get(5)?,
        output: r.get(6)?,
        error: error.and_then(|e| serde_json::from_str(&e).ok()),
        events: serde_json::from_str(&events).unwrap_or_default(),
        steps: r.get(9)?,
        started_at: r.get(10)?,
        finished_at: r.get(11)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(id: &str, t: i64) -> Run {
        Run {
            id: id.into(),
            agent_id: "calculator".into(),
            tenant: "local".into(),
            model: Some("m".into()),
            status: RunStatus::Completed,
            input: "2+2".into(),
            output: Some("4".into()),
            error: None,
            events: vec![serde_json::json!({"type": "final", "content": "4"})],
            steps: 1,
            started_at: t,
            finished_at: Some(t),
        }
    }

    #[test]
    fn crud_presets_runs_and_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nano.db");
        let s = AgentStore::open(&path).unwrap();
        let ids: Vec<String> = s.list().unwrap().into_iter().map(|a| a.id).collect();
        assert_eq!(ids, ["calculator", "model-scout", "optimizer-assistant"], "presets seeded once");
        let mut a = s.get("calculator").unwrap();
        assert!(a.preset);
        a.name = "Calc".into();
        a.updated_at += 1;
        s.update(&a).unwrap();
        assert_eq!(s.get("calculator").unwrap().name, "Calc");
        assert!(s.insert(&a).is_err(), "duplicate id");
        for i in 0..(KEEP_RUNS_PER_AGENT + 5) {
            s.save_run(&run(&format!("r{i}"), i)).unwrap();
        }
        let runs = s.runs("calculator", None, 1000).unwrap();
        assert_eq!(runs.len() as i64, KEEP_RUNS_PER_AGENT);
        assert_eq!(runs[0].id, format!("r{}", KEEP_RUNS_PER_AGENT + 4), "newest first");
        assert!(runs[0].events.is_empty(), "list has no transcripts");
        assert_eq!(s.run("calculator", &runs[0].id).unwrap().events.len(), 1);
        assert!(s.runs("calculator", Some("other"), 10).unwrap().is_empty());
        let mut running = run("live", 10_000);
        running.status = RunStatus::Running;
        s.save_run(&running).unwrap();
        s.delete("model-scout").unwrap();
        drop(s);
        // Reopen: presets are not re-created, interrupted runs are failed.
        let s = AgentStore::open(&path).unwrap();
        assert!(s.get("model-scout").is_err());
        assert_eq!(s.get("calculator").unwrap().name, "Calc");
        let r = s.run("calculator", "live").unwrap();
        assert_eq!(r.status, RunStatus::Failed);
        assert_eq!(r.error.unwrap()["code"], "interrupted");
        s.delete("calculator").unwrap();
        assert!(s.runs("calculator", None, 10).unwrap().is_empty(), "runs go with the agent");
        assert_eq!(s.delete("calculator").unwrap_err().code(), "not_found");
    }
}
