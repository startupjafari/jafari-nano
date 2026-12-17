//! `jafari-nano mcp`: an MCP server on stdin/stdout for AI clients (Claude Desktop,
//! Claude Code, Cursor, Jafari Terminal) that start local servers as a subprocess.
//!
//! It is a bridge, not a second server: every message goes to the running daemon's
//! Streamable HTTP endpoint (`POST /mcp`) through nano-client, so tools run in the daemon
//! with its configuration, its loaded models and its API-key rules (`JAFARI_NANO_URL`,
//! `JAFARI_NANO_API_KEY` as for every client command). stdout carries only protocol
//! messages; diagnostics go to stderr in the user's language (`i18n::catalog::mcp`).
//! When the daemon restarts, the bridge opens a new session with the client's original
//! `initialize` and retries once.

use crate::context::Context;
use crate::daemon;
use crate::i18n::catalog::mcp as m;
use crate::output::Report;
use async_trait::async_trait;
use nano_client::NanoClient;
use nano_core::NanoResult;
use nano_mcp::Incoming;
use nano_mcp::jsonrpc::{self, RpcError};
use nano_mcp::stdio::{self, Upstream};
use serde_json::{Value, json};
use std::io::Write;

fn eprint(line: &str) {
    let _ = writeln!(std::io::stderr().lock(), "jafari-nano mcp: {line}");
}

/// Forwards messages to the daemon's `/mcp`.
struct Bridge {
    client: NanoClient,
    session: Option<String>,
    protocol: Option<String>,
    /// The client's `initialize`, replayed when the daemon lost the session.
    init: Option<Value>,
}

fn upstream_error(e: impl std::fmt::Display) -> RpcError {
    RpcError::new(jsonrpc::UPSTREAM_UNAVAILABLE, format!("the Jafari Nano daemon is unreachable: {e}"))
}

impl Bridge {
    async fn post(&self, raw: &Value) -> Result<nano_client::McpReply, RpcError> {
        self.client.mcp_post(raw, self.session.as_deref(), self.protocol.as_deref()).await.map_err(upstream_error)
    }

    /// Open a new daemon session with the stored `initialize`.
    async fn reinitialize(&mut self) -> Result<(), RpcError> {
        let Some(init) = self.init.clone() else { return Err(upstream_error("the MCP session expired")) };
        self.session = None;
        let r = self.post(&init).await?;
        self.session = r.session_id;
        if self.session.is_none() {
            return Err(upstream_error("the daemon refused to open a new MCP session"));
        }
        let note = json!({"jsonrpc": "2.0", "method": "notifications/initialized"});
        self.post(&note).await?;
        Ok(())
    }
}

/// The daemon's answer as a JSON-RPC response: its JSON-RPC body when it sent one, else an
/// error built from the API error envelope (401/403/429...).
fn as_response(id: Option<&Value>, r: &nano_client::McpReply) -> Option<Value> {
    let id = id?;
    match &r.body {
        Some(b) if b.get("jsonrpc").is_some() && (b.get("result").is_some() || b.get("error").is_some()) => {
            let mut b = b.clone();
            if b["id"].is_null() {
                b["id"] = id.clone();
            }
            Some(b)
        }
        other => {
            let msg = other
                .as_ref()
                .and_then(|b| b.pointer("/error/message"))
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| format!("HTTP {}", r.status));
            Some(jsonrpc::error(id, &RpcError::new(jsonrpc::INTERNAL_ERROR, msg)))
        }
    }
}

#[async_trait]
impl Upstream for Bridge {
    async fn send(&mut self, msg: Incoming, raw: Value) -> Result<Option<Value>, RpcError> {
        let id = match &msg {
            Incoming::Request { id, .. } => Some(id.clone()),
            _ => None,
        };
        let is_init = msg.method() == Some("initialize") && msg.is_request();
        if is_init {
            self.session = None;
            self.protocol = None;
        }
        let mut reply = self.post(&raw).await?;
        if reply.status == 404 && !is_init && self.init.is_some() {
            // The daemon restarted (sessions are in memory): new session, one retry.
            self.reinitialize().await?;
            reply = self.post(&raw).await?;
        }
        if is_init {
            self.init = Some(raw);
            self.session = reply.session_id.clone();
            self.protocol = reply
                .body
                .as_ref()
                .and_then(|b| b.pointer("/result/protocolVersion"))
                .and_then(Value::as_str)
                .map(str::to_string);
        }
        Ok(as_response(id.as_ref(), &reply))
    }
}

pub fn run(ctx: &Context) -> NanoResult<Report> {
    let cfg = ctx.config()?.config.clone();
    crate::rt::block_on(async move {
        let client = match daemon::connect(&cfg).await {
            Ok(Some((c, _))) => c,
            Ok(None) => {
                eprint(&crate::tr!(m::NO_DAEMON));
                return Ok(Report::empty().with_exit_code(7));
            }
            Err(e) => {
                eprint(&crate::tr!(m::NO_DAEMON_DETAIL, error = e));
                return Ok(Report::empty().with_exit_code(e.exit_code()));
            }
        };
        eprint(&crate::tr!(m::SERVING, address = client.base_url()));
        let mut bridge = Bridge { client, session: None, protocol: None, init: None };
        let res = stdio::serve(tokio::io::stdin(), tokio::io::stdout(), &mut bridge).await;
        if let Some(sid) = bridge.session.take() {
            let _ = bridge.client.mcp_delete(&sid).await;
        }
        eprint(&crate::tr!(m::ENDED));
        res.map(|_| Report::empty()).map_err(nano_core::NanoError::from)
    })?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replies_become_jsonrpc_responses() {
        let ok = nano_client::McpReply {
            status: 200,
            session_id: None,
            body: Some(json!({"jsonrpc": "2.0", "id": 1, "result": {}})),
        };
        assert_eq!(as_response(Some(&json!(1)), &ok).unwrap()["result"], json!({}));
        let denied = nano_client::McpReply {
            status: 401,
            session_id: None,
            body: Some(json!({"error": {"code": "permission_denied", "message": "missing API key"}})),
        };
        let r = as_response(Some(&json!("a")), &denied).unwrap();
        assert_eq!(r["id"], "a");
        assert_eq!(r["error"]["message"], "missing API key");
        let accepted = nano_client::McpReply { status: 202, session_id: None, body: None };
        assert!(as_response(None, &accepted).is_none());
    }
}
