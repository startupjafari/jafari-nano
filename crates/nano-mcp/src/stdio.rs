//! The stdio transport: one JSON-RPC message per line on stdin, one per line on stdout
//! (messages never contain a raw new line: JSON escapes them). Logging goes to stderr only.
//!
//! [`serve`] reads messages and hands each to an [`Upstream`], writing back whatever it
//! answers. Requests are handled one at a time, in order.

use crate::jsonrpc::{self, Incoming, RpcError};
use async_trait::async_trait;
use serde_json::Value;
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncWrite, AsyncWriteExt, BufReader};

/// Longest accepted line (one message). Longer lines are answered with a parse error and
/// skipped without being buffered whole.
pub const MAX_LINE_BYTES: usize = 4 * 1024 * 1024;

/// Where messages go: the daemon (HTTP bridge) or an in-process [`crate::Server`].
#[async_trait]
pub trait Upstream: Send {
    /// Deliver one validated message. `Ok(Some(response))` for requests, `Ok(None)` for
    /// notifications. `Err` = the message could not be delivered; requests are then
    /// answered with that error.
    async fn send(&mut self, msg: Incoming, raw: Value) -> Result<Option<Value>, RpcError>;
}

/// What [`serve`] did, for the caller's exit status and logs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StdioStats {
    pub messages: u64,
    pub errors: u64,
}

/// Read one line of at most [`MAX_LINE_BYTES`]. `Ok(None)` at end of input;
/// `Ok(Some(Err(())))` for an oversized line (consumed up to its end).
async fn read_line<R: AsyncRead + Unpin>(r: &mut BufReader<R>) -> std::io::Result<Option<Result<String, ()>>> {
    let mut buf = Vec::new();
    let mut oversized = false;
    loop {
        let chunk = r.fill_buf().await?;
        if chunk.is_empty() {
            return Ok(if buf.is_empty() && !oversized {
                None
            } else if oversized {
                Some(Err(()))
            } else {
                Some(Ok(String::from_utf8_lossy(&buf).into_owned()))
            });
        }
        let (take, done) = match chunk.iter().position(|b| *b == b'\n') {
            Some(i) => (i + 1, true),
            None => (chunk.len(), false),
        };
        if !oversized {
            if buf.len() + take > MAX_LINE_BYTES {
                oversized = true;
                buf = Vec::new();
            } else {
                buf.extend_from_slice(&chunk[..take]);
            }
        }
        r.consume(take);
        if done {
            return Ok(Some(if oversized { Err(()) } else { Ok(String::from_utf8_lossy(&buf).into_owned()) }));
        }
    }
}

async fn write_msg<W: AsyncWrite + Unpin>(w: &mut W, v: &Value) -> std::io::Result<()> {
    let mut line = serde_json::to_vec(v).unwrap_or_default();
    line.push(b'\n');
    w.write_all(&line).await?;
    w.flush().await
}

/// Serve until stdin closes (or a write fails: the client is gone).
pub async fn serve<R, W, U>(reader: R, mut writer: W, upstream: &mut U) -> std::io::Result<StdioStats>
where
    R: AsyncRead + Unpin,
    W: AsyncWrite + Unpin,
    U: Upstream + ?Sized,
{
    let mut r = BufReader::new(reader);
    let mut stats = StdioStats::default();
    while let Some(line) = read_line(&mut r).await? {
        let text = match line {
            Ok(t) => t,
            Err(()) => {
                stats.errors += 1;
                let e = RpcError::new(jsonrpc::PARSE_ERROR, format!("message longer than {MAX_LINE_BYTES} bytes"));
                write_msg(&mut writer, &jsonrpc::error(&Value::Null, &e)).await?;
                continue;
            }
        };
        let text = text.trim();
        if text.is_empty() {
            continue;
        }
        stats.messages += 1;
        let raw: Value = match serde_json::from_str(text) {
            Ok(v) => v,
            Err(e) => {
                stats.errors += 1;
                let e = RpcError::new(jsonrpc::PARSE_ERROR, format!("parse error: {e}"));
                write_msg(&mut writer, &jsonrpc::error(&Value::Null, &e)).await?;
                continue;
            }
        };
        let msg = match Incoming::from_value(raw.clone()) {
            Ok(m) => m,
            Err(e) => {
                stats.errors += 1;
                let id = raw.get("id").cloned().filter(|i| i.is_string() || i.is_number()).unwrap_or(Value::Null);
                write_msg(&mut writer, &jsonrpc::error(&id, &e)).await?;
                continue;
            }
        };
        let request_id = match &msg {
            Incoming::Request { id, .. } => Some(id.clone()),
            _ => None,
        };
        match upstream.send(msg, raw).await {
            Ok(Some(resp)) => write_msg(&mut writer, &resp).await?,
            Ok(None) => {}
            Err(e) => {
                stats.errors += 1;
                if let Some(id) = request_id {
                    write_msg(&mut writer, &jsonrpc::error(&id, &e)).await?;
                }
            }
        }
    }
    Ok(stats)
}

/// An in-process server as the upstream (tests, embedding).
#[derive(Debug)]
pub struct Local<'a, H: crate::Handler> {
    pub server: &'a crate::Server<H>,
    pub ctx: &'a H::Ctx,
    pub session: crate::SessionState,
}

#[async_trait]
impl<H: crate::Handler> Upstream for Local<'_, H>
where
    H::Ctx: Sync,
{
    async fn send(&mut self, msg: Incoming, _raw: Value) -> Result<Option<Value>, RpcError> {
        Ok(self.server.handle(self.ctx, &mut self.session, msg).await)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[tokio::test]
    async fn stdio_round_trip_with_errors() {
        let s = crate::tests::server();
        let mut up = Local { server: &s, ctx: &(), session: Default::default() };
        let input = [
            json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18", "capabilities": {}}}).to_string(),
            json!({"jsonrpc": "2.0", "method": "notifications/initialized"}).to_string(),
            String::new(),
            "not json".to_string(),
            json!({"jsonrpc": "2.0", "id": 7, "method": 1}).to_string(),
            json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "echo", "arguments": {"x": "ü\n"}}}).to_string(),
            "x".repeat(MAX_LINE_BYTES + 10),
            json!({"jsonrpc": "2.0", "id": 3, "method": "ping"}).to_string(),
        ]
        .join("\n");
        let mut out = Vec::new();
        let stats = serve(input.as_bytes(), &mut out, &mut up).await.unwrap();
        let lines: Vec<Value> =
            String::from_utf8(out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        assert_eq!(lines.len(), 6, "{lines:?}");
        assert_eq!(lines[0]["id"], 1);
        assert_eq!(lines[1]["error"]["code"], jsonrpc::PARSE_ERROR);
        assert_eq!(lines[2]["id"], 7);
        assert_eq!(lines[2]["error"]["code"], jsonrpc::INVALID_REQUEST);
        assert_eq!(lines[3]["result"]["structuredContent"], json!({"x": "ü\n"}));
        assert_eq!(lines[4]["error"]["code"], jsonrpc::PARSE_ERROR, "oversized line");
        assert_eq!(lines[5], json!({"jsonrpc": "2.0", "id": 3, "result": {}}));
        assert_eq!(stats.errors, 3);
        assert!(up.session.initialized);
    }

    struct Down;

    #[async_trait]
    impl Upstream for Down {
        async fn send(&mut self, _msg: Incoming, _raw: Value) -> Result<Option<Value>, RpcError> {
            Err(RpcError::new(jsonrpc::UPSTREAM_UNAVAILABLE, "daemon is not running"))
        }
    }

    #[tokio::test]
    async fn upstream_failures_answer_requests_only() {
        let input = format!(
            "{}\n{}\n",
            json!({"jsonrpc": "2.0", "method": "notifications/initialized"}),
            json!({"jsonrpc": "2.0", "id": "a", "method": "ping"})
        );
        let mut out = Vec::new();
        serve(input.as_bytes(), &mut out, &mut Down).await.unwrap();
        let text = String::from_utf8(out).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 1);
        let v: Value = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(v["id"], "a");
        assert_eq!(v["error"]["code"], jsonrpc::UPSTREAM_UNAVAILABLE);
    }
}
