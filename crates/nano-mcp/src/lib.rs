//! # nano-mcp
//!
//! The Model Context Protocol (MCP, specification 2025-06-18) for Jafari Nano.
//!
//! - [`jsonrpc`]: JSON-RPC 2.0 messages and error codes (no batches: removed in 2025-06-18);
//! - [`Server`]: the method dispatcher (`initialize`, `ping`, `tools/*`, `resources/*`,
//!   `prompts/*`, notifications) over a [`Handler`] that supplies the actual tools,
//!   resources and prompts;
//! - [`stdio`]: the stdio transport (newline-delimited JSON on stdin/stdout) pumping
//!   messages to an [`stdio::Upstream`] — in `jafari-nano mcp` that is the daemon's
//!   Streamable HTTP endpoint, so the daemon is the only place where tools run.
//!
//! The crate has no HTTP code: the Streamable HTTP transport (`POST /mcp`, sessions,
//! `Origin` checks) lives in the daemon (`nano-api`), which owns authentication.

pub mod jsonrpc;
pub mod stdio;
pub mod types;

pub use jsonrpc::{Incoming, RpcError};
pub use types::*;

use async_trait::async_trait;
use serde_json::{Value, json};

/// The protocol revision this server implements.
pub const PROTOCOL_VERSION: &str = "2025-06-18";
/// Revisions a client may ask for (the newest first). Older ones get [`PROTOCOL_VERSION`].
pub const SUPPORTED_VERSIONS: [&str; 3] = ["2025-06-18", "2025-03-26", "2024-11-05"];

/// The version to answer an `initialize` with: the client's when supported, else ours.
pub fn negotiate_version(requested: Option<&str>) -> &'static str {
    requested.and_then(|r| SUPPORTED_VERSIONS.iter().find(|v| **v == r).copied()).unwrap_or(PROTOCOL_VERSION)
}

/// What the server offers. `C` is the per-request context (caller identity, cancellation).
#[async_trait]
pub trait Handler: Send + Sync {
    type Ctx: Send + Sync;

    /// Tools visible to this caller.
    async fn list_tools(&self, ctx: &Self::Ctx) -> Result<Vec<Tool>, RpcError>;

    /// Run a tool. Tool failures are a result with `is_error: true`; `Err` is reserved for
    /// protocol errors (unknown tool, invalid arguments shape).
    async fn call_tool(&self, ctx: &Self::Ctx, name: &str, arguments: Value) -> Result<CallToolResult, RpcError>;

    async fn list_resources(&self, _ctx: &Self::Ctx) -> Result<Vec<Resource>, RpcError> {
        Ok(Vec::new())
    }

    async fn list_resource_templates(&self, _ctx: &Self::Ctx) -> Result<Vec<ResourceTemplate>, RpcError> {
        Ok(Vec::new())
    }

    async fn read_resource(&self, _ctx: &Self::Ctx, uri: &str) -> Result<Vec<ResourceContents>, RpcError> {
        Err(RpcError::resource_not_found(uri))
    }

    async fn list_prompts(&self, _ctx: &Self::Ctx) -> Result<Vec<Prompt>, RpcError> {
        Ok(Vec::new())
    }

    async fn get_prompt(&self, _ctx: &Self::Ctx, name: &str, _arguments: Value) -> Result<GetPromptResult, RpcError> {
        Err(RpcError::invalid_params(format!("unknown prompt `{name}`")))
    }
}

/// State of one MCP session kept by the transport.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SessionState {
    /// Negotiated protocol version (`None` before `initialize`).
    pub protocol: Option<String>,
    /// `notifications/initialized` was received.
    pub initialized: bool,
    pub client_name: Option<String>,
}

/// The dispatcher.
#[derive(Debug, Clone)]
pub struct Server<H> {
    handler: H,
    info: Implementation,
    instructions: Option<String>,
}

impl<H: Handler> Server<H> {
    pub fn new(handler: H, info: Implementation, instructions: Option<String>) -> Self {
        Server { handler, info, instructions }
    }

    pub fn handler(&self) -> &H {
        &self.handler
    }

    /// Handle one incoming message. Returns the response for requests, `None` for
    /// notifications and responses.
    pub async fn handle(&self, ctx: &H::Ctx, session: &mut SessionState, msg: Incoming) -> Option<Value> {
        match msg {
            Incoming::Request { id, method, params } => {
                let result = self.dispatch(ctx, session, &method, params).await;
                Some(match result {
                    Ok(v) => jsonrpc::result(&id, v),
                    Err(e) => jsonrpc::error(&id, &e),
                })
            }
            Incoming::Notification { method, .. } => {
                if method == "notifications/initialized" {
                    session.initialized = true;
                }
                // `notifications/cancelled`: requests are answered in order on one task;
                // a cancelled request's answer is simply ignored by the client (allowed by
                // the specification).
                None
            }
            Incoming::Response { .. } => None,
        }
    }

    /// Parse and handle one raw message (a JSON text). Parse errors get a response with
    /// `id: null`.
    pub async fn handle_value(&self, ctx: &H::Ctx, session: &mut SessionState, raw: Value) -> Option<Value> {
        match Incoming::from_value(raw) {
            Ok(m) => self.handle(ctx, session, m).await,
            Err(e) => Some(jsonrpc::error(&Value::Null, &e)),
        }
    }

    async fn dispatch(
        &self,
        ctx: &H::Ctx,
        session: &mut SessionState,
        method: &str,
        params: Option<Value>,
    ) -> Result<Value, RpcError> {
        let params = params.unwrap_or(Value::Null);
        if session.protocol.is_none() && !matches!(method, "initialize" | "ping") {
            return Err(RpcError::new(
                jsonrpc::NOT_INITIALIZED,
                "the session is not initialized: send `initialize` first",
            ));
        }
        match method {
            "initialize" => {
                let p: InitializeParams = parse_params(params)?;
                let version = negotiate_version(Some(&p.protocol_version));
                session.protocol = Some(version.to_string());
                session.client_name = p.client_info.map(|c| c.name);
                let result = InitializeResult {
                    protocol_version: version.to_string(),
                    capabilities: json!({
                        "tools": { "listChanged": false },
                        "resources": { "subscribe": false, "listChanged": false },
                        "prompts": { "listChanged": false },
                    }),
                    server_info: self.info.clone(),
                    instructions: self.instructions.clone(),
                };
                to_value(&result)
            }
            "ping" => Ok(json!({})),
            "tools/list" => {
                let tools = self.handler.list_tools(ctx).await?;
                Ok(json!({ "tools": tools }))
            }
            "tools/call" => {
                let p: CallToolParams = parse_params(params)?;
                let args = p.arguments.unwrap_or_else(|| json!({}));
                if !args.is_object() {
                    return Err(RpcError::invalid_params("`arguments` must be an object"));
                }
                let r = self.handler.call_tool(ctx, &p.name, args).await?;
                to_value(&r)
            }
            "resources/list" => {
                let resources = self.handler.list_resources(ctx).await?;
                Ok(json!({ "resources": resources }))
            }
            "resources/templates/list" => {
                let t = self.handler.list_resource_templates(ctx).await?;
                Ok(json!({ "resourceTemplates": t }))
            }
            "resources/read" => {
                let p: ReadResourceParams = parse_params(params)?;
                let contents = self.handler.read_resource(ctx, &p.uri).await?;
                Ok(json!({ "contents": contents }))
            }
            "prompts/list" => {
                let prompts = self.handler.list_prompts(ctx).await?;
                Ok(json!({ "prompts": prompts }))
            }
            "prompts/get" => {
                let p: GetPromptParams = parse_params(params)?;
                let r = self.handler.get_prompt(ctx, &p.name, p.arguments.unwrap_or_else(|| json!({}))).await?;
                to_value(&r)
            }
            "logging/setLevel" | "completion/complete" | "resources/subscribe" | "resources/unsubscribe" => Err(
                RpcError::new(jsonrpc::METHOD_NOT_FOUND, format!("`{method}` is not offered (see the capabilities)")),
            ),
            other => Err(RpcError::new(jsonrpc::METHOD_NOT_FOUND, format!("unknown method `{other}`"))),
        }
    }
}

fn parse_params<T: serde::de::DeserializeOwned>(params: Value) -> Result<T, RpcError> {
    let params = if params.is_null() { json!({}) } else { params };
    serde_json::from_value(params).map_err(|e| RpcError::invalid_params(format!("invalid params: {e}")))
}

fn to_value<T: serde::Serialize>(v: &T) -> Result<Value, RpcError> {
    serde_json::to_value(v).map_err(|e| RpcError::internal(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug)]
    pub(crate) struct Echo;

    #[async_trait]
    impl Handler for Echo {
        type Ctx = ();
        async fn list_tools(&self, _: &()) -> Result<Vec<Tool>, RpcError> {
            Ok(vec![Tool::new("echo", "Echo", "Returns its input", json!({"type": "object"}))])
        }
        async fn call_tool(&self, _: &(), name: &str, args: Value) -> Result<CallToolResult, RpcError> {
            match name {
                "echo" => Ok(CallToolResult::json(args)),
                other => Err(RpcError::invalid_params(format!("unknown tool `{other}`"))),
            }
        }
    }

    pub(crate) fn server() -> Server<Echo> {
        Server::new(Echo, Implementation::new("test", "1.0"), Some("hi".into()))
    }

    async fn call(s: &Server<Echo>, st: &mut SessionState, v: Value) -> Option<Value> {
        s.handle_value(&(), st, v).await
    }

    #[tokio::test]
    async fn lifecycle_and_methods() {
        let s = server();
        let mut st = SessionState::default();
        let e = call(&s, &mut st, json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})).await.unwrap();
        assert_eq!(e["error"]["code"], jsonrpc::NOT_INITIALIZED);
        let ping = call(&s, &mut st, json!({"jsonrpc": "2.0", "id": "p", "method": "ping"})).await.unwrap();
        assert_eq!(ping, json!({"jsonrpc": "2.0", "id": "p", "result": {}}));
        let init = json!({"jsonrpc": "2.0", "id": 2, "method": "initialize", "params": {
            "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "c", "version": "1"}}});
        let r = call(&s, &mut st, init).await.unwrap();
        assert_eq!(r["result"]["protocolVersion"], "2025-06-18");
        assert_eq!(r["result"]["serverInfo"]["name"], "test");
        assert_eq!(r["result"]["instructions"], "hi");
        assert!(r["result"]["capabilities"]["tools"].is_object());
        assert!(call(&s, &mut st, json!({"jsonrpc": "2.0", "method": "notifications/initialized"})).await.is_none());
        assert!(st.initialized);
        let r = call(&s, &mut st, json!({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})).await.unwrap();
        assert_eq!(r["result"]["tools"][0]["name"], "echo");
        assert_eq!(r["result"]["tools"][0]["inputSchema"]["type"], "object");
        let r = call(&s, &mut st, json!({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "echo", "arguments": {"a": 1}}})).await.unwrap();
        assert_eq!(r["result"]["structuredContent"], json!({"a": 1}));
        assert_eq!(r["result"]["isError"], false);
        assert_eq!(r["result"]["content"][0]["type"], "text");
        let r =
            call(&s, &mut st, json!({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "nope"}}))
                .await
                .unwrap();
        assert_eq!(r["error"]["code"], jsonrpc::INVALID_PARAMS);
        let r = call(
            &s,
            &mut st,
            json!({"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "echo", "arguments": [1]}}),
        )
        .await
        .unwrap();
        assert_eq!(r["error"]["code"], jsonrpc::INVALID_PARAMS);
        let r = call(&s, &mut st, json!({"jsonrpc": "2.0", "id": 7, "method": "nope/nope"})).await.unwrap();
        assert_eq!(r["error"]["code"], jsonrpc::METHOD_NOT_FOUND);
        let r = call(
            &s,
            &mut st,
            json!({"jsonrpc": "2.0", "id": 8, "method": "resources/read", "params": {"uri": "x://y"}}),
        )
        .await
        .unwrap();
        assert_eq!(r["error"]["code"], jsonrpc::RESOURCE_NOT_FOUND);
        let r = call(&s, &mut st, json!({"jsonrpc": "2.0", "id": 9, "method": "prompts/list"})).await.unwrap();
        assert_eq!(r["result"]["prompts"], json!([]));
        // Unknown versions get ours.
        let mut st2 = SessionState::default();
        let r = call(&s, &mut st2, json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "1999-01-01", "capabilities": {}}})).await.unwrap();
        assert_eq!(r["result"]["protocolVersion"], PROTOCOL_VERSION);
        let r = call(&s, &mut st2, json!({"jsonrpc": "2.0", "id": 2, "method": "initialize", "params": {"protocolVersion": "2025-03-26", "capabilities": {}}})).await.unwrap();
        assert_eq!(r["result"]["protocolVersion"], "2025-03-26");
    }

    #[tokio::test]
    async fn malformed_messages_get_errors() {
        let s = server();
        let mut st = SessionState::default();
        for (bad, code) in [
            (json!([{"jsonrpc": "2.0", "id": 1, "method": "ping"}]), jsonrpc::INVALID_REQUEST),
            (json!({"jsonrpc": "1.0", "id": 1, "method": "ping"}), jsonrpc::INVALID_REQUEST),
            (json!({"jsonrpc": "2.0", "id": {"x": 1}, "method": "ping"}), jsonrpc::INVALID_REQUEST),
            (json!({"jsonrpc": "2.0", "id": 1, "method": 5}), jsonrpc::INVALID_REQUEST),
            (json!("hello"), jsonrpc::INVALID_REQUEST),
        ] {
            let r = call(&s, &mut st, bad.clone()).await.unwrap();
            assert_eq!(r["error"]["code"], code, "{bad}");
            assert_eq!(r["jsonrpc"], "2.0");
        }
        let r = call(
            &s,
            &mut st,
            json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": 5}}),
        )
        .await
        .unwrap();
        assert_eq!(r["error"]["code"], jsonrpc::INVALID_PARAMS);
        // A response from the client is accepted silently.
        assert!(call(&s, &mut st, json!({"jsonrpc": "2.0", "id": 1, "result": {}})).await.is_none());
    }
}
