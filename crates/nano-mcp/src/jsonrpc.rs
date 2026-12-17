//! JSON-RPC 2.0 messages as MCP uses them. Batches (JSON arrays) were removed in MCP
//! 2025-06-18 and are refused with `invalid request`.

use serde_json::{Value, json};

pub const PARSE_ERROR: i64 = -32700;
pub const INVALID_REQUEST: i64 = -32600;
pub const METHOD_NOT_FOUND: i64 = -32601;
pub const INVALID_PARAMS: i64 = -32602;
pub const INTERNAL_ERROR: i64 = -32603;
/// MCP: a resource URI that does not exist.
pub const RESOURCE_NOT_FOUND: i64 = -32002;
/// Server-defined: a request before `initialize`.
pub const NOT_INITIALIZED: i64 = -32000;
/// Server-defined: the upstream daemon could not be reached (stdio bridge).
pub const UPSTREAM_UNAVAILABLE: i64 = -32001;

/// A JSON-RPC error object.
#[derive(Debug, Clone, PartialEq)]
pub struct RpcError {
    pub code: i64,
    pub message: String,
    pub data: Option<Value>,
}

impl RpcError {
    pub fn new(code: i64, message: impl Into<String>) -> Self {
        RpcError { code, message: message.into(), data: None }
    }
    pub fn invalid_params(message: impl Into<String>) -> Self {
        RpcError::new(INVALID_PARAMS, message)
    }
    pub fn internal(message: impl Into<String>) -> Self {
        RpcError::new(INTERNAL_ERROR, message)
    }
    pub fn resource_not_found(uri: &str) -> Self {
        RpcError { data: Some(json!({ "uri": uri })), ..RpcError::new(RESOURCE_NOT_FOUND, "resource not found") }
    }
    pub fn with_data(mut self, data: Value) -> Self {
        self.data = Some(data);
        self
    }

    pub fn to_value(&self) -> Value {
        let mut v = json!({ "code": self.code, "message": self.message });
        if let Some(d) = &self.data {
            v["data"] = d.clone();
        }
        v
    }
}

impl std::fmt::Display for RpcError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} ({})", self.message, self.code)
    }
}

impl std::error::Error for RpcError {}

/// One message from the peer.
#[derive(Debug, Clone, PartialEq)]
pub enum Incoming {
    Request {
        id: Value,
        method: String,
        params: Option<Value>,
    },
    Notification {
        method: String,
        params: Option<Value>,
    },
    /// A response to a request we sent (the servers here send none, so it is ignored).
    Response {
        id: Value,
    },
}

fn valid_id(id: &Value) -> bool {
    // MCP: string or integer, never null.
    id.is_string() || id.as_i64().is_some() || id.as_u64().is_some()
}

impl Incoming {
    /// Validate a decoded message.
    pub fn from_value(v: Value) -> Result<Incoming, RpcError> {
        let Value::Object(mut o) = v else {
            let what = if v.is_array() { "batches are not supported (MCP 2025-06-18)" } else { "not an object" };
            return Err(RpcError::new(INVALID_REQUEST, format!("invalid JSON-RPC message: {what}")));
        };
        if o.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
            return Err(RpcError::new(INVALID_REQUEST, "`jsonrpc` must be \"2.0\""));
        }
        let id = o.remove("id");
        if let Some(id) = &id
            && !valid_id(id)
        {
            return Err(RpcError::new(INVALID_REQUEST, "`id` must be a string or an integer"));
        }
        match o.remove("method") {
            Some(Value::String(method)) => {
                let params = o.remove("params");
                if let Some(p) = &params
                    && !(p.is_object() || p.is_array())
                {
                    return Err(RpcError::new(INVALID_REQUEST, "`params` must be an object"));
                }
                Ok(match id {
                    Some(id) => Incoming::Request { id, method, params },
                    None => Incoming::Notification { method, params },
                })
            }
            Some(_) => Err(RpcError::new(INVALID_REQUEST, "`method` must be a string")),
            None => match id {
                Some(id) if o.contains_key("result") || o.contains_key("error") => Ok(Incoming::Response { id }),
                _ => Err(RpcError::new(INVALID_REQUEST, "neither a request, a notification nor a response")),
            },
        }
    }

    /// Parse a JSON text.
    pub fn parse(text: &str) -> Result<Incoming, RpcError> {
        let v: Value =
            serde_json::from_str(text).map_err(|e| RpcError::new(PARSE_ERROR, format!("parse error: {e}")))?;
        Incoming::from_value(v)
    }

    pub fn is_request(&self) -> bool {
        matches!(self, Incoming::Request { .. })
    }

    pub fn method(&self) -> Option<&str> {
        match self {
            Incoming::Request { method, .. } | Incoming::Notification { method, .. } => Some(method),
            Incoming::Response { .. } => None,
        }
    }
}

pub fn result(id: &Value, result: Value) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "result": result })
}

pub fn error(id: &Value, e: &RpcError) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "error": e.to_value() })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classification() {
        assert!(matches!(Incoming::parse(r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#), Ok(Incoming::Request { .. })));
        assert!(matches!(
            Incoming::parse(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#),
            Ok(Incoming::Notification { .. })
        ));
        assert!(matches!(Incoming::parse(r#"{"jsonrpc":"2.0","id":"a","result":{}}"#), Ok(Incoming::Response { .. })));
        assert_eq!(Incoming::parse("{").unwrap_err().code, PARSE_ERROR);
        assert_eq!(
            Incoming::parse(r#"{"jsonrpc":"2.0","id":null,"method":"ping"}"#).unwrap_err().code,
            INVALID_REQUEST
        );
        assert_eq!(
            Incoming::parse(r#"{"jsonrpc":"2.0","id":1,"method":"x","params":3}"#).unwrap_err().code,
            INVALID_REQUEST
        );
        assert_eq!(Incoming::parse(r#"{"jsonrpc":"2.0","id":1}"#).unwrap_err().code, INVALID_REQUEST);
        let deep = format!("{}{}", "[".repeat(100_000), "]".repeat(100_000));
        assert_eq!(Incoming::parse(&deep).unwrap_err().code, PARSE_ERROR, "recursion limit, no stack overflow");
    }
}
