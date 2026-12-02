//! Opaque string identifiers. Newtypes keep a model id from being passed where a
//! session id is expected.

use serde::{Deserialize, Serialize};
use std::fmt;

macro_rules! string_id {
    ($(#[$doc:meta])* $name:ident) => {
        $(#[$doc])*
        #[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
        #[serde(transparent)]
        pub struct $name(pub String);

        impl $name {
            pub fn new(value: impl Into<String>) -> Self {
                Self(value.into())
            }
            pub fn as_str(&self) -> &str {
                &self.0
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(&self.0)
            }
        }

        impl From<&str> for $name {
            fn from(value: &str) -> Self {
                Self(value.to_string())
            }
        }

        impl From<String> for $name {
            fn from(value: String) -> Self {
                Self(value)
            }
        }
    };
}

string_id!(
    /// One request through the engine. Random (UUID v4) unless the client supplies one.
    RequestId
);
string_id!(
    /// A conversation/session. Memory and caches are isolated per session and tenant.
    SessionId
);
string_id!(
    /// Owner of data (API key or local user). Isolation boundary for memory and knowledge.
    TenantId
);
string_id!(
    /// Registry id of a model, e.g. `qwen3.5-2b-q4_k_m`.
    ModelId
);
string_id!(
    /// Background job (benchmark run, ingestion, model download).
    JobId
);

impl RequestId {
    pub fn random() -> Self {
        Self(uuid::Uuid::new_v4().to_string())
    }
}

impl JobId {
    pub fn random() -> Self {
        Self(uuid::Uuid::new_v4().to_string())
    }
}

impl TenantId {
    /// The single local user when the engine runs without API keys.
    pub fn local() -> Self {
        Self("local".to_string())
    }
}
