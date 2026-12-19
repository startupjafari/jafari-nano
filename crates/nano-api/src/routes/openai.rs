//! OpenAI-compatible `GET /v1/models` and `POST /v1/embeddings` (TD-026: only where the
//! behaviour really matches; differences are listed in docs/api/README.md).

use super::blocking;
use crate::b64;
use crate::error::{ApiError, ApiJson, ApiResult};
use crate::state::AppState;
use axum::extract::State;
use nano_core::{Capability, ModelId, NanoError};
use serde::{Deserialize, Serialize};

#[derive(Debug, Serialize)]
pub struct OaiModel {
    pub id: String,
    pub object: &'static str,
    pub created: i64,
    pub owned_by: &'static str,
    /// Nano extension (ignored by OpenAI clients).
    pub nano: OaiModelExt,
}

#[derive(Debug, Serialize)]
pub struct OaiModelExt {
    /// `model` (generative, registry), `router` (`auto`: the engine picks), `embedder`.
    pub kind: &'static str,
    pub state: Option<nano_core::ModelState>,
    pub capabilities: Vec<Capability>,
    pub display_name: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct OaiList<T> {
    pub object: &'static str,
    pub data: Vec<T>,
}

/// The model's detected capabilities plus `vision` while it accepts images (a linked,
/// enabled projector; see `capabilities.vision` of `GET /api/v1/models`).
fn effective_capabilities(m: &nano_infer::ModelStatus) -> Vec<Capability> {
    let mut caps = m.record.spec.capabilities.clone();
    caps.retain(|c| *c != Capability::Vision);
    if m.capabilities.vision {
        caps.push(Capability::Vision);
        caps.sort();
    }
    caps
}

/// Registered models, plus `auto` (engine routing) when the engine is attached and the
/// static embedder when one is installed.
pub async fn models(State(s): State<AppState>) -> ApiResult<axum::Json<OaiList<OaiModel>>> {
    let mgr = s.services.models.clone();
    let list = blocking(move || mgr.list()).await?;
    let mut data = Vec::new();
    if s.services.engine().is_some_and(|e| e.routing()) {
        data.push(OaiModel {
            id: "auto".into(),
            object: "model",
            created: s.started_at_unix(),
            owned_by: "jafari-nano",
            nano: OaiModelExt {
                kind: "router",
                state: None,
                // `auto` with images picks a model that accepts them.
                capabilities: if list.iter().any(|m| m.capabilities.vision) {
                    vec![Capability::Chat, Capability::Completion, Capability::Streaming, Capability::Vision]
                } else {
                    vec![Capability::Chat, Capability::Completion, Capability::Streaming]
                },
                display_name: Some("Nano Router (cheapest route with sufficient quality)".into()),
            },
        });
    }
    for m in list {
        data.push(OaiModel {
            id: m.record.spec.id.0.clone(),
            object: "model",
            created: m.record.added_at,
            owned_by: "jafari-nano",
            nano: OaiModelExt {
                kind: "model",
                state: Some(m.state.clone()),
                capabilities: effective_capabilities(&m),
                display_name: Some(m.record.spec.display_name.clone()),
            },
        });
    }
    if let Some(id) = s.services.embedder_id_hint() {
        data.push(OaiModel {
            id,
            object: "model",
            created: s.started_at_unix(),
            owned_by: "jafari-nano",
            nano: OaiModelExt {
                kind: "embedder",
                state: None,
                capabilities: vec![Capability::Embeddings],
                display_name: Some("static embedder (model2vec format)".into()),
            },
        });
    }
    Ok(axum::Json(OaiList { object: "list", data }))
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum EmbeddingInput {
    One(String),
    Many(Vec<String>),
    /// Token arrays are valid OpenAI input but not supported here.
    Tokens(serde_json::Value),
}

#[derive(Debug, Deserialize)]
pub struct EmbeddingsRequest {
    pub input: EmbeddingInput,
    pub model: String,
    #[serde(default)]
    pub encoding_format: Option<String>,
    #[serde(default)]
    pub dimensions: Option<usize>,
    #[serde(default)]
    pub user: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct EmbeddingItem {
    pub object: &'static str,
    pub index: usize,
    pub embedding: serde_json::Value,
}

#[derive(Debug, Serialize)]
pub struct EmbeddingsUsage {
    pub prompt_tokens: usize,
    pub total_tokens: usize,
}

#[derive(Debug, Serialize)]
pub struct EmbeddingsResponse {
    pub object: &'static str,
    pub data: Vec<EmbeddingItem>,
    pub model: String,
    pub usage: EmbeddingsUsage,
}

pub const MAX_EMBEDDING_INPUTS: usize = 2048;

pub async fn embeddings(
    State(s): State<AppState>,
    ApiJson(req): ApiJson<EmbeddingsRequest>,
) -> ApiResult<axum::Json<EmbeddingsResponse>> {
    let texts = match req.input {
        EmbeddingInput::One(t) => vec![t],
        EmbeddingInput::Many(v) => v,
        EmbeddingInput::Tokens(_) => {
            return Err(NanoError::Unsupported("token-array input; send strings".into()).into());
        }
    };
    if texts.is_empty() {
        return Err(ApiError::invalid("`input` must not be empty"));
    }
    if texts.len() > MAX_EMBEDDING_INPUTS {
        return Err(ApiError::invalid(format!("at most {MAX_EMBEDDING_INPUTS} inputs per request")));
    }
    if texts.iter().any(|t| t.is_empty()) {
        return Err(ApiError::invalid("`input` strings must not be empty"));
    }
    let base64 = match req.encoding_format.as_deref() {
        None | Some("float") => false,
        Some("base64") => true,
        Some(other) => return Err(ApiError::invalid(format!("unknown encoding_format `{other}` (float|base64)"))),
    };
    let Some(embedder) = s.services.embedder().await? else {
        return Err(NanoError::Unsupported(
            "no embedding backend: install the static embedder (see docs/api/README.md)".into(),
        )
        .into());
    };
    let id = nano_core::Embedder::id(embedder.as_ref()).to_string();
    if req.model != "static" && req.model != id {
        let known = s.services.models.registry().get(&ModelId::new(req.model.clone())).is_ok();
        return Err(if known {
            NanoError::Unsupported(format!(
                "`{}` is a generative model; embeddings are served by `{id}` (or `static`)",
                req.model
            ))
        } else {
            NanoError::NotFound { kind: "embedding model", id: req.model.clone() }
        }
        .into());
    }
    let dim = nano_core::Embedder::dim(embedder.as_ref());
    if let Some(d) = req.dimensions
        && d != dim
    {
        return Err(NanoError::Unsupported(format!("`dimensions` = {d}: `{id}` has fixed dimension {dim}")).into());
    }
    let (vectors, tokens) = blocking(move || {
        let tokens: usize = texts.iter().map(|t| embedder.token_ids(t).len()).sum();
        let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
        let v = nano_core::Embedder::embed(embedder.as_ref(), &refs, nano_core::EmbedKind::Passage)?;
        Ok((v, tokens))
    })
    .await?;
    let data = vectors
        .into_iter()
        .enumerate()
        .map(|(index, v)| {
            let embedding = if base64 {
                let bytes: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
                serde_json::Value::String(b64::encode(&bytes))
            } else {
                serde_json::json!(v)
            };
            EmbeddingItem { object: "embedding", index, embedding }
        })
        .collect();
    Ok(axum::Json(EmbeddingsResponse {
        object: "list",
        data,
        model: id,
        usage: EmbeddingsUsage { prompt_tokens: tokens, total_tokens: tokens },
    }))
}
