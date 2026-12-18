//! `OpenAiCompatBackend`: an external OpenAI-compatible server — an external
//! llama-server, Ollama's `/v1`, or a remote API — configured by
//! [`nano_core::config::ProviderConfig`] (ТЗ §2.3: Provider ≠ Backend ≠ Runtime).
//!
//! - Off unless configured. A non-loopback URL is a *remote* provider and requires
//!   `inference.allow_remote = true` (enforced at construction and on every load).
//! - The API key is read from the env var named in the config, held in a [`Secret`]
//!   whose `Debug` is redacted, sent only as a bearer header and never logged. A key is
//!   never sent over plain HTTP to a non-loopback host.
//! - Capability detection: `GET {base}/models` must answer; the model must be listed when
//!   the server lists models; `/tokenize` (llama-server extension) is probed on the
//!   server root. Embeddings are attempted on demand; 404/501 map to `Unsupported`.
//! - Cancellation drops the stream (closes the connection). Whether a remote server then
//!   stops computing is outside Nano's control; for an external llama-server the same
//!   disconnect semantics as in [`crate::llama`] apply (decode stops, prefill does not).

use crate::genstream::{self, Dialect, Wire};
use async_trait::async_trait;
use nano_core::config::ProviderConfig;
use nano_core::{
    BackendCapabilities, CancellationToken, Capability, CompatibilityReport, Footprint, GenOutput, GenRequest,
    InferenceBackend, ModelFormat, ModelHandle, ModelSource, ModelSpec, NanoError, NanoResult, ResourceSnapshot,
    RuntimeLimits, TokenSink,
};
use serde_json::Value;
use std::collections::HashMap;
use std::net::IpAddr;
use std::sync::Mutex;
use std::time::Duration;

pub const BACKEND_ID: &str = "openai-compatible";

/// A secret string: redacted in `Debug`, never serialized.
#[derive(Clone)]
pub struct Secret(String);

impl Secret {
    pub fn new(s: impl Into<String>) -> Self {
        Secret(s.into())
    }
    fn expose(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Debug for Secret {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Secret(***)")
    }
}

/// Configuration of one provider backend.
#[derive(Debug, Clone)]
pub struct OpenAiCompatConfig {
    pub provider: ProviderConfig,
    /// `inference.allow_remote`.
    pub allow_remote: bool,
    pub connect_timeout: Duration,
    /// Per generation request (`inference.request_timeout_secs`).
    pub request_timeout: Duration,
    /// Timeout of probes (`/models`, `/tokenize`, health).
    pub probe_timeout: Duration,
}

impl OpenAiCompatConfig {
    pub fn new(provider: ProviderConfig, allow_remote: bool) -> Self {
        OpenAiCompatConfig {
            provider,
            allow_remote,
            connect_timeout: Duration::from_secs(5),
            request_timeout: Duration::from_secs(300),
            probe_timeout: Duration::from_secs(10),
        }
    }
}

/// What a probe of the provider found.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ProviderProbe {
    /// Model ids listed by `/models` (may be empty if the server does not list).
    pub models: Vec<String>,
    /// The server exposes llama-server's `/tokenize` on its root.
    pub tokenize: bool,
    pub capabilities: Vec<Capability>,
}

#[derive(Debug, Clone)]
struct Remote {
    model: String,
    tokenize: bool,
}

/// Backend for one configured OpenAI-compatible provider.
#[derive(Debug)]
pub struct OpenAiCompatBackend {
    cfg: OpenAiCompatConfig,
    base: String,
    remote: bool,
    api_key: Option<Secret>,
    client: reqwest::Client,
    instances: Mutex<HashMap<String, Remote>>,
}

/// True for `localhost`, 127.0.0.0/8 and `::1`.
pub fn is_loopback_url(url: &reqwest::Url) -> bool {
    match url.host_str() {
        Some(h) if h.eq_ignore_ascii_case("localhost") => true,
        Some(h) => h.trim_start_matches('[').trim_end_matches(']').parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback()),
        None => false,
    }
}

impl OpenAiCompatBackend {
    /// Validate the provider config, enforce `allow_remote`, read the API key from env.
    pub fn new(cfg: OpenAiCompatConfig) -> NanoResult<Self> {
        Self::with_env(cfg, |k| std::env::var(k).ok())
    }

    /// Like [`OpenAiCompatBackend::new`] with an explicit env lookup (testable).
    pub fn with_env(cfg: OpenAiCompatConfig, env: impl Fn(&str) -> Option<String>) -> NanoResult<Self> {
        let p = &cfg.provider;
        let field = |f: &str| format!("inference.providers.{}.{f}", p.name);
        let url = reqwest::Url::parse(&p.base_url).map_err(|e| NanoError::config(field("base_url"), e.to_string()))?;
        if !matches!(url.scheme(), "http" | "https") {
            return Err(NanoError::config(field("base_url"), "must be http:// or https://"));
        }
        let remote = !is_loopback_url(&url);
        if remote && !cfg.allow_remote {
            return Err(NanoError::PermissionDenied(format!(
                "provider `{}` is remote ({}); set inference.allow_remote = true to use it",
                p.name,
                url.host_str().unwrap_or("?")
            )));
        }
        if url.scheme() == "https" && !cfg!(feature = "tls") {
            return Err(NanoError::Unsupported(format!(
                "provider `{}` uses https but nano-infer was built without the `tls` feature",
                p.name
            )));
        }
        let api_key = match &p.api_key_env {
            Some(var) => {
                let v = env(var).filter(|v| !v.is_empty()).ok_or_else(|| {
                    NanoError::config(field("api_key_env"), format!("environment variable `{var}` is not set"))
                })?;
                Some(Secret::new(v))
            }
            None => None,
        };
        if remote && url.scheme() == "http" && api_key.is_some() {
            return Err(NanoError::PermissionDenied(format!(
                "refusing to send the API key of provider `{}` over plain HTTP to a remote host",
                p.name
            )));
        }
        let client = crate::http::client(!remote, cfg.connect_timeout)?;
        Ok(OpenAiCompatBackend {
            base: p.base_url.trim_end_matches('/').to_string(),
            remote,
            api_key,
            client,
            instances: Mutex::new(HashMap::new()),
            cfg,
        })
    }

    pub fn provider_name(&self) -> &str {
        &self.cfg.provider.name
    }

    pub fn is_remote(&self) -> bool {
        self.remote
    }

    fn auth(&self, rb: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match &self.api_key {
            Some(k) => rb.bearer_auth(k.expose()),
            None => rb,
        }
    }

    /// Server root for llama-server extensions (`{base}` without a trailing `/v1`).
    fn root(&self) -> &str {
        self.base.strip_suffix("/v1").unwrap_or(&self.base)
    }

    /// Probe `/models` and `/tokenize`.
    pub async fn probe(&self) -> NanoResult<ProviderProbe> {
        let resp = self
            .auth(self.client.get(format!("{}/models", self.base)))
            .timeout(self.cfg.probe_timeout)
            .send()
            .await
            .map_err(|e| {
                NanoError::backend(BACKEND_ID, format!("provider `{}` unreachable: {e}", self.provider_name()))
            })?;
        let resp = crate::http::error_for_status(BACKEND_ID, resp).await?;
        let v: Value = resp.json().await.unwrap_or(Value::Null);
        let models = v
            .get("data")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(|m| m.get("id").and_then(Value::as_str).map(str::to_string)).collect())
            .unwrap_or_default();
        let tokenize = self
            .auth(self.client.post(format!("{}/tokenize", self.root())))
            .json(&serde_json::json!({"content": "probe"}))
            .timeout(self.cfg.probe_timeout)
            .send()
            .await
            .ok()
            .is_some_and(|r| r.status().is_success());
        let mut capabilities = vec![Capability::Chat, Capability::Completion, Capability::Streaming];
        if tokenize {
            capabilities.push(Capability::Tokenize);
        }
        Ok(ProviderProbe { models, tokenize, capabilities })
    }

    fn remote_of(&self, handle: &ModelHandle) -> NanoResult<Remote> {
        self.instances
            .lock()
            .map_err(|_| NanoError::Internal("instance map poisoned".into()))?
            .get(&handle.instance)
            .cloned()
            .ok_or_else(|| NanoError::NotFound { kind: "model instance", id: handle.instance.clone() })
    }
}

/// Parse an OpenAI `/embeddings` response.
pub(crate) fn parse_embeddings(backend: &str, v: Option<Value>, expected: usize) -> NanoResult<Vec<Vec<f32>>> {
    let v = v.ok_or_else(|| NanoError::backend(backend, "malformed embeddings response"))?;
    let mut rows: Vec<(u64, Vec<f32>)> = v
        .get("data")
        .and_then(Value::as_array)
        .ok_or_else(|| NanoError::backend(backend, "embeddings response without `data`"))?
        .iter()
        .enumerate()
        .map(|(i, d)| {
            let idx = d.get("index").and_then(Value::as_u64).unwrap_or(i as u64);
            let emb = d
                .get("embedding")
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(Value::as_f64).map(|x| x as f32).collect())
                .unwrap_or_default();
            (idx, emb)
        })
        .collect();
    rows.sort_by_key(|r| r.0);
    if rows.len() != expected {
        return Err(NanoError::backend(backend, format!("expected {expected} embeddings, got {}", rows.len())));
    }
    Ok(rows.into_iter().map(|r| r.1).collect())
}

#[async_trait]
impl InferenceBackend for OpenAiCompatBackend {
    fn id(&self) -> &str {
        BACKEND_ID
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            capabilities: vec![Capability::Chat, Capability::Completion, Capability::Streaming, Capability::Embeddings],
            formats: vec![ModelFormat::Remote],
            gpu_apis: Vec::new(),
            local: !self.remote,
            runtime_version: Some(format!("provider:{}", self.provider_name())),
        }
    }

    /// No memory of *this* process or its children: the server is external.
    fn footprint(&self, _spec: &ModelSpec, _limits: &RuntimeLimits) -> Footprint {
        Footprint::default()
    }

    fn compatibility(&self, spec: &ModelSpec, _limits: &RuntimeLimits, res: &ResourceSnapshot) -> CompatibilityReport {
        use nano_core::ReasonDetail;
        let mut blockers: Vec<ReasonDetail> = Vec::new();
        let mut warnings: Vec<ReasonDetail> = Vec::new();
        match &spec.source {
            ModelSource::Endpoint { provider, .. } if provider != self.provider_name() => {
                blockers.push(
                    ReasonDetail::new(
                        "compat.wrong_provider",
                        format!("model belongs to provider `{provider}`, not `{}`", self.provider_name()),
                    )
                    .with("provider", provider)
                    .with("backend_provider", self.provider_name()),
                );
            }
            ModelSource::Endpoint { .. } => {}
            ModelSource::Local { .. } => blockers
                .push(ReasonDetail::new("compat.local_needs_llama_server", "local files are served by llama-server")),
        }
        if self.remote {
            if !self.cfg.allow_remote {
                blockers.push(remote_disabled());
            }
            warnings.push(ReasonDetail::new(
                "compat.remote_leaves_machine",
                "remote provider: requests leave this machine; the request must also allow remote",
            ));
        } else {
            warnings.push(ReasonDetail::new(
                "compat.external_memory_unaccounted",
                "external local server: its memory is not accounted by Nano",
            ));
        }
        CompatibilityReport {
            model: spec.id.clone(),
            compatible: blockers.is_empty(),
            backend: Some(BACKEND_ID.into()),
            runtime: Some(format!("provider:{}", self.provider_name())),
            device: if self.remote { "remote".into() } else { "external".into() },
            required_ram_bytes: 0,
            available_ram_bytes: res.ram_available_bytes,
            required_vram_bytes: 0,
            available_vram_bytes: 0,
            footprint: Footprint::default(),
            blockers: ReasonDetail::messages(&blockers),
            warnings: ReasonDetail::messages(&warnings),
            recommended: None,
            blocker_details: blockers,
            warning_details: warnings,
            runtime_plan: None,
        }
    }

    async fn load(
        &self,
        spec: &ModelSpec,
        limits: &RuntimeLimits,
        cancel: CancellationToken,
    ) -> NanoResult<ModelHandle> {
        if cancel.is_cancelled() {
            return Err(NanoError::Cancelled);
        }
        if self.remote && !self.cfg.allow_remote {
            return Err(NanoError::PermissionDenied("remote providers are disabled".into()));
        }
        let ModelSource::Endpoint { provider, remote_model, .. } = &spec.source else {
            return Err(NanoError::Unsupported("provider backends serve endpoint models only".into()));
        };
        if provider != self.provider_name() {
            return Err(NanoError::InvalidInput(format!("model belongs to provider `{provider}`")));
        }
        let probe = tokio::select! {
            _ = cancel.cancelled() => return Err(NanoError::Cancelled),
            p = self.probe() => p?,
        };
        if !probe.models.is_empty() && !probe.models.iter().any(|m| m == remote_model) {
            return Err(NanoError::NotFound { kind: "remote model", id: format!("{provider}/{remote_model}") });
        }
        let key = format!("{provider}/{remote_model}");
        self.instances
            .lock()
            .map_err(|_| NanoError::Internal("instance map poisoned".into()))?
            .insert(key.clone(), Remote { model: remote_model.clone(), tokenize: probe.tokenize });
        Ok(ModelHandle { model: spec.id.clone(), backend: BACKEND_ID.into(), instance: key, limits: limits.clone() })
    }

    async fn unload(&self, handle: &ModelHandle) -> NanoResult<()> {
        self.instances
            .lock()
            .map_err(|_| NanoError::Internal("instance map poisoned".into()))?
            .remove(&handle.instance)
            .map(|_| ())
            .ok_or_else(|| NanoError::NotFound { kind: "model instance", id: handle.instance.clone() })
    }

    async fn generate(
        &self,
        handle: &ModelHandle,
        req: GenRequest,
        sink: Option<TokenSink>,
        cancel: CancellationToken,
    ) -> NanoResult<GenOutput> {
        genstream::validate(&req)?;
        let remote = self.remote_of(handle)?;
        // `top_k` only to local servers: remote APIs may reject unknown arguments.
        let dialect = if self.remote { Dialect::Remote } else { Dialect::LocalCompat };
        let (wire, path, body) = match &req.prompt {
            Some(_) => (Wire::Completion, "completions", genstream::completion_body(&req, &remote.model, dialect)),
            None => (Wire::Chat, "chat/completions", genstream::chat_body(&req, Some(&remote.model), dialect)),
        };
        let rb = self.auth(self.client.post(format!("{}/{path}", self.base))).json(&body);
        let s = genstream::run(BACKEND_ID, wire, rb, &sink, &cancel, self.cfg.request_timeout).await?;
        if s.stopped.is_some() {
            return Err(NanoError::Cancelled);
        }
        Ok(s.into_output())
    }

    async fn tokenize(&self, handle: &ModelHandle, text: &str) -> NanoResult<Vec<u32>> {
        let remote = self.remote_of(handle)?;
        if !remote.tokenize {
            return Err(NanoError::Unsupported(format!("provider `{}` has no /tokenize", self.provider_name())));
        }
        let resp = self
            .auth(self.client.post(format!("{}/tokenize", self.root())))
            .json(&serde_json::json!({"content": text, "add_special": false}))
            .timeout(self.cfg.probe_timeout)
            .send()
            .await
            .map_err(|e| NanoError::backend(BACKEND_ID, format!("tokenize failed: {e}")))?;
        let v: Value = crate::http::error_for_status(BACKEND_ID, resp)
            .await?
            .json()
            .await
            .map_err(|e| NanoError::backend(BACKEND_ID, format!("bad tokenize response: {e}")))?;
        v.get("tokens")
            .and_then(Value::as_array)
            .ok_or_else(|| NanoError::backend(BACKEND_ID, "tokenize response without `tokens`"))?
            .iter()
            .map(|t| {
                t.as_u64()
                    .and_then(|x| u32::try_from(x).ok())
                    .ok_or_else(|| NanoError::backend(BACKEND_ID, "non-integer token id"))
            })
            .collect()
    }

    async fn embed(&self, handle: &ModelHandle, texts: &[String]) -> NanoResult<Vec<Vec<f32>>> {
        let remote = self.remote_of(handle)?;
        let resp = self
            .auth(self.client.post(format!("{}/embeddings", self.base)))
            .json(&serde_json::json!({"model": remote.model, "input": texts}))
            .timeout(self.cfg.request_timeout)
            .send()
            .await
            .map_err(|e| NanoError::backend(BACKEND_ID, format!("embeddings failed: {e}")))?;
        let resp = crate::http::error_for_status(BACKEND_ID, resp).await?;
        parse_embeddings(BACKEND_ID, resp.json().await.ok(), texts.len())
    }

    async fn health(&self, handle: &ModelHandle) -> NanoResult<()> {
        self.remote_of(handle)?;
        let resp = self
            .auth(self.client.get(format!("{}/models", self.base)))
            .timeout(self.cfg.probe_timeout)
            .send()
            .await
            .map_err(|e| NanoError::backend(BACKEND_ID, format!("provider unreachable: {e}")))?;
        crate::http::error_for_status(BACKEND_ID, resp).await.map(|_| ())
    }
}

/// `compat.remote_disabled`: the configuration forbids remote providers.
pub(crate) fn remote_disabled() -> nano_core::ReasonDetail {
    nano_core::ReasonDetail::new(
        "compat.remote_disabled",
        "remote providers are disabled (inference.allow_remote = false)",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn provider(url: &str, key_env: Option<&str>) -> ProviderConfig {
        ProviderConfig {
            name: "p".into(),
            base_url: url.into(),
            api_key_env: key_env.map(str::to_string),
            models: vec!["m".into()],
        }
    }

    #[test]
    fn loopback_detection() {
        for u in ["http://127.0.0.1:8080/v1", "http://localhost/v1", "http://[::1]:1/v1", "http://127.1.2.3/v1"] {
            assert!(is_loopback_url(&reqwest::Url::parse(u).unwrap()), "{u}");
        }
        for u in ["http://10.0.0.1/v1", "https://api.example.com/v1", "http://[2001:db8::1]/v1"] {
            assert!(!is_loopback_url(&reqwest::Url::parse(u).unwrap()), "{u}");
        }
    }

    #[test]
    fn remote_requires_allow_remote() {
        let e = OpenAiCompatBackend::with_env(
            OpenAiCompatConfig::new(provider("https://api.example.com/v1", None), false),
            |_| None,
        );
        assert!(matches!(e, Err(NanoError::PermissionDenied(_))));
        let ok = OpenAiCompatBackend::with_env(
            OpenAiCompatConfig::new(provider("https://api.example.com/v1", None), true),
            |_| None,
        );
        assert_eq!(ok.is_ok(), cfg!(feature = "tls"));
        let local = OpenAiCompatBackend::with_env(
            OpenAiCompatConfig::new(provider("http://127.0.0.1:11434/v1", None), false),
            |_| None,
        )
        .unwrap();
        assert!(!local.is_remote());
    }

    #[test]
    fn api_key_from_env_and_redacted() {
        let cfg = OpenAiCompatConfig::new(provider("http://127.0.0.1:1/v1", Some("NANO_TEST_KEY")), false);
        assert!(matches!(OpenAiCompatBackend::with_env(cfg.clone(), |_| None), Err(NanoError::Config { .. })));
        let b =
            OpenAiCompatBackend::with_env(cfg, |k| (k == "NANO_TEST_KEY").then(|| "sk-secret".to_string())).unwrap();
        let dbg = format!("{b:?}");
        assert!(!dbg.contains("sk-secret"), "key leaked in Debug: {dbg}");
        assert!(dbg.contains("Secret(***)"));
    }

    #[test]
    fn no_key_over_plain_http_to_remote() {
        let cfg = OpenAiCompatConfig::new(provider("http://10.1.2.3/v1", Some("K")), true);
        assert!(matches!(
            OpenAiCompatBackend::with_env(cfg, |_| Some("x".into())),
            Err(NanoError::PermissionDenied(_))
        ));
    }

    #[test]
    fn embeddings_parsing_orders_by_index() {
        let v = serde_json::json!({"data":[{"index":1,"embedding":[2.0]},{"index":0,"embedding":[1.0]}]});
        assert_eq!(parse_embeddings("x", Some(v), 2).unwrap(), vec![vec![1.0], vec![2.0]]);
        assert!(parse_embeddings("x", Some(serde_json::json!({"data":[]})), 1).is_err());
    }
}
