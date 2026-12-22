//! `MockBackend` (feature `test-util`, never in production paths): a deterministic
//! [`InferenceBackend`] for tests of the Router, Engine, API and Model Manager.
//!
//! - Scripted outputs: the first rule whose `contains` matches the prompt (raw prompt or
//!   last user message) wins, otherwise `default_response`.
//! - Output is streamed word by word with `token_delay` between tokens; `max_tokens`
//!   truncates with `FinishReason::Length`.
//! - Cancellation and a dropped sink stop generation within one token tick and return
//!   `Err(Cancelled)`, like the real backends.
//! - Counters (loads, unloads, generations, concurrency peak, cancels) let tests assert
//!   sharing and lifecycle behaviour.

use crate::genstream;
use async_trait::async_trait;
use nano_core::model::Confidence;
use nano_core::{
    BackendCapabilities, CancellationToken, Capability, CompatibilityReport, FinishReason, Footprint, GenOutput,
    GenRequest, GenStats, InferenceBackend, ModelFormat, ModelHandle, ModelSpec, NanoError, NanoResult,
    ResourceSnapshot, Role, RuntimeLimits, TokenSink,
};
use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Behaviour of a [`MockBackend`].
#[derive(Debug, Clone)]
pub struct MockConfig {
    pub id: String,
    pub load_delay: Duration,
    pub token_delay: Duration,
    /// `(contains, response)` rules, checked in order.
    pub rules: Vec<(String, String)>,
    pub default_response: String,
    /// Returned by `footprint` (RAM accounting in Model Manager tests).
    pub footprint: Footprint,
    /// Make `load` fail with this backend error.
    pub fail_load: Option<String>,
    /// Make `generate` fail with this backend error.
    pub fail_generate: Option<String>,
    pub capabilities: Vec<Capability>,
    /// Pretend to be a local backend (RAM is accounted) or a remote one.
    pub local: bool,
}

impl Default for MockConfig {
    fn default() -> Self {
        MockConfig {
            id: "mock".into(),
            load_delay: Duration::from_millis(5),
            token_delay: Duration::from_millis(2),
            rules: Vec::new(),
            default_response: "This is a deterministic mock answer from Nano.".into(),
            footprint: Footprint {
                weights_bytes: 100 << 20,
                kv_bytes: 20 << 20,
                compute_bytes: 10 << 20,
                overhead_bytes: 10 << 20,
                vram_bytes: 0,
                confidence: Some(Confidence::Estimated),
            },
            fail_load: None,
            fail_generate: None,
            capabilities: vec![Capability::Chat, Capability::Completion, Capability::Tokenize, Capability::Streaming],
            local: true,
        }
    }
}

/// Observable counters.
#[derive(Debug, Default)]
pub struct MockCounters {
    pub loads: AtomicU64,
    pub unloads: AtomicU64,
    pub generations: AtomicU64,
    pub cancels: AtomicU64,
    pub active: AtomicU32,
    pub max_active: AtomicU32,
}

#[derive(Debug, Clone)]
struct MockInstance {
    healthy: bool,
}

/// Deterministic scripted backend.
#[derive(Debug, Default)]
pub struct MockBackend {
    cfg: MockConfig,
    instances: Mutex<HashMap<String, MockInstance>>,
    next: AtomicU64,
    pub counters: MockCounters,
}

impl MockBackend {
    pub fn new(cfg: MockConfig) -> Self {
        MockBackend { cfg, ..Default::default() }
    }

    pub fn config(&self) -> &MockConfig {
        &self.cfg
    }

    /// Number of loaded instances.
    pub fn loaded(&self) -> usize {
        self.instances.lock().map(|m| m.len()).unwrap_or(0)
    }

    /// Simulate a runtime crash: health fails, generation errors.
    pub fn crash(&self, handle: &ModelHandle) {
        if let Ok(mut m) = self.instances.lock()
            && let Some(i) = m.get_mut(&handle.instance)
        {
            i.healthy = false;
        }
    }

    fn get(&self, handle: &ModelHandle) -> NanoResult<MockInstance> {
        self.instances
            .lock()
            .map_err(|_| NanoError::Internal("poisoned".into()))?
            .get(&handle.instance)
            .cloned()
            .ok_or_else(|| NanoError::NotFound { kind: "model instance", id: handle.instance.clone() })
    }

    /// The first matching rule, else the default answer. Images of the last user message
    /// are visible to rules as `[image <w>x<h> <media type>]` after its text; without a
    /// matching rule the answer lists them (`Mock vision: 1 image(s): 512x384 image/png`).
    fn response_for(&self, req: &GenRequest) -> String {
        let last_user = req.messages.iter().rev().find(|m| m.role == Role::User);
        let images: Vec<String> = last_user
            .map(|m| m.images.iter().map(|i| format!("{}x{} {}", i.width, i.height, i.media_type)).collect())
            .unwrap_or_default();
        let mut prompt = req.prompt.clone().unwrap_or_else(|| last_user.map(|m| m.content.clone()).unwrap_or_default());
        for i in &images {
            prompt.push_str(&format!(" [image {i}]"));
        }
        match self.cfg.rules.iter().find(|(k, _)| prompt.contains(k.as_str())) {
            Some((_, v)) => v.clone(),
            None if !images.is_empty() => format!("Mock vision: {} image(s): {}", images.len(), images.join(", ")),
            None => self.cfg.default_response.clone(),
        }
    }
}

/// Split text into word-like tokens that concatenate back to the input.
pub fn mock_tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_whitespace() && !cur.trim().is_empty() {
            out.push(std::mem::take(&mut cur));
        }
        cur.push(ch);
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// FNV-1a: stable token ids for `tokenize`.
fn token_id(piece: &str) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for b in piece.bytes() {
        h ^= u32::from(b);
        h = h.wrapping_mul(0x0100_0193);
    }
    h % 32_000
}

struct ActiveGuard<'a>(&'a MockCounters);

impl Drop for ActiveGuard<'_> {
    fn drop(&mut self) {
        self.0.active.fetch_sub(1, Ordering::SeqCst);
    }
}

#[async_trait]
impl InferenceBackend for MockBackend {
    fn id(&self) -> &str {
        &self.cfg.id
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            capabilities: self.cfg.capabilities.clone(),
            formats: vec![ModelFormat::Gguf, ModelFormat::Remote],
            gpu_apis: Vec::new(),
            local: self.cfg.local,
            runtime_version: Some("mock 1".into()),
        }
    }

    fn footprint(&self, _spec: &ModelSpec, _limits: &RuntimeLimits) -> Footprint {
        if self.cfg.local { self.cfg.footprint } else { Footprint::default() }
    }

    fn compatibility(&self, spec: &ModelSpec, limits: &RuntimeLimits, res: &ResourceSnapshot) -> CompatibilityReport {
        let fp = self.footprint(spec, limits);
        let mut blockers = Vec::new();
        if res.ram_available_bytes > 0 && fp.ram_bytes() > res.ram_available_bytes {
            blockers.push(nano_core::ReasonDetail::new("compat.mock_insufficient_ram", "insufficient RAM (mock)"));
        }
        CompatibilityReport {
            model: spec.id.clone(),
            compatible: blockers.is_empty(),
            backend: Some(self.cfg.id.clone()),
            runtime: Some("mock 1".into()),
            device: "cpu".into(),
            required_ram_bytes: fp.ram_bytes(),
            available_ram_bytes: res.ram_available_bytes,
            required_vram_bytes: 0,
            available_vram_bytes: 0,
            footprint: fp,
            blockers: nano_core::ReasonDetail::messages(&blockers),
            warnings: Vec::new(),
            recommended: Some(limits.clone()),
            blocker_details: blockers,
            warning_details: Vec::new(),
            runtime_plan: None,
        }
    }

    async fn load(
        &self,
        spec: &ModelSpec,
        limits: &RuntimeLimits,
        cancel: CancellationToken,
    ) -> NanoResult<ModelHandle> {
        tokio::select! {
            _ = cancel.cancelled() => return Err(NanoError::Cancelled),
            _ = tokio::time::sleep(self.cfg.load_delay) => {}
        }
        if let Some(e) = &self.cfg.fail_load {
            return Err(NanoError::backend(&self.cfg.id, e.clone()));
        }
        let n = self.next.fetch_add(1, Ordering::SeqCst);
        let key = format!("{}#{n}", spec.id);
        self.instances
            .lock()
            .map_err(|_| NanoError::Internal("poisoned".into()))?
            .insert(key.clone(), MockInstance { healthy: true });
        self.counters.loads.fetch_add(1, Ordering::SeqCst);
        Ok(ModelHandle { model: spec.id.clone(), backend: self.cfg.id.clone(), instance: key, limits: limits.clone() })
    }

    async fn unload(&self, handle: &ModelHandle) -> NanoResult<()> {
        let removed =
            self.instances.lock().map_err(|_| NanoError::Internal("poisoned".into()))?.remove(&handle.instance);
        match removed {
            Some(_) => {
                self.counters.unloads.fetch_add(1, Ordering::SeqCst);
                Ok(())
            }
            None => Err(NanoError::NotFound { kind: "model instance", id: handle.instance.clone() }),
        }
    }

    async fn generate(
        &self,
        handle: &ModelHandle,
        req: GenRequest,
        sink: Option<TokenSink>,
        cancel: CancellationToken,
    ) -> NanoResult<GenOutput> {
        genstream::validate(&req)?;
        let inst = self.get(handle)?;
        if !inst.healthy {
            return Err(NanoError::backend(&self.cfg.id, "mock runtime crashed"));
        }
        if let Some(e) = &self.cfg.fail_generate {
            return Err(NanoError::backend(&self.cfg.id, e.clone()));
        }
        self.counters.generations.fetch_add(1, Ordering::SeqCst);
        let now_active = self.counters.active.fetch_add(1, Ordering::SeqCst) + 1;
        self.counters.max_active.fetch_max(now_active, Ordering::SeqCst);
        let _guard = ActiveGuard(&self.counters);

        let start = Instant::now();
        let tokens = mock_tokens(&self.response_for(&req));
        let limit = req.params.max_tokens as usize;
        let mut text = String::new();
        let mut first = None;
        let mut last = start;
        let mut produced = 0u32;
        for piece in tokens.iter().take(limit) {
            tokio::select! {
                biased;
                _ = cancel.cancelled() => {
                    self.counters.cancels.fetch_add(1, Ordering::SeqCst);
                    return Err(NanoError::Cancelled);
                }
                _ = tokio::time::sleep(self.cfg.token_delay) => {}
            }
            let now = Instant::now();
            first.get_or_insert(now);
            last = now;
            produced += 1;
            text.push_str(piece);
            if let Some(tx) = &sink {
                let sent = tokio::select! {
                    biased;
                    _ = cancel.cancelled() => false,
                    r = tx.send(piece.clone()) => r.is_ok(),
                };
                if !sent {
                    self.counters.cancels.fetch_add(1, Ordering::SeqCst);
                    return Err(NanoError::Cancelled);
                }
            }
        }
        let finish = if tokens.len() > limit { FinishReason::Length } else { FinishReason::Stop };
        let total_ms = start.elapsed().as_secs_f64() * 1000.0;
        let ttft_ms = first.map_or(0.0, |f| f.duration_since(start).as_secs_f64() * 1000.0);
        let decode_secs = first.map_or(0.0, |f| last.duration_since(f).as_secs_f64());
        let prompt_tokens = req.prompt.as_deref().map_or_else(
            || req.messages.iter().map(|m| mock_tokens(&m.content).len() as u32).sum(),
            |p| mock_tokens(p).len() as u32,
        );
        Ok(GenOutput {
            text,
            finish_reason: finish,
            stats: GenStats {
                prompt_tokens,
                completion_tokens: produced,
                cached_tokens: 0,
                ttft_ms,
                total_ms,
                decode_tokens_per_s: if produced > 1 && decode_secs > 0.0 {
                    f64::from(produced - 1) / decode_secs
                } else {
                    0.0
                },
                prefill_tokens_per_s: 0.0,
                ..GenStats::default()
            },
        })
    }

    async fn tokenize(&self, handle: &ModelHandle, text: &str) -> NanoResult<Vec<u32>> {
        self.get(handle)?;
        Ok(mock_tokens(text).iter().map(|t| token_id(t)).collect())
    }

    async fn embed(&self, handle: &ModelHandle, texts: &[String]) -> NanoResult<Vec<Vec<f32>>> {
        self.get(handle)?;
        if !self.cfg.capabilities.contains(&Capability::Embeddings) {
            return Err(NanoError::Unsupported(format!("backend `{}` has no embeddings", self.cfg.id)));
        }
        Ok(texts
            .iter()
            .map(|t| {
                let mut v = vec![0f32; 8];
                for tok in mock_tokens(t) {
                    v[(token_id(&tok) % 8) as usize] += 1.0;
                }
                v
            })
            .collect())
    }

    async fn health(&self, handle: &ModelHandle) -> NanoResult<()> {
        if self.get(handle)?.healthy { Ok(()) } else { Err(NanoError::backend(&self.cfg.id, "mock runtime crashed")) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokens_concatenate_back() {
        let t = "Hello  world, this is\nNano.";
        assert_eq!(mock_tokens(t).concat(), t);
        assert_eq!(mock_tokens("a b").len(), 2);
        assert!(mock_tokens("").is_empty());
    }
}
