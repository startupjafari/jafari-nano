//! Backend contract test suite (feature `test-util`).
//!
//! One function, [`run_backend_contract`], exercises any [`InferenceBackend`] through
//! load / health / generate / stream / cancel / sink drop / max_tokens / tokenize /
//! embeddings / invalid input / concurrency / unload and the error paths after unload.
//! It runs against `MockBackend` always and against `LlamaServerBackend` when a real
//! runtime and model are available. Every check has its own timeout and the suite
//! collects all failures instead of stopping at the first.

use nano_core::{
    CancellationToken, Capability, FinishReason, GenParams, GenRequest, InferenceBackend, Message, ModelSpec,
    NanoError, RuntimeLimits,
};
use std::future::Future;
use std::time::{Duration, Instant};

/// Inputs of a contract run.
#[derive(Debug, Clone)]
pub struct ContractCase {
    pub spec: ModelSpec,
    pub limits: RuntimeLimits,
    /// Raw prompt that makes the model keep generating (e.g. a counting sequence).
    pub long_prompt: String,
    /// `max_tokens` for the generation that gets cancelled.
    pub long_tokens: u32,
    /// Max time from `cancel()` until `generate` returns.
    pub cancel_return_within: Duration,
    pub expect_tokenize: bool,
    pub expect_embeddings: bool,
    /// Per-check timeout.
    pub check_timeout: Duration,
}

impl ContractCase {
    pub fn new(spec: ModelSpec, limits: RuntimeLimits) -> Self {
        let expect_tokenize = spec.has(Capability::Tokenize);
        let expect_embeddings = spec.has(Capability::Embeddings) && !spec.has(Capability::Completion);
        ContractCase {
            spec,
            limits,
            long_prompt: "1, 2, 3, 4, 5, 6, 7, 8, 9, 10,".into(),
            long_tokens: 400,
            cancel_return_within: Duration::from_millis(500),
            expect_tokenize,
            expect_embeddings,
            check_timeout: Duration::from_secs(180),
        }
    }
}

/// Result of a contract run.
#[derive(Debug, Default)]
pub struct ContractReport {
    pub passed: Vec<String>,
    pub failed: Vec<(String, String)>,
    /// Measurements and observations worth printing (cancel latency, ...).
    pub notes: Vec<String>,
}

impl ContractReport {
    /// Panic with every failure listed.
    pub fn assert_ok(&self) {
        if !self.failed.is_empty() {
            let list: Vec<String> = self.failed.iter().map(|(n, e)| format!("  - {n}: {e}")).collect();
            panic!(
                "backend contract failed ({} of {}):\n{}",
                self.failed.len(),
                self.failed.len() + self.passed.len(),
                list.join("\n")
            );
        }
    }

    async fn check<F>(&mut self, name: &str, timeout: Duration, f: F)
    where
        F: Future<Output = Result<(), String>>,
    {
        match tokio::time::timeout(timeout, f).await {
            Ok(Ok(())) => self.passed.push(name.to_string()),
            Ok(Err(e)) => self.failed.push((name.to_string(), e)),
            Err(_) => self.failed.push((name.to_string(), format!("timed out after {timeout:?}"))),
        }
    }
}

fn chat(text: &str, max_tokens: u32) -> GenRequest {
    GenRequest {
        messages: vec![Message::user(text)],
        prompt: None,
        params: GenParams { max_tokens, temperature: 0.0, seed: Some(1), ..GenParams::default() },
        json_schema: None,
        cache_prompt: false,
    }
}

fn raw(text: &str, max_tokens: u32) -> GenRequest {
    GenRequest {
        messages: Vec::new(),
        prompt: Some(text.into()),
        params: GenParams { max_tokens, temperature: 0.0, seed: Some(1), ..GenParams::default() },
        json_schema: None,
        cache_prompt: false,
    }
}

/// Run the whole contract against `backend`. Loads and unloads its own instance.
pub async fn run_backend_contract(backend: &dyn InferenceBackend, case: &ContractCase) -> ContractReport {
    let mut r = ContractReport::default();
    let t = case.check_timeout;

    r.check("identity", t, async {
        if backend.id().is_empty() {
            return Err("empty backend id".into());
        }
        let caps = backend.capabilities();
        if !caps.capabilities.contains(&Capability::Streaming) {
            return Err("backend does not advertise streaming".into());
        }
        Ok(())
    })
    .await;

    r.check("load_precancelled", t, async {
        let c = CancellationToken::new();
        c.cancel();
        match backend.load(&case.spec, &case.limits, c).await {
            Err(NanoError::Cancelled) => Ok(()),
            Err(e) => Err(format!("expected Cancelled, got {e}")),
            Ok(h) => {
                let _ = backend.unload(&h).await;
                Err("load succeeded with a cancelled token".into())
            }
        }
    })
    .await;

    let handle = match tokio::time::timeout(t, backend.load(&case.spec, &case.limits, CancellationToken::new())).await {
        Ok(Ok(h)) => {
            r.passed.push("load".into());
            h
        }
        Ok(Err(e)) => {
            r.failed.push(("load".into(), e.to_string()));
            return r;
        }
        Err(_) => {
            r.failed.push(("load".into(), "timed out".into()));
            return r;
        }
    };
    let h = &handle;

    r.check("handle_identity", t, async {
        if h.model != case.spec.id || h.backend != backend.id() {
            return Err(format!("handle {h:?} does not match model/backend"));
        }
        Ok(())
    })
    .await;

    r.check("health_loaded", t, async { backend.health(h).await.map_err(|e| e.to_string()) }).await;

    let chat_capable = case.spec.has(Capability::Chat) || case.spec.capabilities.is_empty();
    if !case.expect_embeddings {
        r.check("generate_basic", t, async {
            let req = if chat_capable { chat("Say hello.", 24) } else { raw(&case.long_prompt, 24) };
            let out = backend.generate(h, req, None, CancellationToken::new()).await.map_err(|e| e.to_string())?;
            if out.stats.completion_tokens == 0 {
                return Err("no completion tokens".into());
            }
            if out.stats.completion_tokens > 24 {
                return Err(format!("{} tokens > max_tokens 24", out.stats.completion_tokens));
            }
            if out.finish_reason == FinishReason::Cancelled {
                return Err("finish reason Cancelled without cancel".into());
            }
            if out.stats.ttft_ms > out.stats.total_ms + 1e-6 || out.stats.total_ms <= 0.0 {
                return Err(format!("bad timings ttft {} total {}", out.stats.ttft_ms, out.stats.total_ms));
            }
            Ok(())
        })
        .await;

        r.check("stream_matches_text", t, async {
            let (tx, mut rx) = tokio::sync::mpsc::channel(64);
            let collector = tokio::spawn(async move {
                let mut chunks = Vec::new();
                while let Some(c) = rx.recv().await {
                    chunks.push(c);
                }
                chunks
            });
            let out = backend
                .generate(h, raw(&case.long_prompt, 16), Some(tx), CancellationToken::new())
                .await
                .map_err(|e| e.to_string())?;
            let chunks = collector.await.map_err(|e| e.to_string())?;
            if chunks.concat() != out.text {
                return Err(format!("streamed {:?} != text {:?}", chunks.concat(), out.text));
            }
            if chunks.len() < 2 {
                return Err(format!("only {} chunk(s) streamed", chunks.len()));
            }
            Ok(())
        })
        .await;

        r.check("max_tokens_length", t, async {
            let out = backend
                .generate(h, raw(&case.long_prompt, 8), None, CancellationToken::new())
                .await
                .map_err(|e| e.to_string())?;
            if out.stats.completion_tokens > 8 {
                return Err(format!("{} tokens > 8", out.stats.completion_tokens));
            }
            if out.finish_reason != FinishReason::Length && out.stats.completion_tokens == 8 {
                return Err(format!("8 tokens but finish {:?}", out.finish_reason));
            }
            Ok(())
        })
        .await;

        let mut cancel_ms = None;
        r.check("cancel_midstream", t, async {
            let (tx, mut rx) = tokio::sync::mpsc::channel(256);
            let cancel = CancellationToken::new();
            let c2 = cancel.clone();
            let watcher = tokio::spawn(async move {
                let mut n = 0;
                while rx.recv().await.is_some() {
                    n += 1;
                    if n == 3 {
                        let at = Instant::now();
                        c2.cancel();
                        // Keep draining so backpressure never hides a missing cancel.
                        while rx.recv().await.is_some() {}
                        return Some(at);
                    }
                }
                None
            });
            let res = backend.generate(h, raw(&case.long_prompt, case.long_tokens), Some(tx), cancel).await;
            let returned = Instant::now();
            let at = watcher.await.map_err(|e| e.to_string())?;
            let Some(at) = at else { return Err(format!("fewer than 3 chunks before the end: {res:?}")) };
            let took = returned.saturating_duration_since(at);
            cancel_ms = Some(took.as_secs_f64() * 1000.0);
            match res {
                Err(NanoError::Cancelled) => {}
                Ok(o) if o.finish_reason == FinishReason::Cancelled => {}
                other => return Err(format!("expected Cancelled, got {other:?}")),
            }
            if took > case.cancel_return_within {
                return Err(format!("generate returned {took:?} after cancel"));
            }
            Ok(())
        })
        .await;
        if let Some(ms) = cancel_ms {
            r.notes.push(format!("cancel → generate returned in {ms:.1} ms"));
        }

        r.check("sink_dropped_stops", t, async {
            let (tx, mut rx) = tokio::sync::mpsc::channel(1);
            let dropper = tokio::spawn(async move {
                let _ = rx.recv().await;
                let at = Instant::now();
                drop(rx);
                at
            });
            let res =
                backend.generate(h, raw(&case.long_prompt, case.long_tokens), Some(tx), CancellationToken::new()).await;
            let returned = Instant::now();
            let at = dropper.await.map_err(|e| e.to_string())?;
            match res {
                Err(NanoError::Cancelled) => {}
                Ok(o) if o.finish_reason == FinishReason::Cancelled => {}
                other => return Err(format!("expected Cancelled after sink drop, got {other:?}")),
            }
            let took = returned.saturating_duration_since(at);
            if took > case.cancel_return_within * 2 {
                return Err(format!("generate returned {took:?} after the sink was dropped"));
            }
            Ok(())
        })
        .await;

        r.check("works_after_cancel", t, async {
            let out = backend
                .generate(h, raw(&case.long_prompt, 4), None, CancellationToken::new())
                .await
                .map_err(|e| e.to_string())?;
            if out.stats.completion_tokens == 0 { Err("no tokens after a cancelled request".into()) } else { Ok(()) }
        })
        .await;

        r.check("concurrent_requests_share_instance", t, async {
            let a = backend.generate(h, raw(&case.long_prompt, 6), None, CancellationToken::new());
            let b = backend.generate(h, raw("Once upon a time", 6), None, CancellationToken::new());
            let (a, b) = tokio::join!(a, b);
            a.map_err(|e| format!("first: {e}"))?;
            b.map_err(|e| format!("second: {e}"))?;
            Ok(())
        })
        .await;
    }

    r.check("invalid_request", t, async {
        let mut bad = chat("x", 4);
        bad.messages.clear();
        match backend.generate(h, bad, None, CancellationToken::new()).await {
            Err(NanoError::InvalidInput(_)) => {}
            other => return Err(format!("empty request: expected InvalidInput, got {other:?}")),
        }
        let mut zero = raw("x", 4);
        zero.params.max_tokens = 0;
        match backend.generate(h, zero, None, CancellationToken::new()).await {
            Err(NanoError::InvalidInput(_)) => Ok(()),
            other => Err(format!("max_tokens 0: expected InvalidInput, got {other:?}")),
        }
    })
    .await;

    r.check("tokenize", t, async {
        let res = backend.tokenize(h, "Hello world, this is Nano.").await;
        if !case.expect_tokenize {
            return match res {
                Err(NanoError::Unsupported(_)) | Ok(_) => Ok(()),
                Err(e) => Err(format!("unexpected error {e}")),
            };
        }
        let a = res.map_err(|e| e.to_string())?;
        let b = backend.tokenize(h, "Hello world, this is Nano.").await.map_err(|e| e.to_string())?;
        if a.is_empty() || a != b {
            return Err(format!("tokenize not deterministic or empty: {a:?} vs {b:?}"));
        }
        let empty = backend.tokenize(h, "").await.map_err(|e| e.to_string())?;
        if !empty.is_empty() {
            return Err(format!("empty text gave {empty:?}"));
        }
        Ok(())
    })
    .await;

    r.check("embeddings_capability", t, async {
        let res = backend.embed(h, &["a".into(), "b".into()]).await;
        match (case.expect_embeddings, res) {
            (true, Ok(v)) if v.len() == 2 && !v[0].is_empty() && v[0].len() == v[1].len() => Ok(()),
            (true, other) => Err(format!("expected 2 embeddings, got {other:?}")),
            (false, Err(NanoError::Unsupported(_))) => Ok(()),
            (false, other) => Err(format!("expected Unsupported, got {other:?}")),
        }
    })
    .await;

    r.check("unload", t, async { backend.unload(h).await.map_err(|e| e.to_string()) }).await;

    r.check("errors_after_unload", t, async {
        if backend.health(h).await.is_ok() {
            return Err("health ok after unload".into());
        }
        match backend.generate(h, raw("x", 2), None, CancellationToken::new()).await {
            Err(NanoError::NotFound { .. } | NanoError::NotReady(_)) => {}
            other => return Err(format!("generate after unload: expected NotFound/NotReady, got {other:?}")),
        }
        match backend.unload(h).await {
            Ok(()) | Err(NanoError::NotFound { .. }) => Ok(()),
            Err(e) => Err(format!("second unload: {e}")),
        }
    })
    .await;

    r
}
