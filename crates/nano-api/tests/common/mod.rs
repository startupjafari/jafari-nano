//! Test harness: a real `ApiServer` on 127.0.0.1:0 with a mock inference backend and a
//! scripted engine. No llama-server, no network beyond loopback.
#![allow(dead_code)]

use async_trait::async_trait;
use nano_api::{ApiServer, Engine, ServerOptions, Services, ServicesOptions, ShutdownReport};
use nano_core::{
    CancellationToken, ExecStats, FinishReason, NanoConfig, NanoError, NanoResult, Output, Provenance, Request,
    Response, RouteKind, TokenSink,
};
use nano_infer::manager::BackendEntry;
use nano_infer::mock::{MockBackend, MockConfig};
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

/// Scripted engine: streams `tokens` with `delay` between them; `endless` keeps streaming
/// until cancelled. Records calls and cancellations.
#[derive(Debug)]
pub struct TestEngine {
    pub tokens: Vec<String>,
    pub delay: Duration,
    pub endless: bool,
    pub fail: Option<String>,
    pub calls: AtomicU32,
    pub cancelled: AtomicU32,
    pub finished: AtomicU32,
}

impl TestEngine {
    pub fn new(tokens: &[&str]) -> Self {
        TestEngine {
            tokens: tokens.iter().map(|s| s.to_string()).collect(),
            delay: Duration::from_millis(1),
            endless: false,
            fail: None,
            calls: AtomicU32::new(0),
            cancelled: AtomicU32::new(0),
            finished: AtomicU32::new(0),
        }
    }

    pub fn endless() -> Self {
        TestEngine { endless: true, delay: Duration::from_millis(20), ..TestEngine::new(&["tick "]) }
    }

    pub fn slow(delay: Duration) -> Self {
        TestEngine { delay, ..TestEngine::new(&["slow"]) }
    }

    fn response(&self, req: &Request, text: String) -> Response {
        Response {
            id: req.id.clone(),
            output: Output::Text(text),
            finish_reason: Some(FinishReason::Stop),
            citations: Vec::new(),
            provenance: Provenance {
                route: RouteKind::Algorithmic,
                executor: "test.engine".into(),
                model: None,
                cache_layer: None,
                decision: None,
                escalations: Vec::new(),
                degraded: false,
            },
            stats: ExecStats { total_ms: 1.0, prompt_tokens: 3, completion_tokens: 2, ..Default::default() },
        }
    }
}

#[async_trait]
impl Engine for TestEngine {
    async fn execute(&self, req: Request, sink: Option<TokenSink>, cancel: CancellationToken) -> NanoResult<Response> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        if let Some(f) = &self.fail {
            return Err(NanoError::backend("test", f.clone()));
        }
        let mut text = String::new();
        let mut i = 0usize;
        loop {
            if !self.endless && i >= self.tokens.len() {
                break;
            }
            tokio::select! {
                _ = cancel.cancelled() => {
                    self.cancelled.fetch_add(1, Ordering::SeqCst);
                    return Err(NanoError::Cancelled);
                }
                _ = tokio::time::sleep(self.delay) => {}
            }
            let t = self.tokens[i % self.tokens.len()].clone();
            text.push_str(&t);
            if let Some(s) = &sink
                && s.send(t).await.is_err()
            {
                // Receiver gone: treat like a cancel.
                self.cancelled.fetch_add(1, Ordering::SeqCst);
                return Err(NanoError::Cancelled);
            }
            i += 1;
        }
        self.finished.fetch_add(1, Ordering::SeqCst);
        Ok(self.response(&req, text))
    }

    fn router_stats(&self, _recent: usize, _tenant: Option<&str>) -> NanoResult<serde_json::Value> {
        Ok(serde_json::json!({ "requests": self.calls.load(Ordering::SeqCst) }))
    }
}

pub struct Harness {
    pub base: String,
    pub addr: SocketAddr,
    pub server: ApiServer,
    pub mock: Arc<MockBackend>,
    pub dir: tempfile::TempDir,
    stop: Option<tokio::sync::oneshot::Sender<()>>,
    task: Option<tokio::task::JoinHandle<NanoResult<ShutdownReport>>>,
}

pub fn config(dir: &std::path::Path) -> NanoConfig {
    let mut cfg = NanoConfig::default();
    cfg.engine.data_dir = Some(dir.join("data"));
    cfg.inference.models_dir = Some(dir.join("data").join("models"));
    cfg.inference.runtime_dir = Some(dir.join("no-runtimes"));
    cfg.api.port = 0;
    cfg
}

pub struct Setup {
    pub engine: Option<Arc<dyn Engine>>,
    /// Attach `PinnedModelEngine` over the harness' Model Manager.
    pub pinned: bool,
    /// Attach the Phase 6 orchestrator (`nano-engine`) over the harness' Model Manager.
    pub orchestrator: bool,
    /// Attach `PinnedModelEngine::fallback` with this reason (orchestrator build failed).
    pub fallback: Option<&'static str>,
    pub options: ServerOptions,
    pub tweak: Box<dyn FnOnce(&mut NanoConfig)>,
    pub mock: MockConfig,
}

impl Default for Setup {
    fn default() -> Self {
        Setup {
            engine: None,
            pinned: false,
            orchestrator: false,
            fallback: None,
            options: ServerOptions::default(),
            tweak: Box::new(|_| {}),
            mock: MockConfig::default(),
        }
    }
}

impl Setup {
    pub fn engine(mut self, e: Arc<dyn Engine>) -> Self {
        self.engine = Some(e);
        self
    }
    pub fn options(mut self, o: ServerOptions) -> Self {
        self.options = o;
        self
    }
    pub fn config(mut self, f: impl FnOnce(&mut NanoConfig) + 'static) -> Self {
        self.tweak = Box::new(f);
        self
    }
}

impl Harness {
    pub async fn start(setup: Setup) -> Harness {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut cfg = config(dir.path());
        (setup.tweak)(&mut cfg);
        std::fs::create_dir_all(cfg.models_dir()).expect("models dir");
        let mock = Arc::new(MockBackend::new(setup.mock));
        let services = Services::open(
            cfg.clone(),
            ServicesOptions {
                local_backend: Some(BackendEntry::new(mock.clone())),
                in_memory_registry: true,
                ..Default::default()
            },
        )
        .expect("services");
        let services = Arc::new(services);
        if let Some(e) = setup.engine {
            services.set_engine(e).expect("engine");
        } else if setup.pinned {
            services.set_engine(Arc::new(nano_api::PinnedModelEngine::new(services.models.clone()))).expect("engine");
        } else if let Some(why) = setup.fallback {
            services
                .set_engine(Arc::new(nano_api::PinnedModelEngine::fallback(services.models.clone(), why)))
                .expect("engine");
        } else if setup.orchestrator {
            nano_api::attach_orchestrator(&services).expect("orchestrator");
        }
        let server = ApiServer::new(services, setup.options);
        let listener = ApiServer::bind(&cfg).await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let (tx, rx) = tokio::sync::oneshot::channel::<()>();
        let s2 = server.clone();
        let task = tokio::spawn(async move {
            s2.serve(listener, async move {
                let _ = rx.await;
            })
            .await
        });
        Harness { base: format!("http://{addr}"), addr, server, mock, dir, stop: Some(tx), task: Some(task) }
    }

    pub fn url(&self, path: &str) -> String {
        format!("{}{path}", self.base)
    }

    pub fn http(&self) -> reqwest::Client {
        nano_client::ensure_tls_provider();
        reqwest::Client::builder().no_proxy().build().expect("client")
    }

    pub fn client(&self, key: Option<String>) -> nano_client::NanoClient {
        nano_client::NanoClient::new(&self.base, key).expect("client")
    }

    pub async fn shutdown(mut self) -> ShutdownReport {
        if let Some(tx) = self.stop.take() {
            let _ = tx.send(());
        }
        let task = self.task.take().expect("task");
        tokio::time::timeout(Duration::from_secs(30), task)
            .await
            .expect("shutdown in time")
            .expect("join")
            .expect("serve")
    }

    pub fn trigger_shutdown(&mut self) -> tokio::task::JoinHandle<NanoResult<ShutdownReport>> {
        if let Some(tx) = self.stop.take() {
            let _ = tx.send(());
        }
        self.task.take().expect("task")
    }
}

/// Collect SSE `data:` payloads of a response body.
pub async fn sse_payloads(resp: reqwest::Response) -> Vec<String> {
    let body = resp.text().await.expect("body");
    let mut out = Vec::new();
    for block in body.split("\n\n") {
        let data: Vec<&str> =
            block.lines().filter_map(|l| l.strip_prefix("data: ").or(l.strip_prefix("data:"))).collect();
        if !data.is_empty() {
            out.push(data.join("\n"));
        }
    }
    out
}

pub fn chat_body(stream: bool) -> serde_json::Value {
    serde_json::json!({ "model": "auto", "messages": [{ "role": "user", "content": "hi" }], "stream": stream })
}

pub async fn wait_until(mut f: impl FnMut() -> bool, timeout: Duration) -> bool {
    let start = std::time::Instant::now();
    while start.elapsed() < timeout {
        if f() {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    f()
}
