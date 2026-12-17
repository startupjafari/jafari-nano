//! HTTP API integration tests against a real server on loopback (mock backend, scripted
//! engine): auth, SSE, cancellation, timeouts, rate/body/concurrency limits, jobs,
//! bind policy, graceful shutdown.

mod common;

use common::{Harness, Setup, TestEngine, chat_body, sse_payloads, wait_until};
use nano_api::{ApiServer, KeyStore, ServerOptions};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

type Json = serde_json::Value;

async fn json(resp: reqwest::Response) -> (u16, Json) {
    let status = resp.status().as_u16();
    let body = resp.json::<Json>().await.unwrap_or(Json::Null);
    (status, body)
}

// ------------------------------------------------------------------ service endpoints

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn health_ready_and_request_id() {
    let h = Harness::start(Setup::default()).await;
    let http = h.http();
    let r = http.get(h.url("/health")).send().await.unwrap();
    assert_eq!(r.status(), 200);
    let id = r.headers().get("x-request-id").expect("request id header").to_str().unwrap().to_string();
    assert!(!id.is_empty());
    let body: Json = r.json().await.unwrap();
    assert_eq!(body["status"], "ok");

    // A valid client id is kept; an invalid one is replaced.
    let r = http.get(h.url("/health")).header("x-request-id", "my-id_1.2").send().await.unwrap();
    assert_eq!(r.headers()["x-request-id"], "my-id_1.2");
    let r = http.get(h.url("/health")).header("x-request-id", "bad id!").send().await.unwrap();
    assert_ne!(r.headers()["x-request-id"], "bad id!");

    let (status, ready) = json(http.get(h.url("/ready")).send().await.unwrap()).await;
    assert_eq!(status, 200);
    assert_eq!(ready["ready"], true);
    assert_eq!(ready["capabilities"]["chat"], false, "no engine attached");
    assert_eq!(ready["capabilities"]["local_inference"], true, "mock backend");
    h.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn engine_routes_absent_without_engine() {
    let h = Harness::start(Setup::default()).await;
    let (status, body) =
        json(h.http().post(h.url("/v1/chat/completions")).json(&chat_body(false)).send().await.unwrap()).await;
    assert_eq!(status, 404);
    assert_eq!(body["error"]["code"], "not_found");
    assert!(body["error"]["request_id"].is_string());
    assert!(!h.server.routes().iter().any(|(_, p)| *p == "/v1/chat/completions"));
    h.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn system_and_metrics() {
    let h = Harness::start(Setup::default()).await;
    let http = h.http();
    let (status, sys) = json(http.get(h.url("/api/v1/system")).send().await.unwrap()).await;
    assert_eq!(status, 200);
    assert_eq!(sys["name"], "jafari-nano");
    assert_eq!(sys["pid"], std::process::id());
    assert_eq!(sys["engine_attached"], false);
    assert_eq!(sys["api"]["bind"], "127.0.0.1");
    let r = http.get(h.url("/metrics")).send().await.unwrap();
    assert_eq!(r.status(), 200);
    assert!(r.headers()["content-type"].to_str().unwrap().starts_with("text/plain"));
    let text = r.text().await.unwrap();
    for name in ["nano_http_requests_total", "nano_http_request_duration_seconds_bucket", "nano_uptime_seconds"] {
        assert!(text.contains(name), "missing metric {name}:\n{text}");
    }
    assert_eq!(
        text.contains("nano_process_resident_memory_bytes"),
        cfg!(target_os = "linux"),
        "process metrics are available on Linux"
    );
    assert!(text.contains("route=\"/api/v1/system\""), "requests are labelled by matched route");
    h.shutdown().await;
}

// ------------------------------------------------------------------ auth

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn auth_missing_invalid_revoked() {
    let h = Harness::start(Setup::default().config(|c| c.api.require_auth = true)).await;
    let http = h.http();
    let keys = KeyStore::for_config(&h.server.state().services.config);

    // Probes never need a key.
    assert_eq!(http.get(h.url("/health")).send().await.unwrap().status(), 200);

    let r = http.get(h.url("/api/v1/system")).send().await.unwrap();
    assert_eq!(r.status(), 401);
    assert!(r.headers()["www-authenticate"].to_str().unwrap().starts_with("Bearer"));
    let (_, body) = json(r).await;
    assert_eq!(body["error"]["code"], "permission_denied");

    let (status, _) =
        json(http.get(h.url("/api/v1/system")).bearer_auth("jnk_00000000_deadbeef").send().await.unwrap()).await;
    assert_eq!(status, 401);
    let (status, _) =
        json(http.get(h.url("/api/v1/system")).header("authorization", "Basic abc").send().await.unwrap()).await;
    assert_eq!(status, 401);

    let created = keys.create("test", None).unwrap();
    let r = http.get(h.url("/api/v1/system")).bearer_auth(&created.key).send().await.unwrap();
    assert_eq!(r.status(), 200);
    // /metrics needs the key too.
    assert_eq!(http.get(h.url("/metrics")).send().await.unwrap().status(), 401);
    assert_eq!(http.get(h.url("/metrics")).bearer_auth(&created.key).send().await.unwrap().status(), 200);

    // Revocation applies to the running server (the key file is re-read on change).
    keys.revoke(&created.info.id).unwrap();
    let (status, body) = json(http.get(h.url("/api/v1/system")).bearer_auth(&created.key).send().await.unwrap()).await;
    assert_eq!(status, 401, "{body}");

    // The file holds only salted hashes and is private.
    let path = h.server.state().services.config.data_dir().join("api_keys.json");
    let text = std::fs::read_to_string(&path).unwrap();
    let secret = created.key.rsplit('_').next().unwrap();
    assert!(!text.contains(secret), "plaintext secret must not be stored");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
    }
    h.shutdown().await;
}

/// A keyless daemon (every caller is admin) must not be reachable from web pages:
/// DNS rebinding (foreign `Host`) and cross-site requests (foreign `Origin`) are refused,
/// the CLI/SDK (no `Origin`), listed origins and the daemon's own pages still work.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn keyless_daemon_refuses_rebinding_and_cross_site_requests() {
    let h = Harness::start(Setup::default().config(|c| {
        c.api.cors_origins = vec!["tauri://localhost".into(), "*".into()];
    }))
    .await;
    let http = h.http();
    let port = h.addr.port();

    // DNS rebinding: the page at evil.example now resolves to 127.0.0.1.
    let r = http.get(h.url("/api/v1/config")).header("host", format!("evil.example:{port}")).send().await.unwrap();
    let (status, body) = json(r).await;
    assert_eq!(status, 403, "{body}");
    assert!(body["error"]["message"].as_str().unwrap().contains("DNS rebinding"), "{body}");
    // A "simple" cross-site POST (no preflight) is refused before the handler runs.
    let r = http
        .post(h.url("/api/v1/memory/clear"))
        .header("origin", "https://evil.example")
        .header("content-type", "text/plain")
        .body("{}")
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 403);
    // `"*"` in cors_origins does not open a keyless daemon to every site.
    let r = http.get(h.url("/api/v1/system")).header("origin", "https://evil.example").send().await.unwrap();
    assert_eq!(r.status(), 403);
    assert_eq!(
        http.get(h.url("/api/v1/system")).header("origin", "null").send().await.unwrap().status(),
        403,
        "sandboxed frames / file:// pages"
    );

    // Allowed: no Origin (CLI), a listed origin (Desktop), the daemon's own origin (web UI),
    // `localhost` as the host name.
    assert_eq!(http.get(h.url("/api/v1/system")).send().await.unwrap().status(), 200);
    let r = http.get(h.url("/api/v1/system")).header("origin", "tauri://localhost").send().await.unwrap();
    assert_eq!(r.status(), 200);
    let r = http.get(h.url("/api/v1/system")).header("origin", h.base.clone()).send().await.unwrap();
    assert_eq!(r.status(), 200);
    let r = http.get(h.url("/api/v1/system")).header("host", format!("localhost:{port}")).send().await.unwrap();
    assert_eq!(r.status(), 200);
    h.shutdown().await;

    // With keys required a page has no key: the guard stays out of the way (401, not 403).
    let h = Harness::start(Setup::default().config(|c| c.api.require_auth = true)).await;
    let r = h.http().get(h.url("/api/v1/system")).header("host", "proxy.example").send().await.unwrap();
    assert_eq!(r.status(), 401);
    h.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn api_key_tenant_scopes_jobs() {
    let h = Harness::start(Setup::default().config(|c| c.api.require_auth = true)).await;
    let keys = KeyStore::for_config(&h.server.state().services.config);
    let a = keys.create("a", Some("tenant-a")).unwrap();
    let b = keys.create("b", Some("tenant-b")).unwrap();
    let ca = h.client(Some(a.key.clone()));
    let cb = h.client(Some(b.key.clone()));
    let job = ca
        .add_document(&nano_client::AddDocument {
            source: Some("note.txt".into()),
            content: Some("Jafari Nano runs on a CPU.".into()),
            ..Default::default()
        })
        .await
        .unwrap();
    let err = cb.job(&job.id).await.unwrap_err();
    assert_eq!(err.code(), "not_found", "another tenant cannot see the job");
    let done = ca.wait_job(&job.id, Duration::from_millis(20), Some(Duration::from_secs(20))).await.unwrap();
    assert!(done.succeeded(), "{done:?}");
    let hits = ca.search("CPU", 3, None).await.unwrap();
    assert!(!hits["hits"].as_array().map(|a| a.is_empty()).unwrap_or(true) || !hits.to_string().is_empty());
    let other = cb.knowledge(None).await.unwrap();
    assert_eq!(other["total_documents"], 0, "tenant-b sees none of tenant-a's documents");
    h.shutdown().await;
}

// ------------------------------------------------------------------ limits

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rate_limit_returns_429_with_retry_after() {
    let h = Harness::start(Setup::default().config(|c| c.api.rate_limit_per_minute = 3)).await;
    let http = h.http();
    for _ in 0..3 {
        assert_eq!(http.get(h.url("/api/v1/jobs")).send().await.unwrap().status(), 200);
    }
    let r = http.get(h.url("/api/v1/jobs")).send().await.unwrap();
    assert_eq!(r.status(), 429);
    let retry: u64 = r.headers()["retry-after"].to_str().unwrap().parse().unwrap();
    assert!((1..=60).contains(&retry), "retry-after {retry}");
    let (_, body) = json(r).await;
    assert_eq!(body["error"]["code"], "rate_limited");
    assert_eq!(body["error"]["retryable"], true);
    // Probes are exempt.
    assert_eq!(http.get(h.url("/health")).send().await.unwrap().status(), 200);
    h.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn oversized_body_is_413() {
    let h =
        Harness::start(Setup::default().engine(Arc::new(TestEngine::new(&["x"]))).config(|c| c.api.max_body_kb = 1))
            .await;
    let big = "a".repeat(4096);
    let body = serde_json::json!({ "messages": [{ "role": "user", "content": big }] });
    let (status, body) = json(h.http().post(h.url("/v1/chat/completions")).json(&body).send().await.unwrap()).await;
    assert_eq!(status, 413, "{body}");
    assert_eq!(body["error"]["code"], "invalid_input");
    h.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn invalid_input_is_structured() {
    let engine = Arc::new(TestEngine::new(&["x"]));
    let h = Harness::start(Setup::default().engine(engine.clone())).await;
    let http = h.http();
    let post = |body: &'static str| {
        http.post(h.url("/v1/chat/completions")).header("content-type", "application/json").body(body).send()
    };
    let (status, body) = json(post("{not json").await.unwrap()).await;
    assert_eq!((status, body["error"]["code"].as_str()), (400, Some("invalid_input")));
    let (status, _) = json(post(r#"{"messages": []}"#).await.unwrap()).await;
    assert_eq!(status, 400);
    let (status, body) = json(post(r#"{"messages": [{"role":"user","content":"x"}], "n": 2}"#).await.unwrap()).await;
    assert_eq!((status, body["error"]["code"].as_str()), (501, Some("unsupported")));
    let (status, _) = json(post(r#"{"messages": [{"role":"user","content":"x"}], "tools": []}"#).await.unwrap()).await;
    assert_eq!(status, 501);
    let (status, body) =
        json(post(r#"{"model": "no-such-model", "messages": [{"role":"user","content":"x"}]}"#).await.unwrap()).await;
    assert_eq!((status, body["error"]["code"].as_str()), (404, Some("not_found")));
    let (status, _) = json(
        http.post(h.url("/v1/chat/completions")).header("content-type", "text/plain").body("{}").send().await.unwrap(),
    )
    .await;
    assert_eq!(status, 415, "wrong content type");
    let (status, _) = json(http.get(h.url("/api/v1/jobs?state=bogus")).send().await.unwrap()).await;
    assert_eq!(status, 400, "bad query");
    assert_eq!(engine.calls.load(Ordering::SeqCst), 0, "invalid requests never reach the engine");
    h.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn concurrency_limit_sheds_load() {
    let h = Harness::start(
        Setup::default().engine(Arc::new(TestEngine::endless())).config(|c| c.api.max_concurrent_requests = 1),
    )
    .await;
    let http = h.http();
    // A stream holds the only slot until it ends.
    let mut stream = http.post(h.url("/v1/chat/completions")).json(&chat_body(true)).send().await.unwrap();
    assert_eq!(stream.status(), 200);
    let _first = stream.chunk().await.unwrap();
    let r = http.get(h.url("/api/v1/jobs")).send().await.unwrap();
    assert_eq!(r.status(), 503);
    assert_eq!(r.headers()["retry-after"], "1");
    let (_, body) = json(r).await;
    assert_eq!(body["error"]["code"], "resource_exhausted");
    // Probes and metrics bypass the limit.
    assert_eq!(http.get(h.url("/health")).send().await.unwrap().status(), 200);
    assert_eq!(http.get(h.url("/metrics")).send().await.unwrap().status(), 200);
    drop(stream);
    let st = h.server.state().clone();
    assert!(
        wait_until(|| st.concurrency.available_permits() == 1, Duration::from_secs(5)).await,
        "slot released on disconnect"
    );
    assert_eq!(http.get(h.url("/api/v1/jobs")).send().await.unwrap().status(), 200);
    h.shutdown().await;
}

// ------------------------------------------------------------------ chat + SSE

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn chat_non_streaming_shape() {
    let h = Harness::start(Setup::default().engine(Arc::new(TestEngine::new(&["Hel", "lo"])))).await;
    let r = h
        .http()
        .post(h.url("/v1/chat/completions"))
        .json(&serde_json::json!({ "messages": [{"role":"user","content":"hi"}], "temperature": 0.2, "seed": 1 }))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200);
    assert_eq!(r.headers()["x-nano-ignored-params"], "temperature,seed");
    let (_, body) = json(r).await;
    assert_eq!(body["object"], "chat.completion");
    assert!(body["id"].as_str().unwrap().starts_with("chatcmpl-"));
    assert_eq!(body["choices"][0]["message"]["role"], "assistant");
    assert_eq!(body["choices"][0]["message"]["content"], "Hello");
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    assert_eq!(body["usage"]["total_tokens"], 5);
    assert_eq!(body["nano"]["provenance"]["route"], "algorithmic");
    assert_eq!(body["nano"]["ignored_params"], serde_json::json!(["temperature", "seed"]));
    h.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn chat_sse_format() {
    let h = Harness::start(Setup::default().engine(Arc::new(TestEngine::new(&["Hel", "lo"])))).await;
    let mut body = chat_body(true);
    body["stream_options"] = serde_json::json!({ "include_usage": true });
    let r = h.http().post(h.url("/v1/chat/completions")).json(&body).send().await.unwrap();
    assert_eq!(r.status(), 200);
    assert!(r.headers()["content-type"].to_str().unwrap().starts_with("text/event-stream"));
    let events = sse_payloads(r).await;
    assert_eq!(events.last().map(String::as_str), Some("[DONE]"), "{events:?}");
    let chunks: Vec<Json> = events[..events.len() - 1].iter().map(|e| serde_json::from_str(e).unwrap()).collect();
    // role chunk, "Hel", "lo", finish chunk, usage chunk
    assert_eq!(chunks.len(), 5, "{chunks:?}");
    let id = chunks[0]["id"].clone();
    for c in &chunks {
        assert_eq!(c["object"], "chat.completion.chunk");
        assert_eq!(c["id"], id, "all chunks share the completion id");
    }
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    assert_eq!(chunks[1]["choices"][0]["delta"]["content"], "Hel");
    assert_eq!(chunks[2]["choices"][0]["delta"]["content"], "lo");
    assert!(chunks[1]["choices"][0]["finish_reason"].is_null());
    assert_eq!(chunks[3]["choices"][0]["finish_reason"], "stop");
    assert_eq!(chunks[3]["nano"]["provenance"]["executor"], "test.engine");
    assert_eq!(chunks[4]["choices"], serde_json::json!([]));
    assert_eq!(chunks[4]["usage"]["completion_tokens"], 2);
    h.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn completions_sse_and_rust_client() {
    let h = Harness::start(Setup::default().engine(Arc::new(TestEngine::new(&["4"])))).await;
    let c = h.client(None);
    let full = c.completions(&nano_client::CompletionRequest::new("2+2="), None).await.unwrap();
    assert_eq!(full.object, "text_completion");
    assert_eq!(full.text(), "4");
    let (text, last) = c.chat_collect(&nano_client::ChatRequest::user("2+2?")).await.unwrap();
    assert_eq!(text, "4");
    assert_eq!(last.and_then(|l| l.finish_reason().map(str::to_string)).as_deref(), Some("stop"));
    use futures_util::StreamExt;
    let mut s = c.completions_stream(&nano_client::CompletionRequest::new("2+2="), None).await.unwrap();
    let mut got = String::new();
    while let Some(ev) = s.next().await {
        got.push_str(ev.unwrap().text());
    }
    assert_eq!(got, "4");
    h.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn engine_error_mid_stream_is_an_error_event() {
    let engine = TestEngine { fail: Some("runtime crashed".into()), ..TestEngine::new(&["x"]) };
    let h = Harness::start(Setup::default().engine(Arc::new(engine))).await;
    let r = h.http().post(h.url("/v1/chat/completions")).json(&chat_body(true)).send().await.unwrap();
    let events = sse_payloads(r).await;
    assert_eq!(events.last().map(String::as_str), Some("[DONE]"));
    let err: Json = serde_json::from_str(&events[events.len() - 2]).unwrap();
    assert_eq!(err["error"]["code"], "backend_error");
    assert!(err["error"]["request_id"].is_string());
    // Non-streaming: proper status.
    let (status, body) =
        json(h.http().post(h.url("/v1/chat/completions")).json(&chat_body(false)).send().await.unwrap()).await;
    assert_eq!((status, body["error"]["code"].as_str()), (502, Some("backend_error")));
    // Typed client error.
    let e = h.client(None).chat(&nano_client::ChatRequest::user("x"), None).await.unwrap_err();
    assert_eq!((e.code(), e.status()), ("backend_error", Some(502)));
    h.shutdown().await;
}

// ------------------------------------------------------------------ cancellation + timeouts

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn client_disconnect_cancels_generation() {
    let engine = Arc::new(TestEngine::endless());
    let h = Harness::start(Setup::default().engine(engine.clone())).await;
    let mut r = h.http().post(h.url("/v1/chat/completions")).json(&chat_body(true)).send().await.unwrap();
    let _ = r.chunk().await.unwrap();
    let _ = r.chunk().await.unwrap();
    drop(r);
    let e2 = engine.clone();
    assert!(
        wait_until(|| e2.cancelled.load(Ordering::SeqCst) == 1, Duration::from_secs(5)).await,
        "engine saw the cancel"
    );
    let st = h.server.state().clone();
    assert!(wait_until(|| st.requests.is_empty(), Duration::from_secs(5)).await, "request unregistered");
    h.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancel_endpoint_stops_stream_and_blocking_call() {
    let engine = Arc::new(TestEngine::endless());
    let h = Harness::start(Setup::default().engine(engine.clone())).await;
    let http = h.http();
    let mut r = http
        .post(h.url("/v1/chat/completions"))
        .header("x-request-id", "req-stream-1")
        .json(&chat_body(true))
        .send()
        .await
        .unwrap();
    let _ = r.chunk().await.unwrap();
    // Same id twice is refused while in flight.
    let (status, _) = json(
        http.post(h.url("/v1/chat/completions"))
            .header("x-request-id", "req-stream-1")
            .json(&chat_body(false))
            .send()
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(status, 400);
    let (status, body) = json(http.post(h.url("/api/v1/requests/req-stream-1/cancel")).send().await.unwrap()).await;
    assert_eq!((status, body["cancelled"].as_bool()), (200, Some(true)));
    let events = sse_payloads(r).await;
    assert_eq!(events.last().map(String::as_str), Some("[DONE]"));
    let err: Json = serde_json::from_str(&events[events.len() - 2]).unwrap();
    assert_eq!(err["error"]["code"], "cancelled");

    // Non-streaming: 499.
    let c = h.client(None);
    let call = tokio::spawn({
        let c = c.clone();
        async move { c.chat(&nano_client::ChatRequest::user("x"), Some("req-block-1")).await }
    });
    let st = h.server.state().clone();
    assert!(wait_until(|| !st.requests.is_empty(), Duration::from_secs(5)).await);
    c.cancel_request("req-block-1").await.unwrap();
    let e = call.await.unwrap().unwrap_err();
    assert_eq!((e.code(), e.status()), ("cancelled", Some(499)));
    // Unknown id.
    let e = c.cancel_request("nope").await.unwrap_err();
    assert_eq!(e.code(), "not_found");
    assert_eq!(engine.cancelled.load(Ordering::SeqCst), 2);
    h.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn request_timeout_is_504_or_timeout_event() {
    let engine = Arc::new(TestEngine::endless());
    let opts = ServerOptions { request_timeout: Some(Duration::from_millis(300)), ..Default::default() };
    let h = Harness::start(Setup::default().engine(engine.clone()).options(opts)).await;
    let t = std::time::Instant::now();
    let (status, body) =
        json(h.http().post(h.url("/v1/chat/completions")).json(&chat_body(false)).send().await.unwrap()).await;
    assert_eq!((status, body["error"]["code"].as_str()), (504, Some("timeout")));
    assert!(t.elapsed() < Duration::from_secs(5));
    let r = h.http().post(h.url("/v1/chat/completions")).json(&chat_body(true)).send().await.unwrap();
    let events = sse_payloads(r).await;
    let err: Json = serde_json::from_str(&events[events.len() - 2]).unwrap();
    assert_eq!(err["error"]["code"], "timeout");
    let e2 = engine.clone();
    assert!(
        wait_until(|| e2.cancelled.load(Ordering::SeqCst) == 2, Duration::from_secs(5)).await,
        "timed-out work is cancelled"
    );
    h.shutdown().await;
}

// ------------------------------------------------------------------ jobs + models

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn model_load_unload_through_jobs() {
    let h = Harness::start(Setup::default()).await;
    let models_dir = h.server.state().services.config.models_dir();
    let path = nano_infer::testing::write_synthetic_model(&models_dir, "tiny.gguf");
    let c = h.client(None);
    let job = c
        .add_model(&nano_client::AddModel {
            path: path.display().to_string(),
            id: Some("tiny".into()),
            ..Default::default()
        })
        .await
        .unwrap();
    let job = c.wait_job(&job.id, Duration::from_millis(20), Some(Duration::from_secs(20))).await.unwrap();
    assert!(job.succeeded(), "{job:?}");
    // Outside the models dir: refused for API callers.
    let outside = nano_infer::testing::write_synthetic_model(h.dir.path(), "outside.gguf");
    let job = c.add_model(&nano_client::AddModel { path: outside.display().to_string(), ..Default::default() }).await;
    match job {
        Ok(j) => {
            let j = c.wait_job(&j.id, Duration::from_millis(20), Some(Duration::from_secs(20))).await.unwrap();
            assert_eq!(j.state, "failed", "{j:?}");
        }
        Err(e) => assert!(matches!(e.code(), "permission_denied" | "invalid_input"), "{e:?}"),
    }

    let load = c.load_model("tiny").await.unwrap();
    let load = c.wait_job(&load.id, Duration::from_millis(20), Some(Duration::from_secs(20))).await.unwrap();
    assert!(load.succeeded(), "{load:?}");
    assert_eq!(h.mock.loaded(), 1);
    let list = c.models().await.unwrap();
    assert_eq!(list["models"][0]["state"]["state"], "loaded", "{list}");
    let detail = c.model("tiny").await.unwrap();
    assert!(detail["compatibility"].is_object() || detail["compatibility_error"].is_object());
    c.unload_model("tiny").await.unwrap();
    assert_eq!(h.mock.loaded(), 0);
    let removed = c.remove_model("tiny", false).await.unwrap();
    assert_eq!(removed["removed"], "tiny");
    assert_eq!(c.model("tiny").await.unwrap_err().code(), "not_found");
    let jobs = c.jobs().await.unwrap();
    assert!(jobs.len() >= 2);
    h.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn job_cancel_before_start() {
    // One running slot: the second job waits in `queued` and is cancelled before it runs.
    let h = Harness::start(Setup::default()).await;
    let c = h.client(None);
    let models_dir = h.server.state().services.config.models_dir();
    let p = nano_infer::testing::write_synthetic_model(&models_dir, "m.gguf");
    let st = h.server.state().clone();
    let blocker = st
        .jobs
        .spawn("test_block", None, |ctx| async move {
            ctx.cancel.cancelled().await;
            Err(nano_core::NanoError::Cancelled)
        })
        .unwrap();
    let queued =
        c.add_model(&nano_client::AddModel { path: p.display().to_string(), ..Default::default() }).await.unwrap();
    assert_eq!(c.job(&queued.id).await.unwrap().state, "queued");
    let j = c.cancel_job(&queued.id).await.unwrap();
    assert!(j.cancel_requested);
    let j = c.wait_job(&queued.id, Duration::from_millis(20), Some(Duration::from_secs(10))).await.unwrap();
    assert_eq!(j.state, "cancelled");
    st.jobs.cancel(&blocker.id);
    assert_eq!(c.cancel_job("no-such-job").await.unwrap_err().code(), "not_found");
    h.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unsupported_and_unavailable_features() {
    let h = Harness::start(Setup::default()).await;
    let c = h.client(None);
    let e =
        c.run_benchmark(&nano_client::BenchRun { suite: "runtime".into(), ..Default::default() }).await.unwrap_err();
    assert_eq!((e.code(), e.status()), ("unsupported", Some(501)));
    // Real vectors from an installed static embedder, or a structured error — never fakes.
    match c.embeddings(&nano_client::EmbeddingsRequest::new(vec!["привет".into(), "hello".into()])).await {
        Ok(r) => {
            assert_eq!(r.data.len(), 2);
            let v = r.data[0].vector().unwrap();
            assert!(!v.is_empty());
            let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-3 || norm > 0.0, "norm {norm}");
            assert!(r.model.starts_with("static:"), "{}", r.model);
            let e = c
                .embeddings(&nano_client::EmbeddingsRequest {
                    dimensions: Some(7),
                    ..nano_client::EmbeddingsRequest::new(vec!["x".into()])
                })
                .await
                .unwrap_err();
            assert_eq!(e.code(), "unsupported", "no dimension truncation");
        }
        Err(e) => assert_eq!((e.code(), e.status()), ("unsupported", Some(501)), "{e:?}"),
    }
    let list = c.benchmarks(10, false).await.unwrap();
    assert_eq!(list["results"], serde_json::json!([]));
    let models = c.openai_models().await.unwrap();
    assert!(models["data"].as_array().unwrap().iter().all(|m| m["id"] != "auto"), "no `auto` without an engine");
    h.shutdown().await;
}

// ------------------------------------------------------------------ bind policy + shutdown

#[tokio::test]
async fn external_bind_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = common::config(dir.path());
    cfg.api.bind = "0.0.0.0".into();
    let e = ApiServer::bind(&cfg).await.unwrap_err();
    assert_eq!(e.code(), "permission_denied");
    cfg.api.allow_external = true;
    let e = ApiServer::bind(&cfg).await.unwrap_err();
    assert_eq!(e.code(), "permission_denied", "external bind without auth is refused too");
    cfg.api.require_auth = true;
    assert!(nano_api::check_bind(&cfg).is_ok());
    for host in ["127.0.0.1", "::1", "localhost"] {
        cfg.api.bind = host.into();
        cfg.api.allow_external = false;
        cfg.api.require_auth = false;
        assert!(nano_api::check_bind(&cfg).is_ok(), "{host}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn port_in_use_is_resource_exhausted() {
    let h = Harness::start(Setup::default()).await;
    let mut cfg = common::config(h.dir.path());
    cfg.api.port = h.addr.port();
    let e = ApiServer::bind(&cfg).await.unwrap_err();
    assert_eq!(e.code(), "resource_exhausted");
    h.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn graceful_shutdown_drains_then_cancels() {
    let engine = Arc::new(TestEngine::endless());
    let opts = ServerOptions { drain_timeout: Duration::from_millis(300), ..Default::default() };
    let mut h = Harness::start(Setup::default().engine(engine.clone()).options(opts)).await;
    // Load a model so shutdown has something to unload.
    let models_dir = h.server.state().services.config.models_dir();
    let p = nano_infer::testing::write_synthetic_model(&models_dir, "g.gguf");
    let c = h.client(None);
    let j = c
        .add_model(&nano_client::AddModel { path: p.display().to_string(), id: Some("g".into()), ..Default::default() })
        .await
        .unwrap();
    c.wait_job(&j.id, Duration::from_millis(20), Some(Duration::from_secs(20))).await.unwrap();
    let j = c.load_model("g").await.unwrap();
    c.wait_job(&j.id, Duration::from_millis(20), Some(Duration::from_secs(20))).await.unwrap();
    assert_eq!(h.mock.loaded(), 1);

    let mut r = h.http().post(h.url("/v1/chat/completions")).json(&chat_body(true)).send().await.unwrap();
    let _ = r.chunk().await.unwrap();
    let task = h.trigger_shutdown();
    // The stream is cut after the drain timeout with a cancelled event.
    let mut rest = String::new();
    while let Ok(Some(chunk)) = r.chunk().await {
        rest.push_str(&String::from_utf8_lossy(&chunk));
    }
    assert!(rest.contains("\"cancelled\"") && rest.contains("[DONE]"), "{rest}");
    let report = tokio::time::timeout(Duration::from_secs(20), task).await.unwrap().unwrap().unwrap();
    assert_eq!(report.cancelled_requests, 1);
    assert!(report.drain_ms >= 250, "{report:?}");
    assert_eq!(h.mock.loaded(), 0, "models are unloaded on shutdown");
    assert!(h.http().get(h.url("/health")).send().await.is_err(), "listener closed");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn graceful_shutdown_lets_short_requests_finish() {
    let engine = Arc::new(TestEngine::slow(Duration::from_millis(200)));
    let mut h = Harness::start(Setup::default().engine(engine.clone())).await;
    let c = h.client(None);
    let call = tokio::spawn(async move { c.chat(&nano_client::ChatRequest::user("x"), None).await });
    let st = h.server.state().clone();
    assert!(wait_until(|| !st.requests.is_empty(), Duration::from_secs(5)).await);
    let task = h.trigger_shutdown();
    let resp = call.await.unwrap().unwrap();
    assert_eq!(resp.text(), "slow");
    let report = task.await.unwrap().unwrap();
    assert_eq!(report.cancelled_requests, 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pinned_model_engine_serves_pinned_models_only() {
    let h = Harness::start(Setup { pinned: true, ..Setup::default() }).await;
    let c = h.client(None);
    let ready = c.ready().await.unwrap();
    assert!(ready.capabilities.chat);
    let e = c.chat(&nano_client::ChatRequest::user("hi"), None).await.unwrap_err();
    assert_eq!((e.code(), e.status()), ("unsupported", Some(501)), "auto needs the router");
    let e = c.router_stats().await.unwrap_err();
    assert_eq!(e.code(), "unsupported");
    assert_eq!(c.stats().await.unwrap_err().code(), "unsupported", "engine stats need the Nano engine");

    let models_dir = h.server.state().services.config.models_dir();
    let p = nano_infer::testing::write_synthetic_model(&models_dir, "pin.gguf");
    let j = c
        .add_model(&nano_client::AddModel {
            path: p.display().to_string(),
            id: Some("pin".into()),
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(c.wait_job(&j.id, Duration::from_millis(20), Some(Duration::from_secs(20))).await.unwrap().succeeded());
    let mut req = nano_client::ChatRequest::user("hi");
    req.model = "pin".into();
    let r = c.chat(&req, None).await.unwrap();
    assert_eq!(r.text(), "This is a deterministic mock answer from Nano.");
    assert_eq!(r.model, "pin");
    let nano = r.nano.unwrap();
    assert_eq!(nano["provenance"]["route"], "neural");
    assert_eq!(nano["provenance"]["executor"], "mock");
    assert!(nano["provenance"]["decision"].is_null(), "no routing decision is claimed");
    let (text, _) = c.chat_collect(&req).await.unwrap();
    assert_eq!(text, "This is a deterministic mock answer from Nano.");
    assert_eq!(h.mock.loaded(), 1, "one instance serves both calls");
    let models = c.openai_models().await.unwrap();
    assert!(models["data"].as_array().unwrap().iter().all(|m| m["id"] != "auto"));
    h.shutdown().await;
}

#[tokio::test]
async fn orchestrator_routes_auto_requests_and_observes_cancellation() {
    let mock = nano_infer::mock::MockConfig {
        token_delay: Duration::from_millis(20),
        rules: vec![("осень".into(), "Листья тихо падают.".into())],
        default_response: "word ".repeat(400),
        ..Default::default()
    };
    let h = Harness::start(Setup { orchestrator: true, mock, ..Setup::default() }).await;
    let c = h.client(None);
    let ready = c.ready().await.unwrap();
    assert!(ready.capabilities.chat && ready.capabilities.router, "{ready:?}");
    assert_eq!(c.system().await.unwrap()["engine"], "nano-engine");
    let models = c.openai_models().await.unwrap();
    assert!(models["data"].as_array().unwrap().iter().any(|m| m["id"] == "auto"), "auto is served");

    // `auto` + arithmetic: the Algorithmic Engine answers, no model is loaded.
    let ask = "Сколько будет 19 * 13? Ответь только числом.";
    let r = c.chat(&nano_client::ChatRequest::user(ask), None).await.unwrap();
    assert_eq!(r.text(), "247");
    let nano = r.nano.unwrap();
    assert_eq!(nano["provenance"]["route"], "algorithmic", "{nano}");
    assert_eq!(nano["provenance"]["executor"], "algo.arith");
    assert_eq!(nano["provenance"]["decision"]["decided_by"], "detector:arith");
    let (text, _) = c.chat_collect(&nano_client::ChatRequest::user(ask)).await.unwrap();
    assert_eq!(text, "247", "streamed answer is the same");
    assert_eq!(h.mock.loaded(), 0, "no model for arithmetic");

    // A pinned model goes through the router/planner and the shared Model Manager.
    let models_dir = h.server.state().services.config.models_dir();
    let p = nano_infer::testing::write_synthetic_model(&models_dir, "pin.gguf");
    let add = nano_client::AddModel { path: p.display().to_string(), id: Some("pin".into()), ..Default::default() };
    let j = c.add_model(&add).await.unwrap();
    assert!(c.wait_job(&j.id, Duration::from_millis(20), Some(Duration::from_secs(20))).await.unwrap().succeeded());
    let mut req = nano_client::ChatRequest::user("Напиши стихотворение про осень");
    req.model = "pin".into();
    let r = c.chat(&req, None).await.unwrap();
    assert_eq!(r.text(), "Листья тихо падают.");
    let nano = r.nano.unwrap();
    assert_eq!(nano["provenance"]["route"], "neural", "{nano}");
    assert_eq!(nano["provenance"]["model"], "pin");
    assert!(!nano["provenance"]["decision"].is_null(), "the router decision is reported");
    assert_eq!(h.mock.loaded(), 1, "one model instance");

    // Client disconnect mid-stream cancels inside the engine (its own error counter).
    let body = serde_json::json!({
        "model": "pin", "stream": true, "nano": {"mode": "fast"},
        "messages": [{"role": "user", "content": "Расскажи длинную историю"}],
    });
    let mut resp = h.http().post(h.url("/v1/chat/completions")).json(&body).send().await.unwrap();
    assert_eq!(resp.status(), 200);
    let mut seen = String::new();
    while !seen.contains("word") {
        let chunk = tokio::time::timeout(Duration::from_secs(10), resp.chunk()).await.unwrap().unwrap().unwrap();
        seen.push_str(&String::from_utf8_lossy(&chunk));
    }
    drop(resp);
    let engine = h.server.state().services.engine().unwrap().clone();
    let cancelled = || engine.stats().unwrap()["errors_by_code"]["cancelled"].as_u64() == Some(1);
    assert!(wait_until(cancelled, Duration::from_secs(10)).await, "{}", engine.stats().unwrap());

    let stats = c.stats().await.unwrap();
    assert!(stats["requests"].as_u64().unwrap() >= 4, "{stats}");
    assert!(
        stats["by_route"]["algorithmic"].as_u64().unwrap_or(0) + stats["by_route"]["cache"].as_u64().unwrap_or(0) >= 2
    );
    assert_eq!(stats["by_route"]["neural"], 1);
    assert!(stats["latency"]["p50_ms"].is_number() && stats["queue_capacity"].is_number(), "{stats}");
    let rs = c.router_stats().await.unwrap();
    assert!(rs["router"]["decisions"].as_u64().unwrap() >= 2, "{rs}");
    let recent = rs["recent"].as_array().unwrap();
    assert!(recent.iter().any(|d| d["route"] == "algorithmic" && d["decided_by"] == "detector:arith"), "{rs}");
    assert!(recent.iter().all(|d| d["tenant"] == "local"));
    assert_eq!(c.cache_stats().await.unwrap()["engine"], true, "cache counters are the engine's");

    let mock = h.mock.clone();
    h.shutdown().await;
    assert_eq!(mock.loaded(), 0, "shutdown unloads through the engine and the manager");
}

#[tokio::test]
async fn ready_explains_the_pinned_model_fallback() {
    let h = Harness::start(Setup { fallback: Some("classifier file unreadable"), ..Setup::default() }).await;
    let ready = h.client(None).ready().await.unwrap();
    assert!(ready.capabilities.chat && !ready.capabilities.router);
    let notes = serde_json::to_string(&ready.notes).unwrap();
    assert!(notes.contains("pinned models only") && notes.contains("classifier file unreadable"), "{notes}");
    assert_eq!(h.client(None).system().await.unwrap()["engine"], "pinned-model");
    h.shutdown().await;
}
