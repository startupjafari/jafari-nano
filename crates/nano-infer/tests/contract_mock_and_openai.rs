//! Backend contract suite against backends that need no real runtime:
//! `MockBackend`, and `OpenAiCompatBackend` talking to a tiny in-process fake
//! OpenAI-compatible SSE server.

use nano_core::config::ProviderConfig;
use nano_core::{InferenceBackend, ModelFormat, ModelId, ModelSource, ModelSpec};
use nano_infer::contract::{ContractCase, run_backend_contract};
use nano_infer::mock::{MockBackend, MockConfig};
use nano_infer::openai::{OpenAiCompatBackend, OpenAiCompatConfig};
use nano_infer::testing::test_limits;
use std::sync::Mutex;
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

/// Bodies of every generation request the fake server received (all tests of this binary).
static BODIES: Mutex<Vec<serde_json::Value>> = Mutex::new(Vec::new());

fn mock_spec() -> ModelSpec {
    ModelSpec {
        id: ModelId::new("mock-model"),
        display_name: "mock".into(),
        format: ModelFormat::Gguf,
        source: ModelSource::Local { path: "/nonexistent/mock.gguf".into() },
        sha256: None,
        size_bytes: Some(1),
        architecture: Some("mock".into()),
        quantization: None,
        parameters: None,
        context_length: Some(4096),
        n_layers: Some(1),
        kv_bytes_per_token: Some(1),
        tier: None,
        capabilities: vec![
            nano_core::Capability::Chat,
            nano_core::Capability::Completion,
            nano_core::Capability::Tokenize,
            nano_core::Capability::Streaming,
        ],
        license: None,
        projector: None,
    }
}

#[tokio::test]
async fn contract_mock_backend() {
    let long: String = (0..600).map(|i| format!("w{i} ")).collect();
    let cfg = MockConfig {
        token_delay: Duration::from_millis(1),
        rules: vec![("1, 2, 3".into(), long), ("Once upon".into(), "a time there was a model.".into())],
        ..MockConfig::default()
    };
    let backend = MockBackend::new(cfg);
    let case = ContractCase::new(mock_spec(), test_limits(2048));
    let report = run_backend_contract(&backend, &case).await;
    for n in &report.notes {
        eprintln!("mock: {n}");
    }
    report.assert_ok();
    assert_eq!(backend.loaded(), 0, "contract unloads what it loads");
}

/// Minimal OpenAI-compatible server: `/v1/models`, streaming `/v1/chat/completions` and
/// `/v1/completions` (one token per 3 ms, honours `max_tokens`), 404 elsewhere.
async fn fake_openai_server() -> (String, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let task = tokio::spawn(async move {
        loop {
            let Ok((sock, _)) = listener.accept().await else { return };
            tokio::spawn(handle(sock));
        }
    });
    (format!("http://{addr}/v1"), task)
}

async fn read_request(sock: &mut TcpStream) -> Option<(String, String, serde_json::Value)> {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    let header_end = loop {
        let n = sock.read(&mut tmp).await.ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break i + 4;
        }
    };
    let head = String::from_utf8_lossy(&buf[..header_end]).to_string();
    let mut lines = head.lines();
    let mut first = lines.next()?.split_whitespace();
    let method = first.next()?.to_string();
    let path = first.next()?.to_string();
    let len: usize = lines
        .filter_map(|l| l.split_once(':'))
        .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
        .and_then(|(_, v)| v.trim().parse().ok())
        .unwrap_or(0);
    while buf.len() < header_end + len {
        let n = sock.read(&mut tmp).await.ok()?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
    }
    let body = serde_json::from_slice(&buf[header_end..]).unwrap_or(serde_json::Value::Null);
    Some((method, path, body))
}

async fn handle(mut sock: TcpStream) {
    let Some((method, path, body)) = read_request(&mut sock).await else { return };
    match (method.as_str(), path.as_str()) {
        ("GET", "/v1/models") => {
            let b = r#"{"object":"list","data":[{"id":"fake-model","object":"model"}]}"#;
            let _ = sock
                .write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}", b.len()).as_bytes())
                .await;
        }
        ("POST", "/v1/chat/completions") | ("POST", "/v1/completions") => {
            BODIES.lock().unwrap().push(body.clone());
            let chat = path.ends_with("chat/completions");
            let max = body["max_tokens"].as_u64().unwrap_or(16) as usize;
            let prompt = if chat {
                body["messages"].as_array().and_then(|m| m.last()).and_then(|m| m["content"].as_str()).unwrap_or("")
            } else {
                body["prompt"].as_str().unwrap_or("")
            }
            .to_string();
            let words: Vec<String> = if prompt.starts_with("Once") {
                "a time there was a model.".split_inclusive(' ').map(str::to_string).collect()
            } else {
                (0..1000).map(|i| format!("t{i} ")).collect()
            };
            if sock
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n")
                .await
                .is_err()
            {
                return;
            }
            let n = words.len().min(max);
            for w in words.iter().take(n) {
                let chunk = if chat {
                    serde_json::json!({"choices":[{"index":0,"delta":{"content":w},"finish_reason":null}]})
                } else {
                    serde_json::json!({"choices":[{"index":0,"text":w,"finish_reason":null}]})
                };
                if sock.write_all(format!("data: {chunk}\n\n").as_bytes()).await.is_err() {
                    return; // client went away
                }
                tokio::time::sleep(Duration::from_millis(3)).await;
            }
            let finish = if words.len() > max { "length" } else { "stop" };
            let last = serde_json::json!({"choices":[{"index":0,"delta":{},"text":"","finish_reason":finish}]});
            let usage = serde_json::json!({"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":n}});
            let _ = sock.write_all(format!("data: {last}\n\ndata: {usage}\n\ndata: [DONE]\n\n").as_bytes()).await;
        }
        _ => {
            let _ = sock.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").await;
        }
    }
    let _ = sock.shutdown().await;
}

fn endpoint_spec(base: &str) -> ModelSpec {
    ModelSpec {
        id: ModelId::new("fake/fake-model"),
        display_name: "fake".into(),
        format: ModelFormat::Remote,
        source: ModelSource::Endpoint { url: base.into(), provider: "fake".into(), remote_model: "fake-model".into() },
        sha256: None,
        size_bytes: None,
        architecture: None,
        quantization: None,
        parameters: None,
        context_length: None,
        n_layers: None,
        kv_bytes_per_token: None,
        tier: None,
        capabilities: vec![
            nano_core::Capability::Chat,
            nano_core::Capability::Completion,
            nano_core::Capability::Streaming,
        ],
        license: None,
        projector: None,
    }
}

#[tokio::test]
async fn contract_openai_compat_against_fake_server() {
    let (base, server) = fake_openai_server().await;
    let provider = ProviderConfig { name: "fake".into(), base_url: base.clone(), api_key_env: None, models: vec![] };
    let backend = OpenAiCompatBackend::new(OpenAiCompatConfig::new(provider, false)).unwrap();
    assert!(!backend.is_remote());
    let probe = backend.probe().await.unwrap();
    assert_eq!(probe.models, vec!["fake-model".to_string()]);
    assert!(!probe.tokenize);
    let case = ContractCase::new(endpoint_spec(&base), test_limits(2048));
    let report = run_backend_contract(&backend, &case).await;
    for n in &report.notes {
        eprintln!("openai-compat: {n}");
    }
    report.assert_ok();

    // A model the server does not list is refused at load.
    let mut missing = endpoint_spec(&base);
    missing.source = ModelSource::Endpoint { url: base.clone(), provider: "fake".into(), remote_model: "nope".into() };
    let e = backend.load(&missing, &test_limits(2048), Default::default()).await.unwrap_err();
    assert!(matches!(e, nano_core::NanoError::NotFound { .. }), "{e}");
    server.abort();
}

/// Chat sampling reaches a local OpenAI-compatible server on the wire: temperature, top_p,
/// top_k (local servers accept it), presence_penalty and seed.
#[tokio::test]
async fn openai_compat_sends_chat_sampling() {
    let (base, server) = fake_openai_server().await;
    let provider = ProviderConfig { name: "fake".into(), base_url: base.clone(), api_key_env: None, models: vec![] };
    let backend = OpenAiCompatBackend::new(OpenAiCompatConfig::new(provider, false)).unwrap();
    let handle = backend.load(&endpoint_spec(&base), &test_limits(2048), Default::default()).await.unwrap();
    let marker = "Once upon a sampling test";
    let req = nano_core::GenRequest {
        messages: vec![nano_core::Message::user(marker)],
        prompt: None,
        params: nano_core::GenParams {
            max_tokens: 8,
            temperature: 0.7,
            top_p: 0.8,
            top_k: 20,
            presence_penalty: 1.0,
            seed: Some(42),
            ..nano_core::GenParams::default()
        },
        json_schema: None,
        cache_prompt: false,
    };
    let out = backend.generate(&handle, req, None, Default::default()).await.unwrap();
    assert!(!out.text.is_empty());
    let body = BODIES
        .lock()
        .unwrap()
        .iter()
        .find(|b| b["messages"][0]["content"] == marker)
        .cloned()
        .expect("the request reached the server");
    assert_eq!(body["model"], "fake-model");
    assert_eq!(body["top_k"], 20, "{body}");
    assert_eq!(body["presence_penalty"], 1.0, "{body}");
    assert_eq!(body["seed"], 42, "{body}");
    assert!((body["temperature"].as_f64().unwrap() - 0.7).abs() < 1e-6, "{body}");
    assert!((body["top_p"].as_f64().unwrap() - 0.8).abs() < 1e-6, "{body}");
    assert!(body.get("cache_prompt").is_none(), "llama-server extensions only go to Nano's own runtime");
    backend.unload(&handle).await.unwrap();
    server.abort();
}
