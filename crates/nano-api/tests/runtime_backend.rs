//! A safetensors model on the Jafari runtime through the daemon API, the way a user runs a
//! model right after download (ТЗ-3 §30 step 6): register → compatibility → load → chat
//! (OpenAI JSON and SSE, pinned model through the Nano engine) → completion → unload.
//! The model is a tiny random-weight Llama written by the test; nothing leaves loopback.

mod common;

use common::{Harness, Setup, sse_payloads};
use serde_json::{Value, json};
use std::time::Duration;

async fn json_of(resp: reqwest::Response) -> (u16, Value) {
    let s = resp.status().as_u16();
    (s, resp.json().await.unwrap_or(Value::Null))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn safetensors_model_loads_chats_streams_and_unloads() {
    let h = Harness::start(Setup { orchestrator: true, ..Setup::default() }).await;
    let c = h.client(None);
    let models_dir = h.server.state().services.config.models_dir();
    let dir = nano_infer::testing::tiny_runtime_model(
        &models_dir.join("TinyChat"),
        nano_infer::testing::TinyFamily::Llama,
        17,
    );

    let add =
        nano_client::AddModel { path: dir.display().to_string(), id: Some("tiny-chat".into()), ..Default::default() };
    let j = c.add_model(&add).await.unwrap();
    let j = c.wait_job(&j.id, Duration::from_millis(20), Some(Duration::from_secs(30))).await.unwrap();
    assert!(j.succeeded(), "{j:?}");

    let detail = c.model("tiny-chat").await.unwrap();
    assert_eq!(detail["record"]["spec"]["format"], "safetensors");
    assert_eq!(detail["record"]["spec"]["capabilities"], json!(["chat", "completion", "streaming", "tokenize"]));
    let compat = &detail["compatibility"];
    assert_eq!(compat["compatible"], true, "{compat}");
    assert_eq!(compat["backend"], "jafari-runtime");
    assert!(compat["runtime"].as_str().unwrap().starts_with("Jafari Neural Runtime"), "{compat}");
    assert!(compat["footprint"]["weights_bytes"].as_u64().unwrap() > 0);

    let load = c.load_model("tiny-chat").await.unwrap();
    let load = c.wait_job(&load.id, Duration::from_millis(20), Some(Duration::from_secs(30))).await.unwrap();
    assert!(load.succeeded(), "{load:?}");
    let list = c.models().await.unwrap();
    let entry = list["models"].as_array().unwrap().iter().find(|m| m["record"]["spec"]["id"] == "tiny-chat").unwrap();
    assert_eq!(entry["state"]["state"], "loaded", "{entry}");
    assert_eq!(entry["loaded"]["backend"], "jafari-runtime", "{entry}");
    assert_eq!(h.mock.loaded(), 0, "the GGUF backend is not involved");

    // OpenAI chat, non-streaming: a pinned model goes through the engine to the runtime.
    let body = json!({
        "model": "tiny-chat", "max_tokens": 12, "temperature": 0,
        "messages": [{"role": "user", "content": "Hello!"}],
    });
    let (s, r) = json_of(h.http().post(h.url("/v1/chat/completions")).json(&body).send().await.unwrap()).await;
    assert_eq!(s, 200, "{r}");
    assert_eq!(r["model"], "tiny-chat");
    let text = r["choices"][0]["message"]["content"].as_str().unwrap().to_string();
    assert!(!text.is_empty(), "{r}");
    assert_eq!(r["nano"]["provenance"]["route"], "neural", "{r}");
    assert_eq!(r["nano"]["provenance"]["model"], "tiny-chat", "{r}");
    assert!(r["usage"]["completion_tokens"].as_u64().unwrap() <= 12, "{r}");

    // The same request streamed: SSE chunks concatenate to the same answer.
    let mut sbody = body.clone();
    sbody["stream"] = json!(true);
    let resp = h.http().post(h.url("/v1/chat/completions")).json(&sbody).send().await.unwrap();
    assert_eq!(resp.status(), 200);
    assert!(resp.headers()["content-type"].to_str().unwrap().starts_with("text/event-stream"));
    let payloads = sse_payloads(resp).await;
    assert_eq!(payloads.last().map(String::as_str), Some("[DONE]"), "{payloads:?}");
    let mut streamed = String::new();
    let mut chunks = 0;
    for p in &payloads[..payloads.len() - 1] {
        let v: Value = serde_json::from_str(p).unwrap();
        if let Some(d) = v["choices"][0]["delta"]["content"].as_str() {
            streamed.push_str(d);
            chunks += 1;
        }
    }
    assert!(chunks >= 2, "{payloads:?}");
    assert_eq!(streamed, text, "stream = non-stream answer (the engine's chat sampling is seeded)");

    // Raw completion on the same instance.
    let body = json!({ "model": "tiny-chat", "prompt": "Once upon a time", "max_tokens": 6, "temperature": 0 });
    let (s, r) = json_of(h.http().post(h.url("/v1/completions")).json(&body).send().await.unwrap()).await;
    assert_eq!(s, 200, "{r}");
    assert!(!r["choices"][0]["text"].as_str().unwrap().is_empty(), "{r}");

    // The Rust client and /v1/models see it as a chat model.
    let models = c.openai_models().await.unwrap();
    let m = models["data"].as_array().unwrap().iter().find(|m| m["id"] == "tiny-chat").unwrap().clone();
    assert!(m["nano"]["capabilities"].as_array().unwrap().contains(&json!("chat")), "{m}");

    c.unload_model("tiny-chat").await.unwrap();
    let detail = c.model("tiny-chat").await.unwrap();
    assert_eq!(detail["state"]["state"], "ready", "{detail}");
    h.shutdown().await;
}

/// A base model (no chat template, like SmolLM2-135M) answers `/v1/completions` through the
/// engine: the runtime gets the raw prompt instead of chat messages it cannot render.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn base_model_without_chat_template_completes_through_the_engine() {
    let h = Harness::start(Setup { orchestrator: true, ..Setup::default() }).await;
    let c = h.client(None);
    let models_dir = h.server.state().services.config.models_dir();
    let dir = nano_infer::testing::tiny_runtime_model(
        &models_dir.join("TinyBase"),
        nano_infer::testing::TinyFamily::Llama,
        9,
    );
    let tc = dir.join("tokenizer_config.json");
    let mut cfg: Value = serde_json::from_slice(&std::fs::read(&tc).unwrap()).unwrap();
    cfg.as_object_mut().unwrap().remove("chat_template");
    std::fs::write(&tc, serde_json::to_vec(&cfg).unwrap()).unwrap();
    let add =
        nano_client::AddModel { path: dir.display().to_string(), id: Some("tiny-base".into()), ..Default::default() };
    let j = c.add_model(&add).await.unwrap();
    assert!(c.wait_job(&j.id, Duration::from_millis(20), Some(Duration::from_secs(30))).await.unwrap().succeeded());
    let detail = c.model("tiny-base").await.unwrap();
    assert_eq!(detail["record"]["spec"]["capabilities"], json!(["completion", "streaming", "tokenize"]), "{detail}");

    let body = json!({ "model": "tiny-base", "prompt": "Once upon a time", "max_tokens": 6, "temperature": 0 });
    let (s, r) = json_of(h.http().post(h.url("/v1/completions")).json(&body).send().await.unwrap()).await;
    assert_eq!(s, 200, "{r}");
    assert!(!r["choices"][0]["text"].as_str().unwrap().is_empty(), "{r}");
    assert_eq!(r["nano"]["provenance"]["model"], "tiny-base", "{r}");
    h.shutdown().await;
}
