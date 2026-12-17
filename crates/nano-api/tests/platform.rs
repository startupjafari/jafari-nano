//! Platform endpoints end to end (ТЗ-3 wave B): hub → plan → download → automatic
//! registration, license confirmation, server-path policy, restart recovery, fusion merge,
//! JNG conversion / inspection / verification. Everything runs against a local fixture
//! "Hugging Face" on 127.0.0.1:0 and tiny synthetic models — no internet.

mod common;

use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use common::{Harness, Setup};
use nano_tensor::{DType, SafetensorsWriter};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

const APACHE: &str = "\n                                 Apache License\n                           Version 2.0, January 2004\n                        http://www.apache.org/licenses/\n\n   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION\n\n   1. Definitions.\n\n      \"License\" shall mean the terms and conditions for use, reproduction,\n      and distribution as defined by Sections 1 through 9 of this document.\n\n   2. Grant of Copyright License. Subject to the terms and conditions of\n      this License, each Contributor hereby grants to You a perpetual,\n      worldwide, non-exclusive, no-charge, royalty-free, irrevocable\n      copyright license to reproduce, prepare Derivative Works of,\n\n   3. Grant of Patent License.\n\n   4. Redistribution. You may reproduce and distribute copies of the\n";

// ------------------------------------------------------------------ tiny models

fn config_json() -> Value {
    json!({
        "architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_size": 4,
        "intermediate_size": 6, "num_hidden_layers": 1, "num_attention_heads": 2,
        "num_key_value_heads": 1, "vocab_size": 8, "tie_word_embeddings": true,
        "max_position_embeddings": 64, "torch_dtype": "float32", "bos_token_id": 0, "eos_token_id": 0
    })
}

const TOKENIZER: &str = r#"{"version":"1.0","added_tokens":[{"id":0,"content":"<s>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],
"model":{"type":"BPE","vocab":{"<s>":0,"a":1,"b":2,"c":3,"d":4,"ab":5,"cd":6,"abcd":7},"merges":["a b","c d","ab cd"]}}"#;

fn layout() -> Vec<(String, Vec<u64>)> {
    let p = "model.layers.0";
    vec![
        ("model.embed_tokens.weight".into(), vec![8, 4]),
        (format!("{p}.input_layernorm.weight"), vec![4]),
        (format!("{p}.self_attn.q_proj.weight"), vec![4, 4]),
        (format!("{p}.self_attn.k_proj.weight"), vec![2, 4]),
        (format!("{p}.self_attn.v_proj.weight"), vec![2, 4]),
        (format!("{p}.self_attn.o_proj.weight"), vec![4, 4]),
        (format!("{p}.post_attention_layernorm.weight"), vec![4]),
        (format!("{p}.mlp.gate_proj.weight"), vec![6, 4]),
        (format!("{p}.mlp.up_proj.weight"), vec![6, 4]),
        (format!("{p}.mlp.down_proj.weight"), vec![4, 6]),
        ("model.norm.weight".into(), vec![4]),
    ]
}

/// A tiny Llama-shaped model directory; `extra_rows` adds a large tensor (slow downloads).
fn write_model(dir: &Path, seed: u32, license: Option<&str>, extra_rows: u64) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&config_json()).unwrap()).unwrap();
    std::fs::write(dir.join("tokenizer.json"), TOKENIZER).unwrap();
    if let Some(l) = license {
        std::fs::write(dir.join("LICENSE"), l).unwrap();
    }
    let mut tensors = layout();
    if extra_rows > 0 {
        tensors.push(("lm_extra.weight".into(), vec![extra_rows, 512]));
    }
    let decl: Vec<(String, DType, Vec<u64>)> =
        tensors.iter().map(|(n, s)| (n.clone(), DType::F32, s.clone())).collect();
    let mut w = SafetensorsWriter::create(&dir.join("model.safetensors"), &decl, &BTreeMap::new()).unwrap();
    for (i, (n, s)) in tensors.iter().enumerate() {
        let len = s.iter().product::<u64>() as usize;
        let v: Vec<f32> = if n.contains("norm") {
            vec![1.0; len]
        } else {
            (0..len).map(|j| ((j as f32 + 1.0) * 0.37 + seed as f32 * 1.3 + i as f32).sin() * 0.5).collect()
        };
        w.write_f32(n, &v).unwrap();
    }
    w.finish().unwrap();
}

fn dir_files(dir: &Path) -> Vec<(String, Vec<u8>)> {
    let mut v: Vec<(String, Vec<u8>)> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap())
        .map(|e| (e.file_name().to_string_lossy().into_owned(), std::fs::read(e.path()).unwrap()))
        .collect();
    v.sort();
    v
}

// ------------------------------------------------------------------ fixture hub

struct Repo {
    sha: String,
    license: Option<String>,
    files: Vec<(String, Vec<u8>)>,
}

#[derive(Clone)]
struct Fixture {
    repos: Arc<HashMap<String, Repo>>,
    /// Delay per 64 KiB chunk of files larger than 256 KiB.
    delay: Duration,
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn details_json(id: &str, r: &Repo) -> Value {
    let siblings: Vec<Value> = r
        .files
        .iter()
        .map(|(n, b)| json!({ "rfilename": n, "size": b.len(), "lfs": { "sha256": hex(&Sha256::digest(b)), "size": b.len() } }))
        .collect();
    let mut tags = vec!["safetensors".to_string(), "llama".into(), "text-generation".into()];
    let mut v = json!({
        "id": id, "modelId": id, "author": id.split('/').next(), "sha": r.sha, "private": false, "gated": false,
        "pipeline_tag": "text-generation", "downloads": 10, "likes": 1,
        "config": { "architectures": ["LlamaForCausalLM"], "model_type": "llama" },
        "siblings": siblings,
    });
    if let Some(l) = &r.license {
        tags.push(format!("license:{l}"));
        v["cardData"] = json!({ "license": l });
    }
    v["tags"] = json!(tags);
    v
}

async fn fixture_handler(State(f): State<Fixture>, req: Request) -> Response {
    let path = req.uri().path().to_string();
    if path == "/api/models" {
        let items: Vec<Value> = f.repos.iter().map(|(id, r)| details_json(id, r)).collect();
        return axum::Json(Value::Array(items)).into_response();
    }
    if let Some(rest) = path.strip_prefix("/api/models/") {
        let id = rest.split("/revision/").next().unwrap_or_default();
        return match f.repos.get(id) {
            Some(r) => axum::Json(details_json(id, r)).into_response(),
            None => StatusCode::NOT_FOUND.into_response(),
        };
    }
    // /{owner}/{name}/resolve/{rev}/{file}
    let parts: Vec<&str> = path.trim_start_matches('/').splitn(5, '/').collect();
    if parts.len() == 5 && parts[2] == "resolve" {
        let id = format!("{}/{}", parts[0], parts[1]);
        let Some(r) = f.repos.get(&id) else { return StatusCode::NOT_FOUND.into_response() };
        let Some((_, bytes)) = r.files.iter().find(|(n, _)| n == parts[4]) else {
            return StatusCode::NOT_FOUND.into_response();
        };
        let start = req
            .headers()
            .get(header::RANGE)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.strip_prefix("bytes="))
            .and_then(|v| v.split('-').next())
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|s| *s < bytes.len());
        let len = bytes.len();
        let body = bytes[start.unwrap_or(0)..].to_vec();
        let n = body.len();
        let slow = len > 256 * 1024 && !f.delay.is_zero();
        let delay = f.delay;
        let stream = futures_util::stream::unfold((body, 0usize), move |(body, at)| async move {
            if at >= body.len() {
                return None;
            }
            if slow {
                tokio::time::sleep(delay).await;
            }
            let end = (at + 64 * 1024).min(body.len());
            let chunk = axum::body::Bytes::copy_from_slice(&body[at..end]);
            Some((Ok::<_, std::io::Error>(chunk), (body, end)))
        });
        let mut resp = Response::new(Body::from_stream(stream));
        let h = resp.headers_mut();
        h.insert(header::ACCEPT_RANGES, "bytes".parse().unwrap());
        h.insert(header::CONTENT_LENGTH, n.to_string().parse().unwrap());
        h.insert(header::ETAG, format!("\"{}\"", hex(&Sha256::digest(bytes))).parse().unwrap());
        if let Some(s) = start {
            *resp.status_mut() = StatusCode::PARTIAL_CONTENT;
            resp.headers_mut().insert(header::CONTENT_RANGE, format!("bytes {s}-{}/{len}", len - 1).parse().unwrap());
        }
        return resp;
    }
    StatusCode::NOT_FOUND.into_response()
}

async fn start_fixture(repos: HashMap<String, Repo>, delay: Duration) -> String {
    let app = axum::Router::new().fallback(fixture_handler).with_state(Fixture { repos: Arc::new(repos), delay });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    format!("http://{addr}")
}

fn repo(src: &Path, license: Option<&str>) -> Repo {
    Repo {
        sha: "0123456789abcdef0123456789abcdef01234567".into(),
        license: license.map(str::to_string),
        files: dir_files(src),
    }
}

fn hub_setup(hub_url: String, shared: Option<PathBuf>) -> Setup {
    Setup::default().config(move |cfg| {
        cfg.hub.huggingface_url = hub_url;
        cfg.hub.huggingface_token_env = None;
        cfg.hub.modelscope_token_env = None;
        cfg.hub.github_token_env = None;
        if let Some(d) = shared {
            cfg.engine.data_dir = Some(d.clone());
            cfg.inference.models_dir = Some(d.join("models"));
        }
    })
}

// ------------------------------------------------------------------ helpers

async fn get(h: &Harness, path: &str) -> (StatusCode, Value) {
    let r = h.http().get(h.url(path)).send().await.unwrap();
    let s = r.status();
    (s, r.json().await.unwrap_or(Value::Null))
}

async fn post(h: &Harness, path: &str, body: Value) -> (StatusCode, Value) {
    let r = h.http().post(h.url(path)).json(&body).send().await.unwrap();
    let s = r.status();
    (s, r.json().await.unwrap_or(Value::Null))
}

async fn wait_job(h: &Harness, id: &str) -> Value {
    let start = std::time::Instant::now();
    loop {
        let (_, j) = get(h, &format!("/api/v1/jobs/{id}")).await;
        let st = j["state"].as_str().unwrap_or("").to_string();
        if matches!(st.as_str(), "succeeded" | "failed" | "cancelled") {
            return j;
        }
        assert!(start.elapsed() < Duration::from_secs(120), "job {id} did not finish: {j}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

async fn wait_registered(h: &Harness, download: &str) -> Value {
    let start = std::time::Instant::now();
    loop {
        let (_, d) = get(h, &format!("/api/v1/downloads/{download}")).await;
        if d["registration"]["status"].is_string() || d["state"] == "failed" {
            return d;
        }
        assert!(start.elapsed() < Duration::from_secs(120), "download did not finish: {d}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

async fn register_local(h: &Harness, dir: &Path, id: &str) -> Value {
    let (s, job) = post(h, "/api/v1/models", json!({ "path": dir, "id": id })).await;
    assert_eq!(s, StatusCode::ACCEPTED, "{job}");
    let j = wait_job(h, job["id"].as_str().unwrap()).await;
    assert_eq!(j["state"], "succeeded", "{j}");
    j["result"].clone()
}

// ------------------------------------------------------------------ tests

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn search_plan_download_and_auto_register() {
    let src = tempfile::tempdir().unwrap();
    write_model(src.path(), 1, Some(APACHE), 0);
    let mut repos = HashMap::new();
    repos.insert("test/Tiny-Llama".to_string(), repo(src.path(), Some("apache-2.0")));
    let hub = start_fixture(repos, Duration::ZERO).await;
    let h = Harness::start(hub_setup(hub, None)).await;

    let (s, srcs) = get(&h, "/api/v1/hub/sources").await;
    assert_eq!(s, StatusCode::OK);
    assert!(srcs["sources"].as_array().unwrap().iter().all(|x| x["token_configured"] == false));

    let (s, page) = get(&h, "/api/v1/hub/search?source=huggingface&q=tiny").await;
    assert_eq!(s, StatusCode::OK, "{page}");
    assert_eq!(page["items"][0]["id"], "test/Tiny-Llama");

    let (s, m) = get(&h, "/api/v1/hub/models/huggingface/test%2FTiny-Llama").await;
    assert_eq!(s, StatusCode::OK, "{m}");
    assert_eq!(m["license"]["name"], "Apache-2.0");
    assert_eq!(m["license"]["local_use"]["verdict"], "allowed");

    let total: u64 = dir_files(src.path()).iter().map(|(_, b)| b.len() as u64).sum();
    let (s, plan) = post(&h, "/api/v1/hub/plan", json!({ "source": "huggingface", "id": "test/Tiny-Llama" })).await;
    assert_eq!(s, StatusCode::OK, "{plan}");
    assert_eq!(plan["plan"]["total_bytes"], total);
    assert_eq!(plan["enough_space"], true);

    let (s, d) = post(&h, "/api/v1/downloads", json!({ "source": "huggingface", "id": "test/Tiny-Llama" })).await;
    assert_eq!(s, StatusCode::ACCEPTED, "{d}");
    assert_eq!(d["model_id"], "tiny-llama");
    let d = wait_registered(&h, d["id"].as_str().unwrap()).await;
    assert_eq!(d["state"], "completed", "{d}");
    assert_eq!(d["registration"], json!({ "status": "registered", "model_id": "tiny-llama" }));

    // Registered with format, license and provenance; runnable right away on the Jafari
    // runtime (ТЗ-3 §30 step 6) — completion only: the fixture has no chat template.
    let (s, m) = get(&h, "/api/v1/models/tiny-llama").await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(m["record"]["spec"]["format"], "safetensors");
    assert_eq!(m["record"]["install"], "downloaded");
    assert_eq!(m["record"]["spec"]["license"]["spdx"], "Apache-2.0");
    assert_eq!(m["record"]["spec"]["capabilities"], json!(["completion", "streaming", "tokenize"]));
    assert_eq!(m["compatibility"]["backend"], "jafari-runtime", "{m}");
    assert_eq!(m["compatibility"]["compatible"], true, "{m}");
    assert!(m["compatibility"]["warnings"][0].as_str().unwrap().contains("no chat template"), "{m}");
    let (_, p) = get(&h, "/api/v1/models/tiny-llama/provenance").await;
    assert_eq!(p["provenance"]["source"], json!({ "kind": "hub", "hub": "huggingface" }));
    assert_eq!(p["provenance"]["repo"], "test/Tiny-Llama");
    assert_eq!(p["provenance"]["license"]["text"], APACHE, "original license text kept");
    assert_eq!(p["provenance"]["files"].as_array().unwrap().len(), 4);
    let (_, files) = get(&h, "/api/v1/models/tiny-llama/files").await;
    assert_eq!(files["total_bytes"], total);
    let (s, job) = post(&h, "/api/v1/models/tiny-llama/load", json!({})).await;
    assert_eq!(s, StatusCode::ACCEPTED, "{job}");
    let j = wait_job(&h, job["id"].as_str().unwrap()).await;
    assert_eq!(j["state"], "succeeded", "{j}");
    let (s, done) = post(&h, "/api/v1/models/tiny-llama/unload", json!({})).await;
    assert_eq!(s, StatusCode::OK, "{done}");

    // A second download of the same id is refused; the list shows the finished one.
    let (s, e) = post(&h, "/api/v1/downloads", json!({ "source": "huggingface", "id": "test/Tiny-Llama" })).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{e}");
    let (_, list) = get(&h, "/api/v1/downloads").await;
    assert_eq!(list["downloads"].as_array().unwrap().len(), 1);
    assert_eq!(list["settings"]["max_concurrent_files"], 3);
    let (s, set) =
        post(&h, "/api/v1/downloads/settings", json!({ "rate_limit_bps": 1048576, "max_concurrent_files": 2 })).await;
    assert_eq!(s, StatusCode::OK, "{set}");
    assert_eq!(set, json!({ "max_concurrent_files": 2, "max_files_per_download": 2, "rate_limit_bps": 1048576 }));
    h.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unknown_license_needs_confirmation_and_paths_stay_inside() {
    let src = tempfile::tempdir().unwrap();
    write_model(src.path(), 2, None, 0);
    let mut repos = HashMap::new();
    repos.insert("test/mystery".to_string(), repo(src.path(), None));
    let hub = start_fixture(repos, Duration::ZERO).await;
    let h = Harness::start(hub_setup(hub, None)).await;

    let body = json!({ "source": "huggingface", "id": "test/mystery", "name": "mystery" });
    let (s, e) = post(&h, "/api/v1/downloads", body.clone()).await;
    assert_eq!(s, StatusCode::CONFLICT, "{e}");
    assert_eq!(e["error"]["code"], "license_confirmation_required");
    assert_eq!(e["license"]["verdict"]["verdict"], "requires_confirmation");
    assert!(e["error"]["request_id"].is_string());
    let (_, list) = get(&h, "/api/v1/downloads").await;
    assert!(list["downloads"].as_array().unwrap().is_empty(), "nothing enqueued before the confirmation");

    // Server paths outside the models dir / allowed dirs are refused.
    let outside = tempfile::tempdir().unwrap();
    let mut b2 = body.clone();
    b2["accept_license"] = json!(true);
    b2["destination"] = json!(outside.path());
    let (s, e) = post(&h, "/api/v1/downloads", b2).await;
    assert_eq!(s, StatusCode::FORBIDDEN, "{e}");
    assert_eq!(e["error"]["code"], "permission_denied");
    let (s, e) = post(&h, "/api/v1/models", json!({ "path": src.path() })).await;
    let job_or_err = if s == StatusCode::ACCEPTED {
        wait_job(&h, e["id"].as_str().unwrap()).await["error"].clone()
    } else {
        e["error"].clone()
    };
    assert_eq!(job_or_err["code"], "permission_denied", "{job_or_err}");

    let mut b3 = body.clone();
    b3["accept_license"] = json!(true);
    let (s, d) = post(&h, "/api/v1/downloads", b3).await;
    assert_eq!(s, StatusCode::ACCEPTED, "{d}");
    let d = wait_registered(&h, d["id"].as_str().unwrap()).await;
    assert_eq!(d["registration"]["status"], "registered", "{d}");
    let (_, acc) = get(&h, "/api/v1/license/acceptances").await;
    let acc = acc["acceptances"].as_array().unwrap().clone();
    assert!(acc.len() >= 2, "hub key + registered model key: {acc:?}");
    // The accepted model loads past the license gate (then stops at the runtime).
    let (_, m) = get(&h, "/api/v1/models/mystery").await;
    assert_eq!(m["record"]["license_accepted"], true, "{m}");

    let (s, e) = post(&h, "/api/v1/models/mystery/move", json!({ "destination": outside.path() })).await;
    assert_eq!(s, StatusCode::FORBIDDEN, "{e}");
    let (s, e) = post(&h, "/api/v1/models/mystery/export", json!({ "destination": outside.path() })).await;
    assert_eq!(s, StatusCode::FORBIDDEN, "{e}");
    let (s, e) = get(&h, &format!("/api/v1/hardware/report?disk={}", outside.path().display())).await;
    assert_eq!(s, StatusCode::FORBIDDEN, "{e}");

    // Evaluate: unknown license → confirmation for commercial use until accepted.
    let (s, ev) =
        post(&h, "/api/v1/license/evaluate", json!({ "models": ["mystery"], "operation": "commercial_use" })).await;
    assert_eq!(s, StatusCode::OK, "{ev}");
    assert_eq!(ev["needs_confirmation"], true, "{ev}");
    let (s, a) =
        post(&h, "/api/v1/license/accept", json!({ "models": ["mystery"], "operation": "commercial_use" })).await;
    assert_eq!(s, StatusCode::OK, "{a}");
    let (_, ev) =
        post(&h, "/api/v1/license/evaluate", json!({ "models": ["mystery"], "operation": "commercial_use" })).await;
    assert_eq!(ev["needs_confirmation"], false, "{ev}");
    h.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn interrupted_download_resumes_after_restart() {
    let src = tempfile::tempdir().unwrap();
    // ~2 MiB weights served at ~64 KiB / 40 ms.
    write_model(src.path(), 3, Some(APACHE), 1024);
    let mut repos = HashMap::new();
    repos.insert("test/big".to_string(), repo(src.path(), Some("apache-2.0")));
    let hub = start_fixture(repos, Duration::from_millis(40)).await;
    let data = tempfile::tempdir().unwrap();

    let h = Harness::start(hub_setup(hub.clone(), Some(data.path().to_path_buf()))).await;
    let (s, d) = post(&h, "/api/v1/downloads", json!({ "source": "huggingface", "id": "test/big" })).await;
    assert_eq!(s, StatusCode::ACCEPTED, "{d}");
    let id = d["id"].as_str().unwrap().to_string();
    let start = std::time::Instant::now();
    loop {
        let (_, d) = get(&h, &format!("/api/v1/downloads/{id}")).await;
        if d["bytes_done"].as_u64().unwrap_or(0) > 0 && d["state"] == "running" {
            break;
        }
        assert!(start.elapsed() < Duration::from_secs(30), "{d}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    h.shutdown().await;

    // A new daemon on the same data dir continues the download and registers the model.
    let h = Harness::start(hub_setup(hub, Some(data.path().to_path_buf()))).await;
    let d = wait_registered(&h, &id).await;
    assert_eq!(d["state"], "completed", "{d}");
    assert_eq!(d["registration"]["model_id"], "big");
    let (_, m) = get(&h, "/api/v1/models/big").await;
    assert_eq!(m["record"]["spec"]["format"], "safetensors");
    h.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn fusion_merge_and_genome_conversion_are_jobs_with_provenance() {
    let h = Harness::start(Setup::default()).await;
    let models = h.server.state().services.config.models_dir();
    write_model(&models.join("a"), 1, Some(APACHE), 0);
    write_model(&models.join("b"), 2, Some(APACHE), 0);
    write_model(&models.join("c"), 3, None, 0);
    register_local(&h, &models.join("a"), "a").await;
    register_local(&h, &models.join("b"), "b").await;
    register_local(&h, &models.join("c"), "c").await;

    let (s, rep) = post(&h, "/api/v1/fusion/analyze", json!({ "models": ["a", "b"] })).await;
    assert_eq!(s, StatusCode::OK, "{rep}");
    assert_eq!(rep["architecture_equal"], true);
    assert!(rep["compatible_methods"].as_array().unwrap().contains(&json!("linear")), "{rep}");

    // Unknown license in the mix: confirmation first, nothing written.
    let merge = json!({ "models": ["a", "c"], "method": { "method": "linear", "weights": [0.5, 0.5] }, "name": "ac" });
    let (s, e) = post(&h, "/api/v1/fusion/merge", merge).await;
    assert_eq!(s, StatusCode::CONFLICT, "{e}");
    assert!(!models.join("ac").exists());

    let merge = json!({ "models": ["a", "b"], "method": { "method": "linear", "weights": [0.5, 0.5] }, "name": "ab",
                        "display_name": "A+B" });
    let (s, job) = post(&h, "/api/v1/fusion/merge", merge).await;
    assert_eq!(s, StatusCode::ACCEPTED, "{job}");
    let j = wait_job(&h, job["id"].as_str().unwrap()).await;
    assert_eq!(j["state"], "succeeded", "{j}");
    assert_eq!(j["result"]["model"]["spec"]["id"], "ab");
    assert!(models.join("ab").join("NOTICE").is_file());
    let (_, p) = get(&h, "/api/v1/models/ab/provenance").await;
    assert_eq!(p["provenance"]["source"]["kind"], "derived");
    assert_eq!(p["provenance"]["parents"].as_array().unwrap().len(), 2);
    assert_eq!(p["provenance"]["operations"][0]["kind"], "merge");
    assert_eq!(p["license"]["spdx"], "Apache-2.0", "same license on both inputs: {p}");
    // Inputs untouched.
    let (_, a) = get(&h, "/api/v1/models/a").await;
    let verify = h
        .server
        .state()
        .services
        .models
        .registry()
        .verify(&nano_core::ModelId::new("a"), nano_infer::VerifyPolicy::Full);
    assert!(verify.is_ok(), "{a}");

    // safetensors → .jng (4-bit RTN), then inspect / verify / export back.
    let conv = json!({ "model": "a", "codec": { "policy": "rtn", "bits": 4, "group": 4 }, "name": "a-q4" });
    let (s, job) = post(&h, "/api/v1/genome/convert", conv).await;
    assert_eq!(s, StatusCode::ACCEPTED, "{job}");
    let j = wait_job(&h, job["id"].as_str().unwrap()).await;
    assert_eq!(j["state"], "succeeded", "{j}");
    assert_eq!(j["progress"], 1.0);
    assert_eq!(j["result"]["spec"]["format"], "jng");
    let (s, ins) = get(&h, "/api/v1/genome/inspect/a-q4").await;
    assert_eq!(s, StatusCode::OK, "{ins}");
    let codecs: Vec<&str> = ins["codecs"].as_array().unwrap().iter().map(|c| c["codec"].as_str().unwrap()).collect();
    assert!(codecs.contains(&"rtn") && codecs.contains(&"raw"), "{codecs:?}");
    let (_, job) = post(&h, "/api/v1/genome/verify/a-q4", json!({})).await;
    let j = wait_job(&h, job["id"].as_str().unwrap()).await;
    assert_eq!(j["result"]["ok"], true, "{j}");
    let (_, p) = get(&h, "/api/v1/models/a-q4/provenance").await;
    assert_eq!(p["provenance"]["operations"][0]["kind"], "quantize", "{p}");
    let (s, e) = get(&h, "/api/v1/genome/inspect/a").await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "not a .jng: {e}");

    let out = models.join("exports");
    let (s, job) = post(&h, "/api/v1/models/a-q4/export", json!({ "destination": out, "format": "safetensors" })).await;
    assert_eq!(s, StatusCode::ACCEPTED, "{job}");
    let j = wait_job(&h, job["id"].as_str().unwrap()).await;
    assert_eq!(j["state"], "succeeded", "{j}");
    assert!(out.join("a-q4").join("model.safetensors").is_file());
    assert!(out.join("a-q4").join("config.json").is_file());

    // Library ops through the API.
    let (s, r) = post(&h, "/api/v1/models/a/rename", json!({ "display_name": "Model A" })).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    assert_eq!(r["spec"]["display_name"], "Model A");
    let (_, job) = post(&h, "/api/v1/models/a/clone", json!({ "new_id": "a2" })).await;
    let j = wait_job(&h, job["id"].as_str().unwrap()).await;
    assert_eq!(j["result"]["spec"]["sha256"], r["spec"]["sha256"], "{j}");
    let (_, rec) = get(&h, "/api/v1/hardware/recommend?model=a").await;
    assert!(rec["notes"][0].as_str().unwrap().contains("Jafari runtime"), "{rec}");
    h.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn web_ui_is_served_only_when_enabled_and_api_keeps_auth() {
    let web = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(web.path().join("assets")).unwrap();
    std::fs::write(web.path().join("index.html"), "<!doctype html><title>nano</title>").unwrap();
    std::fs::write(web.path().join("assets/app-1a2b.js"), "console.log(1)").unwrap();
    let dir = web.path().to_path_buf();
    let h = Harness::start(Setup::default().config(move |cfg| {
        cfg.api.web_ui = true;
        cfg.api.web_ui_dir = Some(dir);
        cfg.api.require_auth = true;
    }))
    .await;
    let c = h.http();
    let r = c.get(h.url("/")).send().await.unwrap();
    assert_eq!(r.status(), StatusCode::OK);
    assert!(r.headers()["content-type"].to_str().unwrap().starts_with("text/html"));
    let r = c.get(h.url("/assets/app-1a2b.js")).send().await.unwrap();
    assert_eq!(r.status(), StatusCode::OK);
    assert!(r.headers()["content-type"].to_str().unwrap().starts_with("text/javascript"));
    assert!(r.headers()["cache-control"].to_str().unwrap().contains("immutable"));
    // Client-side route → index.html; missing asset → 404; traversal never escapes.
    let r = c.get(h.url("/models/qwen")).send().await.unwrap();
    assert_eq!(r.text().await.unwrap(), "<!doctype html><title>nano</title>");
    assert_eq!(c.get(h.url("/assets/missing.js")).send().await.unwrap().status(), StatusCode::NOT_FOUND);
    // (`%2e%2e` is normalized by the client to `/etc/passwd`: an unknown client route.)
    let r = c.get(h.url("/%2e%2e/%2e%2e/etc/passwd")).send().await.unwrap();
    assert_eq!(r.text().await.unwrap(), "<!doctype html><title>nano</title>");
    // The API is still behind its key; unknown API routes stay JSON 404s.
    assert_eq!(c.get(h.url("/api/v1/models")).send().await.unwrap().status(), StatusCode::UNAUTHORIZED);
    h.shutdown().await;

    let h = Harness::start(Setup::default()).await;
    let r = h.http().get(h.url("/")).send().await.unwrap();
    assert_eq!(r.status(), StatusCode::NOT_FOUND, "web UI off by default");
    let v: Value = r.json().await.unwrap();
    assert_eq!(v["error"]["code"], "not_found");
    h.shutdown().await;
}

/// The `url` source makes the daemon fetch whatever address it is given (SSRF): only an
/// admin may use it; other sources and keys keep working.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn url_source_is_admin_only() {
    // An "internal" service that must not be reachable for a non-admin key.
    let hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let h2 = hits.clone();
    let app = axum::Router::new().fallback(move || {
        let h2 = h2.clone();
        async move {
            h2.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            (StatusCode::INTERNAL_SERVER_ERROR, "internal-secret-body")
        }
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let internal = format!("http://{}/admin/model.gguf", listener.local_addr().unwrap());
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let h = Harness::start(Setup::default().config(|c| c.api.require_auth = true)).await;
    let keys = nano_api::KeyStore::for_config(&h.server.state().services.config);
    let user = keys.create("user", None).unwrap().key;
    let admin = keys.create_with("ops", None, true).unwrap().key;
    let c = h.http();
    let enc: String = internal.bytes().map(|b| format!("%{b:02X}")).collect();

    let r = c.get(h.url(&format!("/api/v1/hub/models/url/{enc}"))).bearer_auth(&user).send().await.unwrap();
    assert_eq!(r.status(), StatusCode::FORBIDDEN);
    let body = r.text().await.unwrap();
    assert!(!body.contains("internal-secret-body"), "{body}");
    let r = c
        .post(h.url("/api/v1/hub/plan"))
        .bearer_auth(&user)
        .json(&json!({ "source": "url", "id": internal }))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::FORBIDDEN);
    assert_eq!(hits.load(std::sync::atomic::Ordering::SeqCst), 0, "no request reached the internal service");

    // An admin may probe a URL (the internal service is hit).
    let r = c.get(h.url(&format!("/api/v1/hub/models/url/{enc}"))).bearer_auth(&admin).send().await.unwrap();
    assert_ne!(r.status(), StatusCode::FORBIDDEN);
    assert!(hits.load(std::sync::atomic::Ordering::SeqCst) > 0);
    h.shutdown().await;
}

/// Accepting an unidentified hub license must not silently accept the license the
/// downloaded LICENSE file turns out to name: acceptances are keyed by license and cover
/// every model under it (here: every Llama 3.1 model).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn accepting_an_unknown_hub_license_does_not_accept_the_downloaded_one() {
    const LLAMA31: &str = "LLAMA 3.1 COMMUNITY LICENSE AGREEMENT\nLlama 3.1 Version Release Date: July 23, 2024\n";
    let src = tempfile::tempdir().unwrap();
    write_model(src.path(), 3, Some(LLAMA31), 0);
    let mut repos = HashMap::new();
    repos.insert("test/untagged".to_string(), repo(src.path(), None));
    let hub = start_fixture(repos, Duration::ZERO).await;
    let h = Harness::start(hub_setup(hub, None)).await;

    let body = json!({ "source": "huggingface", "id": "test/untagged", "name": "untagged", "accept_license": true });
    let (s, d) = post(&h, "/api/v1/downloads", body).await;
    assert_eq!(s, StatusCode::ACCEPTED, "{d}");
    let d = wait_registered(&h, d["id"].as_str().unwrap()).await;
    assert_eq!(d["registration"]["status"], "registered", "{d}");

    let (_, m) = get(&h, "/api/v1/models/untagged").await;
    assert_eq!(m["record"]["license_accepted"], false, "the Llama 3.1 terms were never shown: {m}");
    let (_, p) = get(&h, "/api/v1/models/untagged/provenance").await;
    let key = p["license_key"].as_str().unwrap().to_string();
    let (_, acc) = get(&h, "/api/v1/license/acceptances").await;
    assert!(
        acc["acceptances"].as_array().unwrap().iter().all(|a| a["license_hash"] != key.as_str()),
        "no acceptance recorded for the downloaded license: {acc}"
    );
    h.shutdown().await;
}
