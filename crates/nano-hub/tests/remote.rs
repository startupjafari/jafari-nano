//! Remote sources against a local fixture server (responses captured from the real APIs,
//! trimmed — see tests/fixtures/README.md). No test touches the internet.

mod common;

use common::{Req, Resp, Server, fixture};
use nano_hub::*;
use std::sync::Arc;

const SMOL: &str = "HuggingFaceTB/SmolLM2-135M";
const SMOL_SHA: &str = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2";

fn hf_router(r: &Req) -> Resp {
    match r.path.as_str() {
        "/api/models" => Resp::json(&fixture("hf_search.json")).header(
            "link",
            "<https://huggingface.co/api/models?search=SmolLM2&cursor=eyJuZXh0IjoxfQ%3D%3D>; rel=\"next\"",
        ),
        "/api/models/HuggingFaceTB/SmolLM2-135M/revision/main" => Resp::json(&fixture("hf_details_smollm2.json")),
        "/api/models/bartowski/SmolLM2-135M-Instruct-GGUF/revision/main" => {
            Resp::json(&fixture("hf_details_gguf.json"))
        }
        "/api/models/meta-llama/Llama-3.2-1B/revision/main" => Resp::json(&fixture("hf_details_gated.json")),
        p if p == format!("/{SMOL}/resolve/{SMOL_SHA}/config.json") => Resp::json(&fixture("hf_config_smollm2.json")),
        p if p == format!("/{SMOL}/resolve/{SMOL_SHA}/README.md") => Resp::text(200, &fixture("hf_readme_smollm2.md")),
        p if p.starts_with("/meta-llama/Llama-3.2-1B/resolve/") => Resp::text(401, "Access to model is restricted"),
        "/api/models/x/ratelimited/revision/main" => Resp::status(429).header("retry-after", "7"),
        "/api/models/x/broken/revision/main" => Resp::json("{\"id\": 5"),
        "/api/models/x/huge/revision/main" => {
            Resp::json(&format!("{{\"id\":\"x/huge\",\"pad\":\"{}\"}}", "a".repeat(10_000)))
        }
        _ => Resp::status(404),
    }
}

async fn hf(server: &Server, token: Option<&str>) -> HuggingFace {
    HuggingFace::new(HuggingFaceConfig { base_url: server.url(), token: token.map(Token::new), ..Default::default() })
        .unwrap()
}

#[tokio::test]
async fn hf_search_maps_results_and_cursor() {
    let s = Server::start(hf_router).await;
    let src = hf(&s, None).await;
    let q = SearchQuery {
        text: Some("SmolLM2-135M".into()),
        author: Some("HuggingFaceTB".into()),
        task: Some("text-generation".into()),
        format: Some(StorageFormat::Safetensors),
        sort: SortBy::Likes,
        limit: 3,
        ..Default::default()
    };
    let page = src.search(&q).await.unwrap();
    assert_eq!(page.items.len(), 3);
    let first = &page.items[0];
    assert_eq!(first.id, SMOL);
    assert_eq!(first.author.as_deref(), Some("HuggingFaceTB"));
    assert_eq!(first.name, "SmolLM2-135M");
    assert_eq!(first.task.as_deref(), Some("text-generation"));
    assert_eq!(first.license.as_deref(), Some("apache-2.0"));
    assert_eq!(first.formats, vec![StorageFormat::Safetensors]);
    assert_eq!(first.gate, None, "HF search does not report the gate");
    assert_eq!(page.next_cursor.as_deref(), Some("eyJuZXh0IjoxfQ=="));

    let req = &s.requests()[0];
    assert_eq!(req.param("search"), ["SmolLM2-135M"]);
    assert_eq!(req.param("author"), ["HuggingFaceTB"]);
    assert_eq!(req.param("pipeline_tag"), ["text-generation"]);
    assert_eq!(req.param("filter"), ["safetensors"]);
    assert_eq!(req.param("sort"), ["likes"]);
    assert_eq!(req.param("direction"), ["-1"]);
    assert_eq!(req.param("limit"), ["3"]);

    // The cursor goes back to *our* base URL.
    src.search(&SearchQuery { cursor: page.next_cursor.clone(), ..q }).await.unwrap();
    assert_eq!(s.requests()[1].param("cursor"), ["eyJuZXh0IjoxfQ=="]);
}

#[tokio::test]
async fn hf_details_card_plan_and_resolve() {
    let s = Server::start(hf_router).await;
    let src = hf(&s, None).await;
    let d = src.details(SMOL, None).await.unwrap();
    assert_eq!(d.sha.as_deref(), Some(SMOL_SHA));
    assert_eq!(d.gate, Gate::Open);
    assert_eq!(d.license.as_deref(), Some("apache-2.0"));
    assert_eq!(d.languages, ["en"]);
    assert_eq!(d.params, ParamCount::new(134_515_008, ParamSource::Reported));
    assert!(d.description.as_deref().unwrap().starts_with("SmolLM2 is a family of compact language models"));
    let st = d.file("model.safetensors").unwrap();
    assert_eq!(st.size, Some(269_060_552));
    assert_eq!(st.sha256.as_deref(), Some("80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1"));
    assert_eq!(d.file("config.json").unwrap().sha256, None, "git blob ids are not sha256");

    let card = ModelCard::from_details(&d);
    assert_eq!(card.architecture.as_deref(), Some("LlamaForCausalLM"));
    assert_eq!(card.model_type.as_deref(), Some("llama"));
    assert_eq!(card.context_length, Some(8192));
    assert_eq!(card.runnable_by, vec![Runner::NanoRuntime]);
    assert!(card.optimizable);
    assert_eq!(card.merge_family.as_deref(), Some("LlamaForCausalLM:h576:l30:v49152"));
    assert_eq!(card.capabilities, vec![Capability::TextGeneration]);
    let v = card.variant("safetensors:BF16").expect("variant");
    // 269060552 bytes (incl. header) × 8 / 134515008 params ≈ 16.0 bits.
    let bpw = v.bits_per_weight.unwrap();
    assert!((16.0..16.01).contains(&bpw), "{bpw}");
    let req = card.requirements("safetensors:BF16", Some(8192)).unwrap();
    // Runs on the Jafari runtime: f32 KV cache.
    assert_eq!(req.kv_cache_bytes, Some(2 * 30 * 3 * 64 * 4 * 8192));
    assert_eq!(req.kv_bytes_per_element, 4);

    let plan = plan_download(&d, &card, &PlanRequest::default()).unwrap();
    let paths: Vec<&str> = plan.files.iter().map(|f| f.path.as_str()).collect();
    assert_eq!(
        paths,
        [
            "config.json",
            "generation_config.json",
            "merges.txt",
            "model.safetensors",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json"
        ]
    );
    assert_eq!(plan.total_bytes, 704 + 111 + 466_391 + 269_060_552 + 831 + 2_104_556 + 3658 + 800_662);
    assert!(!plan.requires_auth);

    let f = src.remote_file(&d, "model.safetensors").unwrap();
    assert_eq!(f.url, format!("{}/{SMOL}/resolve/{SMOL_SHA}/model.safetensors", s.url()));
    assert_eq!((f.size, f.requires_auth, f.auth_host.clone()), (Some(269_060_552), false, None));
    assert!(src.remote_file(&d, "nope.bin").is_err());
}

#[tokio::test]
async fn hf_gguf_repo_variants() {
    let s = Server::start(hf_router).await;
    let d = hf(&s, None).await.details("bartowski/SmolLM2-135M-Instruct-GGUF", None).await.unwrap();
    let card = ModelCard::from_details(&d);
    assert_eq!(card.params, ParamCount::new(134_515_008, ParamSource::Reported));
    assert_eq!(card.context_length, Some(8192));
    assert_eq!(card.base_models, ["HuggingFaceTB/SmolLM2-135M-Instruct"]);
    assert_eq!(card.runnable_by, vec![Runner::LlamaCpp]);
    assert!(!card.optimizable);
    assert!(card.formats == vec![StorageFormat::Gguf]);
    let q4 = card.variant("gguf:Q4_K_M").expect("Q4_K_M");
    assert_eq!(q4.nominal_bits, Some(4.0));
    let bpw = q4.bits_per_weight.unwrap();
    assert!(bpw > 4.0 && bpw < 8.0, "Q4_K_M on a tiny model keeps big tensors at higher precision: {bpw}");
    assert!(card.variant("gguf:IQ3_M").is_some() && card.variant("gguf:F16").is_some());
    let plan = plan_download(
        &d,
        &card,
        &PlanRequest { variant: Some("gguf:Q4_K_M".into()), components: Components::NONE, ..Default::default() },
    )
    .unwrap();
    assert_eq!(plan.files.len(), 1);
    assert_eq!(plan.total_bytes, q4.total_bytes.unwrap());
    assert!(plan.files[0].sha256.is_some());
}

#[tokio::test]
async fn hf_gated_repo_is_reported_not_bypassed() {
    let s = Server::start(hf_router).await;
    let src = hf(&s, Some("hf_SECRET_token_value")).await;
    let d = src.details("meta-llama/Llama-3.2-1B", None).await.unwrap();
    assert_eq!(d.gate, Gate::Manual);
    assert!(d.requires_auth());
    assert_eq!(d.license.as_deref(), Some("llama3.2"));
    // config.json is 401 for us: the minimal API config is kept.
    assert_eq!(d.config.as_ref().and_then(|c| c.architecture.as_deref()), Some("LlamaForCausalLM"));
    assert_eq!(d.params, ParamCount::new(1_235_814_400, ParamSource::Reported));
    let card = ModelCard::from_details(&d);
    assert!(card.requires_auth && card.gate == Gate::Manual);
    let path = d.files.iter().find(|f| f.path.ends_with(".safetensors")).unwrap().path.clone();
    let f = src.remote_file(&d, &path).unwrap();
    assert!(f.requires_auth);
    assert_eq!(f.auth_host.as_deref(), Some(s.url().trim_start_matches("http://")));
    // The token went to our host as a bearer header, and is in no Debug output.
    assert!(s.requests().iter().all(|r| r.auth().as_deref() == Some("Bearer hf_SECRET_token_value")));
    assert!(!format!("{src:?}{d:?}{f:?}").contains("SECRET"));
}

#[tokio::test]
async fn hf_errors_map_to_codes_without_secrets() {
    let s = Server::start(hf_router).await;
    let src = hf(&s, Some("hf_SECRET")).await;
    let e = src.details("x/missing", None).await.unwrap_err();
    assert_eq!(e.code(), "not_found");
    let e = src.details("x/ratelimited", None).await.unwrap_err();
    assert!(matches!(e, nano_core::NanoError::RateLimited { retry_after_ms: 7000 }), "{e}");
    let e = src.details("x/broken", None).await.unwrap_err();
    assert_eq!(e.code(), "integrity_failed");
    let e = src.details("meta-llama/../etc", None).await.unwrap_err();
    assert_eq!(e.code(), "invalid_input");
    let small = HuggingFace::new(HuggingFaceConfig {
        base_url: s.url(),
        http: HttpOptions { max_json_bytes: 1000, ..Default::default() },
        ..Default::default()
    })
    .unwrap();
    assert_eq!(small.details("x/huge", None).await.unwrap_err().code(), "resource_exhausted");
    // Transport error: nothing listens on port 9 of 127.0.0.1 in the test environment.
    let dead = HuggingFace::new(HuggingFaceConfig {
        base_url: "http://127.0.0.1:9".into(),
        token: Some(Token::new("hf_SECRET")),
        ..Default::default()
    })
    .unwrap();
    let e = dead.details("a/b", None).await.unwrap_err();
    assert!(!e.to_string().contains("SECRET"));
}

fn ms_router(r: &Req) -> Resp {
    match (r.method.as_str(), r.path.as_str()) {
        ("GET", "/api/v1/models/Qwen/Qwen2.5-0.5B-Instruct") => Resp::json(&fixture("ms_info.json")),
        ("GET", "/api/v1/models/Qwen/Qwen2.5-0.5B-Instruct/repo/files") => Resp::json(&fixture("ms_files.json")),
        ("GET", "/api/v1/models/Qwen/Qwen2.5-0.5B-Instruct/repo") if r.param("FilePath") == ["config.json"] => {
            Resp::json(
                r#"{"architectures":["Qwen2ForCausalLM"],"model_type":"qwen2","hidden_size":896,"intermediate_size":4864,
                "num_hidden_layers":24,"num_attention_heads":14,"num_key_value_heads":2,"vocab_size":151936,
                "max_position_embeddings":32768,"tie_word_embeddings":true,"torch_dtype":"bfloat16"}"#,
            )
        }
        ("PUT", "/api/v1/dolphin/models") => Resp::json(&fixture("ms_search.json")),
        ("GET", "/api/v1/models/Qwen/error") => {
            Resp::json(r#"{"Code":10010205,"Message":"model not exist","Success":false}"#)
        }
        _ => Resp::status(404),
    }
}

#[tokio::test]
async fn modelscope_details_search_and_files() {
    let s = Server::start(ms_router).await;
    let src = ModelScope::new(ModelScopeConfig { base_url: s.url(), ..Default::default() }).unwrap();
    let d = src.details("Qwen/Qwen2.5-0.5B-Instruct", None).await.unwrap();
    assert_eq!(d.id, "Qwen/Qwen2.5-0.5B-Instruct");
    assert_eq!(d.revision, "master");
    assert_eq!(d.license.as_deref(), Some("apache-2.0"));
    assert_eq!(d.task.as_deref(), Some("text-generation"));
    assert_eq!(d.base_models, ["Qwen/Qwen2.5-0.5B"]);
    assert_eq!(d.updated.as_deref(), Some("2025-02-26T18:24:53Z"));
    assert!(d.description.as_deref().unwrap().starts_with("Qwen2.5 is the latest series"));
    let w = d.file("model.safetensors").unwrap();
    assert_eq!(w.size, Some(988_097_824));
    assert!(w.lfs);
    assert_eq!(w.sha256.as_deref(), Some("fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"));
    let card = ModelCard::from_details(&d);
    // Computed from config: the real Qwen2.5-0.5B has 494,032,768 parameters.
    assert_eq!(card.params, ParamCount::new(494_032_768, ParamSource::Computed));
    assert_eq!(card.runnable_by, vec![Runner::NanoRuntime]);
    assert_eq!(card.capabilities, vec![Capability::TextGeneration, Capability::Chat]);
    let f = src.remote_file(&d, "model.safetensors").unwrap();
    assert_eq!(
        f.url,
        format!("{}/api/v1/models/Qwen/Qwen2.5-0.5B-Instruct/repo?Revision=master&FilePath=model.safetensors", s.url())
    );

    let page = src
        .search(&SearchQuery {
            text: Some("Qwen2.5-0.5B".into()),
            limit: 2,
            sort: SortBy::Updated,
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(page.items.len(), 2);
    assert_eq!(page.items[0].id, "Qwen/Qwen2.5-0.5B-Instruct");
    assert_eq!(page.items[0].formats, vec![StorageFormat::Safetensors]);
    assert_eq!(page.next_cursor.as_deref(), Some("2"));
    let put = s.requests().into_iter().find(|r| r.method == "PUT").unwrap();
    let body: serde_json::Value = serde_json::from_slice(&put.body).unwrap();
    assert_eq!(body["Name"], "Qwen2.5-0.5B");
    assert_eq!(body["SortBy"], "GmtModified");
    assert_eq!(body["PageSize"], 2);

    let e = src.details("Qwen/error", None).await.unwrap_err();
    assert_eq!(e.code(), "backend_error");
}

fn gh_router(r: &Req) -> Resp {
    match r.path.as_str() {
        "/repos/ggml-org/llama.cpp" => Resp::json(&fixture("gh_repo.json")),
        "/repos/ggml-org/llama.cpp/releases/latest" => Resp::json(&fixture("gh_release.json")),
        "/repos/ggml-org/llama.cpp/license" => Resp::json(&fixture("gh_license.json")),
        _ => Resp::status(404),
    }
}

#[tokio::test]
async fn github_release_assets() {
    let s = Server::start(gh_router).await;
    let src = GitHub::new(GitHubConfig { api_url: s.url(), ..Default::default() }).unwrap();
    assert_eq!(src.search(&SearchQuery::default()).await.unwrap_err().code(), "unsupported");
    let d = src.details("ggml-org/llama.cpp", None).await.unwrap();
    assert_eq!(d.revision, "b13417");
    assert_eq!(d.license.as_deref(), Some("MIT"));
    assert_eq!(d.description.as_deref(), Some("LLM inference in C/C++"));
    assert_eq!(d.files.len(), 3);
    let card = ModelCard::from_details(&d);
    let ids: Vec<&str> = card.variants.iter().map(|v| v.id.as_str()).collect();
    assert_eq!(ids, ["gguf:Q4_K_M", "gguf:Q8_0"]);
    let f = src.remote_file(&d, "tiny-model-Q4_K_M.gguf").unwrap();
    assert_eq!(f.url, "https://github.com/ggml-org/llama.cpp/releases/download/b13417/tiny-model-Q4_K_M.gguf");
    assert_eq!(f.sha256.as_deref(), Some("ab".repeat(32).as_str()));
    assert!(!f.requires_auth && f.headers.is_empty());
    assert_eq!(src.remote_file(&d, "tiny-model-Q8_0.gguf").unwrap().sha256, None);
    // The user agent GitHub requires is sent.
    assert!(s.requests()[0].headers.get("user-agent").unwrap().to_str().unwrap().starts_with("jafari-nano-hub/"));
}

#[tokio::test]
async fn direct_url_probe_and_presigned_redaction() {
    let s = Server::start(|r| match (r.method.as_str(), r.path.as_str()) {
        ("HEAD", "/files/model.gguf") => Resp::status(200)
            .header("content-length", "123456")
            .header("accept-ranges", "bytes")
            .header("content-disposition", "attachment; filename=\"tiny-Q8_0.gguf\""),
        ("HEAD", "/nohead/x.safetensors") => Resp::status(405),
        ("GET", "/nohead/x.safetensors") if r.headers.get("range").is_some() => {
            Resp { status: 206, headers: vec![("content-range".into(), "bytes 0-0/777".into())], body: vec![0] }
        }
        _ => Resp::status(404),
    })
    .await;
    let src = UrlSource::new(UrlSourceConfig::default()).unwrap();
    let presigned = format!("{}/files/model.gguf?X-Amz-Signature=SECRETSIG&X-Amz-Expires=600", s.url());
    let d = src.details(&presigned, None).await.unwrap();
    assert!(!d.id.contains("SECRETSIG") && d.id.ends_with("/files/model.gguf?…"));
    assert_eq!(d.files[0].path, "tiny-Q8_0.gguf");
    assert_eq!(d.files[0].size, Some(123_456));
    assert!(!format!("{d:?}").contains("SECRETSIG"));
    let f = src.remote_file(&d, "tiny-Q8_0.gguf").unwrap();
    assert_eq!(f.url, presigned, "the downloader gets the full presigned URL");
    assert_eq!(f.accept_ranges, Some(true));
    assert!(!format!("{f:?}").contains("SECRETSIG"));
    let card = ModelCard::from_details(&d);
    assert_eq!(card.variants[0].id, "gguf:Q8_0");

    let d = src.details(&format!("{}/nohead/x.safetensors", s.url()), None).await.unwrap();
    assert_eq!((d.files[0].size, d.files[0].accept_ranges), (Some(777), Some(true)));
    let e = src.details(&format!("{}/missing.gguf?sig=SECRETSIG", s.url()), None).await.unwrap_err();
    assert_eq!(e.code(), "not_found");
    assert!(!e.to_string().contains("SECRETSIG"));
    assert_eq!(src.details("ftp://x/y", None).await.unwrap_err().code(), "invalid_input");
}

/// A token bound to host A is sent to A, and dropped when A redirects to host B
/// (`127.0.0.1` vs `localhost` are different hosts for the client).
#[tokio::test]
async fn token_never_follows_cross_host_redirect() {
    let b = Server::start(|_| Resp::status(200).header("content-length", "5")).await;
    let b_url = format!("http://localhost:{}/cdn/file.gguf", b.addr.port());
    let a = Server::start(move |_| Resp::status(302).header("location", &b_url)).await;
    let src = UrlSource::new(UrlSourceConfig {
        tokens: vec![HostToken { base_url: a.url(), token: Token::new("SECRET_A") }],
        ..Default::default()
    })
    .unwrap();
    let d = src.details(&format!("{}/model.gguf", a.url()), None).await.unwrap();
    assert_eq!(d.files[0].size, Some(5));
    assert_eq!(a.requests()[0].auth().as_deref(), Some("Bearer SECRET_A"));
    assert!(!b.requests().is_empty());
    assert!(b.requests().iter().all(|r| r.auth().is_none()), "token leaked to the redirect target");
    let f = src.remote_file(&d, "model.gguf").unwrap();
    assert!(f.requires_auth);
    assert_eq!(f.auth_host.as_deref(), Some(a.url().trim_start_matches("http://")));
    // A URL on another host gets no token at all.
    let _ = src.details(&format!("http://localhost:{}/x.gguf", b.addr.port()), None).await;
    assert!(b.requests().iter().all(|r| r.auth().is_none()));
}

#[tokio::test]
async fn bucket_listing_with_pagination() {
    let s = Server::start(|r| match r.path.as_str() {
        "/models" if r.param("list-type") == ["2"] && r.param("prefix") == ["tiny/"] => {
            if r.param("continuation-token").is_empty() {
                Resp::text(
                    200,
                    "<ListBucketResult><IsTruncated>true</IsTruncated><NextContinuationToken>t2</NextContinuationToken>\
                     <Contents><Key>tiny/</Key><Size>0</Size></Contents>\
                     <Contents><Key>tiny/config.json</Key><Size>2</Size></Contents></ListBucketResult>",
                )
            } else {
                Resp::text(
                    200,
                    "<ListBucketResult><IsTruncated>false</IsTruncated>\
                     <Contents><Key>tiny/tiny-Q4_K_M.gguf</Key><Size>1000</Size></Contents></ListBucketResult>",
                )
            }
        }
        "/models/tiny/config.json" => Resp::json("{}"),
        _ => Resp::status(404),
    })
    .await;
    let src = Bucket::new(BucketConfig { token: Some(Token::new("jst_SECRET")), ..BucketConfig::anonymous(s.url()) })
        .unwrap();
    let d = src.details("models/tiny", None).await.unwrap();
    let paths: Vec<&str> = d.files.iter().map(|f| f.path.as_str()).collect();
    assert_eq!(paths, ["config.json", "tiny-Q4_K_M.gguf"]);
    let f = src.remote_file(&d, "tiny-Q4_K_M.gguf").unwrap();
    assert_eq!(f.url, format!("{}/models/tiny/tiny-Q4_K_M.gguf", s.url()));
    assert!(f.requires_auth && f.sha256.is_none());
    assert!(s.requests().iter().all(|r| r.auth().as_deref() == Some("Bearer jst_SECRET")));
    assert_eq!(src.details("models/none", None).await.unwrap_err().code(), "not_found");
}

#[tokio::test]
async fn hub_caches_details_and_search() {
    let s = Server::start(hf_router).await;
    let hub = Hub::default().with_source(Arc::new(hf(&s, None).await));
    let a = hub.card(SourceKind::HuggingFace, SMOL, None).await.unwrap();
    let b = hub.card(SourceKind::HuggingFace, SMOL, None).await.unwrap();
    assert_eq!(a, b);
    assert_eq!(s.count("/api/models/"), 1, "second card served from cache");
    let plan = hub.plan(SourceKind::HuggingFace, SMOL, None, &PlanRequest::default()).await.unwrap();
    let f = hub.resolve_file(SourceKind::HuggingFace, SMOL, None, "model.safetensors").await.unwrap();
    assert!(plan.files.iter().any(|p| p.path == "model.safetensors") && f.size == Some(269_060_552));
    assert_eq!(s.count("/api/models/"), 1);
    let q = SearchQuery { text: Some("x".into()), ..Default::default() };
    hub.search(SourceKind::HuggingFace, &q).await.unwrap();
    hub.search(SourceKind::HuggingFace, &q).await.unwrap();
    assert_eq!(s.requests().iter().filter(|r| r.path == "/api/models").count(), 1);
    hub.invalidate();
    hub.search(SourceKind::HuggingFace, &q).await.unwrap();
    assert_eq!(s.requests().iter().filter(|r| r.path == "/api/models").count(), 2);
    assert_eq!(hub.search(SourceKind::GitHub, &q).await.unwrap_err().code(), "not_found");
}

// ------------------------------------------------------------------ S3 SigV4

const AK: &str = "AKIAJAFARITEST";
const SK: &str = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYTESTKEY";

fn creds() -> S3Credentials {
    S3Credentials { access_key_id: AK.into(), secret_access_key: Token::new(SK), session_token: None }
}

/// What a fake S3 server checks: the signature recomputed from the request *as received*
/// (path, query, headers), so a mismatch between what the client signed and what it sent
/// (host/port, encoding of the key or the query) fails.
fn s3_verified(r: &Req) -> bool {
    use nano_hub::sigv4::{CanonicalRequest, SigV4, query_pairs};
    let host = r.headers.get("host").and_then(|v| v.to_str().ok()).unwrap_or_default().to_string();
    let q = if r.query.is_empty() { String::new() } else { format!("?{}", r.query) };
    let url = reqwest::Url::parse(&format!("http://{host}{}{q}", r.path)).unwrap();
    let sig = SigV4::new(creds(), "us-east-1", "s3");
    if let Some(auth) = r.auth() {
        // Header signing.
        let Some(rest) = auth.strip_prefix("AWS4-HMAC-SHA256 ") else { return false };
        let field = |name: &str| {
            rest.split(", ").find_map(|p| p.strip_prefix(&format!("{name}="))).unwrap_or_default().to_string()
        };
        if !field("Credential").starts_with(&format!("{AK}/")) {
            return false;
        }
        let signed = field("SignedHeaders");
        let values: Vec<(String, String)> = signed
            .split(';')
            .map(|h| (h.to_string(), r.headers.get(h).and_then(|v| v.to_str().ok()).unwrap_or_default().to_string()))
            .collect();
        let hs: Vec<(&str, &str)> = values.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
        let payload = r.headers.get("x-amz-content-sha256").and_then(|v| v.to_str().ok()).unwrap_or_default();
        let date = r.headers.get("x-amz-date").and_then(|v| v.to_str().ok()).unwrap_or_default();
        let req = CanonicalRequest::new(r.method.as_str(), &url, &hs, payload);
        return sig.signature(&req, date) == field("Signature");
    }
    // Presigned URL.
    let mut pairs = query_pairs(&url);
    let Some(i) = pairs.iter().position(|(k, _)| k == "X-Amz-Signature") else { return false };
    let given = pairs.remove(i).1;
    let date = pairs.iter().find(|(k, _)| k == "X-Amz-Date").map(|(_, v)| v.clone()).unwrap_or_default();
    let req = CanonicalRequest::with_query(
        r.method.as_str(),
        &url,
        &pairs,
        &[("host", &host)],
        nano_hub::sigv4::UNSIGNED_PAYLOAD,
    );
    sig.signature(&req, &date) == given
}

#[tokio::test]
async fn bucket_sigv4_listing_reads_and_presigned_downloads() {
    let s = Server::start(|r| {
        if !s3_verified(r) {
            return Resp::text(403, "<Error><Code>SignatureDoesNotMatch</Code></Error>");
        }
        match r.path.as_str() {
            "/models" if r.param("list-type") == ["2"] && r.param("prefix") == ["tiny v1/"] => Resp::text(
                200,
                "<ListBucketResult><IsTruncated>false</IsTruncated>\
                 <Contents><Key>tiny v1/config.json</Key><Size>2</Size></Contents>\
                 <Contents><Key>tiny v1/w+eights (1).gguf</Key><Size>1000</Size></Contents></ListBucketResult>",
            ),
            "/models/tiny v1/config.json" => Resp::json("{}"),
            "/models/tiny v1/w+eights (1).gguf" => Resp::text(200, "GGUF"),
            _ => Resp::status(404),
        }
    })
    .await;
    let mut cfg = BucketConfig::anonymous(s.url());
    cfg.s3 = Some(S3Auth { credentials: creds(), region: "us-east-1".into(), presign_expiry: DEFAULT_PRESIGN_EXPIRY });
    let src = Bucket::new(cfg).unwrap();
    let d = src.details("models/tiny v1", None).await.unwrap();
    assert!(d.private);
    let paths: Vec<&str> = d.files.iter().map(|f| f.path.as_str()).collect();
    assert_eq!(paths, ["config.json", "w+eights (1).gguf"]);
    let reqs = s.requests();
    assert!(reqs.iter().all(|r| r.auth().is_some_and(|a| a.starts_with("AWS4-HMAC-SHA256 "))), "header-signed");
    // (The fixture server records decoded paths.)
    assert_eq!(reqs.iter().filter(|r| r.path == "/models/tiny v1/config.json").count(), 1, "config read, signed");

    // Download: the stored URL is unsigned; the signer presigns it per request.
    let f = src.remote_file(&d, "w+eights (1).gguf").unwrap();
    assert!(!f.requires_auth && !f.url.contains("X-Amz"), "{}", f.url);
    let signer = src.signer().unwrap();
    let url = reqwest::Url::parse(&f.url).unwrap();
    let signed = signer.presign_get(&url).unwrap();
    let body = reqwest::get(signed.clone()).await.unwrap();
    assert_eq!(body.status(), 200);
    assert_eq!(body.text().await.unwrap(), "GGUF");
    // A tampered signature, or the unsigned URL, is refused by the server.
    let bad = reqwest::Url::parse(&signed.as_str().replace("X-Amz-Expires=900", "X-Amz-Expires=901")).unwrap();
    assert_eq!(reqwest::get(bad).await.unwrap().status(), 403);
    assert_eq!(reqwest::get(url).await.unwrap().status(), 403);
    // Errors and Debug never carry the secret.
    assert!(!format!("{src:?} {signer:?}").contains(SK));
}

#[tokio::test]
async fn bucket_wrong_secret_is_permission_denied() {
    let s = Server::start(|r| if s3_verified(r) { Resp::status(500) } else { Resp::text(403, "denied") }).await;
    let mut cfg = BucketConfig::anonymous(s.url());
    let mut c = creds();
    c.secret_access_key = Token::new("not-the-secret");
    cfg.s3 = Some(S3Auth { credentials: c, region: "us-east-1".into(), presign_expiry: DEFAULT_PRESIGN_EXPIRY });
    let e = Bucket::new(cfg).unwrap().details("models/x", None).await.unwrap_err();
    assert_eq!(e.code(), "permission_denied");
    assert!(!e.to_string().contains("not-the-secret"));
}
