//! Local directory / file source on temporary directories built with
//! `nano_tensor::SafetensorsWriter` and a hand-written GGUF header.

use nano_hub::*;
use nano_tensor::{DType, SafetensorsWriter};
use std::collections::BTreeMap;
use std::path::Path;

/// A tiny Llama-shaped config (hidden 8, 2 layers, vocab 16, tied embeddings).
const CONFIG: &str = r#"{"architectures":["LlamaForCausalLM"],"model_type":"llama","hidden_size":8,"intermediate_size":16,
"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,"vocab_size":16,"max_position_embeddings":256,
"tie_word_embeddings":true,"torch_dtype":"bfloat16"}"#;

/// Tensors of that config, split over two shards.
fn tensors() -> Vec<Vec<(String, DType, Vec<u64>)>> {
    let mut a = vec![("model.embed_tokens.weight".to_string(), DType::BF16, vec![16, 8])];
    let mut b = vec![("model.norm.weight".to_string(), DType::BF16, vec![8])];
    for l in 0..2 {
        let p = |n: &str| format!("model.layers.{l}.{n}");
        let layer = vec![
            (p("self_attn.q_proj.weight"), DType::BF16, vec![8, 8]),
            (p("self_attn.k_proj.weight"), DType::BF16, vec![4, 8]),
            (p("self_attn.v_proj.weight"), DType::BF16, vec![4, 8]),
            (p("self_attn.o_proj.weight"), DType::BF16, vec![8, 8]),
            (p("mlp.gate_proj.weight"), DType::BF16, vec![16, 8]),
            (p("mlp.up_proj.weight"), DType::BF16, vec![16, 8]),
            (p("mlp.down_proj.weight"), DType::BF16, vec![8, 16]),
            (p("input_layernorm.weight"), DType::BF16, vec![8]),
            (p("post_attention_layernorm.weight"), DType::BF16, vec![8]),
        ];
        if l == 0 { a.extend(layer) } else { b.extend(layer) }
    }
    vec![a, b]
}

fn write_model(dir: &Path) {
    let shards = tensors();
    let mut weight_map = serde_json::Map::new();
    for (i, shard) in shards.iter().enumerate() {
        let name = format!("model-{:05}-of-{:05}.safetensors", i + 1, shards.len());
        let mut w = SafetensorsWriter::create(&dir.join(&name), shard, &BTreeMap::new()).unwrap();
        for (t, _, shape) in shard {
            let n: u64 = shape.iter().product();
            w.write_f32(t, &vec![0.5; n as usize]).unwrap();
            weight_map.insert(t.clone(), serde_json::Value::String(name.clone()));
        }
        w.finish().unwrap();
    }
    let index = serde_json::json!({"metadata": {}, "weight_map": weight_map});
    std::fs::write(dir.join("model.safetensors.index.json"), index.to_string()).unwrap();
    std::fs::write(dir.join("config.json"), CONFIG).unwrap();
    std::fs::write(dir.join("tokenizer.json"), "{}").unwrap();
    std::fs::write(dir.join("LICENSE"), "Apache License 2.0").unwrap();
    std::fs::write(dir.join("README.md"), "---\nlicense: apache-2.0\n---\n# Tiny\n\nA tiny test model.\n").unwrap();
    std::fs::write(dir.join("notes.txt"), "ignored").unwrap();
    std::fs::create_dir(dir.join(".git")).unwrap();
    std::fs::write(dir.join(".git/config.json"), "ignored").unwrap();
}

/// Minimal GGUF v3 header with one string key, one u32 key and one tensor.
fn write_gguf(path: &Path, arch: &str, file_type: u32, dims: &[u64]) {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&1u64.to_le_bytes());
    out.extend_from_slice(&3u64.to_le_bytes());
    let s = |out: &mut Vec<u8>, v: &str| {
        out.extend_from_slice(&(v.len() as u64).to_le_bytes());
        out.extend_from_slice(v.as_bytes());
    };
    s(&mut out, "general.architecture");
    out.extend_from_slice(&8u32.to_le_bytes());
    s(&mut out, arch);
    s(&mut out, "general.file_type");
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&file_type.to_le_bytes());
    s(&mut out, &format!("{arch}.context_length"));
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&2048u32.to_le_bytes());
    s(&mut out, "w");
    out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
    for d in dims {
        out.extend_from_slice(&d.to_le_bytes());
    }
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&[0u8; 32]);
    std::fs::write(path, out).unwrap();
}

#[tokio::test]
async fn scans_safetensors_directory() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("tiny-llama");
    std::fs::create_dir(&dir).unwrap();
    write_model(&dir);
    let src = LocalSource::new(LocalConfig { roots: vec![tmp.path().to_path_buf()], ..Default::default() }).unwrap();
    let d = src.details(dir.to_str().unwrap(), None).await.unwrap();
    let paths: Vec<&str> = d.files.iter().map(|f| f.path.as_str()).collect();
    assert_eq!(
        paths,
        [
            "LICENSE",
            "README.md",
            "config.json",
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
            "model.safetensors.index.json",
            "tokenizer.json"
        ]
    );
    // embed 16·8 + 2 × (64+32+32+64+128+128+128+8+8) + norm 8 = 128 + 2·592 + 8.
    let expected = 128 + 2 * 592 + 8;
    assert_eq!(d.params, ParamCount::new(expected, ParamSource::Counted));
    assert_eq!(d.param_dtypes.get("BF16"), Some(&expected));
    assert_eq!(d.license.as_deref(), Some("apache-2.0"));
    assert_eq!(d.description.as_deref(), Some("A tiny test model."));
    assert_eq!(d.name, "tiny-llama");

    let card = ModelCard::from_details(&d);
    // The config formula agrees with the counted headers.
    assert_eq!(nano_hub::params::dense_params(d.config.as_ref().unwrap()), Some(expected));
    assert_eq!(card.runnable_by, vec![Runner::NanoRuntime]);
    assert!(card.optimizable);
    assert_eq!(card.context_length, Some(256));
    let v = card.variant("safetensors:BF16").unwrap();
    assert!(v.complete);
    let bpw = v.bits_per_weight.unwrap();
    assert!(bpw > 16.0 && bpw < 40.0, "header overhead dominates a tiny model: {bpw}");
    let plan = plan_download(&d, &card, &PlanRequest::default()).unwrap();
    assert_eq!(plan.files.len(), 6, "weights ×2, index, config, tokenizer, LICENSE");
    let f = src.remote_file(&d, "config.json").unwrap();
    assert!(f.url.starts_with("file:///") && f.url.ends_with("/tiny-llama/config.json"));
    assert!(!f.requires_auth);

    // A shard deleted after the scan of another copy: the index points at a missing file.
    std::fs::remove_file(dir.join("model-00002-of-00002.safetensors")).unwrap();
    assert!(src.details(dir.to_str().unwrap(), None).await.is_err());
}

#[tokio::test]
async fn gguf_files_roots_and_search() {
    let tmp = tempfile::tempdir().unwrap();
    let lib = tmp.path().join("lib");
    std::fs::create_dir(&lib).unwrap();
    let single = lib.join("tiny.gguf");
    write_gguf(&single, "qwen2", 15, &[16, 8]);
    let quants = lib.join("tiny-quants");
    std::fs::create_dir(&quants).unwrap();
    write_gguf(&quants.join("tiny-Q8_0.gguf"), "llama", 7, &[16, 8]);
    write_gguf(&quants.join("tiny-Q4_K_M.gguf"), "llama", 15, &[16, 8]);
    std::fs::write(lib.join("readme.txt"), "x").unwrap();
    let outside = tmp.path().join("outside.gguf");
    write_gguf(&outside, "llama", 1, &[4]);

    let src = LocalSource::new(LocalConfig { roots: vec![lib.clone()], ..Default::default() }).unwrap();
    // A single GGUF without a quant tag in its name: the header's file type names it.
    let d = src.details(single.to_str().unwrap(), None).await.unwrap();
    let card = ModelCard::from_details(&d);
    assert_eq!(card.variants.len(), 1);
    assert_eq!(card.variants[0].id, "gguf:Q4_K_M");
    assert_eq!(card.params, ParamCount::new(128, ParamSource::Counted));
    assert_eq!(card.architecture.as_deref(), Some("qwen2"));
    assert_eq!(card.context_length, Some(2048));
    assert_eq!(card.runnable_by, vec![Runner::LlamaCpp]);

    let d = src.details(quants.to_str().unwrap(), None).await.unwrap();
    let ids: Vec<String> = ModelCard::from_details(&d).variants.into_iter().map(|v| v.id).collect();
    assert_eq!(ids, ["gguf:Q4_K_M", "gguf:Q8_0"]);

    let e = src.details(outside.to_str().unwrap(), None).await.unwrap_err();
    assert_eq!(e.code(), "permission_denied");
    // `..` cannot escape the root either (canonicalized first).
    let sneaky = lib.join("../outside.gguf");
    assert_eq!(src.details(sneaky.to_str().unwrap(), None).await.unwrap_err().code(), "permission_denied");
    assert_eq!(src.details(lib.join("nope").to_str().unwrap(), None).await.unwrap_err().code(), "not_found");
    assert_eq!(src.details(lib.join("readme.txt").to_str().unwrap(), None).await.unwrap_err().code(), "invalid_input");

    let page = src.search(&SearchQuery { text: Some("TINY".into()), limit: 1, ..Default::default() }).await.unwrap();
    assert_eq!(page.items.len(), 1);
    assert_eq!(page.items[0].name, "tiny-quants");
    assert_eq!(page.items[0].formats, vec![StorageFormat::Gguf]);
    let page2 = src
        .search(&SearchQuery {
            text: Some("tiny".into()),
            limit: 1,
            cursor: page.next_cursor.clone(),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(page2.items[0].name, "tiny.gguf");
    assert_eq!(page2.next_cursor, None);
}

#[tokio::test]
async fn corrupt_files_are_integrity_errors() {
    let tmp = tempfile::tempdir().unwrap();
    let bad = tmp.path().join("bad.gguf");
    std::fs::write(&bad, b"GGUF\x03\x00\x00\x00\xff\xff\xff\xff\xff\xff\xff\xff").unwrap();
    let src = LocalSource::new(LocalConfig::default()).unwrap();
    assert_eq!(src.details(bad.to_str().unwrap(), None).await.unwrap_err().code(), "integrity_failed");
    let st = tmp.path().join("bad.safetensors");
    std::fs::write(&st, [255u8; 16]).unwrap();
    assert_eq!(src.details(st.to_str().unwrap(), None).await.unwrap_err().code(), "integrity_failed");
    assert_eq!(src.search(&SearchQuery::default()).await.unwrap_err().code(), "unsupported");
}
