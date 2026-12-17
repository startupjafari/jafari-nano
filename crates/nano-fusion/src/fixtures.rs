//! Synthetic model directories for tests: a tiny Llama-shaped model (hidden 4, MLP 6,
//! vocab 8) written with `SafetensorsWriter`.

use crate::stats::Rng;
use nano_tensor::{DType, SafetensorsWriter};
use std::collections::BTreeMap;
use std::path::Path;

pub const TOKENIZER: &str = r#"{"version":"1.0","added_tokens":[{"id":0,"content":"<s>","special":true}],
"model":{"type":"BPE","vocab":{"<s>":0,"a":1,"b":2,"c":3,"d":4,"ab":5,"cd":6,"abcd":7},"merges":["a b","c d","ab cd"]}}"#;

pub fn config(layers: u64) -> serde_json::Value {
    serde_json::json!({
        "architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_size": 4,
        "intermediate_size": 6, "num_hidden_layers": layers, "num_attention_heads": 2,
        "num_key_value_heads": 1, "vocab_size": 8, "tie_word_embeddings": true,
        "torch_dtype": "float32", "bos_token_id": 0, "eos_token_id": 0
    })
}

/// `(name, shape)` of every tensor of the tiny model, in file order.
pub fn layout(layers: u64) -> Vec<(String, Vec<u64>)> {
    let mut v = vec![("model.embed_tokens.weight".to_string(), vec![8, 4])];
    for l in 0..layers {
        let p = format!("model.layers.{l}");
        v.push((format!("{p}.input_layernorm.weight"), vec![4]));
        v.push((format!("{p}.self_attn.q_proj.weight"), vec![4, 4]));
        v.push((format!("{p}.self_attn.k_proj.weight"), vec![2, 4]));
        v.push((format!("{p}.self_attn.v_proj.weight"), vec![2, 4]));
        v.push((format!("{p}.self_attn.o_proj.weight"), vec![4, 4]));
        v.push((format!("{p}.post_attention_layernorm.weight"), vec![4]));
        v.push((format!("{p}.mlp.gate_proj.weight"), vec![6, 4]));
        v.push((format!("{p}.mlp.up_proj.weight"), vec![6, 4]));
        v.push((format!("{p}.mlp.down_proj.weight"), vec![4, 6]));
    }
    v.push(("model.norm.weight".to_string(), vec![4]));
    v
}

pub type Tensors = Vec<(String, Vec<u64>, Vec<f32>)>;

/// Deterministic pseudo-random weights: `seed` picks the "training run".
pub fn random_weights(layers: u64, seed: u64) -> Tensors {
    layout(layers)
        .into_iter()
        .map(|(name, shape)| {
            let n = nano_tensor::numel(&shape) as usize;
            let mut r = Rng::new(crate::stats::tensor_seed(seed, &name, 0));
            let v = if name.contains("norm") {
                (0..n).map(|_| 1.0 + 0.1 * r.gaussian() as f32).collect()
            } else {
                (0..n).map(|_| 0.5 * r.gaussian() as f32).collect()
            };
            (name, shape, v)
        })
        .collect()
}

/// `base + scale · noise(seed)`: a "fine-tune" of `base`.
pub fn perturb(base: &Tensors, seed: u64, scale: f32) -> Tensors {
    base.iter()
        .map(|(name, shape, v)| {
            let mut r = Rng::new(crate::stats::tensor_seed(seed, name, 1));
            (name.clone(), shape.clone(), v.iter().map(|x| x + scale * r.gaussian() as f32).collect())
        })
        .collect()
}

pub fn write_model(dir: &Path, cfg: &serde_json::Value, tensors: &Tensors, dtype: DType, tokenizer: &str) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), serde_json::to_vec_pretty(cfg).unwrap()).unwrap();
    std::fs::write(dir.join("tokenizer.json"), tokenizer).unwrap();
    let decl: Vec<(String, DType, Vec<u64>)> = tensors.iter().map(|(n, s, _)| (n.clone(), dtype, s.clone())).collect();
    let mut meta = BTreeMap::new();
    meta.insert("format".to_string(), "pt".to_string());
    let mut w = SafetensorsWriter::create(&dir.join("model.safetensors"), &decl, &meta).unwrap();
    for (n, _, v) in tensors {
        w.write_f32(n, v).unwrap();
    }
    w.finish().unwrap();
}

/// Write a model with the default tiny config and tokenizer.
pub fn tiny(dir: &Path, layers: u64, tensors: &Tensors) {
    write_model(dir, &config(layers), tensors, DType::F32, TOKENIZER);
}
