//! Test helpers (feature `test-util`): synthetic GGUF files, a basic host resource
//! snapshot, default limits and env-gated paths to a real runtime/model.

use nano_core::{CpuInfo, DevicePreference, ModelId, ModelSpec, ResourceSnapshot, RuntimeLimits};
use std::path::{Path, PathBuf};

/// `GGUF` magic.
const MAGIC: [u8; 4] = *b"GGUF";

/// Minimal GGUF writer (v3, little-endian) for synthetic test files.
#[derive(Debug, Default)]
pub struct GgufBuilder {
    kv: Vec<u8>,
    n_kv: u64,
    tensors: Vec<u8>,
    n_tensors: u64,
}

impl GgufBuilder {
    fn key(&mut self, k: &str, ty: u32) {
        self.kv.extend((k.len() as u64).to_le_bytes());
        self.kv.extend(k.as_bytes());
        self.kv.extend(ty.to_le_bytes());
        self.n_kv += 1;
    }
    pub fn u32(mut self, k: &str, v: u32) -> Self {
        self.key(k, 4);
        self.kv.extend(v.to_le_bytes());
        self
    }
    pub fn str(mut self, k: &str, v: &str) -> Self {
        self.key(k, 8);
        self.kv.extend((v.len() as u64).to_le_bytes());
        self.kv.extend(v.as_bytes());
        self
    }
    pub fn bool(mut self, k: &str, v: bool) -> Self {
        self.key(k, 7);
        self.kv.push(u8::from(v));
        self
    }
    pub fn u32_array(mut self, k: &str, v: &[u32]) -> Self {
        self.key(k, 9);
        self.kv.extend(4u32.to_le_bytes());
        self.kv.extend((v.len() as u64).to_le_bytes());
        for x in v {
            self.kv.extend(x.to_le_bytes());
        }
        self
    }
    /// A string array of `n` short tokens (`t0`, `t1`, ...).
    pub fn str_array(mut self, k: &str, n: usize) -> Self {
        self.key(k, 9);
        self.kv.extend(8u32.to_le_bytes());
        self.kv.extend((n as u64).to_le_bytes());
        for i in 0..n {
            let s = format!("t{i}");
            self.kv.extend((s.len() as u64).to_le_bytes());
            self.kv.extend(s.as_bytes());
        }
        self
    }
    pub fn tensor(mut self, name: &str, dims: &[u64]) -> Self {
        self.tensors.extend((name.len() as u64).to_le_bytes());
        self.tensors.extend(name.as_bytes());
        self.tensors.extend((dims.len() as u32).to_le_bytes());
        for d in dims {
            self.tensors.extend(d.to_le_bytes());
        }
        self.tensors.extend(12u32.to_le_bytes());
        self.tensors.extend(0u64.to_le_bytes());
        self.n_tensors += 1;
        self
    }
    pub fn build(self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend(MAGIC);
        out.extend(3u32.to_le_bytes());
        out.extend(self.n_tensors.to_le_bytes());
        out.extend(self.n_kv.to_le_bytes());
        out.extend(self.kv);
        out.extend(self.tensors);
        out.extend([0u8; 32]);
        out
    }
}

/// A small llama-like model: 4 layers, 8 heads, 2 KV heads, head dim 16, Apache-2.0.
pub fn llama_like_gguf() -> Vec<u8> {
    GgufBuilder::default()
        .str("general.architecture", "llama")
        .str("general.name", "Tiny Llama")
        .str("general.license", "apache-2.0")
        .u32("general.file_type", 15)
        .u32("llama.context_length", 8192)
        .u32("llama.block_count", 4)
        .u32("llama.embedding_length", 128)
        .u32("llama.attention.head_count", 8)
        .u32("llama.attention.head_count_kv", 2)
        .str("tokenizer.ggml.model", "gpt2")
        .str_array("tokenizer.ggml.tokens", 5000)
        .str("tokenizer.chat_template", "{{ messages }}")
        .tensor("token_embd.weight", &[128, 5000])
        .tensor("blk.0.attn_q.weight", &[128, 128])
        .build()
}

/// A vision projector (`mmproj`) GGUF producing `dim`-wide embeddings (128 pairs it with
/// [`llama_like_gguf`]); Qwen3-VL-like geometry: 32 pixels per image token.
pub fn projector_gguf(dim: u32, license: &str) -> Vec<u8> {
    GgufBuilder::default()
        .str("general.architecture", "clip")
        .str("general.type", "mmproj")
        .str("general.basename", "Tiny-VL")
        .str("general.license", license)
        .bool("clip.has_vision_encoder", true)
        .u32("clip.vision.projection_dim", dim)
        .u32("clip.vision.image_size", 768)
        .u32("clip.vision.patch_size", 16)
        .u32("clip.vision.spatial_merge_size", 2)
        .str("clip.projector_type", "qwen3vl_merger")
        .tensor("v.patch_embd.weight", &[16, 16, 3, 64])
        .build()
}

/// Write a synthetic GGUF model into `dir` and return its path.
pub fn write_synthetic_model(dir: &Path, name: &str) -> PathBuf {
    let p = dir.join(name);
    std::fs::write(&p, llama_like_gguf()).expect("write synthetic gguf");
    p
}

/// Deterministic pseudo-random numbers (xorshift64*), for fuzz-style tests.
#[derive(Debug, Clone)]
pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
}

/// A basic snapshot of this host from `/proc/meminfo` and `std::thread::available_parallelism`.
/// Physical cores are approximated as logical / 2 when SMT is likely (≥ 4 logical).
/// For tests only; production code gets snapshots from `nano-resources`.
pub fn host_snapshot() -> ResourceSnapshot {
    let meminfo = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let kib = |key: &str| {
        meminfo
            .lines()
            .find(|l| l.starts_with(key))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(0)
            * 1024
    };
    let logical = std::thread::available_parallelism().map_or(1, |n| n.get() as u32);
    let physical = if logical >= 4 { logical / 2 } else { logical };
    ResourceSnapshot {
        host_ram_total_bytes: kib("MemTotal:"),
        ram_available_bytes: kib("MemAvailable:"),
        ram_limit_bytes: None,
        cpu_quota_cores: None,
        logical_cores: logical,
        physical_cores: physical,
        affinity_cores: logical,
        load_avg_1m: load_avg(),
        cpu: CpuInfo { arch: std::env::consts::ARCH.into(), model_name: None, features: Vec::new() },
        gpus: Vec::new(),
    }
}

/// 1-minute load average (`/proc/loadavg`), recorded with measurements.
pub fn load_avg() -> Option<f32> {
    std::fs::read_to_string("/proc/loadavg").ok()?.split_whitespace().next()?.parse().ok()
}

/// CPU limits for tests: 2 threads, given context, one slot, no prompt cache, no repack.
pub fn test_limits(ctx: u32) -> RuntimeLimits {
    RuntimeLimits {
        threads: 2,
        threads_batch: 2,
        context_tokens: ctx,
        parallel_slots: 1,
        cache_ram_mb: 0,
        device: DevicePreference::Cpu,
        gpu_layers: Some(0),
        no_repack: true,
        kv_cache_type: Some("f16".into()),
        ram_limit_bytes: None,
        load_timeout_ms: 120_000,
    }
}

/// `NANO_TEST_LLAMA_DIR` (a llama.cpp build dir) and `NANO_TEST_MODELS_DIR`, when both set.
pub fn real_env() -> Option<(PathBuf, PathBuf)> {
    let llama = std::env::var_os("NANO_TEST_LLAMA_DIR").map(PathBuf::from)?;
    let models = std::env::var_os("NANO_TEST_MODELS_DIR").map(PathBuf::from)?;
    (llama.is_dir() && models.is_dir()).then_some((llama, models))
}

/// First existing GGUF among `names` in `models_dir`.
pub fn find_model(models_dir: &Path, names: &[&str]) -> Option<PathBuf> {
    names.iter().map(|n| models_dir.join(n)).find(|p| p.is_file())
}

/// A [`ModelSpec`] for a real GGUF file, built from its metadata (sha256 not computed).
pub fn spec_for_file(path: &Path) -> ModelSpec {
    let meta = crate::gguf::read_file(path).expect("readable gguf");
    let size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let id = ModelId::new(crate::registry::id_from_file_name(path));
    crate::registry::spec_from_gguf(id, path, size, String::new(), &meta.summary())
}

/// Families of [`tiny_runtime_model`], one per architecture the Jafari runtime runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TinyFamily {
    /// `LlamaForCausalLM`, untied `lm_head`.
    Llama,
    /// `Qwen2ForCausalLM`: q/k/v biases, tied embeddings, one KV head.
    Qwen2,
    /// `Qwen3ForCausalLM`: per-head q/k norms, explicit `head_dim` ≠ hidden/heads, tied,
    /// a template with the thinking switch.
    Qwen3,
}

/// Byte → printable character map of byte-level BPE (GPT-2 `bytes_to_unicode`).
fn byte_chars() -> Vec<char> {
    let mut printable: Vec<u32> = (u32::from('!')..=u32::from('~')).collect();
    printable.extend(0xA1..=0xAC);
    printable.extend(0xAE..=0xFF);
    let mut map = vec!['\0'; 256];
    let mut extra = 0;
    for b in 0..256u32 {
        let c = if printable.contains(&b) {
            b
        } else {
            extra += 1;
            255 + extra
        };
        map[b as usize] = char::from_u32(c).unwrap_or('?');
    }
    map
}

/// Ids of the special tokens of [`tiny_runtime_model`] (after the 256 byte tokens).
pub const TINY_ENDOFTEXT: u32 = 256;
pub const TINY_IM_START: u32 = 257;
pub const TINY_IM_END: u32 = 258;
/// Vocabulary in `config.json` (padded beyond the tokenizer's 259 tokens, like real models).
pub const TINY_VOCAB: usize = 264;

/// A tiny random-weight model directory the Jafari runtime runs: `config.json`, a
/// byte-level BPE `tokenizer.json` (256 byte tokens, no merges, ChatML special tokens),
/// `tokenizer_config.json` with a ChatML template, `generation_config.json`, a LICENSE and
/// bf16 `model.safetensors`.
///
/// Only printable ASCII tokens have non-zero output rows, so greedy decoding produces
/// readable text and never samples a special token by itself (generation runs to
/// `max_tokens` unless a stop is requested).
pub fn tiny_runtime_model(dir: &Path, family: TinyFamily, seed: u64) -> PathBuf {
    use nano_tensor::{DType, SafetensorsWriter};
    use std::collections::BTreeMap;
    std::fs::create_dir_all(dir).unwrap();
    let (arch, model_type, hidden, inter, layers, heads, kv_heads, head_dim, tied) = match family {
        TinyFamily::Llama => ("LlamaForCausalLM", "llama", 64usize, 128usize, 2usize, 4usize, 2usize, 16usize, false),
        TinyFamily::Qwen2 => ("Qwen2ForCausalLM", "qwen2", 64, 96, 2, 4, 1, 16, true),
        TinyFamily::Qwen3 => ("Qwen3ForCausalLM", "qwen3", 64, 96, 2, 4, 2, 32, true),
    };
    let cfg = serde_json::json!({
        "architectures": [arch], "model_type": model_type, "hidden_size": hidden, "intermediate_size": inter,
        "num_hidden_layers": layers, "num_attention_heads": heads, "num_key_value_heads": kv_heads,
        "head_dim": head_dim, "vocab_size": TINY_VOCAB, "max_position_embeddings": 512, "rope_theta": 10000.0,
        "rms_norm_eps": 1e-6, "tie_word_embeddings": tied, "hidden_act": "silu", "rope_scaling": null,
        "torch_dtype": "bfloat16", "bos_token_id": TINY_IM_START, "eos_token_id": TINY_IM_END
    });
    std::fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&cfg).unwrap()).unwrap();
    std::fs::write(
        dir.join("generation_config.json"),
        serde_json::to_vec(&serde_json::json!({ "eos_token_id": [TINY_IM_END, TINY_ENDOFTEXT] })).unwrap(),
    )
    .unwrap();

    let chars = byte_chars();
    let vocab: serde_json::Map<String, serde_json::Value> =
        chars.iter().enumerate().map(|(i, c)| (c.to_string(), serde_json::json!(i))).collect();
    let added = |id: u32, content: &str| {
        serde_json::json!({"id": id, "content": content, "single_word": false, "lstrip": false, "rstrip": false,
            "normalized": false, "special": true})
    };
    let tokenizer = serde_json::json!({
        "version": "1.0", "truncation": null, "padding": null,
        "added_tokens": [added(TINY_ENDOFTEXT, "<|endoftext|>"), added(TINY_IM_START, "<|im_start|>"),
            added(TINY_IM_END, "<|im_end|>")],
        "normalizer": null,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
        "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
            "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
            "vocab": vocab, "merges": []}
    });
    std::fs::write(dir.join("tokenizer.json"), serde_json::to_vec(&tokenizer).unwrap()).unwrap();
    let template = match family {
        // SmolLM2-Instruct's template, verbatim.
        TinyFamily::Llama => {
            "{% for message in messages %}{% if loop.first and messages[0]['role'] != 'system' %}{{ '<|im_start|>system\nYou are a tiny test model.<|im_end|>\n' }}{% endif %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
        }
        TinyFamily::Qwen2 => {
            "{%- if messages[0]['role'] == 'system' %}{{- '<|im_start|>system\\n' + messages[0]['content'] + '<|im_end|>\\n' }}{%- else %}{{- '<|im_start|>system\\nYou are a helpful assistant.<|im_end|>\\n' }}{%- endif %}{%- for message in messages %}{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>' + '\\n' }}{%- endfor %}{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}"
        }
        TinyFamily::Qwen3 => {
            "{%- for message in messages %}{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}{%- endfor %}{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- if enable_thinking is defined and enable_thinking is false %}{{- '<think>\\n\\n</think>\\n\\n' }}{%- endif %}{%- endif %}"
        }
    };
    std::fs::write(
        dir.join("tokenizer_config.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "chat_template": template, "eos_token": "<|im_end|>", "bos_token": null, "pad_token": "<|endoftext|>"
        }))
        .unwrap(),
    )
    .unwrap();
    std::fs::write(dir.join("LICENSE"), APACHE_LICENSE_HEAD).unwrap();

    let mut rng = Rng(seed ^ 0x5eed);
    let mut rand = |n: usize, scale: f32, offset: f32| -> Vec<f32> {
        (0..n).map(|_| offset + scale * ((rng.next_u64() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0)).collect()
    };
    // Rows of non-printable bytes and special tokens are zero (see the doc comment).
    let printable_rows = |v: &mut Vec<f32>| {
        for (row, chunk) in v.chunks_exact_mut(hidden).enumerate() {
            if !(0x20..0x7f).contains(&row) {
                chunk.iter_mut().for_each(|x| *x = 0.0);
            }
        }
    };
    let (q, kv) = (heads * head_dim, kv_heads * head_dim);
    let mut tensors: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
    let mut embed = rand(TINY_VOCAB * hidden, 1.0, 0.0);
    printable_rows(&mut embed);
    tensors.push(("model.embed_tokens.weight".into(), vec![TINY_VOCAB as u64, hidden as u64], embed));
    if !tied {
        let mut head = rand(TINY_VOCAB * hidden, 0.5, 0.0);
        printable_rows(&mut head);
        tensors.push(("lm_head.weight".into(), vec![TINY_VOCAB as u64, hidden as u64], head));
    }
    tensors.push(("model.norm.weight".into(), vec![hidden as u64], rand(hidden, 0.2, 1.0)));
    for l in 0..layers {
        let p = format!("model.layers.{l}.");
        let mut put = |name: &str, shape: Vec<u64>, scale: f32, offset: f32| {
            let n = shape.iter().product::<u64>() as usize;
            tensors.push((format!("{p}{name}"), shape, rand(n, scale, offset)));
        };
        let (h, q, kv, i) = (hidden as u64, q as u64, kv as u64, inter as u64);
        put("input_layernorm.weight", vec![h], 0.2, 1.0);
        put("post_attention_layernorm.weight", vec![h], 0.2, 1.0);
        put("self_attn.q_proj.weight", vec![q, h], 0.3, 0.0);
        put("self_attn.k_proj.weight", vec![kv, h], 0.3, 0.0);
        put("self_attn.v_proj.weight", vec![kv, h], 0.3, 0.0);
        put("self_attn.o_proj.weight", vec![h, q], 0.2, 0.0);
        put("mlp.gate_proj.weight", vec![i, h], 0.3, 0.0);
        put("mlp.up_proj.weight", vec![i, h], 0.3, 0.0);
        put("mlp.down_proj.weight", vec![h, i], 0.2, 0.0);
        if family == TinyFamily::Qwen2 {
            put("self_attn.q_proj.bias", vec![q], 0.2, 0.0);
            put("self_attn.k_proj.bias", vec![kv], 0.2, 0.0);
            put("self_attn.v_proj.bias", vec![kv], 0.2, 0.0);
        }
        if family == TinyFamily::Qwen3 {
            put("self_attn.q_norm.weight", vec![head_dim as u64], 0.2, 1.0);
            put("self_attn.k_norm.weight", vec![head_dim as u64], 0.2, 1.0);
        }
    }
    let decl: Vec<(String, DType, Vec<u64>)> =
        tensors.iter().map(|(n, s, _)| (n.clone(), DType::BF16, s.clone())).collect();
    let mut w = SafetensorsWriter::create(&dir.join("model.safetensors"), &decl, &BTreeMap::new()).unwrap();
    for (n, _, v) in &tensors {
        w.write_f32(n, v).unwrap();
    }
    w.finish().unwrap();
    dir.to_path_buf()
}

/// Head of the Apache-2.0 text (enough for license identification in tests).
pub const APACHE_LICENSE_HEAD: &str = "\n                                 Apache License\n                           Version 2.0, January 2004\n                        http://www.apache.org/licenses/\n\n   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION\n\n   1. Definitions.\n\n      \"License\" shall mean the terms and conditions for use, reproduction,\n      and distribution as defined by Sections 1 through 9 of this document.\n\n   2. Grant of Copyright License. Subject to the terms and conditions of\n      this License, each Contributor hereby grants to You a perpetual,\n      worldwide, non-exclusive, no-charge, royalty-free, irrevocable\n      copyright license to reproduce, prepare Derivative Works of,\n\n   3. Grant of Patent License.\n\n   4. Redistribution. You may reproduce and distribute copies of the\n";
