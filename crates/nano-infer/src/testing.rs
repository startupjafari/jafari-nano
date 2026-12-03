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
