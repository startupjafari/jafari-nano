//! What the Jafari runtime needs to know about a safetensors directory or a `.jng` set
//! before loading it: the normalized architecture (refused with a reason when the runtime
//! does not run it), the presence and shape of every tensor it will read, the tokenizer and
//! chat template, and the memory the weights will take **in the runtime's representation**
//! (for `.jng`: the plan of `nano_runtime::jng` — repacked int4/int8 matrices at their
//! kernel size, everything else decoded to bf16/f32).
//!
//! Reading this costs the headers/index and a few small JSON files — never tensor data and
//! never the tokenizer itself — so it runs at import time (capabilities) and for every
//! compatibility report.

use super::chat::ChatFormat;
use nano_core::model::Confidence;
use nano_core::{Capability, Footprint, ModelFormat, NanoError, NanoResult, RuntimeFormatUsage, RuntimePlanSummary};
use nano_jng::{JngReader, SectionKind};
use nano_runtime::jng::{JngRunOptions, JngRunReport, TensorPlan};
use nano_runtime::{Arch, ModelConfig};
use nano_tensor::{DType, HfConfig, SafetensorsModel, TensorInfo, TensorSource};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Small model files (config, generation config, tokenizer config, chat template) above
/// this size are refused: real ones are kilobytes (Llama-3's tokenizer_config ≈ 50 KB).
const MAX_SMALL_FILE_BYTES: u64 = 16 << 20;
/// `tokenizer.json` limit, the same as `nano_runtime::Tokenizer` applies.
pub const MAX_TOKENIZER_BYTES: u64 = 128 << 20;
/// Tokens run per forward call during prefill: bounds activation memory and the time
/// between cancellation checks.
pub const PREFILL_CHUNK: u64 = 32;
/// `nano-runtime` reads matrices in row blocks of this many f32 elements (`weights.rs`).
const RUNTIME_READ_BLOCK_ELEMS: u64 = 4 << 20;
/// In-memory size of a parsed HF tokenizer relative to its `tokenizer.json` (vocabulary
/// and merges as hash maps of owned strings; ≈ 3–4× measured on SmolLM2 and Qwen2.5).
const TOKENIZER_MEMORY_FACTOR: u64 = 4;
/// `nano_genome::raw::CODEC` (nano-genome is not a runtime dependency of this crate; a
/// test checks the name).
pub const RAW_CODEC: &str = "raw";
/// The Jafari runtime keeps its KV cache in f32.
pub const KV_ELEM_BYTES: u64 = 4;
pub const KV_DTYPE: &str = "f32";
/// Runtime fixed overhead: worker thread stacks in use, allocator slack, RoPE tables.
const FIXED_OVERHEAD_BYTES: u64 = 16 << 20;

/// A model's files: a safetensors directory or a `.jng` set.
pub enum Container {
    Dir { dir: PathBuf, st: SafetensorsModel },
    Jng(Arc<JngReader>),
}

impl std::fmt::Debug for Container {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Container::Dir { dir, .. } => write!(f, "Container::Dir({})", dir.display()),
            Container::Jng(r) => write!(f, "Container::Jng({:?})", r.volume_paths().first()),
        }
    }
}

impl Container {
    pub fn open(format: ModelFormat, path: &Path) -> NanoResult<Container> {
        match format {
            ModelFormat::Safetensors => {
                let dir = if path.is_dir() { path.to_path_buf() } else { path.parent().unwrap_or(path).to_path_buf() };
                let st = SafetensorsModel::open(&dir)?;
                Ok(Container::Dir { dir, st })
            }
            ModelFormat::Jng => Ok(Container::Jng(Arc::new(JngReader::open(path)?))),
            other => Err(NanoError::Unsupported(format!("the Jafari runtime does not read {} models", other.as_str()))),
        }
    }

    pub fn tensor_infos(&self) -> Vec<TensorInfo> {
        match self {
            Container::Dir { st, .. } => st.tensors().to_vec(),
            Container::Jng(r) => r.tensor_infos(),
        }
    }

    /// The weights as a tensor source for `nano_runtime::Model::load`.
    pub fn source(&self) -> NanoResult<Arc<dyn TensorSource>> {
        match self {
            // A second handle: `SafetensorsModel` keeps its own file handles.
            Container::Dir { dir, .. } => Ok(Arc::new(SafetensorsModel::open(dir)?) as Arc<dyn TensorSource>),
            Container::Jng(r) => Ok(Arc::new(JngRows::new(r.clone())) as Arc<dyn TensorSource>),
        }
    }

    fn section_kind(name: &str) -> SectionKind {
        if name == "config.json" || name == "generation_config.json" {
            SectionKind::ARCHITECTURE
        } else {
            SectionKind::TOKENIZER
        }
    }

    /// Size of a model file, if present.
    pub fn file_len(&self, name: &str) -> Option<u64> {
        match self {
            Container::Dir { dir, .. } => {
                std::fs::metadata(dir.join(name)).ok().filter(|m| m.is_file()).map(|m| m.len())
            }
            Container::Jng(r) => {
                let kind = Self::section_kind(name);
                r.sections().into_iter().find(|s| s.kind == kind && s.name.as_deref() == Some(name)).map(|s| s.bytes)
            }
        }
    }

    /// A model file's bytes (`None` when absent), refusing files above `limit`.
    pub fn file(&self, name: &str, limit: u64) -> NanoResult<Option<Vec<u8>>> {
        let Some(len) = self.file_len(name) else { return Ok(None) };
        if len > limit {
            return Err(NanoError::ResourceExhausted(format!("{name}: {len} bytes (limit {limit})")));
        }
        match self {
            Container::Dir { dir, .. } => Ok(Some(std::fs::read(dir.join(name))?)),
            Container::Jng(r) => r.read_section(Self::section_kind(name), Some(name)),
        }
    }

    fn json(&self, name: &str) -> NanoResult<Option<Value>> {
        match self.file(name, MAX_SMALL_FILE_BYTES)? {
            None => Ok(None),
            Some(b) => serde_json::from_slice(&b).map(Some).map_err(|e| NanoError::Integrity(format!("{name}: {e}"))),
        }
    }

    /// The run-time plan of a `.jng` set (index and `config.json` only): which matrices
    /// are repacked into the kernels' int4/int8 layouts and which are decoded.
    fn jng_plan(&self) -> NanoResult<Option<JngRunReport>> {
        let Container::Jng(r) = self else { return Ok(None) };
        Ok(Some(nano_runtime::jng::plan_reader(r, &JngRunOptions::default())?.1))
    }
}

/// `JngReader` as a plain row source (every tensor decoded to f32 on read). The runtime
/// loads `.jng` sets through `nano_runtime::jng::open_reader` instead (exact repack, bounded
/// decoding); this source stays for callers that want the decoded floats.
/// The runtime reads matrices in row blocks;
/// `JngReader` decodes a non-`raw` tensor whole for every row-block read, so an embedding
/// table of 7 blocks would be decoded 7 times. The last decoded tensor is kept and sliced
/// instead (memory: one decoded tensor, already counted in the load peak).
pub struct JngRows {
    reader: Arc<JngReader>,
    last: std::sync::Mutex<Option<(String, Arc<Vec<f32>>)>>,
}

impl std::fmt::Debug for JngRows {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("JngRows").field("tensors", &self.reader.tensor_count()).finish_non_exhaustive()
    }
}

impl JngRows {
    pub fn new(reader: Arc<JngReader>) -> Self {
        Self { reader, last: std::sync::Mutex::new(None) }
    }

    /// Whether a decoded tensor is held (it is released after its last row block).
    pub fn holds_decoded(&self) -> bool {
        self.last.lock().unwrap_or_else(|e| e.into_inner()).is_some()
    }

    fn decoded(&self, name: &str) -> NanoResult<Arc<Vec<f32>>> {
        let mut last = self.last.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((n, v)) = last.as_ref()
            && n == name
        {
            return Ok(v.clone());
        }
        *last = None; // free the previous tensor before decoding the next
        let v = Arc::new(self.reader.decode_f32(name)?);
        *last = Some((name.to_string(), v.clone()));
        Ok(v)
    }
}

impl TensorSource for JngRows {
    fn tensor_infos(&self) -> Vec<TensorInfo> {
        self.reader.tensor_infos()
    }
    fn info(&self, name: &str) -> NanoResult<TensorInfo> {
        self.reader.info(name)
    }
    fn read_f32(&self, name: &str) -> NanoResult<Vec<f32>> {
        self.reader.read_f32(name)
    }
    fn read_rows_f32(&self, name: &str, row_start: u64, rows: u64) -> NanoResult<Vec<f32>> {
        let meta = self.reader.tensor(name)?;
        if meta.codec == RAW_CODEC && meta.corrections == 0 {
            // Positioned read of just these rows.
            return self.reader.read_rows_f32(name, row_start, rows);
        }
        let cols =
            if meta.shape.len() >= 2 { nano_tensor::numel(&meta.shape[1..]) } else { nano_tensor::numel(&meta.shape) };
        let v = self.decoded(name)?;
        let (a, b) = (row_start.saturating_mul(cols), row_start.saturating_add(rows).saturating_mul(cols));
        if b > v.len() as u64 || a > b {
            return Err(NanoError::InvalidInput(format!("rows {row_start}+{rows} out of range in {name}")));
        }
        let out = v[a as usize..b as usize].to_vec();
        if b == v.len() as u64 {
            // The runtime reads a tensor's row blocks in order: after the last one the decoded
            // copy is not needed (the model keeps its source for its whole life).
            drop(v);
            let mut last = self.last.lock().unwrap_or_else(|e| e.into_inner());
            if last.as_ref().is_some_and(|(n, _)| n == name) {
                *last = None;
            }
        }
        Ok(out)
    }
}

/// The model's tokenizer configuration, generation config and chat template.
#[derive(Debug, Clone, Default)]
pub struct TextConfig {
    pub tokenizer_config: Option<Value>,
    pub generation_config: Option<Value>,
    pub chat_template: Option<String>,
}

impl TextConfig {
    pub fn read(c: &Container) -> NanoResult<TextConfig> {
        let tokenizer_config = c.json("tokenizer_config.json")?;
        let generation_config = c.json("generation_config.json")?;
        // Newer checkpoints keep the template in its own file; older ones in tokenizer_config
        // (a string, or a list of named templates).
        let chat_template = match c.file("chat_template.jinja", MAX_SMALL_FILE_BYTES)? {
            Some(b) => Some(String::from_utf8_lossy(&b).into_owned()),
            None => c
                .json("chat_template.json")?
                .and_then(|v| v.get("chat_template").and_then(Value::as_str).map(str::to_string))
                .or_else(|| tokenizer_config.as_ref().and_then(template_of)),
        };
        Ok(TextConfig { tokenizer_config, generation_config, chat_template })
    }

    /// `eos_token_id` of `generation_config.json` (number or list).
    pub fn generation_eos(&self) -> Vec<u32> {
        ids(self.generation_config.as_ref().and_then(|g| g.get("eos_token_id")))
    }

    /// The `eos_token` text of `tokenizer_config.json` (string or `{content}`).
    pub fn eos_token(&self) -> Option<String> {
        let v = self.tokenizer_config.as_ref()?.get("eos_token")?;
        v.as_str().or_else(|| v.get("content").and_then(Value::as_str)).map(str::to_string)
    }
}

fn template_of(tc: &Value) -> Option<String> {
    match tc.get("chat_template")? {
        Value::String(s) => Some(s.clone()),
        Value::Array(list) => list
            .iter()
            .find(|t| t.get("name").and_then(Value::as_str) == Some("default"))
            .and_then(|t| t.get("template").and_then(Value::as_str))
            .map(str::to_string),
        _ => None,
    }
}

fn ids(v: Option<&Value>) -> Vec<u32> {
    match v {
        Some(Value::Number(n)) => n.as_u64().and_then(|x| u32::try_from(x).ok()).into_iter().collect(),
        Some(Value::Array(a)) => a.iter().filter_map(|x| x.as_u64().and_then(|x| u32::try_from(x).ok())).collect(),
        _ => Vec::new(),
    }
}

/// Everything known about a runnable model before loading it.
#[derive(Debug, Clone)]
pub struct Probe {
    pub cfg: ModelConfig,
    /// `Ok(None)`: no chat template (completion only); `Err`: a template that is not rendered.
    pub chat: Result<Option<ChatFormat>, String>,
    /// Weights in the runtime's representation (`WeightMode::Auto`: bf16 stays bf16, other
    /// float dtypes become f32; tied `lm_head` is not a second copy).
    pub weights_bytes: u64,
    /// Extra peak memory while loading (row-block buffers; the largest whole-tensor decode
    /// of a `.jng` matrix that is not repacked).
    pub transient_load_bytes: u64,
    pub tokenizer_json_bytes: u64,
    /// `.jng` codecs of matrices decoded to floats at load (not repacked).
    pub decoded_codecs: Vec<String>,
    pub is_jng: bool,
    /// `.jng`: the runtime plan — per tensor, the representation in RAM (native `q4gN` /
    /// `q8gN` or decoded `bf16`/`f32`) and its bytes.
    pub jng: Option<JngRunReport>,
    /// Float checkpoints: run-time format → (tensors, bytes) of the weights the runtime reads.
    pub float_formats: BTreeMap<String, (u64, u64)>,
}

impl Probe {
    pub fn run(c: &Container) -> NanoResult<Probe> {
        let cfg_bytes = c
            .file("config.json", MAX_SMALL_FILE_BYTES)?
            .ok_or_else(|| NanoError::Unsupported("the model has no config.json".into()))?;
        let text = String::from_utf8(cfg_bytes).map_err(|_| NanoError::Integrity("config.json is not UTF-8".into()))?;
        let hf = HfConfig::from_json(&text).map_err(|e| NanoError::Integrity(e.to_string()))?;
        let cfg = ModelConfig::from_hf(&hf)?;
        let tokenizer_json_bytes = c.file_len("tokenizer.json").ok_or_else(|| {
            NanoError::Unsupported(
                "the model has no tokenizer.json (the Jafari runtime does not read sentencepiece-only tokenizers)"
                    .into(),
            )
        })?;
        if tokenizer_json_bytes > MAX_TOKENIZER_BYTES {
            return Err(NanoError::ResourceExhausted(format!("tokenizer.json: {tokenizer_json_bytes} bytes")));
        }
        let infos: HashMap<String, TensorInfo> = c.tensor_infos().into_iter().map(|t| (t.name.clone(), t)).collect();
        let mut float_formats = BTreeMap::new();
        let mut weights_bytes = runtime_weight_bytes(&cfg, &infos, &mut float_formats)?;
        let largest_matrix = infos.values().filter(|t| t.shape.len() == 2).map(TensorInfo::numel).max().unwrap_or(0);
        // Row-block f32 buffer + the source bytes of that block.
        let block = largest_matrix.min(RUNTIME_READ_BLOCK_ELEMS);
        let mut transient_load_bytes = block * 4 + block * 4;
        let jng = c.jng_plan()?;
        let mut decoded_codecs: Vec<String> = Vec::new();
        if let Some(plan) = &jng {
            // What the runtime will really hold: repacked matrices at their kernel size.
            weights_bytes = plan.runtime_weight_bytes;
            // A matrix that is not repacked is decoded whole (f32) once.
            transient_load_bytes += plan.peak_bytes.saturating_sub(plan.runtime_weight_bytes);
            for t in plan.tensors.iter().filter(|t| is_decoded_matrix(t)) {
                if !decoded_codecs.contains(&t.codec) {
                    decoded_codecs.push(t.codec.clone());
                }
            }
        }
        let text_cfg = TextConfig::read(c)?;
        let chat = ChatFormat::detect(text_cfg.chat_template.as_deref());
        Ok(Probe {
            cfg,
            chat,
            weights_bytes,
            transient_load_bytes,
            tokenizer_json_bytes,
            decoded_codecs,
            is_jng: matches!(c, Container::Jng(_)),
            jng,
            float_formats,
        })
    }

    /// The runtime's representation of the weights, for the compatibility report: per
    /// format the tensors and bytes in RAM, what stays compressed (native kernel formats)
    /// and what is decoded, and the KV cache per token (f32 on this runtime).
    pub fn runtime_plan(&self) -> RuntimePlanSummary {
        let usage = |m: BTreeMap<String, (u64, u64)>| -> Vec<RuntimeFormatUsage> {
            m.into_iter().map(|(format, (tensors, bytes))| RuntimeFormatUsage { format, tensors, bytes }).collect()
        };
        match &self.jng {
            Some(plan) => {
                let mut formats: BTreeMap<String, (u64, u64)> = BTreeMap::new();
                for t in plan.tensors.iter().filter(|t| t.runtime_bytes > 0) {
                    let e = formats.entry(t.runtime.clone()).or_default();
                    e.0 += 1;
                    e.1 += t.runtime_bytes;
                }
                RuntimePlanSummary {
                    weights_bytes: plan.runtime_weight_bytes,
                    native_tensors: plan.native_tensors as u64,
                    decoded_tensors: plan.decoded_tensors as u64,
                    decoded_codecs: self.decoded_codecs.clone(),
                    formats: usage(formats),
                    peak_load_bytes: Some(plan.peak_bytes),
                    kv_bytes_per_token: self.kv_bytes_per_token(),
                    kv_dtype: KV_DTYPE.into(),
                }
            }
            None => RuntimePlanSummary {
                weights_bytes: self.weights_bytes,
                native_tensors: 0,
                decoded_tensors: 0,
                decoded_codecs: Vec::new(),
                formats: usage(self.float_formats.clone()),
                peak_load_bytes: None,
                kv_bytes_per_token: self.kv_bytes_per_token(),
                kv_dtype: KV_DTYPE.into(),
            },
        }
    }

    /// Capabilities this model has on the Jafari runtime.
    pub fn capabilities(&self) -> Vec<Capability> {
        let mut caps = vec![Capability::Completion, Capability::Streaming, Capability::Tokenize];
        if matches!(self.chat, Ok(Some(_))) {
            caps.insert(0, Capability::Chat);
        }
        caps
    }

    /// f32 KV cache bytes per token, all layers (keys and values).
    pub fn kv_bytes_per_token(&self) -> u64 {
        2 * self.cfg.layers as u64 * self.cfg.kv_dim() as u64 * KV_ELEM_BYTES
    }

    /// Memory to run with `context` tokens of KV cache.
    pub fn footprint(&self, context: u64) -> Footprint {
        let c = &self.cfg;
        let (h, q, kv, i, v) =
            (c.hidden as u64, c.q_dim() as u64, c.kv_dim() as u64, c.intermediate as u64, c.vocab as u64);
        // One prefill chunk of activations (x, norms, q/k/v, attention, MLP gate/up/down),
        // per-head attention scores, the logits row and the sampler's sorted candidates
        // (u32 + f32 + f64 per vocabulary entry).
        let activations = PREFILL_CHUNK * (4 * h + 2 * q + 2 * kv + 3 * i) * 4;
        let scores = PREFILL_CHUNK * c.heads as u64 * context * 4;
        let compute_bytes = activations + scores + v * (4 + 8 + 8);
        Footprint {
            weights_bytes: self.weights_bytes,
            kv_bytes: self.kv_bytes_per_token() * context,
            compute_bytes,
            overhead_bytes: self.tokenizer_json_bytes * TOKENIZER_MEMORY_FACTOR
                + FIXED_OVERHEAD_BYTES
                + self.transient_load_bytes,
            vram_bytes: 0,
            confidence: Some(Confidence::Estimated),
        }
    }
}

/// A matrix of the model held decoded (bf16/f32) rather than repacked.
pub fn is_decoded_matrix(t: &TensorPlan) -> bool {
    !t.native && t.runtime_bytes > 0 && t.runtime != "f32-vector"
}

/// Bytes of a `[rows, cols]` float matrix in the runtime's `Auto` representation.
fn matrix_bytes(t: &TensorInfo) -> u64 {
    let elem = if t.dtype == DType::BF16 { 2 } else { 4 };
    t.numel() * elem
}

/// Run-time format name of a float matrix (`bf16` stays `bf16`, other floats become `f32`).
fn matrix_format(t: &TensorInfo) -> &'static str {
    if t.dtype == DType::BF16 { "bf16" } else { "f32" }
}

/// Check every tensor the runtime will read (name, shape, float dtype) and sum their bytes
/// in the runtime's representation — the same rules as `nano_runtime::weights`. `formats`
/// gets (tensors, bytes) per run-time format.
fn runtime_weight_bytes(
    c: &ModelConfig,
    infos: &HashMap<String, TensorInfo>,
    formats: &mut BTreeMap<String, (u64, u64)>,
) -> NanoResult<u64> {
    let mut add = |format: &str, bytes: u64| {
        let e = formats.entry(format.to_string()).or_default();
        e.0 += 1;
        e.1 += bytes;
        bytes
    };
    let need = |name: &str, shape: &[usize]| -> NanoResult<&TensorInfo> {
        let t = infos.get(name).ok_or_else(|| NanoError::Integrity(format!("checkpoint has no tensor {name}")))?;
        let want: Vec<u64> = shape.iter().map(|&d| d as u64).collect();
        if t.shape != want {
            return Err(NanoError::Integrity(format!("{name}: shape {:?}, expected {want:?}", t.shape)));
        }
        if !t.dtype.is_float() {
            return Err(NanoError::Integrity(format!("{name}: dtype {:?} is not floating point", t.dtype)));
        }
        Ok(t)
    };
    let matrix = |t: &TensorInfo, add: &mut dyn FnMut(&str, u64) -> u64| add(matrix_format(t), matrix_bytes(t));
    let mut total = matrix(need("model.embed_tokens.weight", &[c.vocab, c.hidden])?, &mut add);
    if !c.tie_embeddings {
        total += matrix(need("lm_head.weight", &[c.vocab, c.hidden])?, &mut add);
    }
    total += add("f32-vector", 4 * need("model.norm.weight", &[c.hidden])?.numel());
    for l in 0..c.layers {
        let p = format!("model.layers.{l}.");
        for (s, out, inp) in [
            ("self_attn.q_proj", c.q_dim(), c.hidden),
            ("self_attn.k_proj", c.kv_dim(), c.hidden),
            ("self_attn.v_proj", c.kv_dim(), c.hidden),
            ("self_attn.o_proj", c.hidden, c.q_dim()),
            ("mlp.gate_proj", c.intermediate, c.hidden),
            ("mlp.up_proj", c.intermediate, c.hidden),
            ("mlp.down_proj", c.hidden, c.intermediate),
        ] {
            total += matrix(need(&format!("{p}{s}.weight"), &[out, inp])?, &mut add);
            if infos.contains_key(&format!("{p}{s}.bias")) {
                total += add("f32-vector", 4 * need(&format!("{p}{s}.bias"), &[out])?.numel());
            }
        }
        total += add("f32-vector", 4 * need(&format!("{p}input_layernorm.weight"), &[c.hidden])?.numel());
        total += add("f32-vector", 4 * need(&format!("{p}post_attention_layernorm.weight"), &[c.hidden])?.numel());
        if c.arch == Arch::Qwen3 {
            total += add("f32-vector", 4 * need(&format!("{p}self_attn.q_norm.weight"), &[c.head_dim])?.numel());
            total += add("f32-vector", 4 * need(&format!("{p}self_attn.k_norm.weight"), &[c.head_dim])?.numel());
        }
    }
    Ok(total)
}
