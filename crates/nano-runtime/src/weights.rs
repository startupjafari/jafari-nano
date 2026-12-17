//! Weights: loading by name from any [`TensorSource`], decoding into the kernels' layouts,
//! and the first version of Virtual Tensor Memory (ТЗ-3 §15): decoder layers are decoded
//! lazily on first use and, under a byte budget, evicted least-recently-used and decoded
//! again on demand.
//!
//! Embeddings, the final norm and `lm_head` are *resident* (loaded at open, never evicted);
//! the budget applies to decoder layers, which hold almost all parameters of a deep model.
//! A forward pass walks layers 0..L in order, so with a budget below the full model LRU
//! evicts every layer once per pass (the cyclic worst case of LRU): the budget trades
//! decode time for memory, and the stats below make that cost visible.

use crate::config::{Arch, ModelConfig};
use nano_core::{NanoError, NanoResult};
use nano_kernels::{Exec, Format, Matrix, MatrixBuilder};
use nano_tensor::{DType, TensorInfo, TensorSource};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Rows read from the source per block while decoding (bounds the transient f32 buffer).
const READ_BLOCK_ELEMS: usize = 4 << 20;

/// How weights are stored in memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightMode {
    /// bf16 when the source tensor is bf16 (lossless), f32 otherwise (e.g. decoded codec
    /// output) — never adds rounding to what the source holds.
    Auto,
    /// Convert every matrix to this format (bf16 rounds f32 sources; q8/q4 quantize).
    Uniform(Format),
}

impl WeightMode {
    pub fn parse(s: &str) -> NanoResult<Self> {
        if s == "auto" { Ok(WeightMode::Auto) } else { Format::parse(s).map(WeightMode::Uniform) }
    }

    pub fn name(self) -> String {
        match self {
            WeightMode::Auto => "auto".into(),
            WeightMode::Uniform(f) => f.name(),
        }
    }

    fn format_for(self, dtype: DType) -> Format {
        match self {
            WeightMode::Auto if dtype == DType::BF16 => Format::Bf16,
            WeightMode::Auto => Format::F32,
            WeightMode::Uniform(f) => f,
        }
    }
}

/// Supplies matrices already in a kernel layout, bypassing "decode to f32, then convert".
///
/// The `.jng` loader ([`crate::jng`]) implements it to repack compressed tensors whose
/// codes the kernels can execute directly (symmetric 4/8-bit `rtn` with a kernel group
/// size) bit-exactly, so they stay compressed in RAM and use the fused int4/int8 kernels.
pub trait NativeWeights: Send + Sync + std::fmt::Debug {
    /// `Some(matrix)` to use as is for `name` (`[rows, cols]`), `None` to decode normally.
    fn matrix(&self, name: &str, rows: usize, cols: usize) -> NanoResult<Option<Matrix>>;
    /// Storage format `matrix` would return for `name` (metadata only, for planning).
    fn planned_format(&self, name: &str) -> Option<Format>;
}

/// Options for [`crate::Model::load`].
#[derive(Debug, Clone)]
pub struct LoadOptions {
    /// Format of decoder-layer matrices.
    pub weights: WeightMode,
    /// Format of the embedding table and `lm_head`. `None`: same as `weights` for f32/bf16,
    /// `Auto` when `weights` is quantized (embeddings are looked up row by row and the
    /// output head is quality-sensitive, so they are not quantized unless asked).
    pub embeddings: Option<WeightMode>,
    /// Byte budget for decoder layers (`None` = keep every layer once loaded).
    pub layer_budget_bytes: Option<u64>,
    /// Worker threads (0 = physical cores, `nano_kernels::default_threads`).
    pub threads: usize,
    /// Kernel path (`None` = best available).
    pub isa: Option<nano_kernels::Isa>,
    /// Matrices supplied in a kernel layout (e.g. repacked from `.jng`); they take
    /// precedence over `weights` / `embeddings` for the tensors they cover.
    pub native: Option<Arc<dyn NativeWeights>>,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            weights: WeightMode::Auto,
            embeddings: None,
            layer_budget_bytes: None,
            threads: 0,
            isa: None,
            native: None,
        }
    }
}

/// A linear layer `y = W x (+ b)` with the checkpoint name of `W`.
#[derive(Debug)]
pub struct Linear {
    pub name: String,
    pub w: Matrix,
    pub b: Option<Vec<f32>>,
}

impl Linear {
    /// `[n, in] → [n, out]`.
    pub fn forward(&self, exec: &Exec, x: &[f32], n: usize) -> NanoResult<Vec<f32>> {
        self.forward_with(&self.w, exec, x, n)
    }

    /// Like [`Self::forward`] with another weight matrix of the same shape (a patch).
    pub fn forward_with(&self, w: &Matrix, exec: &Exec, x: &[f32], n: usize) -> NanoResult<Vec<f32>> {
        let mut y = vec![0f32; n * w.rows()];
        w.matmul(exec, x, n, &mut y)?;
        if let Some(b) = &self.b {
            for row in y.chunks_exact_mut(b.len()) {
                row.iter_mut().zip(b).for_each(|(v, bi)| *v += bi);
            }
        }
        Ok(y)
    }

    fn bytes(&self) -> usize {
        self.w.bytes() + self.b.as_ref().map_or(0, |b| 4 * b.len())
    }
}

/// One decoder layer.
#[derive(Debug)]
pub struct LayerWeights {
    pub input_norm: Vec<f32>,
    pub post_attention_norm: Vec<f32>,
    pub q: Linear,
    pub k: Linear,
    pub v: Linear,
    pub o: Linear,
    /// Qwen3: RMSNorm over each head of q and k, before RoPE.
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    pub gate: Linear,
    pub up: Linear,
    pub down: Linear,
}

impl LayerWeights {
    pub fn bytes(&self) -> usize {
        let norms = 4
            * (self.input_norm.len()
                + self.post_attention_norm.len()
                + self.q_norm.as_ref().map_or(0, Vec::len)
                + self.k_norm.as_ref().map_or(0, Vec::len));
        norms
            + [&self.q, &self.k, &self.v, &self.o, &self.gate, &self.up, &self.down]
                .iter()
                .map(|l| l.bytes())
                .sum::<usize>()
    }
}

/// Weights that stay in memory for the model's lifetime.
#[derive(Debug)]
pub struct Resident {
    pub embed: Arc<Matrix>,
    /// `lm_head`; the same `Arc` as `embed` when embeddings are tied.
    pub lm_head: Arc<Matrix>,
    pub lm_head_name: String,
    pub final_norm: Vec<f32>,
}

impl Resident {
    pub fn bytes(&self) -> usize {
        let head = if Arc::ptr_eq(&self.embed, &self.lm_head) { 0 } else { self.lm_head.bytes() };
        self.embed.bytes() + head + 4 * self.final_norm.len()
    }
}

/// Memory counters of the layer store.
#[derive(Debug, Clone, Copy, Default, PartialEq, serde::Serialize)]
pub struct MemStats {
    pub resident_bytes: u64,
    /// Bytes of decoder layers currently in memory.
    pub layer_bytes: u64,
    /// Largest `layer_bytes` seen.
    pub peak_layer_bytes: u64,
    /// Size of all decoder layers in the chosen formats (what "no budget" would hold).
    pub all_layers_bytes: u64,
    pub layer_loads: u64,
    pub layer_evictions: u64,
    /// Wall time spent reading and decoding layers.
    pub decode_seconds: f64,
}

#[derive(Debug)]
struct Slots {
    layers: Vec<Option<Arc<LayerWeights>>>,
    last_use: Vec<u64>,
    tick: u64,
    stats: MemStats,
}

/// Decoder layers, loaded lazily and evicted LRU under a budget.
pub struct WeightStore {
    source: Arc<dyn TensorSource>,
    infos: HashMap<String, TensorInfo>,
    cfg: ModelConfig,
    mode: WeightMode,
    budget: Option<u64>,
    native: Option<Arc<dyn NativeWeights>>,
    slots: Mutex<Slots>,
}

impl std::fmt::Debug for WeightStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WeightStore").field("mode", &self.mode).field("budget", &self.budget).finish_non_exhaustive()
    }
}

fn layer_prefix(i: usize) -> String {
    format!("model.layers.{i}.")
}

impl WeightStore {
    /// Validate every expected tensor's presence and shape, load the resident weights,
    /// and check that the budget can hold the largest layer.
    pub fn open(source: Arc<dyn TensorSource>, cfg: &ModelConfig, opts: &LoadOptions) -> NanoResult<(Self, Resident)> {
        let infos: HashMap<String, TensorInfo> =
            source.tensor_infos().into_iter().map(|t| (t.name.clone(), t)).collect();
        let store = Self {
            source,
            infos,
            cfg: cfg.clone(),
            mode: opts.weights,
            budget: opts.layer_budget_bytes,
            native: opts.native.clone(),
            slots: Mutex::new(Slots {
                layers: (0..cfg.layers).map(|_| None).collect(),
                last_use: vec![0; cfg.layers],
                tick: 0,
                stats: MemStats::default(),
            }),
        };
        let mut all = 0u64;
        let mut largest = 0u64;
        for i in 0..cfg.layers {
            let b = store.layer_bytes_planned(i)?;
            all += b;
            largest = largest.max(b);
        }
        if let Some(budget) = store.budget
            && budget < largest
        {
            return Err(NanoError::ResourceExhausted(format!(
                "layer budget {budget} B is below the largest decoder layer ({largest} B)"
            )));
        }
        let emb_mode = opts.embeddings.unwrap_or(match opts.weights {
            WeightMode::Uniform(Format::Q8 { .. } | Format::Q4 { .. }) => WeightMode::Auto,
            m => m,
        });
        let embed_name = "model.embed_tokens.weight";
        let embed = Arc::new(store.matrix(embed_name, cfg.vocab, cfg.hidden, emb_mode)?);
        // Tied embeddings follow HF semantics (the head *is* the embedding table), even when
        // the checkpoint also stores a copy as `lm_head.weight` (Qwen3-0.6B does: 297 MiB).
        let (lm_head, lm_head_name) = if cfg.tie_embeddings {
            (embed.clone(), embed_name.to_string())
        } else if store.infos.contains_key("lm_head.weight") {
            (Arc::new(store.matrix("lm_head.weight", cfg.vocab, cfg.hidden, emb_mode)?), "lm_head.weight".to_string())
        } else {
            return Err(NanoError::Integrity("lm_head.weight is missing and embeddings are not tied".into()));
        };
        let resident =
            Resident { embed, lm_head, lm_head_name, final_norm: store.vector("model.norm.weight", cfg.hidden)? };
        {
            let mut s = store.lock();
            s.stats.resident_bytes = resident.bytes() as u64;
            s.stats.all_layers_bytes = all;
        }
        Ok((store, resident))
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Slots> {
        // A panic while holding the lock cannot leave the slots inconsistent (each update is
        // a single assignment), so a poisoned lock is still usable.
        self.slots.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn stats(&self) -> MemStats {
        self.lock().stats
    }

    pub fn source(&self) -> &Arc<dyn TensorSource> {
        &self.source
    }

    fn info(&self, name: &str) -> NanoResult<&TensorInfo> {
        self.infos.get(name).ok_or_else(|| NanoError::Integrity(format!("checkpoint has no tensor {name}")))
    }

    fn check_shape(&self, name: &str, want: &[usize]) -> NanoResult<&TensorInfo> {
        let info = self.info(name)?;
        let want64: Vec<u64> = want.iter().map(|&d| d as u64).collect();
        if info.shape != want64 {
            return Err(NanoError::Integrity(format!("{name}: shape {:?}, expected {want64:?}", info.shape)));
        }
        if !info.dtype.is_float() {
            return Err(NanoError::Integrity(format!("{name}: dtype {:?} is not floating point", info.dtype)));
        }
        Ok(info)
    }

    /// Decode `name` (`[rows, cols]`) into a matrix, reading row blocks.
    fn matrix(&self, name: &str, rows: usize, cols: usize, mode: WeightMode) -> NanoResult<Matrix> {
        let info = self.check_shape(name, &[rows, cols])?;
        if let Some(native) = &self.native
            && let Some(m) = native.matrix(name, rows, cols)?
        {
            if m.rows() != rows || m.cols() != cols {
                return Err(NanoError::Integrity(format!("{name}: native matrix {}×{}", m.rows(), m.cols())));
            }
            return Ok(m);
        }
        let format = mode.format_for(info.dtype);
        let mut b = MatrixBuilder::new(rows, cols, format).map_err(|e| match e {
            NanoError::Unsupported(m) => NanoError::Unsupported(format!("{name}: {m}")),
            other => other,
        })?;
        let block = (READ_BLOCK_ELEMS / cols.max(1)).max(1);
        let mut r = 0;
        while r < rows {
            let take = block.min(rows - r);
            let vals = self.source.read_rows_f32(name, r as u64, take as u64)?;
            if vals.len() != take * cols {
                return Err(NanoError::Integrity(format!("{name}: source returned {} values", vals.len())));
            }
            b.push_rows(&vals).map_err(|e| NanoError::Integrity(format!("{name}: {e}")))?;
            r += take;
        }
        b.finish()
    }

    fn vector(&self, name: &str, len: usize) -> NanoResult<Vec<f32>> {
        self.check_shape(name, &[len])?;
        let v = self.source.read_f32(name)?;
        if v.len() != len {
            return Err(NanoError::Integrity(format!("{name}: source returned {} values", v.len())));
        }
        Ok(v)
    }

    fn optional_vector(&self, name: &str, len: usize) -> NanoResult<Option<Vec<f32>>> {
        if self.infos.contains_key(name) { self.vector(name, len).map(Some) } else { Ok(None) }
    }

    fn linear(&self, name: &str, out: usize, inp: usize) -> NanoResult<Linear> {
        let w_name = format!("{name}.weight");
        let w = self.matrix(&w_name, out, inp, self.mode)?;
        let b = self.optional_vector(&format!("{name}.bias"), out)?;
        Ok(Linear { name: w_name, w, b })
    }

    /// The seven projections of a layer: (suffix, out, in).
    fn projections(&self) -> [(&'static str, usize, usize); 7] {
        let c = &self.cfg;
        [
            ("self_attn.q_proj", c.q_dim(), c.hidden),
            ("self_attn.k_proj", c.kv_dim(), c.hidden),
            ("self_attn.v_proj", c.kv_dim(), c.hidden),
            ("self_attn.o_proj", c.hidden, c.q_dim()),
            ("mlp.gate_proj", c.intermediate, c.hidden),
            ("mlp.up_proj", c.intermediate, c.hidden),
            ("mlp.down_proj", c.hidden, c.intermediate),
        ]
    }

    /// Bytes layer `i` will occupy, from tensor metadata only (also validates shapes).
    fn layer_bytes_planned(&self, i: usize) -> NanoResult<u64> {
        let p = layer_prefix(i);
        let c = &self.cfg;
        let mut total = 4 * 2 * c.hidden as u64;
        for (suffix, out, inp) in self.projections() {
            let name = format!("{p}{suffix}.weight");
            let info = self.check_shape(&name, &[out, inp])?;
            let f = self
                .native
                .as_ref()
                .and_then(|n| n.planned_format(&name))
                .unwrap_or_else(|| self.mode.format_for(info.dtype));
            f.check_cols(inp).map_err(|e| NanoError::Unsupported(format!("{p}{suffix}: {e}")))?;
            total += f.bytes(out, inp) as u64;
            if self.infos.contains_key(&format!("{p}{suffix}.bias")) {
                total += 4 * out as u64;
            }
        }
        self.check_shape(&format!("{p}input_layernorm.weight"), &[c.hidden])?;
        self.check_shape(&format!("{p}post_attention_layernorm.weight"), &[c.hidden])?;
        if c.arch == Arch::Qwen3 {
            self.check_shape(&format!("{p}self_attn.q_norm.weight"), &[c.head_dim])?;
            self.check_shape(&format!("{p}self_attn.k_norm.weight"), &[c.head_dim])?;
            total += 4 * 2 * c.head_dim as u64;
        }
        Ok(total)
    }

    fn decode_layer(&self, i: usize) -> NanoResult<LayerWeights> {
        let p = layer_prefix(i);
        let c = &self.cfg;
        let [q, k, v, o, gate, up, down] = self.projections().map(|(s, out, inp)| (format!("{p}{s}"), out, inp));
        let (q_norm, k_norm) = if c.arch == Arch::Qwen3 {
            (
                Some(self.vector(&format!("{p}self_attn.q_norm.weight"), c.head_dim)?),
                Some(self.vector(&format!("{p}self_attn.k_norm.weight"), c.head_dim)?),
            )
        } else {
            (None, None)
        };
        Ok(LayerWeights {
            input_norm: self.vector(&format!("{p}input_layernorm.weight"), c.hidden)?,
            post_attention_norm: self.vector(&format!("{p}post_attention_layernorm.weight"), c.hidden)?,
            q: self.linear(&q.0, q.1, q.2)?,
            k: self.linear(&k.0, k.1, k.2)?,
            v: self.linear(&v.0, v.1, v.2)?,
            o: self.linear(&o.0, o.1, o.2)?,
            q_norm,
            k_norm,
            gate: self.linear(&gate.0, gate.1, gate.2)?,
            up: self.linear(&up.0, up.1, up.2)?,
            down: self.linear(&down.0, down.1, down.2)?,
        })
    }

    /// Layer `i`, decoding it (and evicting LRU layers over the budget) if needed.
    pub fn layer(&self, i: usize) -> NanoResult<Arc<LayerWeights>> {
        if i >= self.cfg.layers {
            return Err(NanoError::InvalidInput(format!("layer {i} of {}", self.cfg.layers)));
        }
        let mut s = self.lock();
        s.tick += 1;
        let tick = s.tick;
        s.last_use[i] = tick;
        if let Some(l) = &s.layers[i] {
            return Ok(l.clone());
        }
        let started = Instant::now();
        let layer = Arc::new(self.decode_layer(i)?);
        s.stats.decode_seconds += started.elapsed().as_secs_f64();
        s.stats.layer_loads += 1;
        s.stats.layer_bytes += layer.bytes() as u64;
        s.layers[i] = Some(layer.clone());
        if let Some(budget) = self.budget {
            while s.stats.layer_bytes > budget {
                let victim =
                    (0..s.layers.len()).filter(|&j| j != i && s.layers[j].is_some()).min_by_key(|&j| s.last_use[j]);
                let Some(j) = victim else { break };
                if let Some(old) = s.layers[j].take() {
                    s.stats.layer_bytes -= old.bytes() as u64;
                    s.stats.layer_evictions += 1;
                }
            }
        }
        s.stats.peak_layer_bytes = s.stats.peak_layer_bytes.max(s.stats.layer_bytes);
        Ok(layer)
    }
}
