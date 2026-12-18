//! The forward pass: embeddings → L × (RMSNorm → GQA attention with RoPE → residual →
//! RMSNorm → SwiGLU MLP → residual) → final RMSNorm → `lm_head`. Activations are f32.
//!
//! [`Model::forward`] returns the final *normalized* hidden states, not logits: a 512-token
//! window of a 152k-vocabulary model would need 311 MB of f32 logits, so callers turn
//! hidden rows into logits in blocks with [`Model::logits`].

use crate::config::ModelConfig;
use crate::weights::{LayerWeights, LoadOptions, MemStats, Resident, WeightStore};
use nano_core::{NanoError, NanoResult};
use nano_kernels::Exec;
use nano_tensor::{SafetensorsModel, TensorSource};
use std::path::Path;
use std::sync::Arc;

/// Receives intermediate activations during [`Model::forward`] (calibration, layer error).
pub trait Observer {
    /// Input `x` (`[n, cols]`) of the linear layers named `names` (full checkpoint weight
    /// names; q/k/v and gate/up share an input and arrive together). `layer` is `None` for
    /// `lm_head`.
    fn linear_input(
        &mut self,
        _exec: &Exec,
        _layer: Option<usize>,
        _names: &[&str],
        _x: &[f32],
        _n: usize,
    ) -> NanoResult<()> {
        Ok(())
    }

    /// Residual stream `h` (`[n, hidden]`) after decoder layer `layer`.
    fn hidden_state(&mut self, _layer: usize, _h: &[f32], _n: usize) -> NanoResult<()> {
        Ok(())
    }
}

/// Replaces one linear weight of one layer during [`Model::run_layers`] — used to measure
/// how sensitive the model output is to a perturbation of a single tensor without
/// reloading the model. `name` is the full checkpoint weight name; the bias (if any) is kept.
#[derive(Debug, Clone, Copy)]
pub struct LayerPatch<'a> {
    pub name: &'a str,
    pub w: &'a nano_kernels::Matrix,
}

/// Per-layer f32 key/value cache. `len` positions are valid in every layer.
#[derive(Debug, Clone)]
pub struct KvCache {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    len: usize,
    capacity: usize,
    kv_dim: usize,
}

impl KvCache {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Drop positions `len..` (prefix reuse, rollback).
    pub fn truncate(&mut self, len: usize) {
        let len = len.min(self.len);
        for l in self.k.iter_mut().chain(self.v.iter_mut()) {
            l.truncate(len * self.kv_dim);
        }
        self.len = len;
    }

    /// Bytes currently held.
    pub fn bytes(&self) -> usize {
        self.k.iter().chain(&self.v).map(|l| l.len() * 4).sum()
    }
}

/// RoPE inverse frequencies, computed like HF (`1 / θ^(2i/d)` in f32).
#[derive(Debug, Clone)]
struct Rope {
    inv_freq: Vec<f32>,
}

impl Rope {
    fn new(theta: f64, head_dim: usize) -> Self {
        let inv_freq = (0..head_dim / 2).map(|i| (1.0 / theta.powf((2 * i) as f64 / head_dim as f64)) as f32).collect();
        Self { inv_freq }
    }

    /// cos/sin tables `[n, head_dim/2]` for positions `p0 .. p0 + n`.
    fn tables(&self, p0: usize, n: usize) -> (Vec<f32>, Vec<f32>) {
        let half = self.inv_freq.len();
        let mut cos = Vec::with_capacity(n * half);
        let mut sin = Vec::with_capacity(n * half);
        for t in 0..n {
            let pos = (p0 + t) as f32;
            for &f in &self.inv_freq {
                // The angle is rounded to f32 as in HF; cos/sin of that angle are exact-ish.
                let a = f64::from(pos * f);
                cos.push(a.cos() as f32);
                sin.push(a.sin() as f32);
            }
        }
        (cos, sin)
    }

    /// Rotate-half RoPE on `x` (`[n, heads * head_dim]`) in place.
    fn apply(x: &mut [f32], n: usize, heads: usize, head_dim: usize, cos: &[f32], sin: &[f32]) {
        let half = head_dim / 2;
        for t in 0..n {
            let (c, s) = (&cos[t * half..(t + 1) * half], &sin[t * half..(t + 1) * half]);
            for h in 0..heads {
                let v = &mut x[(t * heads + h) * head_dim..(t * heads + h + 1) * head_dim];
                let (a, b) = v.split_at_mut(half);
                for i in 0..half {
                    let (x1, x2) = (a[i], b[i]);
                    a[i] = x1 * c[i] - x2 * s[i];
                    b[i] = x2 * c[i] + x1 * s[i];
                }
            }
        }
    }
}

/// RMSNorm of every `w.len()`-wide row of `x` into a new buffer.
pub(crate) fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut out = x.to_vec();
    rms_norm_in_place(&mut out, w, eps);
    out
}

fn rms_norm_in_place(x: &mut [f32], w: &[f32], eps: f32) {
    for row in x.chunks_exact_mut(w.len()) {
        let ms = row.iter().map(|v| v * v).sum::<f32>() / w.len() as f32;
        let r = 1.0 / (ms + eps).sqrt();
        row.iter_mut().zip(w).for_each(|(v, wi)| *v = *v * r * wi);
    }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// A loaded model.
#[derive(Debug)]
pub struct Model {
    cfg: ModelConfig,
    exec: Exec,
    store: WeightStore,
    resident: Resident,
    rope: Rope,
}

impl Model {
    /// Open a Hugging Face model directory (`config.json` + safetensors).
    pub fn open_dir(dir: &Path, opts: &LoadOptions) -> NanoResult<Self> {
        let cfg = ModelConfig::from_dir(dir)?;
        let source: Arc<dyn TensorSource> = Arc::new(SafetensorsModel::open(dir)?);
        Self::load(cfg, source, opts)
    }

    /// Load from any tensor source (safetensors, `.jng`, an in-memory decoded model, …).
    /// Tensors are looked up by their Hugging Face names.
    pub fn load(cfg: ModelConfig, source: Arc<dyn TensorSource>, opts: &LoadOptions) -> NanoResult<Self> {
        let exec = match opts.isa {
            Some(isa) => Exec::with_isa(opts.threads, isa)?,
            None => Exec::new(opts.threads)?,
        };
        let (store, resident) = WeightStore::open(source, &cfg, opts)?;
        let rope = Rope::new(cfg.rope_theta, cfg.head_dim);
        Ok(Self { cfg, exec, store, resident, rope })
    }

    pub fn config(&self) -> &ModelConfig {
        &self.cfg
    }

    pub fn exec(&self) -> &Exec {
        &self.exec
    }

    pub fn mem_stats(&self) -> MemStats {
        self.store.stats()
    }

    /// Name of the tensor used as `lm_head` (the embedding table when tied).
    pub fn lm_head_name(&self) -> &str {
        &self.resident.lm_head_name
    }

    /// Decode every layer now (so timing runs do not include first-use decoding). Under a
    /// budget only the last layers that fit stay resident.
    pub fn preload(&self) -> NanoResult<()> {
        for i in 0..self.cfg.layers {
            self.store.layer(i)?;
        }
        Ok(())
    }

    /// Decoder layer `i`'s weights, loading it if needed (inspection: formats, shared
    /// codebooks, sizes).
    pub fn layer_weights(&self, i: usize) -> NanoResult<Arc<LayerWeights>> {
        self.store.layer(i)
    }

    /// An empty cache for up to `capacity` positions (≤ `max_position_embeddings`).
    pub fn new_cache(&self, capacity: usize) -> NanoResult<KvCache> {
        if capacity == 0 || capacity > self.cfg.max_positions {
            return Err(NanoError::InvalidInput(format!(
                "context {capacity} (1..={} for this model)",
                self.cfg.max_positions
            )));
        }
        Ok(KvCache {
            k: vec![Vec::new(); self.cfg.layers],
            v: vec![Vec::new(); self.cfg.layers],
            len: 0,
            capacity,
            kv_dim: self.cfg.kv_dim(),
        })
    }

    /// Run `tokens` at positions `cache.len() ..`, append their keys/values to `cache`, and
    /// return the final normalized hidden states `[n, hidden]`. On error the cache is left
    /// as it was.
    pub fn forward(&self, tokens: &[u32], cache: &mut KvCache, obs: Option<&mut dyn Observer>) -> NanoResult<Vec<f32>> {
        let n = tokens.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        if cache.kv_dim != self.cfg.kv_dim() || cache.k.len() != self.cfg.layers {
            return Err(NanoError::InvalidInput("KV cache belongs to a different model".into()));
        }
        if cache.len + n > cache.capacity {
            return Err(NanoError::ResourceExhausted(format!(
                "context: {} cached + {n} new tokens > {}",
                cache.len, cache.capacity
            )));
        }
        if let Some(&bad) = tokens.iter().find(|&&t| t as usize >= self.cfg.vocab) {
            return Err(NanoError::InvalidInput(format!("token id {bad} ≥ vocabulary {}", self.cfg.vocab)));
        }
        let old = cache.len;
        let r = self.forward_inner(tokens, cache, obs);
        match r {
            Ok(h) => {
                cache.len = old + n;
                Ok(h)
            }
            Err(e) => {
                cache.len = old + n; // truncate() clamps to len; set first so it trims new rows
                cache.truncate(old);
                Err(e)
            }
        }
    }

    /// Embedding rows of `tokens` (`[n, hidden]`): the residual stream before layer 0.
    pub fn embed(&self, tokens: &[u32]) -> NanoResult<Vec<f32>> {
        let h = self.cfg.hidden;
        if let Some(&bad) = tokens.iter().find(|&&t| t as usize >= self.cfg.vocab) {
            return Err(NanoError::InvalidInput(format!("token id {bad} ≥ vocabulary {}", self.cfg.vocab)));
        }
        let mut x = vec![0f32; tokens.len() * h];
        for (row, &t) in x.chunks_exact_mut(h).zip(tokens) {
            self.resident.embed.row_to_f32(t as usize, row)?;
        }
        Ok(x)
    }

    /// Run decoder layers `layers` on the residual stream `x` (`[n, hidden]`, positions
    /// `0..n` of a fresh window) in place. The window's keys/values live in a temporary
    /// cache. With `patch`, the named linear weight is replaced by `patch.w` (same shape).
    ///
    /// This is the building block of layer-streamed work: calibration that captures the
    /// Hessians of one layer at a time over all windows (so they never all sit in RAM),
    /// and sensitivity probes that restart from a cached residual at the patched layer.
    pub fn run_layers(
        &self,
        x: &mut [f32],
        n: usize,
        layers: std::ops::Range<usize>,
        mut obs: Option<&mut dyn Observer>,
        patch: Option<LayerPatch<'_>>,
    ) -> NanoResult<()> {
        let c = &self.cfg;
        if x.len() != n * c.hidden || n == 0 {
            return Err(NanoError::InvalidInput(format!("run_layers: {} values for {n} rows", x.len())));
        }
        if layers.end > c.layers || layers.start > layers.end {
            return Err(NanoError::InvalidInput(format!("run_layers: layers {layers:?} of {}", c.layers)));
        }
        if n > c.max_positions {
            return Err(NanoError::InvalidInput(format!("run_layers: {n} positions > {}", c.max_positions)));
        }
        let mut cache = self.new_cache(n)?;
        let (cos, sin) = self.rope.tables(0, n);
        for l in layers {
            let lw = self.store.layer(l)?;
            if let Some(p) = patch {
                let lin =
                    [&lw.q, &lw.k, &lw.v, &lw.o, &lw.gate, &lw.up, &lw.down].into_iter().find(|q| q.name == p.name);
                if let Some(lin) = lin
                    && (lin.w.rows() != p.w.rows() || lin.w.cols() != p.w.cols())
                {
                    return Err(NanoError::InvalidInput(format!("patch {}: shape mismatch", p.name)));
                }
            }
            self.layer_forward(l, &lw, x, n, &mut cache, &cos, &sin, &mut obs, patch)?;
            if let Some(o) = obs.as_deref_mut() {
                o.hidden_state(l, x, n)?;
            }
        }
        Ok(())
    }

    /// Apply the final RMSNorm to residual rows in place (what `lm_head` consumes).
    pub fn final_norm(&self, x: &mut [f32]) {
        rms_norm_in_place(x, &self.resident.final_norm, self.cfg.rms_eps);
    }

    fn forward_inner(
        &self,
        tokens: &[u32],
        cache: &mut KvCache,
        mut obs: Option<&mut dyn Observer>,
    ) -> NanoResult<Vec<f32>> {
        let c = &self.cfg;
        let n = tokens.len();
        let h = c.hidden;
        let mut x = vec![0f32; n * h];
        for (row, &t) in x.chunks_exact_mut(h).zip(tokens) {
            self.resident.embed.row_to_f32(t as usize, row)?;
        }
        let p0 = cache.len;
        let (cos, sin) = self.rope.tables(p0, n);
        for l in 0..c.layers {
            let lw = self.store.layer(l)?;
            self.layer_forward(l, &lw, &mut x, n, cache, &cos, &sin, &mut obs, None)?;
            if let Some(o) = obs.as_deref_mut() {
                o.hidden_state(l, &x, n)?;
            }
        }
        rms_norm_in_place(&mut x, &self.resident.final_norm, c.rms_eps);
        if let Some(o) = obs {
            o.linear_input(&self.exec, None, &[self.resident.lm_head_name.as_str()], &x, n)?;
        }
        Ok(x)
    }

    #[allow(clippy::too_many_arguments)]
    fn layer_forward(
        &self,
        l: usize,
        lw: &LayerWeights,
        x: &mut [f32],
        n: usize,
        cache: &mut KvCache,
        cos: &[f32],
        sin: &[f32],
        obs: &mut Option<&mut dyn Observer>,
        patch: Option<LayerPatch<'_>>,
    ) -> NanoResult<()> {
        let c = &self.cfg;
        let exec = &self.exec;
        let fwd = |lin: &crate::weights::Linear, x: &[f32]| match patch {
            Some(p) if p.name == lin.name => lin.forward_with(p.w, exec, x, n),
            _ => lin.forward(exec, x, n),
        };
        let hn = rms_norm(x, &lw.input_norm, c.rms_eps);
        if let Some(o) = obs.as_deref_mut() {
            o.linear_input(exec, Some(l), &[&lw.q.name, &lw.k.name, &lw.v.name], &hn, n)?;
        }
        let [mut q, mut k, v] = forward_shared([&lw.q, &lw.k, &lw.v], exec, &hn, n, patch, &fwd)?;
        if let Some(w) = &lw.q_norm {
            rms_norm_in_place(&mut q, w, c.rms_eps);
        }
        if let Some(w) = &lw.k_norm {
            rms_norm_in_place(&mut k, w, c.rms_eps);
        }
        Rope::apply(&mut q, n, c.heads, c.head_dim, cos, sin);
        Rope::apply(&mut k, n, c.kv_heads, c.head_dim, cos, sin);
        cache.k[l].extend_from_slice(&k);
        cache.v[l].extend_from_slice(&v);
        let attn = self.attention(&q, &cache.k[l], &cache.v[l], cache.len, n);
        if let Some(o) = obs.as_deref_mut() {
            o.linear_input(exec, Some(l), &[&lw.o.name], &attn, n)?;
        }
        let o = fwd(&lw.o, &attn)?;
        x.iter_mut().zip(&o).for_each(|(a, b)| *a += b);

        let hn = rms_norm(x, &lw.post_attention_norm, c.rms_eps);
        if let Some(o) = obs.as_deref_mut() {
            o.linear_input(exec, Some(l), &[&lw.gate.name, &lw.up.name], &hn, n)?;
        }
        let [mut g, u] = forward_shared([&lw.gate, &lw.up], exec, &hn, n, patch, &fwd)?;
        g.iter_mut().zip(&u).for_each(|(a, b)| *a = silu(*a) * b);
        if let Some(o) = obs.as_deref_mut() {
            o.linear_input(exec, Some(l), &[&lw.down.name], &g, n)?;
        }
        let d = fwd(&lw.down, &g)?;
        x.iter_mut().zip(&d).for_each(|(a, b)| *a += b);
        Ok(())
    }

    /// Causal GQA attention of `n` new queries at positions `p0..p0+n` over the cache
    /// (which already contains the new keys/values). Returns `[n, heads * head_dim]`.
    fn attention(&self, q: &[f32], k: &[f32], v: &[f32], p0: usize, n: usize) -> Vec<f32> {
        let c = &self.cfg;
        let (hd, heads, kvd) = (c.head_dim, c.heads, c.kv_dim());
        let group = heads / c.kv_heads;
        let scale = 1.0 / (hd as f32).sqrt();
        let exec = &self.exec;
        let mut out = vec![0f32; n * heads * hd];
        exec.par_chunks_mut(&mut out, hd, |idx, o| {
            let (t, h) = (idx / heads, idx % heads);
            let off = (h / group) * hd;
            let qv = &q[idx * hd..(idx + 1) * hd];
            let ctx = p0 + t + 1;
            let mut p = vec![0f32; ctx];
            exec.dots_strided(qv, &k[off..], kvd, &mut p);
            let mut max = f32::NEG_INFINITY;
            for s in p.iter_mut() {
                *s *= scale;
                max = max.max(*s);
            }
            let mut sum = 0f32;
            for s in p.iter_mut() {
                *s = (*s - max).exp();
                sum += *s;
            }
            let inv = 1.0 / sum;
            p.iter_mut().for_each(|s| *s *= inv);
            exec.axpys_strided(&p, &v[off..], kvd, o);
        });
        out
    }

    /// Logits `[n, vocab]` for final hidden rows `[n, hidden]`.
    pub fn logits(&self, hidden: &[f32], n: usize) -> NanoResult<Vec<f32>> {
        let mut y = vec![0f32; n * self.cfg.vocab];
        self.resident.lm_head.matmul(&self.exec, hidden, n, &mut y)?;
        Ok(y)
    }

    /// Feed `tokens` and return the logits of the last one.
    pub fn next_logits(&self, tokens: &[u32], cache: &mut KvCache) -> NanoResult<Vec<f32>> {
        let h = self.forward(tokens, cache, None)?;
        let hidden = self.cfg.hidden;
        if h.len() < hidden {
            return Err(NanoError::InvalidInput("no tokens to run".into()));
        }
        self.logits(&h[h.len() - hidden..], 1)
    }
}

/// Several linears that read the same activation `x` (q/k/v, gate/up). When all of them hold
/// codes in the same rotated input basis (`hadamard-rtn`, `nano_kernels::qa`), `R x` is
/// computed once and shared; otherwise each runs on its own through `fwd` (which also
/// applies a weight patch).
fn forward_shared<const K: usize, F>(
    lins: [&crate::weights::Linear; K],
    exec: &Exec,
    x: &[f32],
    n: usize,
    patch: Option<LayerPatch<'_>>,
    fwd: &F,
) -> NanoResult<[Vec<f32>; K]>
where
    F: Fn(&crate::weights::Linear, &[f32]) -> NanoResult<Vec<f32>>,
{
    let rot = lins[0].w.input_rotation();
    let shared = K > 1
        && patch.is_none_or(|p| lins.iter().all(|l| l.name != p.name))
        && rot.is_some_and(|r0| {
            lins.iter().all(|l| l.w.input_rotation().is_some_and(|r| Arc::ptr_eq(r, r0) || **r == **r0))
        });
    let mut out: [Vec<f32>; K] = std::array::from_fn(|_| Vec::new());
    match rot {
        Some(r0) if shared => {
            let xr = r0.apply(exec, x, n)?;
            for (o, lin) in out.iter_mut().zip(lins) {
                let mut y = vec![0f32; n * lin.w.rows()];
                lin.w.matmul_rotated(exec, &xr, n, &mut y)?;
                if let Some(b) = &lin.b {
                    for row in y.chunks_exact_mut(b.len()) {
                        row.iter_mut().zip(b).for_each(|(v, bi)| *v += bi);
                    }
                }
                *o = y;
            }
        }
        _ => {
            for (o, lin) in out.iter_mut().zip(lins) {
                *o = fwd(lin, x)?;
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rope_at_position_zero_is_identity_and_preserves_norm() {
        let rope = Rope::new(10_000.0, 8);
        let mut x: Vec<f32> = (0..16).map(|i| i as f32 * 0.1 - 0.7).collect();
        let orig = x.clone();
        let (c, s) = rope.tables(0, 1);
        Rope::apply(&mut x, 1, 2, 8, &c, &s);
        assert_eq!(x, orig);
        let (c, s) = rope.tables(37, 1);
        Rope::apply(&mut x, 1, 2, 8, &c, &s);
        let norm = |v: &[f32]| v.iter().map(|a| a * a).sum::<f32>();
        assert!((norm(&x[..8]) - norm(&orig[..8])).abs() < 1e-4);
    }

    #[test]
    fn rms_norm_matches_definition() {
        let x = [3.0f32, 4.0];
        let y = rms_norm(&x, &[1.0, 2.0], 0.0);
        let r = (12.5f32).sqrt();
        assert!((y[0] - 3.0 / r).abs() < 1e-6 && (y[1] - 8.0 / r).abs() < 1e-6);
    }
}
