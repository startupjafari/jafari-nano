//! Quality Guard measurements (ТЗ-3 §18): perplexity, logits divergence between two models,
//! per-layer hidden-state error, and calibration statistics for activation-aware codecs.
//!
//! Windows follow the Hugging Face perplexity recipe: windows of `ctx` tokens start every
//! `stride` tokens; each window scores only tokens not scored by the previous one (and never
//! its first token, which has no context). `stride == ctx` gives disjoint windows; a smaller
//! stride gives every scored token at least `ctx − stride` tokens of context.

use crate::model::{KvCache, Model, Observer};
use nano_core::{NanoError, NanoResult};
use nano_kernels::{Exec, Format, Matrix};
use nano_tensor::{DType, SafetensorsWriter};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::time::Instant;

/// Hidden rows turned into logits at once (bounds the logits buffer to rows × vocab).
const LOGIT_BLOCK: usize = 32;

/// One evaluation window: run `tokens[begin..end]`, score targets `target_from..end`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Window {
    pub begin: usize,
    pub end: usize,
    pub target_from: usize,
}

/// Plan the windows over `n` tokens.
pub fn windows(n: usize, ctx: usize, stride: usize) -> NanoResult<Vec<Window>> {
    if ctx < 2 || stride == 0 || stride > ctx {
        return Err(NanoError::InvalidInput(format!("ctx {ctx} / stride {stride}: need ctx ≥ 2 and 1 ≤ stride ≤ ctx")));
    }
    if n < 2 {
        return Err(NanoError::InvalidInput(format!("{n} tokens: need at least 2")));
    }
    let mut out = Vec::new();
    let (mut begin, mut prev_end) = (0usize, 0usize);
    loop {
        let end = (begin + ctx).min(n);
        let target_from = prev_end.max(begin + 1);
        if end > target_from {
            out.push(Window { begin, end, target_from });
        }
        prev_end = end;
        if end == n {
            break;
        }
        begin += stride;
    }
    Ok(out)
}

/// `log Σ exp(logits)` in f64.
fn log_sum_exp(logits: &[f32]) -> f64 {
    let max = logits.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
    let s: f64 = logits.iter().map(|&v| f64::from(v - max).exp()).sum();
    f64::from(max) + s.ln()
}

#[derive(Debug, Clone, Serialize)]
pub struct PplReport {
    pub tokens_evaluated: usize,
    pub nll_sum: f64,
    pub mean_nll: f64,
    pub ppl: f64,
    pub ctx: usize,
    pub stride: usize,
    pub windows: usize,
    pub tokens_processed: usize,
    pub seconds: f64,
    /// Tokens run through the model per second (prefill throughput incl. lm_head).
    pub tokens_per_second: f64,
}

/// Iterate the scored rows of a window in blocks: `f(row_index_in_window, logits_row, target)`.
fn for_each_scored(
    model: &Model,
    hidden: &[f32],
    w: &Window,
    tokens: &[u32],
    mut f: impl FnMut(usize, &[f32], u32) -> NanoResult<()>,
) -> NanoResult<()> {
    let h = model.config().hidden;
    let vocab = model.config().vocab;
    // Hidden row i predicts token begin + i + 1.
    let first = w.target_from - 1 - w.begin;
    let last = w.end - 1 - w.begin;
    let mut r = first;
    while r < last {
        let rows = LOGIT_BLOCK.min(last - r);
        let logits = model.logits(&hidden[r * h..(r + rows) * h], rows)?;
        for k in 0..rows {
            let target = tokens[w.begin + r + k + 1];
            f(r + k, &logits[k * vocab..(k + 1) * vocab], target)?;
        }
        r += rows;
    }
    Ok(())
}

fn fresh(cache: &mut KvCache) -> &mut KvCache {
    cache.truncate(0);
    cache
}

/// Perplexity of `model` on `tokens`.
pub fn perplexity(
    model: &Model,
    tokens: &[u32],
    ctx: usize,
    stride: usize,
    progress: &mut dyn FnMut(usize, usize),
) -> NanoResult<PplReport> {
    let wins = windows(tokens.len(), ctx, stride)?;
    let started = Instant::now();
    let mut cache = model.new_cache(ctx)?;
    let (mut nll, mut count, mut processed) = (0f64, 0usize, 0usize);
    for (i, w) in wins.iter().enumerate() {
        let hidden = model.forward(&tokens[w.begin..w.end], fresh(&mut cache), None)?;
        processed += w.end - w.begin;
        for_each_scored(model, &hidden, w, tokens, |_, logits, target| {
            nll += log_sum_exp(logits) - f64::from(logits[target as usize]);
            count += 1;
            Ok(())
        })?;
        progress(i + 1, wins.len());
    }
    let seconds = started.elapsed().as_secs_f64();
    let mean = nll / count.max(1) as f64;
    Ok(PplReport {
        tokens_evaluated: count,
        nll_sum: nll,
        mean_nll: mean,
        ppl: mean.exp(),
        ctx,
        stride,
        windows: wins.len(),
        tokens_processed: processed,
        seconds,
        tokens_per_second: processed as f64 / seconds.max(1e-9),
    })
}

/// Keeps the residual stream after every layer.
#[derive(Debug, Default)]
struct LayerCapture {
    layers: Vec<Vec<f32>>,
}

impl Observer for LayerCapture {
    fn hidden_state(&mut self, layer: usize, h: &[f32], _n: usize) -> NanoResult<()> {
        if self.layers.len() <= layer {
            self.layers.resize(layer + 1, Vec::new());
        }
        self.layers[layer].clear();
        self.layers[layer].extend_from_slice(h);
        Ok(())
    }
}

/// Per-layer error of the test model's residual stream against the reference.
#[derive(Debug, Clone, Serialize)]
pub struct LayerError {
    pub layer: usize,
    /// `‖H_test − H_ref‖_F / ‖H_ref‖_F` over all scored positions.
    pub relative_error: f64,
    /// Mean over positions of `1 − cos(h_test, h_ref)`.
    pub mean_cosine_distance: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct CompareReport {
    pub tokens_evaluated: usize,
    /// Mean `KL(p_ref ‖ p_test)` in nats.
    pub mean_kl: f64,
    pub max_kl: f64,
    /// Share of positions where both models' argmax agree.
    pub top1_agreement: f64,
    /// Mean `|top5_ref ∩ top5_test| / 5`.
    pub top5_overlap: f64,
    pub ref_ppl: f64,
    pub test_ppl: f64,
    pub ctx: usize,
    pub stride: usize,
    pub layers: Vec<LayerError>,
    pub seconds: f64,
}

fn top5(logits: &[f32]) -> [u32; 5] {
    let mut best = [(f32::NEG_INFINITY, u32::MAX); 5];
    for (i, &v) in logits.iter().enumerate() {
        if v > best[4].0 {
            best[4] = (v, i as u32);
            let mut k = 4;
            while k > 0 && best[k].0 > best[k - 1].0 {
                best.swap(k, k - 1);
                k -= 1;
            }
        }
    }
    best.map(|b| b.1)
}

/// Compare `test` against `reference` on the same token stream. With `layer_errors`, the
/// residual stream after every layer is compared too (both models need the same depth and
/// width).
pub fn compare(
    reference: &Model,
    test: &Model,
    tokens: &[u32],
    ctx: usize,
    stride: usize,
    layer_errors: bool,
    progress: &mut dyn FnMut(usize, usize),
) -> NanoResult<CompareReport> {
    let (rc, tc) = (reference.config(), test.config());
    if rc.vocab != tc.vocab || (layer_errors && (rc.hidden != tc.hidden || rc.layers != tc.layers)) {
        return Err(NanoError::InvalidInput(format!(
            "models differ: vocab {}/{}, hidden {}/{}, layers {}/{}",
            rc.vocab, tc.vocab, rc.hidden, tc.hidden, rc.layers, tc.layers
        )));
    }
    let wins = windows(tokens.len(), ctx, stride)?;
    let started = Instant::now();
    let mut rcache = reference.new_cache(ctx)?;
    let mut tcache = test.new_cache(ctx)?;
    let (mut kl_sum, mut kl_max, mut top1, mut top5_sum, mut count) = (0f64, 0f64, 0usize, 0f64, 0usize);
    let (mut rnll, mut tnll) = (0f64, 0f64);
    let mut err_num = vec![0f64; rc.layers];
    let mut err_den = vec![0f64; rc.layers];
    let mut cos_sum = vec![0f64; rc.layers];
    let h = rc.hidden;
    for (wi, w) in wins.iter().enumerate() {
        let run = &tokens[w.begin..w.end];
        let mut rcap = LayerCapture::default();
        let mut tcap = LayerCapture::default();
        let rh = reference.forward(run, fresh(&mut rcache), if layer_errors { Some(&mut rcap) } else { None })?;
        let th = test.forward(run, fresh(&mut tcache), if layer_errors { Some(&mut tcap) } else { None })?;
        // Logits of the test model for the same scored rows, block by block.
        let first = w.target_from - 1 - w.begin;
        let mut tblock: Vec<f32> = Vec::new();
        let mut tblock_start = usize::MAX;
        for_each_scored(reference, &rh, w, tokens, |row, rl, target| {
            if row < tblock_start || row >= tblock_start + LOGIT_BLOCK {
                tblock_start = row;
                let rows = LOGIT_BLOCK.min(w.end - 1 - w.begin - row);
                tblock = test.logits(&th[row * h..(row + rows) * h], rows)?;
            }
            let tl = &tblock[(row - tblock_start) * rc.vocab..(row - tblock_start + 1) * rc.vocab];
            let (rz, tz) = (log_sum_exp(rl), log_sum_exp(tl));
            let mut kl = 0f64;
            for (&a, &b) in rl.iter().zip(tl) {
                let lp = f64::from(a) - rz;
                kl += lp.exp() * (lp - (f64::from(b) - tz));
            }
            let kl = kl.max(0.0);
            kl_sum += kl;
            kl_max = kl_max.max(kl);
            let (r5, t5) = (top5(rl), top5(tl));
            top1 += usize::from(r5[0] == t5[0]);
            top5_sum += r5.iter().filter(|x| t5.contains(x)).count() as f64 / 5.0;
            rnll += rz - f64::from(rl[target as usize]);
            tnll += tz - f64::from(tl[target as usize]);
            count += 1;
            Ok(())
        })?;
        if layer_errors {
            for l in 0..rc.layers {
                let (a, b) = (&rcap.layers[l], &tcap.layers[l]);
                for row in first..(w.end - 1 - w.begin) {
                    let (ra, tb) = (&a[row * h..(row + 1) * h], &b[row * h..(row + 1) * h]);
                    let (mut d2, mut r2, mut t2, mut dot) = (0f64, 0f64, 0f64, 0f64);
                    for (&x, &y) in ra.iter().zip(tb) {
                        let (x, y) = (f64::from(x), f64::from(y));
                        d2 += (y - x) * (y - x);
                        r2 += x * x;
                        t2 += y * y;
                        dot += x * y;
                    }
                    err_num[l] += d2;
                    err_den[l] += r2;
                    cos_sum[l] += 1.0 - dot / (r2.sqrt() * t2.sqrt()).max(1e-30);
                }
            }
        }
        progress(wi + 1, wins.len());
    }
    let c = count.max(1) as f64;
    let layers = if layer_errors {
        (0..rc.layers)
            .map(|l| LayerError {
                layer: l,
                relative_error: (err_num[l] / err_den[l].max(1e-30)).sqrt(),
                mean_cosine_distance: cos_sum[l] / c,
            })
            .collect()
    } else {
        Vec::new()
    };
    Ok(CompareReport {
        tokens_evaluated: count,
        mean_kl: kl_sum / c,
        max_kl: kl_max,
        top1_agreement: top1 as f64 / c,
        top5_overlap: top5_sum / c,
        ref_ppl: (rnll / c).exp(),
        test_ppl: (tnll / c).exp(),
        ctx,
        stride,
        layers,
        seconds: started.elapsed().as_secs_f64(),
    })
}

/// Accumulated statistics of one linear-layer input (shared by layers with the same input).
#[derive(Debug)]
struct InputStats {
    names: Vec<String>,
    /// Decoder layer of this input (`None` for `lm_head`).
    layer: Option<usize>,
    cols: usize,
    sumsq: Vec<f64>,
    hessian: Option<Vec<f64>>,
}

/// Calibration capture: per-input-column `E[x_j²]` for every linear layer, and the full
/// `XᵀX / n` for the layers listed in `hessian_layers`. Conventions follow `nano-genome`:
/// statistics are per **input column** of the `[out, in]` weight.
#[derive(Debug)]
pub struct Calibrator {
    hessian_layers: BTreeSet<usize>,
    stats: BTreeMap<String, InputStats>,
    tokens: u64,
}

impl Calibrator {
    pub fn new(hessian_layers: impl IntoIterator<Item = usize>) -> Self {
        Self { hessian_layers: hessian_layers.into_iter().collect(), stats: BTreeMap::new(), tokens: 0 }
    }

    pub fn tokens(&self) -> u64 {
        self.tokens
    }

    /// Override the token count used to normalize statistics. Tokens are counted on layer
    /// 0's q/k/v input; streamed calibration that captures a later layer with a fresh
    /// calibrator (e.g. when resuming) sets the count of tokens it ran instead.
    pub fn set_tokens(&mut self, tokens: u64) {
        self.tokens = tokens;
    }

    /// Change which layers get a full Hessian from now on. With [`Model::run_layers`] this
    /// streams Hessians one layer at a time: capture layer `l` over every window, drain it
    /// with [`Self::take_hessians`], move on — peak memory is one layer's Hessians, not the
    /// model's (Qwen2.5-0.5B: 24 × 189 MB f64 for `down_proj` alone).
    pub fn set_hessian_layers(&mut self, layers: impl IntoIterator<Item = usize>) {
        self.hessian_layers = layers.into_iter().collect();
    }

    /// Remove and return the Hessians (`XᵀX / n`, f32, row-major `cols × cols`) captured
    /// for decoder layer `layer`: one entry per distinct input, with every weight name
    /// that shares it. The `importance` statistics stay.
    pub fn take_hessians(&mut self, layer: usize) -> Vec<(Vec<String>, usize, Vec<f32>)> {
        let n = self.tokens.max(1) as f64;
        let mut out = Vec::new();
        for s in self.stats.values_mut().filter(|s| s.layer == Some(layer)) {
            if let Some(h) = s.hessian.take() {
                out.push((s.names.clone(), s.cols, h.iter().map(|v| (v / n) as f32).collect()));
            }
        }
        out
    }

    /// Every captured importance vector: `(weight names sharing the input, E[x_j²])`.
    pub fn importances(&self) -> Vec<(Vec<String>, Vec<f32>)> {
        let n = self.tokens.max(1) as f64;
        self.stats.values().map(|s| (s.names.clone(), s.sumsq.iter().map(|v| (v / n) as f32).collect())).collect()
    }

    /// `E[x_j²]` per input column of `weight_name`.
    pub fn importance(&self, weight_name: &str) -> Option<Vec<f32>> {
        let s = self.stats.values().find(|s| s.names.iter().any(|n| n == weight_name))?;
        let n = self.tokens.max(1) as f64;
        Some(s.sumsq.iter().map(|v| (v / n) as f32).collect())
    }

    /// `XᵀX / n` (row-major `cols × cols`) of `weight_name`, if captured.
    pub fn hessian(&self, weight_name: &str) -> Option<Vec<f32>> {
        let s = self.stats.values().find(|s| s.names.iter().any(|n| n == weight_name))?;
        let n = self.tokens.max(1) as f64;
        s.hessian.as_ref().map(|h| h.iter().map(|v| (v / n) as f32).collect())
    }

    /// Write `<weight>.importance` (F32 `[in]`) and `<weight>.hessian` (F32 `[in, in]`)
    /// for every captured weight, with `metadata` in the header.
    pub fn save(&self, path: &Path, mut metadata: BTreeMap<String, String>) -> NanoResult<()> {
        let mut plan = Vec::new();
        let mut values: Vec<(String, &InputStats, bool)> = Vec::new();
        for s in self.stats.values() {
            for name in &s.names {
                plan.push((format!("{name}.importance"), DType::F32, vec![s.cols as u64]));
                values.push((format!("{name}.importance"), s, false));
                if s.hessian.is_some() {
                    plan.push((format!("{name}.hessian"), DType::F32, vec![s.cols as u64, s.cols as u64]));
                    values.push((format!("{name}.hessian"), s, true));
                }
            }
        }
        metadata.insert("format".into(), "jafari-nano-calibration/1".into());
        metadata.insert("tokens".into(), self.tokens.to_string());
        let mut w = SafetensorsWriter::create(path, &plan, &metadata)?;
        let n = self.tokens.max(1) as f64;
        for (name, s, hess) in values {
            let src = if hess { s.hessian.as_deref().unwrap_or(&[]) } else { &s.sumsq };
            let v: Vec<f32> = src.iter().map(|x| (x / n) as f32).collect();
            w.write_f32(&name, &v)?;
        }
        w.finish()?;
        Ok(())
    }
}

impl Observer for Calibrator {
    fn linear_input(
        &mut self,
        exec: &Exec,
        layer: Option<usize>,
        names: &[&str],
        x: &[f32],
        n: usize,
    ) -> NanoResult<()> {
        if n == 0 {
            return Ok(());
        }
        let cols = x.len() / n;
        let key = names.first().copied().unwrap_or_default().to_string();
        let with_hessian = layer.is_some_and(|l| self.hessian_layers.contains(&l));
        let s = self.stats.entry(key).or_insert_with(|| InputStats {
            names: names.iter().map(|s| s.to_string()).collect(),
            layer,
            cols,
            sumsq: vec![0.0; cols],
            hessian: with_hessian.then(|| vec![0.0; cols * cols]),
        });
        if s.cols != cols {
            return Err(NanoError::Internal(format!("{}: input width changed", s.names[0])));
        }
        if with_hessian && s.hessian.is_none() {
            // A layer added to the Hessian set after its importance was already captured
            // (streamed calibration): start its Hessian now. The caller must then run the
            // same tokens through it, which `take_hessians` normalizes by `tokens`.
            s.hessian = Some(vec![0.0; cols * cols]);
        }
        for row in x.chunks_exact(cols) {
            for (acc, &v) in s.sumsq.iter_mut().zip(row) {
                *acc += f64::from(v) * f64::from(v);
            }
        }
        if let Some(hacc) = &mut s.hessian {
            // XᵀX with the matmul kernel: W = Xᵀ ([cols, n]) applied to the rows of Xᵀ.
            let mut xt = vec![0f32; cols * n];
            for (t, row) in x.chunks_exact(cols).enumerate() {
                for (j, &v) in row.iter().enumerate() {
                    xt[j * n + t] = v;
                }
            }
            let m = Matrix::from_f32(cols, n, &xt, Format::F32)?;
            let mut hblk = vec![0f32; cols * cols];
            m.matmul(exec, &xt, cols, &mut hblk)?;
            hacc.iter_mut().zip(&hblk).for_each(|(a, &b)| *a += f64::from(b));
        }
        // Tokens are counted once per forward pass, on the first layer's q/k/v input.
        if layer == Some(0) && names.iter().any(|n| n.ends_with("q_proj.weight")) {
            self.tokens += n as u64;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct CalibrationReport {
    pub tokens: u64,
    pub windows: usize,
    pub tensors: usize,
    pub hessian_tensors: usize,
    pub seconds: f64,
}

/// Run `tokens` through `model` in disjoint windows of `ctx`, capturing calibration stats.
pub fn calibrate(
    model: &Model,
    tokens: &[u32],
    ctx: usize,
    calibrator: &mut Calibrator,
    progress: &mut dyn FnMut(usize, usize),
) -> NanoResult<CalibrationReport> {
    let wins = windows(tokens.len(), ctx, ctx)?;
    let started = Instant::now();
    let mut cache = model.new_cache(ctx)?;
    for (i, w) in wins.iter().enumerate() {
        model.forward(&tokens[w.begin..w.end], fresh(&mut cache), Some(calibrator))?;
        progress(i + 1, wins.len());
    }
    let tensors = calibrator.stats.values().map(|s| s.names.len()).sum();
    let hessian_tensors = calibrator.stats.values().filter(|s| s.hessian.is_some()).map(|s| s.names.len()).sum();
    Ok(CalibrationReport {
        tokens: calibrator.tokens,
        windows: wins.len(),
        tensors,
        hessian_tensors,
        seconds: started.elapsed().as_secs_f64(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_cover_each_target_once() {
        for (n, ctx, stride) in [(10, 4, 4), (10, 4, 2), (9, 4, 1), (3, 8, 8), (100, 16, 5)] {
            let ws = windows(n, ctx, stride).unwrap();
            let mut seen = vec![0; n];
            for w in &ws {
                assert!(w.end - w.begin <= ctx && w.target_from > w.begin);
                for s in &mut seen[w.target_from..w.end] {
                    *s += 1;
                }
            }
            assert_eq!(seen[0], 0);
            if stride == ctx {
                // Disjoint windows: each window's first token is never scored.
                assert_eq!(seen.iter().sum::<usize>(), n - ws.len());
            } else {
                assert!(seen[1..].iter().all(|&s| s == 1), "{n} {ctx} {stride}: {seen:?}");
            }
        }
        assert!(windows(10, 1, 1).is_err() && windows(10, 4, 5).is_err() && windows(1, 4, 4).is_err());
    }

    #[test]
    fn top5_and_logsumexp() {
        let v = [0.0f32, 5.0, 1.0, 4.0, 3.0, 2.0, -1.0];
        assert_eq!(top5(&v), [1, 3, 4, 5, 2]);
        let l = log_sum_exp(&[0.0, 0.0]);
        assert!((l - 2f64.ln()).abs() < 1e-12);
    }
}
