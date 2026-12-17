//! Text generation: sampling (greedy / temperature / top-k / top-p, seeded) and a session
//! that keeps its KV cache between calls and reuses the longest common prefix.

use crate::model::{KvCache, Model};
use nano_core::{NanoError, NanoResult};
use std::time::Instant;

/// Sampling parameters. `temperature == 0` is greedy (argmax).
#[derive(Debug, Clone, PartialEq)]
pub struct SamplingParams {
    pub temperature: f32,
    /// Keep the `top_k` most likely tokens (0 = all).
    pub top_k: usize,
    /// Keep the smallest set whose probability mass reaches `top_p` (1 = all).
    pub top_p: f32,
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self { temperature: 0.0, top_k: 0, top_p: 1.0, seed: 0 }
    }
}

/// Deterministic sampler (SplitMix64 stream).
#[derive(Debug, Clone)]
pub struct Sampler {
    params: SamplingParams,
    state: u64,
}

impl Sampler {
    pub fn new(params: SamplingParams) -> NanoResult<Self> {
        let p = &params;
        if !(p.temperature.is_finite() && p.temperature >= 0.0) || !(p.top_p > 0.0 && p.top_p <= 1.0) {
            return Err(NanoError::InvalidInput(format!("temperature {} / top_p {}", p.temperature, p.top_p)));
        }
        let state = params.seed;
        Ok(Self { params, state })
    }

    fn next_f64(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Pick the next token from `logits`.
    pub fn sample(&mut self, logits: &[f32]) -> NanoResult<u32> {
        if logits.is_empty() {
            return Err(NanoError::InvalidInput("empty logits".into()));
        }
        let argmax = || {
            logits.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i, v) } else { b }).0
                as u32
        };
        let p = self.params.clone();
        if p.temperature == 0.0 {
            return Ok(argmax());
        }
        let mut cand: Vec<(u32, f32)> = logits.iter().enumerate().map(|(i, &v)| (i as u32, v)).collect();
        // Descending by logit; NaN logits sort last and get zero weight below.
        cand.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        if p.top_k > 0 && p.top_k < cand.len() {
            cand.truncate(p.top_k);
        }
        let max = cand[0].1;
        let mut probs: Vec<f64> = cand
            .iter()
            .map(|&(_, v)| if v.is_finite() { f64::from((v - max) / p.temperature).exp() } else { 0.0 })
            .collect();
        let sum: f64 = probs.iter().sum();
        if sum.is_nan() || sum <= 0.0 {
            return Ok(argmax());
        }
        probs.iter_mut().for_each(|q| *q /= sum);
        if p.top_p < 1.0 {
            let mut acc = 0.0;
            let mut keep = probs.len();
            for (i, q) in probs.iter().enumerate() {
                acc += q;
                if acc >= f64::from(p.top_p) {
                    keep = i + 1;
                    break;
                }
            }
            probs.truncate(keep);
            cand.truncate(keep);
        }
        let total: f64 = probs.iter().sum();
        let mut r = self.next_f64() * total;
        for (i, q) in probs.iter().enumerate() {
            r -= q;
            if r < 0.0 {
                return Ok(cand[i].0);
            }
        }
        Ok(cand[probs.len() - 1].0)
    }
}

/// Generation limits.
#[derive(Debug, Clone)]
pub struct GenParams {
    pub max_new_tokens: usize,
    /// Generation ends when one of these is sampled (the stop token is not fed back).
    pub stop_tokens: Vec<u32>,
    pub sampling: SamplingParams,
}

/// Why generation ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    StopToken,
    MaxTokens,
    ContextFull,
    Callback,
}

#[derive(Debug, Clone)]
pub struct GenOutput {
    pub tokens: Vec<u32>,
    pub stop: StopReason,
    /// Prompt tokens served from the cache.
    pub reused_tokens: usize,
    /// Prompt tokens actually run.
    pub prefill_tokens: usize,
    pub prefill_seconds: f64,
    /// Tokens decoded one at a time (generated tokens that were fed back).
    pub decode_tokens: usize,
    pub decode_seconds: f64,
}

/// A conversation-like session: the cache holds exactly the KV of `tokens`.
#[derive(Debug)]
pub struct Session<'m> {
    model: &'m Model,
    cache: KvCache,
    tokens: Vec<u32>,
}

impl<'m> Session<'m> {
    pub fn new(model: &'m Model, context: usize) -> NanoResult<Self> {
        Ok(Self { model, cache: model.new_cache(context)?, tokens: Vec::new() })
    }

    /// Tokens whose keys/values are cached.
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    pub fn cache(&self) -> &KvCache {
        &self.cache
    }

    /// Continue from `prompt` (the *whole* sequence, not a suffix). The longest prefix
    /// shared with the cached tokens is reused; `on_token` returns `false` to stop.
    pub fn generate(
        &mut self,
        prompt: &[u32],
        params: &GenParams,
        mut on_token: impl FnMut(u32) -> NanoResult<bool>,
    ) -> NanoResult<GenOutput> {
        if prompt.is_empty() {
            return Err(NanoError::InvalidInput("empty prompt".into()));
        }
        let mut sampler = Sampler::new(params.sampling.clone())?;
        let common = self.tokens.iter().zip(prompt).take_while(|(a, b)| a == b).count();
        // At least the last prompt token is run, to get its logits.
        let reuse = common.min(prompt.len() - 1);
        self.cache.truncate(reuse);
        self.tokens.truncate(reuse);
        let t0 = Instant::now();
        let fresh = &prompt[reuse..];
        let mut logits = self.model.next_logits(fresh, &mut self.cache)?;
        self.tokens.extend_from_slice(fresh);
        let prefill_seconds = t0.elapsed().as_secs_f64();
        let mut out = GenOutput {
            tokens: Vec::new(),
            stop: StopReason::MaxTokens,
            reused_tokens: reuse,
            prefill_tokens: fresh.len(),
            prefill_seconds,
            decode_tokens: 0,
            decode_seconds: 0.0,
        };
        let t1 = Instant::now();
        while out.tokens.len() < params.max_new_tokens {
            let next = sampler.sample(&logits)?;
            if params.stop_tokens.contains(&next) {
                out.stop = StopReason::StopToken;
                break;
            }
            out.tokens.push(next);
            if !on_token(next)? {
                out.stop = StopReason::Callback;
                break;
            }
            if out.tokens.len() == params.max_new_tokens {
                break;
            }
            if self.cache.len() >= self.cache.capacity() {
                out.stop = StopReason::ContextFull;
                break;
            }
            logits = self.model.next_logits(&[next], &mut self.cache)?;
            self.tokens.push(next);
            out.decode_tokens += 1;
        }
        out.decode_seconds = t1.elapsed().as_secs_f64();
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_is_argmax_and_sampling_is_seeded() {
        let logits = [0.1f32, 2.0, -1.0, 1.9];
        assert_eq!(Sampler::new(SamplingParams::default()).unwrap().sample(&logits).unwrap(), 1);
        let p = SamplingParams { temperature: 1.0, top_k: 0, top_p: 1.0, seed: 42 };
        let a: Vec<u32> = {
            let mut s = Sampler::new(p.clone()).unwrap();
            (0..50).map(|_| s.sample(&logits).unwrap()).collect()
        };
        let b: Vec<u32> = {
            let mut s = Sampler::new(p).unwrap();
            (0..50).map(|_| s.sample(&logits).unwrap()).collect()
        };
        assert_eq!(a, b);
        assert!(a.contains(&1) && a.contains(&3));
    }

    #[test]
    fn top_k_and_top_p_restrict_the_support() {
        let logits = [5.0f32, 4.9, 0.0, -3.0];
        let mut k2 = Sampler::new(SamplingParams { temperature: 5.0, top_k: 2, top_p: 1.0, seed: 1 }).unwrap();
        assert!((0..200).all(|_| k2.sample(&logits).unwrap() < 2));
        let mut p = Sampler::new(SamplingParams { temperature: 1.0, top_k: 0, top_p: 0.5, seed: 1 }).unwrap();
        assert!((0..200).all(|_| p.sample(&logits).unwrap() == 0));
        assert!(Sampler::new(SamplingParams { temperature: -1.0, ..Default::default() }).is_err());
    }
}
