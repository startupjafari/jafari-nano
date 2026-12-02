//! Offline training of the Stage 2 classifier (multinomial logistic regression over the
//! hashed features of [`crate::features`]). Pure Rust: the features at training time are
//! produced by exactly the code used at inference, so they cannot drift (TD-016 allows
//! Python for training; Rust avoids re-implementing the hashing twice).
//!
//! - Sparse AdaGrad SGD on the softmax cross-entropy, L2 on the touched rows.
//! - Classes are re-weighted to equal total weight (`balance`).
//! - Deterministic: fixed seed, xorshift shuffling.
//! - Temperature scaling on the dev split (golden-section search on the NLL).

use crate::classifier::softmax;
use crate::features::{FeatureConfig, featurize};
use nano_core::TaskClass;
use nano_core::normalize::key_text;

#[derive(Debug, Clone, PartialEq)]
pub struct TrainConfig {
    pub features: FeatureConfig,
    pub epochs: u32,
    pub learning_rate: f32,
    pub l2: f32,
    pub seed: u64,
    pub balance: bool,
}

impl Default for TrainConfig {
    fn default() -> Self {
        TrainConfig {
            features: FeatureConfig::default(),
            epochs: 24,
            learning_rate: 0.5,
            l2: 1e-6,
            seed: 20_261_202,
            balance: true,
        }
    }
}

/// A featurized example: active buckets and the class column.
#[derive(Debug, Clone, PartialEq)]
pub struct Sample {
    pub feats: Vec<u32>,
    pub label: usize,
}

/// Featurize `(text, class)` pairs against a class order.
pub fn featurize_all(cfg: &FeatureConfig, classes: &[TaskClass], data: &[(String, TaskClass)]) -> Vec<Sample> {
    data.iter()
        .map(|(text, class)| {
            // Same text the router sees: `normalize` trims the task text.
            let text = text.trim();
            let mut feats = Vec::new();
            featurize(cfg, text, &key_text(text), &mut feats);
            let label = classes.iter().position(|c| c == class).expect("class in class order");
            Sample { feats, label }
        })
        .collect()
}

/// Dense f32 model during training.
#[derive(Debug, Clone)]
pub struct DenseModel {
    pub dim: usize,
    pub n_classes: usize,
    pub weights: Vec<f32>,
    pub bias: Vec<f32>,
}

impl DenseModel {
    pub fn logits(&self, feats: &[u32]) -> Vec<f32> {
        let nc = self.n_classes;
        let mut z = self.bias.clone();
        if !feats.is_empty() {
            let v = 1.0 / (feats.len() as f32).sqrt();
            for &f in feats {
                let row = &self.weights[f as usize * nc..(f as usize + 1) * nc];
                for (zc, w) in z.iter_mut().zip(row) {
                    *zc += v * w;
                }
            }
        }
        z
    }
}

struct XorShift(u64);

impl XorShift {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// Train a dense model. `progress(epoch, mean_loss)` is called after every epoch.
pub fn train(cfg: &TrainConfig, n_classes: usize, data: &[Sample], mut progress: impl FnMut(u32, f32)) -> DenseModel {
    let dim = cfg.features.dim as usize;
    let nc = n_classes;
    let mut m = DenseModel { dim, n_classes: nc, weights: vec![0.0; dim * nc], bias: vec![0.0; nc] };
    let mut g2w = vec![0f32; dim * nc];
    let mut g2b = vec![0f32; nc];
    let mut counts = vec![0usize; nc];
    for s in data {
        counts[s.label] += 1;
    }
    let present = counts.iter().filter(|&&c| c > 0).count().max(1);
    let weight: Vec<f32> = counts
        .iter()
        .map(|&c| if cfg.balance && c > 0 { data.len() as f32 / (present as f32 * c as f32) } else { 1.0 })
        .collect();
    let mut order: Vec<usize> = (0..data.len()).collect();
    let mut rng = XorShift(cfg.seed.max(1));
    let eps = 1e-8f32;
    for epoch in 0..cfg.epochs {
        for i in (1..order.len()).rev() {
            let j = (rng.next() % (i as u64 + 1)) as usize;
            order.swap(i, j);
        }
        let mut loss = 0f64;
        for &idx in &order {
            let s = &data[idx];
            let p = softmax(&m.logits(&s.feats), 1.0);
            loss += -f64::from(p[s.label].max(1e-12).ln());
            let sw = weight[s.label];
            let v = if s.feats.is_empty() { 0.0 } else { 1.0 / (s.feats.len() as f32).sqrt() };
            for c in 0..nc {
                let err = (p[c] - if c == s.label { 1.0 } else { 0.0 }) * sw;
                let gb = err;
                g2b[c] += gb * gb;
                m.bias[c] -= cfg.learning_rate * gb / (g2b[c].sqrt() + eps);
                if err.abs() < 1e-7 {
                    continue;
                }
                for &f in &s.feats {
                    let k = f as usize * nc + c;
                    let g = err * v + cfg.l2 * m.weights[k];
                    g2w[k] += g * g;
                    m.weights[k] -= cfg.learning_rate * g / (g2w[k].sqrt() + eps);
                }
            }
        }
        progress(epoch + 1, (loss / data.len().max(1) as f64) as f32);
    }
    m
}

/// Mean negative log-likelihood of `logits` at temperature `t`.
pub fn nll(logits: &[(Vec<f32>, usize)], t: f32) -> f32 {
    let mut s = 0f64;
    for (z, y) in logits {
        let p = softmax(z, t);
        s += -f64::from(p[*y].max(1e-12).ln());
    }
    (s / logits.len().max(1) as f64) as f32
}

/// Temperature minimizing the dev NLL (golden-section search on [0.05, 10]).
pub fn fit_temperature(logits: &[(Vec<f32>, usize)]) -> f32 {
    let (mut a, mut b) = (0.05f32, 10.0f32);
    let gr = 0.618_034f32;
    let mut c = b - gr * (b - a);
    let mut d = a + gr * (b - a);
    for _ in 0..60 {
        if nll(logits, c) < nll(logits, d) {
            b = d;
        } else {
            a = c;
        }
        c = b - gr * (b - a);
        d = a + gr * (b - a);
    }
    (a + b) / 2.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learns_a_separable_toy_problem() {
        let classes = [TaskClass::Arith, TaskClass::Translate];
        let mut data = Vec::new();
        for i in 0..40 {
            data.push((format!("сколько будет {i} + {}", i * 3), TaskClass::Arith));
            data.push((format!("переведи на английский фразу номер {i}"), TaskClass::Translate));
        }
        let cfg = TrainConfig {
            features: FeatureConfig { dim: 4096, ..Default::default() },
            epochs: 8,
            ..Default::default()
        };
        let samples = featurize_all(&cfg.features, &classes, &data);
        let mut losses = Vec::new();
        let m = train(&cfg, 2, &samples, |_, l| losses.push(l));
        assert!(losses.last().unwrap() < losses.first().unwrap());
        let acc = samples
            .iter()
            .filter(|s| {
                let z = m.logits(&s.feats);
                (if z[0] > z[1] { 0 } else { 1 }) == s.label
            })
            .count();
        assert_eq!(acc, samples.len());
        let logits: Vec<_> = samples.iter().map(|s| (m.logits(&s.feats), s.label)).collect();
        let t = fit_temperature(&logits);
        assert!(t > 0.05 && t < 10.0);
        assert!(nll(&logits, t) <= nll(&logits, 1.0) + 1e-4);
    }
}
