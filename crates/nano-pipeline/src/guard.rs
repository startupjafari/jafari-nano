//! Stages 4 and 10: baseline quality and the Quality Guard (ТЗ-3 §18).
//!
//! Evaluation text is **held out**: never used for calibration, sensitivity or allocation.
//! The baseline stage runs the source model once over fixed disjoint windows and caches its
//! final normalized hidden states (`n × hidden` f32 — 29 MB for 8192 tokens of Qwen2.5).
//! Evaluating a candidate model runs it over the same windows; reference logits are
//! recomputed from the cached hidden states with the source model's `lm_head`, so the
//! comparison never holds full-vocabulary distributions of all positions (8192 × 151936 f32
//! would be 5 GB). Per window of `ctx` tokens, positions `0..ctx−1` predict the next token
//! and are scored (the last token has no target).
//!
//! Metrics: perplexity (`exp` of the mean next-token NLL), `ppl_ratio = ppl/ppl_ref`, mean
//! `KL(p_ref ‖ p_test)` in nats, top-1 agreement with the reference argmax, and top-1
//! accuracy against the text.
//!
//! The repair loop: if a thresholds check fails, the most sensitive tensors move up their
//! own rate–distortion front ([`crate::allocation::repair`]), only those are re-assembled
//! from the cached encodings, and the model is evaluated again — at most `max_repairs`
//! times. The last **passing** model is kept; when none passes, the run reports failure with
//! the true numbers of the best attempt and does not present it as passing.

use crate::data;
use crate::profile::Thresholds;
use crate::progress::{Reporter, Stage};
use crate::work::{WorkDir, read_f32, read_json, write_f32, write_json};
use nano_core::{NanoError, NanoResult};
use nano_runtime::Model;
use serde::{Deserialize, Serialize};

/// Rows of logits computed at once.
const BLOCK: usize = 32;

/// Quality of one model on the held-out windows.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct Quality {
    pub tokens_scored: usize,
    pub ppl: f64,
    pub ppl_ref: f64,
    pub ppl_ratio: f64,
    pub mean_kl: f64,
    /// Share of positions whose argmax equals the reference argmax.
    pub top1_agreement: f64,
    /// Next-token accuracy against the text.
    pub top1_accuracy: f64,
    pub seconds: f64,
}

impl Quality {
    pub fn passes(&self, t: &Thresholds) -> bool {
        self.mean_kl <= t.max_kl + 1e-12
            && self.ppl_ratio <= t.max_ppl_ratio + 1e-12
            && self.top1_agreement >= t.min_top1 - 1e-12
    }

    /// The thresholds that failed, readable.
    pub fn failures(&self, t: &Thresholds) -> Vec<String> {
        let mut v = Vec::new();
        if self.mean_kl > t.max_kl + 1e-12 {
            v.push(format!("mean KL {:.4} > {}", self.mean_kl, t.max_kl));
        }
        if self.ppl_ratio > t.max_ppl_ratio + 1e-12 {
            v.push(format!("ppl ratio {:.4} > {}", self.ppl_ratio, t.max_ppl_ratio));
        }
        if self.top1_agreement < t.min_top1 - 1e-12 {
            v.push(format!("top-1 agreement {:.4} < {}", self.top1_agreement, t.min_top1));
        }
        v
    }
}

/// Anything that can score a candidate model file (the runtime evaluator, or a fake in tests).
pub trait Evaluator {
    fn evaluate(&mut self, jng: &std::path::Path) -> NanoResult<Quality>;
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct RefMeta {
    tokens: usize,
    ctx: usize,
    hidden: usize,
    nll_ref: f64,
    scored: usize,
    top1_accuracy: f64,
    text: String,
}

/// The cached reference of the held-out text.
#[derive(Debug)]
pub struct Reference {
    pub tokens: Vec<u32>,
    pub ctx: usize,
    hidden_states: Vec<f32>,
    meta: RefMeta,
}

impl Reference {
    pub fn ppl(&self) -> f64 {
        (self.meta.nll_ref / self.meta.scored.max(1) as f64).exp()
    }

    pub fn top1_accuracy(&self) -> f64 {
        self.meta.top1_accuracy
    }

    pub fn scored(&self) -> usize {
        self.meta.scored
    }
}

fn log_softmax(row: &mut [f32]) {
    let max = row.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
    let s: f64 = row.iter().map(|&v| f64::from(v - max).exp()).sum();
    let lz = f64::from(max) + s.ln();
    row.iter_mut().for_each(|v| *v = (f64::from(*v) - lz) as f32);
}

fn argmax(row: &[f32]) -> usize {
    let mut best = 0;
    for (i, &v) in row.iter().enumerate() {
        if v > row[best] {
            best = i;
        }
    }
    best
}

/// Final normalized hidden states of every window (`[tokens, hidden]`).
fn hidden_states(model: &Model, tokens: &[u32], ctx: usize, rep: &Reporter<'_>, stage: Stage) -> NanoResult<Vec<f32>> {
    let h = model.config().hidden;
    let wins = data::windows(tokens.len(), ctx);
    let mut out = Vec::with_capacity(tokens.len() * h);
    for (i, &(b, e)) in wins.iter().enumerate() {
        rep.cancel.check()?;
        rep.emit(stage, i as f64 / wins.len() as f64, format!("window {}/{}", i + 1, wins.len()));
        let mut cache = model.new_cache(e - b)?;
        out.extend_from_slice(&model.forward(&tokens[b..e], &mut cache, None)?);
    }
    Ok(out)
}

/// Run (or load from the work dir) the source model over the held-out windows.
pub fn baseline(
    model: &Model,
    tokens: &[u32],
    ctx: usize,
    text_id: &str,
    work: &WorkDir,
    rep: &Reporter<'_>,
) -> NanoResult<Reference> {
    let h = model.config().hidden;
    let meta_p = work.path("ref_heldout.json");
    let x_p = work.path("ref_heldout.f32");
    if let Ok(meta) = read_json::<RefMeta>(&meta_p)
        && meta.tokens == tokens.len()
        && meta.ctx == ctx
        && meta.hidden == h
        && meta.text == text_id
    {
        let hidden_states = read_f32(&x_p, tokens.len() * h)?;
        return Ok(Reference { tokens: tokens.to_vec(), ctx, hidden_states, meta });
    }
    let hs = hidden_states(model, tokens, ctx, rep, Stage::Baseline)?;
    let vocab = model.config().vocab;
    let (mut nll, mut scored, mut correct) = (0f64, 0usize, 0usize);
    for (b, e) in data::windows(tokens.len(), ctx) {
        let mut r = b;
        while r + 1 < e {
            let k = BLOCK.min(e - 1 - r);
            let mut lg = model.logits(&hs[r * h..(r + k) * h], k)?;
            for (i, row) in lg.chunks_exact_mut(vocab).enumerate() {
                log_softmax(row);
                let target = tokens[r + i + 1] as usize;
                nll -= f64::from(row[target]);
                correct += usize::from(argmax(row) == target);
                scored += 1;
            }
            r += k;
        }
    }
    let meta = RefMeta {
        tokens: tokens.len(),
        ctx,
        hidden: h,
        nll_ref: nll,
        scored,
        top1_accuracy: correct as f64 / scored.max(1) as f64,
        text: text_id.to_string(),
    };
    write_f32(&x_p, &hs)?;
    write_json(&meta_p, &meta)?;
    Ok(Reference { tokens: tokens.to_vec(), ctx, hidden_states: hs, meta })
}

/// Compare `test` against the reference (`reference_model` supplies the reference
/// `lm_head`; only its embeddings / head are touched).
pub fn compare(reference_model: &Model, r: &Reference, test: &Model, rep: &Reporter<'_>) -> NanoResult<Quality> {
    let started = std::time::Instant::now();
    let (h, vocab) = (test.config().hidden, test.config().vocab);
    if reference_model.config().vocab != vocab || reference_model.config().hidden != h {
        return Err(NanoError::InvalidInput("test model and reference differ in vocabulary or width".into()));
    }
    let hs = hidden_states(test, &r.tokens, r.ctx, rep, Stage::QualityGuard)?;
    let (mut nll, mut kl, mut agree, mut correct, mut scored) = (0f64, 0f64, 0usize, 0usize, 0usize);
    for (b, e) in data::windows(r.tokens.len(), r.ctx) {
        let mut p = b;
        while p + 1 < e {
            rep.cancel.check()?;
            let k = BLOCK.min(e - 1 - p);
            let mut lt = test.logits(&hs[p * h..(p + k) * h], k)?;
            let mut lr = reference_model.logits(&r.hidden_states[p * h..(p + k) * h], k)?;
            for (i, (rt, rr)) in lt.chunks_exact_mut(vocab).zip(lr.chunks_exact_mut(vocab)).enumerate() {
                log_softmax(rt);
                log_softmax(rr);
                let target = r.tokens[p + i + 1] as usize;
                nll -= f64::from(rt[target]);
                let mut d = 0f64;
                for (&a, &bq) in rr.iter().zip(rt.iter()) {
                    let a = f64::from(a);
                    d += a.exp() * (a - f64::from(bq));
                }
                kl += d.max(0.0);
                let am = argmax(rt);
                agree += usize::from(am == argmax(rr));
                correct += usize::from(am == target);
                scored += 1;
            }
            p += k;
        }
    }
    let n = scored.max(1) as f64;
    let ppl = (nll / n).exp();
    Ok(Quality {
        tokens_scored: scored,
        ppl,
        ppl_ref: r.ppl(),
        ppl_ratio: ppl / r.ppl(),
        mean_kl: kl / n,
        top1_agreement: agree as f64 / n,
        top1_accuracy: correct as f64 / n,
        seconds: started.elapsed().as_secs_f64(),
    })
}

/// The runtime evaluator: opens a `.jng` with `nano_runtime::jng::open` (native repack on)
/// and compares it against the cached reference.
#[derive(Debug)]
pub struct RuntimeEvaluator<'a> {
    pub reference_model: &'a Model,
    pub reference: &'a Reference,
    pub threads: usize,
    pub rep: &'a Reporter<'a>,
}

impl Evaluator for RuntimeEvaluator<'_> {
    fn evaluate(&mut self, jng: &std::path::Path) -> NanoResult<Quality> {
        let opts = nano_runtime::jng::JngRunOptions { threads: self.threads, ..Default::default() };
        let (m, _) = nano_runtime::jng::open(jng, &opts)?;
        compare(self.reference_model, self.reference, &m, self.rep)
    }
}

/// One evaluated attempt of the Quality Guard.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Attempt {
    pub iteration: usize,
    pub method: String,
    pub body_bits: f64,
    pub file_bytes: u64,
    pub quality: Quality,
    pub passed: bool,
    pub failures: Vec<String>,
    /// Tensors whose encoding changed relative to the previous attempt.
    pub changed: Vec<String>,
}

/// The outcome of the guard.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GuardOutcome {
    pub thresholds: Thresholds,
    pub attempts: Vec<Attempt>,
    /// Index into `attempts` of the kept (passing) model; `None` = no attempt passed.
    pub kept: Option<usize>,
}

/// Run the guard loop, generic over the plan type so it is testable with a fake evaluator:
/// `assemble(plan, iteration) → (path, bytes)` writes a candidate file,
/// `next(plan, iteration) → Option<(plan, changed)>` proposes a repair.
/// Writes the candidate file of a plan: `(plan, iteration) → (path, bytes)`.
pub type AssembleFn<'a, P> = dyn FnMut(&P, usize) -> NanoResult<(std::path::PathBuf, u64)> + 'a;
/// Proposes a repaired plan: `(plan, iteration) → Some((plan, changed tensors))`.
pub type NextFn<'a, P> = dyn Fn(&P, usize) -> NanoResult<Option<(P, Vec<String>)>> + 'a;

#[allow(clippy::too_many_arguments)]
pub fn run_loop<P: Clone>(
    first: P,
    thresholds: Thresholds,
    max_repairs: usize,
    eval: &mut dyn Evaluator,
    body_bits: &dyn Fn(&P) -> f64,
    method: &dyn Fn(&P) -> String,
    assemble: &mut AssembleFn<'_, P>,
    next: &NextFn<'_, P>,
    rep: &Reporter<'_>,
) -> NanoResult<(GuardOutcome, Option<(P, std::path::PathBuf)>)> {
    let mut plan = first;
    let mut changed = Vec::new();
    let mut attempts = Vec::new();
    for it in 0..=max_repairs {
        rep.cancel.check()?;
        rep.emit(Stage::QualityGuard, it as f64 / (max_repairs + 1) as f64, format!("attempt {}", it + 1));
        let (path, bytes) = assemble(&plan, it)?;
        let q = eval.evaluate(&path)?;
        let passed = q.passes(&thresholds);
        attempts.push(Attempt {
            iteration: it,
            method: method(&plan),
            body_bits: body_bits(&plan),
            file_bytes: bytes,
            quality: q,
            passed,
            failures: q.failures(&thresholds),
            changed: std::mem::take(&mut changed),
        });
        if passed {
            let outcome = GuardOutcome { thresholds, kept: Some(attempts.len() - 1), attempts };
            return Ok((outcome, Some((plan, path))));
        }
        if it == max_repairs {
            break;
        }
        match next(&plan, it + 1)? {
            Some((p, c)) => {
                plan = p;
                changed = c;
            }
            None => break,
        }
    }
    Ok((GuardOutcome { thresholds, attempts, kept: None }, None))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::progress::CancelToken;

    /// Quality improves by a fixed KL step per repair; the file grows.
    struct Fake {
        kl: Vec<f64>,
        calls: usize,
    }

    impl Evaluator for Fake {
        fn evaluate(&mut self, _: &std::path::Path) -> NanoResult<Quality> {
            let kl = self.kl[self.calls.min(self.kl.len() - 1)];
            self.calls += 1;
            Ok(Quality {
                mean_kl: kl,
                ppl_ratio: 1.0 + kl,
                top1_agreement: 1.0 - kl,
                ppl: 1.0,
                ppl_ref: 1.0,
                ..Default::default()
            })
        }
    }

    fn go(
        kls: Vec<f64>,
        max_repairs: usize,
        repairs_available: usize,
    ) -> (GuardOutcome, Option<(usize, std::path::PathBuf)>, usize) {
        let sink = |_: &crate::progress::ProgressEvent| {};
        let rep = Reporter::new(&sink, CancelToken::default());
        let mut fake = Fake { kl: kls, calls: 0 };
        let t = Thresholds { max_kl: 0.1, max_ppl_ratio: 1.1, min_top1: 0.8 };
        let mut assembled = 0;
        let (o, kept) = run_loop(
            0usize,
            t,
            max_repairs,
            &mut fake,
            &|p| 2.0 + *p as f64,
            &|p| format!("plan {p}"),
            &mut |p, _| {
                assembled += 1;
                Ok((std::path::PathBuf::from(format!("m{p}.jng")), 100 + *p as u64))
            },
            &|p, _| Ok(if *p < repairs_available { Some((p + 1, vec![format!("t{p}")])) } else { None }),
            &rep,
        )
        .unwrap();
        (o, kept, assembled)
    }

    #[test]
    fn passes_first_time_without_repairs() {
        let (o, kept, n) = go(vec![0.05], 3, 3);
        assert_eq!((o.kept, n), (Some(0), 1));
        assert_eq!(kept.unwrap().0, 0);
    }

    #[test]
    fn repairs_until_it_passes_and_keeps_that_model() {
        let (o, kept, n) = go(vec![0.4, 0.2, 0.08, 0.01], 3, 3);
        assert_eq!(n, 3);
        assert_eq!(o.kept, Some(2));
        assert_eq!(kept.unwrap().0, 2);
        assert!(!o.attempts[0].passed && !o.attempts[0].failures.is_empty());
        assert_eq!(o.attempts[2].changed, vec!["t1".to_string()]);
        assert!(o.attempts[2].body_bits > o.attempts[0].body_bits);
    }

    #[test]
    fn reports_failure_honestly_when_nothing_passes() {
        // Bounded by max_repairs …
        let (o, kept, n) = go(vec![0.5, 0.4, 0.3, 0.2, 0.15], 2, 10);
        assert_eq!((o.kept, n, o.attempts.len()), (None, 3, 3));
        assert!(kept.is_none());
        assert!(o.attempts.iter().all(|a| !a.passed && a.quality.mean_kl > 0.1));
        // … and by the repairs that exist.
        let (o, _, n) = go(vec![0.5, 0.4], 5, 1);
        assert_eq!((o.kept, n), (None, 2));
    }
}
