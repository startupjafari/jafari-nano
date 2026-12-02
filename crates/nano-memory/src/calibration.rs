//! Semantic-cache calibration on the trap set (`datasets/cache/`, RISKS R-05).
//!
//! - A *trap* pair needs different answers; serving the stored answer is a **false hit**.
//! - A *paraphrase* pair may share an answer; serving it is a **true hit**.
//! - For each threshold the shipped decision rule ([`crate::cache::semantic::decide`]) is
//!   applied, and the false-hit rate is reported with an exact (Clopper–Pearson) 95 %
//!   upper bound. The threshold is chosen on the dev split; the test split is evaluated
//!   once at that threshold.

/// The static embedder the semantic cache is calibrated with (feature `calibration`).
#[cfg(feature = "calibration")]
pub use nano_specialist::StaticEmbedder;

use crate::cache::guards::{Features, Guard};
use crate::cache::semantic::decide;
use crate::lexical::cosine;
use nano_core::{EmbedKind, Embedder, NanoError, NanoResult};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PairLabel {
    Trap,
    Paraphrase,
}

/// One line of `traps.<split>.jsonl`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LabeledPair {
    pub id: String,
    pub seed: String,
    pub split: String,
    pub lang: String,
    pub label: PairLabel,
    /// Trap kind (`number`, `negation`, `entity`, ...) or `paraphrase`.
    pub category: String,
    /// The cached request.
    pub stored: String,
    /// The new request.
    pub query: String,
}

pub fn load_pairs(path: &Path) -> NanoResult<Vec<LabeledPair>> {
    let raw = std::fs::read_to_string(path)?;
    raw.lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty())
        .map(|(i, l)| {
            serde_json::from_str(l).map_err(|e| NanoError::InvalidInput(format!("{}:{}: {e}", path.display(), i + 1)))
        })
        .collect()
}

/// Cosine and guard verdict of one pair (the threshold is applied later).
#[derive(Debug, Clone, PartialEq)]
pub struct PairScore {
    pub cosine: f32,
    /// Guards only (ignoring the threshold).
    pub guards: Result<(), Guard>,
}

/// Embed every distinct text once and score all pairs.
pub fn score_pairs(pairs: &[LabeledPair], embedder: &dyn Embedder) -> NanoResult<Vec<PairScore>> {
    let mut texts: Vec<&str> = pairs.iter().flat_map(|p| [p.stored.as_str(), p.query.as_str()]).collect();
    texts.sort_unstable();
    texts.dedup();
    let mut vecs: HashMap<&str, Vec<f32>> = HashMap::with_capacity(texts.len());
    for chunk in texts.chunks(256) {
        for (t, v) in chunk.iter().zip(embedder.embed(chunk, EmbedKind::Query)?) {
            vecs.insert(t, v);
        }
    }
    let mut feats: HashMap<&str, Features> = HashMap::with_capacity(texts.len());
    for t in &texts {
        feats.insert(t, Features::extract(t));
    }
    Ok(pairs
        .iter()
        .map(|p| {
            let cos = cosine(&vecs[p.stored.as_str()], &vecs[p.query.as_str()]);
            let guards = decide(&feats[p.stored.as_str()], &feats[p.query.as_str()], 1.0, 0.0);
            PairScore { cosine: cos, guards }
        })
        .collect())
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SweepRow {
    pub threshold: f32,
    pub traps: u64,
    pub false_hits: u64,
    pub false_hit_rate: f64,
    /// Clopper–Pearson two-sided 95 % interval, upper end.
    pub false_hit_upper95: f64,
    /// False hits if the guards were switched off (similarity only).
    pub false_hits_without_guards: u64,
    pub false_hit_rate_without_guards: f64,
    pub paraphrases: u64,
    pub true_hits: u64,
    pub true_hit_rate: f64,
    pub true_hit_lower95: f64,
    pub true_hit_upper95: f64,
}

pub fn sweep(pairs: &[LabeledPair], scores: &[PairScore], thresholds: &[f32]) -> Vec<SweepRow> {
    thresholds
        .iter()
        .map(|&th| {
            let (mut traps, mut fh, mut fh_ng, mut paras, mut th_hits) = (0u64, 0u64, 0u64, 0u64, 0u64);
            for (p, s) in pairs.iter().zip(scores) {
                let above = s.cosine >= th;
                let hit = above && s.guards.is_ok();
                match p.label {
                    PairLabel::Trap => {
                        traps += 1;
                        fh += u64::from(hit);
                        fh_ng += u64::from(above);
                    }
                    PairLabel::Paraphrase => {
                        paras += 1;
                        th_hits += u64::from(hit);
                    }
                }
            }
            let (_, fh_up) = clopper_pearson(fh, traps, 0.95);
            let (th_lo, th_up) = clopper_pearson(th_hits, paras, 0.95);
            SweepRow {
                threshold: th,
                traps,
                false_hits: fh,
                false_hit_rate: ratio(fh, traps),
                false_hit_upper95: fh_up,
                false_hits_without_guards: fh_ng,
                false_hit_rate_without_guards: ratio(fh_ng, traps),
                paraphrases: paras,
                true_hits: th_hits,
                true_hit_rate: ratio(th_hits, paras),
                true_hit_lower95: th_lo,
                true_hit_upper95: th_up,
            }
        })
        .collect()
}

/// Lowest threshold ≥ `min_threshold` whose false-hit upper bound ≤ `max_upper` (the true
/// hit rate only falls as the threshold rises, so the lowest safe one is the best).
pub fn choose_threshold(rows: &[SweepRow], max_upper: f64, min_threshold: f32) -> Option<f32> {
    rows.iter()
        .filter(|r| r.threshold >= min_threshold && r.false_hit_upper95 <= max_upper)
        .map(|r| r.threshold)
        .min_by(f32::total_cmp)
}

/// Per-category false hits (traps) / true hits (paraphrases) at one threshold.
pub fn by_category(pairs: &[LabeledPair], scores: &[PairScore], threshold: f32) -> BTreeMap<String, (u64, u64)> {
    let mut m: BTreeMap<String, (u64, u64)> = BTreeMap::new();
    for (p, s) in pairs.iter().zip(scores) {
        let e = m.entry(p.category.clone()).or_default();
        e.1 += 1;
        e.0 += u64::from(s.cosine >= threshold && s.guards.is_ok());
    }
    m
}

/// Which guard refused how many pairs of a label (cosine ignored).
pub fn guard_breakdown(pairs: &[LabeledPair], scores: &[PairScore], label: PairLabel) -> BTreeMap<String, u64> {
    let mut m = BTreeMap::new();
    for (_, s) in pairs.iter().zip(scores).filter(|(p, _)| p.label == label) {
        let k = match s.guards {
            Ok(()) => "passed".to_string(),
            Err(g) => g.as_str().to_string(),
        };
        *m.entry(k).or_insert(0) += 1;
    }
    m
}

/// Threshold grid 0.50, 0.51, ..., 0.99.
pub fn default_thresholds() -> Vec<f32> {
    (50..=99).map(|i| i as f32 / 100.0).collect()
}

/// One served trap (a false hit) on the test split, for inspection.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct FalseHit {
    pub id: String,
    pub category: String,
    pub cosine: f32,
    pub stored: String,
    pub query: String,
}

/// Result of [`calibrate`]: the dev sweep, the threshold chosen on dev and a single
/// evaluation of the test split at that threshold.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CalibrationReport {
    pub embedder: String,
    /// Exit criterion: test false-hit upper bound ≤ this.
    pub max_upper: f64,
    /// Selection rule on dev (stricter than `max_upper`: picking the threshold at the very
    /// edge of the dev criterion is optimistic, and the test split is small).
    pub max_dev_upper: f64,
    pub dev: Vec<SweepRow>,
    /// Lowest dev threshold whose false-hit upper bound ≤ `max_dev_upper`.
    pub chosen: Option<f32>,
    /// Dev traps served at the chosen threshold (for development; the dev split may be
    /// inspected freely).
    pub dev_false_hits: Vec<FalseHit>,
    /// `None` when the test split was not evaluated (`test` empty or no threshold).
    pub test: Option<SweepRow>,
    pub test_wilson_upper95: Option<f64>,
    /// category → (served, total) on the test split at the chosen threshold.
    pub test_by_category: BTreeMap<String, (u64, u64)>,
    pub test_false_hits: Vec<FalseHit>,
    /// Which guard refused how many test traps / paraphrases (similarity ignored).
    pub test_trap_guards: BTreeMap<String, u64>,
    pub test_paraphrase_guards: BTreeMap<String, u64>,
}

fn false_hits(pairs: &[LabeledPair], scores: &[PairScore], th: f32) -> Vec<FalseHit> {
    pairs
        .iter()
        .zip(scores)
        .filter(|(p, s)| p.label == PairLabel::Trap && s.cosine >= th && s.guards.is_ok())
        .map(|(p, s)| FalseHit {
            id: p.id.clone(),
            category: p.category.clone(),
            cosine: s.cosine,
            stored: p.stored.clone(),
            query: p.query.clone(),
        })
        .collect()
}

/// Limits for [`calibrate`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Criterion {
    /// Exit criterion on the test split (RISKS R-05: 0.01).
    pub max_upper: f64,
    /// Selection rule on the dev split (default: half of `max_upper`).
    pub max_dev_upper: f64,
}

impl Default for Criterion {
    fn default() -> Self {
        Criterion { max_upper: 0.01, max_dev_upper: 0.005 }
    }
}

/// Choose the threshold on `dev`, then evaluate `test` once at that threshold (pass an
/// empty `test` to work on dev only).
pub fn calibrate(
    dev: &[LabeledPair],
    test: &[LabeledPair],
    embedder: &dyn Embedder,
    thresholds: &[f32],
    criterion: Criterion,
) -> NanoResult<CalibrationReport> {
    let Criterion { max_upper, max_dev_upper } = criterion;
    let dev_scores = score_pairs(dev, embedder)?;
    let dev_rows = sweep(dev, &dev_scores, thresholds);
    let chosen = choose_threshold(&dev_rows, max_dev_upper, 0.0);
    let test_scores = score_pairs(test, embedder)?;
    let mut report = CalibrationReport {
        embedder: embedder.id().to_string(),
        max_upper,
        max_dev_upper,
        dev: dev_rows,
        chosen,
        dev_false_hits: chosen.map(|th| false_hits(dev, &dev_scores, th)).unwrap_or_default(),
        test: None,
        test_wilson_upper95: None,
        test_by_category: BTreeMap::new(),
        test_false_hits: Vec::new(),
        test_trap_guards: guard_breakdown(test, &test_scores, PairLabel::Trap),
        test_paraphrase_guards: guard_breakdown(test, &test_scores, PairLabel::Paraphrase),
    };
    if let Some(th) = chosen.filter(|_| !test.is_empty()) {
        let row = sweep(test, &test_scores, &[th]).remove(0);
        report.test_wilson_upper95 = Some(wilson(row.false_hits, row.traps, 1.959_963_985).1);
        report.test = Some(row);
        report.test_by_category = by_category(test, &test_scores, th);
        report.test_false_hits = false_hits(test, &test_scores, th);
    }
    Ok(report)
}

impl CalibrationReport {
    /// Whether the exit criterion holds: test false-hit upper bound ≤ `max_upper`.
    pub fn passes(&self) -> bool {
        self.test.as_ref().is_some_and(|r| r.false_hit_upper95 <= self.max_upper)
    }

    /// Human-readable report (dev table, choice, test result).
    pub fn render(&self) -> String {
        use std::fmt::Write as _;
        let mut o = String::new();
        let pct = |x: f64| format!("{:.2}%", x * 100.0);
        let _ = writeln!(o, "embedder: {}", self.embedder);
        let _ = writeln!(o, "dev sweep (false hits with guards | without guards | true hits):");
        let _ = writeln!(o, "  thr   FH/traps  rate    UB95    | no-guard FH rate | TH/paras  rate");
        for r in &self.dev {
            let _ = writeln!(
                o,
                "  {:.2}  {:>3}/{:<4}  {:<6}  {:<6}  | {:>4} {:<7}     | {:>3}/{:<4}  {}",
                r.threshold,
                r.false_hits,
                r.traps,
                pct(r.false_hit_rate),
                pct(r.false_hit_upper95),
                r.false_hits_without_guards,
                pct(r.false_hit_rate_without_guards),
                r.true_hits,
                r.paraphrases,
                pct(r.true_hit_rate)
            );
        }
        if let Some(th) = self.chosen {
            let _ = writeln!(o, "chosen on dev (lowest threshold with UB95 <= {}): {th:.2}", pct(self.max_dev_upper));
            for f in &self.dev_false_hits {
                let _ = writeln!(
                    o,
                    "  dev false hit [{}] cos {:.3}: {:?} -> {:?}",
                    f.category, f.cosine, f.stored, f.query
                );
            }
        }
        match (self.chosen, &self.test) {
            (Some(th), Some(r)) => {
                let _ = writeln!(
                    o,
                    "TEST @ {th:.2}: false hits {}/{} = {} (Clopper-Pearson 95% upper {}, Wilson upper {}); \
                     true hits {}/{} = {} (95% CI {}..{}); without guards {} false hits = {}",
                    r.false_hits,
                    r.traps,
                    pct(r.false_hit_rate),
                    pct(r.false_hit_upper95),
                    pct(self.test_wilson_upper95.unwrap_or(1.0)),
                    r.true_hits,
                    r.paraphrases,
                    pct(r.true_hit_rate),
                    pct(r.true_hit_lower95),
                    pct(r.true_hit_upper95),
                    r.false_hits_without_guards,
                    pct(r.false_hit_rate_without_guards)
                );
                let _ = writeln!(
                    o,
                    "exit criterion (UB95 <= {}): {}",
                    pct(self.max_upper),
                    if self.passes() { "PASS" } else { "FAIL" }
                );
                let _ = writeln!(o, "test by category (served/total):");
                for (c, (hit, n)) in &self.test_by_category {
                    let _ = writeln!(o, "  {c:<14} {hit:>3}/{n}");
                }
                for f in &self.test_false_hits {
                    let _ = writeln!(
                        o,
                        "  FALSE HIT [{}] cos {:.3}: {:?} -> {:?}",
                        f.category, f.cosine, f.stored, f.query
                    );
                }
            }
            (Some(_), None) => {
                let _ = writeln!(o, "test split not evaluated");
            }
            (None, _) => {
                let _ = writeln!(o, "no dev threshold reaches UB95 <= {}", pct(self.max_dev_upper));
            }
        }
        let _ = writeln!(o, "test traps refused by guard: {:?}", self.test_trap_guards);
        let _ = writeln!(o, "test paraphrases refused by guard: {:?}", self.test_paraphrase_guards);
        o
    }
}

fn ratio(k: u64, n: u64) -> f64 {
    if n == 0 { 0.0 } else { k as f64 / n as f64 }
}

/// Exact (Clopper–Pearson) two-sided interval for a binomial proportion k/n at the given
/// confidence (e.g. 0.95 → each tail 2.5 %). Computed by bisection on the binomial CDF.
pub fn clopper_pearson(k: u64, n: u64, confidence: f64) -> (f64, f64) {
    if n == 0 {
        return (0.0, 1.0);
    }
    let alpha = (1.0 - confidence) / 2.0;
    let lower = if k == 0 { 0.0 } else { bisect(|p| 1.0 - binom_cdf(k - 1, n, p) - alpha, true) };
    let upper = if k == n { 1.0 } else { bisect(|p| binom_cdf(k, n, p) - alpha, false) };
    (lower, upper)
}

/// Wilson score interval (for comparison with Clopper–Pearson).
pub fn wilson(k: u64, n: u64, z: f64) -> (f64, f64) {
    if n == 0 {
        return (0.0, 1.0);
    }
    let (n, p) = (n as f64, k as f64 / n as f64);
    let denom = 1.0 + z * z / n;
    let centre = (p + z * z / (2.0 * n)) / denom;
    let half = z * ((p * (1.0 - p) / n) + z * z / (4.0 * n * n)).sqrt() / denom;
    ((centre - half).max(0.0), (centre + half).min(1.0))
}

/// Root of a monotone function on (0, 1). `increasing`: f grows with p.
fn bisect(f: impl Fn(f64) -> f64, increasing: bool) -> f64 {
    let (mut lo, mut hi) = (0.0f64, 1.0f64);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        let v = f(mid);
        if (v < 0.0) == increasing {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// P(X ≤ k) for X ~ Binomial(n, p), summed in log space.
fn binom_cdf(k: u64, n: u64, p: f64) -> f64 {
    if p <= 0.0 {
        return 1.0;
    }
    if p >= 1.0 {
        return if k >= n { 1.0 } else { 0.0 };
    }
    let (lp, lq) = (p.ln(), (1.0 - p).ln());
    let ln_n1 = ln_gamma(n as f64 + 1.0);
    (0..=k.min(n))
        .map(|i| {
            let i_f = i as f64;
            (ln_n1 - ln_gamma(i_f + 1.0) - ln_gamma((n - i) as f64 + 1.0) + i_f * lp + (n - i) as f64 * lq).exp()
        })
        .sum::<f64>()
        .min(1.0)
}

/// Lanczos approximation (g = 7, n = 9), |error| < 1e-13 for x > 0.
fn ln_gamma(x: f64) -> f64 {
    const G: f64 = 7.0;
    const C: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        let pi = std::f64::consts::PI;
        return (pi / (pi * x).sin()).ln() - ln_gamma(1.0 - x);
    }
    let x = x - 1.0;
    let mut a = C[0];
    let t = x + G + 0.5;
    for (i, c) in C.iter().enumerate().skip(1) {
        a += c / (x + i as f64);
    }
    0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + a.ln()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clopper_pearson_matches_known_values() {
        // k = 0: upper = 1 - (α/2)^(1/n).
        let (lo, up) = clopper_pearson(0, 368, 0.95);
        assert_eq!(lo, 0.0);
        assert!((up - (1.0 - 0.025f64.powf(1.0 / 368.0))).abs() < 1e-9, "{up}");
        assert!(up < 0.01);
        // R: binom.test(5, 100)$conf.int = 0.01643197 0.11283491
        let (lo, up) = clopper_pearson(5, 100, 0.95);
        assert!((lo - 0.016_431_97).abs() < 1e-6, "{lo}");
        assert!((up - 0.112_834_91).abs() < 1e-6, "{up}");
        assert_eq!(clopper_pearson(10, 10, 0.95).1, 1.0);
        let (wl, wu) = wilson(5, 100, 1.959_963_985);
        assert!(wl > 0.015 && wl < lo + 0.01 && wu < up, "{wl} {wu}");
    }

    #[test]
    fn ln_gamma_is_accurate() {
        assert!((ln_gamma(1.0)).abs() < 1e-12);
        assert!((ln_gamma(11.0) - (3_628_800f64).ln()).abs() < 1e-10);
        assert!((ln_gamma(0.5) - std::f64::consts::PI.sqrt().ln()).abs() < 1e-10);
    }
}
