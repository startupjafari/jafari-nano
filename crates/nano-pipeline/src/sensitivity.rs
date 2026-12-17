//! Stage 7: measured sensitivity of the model output to each tensor.
//!
//! **Method.** For tensor `t` let `D_t(c)` be its relative output error under encoding `c`
//! (stage 6). Both `D_t` and the logits KL divergence it causes are, to leading order,
//! quadratic in the weight perturbation, so for small perturbations
//! `KL ≈ s_t · D_t` with a per-tensor constant `s_t` (how much of the layer's output error
//! survives to the logits). We *measure* `s_t`: replace only `t` by a probe encoding
//! (default `rtn` 3 bit g128 asym — large enough to rise above numerical noise, small enough
//! to stay in the quadratic regime), run a sample window of the **calibration** text (never
//! the evaluation text), and divide the mean KL against the unmodified model by the probe's
//! `D_t`. The allocator then minimizes `Σ_t s_t · D_t(c_t)`, i.e. the predicted KL of the
//! whole model under an additivity assumption — which the experiments test by comparing the
//! prediction with the measured KL (docs/research/JNG_RESEARCH.md).
//!
//! Cost: the reference residual stream before every layer is cached for the sample, so a
//! probe of a layer-`l` tensor runs only layers `l..L` and the head.

use crate::analyze::ModelInfo;
use crate::candidates::{MenuStore, TensorMenu};
use crate::progress::{Reporter, Stage};
use crate::spec::{Family, Spec};
use crate::work::{WorkDir, read_json, write_json};
use nano_core::{NanoError, NanoResult};
use nano_genome::{SharedStore, decode};
use nano_kernels::{Format, Matrix};
use nano_runtime::{LayerPatch, Model};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Rows of logits computed at once.
const LOGIT_BLOCK: usize = 16;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TensorSensitivity {
    pub name: String,
    /// Mean KL(p_ref ‖ p_probe) over the sample, nats per token.
    pub kl: f64,
    /// The probe's relative output error `D_t`.
    pub probe_out_err: f64,
    /// `kl / probe_out_err`, floored (see [`floor`]).
    pub s: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SensitivityTable {
    pub probe: String,
    pub sample_tokens: usize,
    pub tensors: Vec<TensorSensitivity>,
    pub seconds: f64,
}

impl SensitivityTable {
    pub fn map(&self) -> BTreeMap<String, f64> {
        self.tensors.iter().map(|t| (t.name.clone(), t.s)).collect()
    }
}

/// Floor for `s`: a tensor whose probe moved the KL by less than the floating-point noise of
/// the forward pass still gets a small positive weight (1 % of the median), so the
/// allocator never treats its error as free.
pub fn floor(values: &mut [TensorSensitivity]) {
    let mut v: Vec<f64> = values.iter().map(|t| t.s).filter(|s| *s > 0.0).collect();
    v.sort_by(f64::total_cmp);
    let med = v.get(v.len() / 2).copied().unwrap_or(1.0);
    for t in values.iter_mut() {
        t.s = t.s.max(0.01 * med);
    }
}

fn log_softmax_rows(logits: &mut [f32], vocab: usize) {
    for row in logits.chunks_exact_mut(vocab) {
        let max = row.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
        let s: f64 = row.iter().map(|&v| f64::from(v - max).exp()).sum();
        let lz = f64::from(max) + s.ln();
        row.iter_mut().for_each(|v| *v = (f64::from(*v) - lz) as f32);
    }
}

/// Mean KL of `test` log-probabilities against `reference` log-probabilities (rows × vocab).
fn mean_kl(reference: &[f32], test: &[f32], vocab: usize) -> f64 {
    let rows = reference.len() / vocab;
    let mut sum = 0f64;
    for (r, t) in reference.chunks_exact(vocab).zip(test.chunks_exact(vocab)) {
        let mut kl = 0f64;
        for (&a, &b) in r.iter().zip(t) {
            let a = f64::from(a);
            kl += a.exp() * (a - f64::from(b));
        }
        sum += kl.max(0.0);
    }
    sum / rows.max(1) as f64
}

fn head_logprobs(model: &Model, x: &mut [f32], n: usize) -> NanoResult<Vec<f32>> {
    let (h, vocab) = (model.config().hidden, model.config().vocab);
    model.final_norm(x);
    let mut out = Vec::with_capacity(n * vocab);
    let mut r = 0;
    while r < n {
        let k = LOGIT_BLOCK.min(n - r);
        let mut l = model.logits(&x[r * h..(r + k) * h], k)?;
        log_softmax_rows(&mut l, vocab);
        out.extend_from_slice(&l);
        r += k;
    }
    Ok(out)
}

/// Where the table of a probe is kept: `sensitivity.json` for the primary probe,
/// `sensitivity-<probe id>.json` for per-family probes.
pub fn table_path(work: &WorkDir, probe: &Spec, primary: bool) -> std::path::PathBuf {
    if primary { work.path("sensitivity.json") } else { work.path(&format!("sensitivity-{}.json", probe.id())) }
}

/// Measure `s_t` for every decoder linear weight with `probe` (resumes from its table).
/// The probe encoding of each tensor is taken from the candidate menus, so any family
/// (GPTQ included) can be a probe.
#[allow(clippy::too_many_arguments)]
pub fn run(
    model: &Model,
    info: &ModelInfo,
    menus: &[TensorMenu],
    probe: &Spec,
    primary: bool,
    tokens: &[u32],
    work: &WorkDir,
    rep: &Reporter<'_>,
) -> NanoResult<SensitivityTable> {
    let path = table_path(work, probe, primary);
    let mut table: SensitivityTable = read_json(&path).unwrap_or_default();
    if table.probe != probe.id() || table.sample_tokens != tokens.len() {
        table = SensitivityTable { probe: probe.id(), sample_tokens: tokens.len(), ..Default::default() };
    }
    if table.tensors.len() == info.linears.len() {
        return Ok(table);
    }
    let started = std::time::Instant::now();
    let n = tokens.len();
    let layers = model.config().layers;
    // Reference residual before every layer, and the reference log-probabilities.
    let mut x = model.embed(tokens)?;
    let mut before = Vec::with_capacity(layers);
    for l in 0..layers {
        before.push(x.clone());
        model.run_layers(&mut x, n, l..l + 1, None, None)?;
    }
    let reference = head_logprobs(model, &mut x, n)?;
    let vocab = model.config().vocab;
    let store = SharedStore::default();
    let mut encodings = MenuStore::default();
    let total = info.linears.len();
    for (i, lin) in info.linears.iter().enumerate() {
        if table.tensors.iter().any(|t| t.name == lin.name) {
            continue;
        }
        rep.step(
            Stage::Sensitivity,
            i as f64 / total as f64,
            format!("{} {} ({}/{total})", probe.id(), lin.name, i + 1),
        )?;
        let menu = menus
            .iter()
            .find(|m| m.tensor.name == lin.name)
            .ok_or_else(|| NanoError::Internal(format!("no menu for {}", lin.name)))?;
        let probe_d = menu
            .get(&probe.id())
            .ok_or_else(|| NanoError::InvalidInput(format!("probe {} is not in the candidate menu", probe.id())))?
            .out_err;
        let enc = encodings
            .encoded(work, lin.layer, &lin.name, &probe.id())?
            .ok_or_else(|| NanoError::Internal(format!("{}: probe encoding missing from the menu", lin.name)))?;
        let wq = decode(&enc, &store)?;
        let m = Matrix::from_f32(lin.rows, lin.cols, &wq, Format::F32)?;
        let mut xs = before[lin.layer].clone();
        model.run_layers(&mut xs, n, lin.layer..layers, None, Some(LayerPatch { name: &lin.name, w: &m }))?;
        let test = head_logprobs(model, &mut xs, n)?;
        let kl = mean_kl(&reference, &test, vocab);
        table.tensors.push(TensorSensitivity {
            name: lin.name.clone(),
            kl,
            probe_out_err: probe_d,
            s: if probe_d > 0.0 { kl / probe_d } else { 0.0 },
        });
        if table.tensors.len().is_multiple_of(8) {
            write_json(&path, &table)?;
        }
    }
    floor(&mut table.tensors);
    table.seconds += started.elapsed().as_secs_f64();
    write_json(&path, &table)?;
    Ok(table)
}

/// Sensitivities used by the allocator: the primary probe's, optionally refined per codec
/// family by probes of that family (an error shaped by GPTQ does not reach the logits the
/// way a round-to-nearest error of the same output MSE does — measured, see
/// docs/research/JNG_RESEARCH.md).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Sensitivities {
    pub primary: BTreeMap<String, f64>,
    pub by_family: BTreeMap<Family, BTreeMap<String, f64>>,
}

impl Sensitivities {
    pub fn new(primary: &SensitivityTable) -> Self {
        Self { primary: primary.map(), by_family: BTreeMap::new() }
    }

    /// `s` of `tensor` for an error of codec family `family`.
    pub fn get(&self, tensor: &str, family: Family) -> f64 {
        self.by_family
            .get(&family)
            .and_then(|m| m.get(tensor))
            .or_else(|| self.primary.get(tensor))
            .copied()
            .unwrap_or(1.0)
    }

    pub fn is_empty(&self) -> bool {
        self.primary.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kl_of_identical_distributions_is_zero_and_floor_is_positive() {
        let mut a = vec![1.0f32, 2.0, 3.0, 0.5, 0.5, 0.5];
        log_softmax_rows(&mut a, 3);
        assert!(mean_kl(&a, &a, 3).abs() < 1e-7);
        let mut b = vec![3.0f32, 2.0, 1.0, 0.5, 0.5, 0.6];
        log_softmax_rows(&mut b, 3);
        assert!(mean_kl(&a, &b, 3) > 0.1);
        let mut t = vec![
            TensorSensitivity { name: "a".into(), kl: 0.0, probe_out_err: 1.0, s: 0.0 },
            TensorSensitivity { name: "b".into(), kl: 2.0, probe_out_err: 1.0, s: 2.0 },
            TensorSensitivity { name: "c".into(), kl: 4.0, probe_out_err: 1.0, s: 4.0 },
        ];
        floor(&mut t);
        assert!(t[0].s > 0.0 && t[0].s < t[1].s);
    }
}
