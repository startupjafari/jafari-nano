//! Stage 6: per-tensor candidate menus with measured output error.
//!
//! Every decoder linear weight is encoded with every candidate [`Spec`], decoded, and scored
//! by **true stored bits** (`Encoded::stored_bytes`: payload, scales, params, corrections)
//! and **relative output error with the real Hessian** of its input
//! ([`crate::quad::Quad::relative`]). The encodings are kept in `menu/layer_NNN.jng` (one
//! `.jng` set per layer, tensor `"<weight>#<spec id>"`), so allocation, the experiments and
//! the Quality Guard's repairs assemble models by *copying* chosen encodings — nothing is
//! encoded twice. A layer is finished when its `.json` summary exists; an interrupted run
//! resumes at the first unfinished layer.
//!
//! GPTQ: one factorization per (Hessian, rotation) serves every bit width
//! ([`nano_genome::gptq::factor`]); q/k/v share one Hessian and so one factor, as do
//! gate/up.

use crate::analyze::{LinearInfo, ModelInfo};
use crate::calib::LayerCalib;
use crate::progress::{Reporter, Stage};
use crate::quad::Quad;
use crate::spec::{Family, Spec};
use crate::work::{WorkDir, fingerprint, read_json, write_json};
use nano_core::{NanoError, NanoResult};
use nano_genome::gptq::{Factor, factor, quantize_with};
use nano_genome::metrics::compare;
use nano_genome::rotate::Rotation;
use nano_genome::scalar::{CODEC as RTN, RtnConfig};
use nano_genome::{Calibration, EncodeCtx, Encoded, SharedStore, TensorView, decode};
use nano_jng::{JngOptions, JngReader, JngWriter};
use nano_kernels::Exec;
use nano_tensor::TensorSource;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::time::Instant;

/// GPTQ damping (fraction of the mean Hessian diagonal), as in the reference code.
pub const GPTQ_DAMP: f64 = 0.01;

/// One measured candidate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Candidate {
    pub spec: Spec,
    pub id: String,
    pub family: Family,
    pub codec: String,
    pub stored_bytes: u64,
    pub bits: f64,
    /// `tr(ΔW H ΔWᵀ) / tr(W H Wᵀ)`: relative output MSE on the calibration distribution.
    pub out_err: f64,
    pub rel_fro: f64,
    /// Executable by the runtime's int4/int8 kernels after an exact repack.
    pub native: bool,
    pub encode_seconds: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorMenu {
    pub tensor: LinearInfo,
    pub candidates: Vec<Candidate>,
    /// Candidates that failed to encode (e.g. a group that does not fit), with the error.
    pub failures: Vec<(String, String)>,
}

impl TensorMenu {
    pub fn get(&self, id: &str) -> Option<&Candidate> {
        self.candidates.iter().find(|c| c.id == id)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerMenu {
    pub layer: usize,
    pub specs: String,
    pub tensors: Vec<TensorMenu>,
    pub seconds: f64,
}

pub fn layer_jng(work: &WorkDir, layer: usize) -> PathBuf {
    work.path(&format!("menu/layer_{layer:03}.jng"))
}

fn layer_json(work: &WorkDir, layer: usize) -> PathBuf {
    work.path(&format!("menu/layer_{layer:03}.json"))
}

/// Name of a candidate encoding inside a layer's menu set.
pub fn key(tensor: &str, spec_id: &str) -> String {
    format!("{tensor}#{spec_id}")
}

/// GPTQ encoding with a precomputed factor (and rotation for the Hadamard variant).
fn gptq_encode(spec: &Spec, t: &TensorView<'_>, f: &Factor, rot: Option<&Rotation>, seed: u64) -> NanoResult<Encoded> {
    let Spec::Gptq { bits, group, sym, rotate } = *spec else {
        return Err(NanoError::Internal("gptq_encode on a non-GPTQ spec".into()));
    };
    let cfg = RtnConfig::new(bits, group, sym);
    if rotate {
        let rot = rot.ok_or_else(|| NanoError::Internal("rotated GPTQ without a rotation".into()))?;
        let w = rot.rotate_rows(t.data, t.rows);
        let q = quantize_with(&cfg, &w, t.rows, rot.p, f)?;
        return Ok(rot.encoded(&q, seed, "gptq", t.shape));
    }
    let q = quantize_with(&cfg, t.data, t.rows, t.cols, f)?;
    let (params, payload) = q.to_parts("gptq");
    Ok(Encoded {
        codec: RTN.into(),
        params,
        payload,
        shape: t.shape.to_vec(),
        shared_refs: Vec::new(),
        correction: None,
    })
}

/// Factors of one Hessian group, built on first use.
struct Factors {
    group: String,
    plain: Option<Factor>,
    rotated: Option<(Rotation, Factor)>,
}

/// Build (or resume) the menus of every layer.
#[allow(clippy::too_many_arguments)]
pub fn run(
    src: &dyn TensorSource,
    info: &ModelInfo,
    specs: &[Spec],
    work: &WorkDir,
    exec: &Exec,
    seed: u64,
    rep: &Reporter<'_>,
) -> NanoResult<Vec<TensorMenu>> {
    let fp = fingerprint(&(specs, seed));
    let mut all = Vec::new();
    for l in 0..info.layers {
        let json = layer_json(work, l);
        if let Ok(m) = read_json::<LayerMenu>(&json)
            && m.specs == fp
            && layer_jng(work, l).exists()
        {
            all.extend(m.tensors);
            continue;
        }
        rep.step(Stage::Candidates, l as f64 / info.layers as f64, format!("layer {l}/{}", info.layers))?;
        let started = Instant::now();
        let tensors = build_layer(src, info, l, specs, work, exec, seed, rep)?;
        let m = LayerMenu { layer: l, specs: fp.clone(), tensors, seconds: started.elapsed().as_secs_f64() };
        write_json(&json, &m)?;
        all.extend(m.tensors);
    }
    Ok(all)
}

#[allow(clippy::too_many_arguments)]
fn build_layer(
    src: &dyn TensorSource,
    info: &ModelInfo,
    layer: usize,
    specs: &[Spec],
    work: &WorkDir,
    exec: &Exec,
    seed: u64,
    rep: &Reporter<'_>,
) -> NanoResult<Vec<TensorMenu>> {
    let cal = LayerCalib::open(work, layer)?;
    let path = layer_jng(work, layer);
    let tmp = crate::work::tmp_path(&path);
    let mut writer = JngWriter::create(&tmp, JngOptions::default())?;
    let mut menus = Vec::new();
    let mut factors: Option<Factors> = None;
    let mut quad: Option<(String, Quad, Vec<f32>)> = None;
    let store = SharedStore::default();
    for lin in info.linears.iter().filter(|l| l.layer == layer) {
        rep.cancel.check()?;
        if quad.as_ref().is_none_or(|q| q.0 != lin.group) {
            factors = None; // free the previous group's factors first
            let h = cal.hessian(&lin.group)?;
            quad = Some((lin.group.clone(), Quad::new(&h, lin.cols)?, h));
        }
        let (_, q, h) = quad.as_ref().expect("set above");
        let imp = cal.importance(&lin.name)?;
        let w = src.read_f32(&lin.name)?;
        let shape = [lin.rows as u64, lin.cols as u64];
        let view = TensorView::new(&lin.name, &shape, &w)?;
        let ctx = EncodeCtx {
            target_bits: 4.0,
            seed,
            calibration: Calibration { importance: Some(&imp), hessian: Some(h) },
            shared: None,
        };
        let denom = q.form(exec, &w)?;
        let mut cands = Vec::new();
        let mut failures = Vec::new();
        for spec in specs {
            let t0 = Instant::now();
            let enc = match spec {
                Spec::Gptq { rotate, .. } => {
                    if factors.as_ref().is_none_or(|f| f.group != lin.group) {
                        factors = Some(Factors { group: lin.group.clone(), plain: None, rotated: None });
                    }
                    let f = factors.as_mut().expect("set above");
                    if *rotate {
                        if f.rotated.is_none() {
                            let rot = Rotation::new(lin.cols, seed);
                            let hr = rot.rotate_hessian(h);
                            let fr = factor(&hr, rot.p, true, GPTQ_DAMP)?;
                            f.rotated = Some((rot, fr));
                        }
                        let (rot, fr) = f.rotated.as_ref().expect("set above");
                        gptq_encode(spec, &view, fr, Some(rot), seed)
                    } else {
                        if f.plain.is_none() {
                            f.plain = Some(factor(h, lin.cols, true, GPTQ_DAMP)?);
                        }
                        gptq_encode(spec, &view, f.plain.as_ref().expect("set above"), None, seed)
                    }
                }
                other => match other.codec() {
                    Some(c) => c.encode(&view, &ctx),
                    None => Err(NanoError::Internal(format!("no codec for {}", other.id()))),
                },
            };
            let enc = match enc {
                Ok(e) => e,
                Err(e) => {
                    failures.push((spec.id(), e.to_string()));
                    continue;
                }
            };
            let secs = t0.elapsed().as_secs_f64();
            let back = decode(&enc, &store)?;
            let out_err = q.relative(exec, &w, &back, Some(denom))?;
            let stats = compare(&w, &back, lin.cols, None);
            cands.push(Candidate {
                spec: spec.clone(),
                id: spec.id(),
                family: spec.family(),
                codec: enc.codec.clone(),
                stored_bytes: enc.stored_bytes(),
                bits: enc.bits_per_weight(),
                out_err,
                rel_fro: stats.rel_fro,
                native: spec.runtime_native(lin.cols),
                encode_seconds: secs,
            });
            writer.add_tensor(&key(&lin.name, &spec.id()), &enc)?;
        }
        menus.push(TensorMenu { tensor: lin.clone(), candidates: cands, failures });
    }
    writer.finish()?;
    std::fs::rename(&tmp, &path)?;
    Ok(menus)
}

/// Encodings of the menus, opened lazily per layer.
#[derive(Debug, Default)]
pub struct MenuStore {
    readers: std::collections::BTreeMap<usize, JngReader>,
}

impl MenuStore {
    pub fn encoded(
        &mut self,
        work: &WorkDir,
        layer: usize,
        tensor: &str,
        spec_id: &str,
    ) -> NanoResult<Option<Encoded>> {
        let r = match self.readers.entry(layer) {
            std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::btree_map::Entry::Vacant(v) => {
                let p = layer_jng(work, layer);
                if !p.exists() {
                    return Ok(None);
                }
                v.insert(JngReader::open(&p)?)
            }
        };
        let k = key(tensor, spec_id);
        if r.tensor(&k).is_ok() { r.read_encoded(&k).map(Some) } else { Ok(None) }
    }
}
