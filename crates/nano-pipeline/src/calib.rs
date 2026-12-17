//! Stage 5: calibration on a text that is *not* the evaluation text.
//!
//! Captured per decoder linear weight: importance `E[x_j²]` and the full Hessian
//! `H = XᵀX / n` of its input. Hessians are streamed **layer by layer**: the residual stream
//! of all calibration tokens (`n × hidden` f32: 29 MB for 8192 tokens of Qwen2.5-0.5B) is
//! kept, every window is pushed through layer `l` with a [`Calibrator`] that captures only
//! layer `l`, its statistics are written to `calib/layer_NNN.safetensors` and freed, and
//! the residual moves on to layer `l + 1`. Peak memory is one layer's Hessians (Qwen2.5
//! `down_proj`: 4864² × 8 B = 189 MB in f64 accumulation, 94 MB stored as f32) instead of
//! all of them, and the forward cost is exactly one pass. After each layer the residual is
//! checkpointed, so an interrupted calibration resumes at the next layer.
//!
//! Windows are independent (positions restart at 0), exactly as the evaluation windows.

use crate::analyze::{HEAD, ModelInfo, ROLES};
use crate::data;
use crate::progress::{Reporter, Stage};
use crate::work::{WorkDir, read_f32, read_json, write_f32, write_json};
use nano_core::{NanoError, NanoResult};
use nano_runtime::Model;
use nano_runtime::eval::Calibrator;
use nano_tensor::{DType, SafetensorsModel, SafetensorsWriter, TensorSource};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Checkpoint {
    next_layer: usize,
    tokens: usize,
    hidden: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibSummary {
    pub tokens: usize,
    pub windows: usize,
    pub ctx: usize,
    pub layers: usize,
    pub hessian_bytes_on_disk: u64,
}

pub fn layer_path(work: &WorkDir, layer: usize) -> PathBuf {
    work.path(&format!("calib/layer_{layer:03}.safetensors"))
}

pub fn head_path(work: &WorkDir) -> PathBuf {
    work.path("calib/head.safetensors")
}

/// Hessian group of a weight name (`attn_in`, …).
pub fn group_of(name: &str) -> Option<&'static str> {
    ROLES.iter().find(|(_, s, _)| name.ends_with(s)).map(|r| r.2)
}

fn write_safetensors(
    path: &PathBuf,
    items: &[(String, Vec<u64>, &[f32])],
    meta: BTreeMap<String, String>,
) -> NanoResult<()> {
    let plan: Vec<(String, DType, Vec<u64>)> =
        items.iter().map(|(n, s, _)| (n.clone(), DType::F32, s.clone())).collect();
    let tmp = crate::work::tmp_path(path);
    let mut w = SafetensorsWriter::create(&tmp, &plan, &meta)?;
    for (n, _, v) in items {
        w.write_f32(n, v)?;
    }
    w.finish()?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// Run calibration (resuming from the last finished layer).
pub fn run(
    model: &Model,
    info: &ModelInfo,
    tokens: &[u32],
    ctx: usize,
    work: &WorkDir,
    rep: &Reporter<'_>,
) -> NanoResult<CalibSummary> {
    let h = model.config().hidden;
    let n = tokens.len();
    let layers = model.config().layers;
    let wins = data::windows(n, ctx);
    let ck_path = work.path("calib/residual.json");
    let x_path = work.path("calib/residual.f32");
    let bytes_on_disk =
        |work: &WorkDir| (0..layers).map(|l| std::fs::metadata(layer_path(work, l)).map_or(0, |m| m.len())).sum();
    if let Ok(ck) = read_json::<Checkpoint>(&ck_path)
        && ck.tokens == n
        && ck.hidden == h
        && ck.next_layer == layers
        && head_path(work).exists()
        && (0..layers).all(|l| layer_path(work, l).exists())
    {
        return Ok(CalibSummary {
            tokens: n,
            windows: wins.len(),
            ctx,
            layers,
            hessian_bytes_on_disk: bytes_on_disk(work),
        });
    }
    let (mut x, start) = match read_json::<Checkpoint>(&ck_path) {
        Ok(ck) if ck.tokens == n && ck.hidden == h && ck.next_layer < layers && x_path.exists() => {
            (read_f32(&x_path, n * h)?, ck.next_layer)
        }
        _ => (model.embed(tokens)?, 0),
    };
    for l in start..layers {
        rep.step(Stage::Calibrate, l as f64 / layers as f64, format!("layer {l}/{layers}: Hessians over {n} tokens"))?;
        let mut cal = Calibrator::new([l]);
        for &(b, e) in &wins {
            rep.cancel.check()?;
            model.run_layers(&mut x[b * h..e * h], e - b, l..l + 1, Some(&mut cal), None)?;
        }
        cal.set_tokens(n as u64);
        let hs = cal.take_hessians(l);
        let imps = cal.importances();
        let mut items: Vec<(String, Vec<u64>, &[f32])> = Vec::new();
        for (names, cols, hm) in &hs {
            let g = names
                .first()
                .and_then(|nm| group_of(nm))
                .ok_or_else(|| NanoError::Internal(format!("calibration: unknown input group {names:?}")))?;
            items.push((format!("hessian.{g}"), vec![*cols as u64, *cols as u64], hm));
        }
        for (names, imp) in &imps {
            for nm in names {
                items.push((format!("{nm}.importance"), vec![imp.len() as u64], imp));
            }
        }
        let meta = BTreeMap::from([
            ("format".to_string(), "jafari-nano-calibration/1".to_string()),
            ("tokens".to_string(), n.to_string()),
            ("layer".to_string(), l.to_string()),
        ]);
        write_safetensors(&layer_path(work, l), &items, meta)?;
        drop(items);
        write_f32(&x_path, &x)?;
        write_json(&ck_path, &Checkpoint { next_layer: l + 1, tokens: n, hidden: h })?;
    }
    if !head_path(work).exists() {
        model.final_norm(&mut x);
        let mut imp = vec![0f64; h];
        for row in x.chunks_exact(h) {
            for (a, &v) in imp.iter_mut().zip(row) {
                *a += f64::from(v) * f64::from(v);
            }
        }
        let imp: Vec<f32> = imp.iter().map(|v| (v / n.max(1) as f64) as f32).collect();
        let head = if info.tie_embeddings { crate::analyze::EMBED } else { HEAD };
        write_safetensors(
            &head_path(work),
            &[(format!("{head}.importance"), vec![h as u64], &imp)],
            BTreeMap::from([("tokens".to_string(), n.to_string())]),
        )?;
    }
    let _ = std::fs::remove_file(&x_path);
    Ok(CalibSummary { tokens: n, windows: wins.len(), ctx, layers, hessian_bytes_on_disk: bytes_on_disk(work) })
}

/// Calibration data of one layer, read back from disk.
pub struct LayerCalib {
    file: SafetensorsModel,
}

impl std::fmt::Debug for LayerCalib {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LayerCalib").finish_non_exhaustive()
    }
}

impl LayerCalib {
    pub fn open(work: &WorkDir, layer: usize) -> NanoResult<Self> {
        Ok(Self { file: SafetensorsModel::open(&layer_path(work, layer))? })
    }

    pub fn hessian(&self, group: &str) -> NanoResult<Vec<f32>> {
        self.file.read_f32(&format!("hessian.{group}"))
    }

    pub fn importance(&self, weight: &str) -> NanoResult<Vec<f32>> {
        self.file.read_f32(&format!("{weight}.importance"))
    }
}

/// Importance of the output head's input (final normalized hidden state).
pub fn head_importance(work: &WorkDir) -> NanoResult<Option<Vec<f32>>> {
    let p = head_path(work);
    if !p.exists() {
        return Ok(None);
    }
    let f = SafetensorsModel::open(&p)?;
    let name = f.tensors().first().map(|t| t.name.clone());
    match name {
        Some(n) => f.read_f32(&n).map(Some),
        None => Ok(None),
    }
}
