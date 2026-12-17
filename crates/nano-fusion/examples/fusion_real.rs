//! Real-model measurements for docs/platform/nano-fusion.md.
//!
//! ```text
//! cargo run -j 2 --release -p nano-fusion --example fusion_real -- <mode> [models_dir] [out_dir]
//! modes: analyze | layers | refuse | linear | slerp | task_arithmetic | ta_identity |
//!        ties | dare | dare_ties | passthrough
//! ```
//!
//! `models_dir` defaults to `~/.cache/jafari-nano/research-models` (SmolLM2-135M,
//! SmolLM2-135M-Instruct, Qwen2.5-0.5B). Each mode prints one JSON object with the result,
//! wall time and the process peak RSS (`VmHWM`, Linux), so run one mode per process to
//! get per-method peaks. Merge outputs are written to `out_dir/<mode>` and left there for
//! the caller to inspect and delete.

use nano_fusion::analysis::{AnalyzeOptions, analyze_with};
use nano_fusion::layers::{LayerAnalysisOptions, analyze_layers};
use nano_fusion::merge::{LayerSlice, MergeMethod, MergeSpec, TokenizerDonor, merge};
use nano_fusion::model::FusionModel;
use nano_fusion::schedule::Scheduled;
use nano_tensor::{SafetensorsModel, TensorSource};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn peak_rss_mib() -> Option<f64> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = s.lines().find(|l| l.starts_with("VmHWM:"))?;
    let kb: f64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb / 1024.0)
}

fn dir_bytes(dir: &Path) -> u64 {
    std::fs::read_dir(dir)
        .map_or(0, |rd| rd.filter_map(|e| e.ok()).filter_map(|e| e.metadata().ok()).map(|m| m.len()).sum())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).cloned().unwrap_or_else(|| "analyze".into());
    let models_dir = args.get(2).map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from(std::env::var("HOME").unwrap_or_default()).join(".cache/jafari-nano/research-models")
    });
    let out_root = args.get(3).map(PathBuf::from).unwrap_or_else(|| std::env::temp_dir().join("nano-fusion-real"));
    let base = models_dir.join("SmolLM2-135M");
    let inst = models_dir.join("SmolLM2-135M-Instruct");
    let qwen = models_dir.join("Qwen2.5-0.5B");
    let t = Instant::now();
    let result: serde_json::Value = match mode.as_str() {
        "analyze" => {
            let models = vec![FusionModel::open(&base)?, FusionModel::open(&inst)?];
            // Full comparison of every element (no sampling).
            let opts = AnalyzeOptions {
                base: Some(0),
                similarity: true,
                max_elements_per_tensor: u64::MAX,
                keep_per_tensor: true,
            };
            let r = analyze_with(&models, &opts)?;
            let p = &r.lineage.pairs[0];
            let mut worst: Vec<_> =
                p.per_tensor.iter().filter_map(|t| t.cosine.map(|c| (c, t.name.clone(), t.rel_distance))).collect();
            worst.sort_by(|a, b| a.0.total_cmp(&b.0));
            serde_json::json!({
                "compatible_methods": r.compatible_methods,
                "blockers": r.blockers, "warnings": r.warnings,
                "tokenizers": r.tokenizers, "declared": r.lineage.declared,
                "dims": r.dims.iter().map(|d| (d.key.clone(), d.values.clone(), d.equal)).collect::<Vec<_>>(),
                "pair": {
                    "tensors_compared": p.tensors_compared, "elements_compared": p.elements_compared,
                    "weighted_cosine": p.weighted_cosine, "weighted_rel_distance": p.weighted_rel_distance,
                    "mean_cosine": p.mean_cosine, "median_cosine": p.median_cosine, "min_cosine": p.min_cosine,
                    "min_cosine_tensor": p.min_cosine_tensor, "median_rel_distance": p.median_rel_distance,
                    "max_rel_distance": p.max_rel_distance, "by_family": p.by_family, "relation": p.relation,
                    "five_lowest_cosine": worst.iter().take(5).collect::<Vec<_>>(),
                },
            })
        }
        "refuse" => {
            let models = vec![FusionModel::open(&base)?, FusionModel::open(&qwen)?];
            let r = analyze_with(&models, &AnalyzeOptions::default())?;
            serde_json::json!({
                "compatible_methods": r.compatible_methods, "blockers": r.blockers,
                "warnings": r.warnings, "suggestions": r.suggestions, "tokenizers": r.tokenizers,
            })
        }
        "layers" => {
            let (mb, mi) = (FusionModel::open(&base)?, FusionModel::open(&inst)?);
            let r = analyze_layers(&mb, &[&mi], &LayerAnalysisOptions::default())?;
            serde_json::json!({
                "overall": r.overall, "by_family": r.by_family,
                "by_layer": r.by_layer.iter().map(|g| (g.key.clone(), g.rel_norm[0])).collect::<Vec<_>>(),
                "hints": r.hints, "skipped": r.skipped.len(), "tensors": r.tensors.len(),
                "energy_examples": r.tensors.iter().filter(|t| t.layer == Some(15) || t.layer.is_none())
                    .map(|t| (t.name.clone(), t.models[0].rel_norm, t.models[0].top1_energy, t.models[0].top10_energy, t.models[0].density_for_90))
                    .collect::<Vec<_>>(),
            })
        }
        m => {
            let out = out_root.join(m);
            if out.exists() {
                std::fs::remove_dir_all(&out)?;
            }
            std::fs::create_dir_all(&out_root)?;
            let two = vec![base.clone(), inst.clone()];
            let one = vec![inst.clone()];
            let b = Some(base.clone());
            let w11 = || vec![Scheduled::constant(1.0)];
            let mut spec = match m {
                "linear" => MergeSpec::new(
                    two,
                    None,
                    MergeMethod::Linear { weights: vec![0.5.into(), 0.5.into()], normalize: true },
                ),
                "slerp" => MergeSpec::new(two, None, MergeMethod::Slerp { t: 0.5.into() }),
                "task_arithmetic" => MergeSpec::new(one, b, MergeMethod::TaskArithmetic { lambdas: vec![0.7.into()] }),
                "ta_identity" => MergeSpec::new(one, b, MergeMethod::TaskArithmetic { lambdas: w11() }),
                "ties" => MergeSpec::new(
                    one,
                    b,
                    MergeMethod::Ties { weights: w11(), density: 0.2.into(), lambda: 1.0.into() },
                ),
                "dare" => MergeSpec::new(
                    one,
                    b,
                    MergeMethod::Dare { weights: w11(), drop: 0.9.into(), lambda: 1.0.into(), ties: false },
                ),
                "dare_ties" => MergeSpec::new(
                    one,
                    b,
                    MergeMethod::Dare { weights: w11(), drop: 0.9.into(), lambda: 1.0.into(), ties: true },
                ),
                "passthrough" => MergeSpec::new(
                    two,
                    None,
                    MergeMethod::Passthrough {
                        slices: vec![
                            LayerSlice { model: 0, start: 0, end: 20 },
                            LayerSlice { model: 1, start: 10, end: 30 },
                        ],
                        non_layer_from: 1,
                    },
                ),
                other => return Err(format!("unknown mode {other}").into()),
            };
            spec.seed = 42;
            spec.tokenizer_donor = TokenizerDonor::Input(spec.inputs.len() - 1);
            let o = merge(&spec, &out)?;
            let mut extra = serde_json::Value::Null;
            if m == "ta_identity" {
                // base + 1·(instruct − base) must reproduce the instruct weights exactly.
                let (a, b) = (SafetensorsModel::open(&out)?, SafetensorsModel::open(&inst)?);
                let mut max_diff = 0.0f32;
                for t in b.tensors() {
                    let (x, y) = (a.read_f32(&t.name)?, b.read_f32(&t.name)?);
                    max_diff = x.iter().zip(&y).map(|(p, q)| (p - q).abs()).fold(max_diff, f32::max);
                }
                extra = serde_json::json!({"max_abs_diff_vs_instruct": max_diff});
            }
            serde_json::json!({
                "out": out, "output_bytes": dir_bytes(&out), "files": o.files.len(),
                "validation_ok": o.validation.ok, "suspicious_norms": o.validation.suspicious_norms.len(),
                "timings": o.timings, "working_set_mib": o.working_set_bytes as f64 / 1048576.0,
                "slerp_linear_fallbacks": o.slerp_linear_fallbacks, "num_hidden_layers": o.num_hidden_layers,
                "lineage": o.compatibility.as_ref().map(|c| c.lineage.pairs.iter().map(|p| (p.weighted_cosine, p.relation)).collect::<Vec<_>>()),
                "extra": extra,
            })
        }
    };
    let report = serde_json::json!({
        "mode": mode, "wall_ms": t.elapsed().as_millis() as u64, "peak_rss_mib": peak_rss_mib(), "result": result,
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
