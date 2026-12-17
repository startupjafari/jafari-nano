//! G3 measurements on real weights (docs/platform/genome-g3.md).
//!
//! ```text
//! cargo run --release -p nano-genome --example g3_measure -- \
//!     [--layers 0,15,29] [--json out.json] <model_dir>...
//! ```
//!
//! For every model: the attention and MLP projections of a few layers (default: first,
//! middle, last — a subsample, to keep the run in minutes) are read as f32 and measured:
//! 1. singular-value spectra (exact, through the Gram matrix) vs a Gaussian matrix of the
//!    same shape;
//! 2. a rate–distortion menu of ~40 encodings (RTN, low-rank, low-rank + residual, LoRC,
//!    sparse corrections, dense-and-sparse, DCT/WHT) with **true** stored bits;
//! 3. DCT / Walsh–Hadamard energy compaction;
//! 4. the bit allocator vs uniform bits on the measured menus;
//! 5. which encoding the adaptive codec would pick per tensor.
//!
//! No calibration activations exist yet (they come from the runtime in wave B), so the
//! distortion is the relative Frobenius error of the weights.

use nano_genome::adaptive::{CandidateReport, evaluate, pareto_front};
use nano_genome::allocate::{Proxy, TensorOptions, allocate, dual_bound, objective, sensitivity_proxy};
use nano_genome::linalg::{Rng, singular_values};
use nano_genome::lowrank::{FactorStore, LowRank, RankRule, Residual};
use nano_genome::raw::Raw;
use nano_genome::sparse::{DenseSparse, Score, Sparse};
use nano_genome::spectral::{Spectral, Transform, compaction};
use nano_genome::{EncodeCtx, Encoded, TensorCodec, TensorView};
use nano_tensor::{DType, HfConfig, SafetensorsModel, TensorSource};
use serde_json::json;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

/// Runs `inner` with a fixed `target_bits` and a readable label.
struct AtBits {
    label: String,
    inner: Box<dyn TensorCodec>,
    bits: f32,
}

impl TensorCodec for AtBits {
    fn id(&self) -> String {
        self.label.clone()
    }
    fn encode(&self, t: &TensorView<'_>, ctx: &EncodeCtx<'_>) -> nano_core::NanoResult<Encoded> {
        self.inner.encode(t, &EncodeCtx { target_bits: self.bits, ..*ctx })
    }
}

fn at(label: impl Into<String>, bits: f32, inner: impl TensorCodec + 'static) -> Box<dyn TensorCodec> {
    Box::new(AtBits { label: label.into(), inner: Box::new(inner), bits })
}

fn rtn(b: u8, g: usize) -> Spectral {
    Spectral::rtn(b, g)
}

fn lr16() -> LowRank {
    LowRank::new(RankRule::TargetBits, FactorStore::F16)
}

fn lr8() -> LowRank {
    // Factors through 8-bit RTN (g64): half the factor cost, about twice the rank.
    LowRank::new(RankRule::TargetBits, FactorStore::Codec { codec: Box::new(rtn(8, 64)), bits: 8.5 })
}

/// The measured menu. Nominal budgets are `b + 0.25` (RTN b-bit, g128, one f16 min and one
/// f16 step per group); the tables report the true size.
fn candidates() -> Vec<Box<dyn TensorCodec>> {
    let mut c: Vec<Box<dyn TensorCodec>> = vec![at("raw-bf16", 16.0, Raw { dtype: DType::BF16 })];
    for b in 1..=8 {
        c.push(at(format!("rtn{b}-g128"), 0.0, rtn(b, 128)));
    }
    for b in [2, 3] {
        c.push(at(format!("rtn{b}-g64"), 0.0, rtn(b, 64)));
        c.push(at(format!("rtn{b}-g32"), 0.0, rtn(b, 32)));
    }
    for b in [2u8, 3, 4] {
        let t = f32::from(b) + 0.25;
        c.push(at(format!("lr-f16@{t}"), t, lr16()));
        c.push(at(format!("lr-q8@{t}"), t, lr8()));
        // Low-rank (1 bit) first, then (b−1)-bit RTN of the residual.
        c.push(at(
            format!("lr1+rtn{}@{t}", b - 1),
            t,
            Residual { base: Box::new(lr16()), correction: Box::new(rtn(b - 1, 128)), base_bits: 1.0 },
        ));
        // LoRC: (b−1)-bit RTN first, low-rank correction of its error with the remaining ≈1 bit.
        c.push(at(
            format!("rtn{}+lr@{t}", b - 1),
            t,
            Residual { base: Box::new(rtn(b - 1, 128)), correction: Box::new(lr16()), base_bits: 0.0 },
        ));
    }
    for b in [2u8, 3] {
        for d in [0.25f32, 0.5] {
            let t = f32::from(b) + 0.25 + d;
            c.push(at(
                format!("rtn{b}+lr{d}"),
                t,
                Residual { base: Box::new(rtn(b, 128)), correction: Box::new(lr16()), base_bits: 0.0 },
            ));
            c.push(at(
                format!("rtn{b}+sp{d}"),
                t,
                Residual { base: Box::new(rtn(b, 128)), correction: Box::new(Sparse::target_bits()), base_bits: 0.0 },
            ));
            c.push(at(
                format!("ds:rtn{b}+sp{d}"),
                t,
                DenseSparse { dense: Box::new(rtn(b, 128)), sparse_bits: d, score: Score::Magnitude },
            ));
        }
    }
    for (tf, name) in [(Transform::Dct, "dct"), (Transform::Wht, "wht")] {
        // Equal size to rtnB-g64: keep everything (transform only) …
        for b in [2u8, 3] {
            c.push(at(format!("{name}{b}-all/64"), 0.0, Spectral { transform: tf, block: 64, keep: 64, bits: b }));
        }
        // … or keep the best half of the positions at 4 bits (= 2.5 bpw, like rtn2-g64).
        c.push(at(format!("{name}4-half/64"), 0.0, Spectral { transform: tf, block: 64, keep: 32, bits: 4 }));
    }
    c
}

struct Args {
    layers: Option<Vec<u64>>,
    json: Option<PathBuf>,
    /// Re-run only sections 4–5 from menus recorded by an earlier `--json` run.
    menus: Option<PathBuf>,
    models: Vec<PathBuf>,
}

fn parse_args() -> Args {
    let mut a = Args { layers: None, json: None, menus: None, models: Vec::new() };
    let mut it = std::env::args().skip(1);
    while let Some(x) = it.next() {
        match x.as_str() {
            "--layers" => {
                a.layers = it.next().map(|s| s.split(',').filter_map(|v| v.trim().parse().ok()).collect());
            }
            "--json" => a.json = it.next().map(PathBuf::from),
            "--menus" => a.menus = it.next().map(PathBuf::from),
            _ => a.models.push(PathBuf::from(x)),
        }
    }
    if a.models.is_empty() {
        let home = std::env::var("HOME").unwrap_or_default();
        for m in ["SmolLM2-135M", "Qwen2.5-0.5B"] {
            a.models.push(PathBuf::from(format!("{home}/.cache/jafari-nano/research-models/{m}")));
        }
    }
    a
}

const PROJ: [&str; 7] = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
];

fn short(name: &str) -> String {
    name.trim_start_matches("model.layers.").trim_end_matches(".weight").replace("self_attn.", "").replace("mlp.", "")
}

fn energy_at(s: &[f64], frac: f64) -> f64 {
    let total: f64 = s.iter().map(|x| x * x).sum();
    let k = ((s.len() as f64) * frac).round().max(1.0) as usize;
    s[..k].iter().map(|x| x * x).sum::<f64>() / total
}

fn rank_for(s: &[f64], e: f64) -> f64 {
    let total: f64 = s.iter().map(|x| x * x).sum();
    let mut acc = 0.0;
    for (k, x) in s.iter().enumerate() {
        acc += x * x;
        if acc >= e * total {
            return (k + 1) as f64 / s.len() as f64;
        }
    }
    1.0
}

struct Measured {
    name: String,
    numel: u64,
    energy: f64,
    reports: Vec<CandidateReport>,
}

/// Sections 4–5 from a recorded `--json` file. Older records have no `energy`; it is then
/// recomputed from the model directory with the same name.
fn from_menus(path: &std::path::Path, models: &[PathBuf]) -> nano_core::NanoResult<()> {
    let bad = |what: &str| nano_core::NanoError::InvalidInput(format!("{}: {what}", path.display()));
    let v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path)?).map_err(|e| bad(&e.to_string()))?;
    for m in v["models"].as_array().ok_or_else(|| bad("no models"))? {
        let label = m["model"].as_str().unwrap_or_default().to_string();
        let dir = models.iter().find(|d| d.file_name().is_some_and(|f| f.to_string_lossy() == label));
        let model = dir.map(|d| SafetensorsModel::open(d)).transpose()?;
        let mut measured = Vec::new();
        let mut ids = Vec::new();
        for t in m["menus"].as_array().ok_or_else(|| bad("no menus"))? {
            let name = t["tensor"].as_str().unwrap_or_default().to_string();
            let numel = t["numel"].as_u64().unwrap_or(1);
            let energy = match (t["energy"].as_f64(), &model) {
                (Some(e), _) => e,
                (None, Some(model)) => {
                    let (layer, proj) = name.split_once('.').unwrap_or(("0", ""));
                    let block =
                        if ["gate", "up_", "down"].iter().any(|p| proj.contains(p)) { "mlp" } else { "self_attn" };
                    sensitivity_proxy(
                        &model.read_f32(&format!("model.layers.{layer}.{block}.{proj}.weight"))?,
                        Proxy::Energy,
                    )
                }
                (None, None) => return Err(bad("no energy recorded and no model directory given")),
            };
            let reports: Vec<CandidateReport> = t["results"]
                .as_array()
                .ok_or_else(|| bad("no results"))?
                .iter()
                .map(|r| {
                    let bits = r["bits"].as_f64().unwrap_or(f64::NAN);
                    CandidateReport {
                        id: r["id"].as_str().unwrap_or_default().to_string(),
                        stored_bytes: r["bytes"].as_u64().unwrap_or_else(|| (bits * numel as f64 / 8.0).round() as u64),
                        bits_per_weight: bits,
                        distortion: r["rel_fro"].as_f64().unwrap_or(f64::NAN),
                        stats: None,
                        error: r["error"].as_str().map(str::to_string),
                    }
                })
                .collect();
            if ids.is_empty() {
                ids = reports.iter().map(|r| r.id.clone()).collect();
            }
            measured.push(Measured { name, numel, energy, reports });
        }
        println!("\n# {label} (sections 4–5 from recorded menus)\n");
        decide(&label, &measured, &ids)?;
    }
    Ok(())
}

fn main() -> nano_core::NanoResult<()> {
    let args = parse_args();
    if let Some(p) = &args.menus {
        return from_menus(p, &args.models);
    }
    let cands = candidates();
    let mut all_json = Vec::new();
    for dir in &args.models {
        let t0 = Instant::now();
        let model = SafetensorsModel::open(dir)?;
        let cfg = HfConfig::from_file(&dir.join("config.json"))?;
        let n_layers = cfg.num_hidden_layers.unwrap_or(1);
        let layers = args.layers.clone().unwrap_or_else(|| vec![0, n_layers / 2, n_layers - 1]);
        let label = dir.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
        println!("\n# {label}\n\nlayers {layers:?} of {n_layers}; {} projections\n", PROJ.len());
        let names: Vec<String> =
            layers.iter().flat_map(|l| PROJ.iter().map(move |p| format!("model.layers.{l}.{p}.weight"))).collect();

        // 1. Spectra.
        println!("## Spectra (fraction of ‖W‖² in the top rank fraction; rank fraction for 90/99 %)\n");
        println!("| tensor | shape | 1/32 | 1/16 | 1/8 | 1/4 | 1/2 | r90 | r99 |");
        println!("|---|---|---|---|---|---|---|---|---|");
        let mut spectra_json = Vec::new();
        let mut gauss_done: BTreeMap<(usize, usize), ()> = BTreeMap::new();
        let ts = Instant::now();
        for name in &names {
            let info = model.info(name)?;
            let (m, n) = info.rows_cols();
            let (m, n) = (m as usize, n as usize);
            let w = model.read_f32(name)?;
            let s = singular_values(&w, m, n)?;
            let row = |label: &str, s: &[f64]| {
                let fr = [1.0 / 32.0, 1.0 / 16.0, 0.125, 0.25, 0.5].map(|f| energy_at(s, f));
                println!(
                    "| {label} | {m}×{n} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} |",
                    fr[0],
                    fr[1],
                    fr[2],
                    fr[3],
                    fr[4],
                    rank_for(s, 0.9),
                    rank_for(s, 0.99)
                );
                json!({ "tensor": label, "shape": [m, n], "energy_at": fr, "r90": rank_for(s, 0.9), "r99": rank_for(s, 0.99) })
            };
            spectra_json.push(row(&short(name), &s));
            if gauss_done.insert((m, n), ()).is_none() {
                let mut rng = Rng::new(1);
                let g: Vec<f32> = (0..m * n).map(|_| rng.normal() as f32).collect();
                spectra_json.push(row("*gaussian*", &singular_values(&g, m, n)?));
            }
        }
        println!("\n({:.0} s)\n", ts.elapsed().as_secs_f64());

        // 2. Rate–distortion menus (the expensive part).
        let tr = Instant::now();
        let mut measured = Vec::new();
        for name in &names {
            let info = model.info(name)?;
            let w = model.read_f32(name)?;
            let t = TensorView::new(name, &info.shape, &w)?;
            let te = Instant::now();
            let (_, reports) = evaluate(&t, &EncodeCtx::default(), &cands);
            for r in reports.iter().filter(|r| !r.ok()) {
                eprintln!("{name}: {} failed: {:?}", r.id, r.error);
            }
            eprintln!("{label} {}: {:.1} s", short(name), te.elapsed().as_secs_f64());
            measured.push(Measured {
                name: short(name),
                numel: w.len() as u64,
                energy: sensitivity_proxy(&w, Proxy::Energy),
                reports,
            });
        }
        println!(
            "## Rate–distortion menu (mean over {} tensors; {:.0} s)\n",
            measured.len(),
            tr.elapsed().as_secs_f64()
        );
        println!("| encoding | bits/weight | rel_fro all | attn (q,k,v,o) | mlp (gate,up,down) |");
        println!("|---|---|---|---|---|");
        for (ci, c) in cands.iter().enumerate() {
            let pick = |f: &dyn Fn(&Measured) -> bool| {
                let sel: Vec<&CandidateReport> = measured.iter().filter(|m| f(m)).map(|m| &m.reports[ci]).collect();
                let ok: Vec<&&CandidateReport> = sel.iter().filter(|r| r.ok()).collect();
                if ok.is_empty() {
                    return (f64::NAN, f64::NAN);
                }
                let k = ok.len() as f64;
                (
                    ok.iter().map(|r| r.bits_per_weight).sum::<f64>() / k,
                    ok.iter().map(|r| r.distortion).sum::<f64>() / k,
                )
            };
            let (b, d) = pick(&|_| true);
            let is_mlp = |m: &Measured| ["gate", "up_", "down"].iter().any(|p| m.name.contains(p));
            let (_, da) = pick(&|m| !is_mlp(m));
            let (_, dm) = pick(&is_mlp);
            println!("| {} | {b:.3} | {d:.4} | {da:.4} | {dm:.4} |", c.id());
        }

        // 3. Spectral compaction (block 64 along the input dimension).
        println!("\n## Energy compaction, block 64 along inputs (mean over tensors)\n");
        println!("| transform | best 1/8 positions | best 1/4 | best 1/2 | top 1 % coeffs | top 5 % | top 10 % |");
        println!("|---|---|---|---|---|---|---|");
        let fracs = [0.125, 0.25, 0.5, 0.01, 0.05, 0.10];
        let mut comp_json = Vec::new();
        for (tf, tname) in [(Transform::Identity, "identity"), (Transform::Dct, "dct"), (Transform::Wht, "wht")] {
            let mut acc = [0f64; 6];
            for name in &names {
                let info = model.info(name)?;
                let w = model.read_f32(name)?;
                let t = TensorView::new(name, &info.shape, &w)?;
                let c = compaction(&t, tf, 64, &fracs)?;
                for k in 0..3 {
                    acc[k] += c.best_positions[k].1;
                }
                for k in 3..6 {
                    acc[k] += c.top_coefficients[k].1;
                }
            }
            let n = names.len() as f64;
            let a = acc.map(|x| x / n);
            println!("| {tname} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} |", a[0], a[1], a[2], a[3], a[4], a[5]);
            comp_json
                .push(json!({ "transform": tname, "best_pos_1_8_1_4_1_2": &a[..3], "top_coeff_1_5_10pct": &a[3..] }));
        }

        let ids: Vec<String> = cands.iter().map(|c| c.id()).collect();
        let alloc_json = decide(&label, &measured, &ids)?;
        println!("\n_{label}: {:.0} s total_", t0.elapsed().as_secs_f64());
        all_json.push(json!({
            "model": label, "layers": layers, "spectra": spectra_json, "compaction": comp_json,
            "allocation": alloc_json,
            "menus": measured.iter().map(|m| json!({
                "tensor": m.name, "numel": m.numel, "energy": m.energy,
                "results": m.reports.iter().map(|r| json!({
                    "id": r.id, "bytes": r.stored_bytes, "bits": r.bits_per_weight, "rel_fro": r.distortion,
                    "sqnr_db": r.stats.map(|s| s.sqnr_db), "error": r.error,
                })).collect::<Vec<_>>(),
            })).collect::<Vec<_>>(),
        }));
    }
    if let Some(p) = &args.json {
        let text = serde_json::to_string_pretty(&json!({ "seed": EncodeCtx::default().seed, "models": all_json }))
            .map_err(|e| nano_core::NanoError::Internal(e.to_string()))?;
        std::fs::write(p, text)?;
    }
    Ok(())
}

/// Sections 4–5: allocation vs uniform bits and the adaptive choice, from measured menus.
fn decide(label: &str, measured: &[Measured], ids: &[String]) -> nano_core::NanoResult<Vec<serde_json::Value>> {
    // 4. Allocation vs uniform bits.
    println!("\n## Bit allocation vs uniform RTN (same total bits)\n");
    println!("| menu | proxy | budget = uniform | uniform obj | allocated obj | gain | bound gap | bits used |");
    println!("|---|---|---|---|---|---|---|---|");
    let mut alloc_json = Vec::new();
    let rtn_ids: Vec<usize> =
        (1..=8).map(|b| ids.iter().position(|i| *i == format!("rtn{b}-g128")).unwrap_or(0)).collect();
    for (menu, only_rtn) in [("RTN b1–8", true), ("full menu", false)] {
        for proxy in [Proxy::Energy, Proxy::Uniform] {
            let tensors: Vec<TensorOptions> = measured
                .iter()
                .map(|m| {
                    let s = match proxy {
                        Proxy::Energy => m.energy,
                        Proxy::Uniform => 1.0,
                    };
                    let idx: Vec<usize> = if only_rtn {
                        rtn_ids.clone()
                    } else {
                        (0..m.reports.len()).filter(|&i| m.reports[i].ok()).collect()
                    };
                    TensorOptions {
                        name: m.name.clone(),
                        sensitivity: s,
                        options: idx
                            .iter()
                            .map(|&i| nano_genome::allocate::BitOption {
                                bits: m.reports[i].stored_bytes * 8,
                                distortion: m.reports[i].distortion.powi(2),
                            })
                            .collect(),
                    }
                })
                .collect();
            let numel: u64 = measured.iter().map(|m| m.numel).sum();
            for b in [2usize, 3, 4] {
                let uni_choice: Vec<usize> = measured
                    .iter()
                    .map(|m| {
                        let want = rtn_ids[b - 1];
                        if only_rtn {
                            b - 1
                        } else {
                            (0..m.reports.len()).filter(|&i| m.reports[i].ok()).position(|i| i == want).unwrap_or(0)
                        }
                    })
                    .collect();
                let budget: u64 = tensors.iter().zip(&uni_choice).map(|(t, &k)| t.options[k].bits).sum();
                let uni = objective(&tensors, &uni_choice);
                let al = allocate(&tensors, budget)?;
                let bound = dual_bound(&tensors, budget)?;
                let pname = format!("{proxy:?}");
                println!(
                    "| {menu} | {pname} | rtn{b} = {:.3} b/w | {uni:.4e} | {:.4e} | {:.1} % | {:.2} % | {:.3} b/w |",
                    budget as f64 / numel as f64,
                    al.objective,
                    100.0 * (1.0 - al.objective / uni),
                    100.0 * (al.objective / bound - 1.0),
                    al.total_bits as f64 / numel as f64
                );
                let picks: Vec<String> = al
                    .choice
                    .iter()
                    .zip(measured)
                    .map(|(&k, m)| {
                        let i = if only_rtn {
                            rtn_ids[k]
                        } else {
                            (0..m.reports.len()).filter(|&i| m.reports[i].ok()).nth(k).unwrap_or(0)
                        };
                        format!("{}={}", m.name, ids[i])
                    })
                    .collect();
                alloc_json.push(json!({
                    "menu": menu, "proxy": pname, "uniform_bits": b,
                    "budget_bpw": budget as f64 / numel as f64, "uniform_obj": uni,
                    "alloc_obj": al.objective, "dual_bound": bound, "picks": picks,
                }));
                if b == 3 {
                    eprintln!("{label} {menu} {pname} @rtn3: {}", picks.join(" "));
                }
            }
        }
    }

    // 5. Adaptive choice per tensor.
    println!("\n## Adaptive codec: chosen encoding per tensor (lowest rel_fro within the budget)\n");
    println!(
        "| budget b/w | chosen (count) | mean rel_fro chosen | mean rel_fro rtn at ≤ budget | Pareto front size |"
    );
    println!("|---|---|---|---|---|");
    for budget in [2.5f64, 3.5, 4.5] {
        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        let (mut dc, mut dr, mut fs) = (0.0, 0.0, 0.0);
        for m in measured {
            let best = |f: &dyn Fn(&str) -> bool| {
                m.reports
                    .iter()
                    .filter(|r| r.ok() && r.bits_per_weight <= budget && f(&r.id))
                    .min_by(|a, b| a.distortion.total_cmp(&b.distortion))
            };
            if let Some(r) = best(&|_| true) {
                *counts.entry(r.id.clone()).or_default() += 1;
                dc += r.distortion;
            }
            if let Some(r) = best(&|id| id.starts_with("rtn") && !id.contains('+')) {
                dr += r.distortion;
            }
            fs += pareto_front(&m.reports).len() as f64;
        }
        let k = measured.len() as f64;
        let list: Vec<String> = counts.iter().map(|(id, n)| format!("{id} ×{n}")).collect();
        println!("| {budget} | {} | {:.4} | {:.4} | {:.1} |", list.join(", "), dc / k, dr / k, fs / k);
    }
    Ok(alloc_json)
}
