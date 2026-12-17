//! G2 measurements: VQ-family codecs vs a plain RTN reference on real weight tensors.
//!
//! ```text
//! cargo run --release -p nano-genome --example g2_measure -- <model_dir> <suite> [layers] [roles]
//!   suite  : bits2 | bits3 | bits4 | scale | shared | big | imp | lut
//!   layers : comma list, default "0,mid,last"
//!   roles  : comma list of q,k,v,o,gate,up,down (default all seven)
//! ```
//!
//! Every number is measured: sizes are the codecs' true stored bytes (payload + params,
//! shared codebooks once), errors come from `nano_genome::metrics::compare`, times are wall
//! clock on this machine. The RTN reference below is a deliberately tiny, test-local
//! asymmetric min–max round-to-nearest (f16 scale + f16 minimum per group) so that VQ is
//! compared at equal *effective* bits; the real RTN codec is G1's.

use nano_genome::metrics::compare;
use nano_genome::vq::{Family, ScaleMode, SharedTrainer, VqCodec, VqConfig, shared_blob_bytes};
use nano_genome::{Calibration, EncodeCtx, SharedStore, TensorCodec, TensorView, decode};
use nano_tensor::{HfConfig, SafetensorsModel, TensorSource, f16_to_f32, f32_to_f16};
use std::path::Path;
use std::time::Instant;

struct Tensor {
    name: String,
    role: String,
    shape: Vec<u64>,
    data: Vec<f32>,
}

#[derive(Default)]
struct Agg {
    bytes: u64,
    numel: u64,
    se: f64,
    sig: f64,
    enc: f64,
    dec: f64,
}

impl Agg {
    fn add(&mut self, w: &[f32], w_hat: &[f32], cols: usize, bytes: u64, enc: f64, dec: f64) {
        let s = compare(w, w_hat, cols, None);
        let n = w.len() as f64;
        let se = s.mse * n;
        self.se += se;
        self.sig += w.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>();
        self.bytes += bytes;
        self.numel += w.len() as u64;
        self.enc += enc;
        self.dec += dec;
    }

    fn row(&self, label: &str, extra_bytes: u64, extra_numel: u64) {
        // `extra_*`: shared codebook bytes and the weights of every tensor that uses them.
        let own_bpw = self.bytes as f64 * 8.0 / self.numel as f64;
        let shared_bpw = if extra_numel > 0 { extra_bytes as f64 * 8.0 / extra_numel as f64 } else { 0.0 };
        println!(
            "| {label} | {:.3} | {:.4} | {:.2} | {:.2} | {:.3} |",
            own_bpw + shared_bpw,
            (self.se / self.sig).sqrt(),
            10.0 * (self.sig / self.se).log10(),
            self.enc,
            self.dec,
        );
    }
}

/// Asymmetric min–max RTN with `bits` and groups of `group` columns (0 = whole row);
/// f16 scale and f16 minimum per group. Returns (reconstruction, true bytes).
fn rtn(w: &[f32], cols: usize, bits: u32, group: usize) -> (Vec<f32>, u64) {
    let g = if group == 0 { cols } else { group };
    let levels = ((1u32 << bits) - 1) as f32;
    let mut out = vec![0f32; w.len()];
    let mut groups = 0u64;
    for (row, orow) in w.chunks(cols).zip(out.chunks_mut(cols)) {
        for (seg, oseg) in row.chunks(g).zip(orow.chunks_mut(g)) {
            groups += 1;
            let lo = seg.iter().copied().fold(f32::INFINITY, f32::min);
            let hi = seg.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let scale = f16_to_f32(f32_to_f16((hi - lo) / levels));
            let min = f16_to_f32(f32_to_f16(lo));
            for (o, &v) in oseg.iter_mut().zip(seg) {
                *o = if scale > 0.0 { ((v - min) / scale).round().clamp(0.0, levels) * scale + min } else { min };
            }
        }
    }
    let bytes = (w.len() as u64 * u64::from(bits)).div_ceil(8) + groups * 4;
    (out, bytes)
}

fn role_name(r: &str) -> String {
    match r {
        "q" | "k" | "v" | "o" => format!("self_attn.{r}_proj"),
        other => format!("mlp.{other}_proj"),
    }
}

fn load(model: &SafetensorsModel, layers: &[usize], roles: &[String]) -> Vec<Tensor> {
    let mut v = Vec::new();
    for &l in layers {
        for r in roles {
            let name = format!("model.layers.{l}.{}.weight", role_name(r));
            let info = model.info(&name).unwrap_or_else(|e| panic!("{name}: {e}"));
            v.push(Tensor {
                name: name.clone(),
                role: r.clone(),
                shape: info.shape,
                data: model.read_f32(&name).unwrap(),
            });
        }
    }
    v
}

fn run_vq(label: &str, cfg: &VqConfig, tensors: &[Tensor]) {
    let codec = VqCodec::new(cfg.clone());
    let mut agg = Agg::default();
    let store = SharedStore::default();
    for t in tensors {
        let view = TensorView::new(&t.name, &t.shape, &t.data).unwrap();
        let t0 = Instant::now();
        let e = codec.encode(&view, &EncodeCtx::default()).unwrap();
        let enc = t0.elapsed().as_secs_f64();
        let t1 = Instant::now();
        let w_hat = decode(&e, &store).unwrap();
        let dec = t1.elapsed().as_secs_f64();
        agg.add(&t.data, &w_hat, view.cols, e.stored_bytes(), enc, dec);
    }
    agg.row(&format!("{label} `{}`", codec.id()), 0, 0);
}

fn run_rtn(bits: u32, group: usize, tensors: &[Tensor]) {
    let mut agg = Agg::default();
    for t in tensors {
        let cols = (t.data.len() as u64 / t.shape[0]) as usize;
        let t0 = Instant::now();
        let (w_hat, bytes) = rtn(&t.data, cols, bits, group);
        agg.add(&t.data, &w_hat, cols, bytes, t0.elapsed().as_secs_f64(), 0.0);
    }
    let g = if group == 0 { "row".to_string() } else { format!("g{group}") };
    agg.row(&format!("RTN-ref b{bits} {g}"), 0, 0);
}

/// Per-tensor vs shared codebook for one role: the shared codebook is trained on that role
/// in **all** layers (sampled), its bytes are amortized over all those layers, and quality is
/// measured on the selected layers.
fn run_shared(label: &str, cfg: &VqConfig, model: &SafetensorsModel, n_layers: usize, role: &str, tensors: &[Tensor]) {
    let t0 = Instant::now();
    let mut tr = SharedTrainer::new(cfg.clone(), 0x4a4e47, n_layers).unwrap();
    let mut role_numel = 0u64;
    for l in 0..n_layers {
        let name = format!("model.layers.{l}.{}.weight", role_name(role));
        let info = model.info(&name).unwrap();
        let data = model.read_f32(&name).unwrap();
        let view = TensorView::new(&name, &info.shape, &data).unwrap();
        tr.add(&view, &Calibration::default()).unwrap();
        role_numel += data.len() as u64;
    }
    let blob = tr.finish().unwrap();
    let train = t0.elapsed().as_secs_f64();
    let blob_bytes = shared_blob_bytes(&blob);
    let mut store = SharedStore::default();
    store.blobs.insert("role".into(), blob);
    let codec = VqCodec::new(cfg.clone().with_shared("role"));
    let ctx = EncodeCtx { shared: Some(&store), ..EncodeCtx::default() };
    let mut agg = Agg::default();
    for t in tensors.iter().filter(|t| t.role == role) {
        let view = TensorView::new(&t.name, &t.shape, &t.data).unwrap();
        let t1 = Instant::now();
        let e = codec.encode(&view, &ctx).unwrap();
        let enc = t1.elapsed().as_secs_f64();
        let t2 = Instant::now();
        let w_hat = decode(&e, &store).unwrap();
        agg.add(&t.data, &w_hat, view.cols, e.stored_bytes(), enc, t2.elapsed().as_secs_f64());
    }
    eprintln!("  shared {label}: training on {n_layers} layers took {train:.1}s, blob {blob_bytes} B");
    agg.row(&format!("{role}: {label} shared×{n_layers} `{}` (train {train:.1}s)", codec.id()), blob_bytes, role_numel);
    let own: Vec<Tensor> = tensors
        .iter()
        .filter(|t| t.role == role)
        .map(|t| Tensor { name: t.name.clone(), role: t.role.clone(), shape: t.shape.clone(), data: t.data.clone() })
        .collect();
    run_vq(&format!("{role}: {label} own"), cfg, &own);
}

/// Activation-aware weighting with a **proxy** importance: the squared RMSNorm gain `γ_j²` that
/// feeds the projection (real `E[x_j²]` needs calibration activations, which wave A lacks).
/// Reports the γ²-weighted output error for the plain and the weighted codebook.
fn run_importance(cfg: &VqConfig, model: &SafetensorsModel, tensors: &[Tensor]) {
    println!(
        "\n| tensor group | codec | rel_fro plain | rel_fro weighted | out_rel(γ²) plain | out_rel(γ²) weighted |"
    );
    println!("|---|---|---|---|---|---|");
    let codec = VqCodec::new(cfg.clone());
    let store = SharedStore::default();
    let mut tot = [[0f64; 2]; 4]; // [se_plain, se_w, oe_plain, oe_w] × [num, den]
    for t in tensors {
        let norm = match t.role.as_str() {
            "q" | "k" | "v" => "input_layernorm",
            "gate" | "up" => "post_attention_layernorm",
            _ => continue,
        };
        let layer = t.name.split('.').nth(2).unwrap();
        let gamma = model.read_f32(&format!("model.layers.{layer}.{norm}.weight")).unwrap();
        let imp: Vec<f32> = gamma.iter().map(|g| g * g).collect();
        let view = TensorView::new(&t.name, &t.shape, &t.data).unwrap();
        let ctx =
            EncodeCtx { calibration: Calibration { importance: Some(&imp), hessian: None }, ..EncodeCtx::default() };
        let plain = decode(&codec.encode(&view, &EncodeCtx::default()).unwrap(), &store).unwrap();
        let weighted = decode(&codec.encode(&view, &ctx).unwrap(), &store).unwrap();
        let cols = view.cols;
        for (k, w_hat) in [&plain, &weighted].into_iter().enumerate() {
            for (i, (&a, &b)) in t.data.iter().zip(w_hat).enumerate() {
                let (a, b, s) = (f64::from(a), f64::from(b), f64::from(imp[i % cols]));
                tot[k][0] += (a - b) * (a - b);
                tot[k][1] += a * a;
                tot[2 + k][0] += s * (a - b) * (a - b);
                tot[2 + k][1] += s * a * a;
            }
        }
    }
    let r = |k: usize| (tot[k][0] / tot[k][1]).sqrt();
    println!("| q,k,v,gate,up | `{}` | {:.4} | {:.4} | {:.4} | {:.4} |", codec.id(), r(0), r(1), r(2), r(3));
}

/// Reference LUT matvec vs dense matvec over the decoded weights (single thread, scalar).
fn run_lut(cfg: &VqConfig, tensors: &[Tensor]) {
    println!("\n| tensor | codec | dense f32 matvec ms | LUT matvec ms | max abs diff |");
    println!("|---|---|---|---|---|");
    let codec = VqCodec::new(cfg.clone());
    let store = SharedStore::default();
    for t in tensors {
        let view = TensorView::new(&t.name, &t.shape, &t.data).unwrap();
        let e = codec.encode(&view, &EncodeCtx::default()).unwrap();
        let w_hat = decode(&e, &store).unwrap();
        let x: Vec<f32> = (0..view.cols).map(|j| ((j * 7919) % 1000) as f32 / 500.0 - 1.0).collect();
        let reps = 20;
        let t0 = Instant::now();
        let mut dense = Vec::new();
        for _ in 0..reps {
            dense = w_hat.chunks(view.cols).map(|r| r.iter().zip(&x).map(|(a, b)| a * b).sum::<f32>()).collect();
        }
        let td = t0.elapsed().as_secs_f64() * 1e3 / f64::from(reps);
        // Parsing (unpacking codes and codebooks) happens once at load time in a runtime.
        let m = nano_genome::vq::VqMatrix::parse(&e, &store).unwrap();
        let t1 = Instant::now();
        let mut y = Vec::new();
        for _ in 0..reps {
            y = m.lut_matvec(&x).unwrap();
        }
        let tl = t1.elapsed().as_secs_f64() * 1e3 / f64::from(reps);
        let diff = dense.iter().zip(&y).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        println!("| {} | `{}` | {td:.2} | {tl:.2} | {diff:.2e} |", t.name, codec.id());
    }
}

fn vq(f: Family, d: usize, k: u32) -> VqConfig {
    VqConfig::new(f, d, k)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: g2_measure <model_dir> <bits2|bits3|bits4|scale|shared|big|imp|lut> [layers] [roles]");
        std::process::exit(2);
    }
    let dir = Path::new(&args[1]);
    let suite = args[2].as_str();
    let cfg = HfConfig::from_file(&dir.join("config.json")).unwrap();
    let n_layers = cfg.num_hidden_layers.expect("num_hidden_layers") as usize;
    let layers: Vec<usize> = match args.get(3).map(String::as_str) {
        None | Some("default") => vec![0, n_layers / 2, n_layers - 1],
        Some(s) => s.split(',').map(|x| x.parse().unwrap()).collect(),
    };
    let roles: Vec<String> =
        args.get(4).map_or("q,k,v,o,gate,up,down", String::as_str).split(',').map(str::to_string).collect();
    let model = SafetensorsModel::open(dir).unwrap();
    let tensors = load(&model, &layers, &roles);
    let numel: usize = tensors.iter().map(|t| t.data.len()).sum();
    println!(
        "\n### {} — suite `{suite}`, layers {layers:?}, roles {roles:?}, {} tensors, {:.2} M weights, {} threads\n",
        dir.file_name().unwrap().to_string_lossy(),
        tensors.len(),
        numel as f64 / 1e6,
        std::thread::available_parallelism().map_or(1, |n| n.get()),
    );
    println!("| codec | bits/weight | rel_fro | SQNR dB | encode s | decode s |");
    println!("|---|---|---|---|---|---|");
    let row = ScaleMode::Row;
    let aq =
        |m: usize, d: usize, k: u32| VqConfig { max_train: 1 << 15, ..vq(Family::Aq { codebooks: m, beam: 4 }, d, k) };
    let big = |c: VqConfig| VqConfig { max_train: 1 << 15, max_iters: 10, ..c };
    match suite {
        "bits2" => {
            run_rtn(2, 0, &tensors);
            run_rtn(2, 128, &tensors);
            run_rtn(2, 64, &tensors);
            run_vq("VQ", &vq(Family::Vq, 4, 8), &tensors);
            run_vq("PQ", &vq(Family::Pq { subspaces: 4 }, 4, 8), &tensors);
            run_vq("RVQ", &vq(Family::Rvq { stages: 2 }, 8, 8), &tensors);
            run_vq("AQ", &aq(2, 8, 8), &tensors);
        }
        "bits3" => {
            run_rtn(3, 0, &tensors);
            run_rtn(3, 128, &tensors);
            run_vq("VQ", &vq(Family::Vq, 2, 6), &tensors);
            run_vq("VQ", &vq(Family::Vq, 3, 9), &tensors);
            run_vq("RVQ", &vq(Family::Rvq { stages: 2 }, 4, 6), &tensors);
            run_vq("RVQ", &vq(Family::Rvq { stages: 3 }, 8, 8), &tensors);
            run_vq("AQ", &aq(3, 8, 8), &tensors);
        }
        "bits4" => {
            run_rtn(4, 0, &tensors);
            run_rtn(4, 128, &tensors);
            run_vq("VQ", &vq(Family::Vq, 2, 8), &tensors);
            run_vq("PQ", &vq(Family::Pq { subspaces: 4 }, 2, 8), &tensors);
            run_vq("RVQ", &vq(Family::Rvq { stages: 2 }, 4, 8), &tensors);
            run_vq("RVQ", &vq(Family::Rvq { stages: 4 }, 8, 8), &tensors);
            run_vq("AQ", &aq(2, 4, 8), &tensors);
        }
        "scale" => {
            for s in [ScaleMode::None, row, ScaleMode::Group(128), ScaleMode::Group(32)] {
                run_vq("VQ", &vq(Family::Vq, 4, 8).with_scale(s), &tensors);
            }
            for s in [ScaleMode::None, row, ScaleMode::Group(128)] {
                run_vq("RVQ", &vq(Family::Rvq { stages: 2 }, 8, 8).with_scale(s), &tensors);
            }
        }
        "big" => {
            // Larger codebooks (2^12): expensive to train, so a smaller sample and fewer iterations.
            run_vq("VQ", &big(vq(Family::Vq, 4, 12)), &tensors);
            run_vq("VQ", &big(vq(Family::Vq, 6, 12)), &tensors);
        }
        "imp" => {
            run_importance(&vq(Family::Vq, 4, 8), &model, &tensors);
            run_importance(&vq(Family::Vq, 2, 6), &model, &tensors);
        }
        "lut" => {
            run_lut(&vq(Family::Vq, 4, 8), &tensors);
            run_lut(&vq(Family::Rvq { stages: 2 }, 8, 8), &tensors);
        }
        "shared" => {
            for role in &roles {
                run_shared("VQ", &vq(Family::Vq, 4, 8), &model, n_layers, role, &tensors);
                run_shared("VQ", &big(vq(Family::Vq, 4, 12)), &model, n_layers, role, &tensors);
                run_shared("RVQ", &vq(Family::Rvq { stages: 2 }, 8, 8), &model, n_layers, role, &tensors);
                run_shared("VQ", &big(vq(Family::Vq, 6, 12)), &model, n_layers, role, &tensors);
            }
        }
        other => {
            eprintln!("unknown suite {other}");
            std::process::exit(2);
        }
    }
}
