//! G1 measurements: scalar / rotated / GPTQ codecs and bit-exact lossless compression on
//! real models (docs/platform/genome-g1.md has the method and the results).
//!
//! ```text
//! cargo run --release -p nano-genome --example g1_measure -- \
//!     [--models DIR,DIR] [--lossless-models DIR,DIR] [--bits 2,3,4,8] \
//!     [--layers first,mid,last | all] [--gptq-max-cols 2048] [--samples 2048] [--skip-lossless] [--skip-lossy]
//! ```
//! Defaults: SmolLM2-135M and Qwen2.5-0.5B from `~/.cache/jafari-nano/research-models`
//! for the lossy table (layers first/middle/last, the seven linear weights of each), and
//! those plus Qwen3-0.6B for the lossless pass over **every** tensor.
//!
//! There are no real calibration activations yet (wave B). Activation-aware codecs get a
//! synthetic, documented activation model — `x_j = σ_j (u_j + γ c)`, `u` a stationary
//! AR(1) process along the input index (ρ = 0.8), `c` a shared factor (γ = 0.5), `σ_j`
//! log-uniform in [0.5, 2] with 1 % "outlier channels" ×10 — whose population Hessian
//! `H_ij = σ_i σ_j (ρ^|i−j| + γ²)` is known in closed form. GPTQ and the importance-weighted
//! clipping search see only a **finite-sample** `H = XᵀX/N` (N = `--samples`); the output
//! error is measured against the **population** `H` (held-out in expectation):
//! `out_rel = sqrt(Σ Δwᵀ H Δw / Σ wᵀ H w)`, computed in O(cols) per row via the AR(1)
//! recursion.

use nano_genome::gptq::Gptq;
use nano_genome::lossless::{self, Half};
use nano_genome::metrics::compare;
use nano_genome::rotate::{HadamardRtn, SplitMix64};
use nano_genome::scalar::{Rtn, RtnConfig};
use nano_genome::{Calibration, EncodeCtx, SharedStore, TensorCodec, TensorView, decode, entropy};
use nano_tensor::{DType, SafetensorsModel, TensorSource};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

const RHO: f64 = 0.8;
const GAMMA: f64 = 0.5;

fn models_dir() -> PathBuf {
    let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default();
    home.join(".cache/jafari-nano/research-models")
}

struct Args {
    models: Vec<PathBuf>,
    lossless_models: Vec<PathBuf>,
    bits: Vec<u8>,
    layers: String,
    gptq_max_cols: usize,
    samples: usize,
    skip_lossless: bool,
    skip_lossy: bool,
}

fn parse_args() -> Args {
    let d = models_dir();
    let mut a = Args {
        models: vec![d.join("SmolLM2-135M"), d.join("Qwen2.5-0.5B")],
        lossless_models: vec![d.join("SmolLM2-135M"), d.join("Qwen2.5-0.5B"), d.join("Qwen3-0.6B")],
        bits: vec![2, 3, 4, 8],
        layers: "first,mid,last".into(),
        gptq_max_cols: 2048,
        samples: 2048,
        skip_lossless: false,
        skip_lossy: false,
    };
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    let paths = |s: &str| s.split(',').map(PathBuf::from).collect::<Vec<_>>();
    while i < argv.len() {
        let v = argv.get(i + 1).cloned().unwrap_or_default();
        match argv[i].as_str() {
            "--models" => a.models = paths(&v),
            "--lossless-models" => a.lossless_models = paths(&v),
            "--bits" => a.bits = v.split(',').map(|b| b.parse().expect("--bits")).collect(),
            "--layers" => a.layers = v,
            "--gptq-max-cols" => a.gptq_max_cols = v.parse().expect("--gptq-max-cols"),
            "--samples" => a.samples = v.parse().expect("--samples"),
            "--skip-lossless" => {
                a.skip_lossless = true;
                i -= 1;
            }
            "--skip-lossy" => {
                a.skip_lossy = true;
                i -= 1;
            }
            other => panic!("unknown argument {other}"),
        }
        i += 2;
    }
    a
}

fn name_of(p: &std::path::Path) -> String {
    p.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
}

// ---------------------------------------------------------------------------------------
// Lossless pass

fn lossless_pass(dir: &std::path::Path) {
    let m = SafetensorsModel::open(dir).expect("open model");
    let (mut orig, mut stored, mut n) = (0u64, 0u64, 0u64);
    let (mut t_enc, mut t_dec) = (0f64, 0f64);
    let mut exp_hist = vec![0u64; 256];
    let mut sm_hist = vec![0u64; 256];
    let mut joint = vec![0u64; 65536];
    let mut skipped = Vec::new();
    for info in m.tensors() {
        if info.dtype != DType::BF16 {
            skipped.push(format!("{} ({:?})", info.name, info.dtype));
            continue;
        }
        let bytes = m.read_bytes(&info.name).expect("read");
        let bits: Vec<u16> = bytes.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect();
        for &b in &bits {
            let (e, sm) = (((b >> 7) & 0xff) as usize, (((b >> 15) << 7) | (b & 0x7f)) as usize);
            exp_hist[e] += 1;
            sm_hist[sm] += 1;
            joint[(e << 8) | sm] += 1;
        }
        let t0 = Instant::now();
        let e = lossless::encode_bits(&bits, Half::Bf16, &info.shape).expect("encode");
        let t1 = Instant::now();
        let back = lossless::decode_bits(&e).expect("decode");
        let t2 = Instant::now();
        assert!(back == bits, "{}: NOT bit-exact", info.name);
        t_enc += (t1 - t0).as_secs_f64();
        t_dec += (t2 - t1).as_secs_f64();
        orig += bytes.len() as u64;
        stored += e.stored_bytes();
        n += bits.len() as u64;
    }
    let h = |hist: &[u64]| -> f64 {
        let total: u64 = hist.iter().sum();
        hist.iter()
            .filter(|&&c| c > 0)
            .map(|&c| {
                let p = c as f64 / total as f64;
                -p * p.log2()
            })
            .sum()
    };
    let (h_exp, h_sm, h_joint) = (h(&exp_hist), h(&sm_hist), h(&joint));
    println!(
        "| {} | {} | {:.1} | {:.1} | {:.4} | {:.3} | {:.2} | {:.0} | {:.0} | bit-exact ✓ |",
        name_of(dir),
        m.tensors().len() - skipped.len(),
        orig as f64 / 1e6,
        stored as f64 / 1e6,
        stored as f64 / orig as f64,
        stored as f64 * 8.0 / n as f64,
        h_exp,
        orig as f64 / 1e6 / t_enc,
        orig as f64 / 1e6 / t_dec,
    );
    println!(
        "  {}: H(sign+mantissa) = {h_sm:.3} bits, H(sign+mantissa | exponent) = {:.3} bits (order-0 ideal of the split: {:.3} bits/weight)",
        name_of(dir),
        h_joint - h_exp,
        h_exp + h_sm,
    );
    if !skipped.is_empty() {
        println!("  (not bf16, skipped: {})", skipped.join(", "));
    }
}

// ---------------------------------------------------------------------------------------
// Synthetic activations

/// Activation model, its finite-sample Hessian (when GPTQ runs) and importance.
type Calib = (ActModel, Option<Vec<f32>>, Vec<f32>);

struct ActModel {
    sigma: Vec<f64>,
}

impl ActModel {
    fn new(cols: usize, seed: u64) -> Self {
        let mut rng = SplitMix64::new(seed);
        let sigma = (0..cols)
            .map(|_| {
                let base = 0.5 * 4f64.powf(rng.next_f64());
                if rng.next_f64() < 0.01 { base * 10.0 } else { base }
            })
            .collect();
        Self { sigma }
    }

    fn gauss(rng: &mut SplitMix64) -> f64 {
        let (u1, u2) = (rng.next_f64().max(1e-300), rng.next_f64());
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    /// Finite-sample statistics of `N` activation vectors: the full `H = XᵀX / N`
    /// (row-major) when `full`, and always its diagonal (the importance `E[x_j²]`).
    fn sample_stats(&self, n: usize, seed: u64, full: bool) -> (Option<Vec<f32>>, Vec<f32>) {
        let cols = self.sigma.len();
        let mut rng = SplitMix64::new(seed);
        let mut h = if full { vec![0f64; cols * cols] } else { Vec::new() };
        let mut diag = vec![0f64; cols];
        let mut x = vec![0f64; cols];
        let k = (1.0 - RHO * RHO).sqrt();
        for _ in 0..n {
            let c = Self::gauss(&mut rng);
            let mut u = Self::gauss(&mut rng);
            for j in 0..cols {
                if j > 0 {
                    u = RHO * u + k * Self::gauss(&mut rng);
                }
                x[j] = self.sigma[j] * (u + GAMMA * c);
                diag[j] += x[j] * x[j];
            }
            if full {
                for a in 0..cols {
                    let xa = x[a];
                    let row = &mut h[a * cols..(a + 1) * cols];
                    for (hv, &xb) in row.iter_mut().zip(&x) {
                        *hv += xa * xb;
                    }
                }
            }
        }
        let h = full.then(|| h.iter().map(|v| (v / n as f64) as f32).collect());
        (h, diag.iter().map(|v| (v / n as f64) as f32).collect())
    }

    /// `vᵀ H v` for the population Hessian, O(cols).
    fn quad(&self, d: &[f64]) -> f64 {
        let v: Vec<f64> = d.iter().zip(&self.sigma).map(|(a, s)| a * s).collect();
        let (mut ar, mut run) = (0f64, 0f64);
        for i in 0..v.len() {
            if i > 0 {
                run = RHO * (run + v[i - 1]);
            }
            ar += v[i] * v[i] + 2.0 * v[i] * run;
        }
        let s: f64 = v.iter().sum();
        ar + GAMMA * GAMMA * s * s
    }

    fn out_err(&self, w: &[f32], w_hat: &[f32]) -> (f64, f64) {
        let cols = self.sigma.len();
        let (mut num, mut den) = (0f64, 0f64);
        for (a, b) in w.chunks(cols).zip(w_hat.chunks(cols)) {
            let d: Vec<f64> = a.iter().zip(b).map(|(x, y)| f64::from(*x) - f64::from(*y)).collect();
            let wa: Vec<f64> = a.iter().map(|&x| f64::from(x)).collect();
            num += self.quad(&d);
            den += self.quad(&wa);
        }
        (num, den)
    }
}

// ---------------------------------------------------------------------------------------
// Lossy pass

#[derive(Default, Clone)]
struct Agg {
    bytes: u64,
    n: u64,
    se: f64,
    sig: f64,
    onum: f64,
    oden: f64,
    enc: f64,
    dec: f64,
    tensors: usize,
}

impl Agg {
    fn row(&self, label: &str) -> String {
        format!(
            "| {label} | {} | {:.3} | {:.4} | {:.2} | {:.4} | {:.2} | {:.2} |",
            self.tensors,
            self.bytes as f64 * 8.0 / self.n as f64,
            (self.se / self.sig).sqrt(),
            10.0 * (self.sig / self.se).log10(),
            (self.onum / self.oden).sqrt(),
            self.enc,
            self.dec,
        )
    }
}

fn layer_ids(m: &SafetensorsModel, spec: &str) -> Vec<usize> {
    let n = (0..).take_while(|i| m.get(&format!("model.layers.{i}.self_attn.q_proj.weight")).is_some()).count();
    if spec == "all" {
        return (0..n).collect();
    }
    let mut v: Vec<usize> = spec
        .split(',')
        .map(|s| match s {
            "first" => 0,
            "mid" => n / 2,
            "last" => n - 1,
            x => x.parse().expect("layer index"),
        })
        .collect();
    v.dedup();
    v
}

const LINEARS: [&str; 7] = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
];

fn lossy_pass(dir: &std::path::Path, a: &Args) {
    let m = SafetensorsModel::open(dir).expect("open model");
    let layers = layer_ids(&m, &a.layers);
    let mut acts: BTreeMap<usize, Calib> = BTreeMap::new();
    let mut aggs: BTreeMap<(String, u8), (Agg, Agg)> = BTreeMap::new(); // (all, gptq-subset)
    let mut order: Vec<String> = Vec::new();
    let mut ans_note: BTreeMap<u8, (f64, f64)> = BTreeMap::new();
    let t_start = Instant::now();
    for &l in &layers {
        for lin in LINEARS {
            let name = format!("model.layers.{l}.{lin}.weight");
            let info = m.get(&name).expect("tensor").clone();
            let w = m.read_f32(&name).expect("read");
            let t = TensorView::new(&name, &info.shape, &w).expect("view");
            let cols = t.cols;
            let entry = acts.entry(cols).or_insert_with(|| {
                let am = ActModel::new(cols, 0xac75 ^ cols as u64);
                let (h, imp) = am.sample_stats(a.samples, 0x5eed ^ cols as u64, cols <= a.gptq_max_cols);
                (am, h, imp)
            });
            let (am, h, imp) = (&entry.0, &entry.1, &entry.2);
            let in_subset = cols <= a.gptq_max_cols;
            for &bits in &a.bits {
                let asym = RtnConfig::new(bits, 128, false);
                let mut codecs: Vec<(String, Box<dyn TensorCodec>)> = vec![
                    ("rtn sym g128".into(), Box::new(Rtn { cfg: RtnConfig::new(bits, 128, true) })),
                    ("rtn asym g128".into(), Box::new(Rtn { cfg: asym })),
                    ("rtn asym g128 +search(imp)".into(), Box::new(Rtn { cfg: asym.with_search(20) })),
                    ("rtn asym g128 +rANS".into(), Box::new(Rtn { cfg: asym.with_entropy(true) })),
                    ("hadamard-rtn asym g128".into(), Box::new(HadamardRtn { cfg: asym })),
                ];
                if in_subset {
                    codecs.push(("gptq asym g128".into(), Box::new(Gptq::new(asym))));
                    codecs.push((
                        "gptq asym g128 act-order".into(),
                        Box::new(Gptq { act_order: true, ..Gptq::new(asym) }),
                    ));
                    codecs.push(("hadamard+gptq asym g128".into(), Box::new(Gptq { rotate: true, ..Gptq::new(asym) })));
                }
                for (label, codec) in codecs {
                    if !order.contains(&label) {
                        order.push(label.clone());
                    }
                    let ctx = EncodeCtx {
                        calibration: Calibration { importance: Some(imp), hessian: h.as_deref() },
                        ..EncodeCtx::default()
                    };
                    let t0 = Instant::now();
                    let e = codec.encode(&t, &ctx).expect("encode");
                    let t1 = Instant::now();
                    let back = decode(&e, &SharedStore::default()).expect("decode");
                    let t2 = Instant::now();
                    let s = compare(&w, &back, cols, None);
                    let (onum, oden) = am.out_err(&w, &back);
                    let sig: f64 = w.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
                    let se = s.mse * w.len() as f64;
                    let (all, sub) = aggs.entry((label.clone(), bits)).or_default();
                    for (g, take) in [(all, true), (sub, in_subset)] {
                        if take {
                            g.bytes += e.stored_bytes();
                            g.n += w.len() as u64;
                            g.se += se;
                            g.sig += sig;
                            g.onum += onum;
                            g.oden += oden;
                            g.enc += (t1 - t0).as_secs_f64();
                            g.dec += (t2 - t1).as_secs_f64();
                            g.tensors += 1;
                        }
                    }
                    if label == "rtn asym g128 +rANS" {
                        let q = nano_genome::scalar::quantize(&asym, &w, t.rows, cols, None).expect("q");
                        let ent = entropy::entropy_bits(&q.codes) * q.codes.len() as f64;
                        let x = ans_note.entry(bits).or_default();
                        x.0 += ent;
                        x.1 += q.codes.len() as f64;
                    }
                }
            }
        }
        eprintln!("  {}: layer {l} done ({:.0} s)", name_of(dir), t_start.elapsed().as_secs_f64());
    }
    let header = "| codec | tensors | bits/weight (true) | rel_fro | SQNR dB | out_rel (synthetic H) | encode s | decode s |\n|---|---|---|---|---|---|---|---|";
    println!("\n### {} — layers {layers:?}, all sampled linear weights\n", name_of(dir));
    println!("{header}");
    for &bits in &a.bits {
        for label in order.iter().filter(|l| !l.contains("gptq")) {
            if let Some((all, _)) = aggs.get(&(label.clone(), bits)) {
                println!("{}", all.row(&format!("{label} · b{bits}")));
            }
        }
    }
    println!("\n### {} — GPTQ subset (inputs ≤ {} columns)\n", name_of(dir), a.gptq_max_cols);
    println!("{header}");
    for &bits in &a.bits {
        for label in &order {
            if let Some((_, sub)) = aggs.get(&(label.clone(), bits))
                && sub.tensors > 0
            {
                println!("{}", sub.row(&format!("{label} · b{bits}")));
            }
        }
    }
    println!("\nOrder-0 entropy of rtn-asym-g128 codes (bits/code): ");
    for (bits, (ent, n)) in &ans_note {
        println!("- b{bits}: {:.3}", ent / n);
    }
}

fn main() {
    let a = parse_args();
    if !a.skip_lossless {
        println!("## Lossless (bit-exact) over every tensor\n");
        println!(
            "| model | tensors | bf16 MB | stored MB | ratio | bits/weight | H(exponent) bits | encode MB/s | decode MB/s | check |\n|---|---|---|---|---|---|---|---|---|---|"
        );
        for d in &a.lossless_models {
            lossless_pass(d);
        }
    }
    if !a.skip_lossy {
        println!("\n## Lossy codecs on real weights");
        for d in &a.models {
            lossy_pass(d, &a);
        }
    }
}
