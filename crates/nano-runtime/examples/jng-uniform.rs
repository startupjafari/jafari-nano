//! `jng-uniform` — write a Hugging Face model as a `.jng` set with one codec for every
//! decoder matrix (no calibration): a fast way to get runtime-native files for speed and
//! memory measurements (docs/platform/native-vq-and-prefetch.md). Quality is not the point:
//! use the pipeline (`jno optimize`) for real models.
//!
//! ```text
//! cargo run --release -p nano-runtime --example jng-uniform -- --model DIR --out FILE.jng --codec rtn-b4-g64
//! ```
//! Codecs: `rtn-bB-gG` (symmetric RTN, kernel-native for B = 4/8), `vq-dD-kK` (VQ, per-row
//! scales). Embeddings / `lm_head`: symmetric 8-bit RTN, group 64 (native `q8g64`); vectors:
//! lossless bf16.

use clap::Parser;
use nano_core::{NanoError, NanoResult};
use nano_genome::lossless::{Half, Lossless};
use nano_genome::scalar::{Rtn, RtnConfig};
use nano_genome::vq::{Family, VqCodec, VqConfig};
use nano_genome::{EncodeCtx, TensorCodec, TensorView};
use nano_jng::{JngOptions, JngWriter, SectionKind};
use nano_tensor::{DType, SafetensorsModel, TensorSource};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
struct Cli {
    #[arg(long)]
    model: PathBuf,
    #[arg(long)]
    out: PathBuf,
    #[arg(long, default_value = "rtn-b4-g64")]
    codec: String,
}

fn codec(spec: &str) -> NanoResult<Box<dyn TensorCodec>> {
    let bad = || NanoError::InvalidInput(format!("codec {spec:?} (rtn-bB-gG | vq-dD-kK)"));
    let num = |s: &str, p: &str| s.strip_prefix(p).and_then(|v| v.parse::<u32>().ok()).ok_or_else(bad);
    let parts: Vec<&str> = spec.split('-').collect();
    match parts.as_slice() {
        ["rtn", b, g] => Ok(Box::new(Rtn { cfg: RtnConfig::new(num(b, "b")? as u8, num(g, "g")? as usize, true) })),
        ["vq", d, k] => Ok(Box::new(VqCodec::new(VqConfig::new(Family::Vq, num(d, "d")? as usize, num(k, "k")?)))),
        _ => Err(bad()),
    }
}

fn main() -> NanoResult<()> {
    let cli = Cli::parse();
    let src = SafetensorsModel::open(&cli.model)?;
    let body = codec(&cli.codec)?;
    let emb: Box<dyn TensorCodec> = Box::new(Rtn { cfg: RtnConfig::new(8, 64, true) });
    let lossless: Box<dyn TensorCodec> = Box::new(Lossless { kind: Half::Bf16 });
    let mut w = JngWriter::create(&cli.out, JngOptions::default())?;
    let started = Instant::now();
    for info in src.tensor_infos() {
        let data = src.read_f32(&info.name)?;
        let view = TensorView::new(&info.name, &info.shape, &data)?;
        let c = if info.shape.len() != 2 {
            &lossless
        } else if info.name.starts_with("model.layers.") {
            &body
        } else {
            &emb
        };
        let enc = c.encode(&view, &EncodeCtx::default())?;
        w.add_tensor_typed(&info.name, &enc, Some(info.dtype).filter(|d| *d == DType::BF16))?;
        eprintln!("[{:>6.1}s] {} {}", started.elapsed().as_secs_f64(), info.name, enc.codec);
    }
    for (kind, file) in [(SectionKind::ARCHITECTURE, "config.json"), (SectionKind::TOKENIZER, "tokenizer.json")] {
        let bytes = std::fs::read(cli.model.join(file))?;
        w.add_named_section(kind, file, &bytes)?;
    }
    let s = w.finish()?;
    eprintln!("wrote {} ({:?})", cli.out.display(), s);
    Ok(())
}
