//! Native VQ against the decoded path on a real, pipeline-produced `.jng` (e.g. SmolLM2-135M
//! optimized with VQ families). Needs the file, so it is ignored by default:
//!
//! ```text
//! NANO_VQ_JNG=/path/model.jng cargo test --release -p nano-runtime --test jng_vq_real -- --ignored --nocapture
//! ```

use nano_kernels::Format;
use nano_runtime::WeightMode;
use nano_runtime::jng::{JngRunOptions, open};
use nano_runtime::jng_vq::vq_native;

#[test]
#[ignore = "needs a real .jng in NANO_VQ_JNG"]
fn real_model_native_vq_matches_the_decoded_path() {
    let Ok(path) = std::env::var("NANO_VQ_JNG") else {
        eprintln!("NANO_VQ_JNG is not set; nothing to check");
        return;
    };
    let path = std::path::PathBuf::from(path);
    let reader = nano_jng::JngReader::open(&path).unwrap();
    let shared = reader.shared_store().unwrap();
    let (mut native, mut vq) = (0, 0);
    for meta in reader.tensors() {
        if !nano_genome::vq::is_vq_codec(&meta.codec) {
            continue;
        }
        vq += 1;
        let enc = reader.read_encoded(&meta.name).unwrap();
        if let Some(m) = vq_native(&enc, &shared).unwrap() {
            native += 1;
            let want = nano_genome::decode(&enc, &shared).unwrap();
            let got = m.to_f32();
            assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "{}: not bit-exact", meta.name);
        }
    }
    eprintln!("{vq} VQ tensors, {native} converted natively, all bit-exact");
    assert!(vq > 0 && native == vq, "every pipeline VQ tensor should run natively");

    let f32_opts = |native_vq| JngRunOptions {
        native_vq,
        decoded: WeightMode::Uniform(Format::F32),
        threads: 2,
        ..JngRunOptions::default()
    };
    let (nm, nr) = open(&path, &f32_opts(true)).unwrap();
    let (dm, dr) = open(&path, &f32_opts(false)).unwrap();
    eprintln!(
        "native: {} native / {} decoded tensors; decoded run: {} / {}",
        nr.native_tensors, nr.decoded_tensors, dr.native_tensors, dr.decoded_tensors
    );
    let vocab = nm.config().vocab as u32;
    let ids: Vec<u32> = (0..48u32).map(|i| (i * 7919 + 13) % vocab).collect();
    let run = |m: &nano_runtime::Model| {
        let mut cache = m.new_cache(ids.len() + 8).unwrap();
        let mut all = m.next_logits(&ids, &mut cache).unwrap();
        for t in [11u32, 222, 3333] {
            all.extend(m.next_logits(&[t % vocab], &mut cache).unwrap());
        }
        all
    };
    let (a, b) = (run(&nm), run(&dm));
    let v = vocab as usize;
    let mut max_rel = 0f32;
    for (ra, rb) in a.chunks(v).zip(b.chunks(v)) {
        let scale = rb.iter().fold(0f32, |m, x| m.max(x.abs())).max(1.0);
        let d = ra.iter().zip(rb).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
        max_rel = max_rel.max(d / scale);
        let argmax = |r: &[f32]| r.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).map(|x| x.0);
        assert_eq!(argmax(ra), argmax(rb), "greedy token differs");
    }
    eprintln!("max |Δlogit| / max |logit| over 4 positions: {max_rel:.3e}");
    assert!(max_rel < 1e-3, "native VQ logits differ from the decoded path: {max_rel}");
}
