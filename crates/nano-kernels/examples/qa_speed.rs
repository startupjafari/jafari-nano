//! Kernel throughput of the weight layouts on one matrix (single thread unless given):
//! `cargo run --release -p nano-kernels --example qa_speed -- [rows cols threads]`.
//!
//! Prints multiply-adds per second for a matvec (decode) and a 64-token matmul (prefill)
//! for bf16, `q4g64`, `q8g64` and the `qa` layouts (2/3/4/8 bits, group 128, plain and
//! Hadamard-rotated).

use nano_kernels::{Exec, Format, Matrix, QaMatrix, Rotation};
use std::sync::Arc;
use std::time::Instant;

fn rng(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *seed;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn main() {
    let args: Vec<usize> = std::env::args().skip(1).filter_map(|a| a.parse().ok()).collect();
    let (rows, cols, threads) =
        (*args.first().unwrap_or(&1536), *args.get(1).unwrap_or(&576), *args.get(2).unwrap_or(&1));
    let exec = Exec::new(threads).expect("exec");
    let mut seed = 1u64;
    let w: Vec<f32> = (0..rows * cols).map(|_| (rng(&mut seed) >> 40) as f32 / (1u64 << 24) as f32 - 0.5).collect();
    let mut mats: Vec<(String, Matrix)> = Vec::new();
    for f in [Format::Bf16, Format::Q4 { group: 64 }, Format::Q8 { group: 64 }] {
        mats.push((f.name(), Matrix::from_f32(rows, cols, &w, f).expect("matrix")));
    }
    // A pure power-of-two Hadamard block when cols is one, else block 64 × (cols/64) mixing.
    let pow2 = 1usize << cols.trailing_zeros();
    let m = cols / pow2;
    let signs: Vec<f32> = (0..cols).map(|_| if rng(&mut seed) >> 63 == 0 { 1.0 } else { -1.0 }).collect();
    let q: Vec<f32> = if m == 1 {
        Vec::new()
    } else {
        // Identity mixing: the cost is the same as for a dense orthogonal Q.
        (0..m * m).map(|i| if i / m == i % m { 1.0 } else { 0.0 }).collect()
    };
    let rot = Arc::new(Rotation::from_parts(cols, pow2, m, signs, q).expect("rotation"));
    for bits in [2u8, 3, 4, 8] {
        let group = 128.min(cols);
        let gpr = cols.div_ceil(group);
        let codes: Vec<u8> = (0..rows * cols).map(|_| (rng(&mut seed) % (1 << bits)) as u8).collect();
        let scales = vec![half::f16::from_f32(0.01).to_bits(); rows * gpr];
        let zeros = vec![1u8 << (bits - 1); rows * gpr];
        for r in [None, Some(rot.clone())] {
            let qa =
                QaMatrix::from_codes(rows, cols, bits, group, &codes, scales.clone(), zeros.clone(), r).expect("qa");
            let m = Matrix::from_qa(qa);
            mats.push((m.format().name(), m));
        }
    }
    let macs = (rows * cols) as f64;
    for (name, m) in &mats {
        let x: Vec<f32> = (0..cols * 64).map(|i| (i % 97) as f32 / 97.0 - 0.5).collect();
        let mut y = vec![0f32; rows * 64];
        let reps = (2e9 / macs) as usize + 1;
        let t = Instant::now();
        for _ in 0..reps {
            m.matmul(&exec, &x[..cols], 1, &mut y[..rows]).expect("matvec");
        }
        let mv = reps as f64 * macs / t.elapsed().as_secs_f64();
        let reps = reps / 32 + 1;
        let t = Instant::now();
        for _ in 0..reps {
            m.matmul(&exec, &x, 64, &mut y).expect("matmul");
        }
        let mm = reps as f64 * 64.0 * macs / t.elapsed().as_secs_f64();
        println!(
            "{name:>14}: {:>6.1} MiB  matvec {:>6.2} GMAC/s  matmul(64) {:>6.2} GMAC/s",
            m.bytes() as f64 / 1048576.0,
            mv / 1e9,
            mm / 1e9
        );
    }
}
