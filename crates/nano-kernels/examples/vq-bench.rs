//! `vq-bench` — matvec / small-batch matmul time of the VQ lookup-table kernel against the
//! dense formats on real projection shapes (hypothesis 4, docs/platform/native-vq-and-prefetch.md).
//!
//! ```text
//! cargo run --release -p nano-kernels --example vq-bench -- [cold] [threads…]
//! ```
//! Prints one JSON line per (shape, format, threads, tokens): median µs per call over 7
//! rounds of ≥ 0.2 s, and the matrix bytes streamed per second. `hot`: the same matrix every
//! call (it stays in L2/L3); `cold`: calls cycle through copies totalling ≥ 96 MiB per
//! format, so the weights come from DRAM as in the decode of a model larger than the cache.

use nano_kernels::{Exec, Format, Matrix, VqBooks, VqFormat};
use std::time::Instant;

/// SplitMix64 (deterministic data; speed does not depend on the values).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn f32(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

fn vq_matrix(rng: &mut Rng, rows: usize, cols: usize, dim: u8, bits: u8) -> Matrix {
    let f = VqFormat::plain(dim, bits);
    let kc = 1usize << bits;
    let book: Vec<f32> = (0..kc * dim as usize).map(|_| rng.f32() * 0.05).collect();
    let books = VqBooks::from_row_major(dim as usize, u32::from(bits), 1, 1, &book).expect("books");
    let nb = cols.div_ceil(dim as usize);
    let codes: Vec<u32> = (0..rows * nb).map(|_| (rng.next() % kc as u64) as u32).collect();
    let scales: Vec<f32> = (0..rows).map(|_| 0.5 + rng.f32().abs()).collect();
    Matrix::from_vq_parts(rows, cols, f, books, &scales, &codes).expect("vq matrix")
}

/// Bytes of matrix copies per format in the cold mode.
const COLD_BYTES: usize = 96 << 20;

fn time(set: &[Matrix], exec: &Exec, x: &[f32], n: usize) -> f64 {
    let mut y = vec![0f32; n * set[0].rows()];
    let mut rounds = Vec::new();
    let mut i = 0;
    for _ in 0..7 {
        let t = Instant::now();
        let mut calls = 0u32;
        while t.elapsed().as_secs_f64() < 0.2 {
            set[i % set.len()].matmul(exec, x, n, &mut y).expect("matmul");
            i += 1;
            calls += 1;
        }
        rounds.push(t.elapsed().as_secs_f64() / f64::from(calls));
    }
    rounds.sort_by(f64::total_cmp);
    rounds[3]
}

fn main() {
    let cold = std::env::args().any(|a| a == "cold");
    let threads: Vec<usize> = std::env::args().skip(1).filter_map(|a| a.parse().ok()).collect();
    let threads = if threads.is_empty() { vec![1, 2] } else { threads };
    let mut rng = Rng(7);
    for (rows, cols) in [(1536, 576), (576, 1536), (4864, 896), (896, 4864)] {
        let w: Vec<f32> = (0..rows * cols).map(|_| rng.f32() * 0.05).collect();
        let copies = |bytes: usize| if cold { COLD_BYTES.div_ceil(bytes) } else { 1 };
        let mut mats: Vec<(String, Vec<Matrix>)> = Vec::new();
        for f in ["bf16", "q8g64", "q4g64"] {
            let format = Format::parse(f).unwrap();
            let set = (0..copies(format.bytes(rows, cols)))
                .map(|_| Matrix::from_f32(rows, cols, &w, format).unwrap())
                .collect();
            mats.push((f.to_string(), set));
        }
        drop(w);
        for (d, k) in [(2u8, 8u8), (3, 9), (4, 10)] {
            let first = vq_matrix(&mut rng, rows, cols, d, k);
            let mut set = vec![];
            for _ in 1..copies(first.bytes()) {
                set.push(vq_matrix(&mut rng, rows, cols, d, k));
            }
            set.push(first);
            mats.push((set[0].format().name(), set));
        }
        for &t in &threads {
            let exec = Exec::new(t).expect("exec");
            for n in [1usize, 8] {
                let x: Vec<f32> = (0..n * cols).map(|_| rng.f32()).collect();
                for (name, set) in &mats {
                    let m = &set[0];
                    let s = time(set, &exec, &x, n);
                    let bits = m.bytes() as f64 * 8.0 / (rows * cols) as f64;
                    println!(
                        "{{\"rows\":{rows},\"cols\":{cols},\"format\":\"{name}\",\"bits_per_weight\":{bits:.3},\"threads\":{t},\"cache\":\"{}\",\"isa\":\"{}\",\"tokens\":{n},\"us_per_call\":{:.2},\"weight_gb_per_s\":{:.2}}}",
                        if cold { "cold" } else { "hot" },
                        exec.isa().name(),
                        s * 1e6,
                        m.bytes() as f64 / s / 1e9
                    );
                }
            }
        }
    }
}
