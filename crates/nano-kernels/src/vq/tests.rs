use super::*;
use crate::testutil::Rng;
use crate::{Format, Isa, Matrix, MatrixBuilder};

/// Random parts of a VQ matrix in the codec's (row-major) layout.
struct Parts {
    fmt: VqFormat,
    rows: usize,
    cols: usize,
    books: Vec<f32>,
    scales: Vec<f32>,
    codes: Vec<u32>,
}

fn parts(rng: &mut Rng, rows: usize, cols: usize, fmt: VqFormat) -> Parts {
    let (d, m, p, kc) = (fmt.d(), fmt.m(), fmt.p(), fmt.kc());
    let nb = fmt.blocks(cols);
    let books = rng.vec(p * m * kc * d);
    let scales = (0..rows * fmt.groups(cols)).map(|_| 0.5 + rng.f32().abs()).collect();
    let codes = (0..rows * nb * m).map(|_| (rng.next_u64() % kc as u64) as u32).collect();
    Parts { fmt, rows, cols, books, scales, codes }
}

impl Parts {
    fn matrix(&self) -> Matrix {
        let f = self.fmt;
        let books = VqBooks::from_row_major(f.d(), u32::from(f.bits), f.m(), f.p(), &self.books).unwrap();
        Matrix::from_vq_parts(self.rows, self.cols, f, books, &self.scales, &self.codes).unwrap()
    }

    /// Dense weights straight from the definition (the nano-genome decoder's order).
    fn dense(&self) -> Vec<f32> {
        let f = self.fmt;
        let (d, m, kc, p, nb, ng) = (f.d(), f.m(), f.kc(), f.p(), f.blocks(self.cols), f.groups(self.cols));
        let mut w = vec![0f32; self.rows * self.cols];
        for r in 0..self.rows {
            let row = &mut w[r * self.cols..(r + 1) * self.cols];
            for b in 0..nb {
                let sp = b * p / nb;
                for mi in 0..m {
                    let c = self.codes[(r * nb + b) * m + mi] as usize;
                    let cw = &self.books[((sp * m + mi) * kc + c) * d..][..d];
                    for (o, v) in row[b * d..((b + 1) * d).min(self.cols)].iter_mut().zip(cw) {
                        *o += v;
                    }
                }
            }
            match f.scale {
                VqScale::None => {}
                VqScale::Row => row.iter_mut().for_each(|v| *v *= self.scales[r]),
                VqScale::Group(g) => {
                    for (j, v) in row.iter_mut().enumerate() {
                        *v *= self.scales[r * ng + j / g as usize];
                    }
                }
            }
        }
        w
    }
}

fn formats() -> Vec<VqFormat> {
    let f = |dim, bits, stages, subspaces, scale| VqFormat { dim, bits, stages, subspaces, scale, shared_books: false };
    vec![
        VqFormat::plain(2, 8),
        VqFormat::plain(3, 9),
        VqFormat::plain(4, 10),
        f(4, 12, 1, 1, VqScale::Row),
        f(1, 3, 1, 1, VqScale::None),
        f(2, 2, 1, 1, VqScale::Row),
        f(8, 6, 2, 1, VqScale::Row),
        f(3, 9, 3, 1, VqScale::Group(6)),
        f(2, 8, 1, 3, VqScale::Group(4)),
        f(5, 11, 2, 2, VqScale::None),
    ]
}

fn isas() -> Vec<Isa> {
    [Isa::Scalar, Isa::Avx2, Isa::Neon].into_iter().filter(|i| i.available()).collect()
}

#[test]
fn every_layout_isa_and_thread_count_matches_the_dense_reference() {
    let mut rng = Rng(41);
    for fmt in formats() {
        for (rows, cols) in [(1, 7), (13, 48), (64, 100), (203, 96)] {
            if fmt.check(cols).is_err() {
                continue;
            }
            let pt = parts(&mut rng, rows, cols, fmt);
            let m = pt.matrix();
            let w = pt.dense();
            assert_eq!(m.to_f32(), w, "{} {rows}×{cols}: expansion is not bit-exact", fmt.name());
            assert_eq!(m.bytes(), Format::Vq(fmt).bytes(rows, cols));
            for n in [1usize, 3, 11] {
                let x = rng.vec(n * cols);
                for threads in [1, 3] {
                    let mut first: Option<Vec<f32>> = None;
                    for &isa in &isas() {
                        let mut y = vec![0f32; n * rows];
                        m.matmul(&Exec::with_isa(threads, isa).unwrap(), &x, n, &mut y).unwrap();
                        for t in 0..n {
                            for r in 0..rows {
                                let want: f64 =
                                    (0..cols).map(|j| f64::from(w[r * cols + j]) * f64::from(x[t * cols + j])).sum();
                                let mag: f64 = (0..cols)
                                    .map(|j| (f64::from(w[r * cols + j]) * f64::from(x[t * cols + j])).abs())
                                    .sum();
                                let got = f64::from(y[t * rows + r]);
                                assert!(
                                    (got - want).abs() <= 1e-5 * mag.max(1.0),
                                    "{} {rows}×{cols} n={n} t={threads} {isa:?}: [{t},{r}] {got} vs {want}",
                                    fmt.name()
                                );
                            }
                        }
                        match &first {
                            None => first = Some(y),
                            Some(f) => assert_eq!(f, &y, "{} {isa:?} t={threads}: not bit-identical", fmt.name()),
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn simd_primitives_match_scalar_bit_for_bit_even_on_garbage_codes() {
    let mut rng = Rng(9);
    for b in [Isa::Avx2, Isa::Neon].into_iter().filter_map(crate::Backend::for_isa) {
        for (kc, h) in [(8usize, 0u32), (256, 0), (512, 1), (1024, 2), (4096, 4)] {
            let n = 40;
            let tabs: Vec<Vec<f32>> = (0..3).map(|_| rng.vec(kc)).collect();
            // Codes and high bits are random bytes: masking must keep every lookup in range.
            let los: Vec<Vec<u8>> = (0..3).map(|_| (0..n).map(|_| rng.next_u64() as u8).collect()).collect();
            let his: Vec<Vec<u8>> =
                (0..3).map(|_| (0..(n / 8) * h as usize + 4).map(|_| rng.next_u64() as u8).collect()).collect();
            let planes: Vec<Plane<'_>> = (0..3).map(|i| Plane { tab: &tabs[i], lo: &los[i], hi: &his[i] }).collect();
            let init = rng.vec(n);
            let (mut a, mut c) = (init.clone(), init.clone());
            gather(b, &planes, h, &mut a);
            gather_scalar(&planes, h, &mut c);
            assert_eq!(a, c, "{b:?} gather k={kc}");
            let s = rng.vec(n);
            let (mut a, mut c) = (init.clone(), init);
            gather_scaled(b, planes[1], h, &s, &mut a);
            gather_scaled_scalar(planes[1], h, &s, &mut c);
            assert_eq!(a, c, "{b:?} gather_scaled k={kc}");
            for d in [1usize, 2, 3, 4, 7, 16] {
                let book = rng.vec(d * kc);
                let x = rng.vec(d);
                let (mut t1, mut t2) = (vec![0f32; kc], vec![0f32; kc]);
                build_table(b, &book, d, &x, &mut t1);
                build_table_scalar(&book, d, &x, &mut t2);
                assert_eq!(t1, t2, "{b:?} table d={d} k={kc}");
            }
        }
    }
}

#[test]
fn shared_books_are_one_allocation_and_not_counted_per_matrix() {
    let mut rng = Rng(3);
    let fmt = VqFormat { shared_books: true, ..VqFormat::plain(3, 9) };
    let a = parts(&mut rng, 16, 30, fmt);
    let books = VqBooks::from_row_major(3, 9, 1, 1, &a.books).unwrap();
    let m1 = Matrix::from_vq_parts(16, 30, fmt, books.clone(), &a.scales, &a.codes).unwrap();
    let m2 = Matrix::from_vq_parts(16, 30, fmt, books.clone(), &a.scales, &a.codes).unwrap();
    assert!(Arc::ptr_eq(m1.vq_books().unwrap(), m2.vq_books().unwrap()));
    let own = Format::Vq(VqFormat { shared_books: false, ..fmt }).bytes(16, 30);
    assert_eq!(m1.bytes() + books.bytes(), own);
    // 9-bit codes cost 9 bits each (1 low byte + 1 high bit), plus the 4-byte slack.
    let codes = 16 * 10;
    assert_eq!(m1.bytes(), codes + codes / 8 + 4 + 4 * 16);
}

#[test]
fn bad_parts_are_refused() {
    let mut rng = Rng(5);
    let fmt = VqFormat::plain(2, 8);
    let p = parts(&mut rng, 4, 10, fmt);
    let books = VqBooks::from_row_major(2, 8, 1, 1, &p.books).unwrap();
    let build =
        |scales: &[f32], codes: &[u32], f: VqFormat| Matrix::from_vq_parts(4, 10, f, books.clone(), scales, codes);
    assert!(build(&p.scales, &p.codes, fmt).is_ok());
    let mut big = p.codes.clone();
    big[3] = 256;
    assert!(build(&p.scales, &big, fmt).is_err(), "code out of range");
    assert!(build(&p.scales, &p.codes[1..], fmt).is_err(), "too few codes");
    assert!(build(&p.scales[1..], &p.codes, fmt).is_err(), "too few scales");
    let mut nan = p.scales.clone();
    nan[0] = f32::NAN;
    assert!(build(&nan, &p.codes, fmt).is_err(), "non-finite scale");
    assert!(build(&p.scales, &p.codes, VqFormat::plain(2, 9)).is_err(), "books of another geometry");
    assert!(VqBooks::from_row_major(2, 8, 1, 1, &p.books[1..]).is_err());
    assert!(VqBooks::from_row_major(2, 13, 1, 1, &[]).is_err(), "k above the native limit");
    let mut inf = p.books.clone();
    inf[0] = f32::INFINITY;
    assert!(VqBooks::from_row_major(2, 8, 1, 1, &inf).is_err());
    assert!(VqFormat { scale: VqScale::Group(3), ..fmt }.check(10).is_err(), "group not a multiple of d");
    assert!(VqFormat { subspaces: 6, ..fmt }.check(10).is_err(), "more sub-spaces than blocks");
    assert!(matches!(MatrixBuilder::new(4, 10, Format::Vq(fmt)), Err(NanoError::Unsupported(_))));
    assert_eq!(Format::Vq(fmt).name(), "vq-d2-k8");
}
