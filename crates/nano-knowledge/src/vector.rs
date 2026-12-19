//! int8 vectors and brute-force search (TD-006: HNSW only when measurements require
//! it; at 10⁴–10⁵ chunks a linear int8 scan takes milliseconds).
//!
//! Each vector is L2-normalized, then quantized symmetrically per vector:
//! `q = round(x / s)`, `s = max|x| / 127`. The score is `dot(q_a, q_b) · s_a · s_b`, an
//! approximation of cosine similarity.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// A quantized vector.
#[derive(Debug, Clone, PartialEq)]
pub struct QVec {
    pub data: Vec<i8>,
    pub scale: f32,
}

/// Normalize and quantize.
pub fn quantize(v: &[f32]) -> QVec {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    let inv = if norm > 1e-12 { 1.0 / norm } else { 0.0 };
    let max = v.iter().fold(0f32, |m, x| m.max((x * inv).abs()));
    if max <= 0.0 {
        return QVec { data: vec![0; v.len()], scale: 0.0 };
    }
    let scale = max / 127.0;
    let data = v.iter().map(|x| ((x * inv) / scale).round().clamp(-127.0, 127.0) as i8).collect();
    QVec { data, scale }
}

pub fn to_blob(q: &QVec) -> Vec<u8> {
    q.data.iter().map(|&x| x as u8).collect()
}

pub fn from_blob(b: &[u8]) -> Vec<i8> {
    b.iter().map(|&x| x as i8).collect()
}

#[inline]
pub fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
    a.iter().zip(b).map(|(&x, &y)| x as i32 * y as i32).sum()
}

/// 1-bit sketches of all vectors of one tenant, for dense candidate preselection.
///
/// Keeping the int8 vectors in RAM cost ~272 B per chunk: 30.7 MiB at 118k chunks, linear
/// in the corpus (docs/phases/PHASE-7.md §8). A sketch keeps one bit per component (the
/// sign), 32 B for 256 dimensions, plus the chunk id and collection: 44 B per chunk.
/// [`VectorSet::preselect`] scores sketches asymmetrically against the int8 query
/// (Σ ±q_i: the query keeps its precision) and returns the best `pool` rows; the store then
/// re-scores those with the exact int8 vectors read from SQLite, so the scores, the dense
/// floor and the final order are the same as with an int8 scan whenever the exact top
/// `limit` falls inside the pool.
#[derive(Debug, Default)]
pub struct VectorSet {
    pub dim: usize,
    pub chunk_ids: Vec<i64>,
    /// Index into `collections` per row.
    pub collection_idx: Vec<u32>,
    pub collections: Vec<String>,
    /// `dim.div_ceil(8)` bytes per row; bit `k` of byte `j` = component `8j + k` > 0.
    bits: Vec<u8>,
}

impl VectorSet {
    pub fn new(dim: usize) -> Self {
        VectorSet { dim, ..Default::default() }
    }

    /// Room for `rows` sketches without regrowing (the set is built once per tenant).
    pub fn with_capacity(dim: usize, rows: usize) -> Self {
        VectorSet {
            dim,
            chunk_ids: Vec::with_capacity(rows),
            collection_idx: Vec::with_capacity(rows),
            collections: Vec::new(),
            bits: Vec::with_capacity(rows * dim.div_ceil(8)),
        }
    }

    pub fn len(&self) -> usize {
        self.chunk_ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.chunk_ids.is_empty()
    }

    fn row_bytes(&self) -> usize {
        self.dim.div_ceil(8)
    }

    /// Add one vector (int8 components; only their signs are kept).
    pub fn push(&mut self, chunk_id: i64, collection: &str, data: &[i8]) {
        if data.len() != self.dim {
            return;
        }
        let idx = match self.collections.iter().position(|c| c == collection) {
            Some(i) => i,
            None => {
                self.collections.push(collection.to_string());
                self.collections.len() - 1
            }
        };
        self.chunk_ids.push(chunk_id);
        self.collection_idx.push(idx as u32);
        for byte in data.chunks(8) {
            self.bits.push(byte.iter().enumerate().fold(0u8, |b, (k, &x)| b | (u8::from(x > 0) << k)));
        }
    }

    /// Bytes held (for stats).
    pub fn bytes(&self) -> usize {
        self.bits.len() + self.chunk_ids.len() * 8 + self.collection_idx.len() * 4
    }

    /// The `pool` chunk ids whose sketches score best against `query`, restricted to
    /// `collections` (empty = all but the service collections), best first. Ties keep row order.
    pub fn preselect(&self, query: &QVec, pool: usize, collections: &[String]) -> Vec<i64> {
        if pool == 0 || self.is_empty() || query.data.len() != self.dim || query.scale == 0.0 {
            return Vec::new();
        }
        // Empty = every collection except the service ones (`_chat`, ...), which are only
        // searched when named (crate::store::is_service_collection).
        let allowed: Option<Vec<bool>> = if collections.is_empty() {
            self.collections
                .iter()
                .any(|c| crate::store::is_service_collection(c))
                .then(|| self.collections.iter().map(|c| !crate::store::is_service_collection(c)).collect())
        } else {
            Some(self.collections.iter().map(|c| collections.contains(c)).collect())
        };
        // lut[j][b] = Σ q_{8j+k} over the set bits k of b. The sketch score Σ ±q_i equals
        // 2·Σ_{bit set} q_i − Σ q_i, so ranking by the first term is enough.
        let nb = self.row_bytes();
        let mut lut = vec![0i32; nb * 256];
        for j in 0..nb {
            let t = &mut lut[j * 256..(j + 1) * 256];
            for b in 1..256usize {
                let k = b.trailing_zeros() as usize;
                let q = query.data.get(j * 8 + k).map_or(0, |&x| i32::from(x));
                t[b] = t[b & (b - 1)] + q;
            }
        }
        // Bounded min-heap of (score, Reverse(row)): the worst kept row is on top.
        let mut heap: BinaryHeap<Reverse<(i32, Reverse<usize>)>> = BinaryHeap::with_capacity(pool + 1);
        for (row, code) in self.bits.chunks_exact(nb).enumerate() {
            if let Some(a) = &allowed
                && !a[self.collection_idx[row] as usize]
            {
                continue;
            }
            let score: i32 = code.iter().enumerate().map(|(j, &b)| lut[j * 256 + b as usize]).sum();
            let item = Reverse((score, Reverse(row)));
            if heap.len() < pool {
                heap.push(item);
            } else if heap.peek().is_some_and(|top| item < *top) {
                heap.pop();
                heap.push(item);
            }
        }
        let mut rows: Vec<(i32, usize)> = heap.into_iter().map(|Reverse((s, Reverse(r)))| (s, r)).collect();
        rows.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        rows.into_iter().map(|(_, row)| self.chunk_ids[row]).collect()
    }
}

/// Exact top-`k` of `(chunk id, int8 vector, scale)` rows against `query` (cosine
/// approximation of [`quantize`]), best first; ties by chunk id.
pub fn rank_exact(query: &QVec, rows: &[(i64, Vec<i8>, f32)], k: usize) -> Vec<(i64, f32)> {
    let mut scored: Vec<(i64, f32)> = rows
        .iter()
        .filter(|(_, v, _)| v.len() == query.data.len())
        .map(|(id, v, s)| (*id, dot_i8(&query.data, v) as f32 * query.scale * s))
        .collect();
    scored.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    scored.truncate(k);
    scored
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantization_preserves_cosine() {
        let a = [0.3f32, -0.5, 0.8, 0.1];
        let b = [0.25f32, -0.4, 0.9, 0.0];
        let (qa, qb) = (quantize(&a), quantize(&b));
        let exact = {
            let n = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
            a.iter().zip(&b).map(|(x, y)| x * y).sum::<f32>() / (n(&a) * n(&b))
        };
        let approx = dot_i8(&qa.data, &qb.data) as f32 * qa.scale * qb.scale;
        assert!((exact - approx).abs() < 0.01, "{exact} vs {approx}");
        assert_eq!(from_blob(&to_blob(&qa)), qa.data);
        assert_eq!(quantize(&[0.0, 0.0]).scale, 0.0);
    }

    fn set_of(rows: &[(i64, &str, [f32; 2])]) -> (VectorSet, Vec<(i64, Vec<i8>, f32)>) {
        let mut set = VectorSet::new(2);
        let mut exact = Vec::new();
        for &(id, coll, v) in rows {
            let q = quantize(&v);
            set.push(id, coll, &q.data);
            exact.push((id, q.data, q.scale));
        }
        (set, exact)
    }

    #[test]
    fn preselect_and_rank() {
        let (set, exact) =
            set_of(&[(1, "a", [1.0, 0.0]), (2, "b", [0.0, 1.0]), (3, "a", [0.7, 0.7]), (4, "a", [-1.0, -0.2])]);
        let q = quantize(&[1.0, 0.1]);
        // Sketches: 1 = (+,0) 2 = (0,+) 3 = (+,+) 4 = (−,−); the query weighs x most.
        assert_eq!(set.preselect(&q, 2, &[]), vec![3, 1]);
        assert_eq!(set.preselect(&q, 10, &["b".to_string()]), vec![2]);
        assert!(set.preselect(&q, 0, &[]).is_empty());
        assert_eq!(set.preselect(&q, 10, &[]).len(), 4);
        let pool: Vec<_> = exact.iter().filter(|r| [1, 3].contains(&r.0)).cloned().collect();
        let ranked = rank_exact(&q, &pool, 1);
        assert_eq!(ranked.len(), 1);
        assert_eq!(ranked[0].0, 1, "exact re-scoring puts the closest vector first");
        assert!((ranked[0].1 - 0.995).abs() < 0.01);
        assert_eq!(set.bytes(), 4 + 4 * 8 + 4 * 4);
    }

    /// A pool as large as the set makes preselection lossless: the exact ranking over the
    /// pool equals a full exact scan.
    #[test]
    fn full_pool_matches_exact_scan() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % 2001) as f32 / 1000.0 - 1.0
        };
        let dim = 37;
        let mut set = VectorSet::with_capacity(dim, 300);
        let mut rows = Vec::new();
        for id in 0..300 {
            let v: Vec<f32> = (0..dim).map(|_| next()).collect();
            let q = quantize(&v);
            set.push(id, if id % 3 == 0 { "x" } else { "y" }, &q.data);
            rows.push((id, q.data, q.scale));
        }
        let q = quantize(&(0..dim).map(|_| next()).collect::<Vec<_>>());
        let pool = set.preselect(&q, 300, &[]);
        let pooled: Vec<_> = rows.iter().filter(|r| pool.contains(&r.0)).cloned().collect();
        assert_eq!(rank_exact(&q, &pooled, 10), rank_exact(&q, &rows, 10));
        let only_x = set.preselect(&q, 300, &["x".to_string()]);
        assert_eq!(only_x.len(), 100);
        assert!(only_x.iter().all(|id| id % 3 == 0));
    }
}
