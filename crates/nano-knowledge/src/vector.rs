//! int8 vectors and brute-force search (TD-006: HNSW only when measurements require
//! it; at 10⁴–10⁵ chunks a linear int8 scan takes milliseconds).
//!
//! Each vector is L2-normalized, then quantized symmetrically per vector:
//! `q = round(x / s)`, `s = max|x| / 127`. The score is `dot(q_a, q_b) · s_a · s_b`, an
//! approximation of cosine similarity.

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

/// All vectors of one tenant, contiguous for a cache-friendly scan.
#[derive(Debug, Default)]
pub struct VectorSet {
    pub dim: usize,
    pub chunk_ids: Vec<i64>,
    /// Index into `collections` per row.
    pub collection_idx: Vec<u32>,
    pub collections: Vec<String>,
    pub data: Vec<i8>,
    pub scales: Vec<f32>,
}

impl VectorSet {
    pub fn new(dim: usize) -> Self {
        VectorSet { dim, ..Default::default() }
    }

    pub fn len(&self) -> usize {
        self.chunk_ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.chunk_ids.is_empty()
    }

    pub fn push(&mut self, chunk_id: i64, collection: &str, data: &[i8], scale: f32) {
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
        self.data.extend_from_slice(data);
        self.scales.push(scale);
    }

    /// Bytes held (for stats).
    pub fn bytes(&self) -> usize {
        self.data.len() + self.scales.len() * 4 + self.chunk_ids.len() * 8 + self.collection_idx.len() * 4
    }

    /// Top-`k` (chunk id, cosine) restricted to `collections` (empty = all).
    pub fn search(&self, query: &QVec, k: usize, collections: &[String]) -> Vec<(i64, f32)> {
        if k == 0 || self.is_empty() || query.data.len() != self.dim || query.scale == 0.0 {
            return Vec::new();
        }
        let allowed: Option<Vec<bool>> = if collections.is_empty() {
            None
        } else {
            Some(self.collections.iter().map(|c| collections.contains(c)).collect())
        };
        let mut scored: Vec<(f32, usize)> = Vec::with_capacity(self.len());
        for (row, chunk) in self.data.chunks_exact(self.dim).enumerate() {
            if let Some(a) = &allowed
                && !a[self.collection_idx[row] as usize]
            {
                continue;
            }
            let s = dot_i8(&query.data, chunk) as f32 * query.scale * self.scales[row];
            scored.push((s, row));
        }
        let k = k.min(scored.len());
        if k == 0 {
            return Vec::new();
        }
        let cmp = |a: &(f32, usize), b: &(f32, usize)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
        if k < scored.len() {
            scored.select_nth_unstable_by(k - 1, cmp);
            scored.truncate(k);
        }
        scored.sort_unstable_by(cmp);
        scored.into_iter().map(|(s, row)| (self.chunk_ids[row], s)).collect()
    }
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

    #[test]
    fn search_ranks_and_filters() {
        let mut set = VectorSet::new(2);
        for (id, coll, v) in [(1, "a", [1.0, 0.0]), (2, "b", [0.0, 1.0]), (3, "a", [0.7, 0.7])] {
            let q = quantize(&v);
            set.push(id, coll, &q.data, q.scale);
        }
        let q = quantize(&[1.0, 0.1]);
        let hits = set.search(&q, 2, &[]);
        assert_eq!(hits.iter().map(|h| h.0).collect::<Vec<_>>(), vec![1, 3]);
        let hits = set.search(&q, 5, &["b".to_string()]);
        assert_eq!(hits.iter().map(|h| h.0).collect::<Vec<_>>(), vec![2]);
        assert!(set.search(&q, 0, &[]).is_empty());
    }
}
