use super::*;
use crate::weights::Linear;
use nano_kernels::{Format, Matrix};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

/// A layer of exactly `4 · (cols + 7 + 2)` bytes (q is `1 × cols`, the rest `1 × 1`).
fn layer(cols: usize) -> LayerWeights {
    let lin =
        |c: usize| Linear { name: "w".into(), w: Matrix::from_f32(1, c, &vec![0.5; c], Format::F32).unwrap(), b: None };
    LayerWeights {
        input_norm: vec![1.0],
        post_attention_norm: vec![1.0],
        q: lin(cols),
        k: lin(1),
        v: lin(1),
        o: lin(1),
        q_norm: None,
        k_norm: None,
        gate: lin(1),
        up: lin(1),
        down: lin(1),
    }
}

const COLS: usize = 1000;

fn size() -> u64 {
    layer(COLS).bytes() as u64
}

/// Counts decodes, can be slow, can fail or panic on chosen layers, and tracks how many
/// decodes run at once.
#[derive(Default)]
struct Fake {
    decodes: AtomicUsize,
    running: AtomicUsize,
    max_running: AtomicUsize,
    delay_ms: u64,
    fail: Option<usize>,
    panic: Option<usize>,
}

impl LayerDecoder for Fake {
    fn decode(&self, i: usize) -> NanoResult<LayerWeights> {
        let now = self.running.fetch_add(1, Ordering::SeqCst) + 1;
        self.max_running.fetch_max(now, Ordering::SeqCst);
        std::thread::sleep(Duration::from_millis(self.delay_ms));
        self.running.fetch_sub(1, Ordering::SeqCst);
        self.decodes.fetch_add(1, Ordering::SeqCst);
        if self.fail == Some(i) {
            return Err(NanoError::Integrity(format!("layer {i} is corrupt")));
        }
        assert!(self.panic != Some(i), "decoder bug on layer {i}");
        Ok(layer(COLS))
    }
}

fn cache(l: usize, budget_layers: Option<f64>, policy: LayerPolicy, prefetch: usize, f: Arc<Fake>) -> LayerCache {
    let budget = budget_layers.map(|b| (b * size() as f64) as u64);
    LayerCache::new(vec![size(); l], budget, policy, prefetch, f).unwrap()
}

fn passes(c: &LayerCache, l: usize, n: usize) {
    for _ in 0..n {
        for i in 0..l {
            c.get(i).unwrap();
        }
    }
}

#[test]
fn lru_misses_every_layer_of_a_cyclic_scan_and_pinned_stream_does_not() {
    let (l, n) = (10, 5);
    let f = Arc::new(Fake::default());
    let lru = cache(l, Some(5.0), LayerPolicy::Lru, 0, f.clone());
    passes(&lru, l, n);
    assert_eq!(f.decodes.load(Ordering::SeqCst), l * n, "LRU reloads every layer of every pass");
    let f = Arc::new(Fake::default());
    let pinned = cache(l, Some(5.0), LayerPolicy::PinnedStream, 0, f.clone());
    assert_eq!(pinned.shape(), (4, 0), "budget 5 layers, window 1: 4 pinned");
    passes(&pinned, l, n);
    // First pass loads all 10; every later pass reloads only the 6 streamed layers.
    assert_eq!(f.decodes.load(Ordering::SeqCst), l + (n - 1) * (l - 4));
    let st = pinned.stats();
    assert!(st.peak_layer_bytes <= 5 * size(), "peak {} > budget", st.peak_layer_bytes);
}

#[test]
fn prefetch_overlaps_decoding_and_keeps_the_budget() {
    let (l, n) = (8, 4);
    for policy in [LayerPolicy::PinnedStream, LayerPolicy::Lru] {
        let f = Arc::new(Fake { delay_ms: 5, ..Fake::default() });
        let c = cache(l, Some(4.0), policy, 1, f.clone());
        for _ in 0..n {
            for i in 0..l {
                c.get(i).unwrap();
                std::thread::sleep(Duration::from_millis(8)); // "compute"
            }
        }
        let st = c.stats();
        assert!(st.prefetch_loads > 0 && st.prefetch_hits > 0, "{policy:?}: {st:?}");
        assert!(st.peak_layer_bytes <= 4 * size(), "{policy:?}: peak {} > budget {}", st.peak_layer_bytes, 4 * size());
        assert_eq!(st.prefetch_errors, 0);
    }
}

#[test]
fn no_budget_keeps_everything_and_prefetch_fills_ahead() {
    let f = Arc::new(Fake::default());
    let c = cache(6, None, LayerPolicy::PinnedStream, 2, f.clone());
    passes(&c, 6, 3);
    assert_eq!(f.decodes.load(Ordering::SeqCst), 6, "each layer decoded once");
    assert_eq!(c.stats().layer_evictions, 0);
}

#[test]
fn budget_for_one_layer_disables_prefetch_and_still_works() {
    let f = Arc::new(Fake::default());
    let c = cache(4, Some(1.0), LayerPolicy::PinnedStream, 3, f.clone());
    assert_eq!(c.shape(), (0, 0));
    passes(&c, 4, 2);
    assert_eq!(f.decodes.load(Ordering::SeqCst), 8);
    assert!(c.stats().peak_layer_bytes <= size());
}

#[test]
fn failing_and_panicking_decodes_are_errors_without_deadlock() {
    for (fail, panic) in [(Some(3), None), (None, Some(3))] {
        let f = Arc::new(Fake { delay_ms: 1, fail, panic, ..Fake::default() });
        let c = cache(6, Some(3.0), LayerPolicy::PinnedStream, 1, f.clone());
        for round in 0..3 {
            for i in 0..6 {
                let r = c.get(i);
                assert_eq!(r.is_err(), i == 3, "round {round} layer {i}: {:?}", r.err());
            }
        }
        // The worker gave up on layer 3 after its first failure; requests retried it.
        assert!(c.stats().prefetch_errors <= 1);
        assert!(c.stats().peak_layer_bytes <= 3 * size());
    }
}

#[test]
fn concurrent_requests_share_one_decode_and_drop_joins_the_worker() {
    let f = Arc::new(Fake { delay_ms: 20, ..Fake::default() });
    let c = Arc::new(cache(4, Some(2.0), LayerPolicy::PinnedStream, 1, f.clone()));
    std::thread::scope(|s| {
        for _ in 0..4 {
            let c = c.clone();
            s.spawn(move || c.get(2).unwrap());
        }
    });
    assert_eq!(f.decodes.load(Ordering::SeqCst) - c.stats().prefetch_loads as usize, 1, "one request decoded layer 2");
    let started = Instant::now();
    drop(Arc::try_unwrap(c).unwrap());
    assert!(started.elapsed() < Duration::from_secs(2), "drop waited for the worker too long");
    assert!(f.max_running.load(Ordering::SeqCst) <= 2);
}
