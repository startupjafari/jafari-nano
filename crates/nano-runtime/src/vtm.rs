//! Virtual Tensor Memory for decoder layers (ТЗ-3 §15, research hypothesis 5): which layers
//! stay in RAM under a byte budget, and a background worker that decodes the next layers
//! while the current one computes.
//!
//! ## Why not LRU
//! A forward pass reads layers `0, 1, …, L−1` and the next token starts again at 0: a cyclic
//! scan. LRU always evicts the layer that is needed soonest after the one being loaded, so
//! with room for `C < L` layers it misses on **every** layer of every token. The optimal
//! (Belady) choice for a known cyclic order is the opposite — evict the layer whose next use
//! is furthest away — which keeps a stable set resident and misses `L − C + 1` times per
//! pass. [`LayerPolicy::PinnedStream`] makes that explicit: a **pinned** set (never evicted)
//! fills the budget minus a **streaming window** of `1 + prefetch` layers; the other layers
//! stream through the window. Pinned layers are spread evenly over the depth, so the worker
//! decodes the next streamed layer while the pinned layers before it compute.
//!
//! ## Prefetch
//! With `prefetch = n > 0` the streaming window has `n` slots beyond the layer in use, and a
//! worker thread decodes the next non-resident layers after the last one requested
//! (cyclically) as far as room allows. It only evicts layers whose next use is later than
//! the one it prefetches (otherwise prefetching would cost more than it saves), never a
//! pinned one, never the layer in use.
//!
//! ## Memory accounting
//! The budget covers resident layers **and** every decode in flight: a decode first reserves
//! the layer's planned size (from tensor metadata), evicting as needed, and only then reads
//! anything, so `resident + reserved ≤ budget` at all times (`MemStats::peak_layer_bytes`
//! records the maximum). Transient conversion buffers of a decode (bounded per tensor, see
//! `weights::READ_BLOCK_ELEMS`) are outside the layer budget, as before.
//!
//! ## Concurrency
//! One mutex guards the slots; a condition variable wakes the worker (new request, freed
//! room, shutdown) and requests waiting for a layer the other side is decoding. Nobody
//! decodes while holding the lock. A failed (or panicking) prefetch marks the layer so the
//! worker does not retry it; the request then decodes it itself and returns the error.
//! Dropping the cache stops the worker after at most the decode it is running.

use crate::weights::{LayerWeights, MemStats};
use nano_core::{NanoError, NanoResult};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::Instant;

/// Which layers stay resident under a byte budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LayerPolicy {
    /// Least-recently-used eviction (the first version; worst case for cyclic scans).
    Lru,
    /// A fixed, evenly spread pinned set plus a streaming window (see the module docs).
    #[default]
    PinnedStream,
}

impl LayerPolicy {
    pub fn parse(s: &str) -> NanoResult<Self> {
        match s {
            "lru" => Ok(LayerPolicy::Lru),
            "pinned" | "pinned-stream" => Ok(LayerPolicy::PinnedStream),
            other => Err(NanoError::InvalidInput(format!("layer policy {other:?} (lru|pinned)"))),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            LayerPolicy::Lru => "lru",
            LayerPolicy::PinnedStream => "pinned",
        }
    }
}

/// Decodes one decoder layer (the weight store's loader).
pub(crate) trait LayerDecoder: Send + Sync + 'static {
    fn decode(&self, i: usize) -> NanoResult<LayerWeights>;
}

#[derive(Debug)]
struct Slots {
    layers: Vec<Option<Arc<LayerWeights>>>,
    /// A decode of the layer is in flight (worker or request).
    loading: Vec<bool>,
    /// The worker's last attempt failed; it does not retry until a request loads the layer.
    failed: Vec<bool>,
    /// Decoded by the worker and not used yet.
    prefetched: Vec<bool>,
    last_use: Vec<u64>,
    tick: u64,
    /// Last requested layer.
    cursor: Option<usize>,
    /// Planned bytes of decodes in flight.
    reserved: u64,
    stats: MemStats,
    shutdown: bool,
}

#[derive(Debug)]
struct Inner {
    sizes: Vec<u64>,
    budget: Option<u64>,
    policy: LayerPolicy,
    pinned: Vec<bool>,
    depth: usize,
    slots: Mutex<Slots>,
    cv: Condvar,
}

/// Decoder layers in memory: lazily decoded, kept under an optional budget, optionally
/// prefetched by a worker thread.
pub(crate) struct LayerCache {
    inner: Arc<Inner>,
    decoder: Arc<dyn LayerDecoder>,
    worker: Option<JoinHandle<()>>,
}

impl std::fmt::Debug for LayerCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LayerCache")
            .field("budget", &self.inner.budget)
            .field("policy", &self.inner.policy)
            .field("prefetch", &self.inner.depth)
            .finish_non_exhaustive()
    }
}

/// Pinned layers for `PinnedStream`: as many as fit in `budget − window`, evenly spread.
fn pin_set(sizes: &[u64], budget: u64, window: u64) -> Vec<bool> {
    let l = sizes.len();
    let mut pinned = vec![false; l];
    let largest = sizes.iter().copied().max().unwrap_or(0).max(1);
    let cap = budget.saturating_sub(window);
    let p = usize::try_from(cap / largest).unwrap_or(usize::MAX).min(l);
    for k in 0..p {
        pinned[k * l / p] = true;
    }
    pinned
}

impl LayerCache {
    /// `sizes`: planned bytes per layer (the budget must hold the largest, checked by the
    /// caller). `prefetch`: layers decoded ahead (0 = no worker).
    pub(crate) fn new(
        sizes: Vec<u64>,
        budget: Option<u64>,
        policy: LayerPolicy,
        prefetch: usize,
        decoder: Arc<dyn LayerDecoder>,
    ) -> NanoResult<Self> {
        let l = sizes.len();
        let largest = sizes.iter().copied().max().unwrap_or(0).max(1);
        // The window holds the layer in use plus the prefetched ones; a budget below that
        // shortens the prefetch depth (and with room for one layer only, disables it).
        let depth = match budget {
            Some(b) => prefetch.min(usize::try_from(b / largest).unwrap_or(usize::MAX).saturating_sub(1)),
            None => prefetch,
        }
        .min(l.saturating_sub(1));
        let pinned = match (budget, policy) {
            (Some(b), LayerPolicy::PinnedStream) => pin_set(&sizes, b, (1 + depth as u64) * largest),
            _ => vec![false; l],
        };
        let inner = Arc::new(Inner {
            budget,
            policy,
            pinned,
            depth,
            slots: Mutex::new(Slots {
                layers: (0..l).map(|_| None).collect(),
                loading: vec![false; l],
                failed: vec![false; l],
                prefetched: vec![false; l],
                last_use: vec![0; l],
                tick: 0,
                cursor: None,
                reserved: 0,
                stats: MemStats::default(),
                shutdown: false,
            }),
            cv: Condvar::new(),
            sizes,
        });
        let worker = if depth > 0 {
            let (inner, decoder) = (inner.clone(), decoder.clone());
            Some(
                std::thread::Builder::new()
                    .name("nano-layer-prefetch".into())
                    .spawn(move || worker_loop(&inner, decoder.as_ref()))
                    .map_err(|e| NanoError::Internal(format!("prefetch thread: {e}")))?,
            )
        } else {
            None
        };
        Ok(Self { inner, decoder, worker })
    }

    pub(crate) fn stats(&self) -> MemStats {
        self.inner.lock().stats
    }

    /// Set the counters the cache does not own (resident weights, all-layer size).
    pub(crate) fn set_totals(&self, resident: u64, all_layers: u64) {
        let mut s = self.inner.lock();
        s.stats.resident_bytes = resident;
        s.stats.all_layers_bytes = all_layers;
    }

    /// Number of pinned layers and the prefetch depth in effect.
    pub(crate) fn shape(&self) -> (usize, usize) {
        (self.inner.pinned.iter().filter(|&&p| p).count(), self.inner.depth)
    }

    /// Layer `i`, decoding it if needed.
    pub(crate) fn get(&self, i: usize) -> NanoResult<Arc<LayerWeights>> {
        let inner = &*self.inner;
        let mut s = inner.lock();
        s.tick += 1;
        let tick = s.tick;
        s.last_use[i] = tick;
        s.cursor = Some(i);
        inner.cv.notify_all(); // the worker looks at the new cursor
        loop {
            if let Some(l) = &s.layers[i] {
                let l = l.clone();
                if std::mem::take(&mut s.prefetched[i]) {
                    s.stats.prefetch_hits += 1;
                }
                return Ok(l);
            }
            if s.loading[i] {
                s.stats.prefetch_waits += 1;
                let t = Instant::now();
                s = inner.wait(s);
                s.stats.wait_seconds += t.elapsed().as_secs_f64();
                continue;
            }
            let need = inner.sizes[i];
            if !inner.make_room(&mut s, need, i, None) && s.loading.iter().any(|&b| b) {
                // Room is held by decodes in flight: wait for one to finish.
                s = inner.wait(s);
                continue;
            }
            s.loading[i] = true;
            s.reserved += need;
            inner.note_peak(&mut s);
            drop(s);
            let started = Instant::now();
            let r = decode_caught(self.decoder.as_ref(), i);
            let mut s = inner.lock();
            s.loading[i] = false;
            s.reserved -= need;
            if r.is_ok() {
                s.failed[i] = false; // loadable again: the worker may prefetch it next time
            }
            inner.cv.notify_all();
            let layer = Arc::new(r?);
            s.stats.decode_seconds += started.elapsed().as_secs_f64();
            s.stats.layer_loads += 1;
            inner.insert(&mut s, i, layer.clone());
            return Ok(layer);
        }
    }
}

impl Drop for LayerCache {
    fn drop(&mut self) {
        self.inner.lock().shutdown = true;
        self.inner.cv.notify_all();
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }
}

fn decode_caught(d: &dyn LayerDecoder, i: usize) -> NanoResult<LayerWeights> {
    catch_unwind(AssertUnwindSafe(|| d.decode(i)))
        .unwrap_or_else(|_| Err(NanoError::Internal(format!("decoding layer {i} panicked"))))
}

impl Inner {
    fn lock(&self) -> MutexGuard<'_, Slots> {
        // Every update under the lock is a few assignments; a poisoned lock stays consistent.
        self.slots.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn wait<'a>(&self, g: MutexGuard<'a, Slots>) -> MutexGuard<'a, Slots> {
        self.cv.wait(g).unwrap_or_else(|e| e.into_inner())
    }

    fn fits(&self, s: &Slots, need: u64) -> bool {
        self.budget.is_none_or(|b| s.stats.layer_bytes + s.reserved + need <= b)
    }

    /// Cyclic distance from the cursor to layer `j` (how soon it is needed again).
    fn dist(&self, s: &Slots, j: usize) -> usize {
        let l = self.sizes.len();
        s.cursor.map_or(j, |c| (j + l - c) % l)
    }

    /// Evict until `need` more bytes fit. Never evicts `keep`, a pinned layer, or (with
    /// `horizon`) a layer needed within `horizon` steps. Returns whether `need` fits.
    fn make_room(&self, s: &mut Slots, need: u64, keep: usize, horizon: Option<usize>) -> bool {
        while !self.fits(s, need) {
            let candidates = (0..self.sizes.len()).filter(|&j| {
                j != keep
                    && s.layers[j].is_some()
                    && !self.pinned[j]
                    && horizon.is_none_or(|h| self.dist(s, j) > h)
                    && Some(j) != s.cursor
            });
            let victim = match self.policy {
                LayerPolicy::Lru => candidates.min_by_key(|&j| s.last_use[j]),
                LayerPolicy::PinnedStream => candidates.max_by_key(|&j| self.dist(s, j)),
            };
            let Some(j) = victim else { return false };
            if let Some(old) = s.layers[j].take() {
                s.stats.layer_bytes -= old.bytes() as u64;
                s.stats.layer_evictions += 1;
                s.prefetched[j] = false;
            }
        }
        true
    }

    fn note_peak(&self, s: &mut Slots) {
        s.stats.peak_layer_bytes = s.stats.peak_layer_bytes.max(s.stats.layer_bytes + s.reserved);
    }

    fn insert(&self, s: &mut Slots, i: usize, layer: Arc<LayerWeights>) {
        s.stats.layer_bytes += layer.bytes() as u64;
        s.layers[i] = Some(layer);
        self.note_peak(s);
    }

    /// Next layer the worker should decode: the first one after the cursor (cyclically) that
    /// is neither resident, in flight, nor failed. How far ahead it gets is bounded by room:
    /// it may only evict layers needed later than the target ([`Self::make_room`]).
    fn target(&self, s: &Slots) -> Option<usize> {
        let c = s.cursor?;
        let l = self.sizes.len();
        (1..l).map(|k| (c + k) % l).find(|&j| s.layers[j].is_none() && !s.loading[j] && !s.failed[j])
    }
}

fn worker_loop(inner: &Inner, decoder: &dyn LayerDecoder) {
    let mut s = inner.lock();
    loop {
        if s.shutdown {
            return;
        }
        let Some(j) = inner.target(&s) else {
            s = inner.wait(s);
            continue;
        };
        let need = inner.sizes[j];
        let h = inner.dist(&s, j);
        if !inner.make_room(&mut s, need, j, Some(h)) {
            s = inner.wait(s);
            continue;
        }
        s.loading[j] = true;
        s.reserved += need;
        inner.note_peak(&mut s);
        drop(s);
        let started = Instant::now();
        let r = decode_caught(decoder, j);
        s = inner.lock();
        s.loading[j] = false;
        s.reserved -= need;
        match r {
            Ok(layer) => {
                s.stats.prefetch_loads += 1;
                s.stats.layer_loads += 1;
                s.stats.prefetch_seconds += started.elapsed().as_secs_f64();
                s.prefetched[j] = true;
                inner.insert(&mut s, j, Arc::new(layer));
            }
            Err(_) => {
                s.failed[j] = true;
                s.stats.prefetch_errors += 1;
            }
        }
        inner.cv.notify_all();
    }
}

#[cfg(test)]
mod tests;
