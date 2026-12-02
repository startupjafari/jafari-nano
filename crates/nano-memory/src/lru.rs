//! Bounded LRU map with TTL and byte accounting (the in-memory front of every cache layer).
//!
//! - Recency order is a `BTreeMap<tick, key>`: O(log n) per operation, no `unsafe`, no
//!   extra dependency. At the configured sizes (≤ 10^5 entries) this costs microseconds.
//! - Every entry carries its own byte estimate; inserts evict least-recently-used entries
//!   until both `max_entries` and `max_bytes` hold. An entry larger than `max_bytes` is
//!   refused instead of flushing the whole cache.
//! - Expired entries are dropped lazily on access and eagerly by [`BoundedLru::purge_expired`].

use std::collections::{BTreeMap, HashMap};
use std::hash::Hash;

#[derive(Debug)]
struct Slot<V> {
    value: V,
    bytes: usize,
    tick: u64,
    expires_at_ms: u64,
}

/// Result of [`BoundedLru::insert`].
#[derive(Debug)]
pub(crate) enum Inserted<K, V> {
    /// Stored. `evicted` are the entries removed to make room (LRU first); a previous value
    /// under the same key is replaced silently.
    Stored { evicted: Vec<(K, V)> },
    /// The entry alone exceeds the byte limit (or the limit is zero); nothing changed.
    TooLarge,
}

/// Result of [`BoundedLru::get`].
#[derive(Debug)]
pub(crate) enum Lookup<'a, V> {
    Hit(&'a V),
    Miss,
    /// Found but expired; it has been removed.
    Expired,
}

#[derive(Debug)]
pub(crate) struct BoundedLru<K, V> {
    map: HashMap<K, Slot<V>>,
    order: BTreeMap<u64, K>,
    next_tick: u64,
    bytes: usize,
    max_entries: usize,
    max_bytes: usize,
}

impl<K: Hash + Eq + Clone, V> BoundedLru<K, V> {
    pub(crate) fn new(max_entries: usize, max_bytes: usize) -> Self {
        BoundedLru { map: HashMap::new(), order: BTreeMap::new(), next_tick: 0, bytes: 0, max_entries, max_bytes }
    }

    pub(crate) fn len(&self) -> usize {
        self.map.len()
    }

    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }

    pub(crate) fn max_entries(&self) -> usize {
        self.max_entries
    }

    pub(crate) fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    fn bump(&mut self) -> u64 {
        self.next_tick += 1;
        self.next_tick
    }

    /// Insert or replace. Never leaves the map above its limits.
    pub(crate) fn insert(&mut self, key: K, value: V, bytes: usize, expires_at_ms: u64) -> Inserted<K, V> {
        if self.max_entries == 0 || bytes > self.max_bytes {
            return Inserted::TooLarge;
        }
        self.remove(&key);
        let mut evicted = Vec::new();
        while self.map.len() + 1 > self.max_entries || self.bytes + bytes > self.max_bytes {
            match self.pop_lru() {
                Some(e) => evicted.push(e),
                None => break,
            }
        }
        let tick = self.bump();
        self.order.insert(tick, key.clone());
        self.bytes += bytes;
        self.map.insert(key, Slot { value, bytes, tick, expires_at_ms });
        Inserted::Stored { evicted }
    }

    /// Look up and mark as most recently used.
    pub(crate) fn get(&mut self, key: &K, now_ms: u64) -> Lookup<'_, V> {
        let Some(slot) = self.map.get(key) else { return Lookup::Miss };
        if slot.expires_at_ms <= now_ms {
            self.remove(key);
            return Lookup::Expired;
        }
        let old_tick = slot.tick;
        let tick = self.bump();
        if let Some(k) = self.order.remove(&old_tick) {
            self.order.insert(tick, k);
        }
        let slot = self.map.get_mut(key).expect("present");
        slot.tick = tick;
        Lookup::Hit(&slot.value)
    }

    /// Mark as most recently used without reading (no expiry check).
    pub(crate) fn touch(&mut self, key: &K) -> bool {
        let Some(old_tick) = self.map.get(key).map(|s| s.tick) else { return false };
        let tick = self.bump();
        if let Some(k) = self.order.remove(&old_tick) {
            self.order.insert(tick, k);
        }
        if let Some(s) = self.map.get_mut(key) {
            s.tick = tick;
        }
        true
    }

    pub(crate) fn remove(&mut self, key: &K) -> Option<V> {
        let slot = self.map.remove(key)?;
        self.order.remove(&slot.tick);
        self.bytes -= slot.bytes;
        Some(slot.value)
    }

    fn pop_lru(&mut self) -> Option<(K, V)> {
        let (_, key) = self.order.pop_first()?;
        let slot = self.map.remove(&key).expect("order and map agree");
        self.bytes -= slot.bytes;
        Some((key, slot.value))
    }

    /// Remove expired entries; returns their keys.
    pub(crate) fn purge_expired(&mut self, now_ms: u64) -> Vec<K> {
        let expired: Vec<K> =
            self.map.iter().filter(|(_, s)| s.expires_at_ms <= now_ms).map(|(k, _)| k.clone()).collect();
        for k in &expired {
            self.remove(k);
        }
        expired
    }

    /// Remove every entry for which `f` returns false; returns the removed keys.
    pub(crate) fn retain(&mut self, mut f: impl FnMut(&K, &V) -> bool) -> Vec<K> {
        let drop: Vec<K> = self.map.iter().filter(|(k, s)| !f(k, &s.value)).map(|(k, _)| k.clone()).collect();
        for k in &drop {
            self.remove(k);
        }
        drop
    }

    pub(crate) fn clear(&mut self) -> usize {
        let n = self.map.len();
        self.map.clear();
        self.order.clear();
        self.bytes = 0;
        n
    }

    /// Unordered iteration over live and expired entries (callers check expiry).
    pub(crate) fn iter(&self) -> impl Iterator<Item = (&K, &V, u64)> {
        self.map.iter().map(|(k, s)| (k, &s.value, s.expires_at_ms))
    }

    /// Keys from least to most recently used.
    #[cfg(test)]
    pub(crate) fn keys_lru_order(&self) -> Vec<K> {
        self.order.values().cloned().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evicts_lru_by_entries_and_bytes() {
        let mut l = BoundedLru::new(3, 100);
        for (k, b) in [(1, 10), (2, 10), (3, 10)] {
            assert!(matches!(l.insert(k, k * 10, b, u64::MAX), Inserted::Stored { .. }));
        }
        assert!(matches!(l.get(&1, 0), Lookup::Hit(10)));
        // 4 evicts 2 (1 was touched).
        let Inserted::Stored { evicted, .. } = l.insert(4, 40, 10, u64::MAX) else { panic!() };
        assert_eq!(evicted.iter().map(|e| e.0).collect::<Vec<_>>(), vec![2]);
        assert_eq!(l.keys_lru_order(), vec![3, 1, 4]);
        // A big entry evicts several by bytes.
        let Inserted::Stored { evicted, .. } = l.insert(5, 50, 85, u64::MAX) else { panic!() };
        assert_eq!(evicted.len(), 2);
        assert!(l.bytes() <= 100 && l.len() <= 3);
        assert!(matches!(l.insert(6, 60, 101, u64::MAX), Inserted::TooLarge));
    }

    #[test]
    fn ttl_and_replace() {
        let mut l = BoundedLru::new(10, 1000);
        l.insert("a", 1, 5, 100);
        assert!(matches!(l.get(&"a", 99), Lookup::Hit(1)));
        assert!(matches!(l.get(&"a", 100), Lookup::Expired));
        assert_eq!(l.len(), 0);
        l.insert("b", 1, 5, 100);
        assert!(matches!(l.insert("b", 2, 7, 200), Inserted::Stored { .. }));
        assert_eq!(l.len(), 1);
        assert_eq!(l.bytes(), 7);
        l.insert("c", 3, 5, 50);
        assert_eq!(l.purge_expired(60), vec!["c"]);
        assert_eq!(l.len(), 1);
    }
}
