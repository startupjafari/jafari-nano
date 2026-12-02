//! Rate limiting: one token bucket per client (API key id, or remote IP without a key).
//!
//! Capacity = `api.rate_limit_per_minute` (the allowed burst), refill =
//! `rate_limit_per_minute / 60` tokens per second. `0` disables the limiter. The bucket map
//! is bounded: when it grows past [`MAX_BUCKETS`], full (idle) buckets are dropped first —
//! a full bucket is indistinguishable from a missing one.

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

pub const MAX_BUCKETS: usize = 4096;

#[derive(Debug, Clone, Copy)]
struct Bucket {
    tokens: f64,
    last: Instant,
}

#[derive(Debug)]
pub struct RateLimiter {
    capacity: f64,
    per_sec: f64,
    buckets: Mutex<HashMap<String, Bucket>>,
}

impl RateLimiter {
    pub fn new(per_minute: u32) -> Self {
        RateLimiter {
            capacity: per_minute as f64,
            per_sec: per_minute as f64 / 60.0,
            buckets: Mutex::new(HashMap::new()),
        }
    }

    pub fn enabled(&self) -> bool {
        self.capacity > 0.0
    }

    /// Take one token for `key`. `Err(retry_after)` when the bucket is empty.
    pub fn check(&self, key: &str) -> Result<(), Duration> {
        self.check_at(key, Instant::now())
    }

    fn check_at(&self, key: &str, now: Instant) -> Result<(), Duration> {
        if !self.enabled() {
            return Ok(());
        }
        let mut map = self.buckets.lock().unwrap_or_else(|e| e.into_inner());
        if map.len() >= MAX_BUCKETS && !map.contains_key(key) {
            let (cap, rate) = (self.capacity, self.per_sec);
            map.retain(|_, b| refill(b.tokens, b.last, now, cap, rate) < cap);
            if map.len() >= MAX_BUCKETS {
                // Every tracked client is mid-burst: evict the oldest activity.
                if let Some(oldest) = map.iter().min_by_key(|(_, b)| b.last).map(|(k, _)| k.clone()) {
                    map.remove(&oldest);
                }
            }
        }
        let b = map.entry(key.to_string()).or_insert(Bucket { tokens: self.capacity, last: now });
        b.tokens = refill(b.tokens, b.last, now, self.capacity, self.per_sec);
        b.last = now;
        if b.tokens >= 1.0 {
            b.tokens -= 1.0;
            Ok(())
        } else {
            let missing = 1.0 - b.tokens;
            Err(Duration::from_secs_f64(missing / self.per_sec))
        }
    }

    pub fn tracked(&self) -> usize {
        self.buckets.lock().map(|m| m.len()).unwrap_or(0)
    }
}

fn refill(tokens: f64, last: Instant, now: Instant, cap: f64, per_sec: f64) -> f64 {
    let dt = now.saturating_duration_since(last).as_secs_f64();
    (tokens + dt * per_sec).min(cap)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn burst_then_refill() {
        let l = RateLimiter::new(60); // 1 token/s, burst 60
        let t0 = Instant::now();
        for _ in 0..60 {
            l.check_at("a", t0).unwrap();
        }
        let wait = l.check_at("a", t0).unwrap_err();
        assert!(wait > Duration::from_millis(900) && wait <= Duration::from_secs(1), "{wait:?}");
        // Other clients are independent.
        l.check_at("b", t0).unwrap();
        // One second later one token is back.
        l.check_at("a", t0 + Duration::from_secs(1)).unwrap();
        assert!(l.check_at("a", t0 + Duration::from_secs(1)).is_err());
    }

    #[test]
    fn disabled_when_zero() {
        let l = RateLimiter::new(0);
        for _ in 0..10_000 {
            l.check("x").unwrap();
        }
        assert_eq!(l.tracked(), 0);
    }

    #[test]
    fn bucket_map_is_bounded() {
        let l = RateLimiter::new(10);
        let t0 = Instant::now();
        for i in 0..(MAX_BUCKETS + 100) {
            let _ = l.check_at(&format!("ip{i}"), t0);
        }
        assert!(l.tracked() <= MAX_BUCKETS);
    }
}
