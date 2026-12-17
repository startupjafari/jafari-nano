//! Global throughput cap shared by every running download, adjustable at runtime.
//!
//! A token bucket that may go into debt: a worker takes the bytes it just received and,
//! if the bucket is negative, sleeps until the debt is repaid. With several workers the
//! debts add up, so the sum of their throughput converges to the rate. Changing the rate
//! forgives the debt and wakes every sleeper, so lowering a limit from "1 B/s" to
//! "unlimited" takes effect at once rather than after a sleep computed for the old rate.

use std::sync::Mutex;
use std::time::{Duration, Instant};
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;

/// The bucket never stores more than this much time of traffic (burst after idling).
const BURST: Duration = Duration::from_millis(100);

#[derive(Debug)]
struct Bucket {
    rate: Option<u64>,
    tokens: f64,
    last: Instant,
}

#[derive(Debug)]
pub(crate) struct RateLimiter {
    bucket: Mutex<Bucket>,
    changed: Notify,
}

impl RateLimiter {
    pub(crate) fn new(rate: Option<u64>) -> Self {
        RateLimiter { bucket: Mutex::new(Bucket { rate, tokens: 0.0, last: Instant::now() }), changed: Notify::new() }
    }

    pub(crate) fn rate(&self) -> Option<u64> {
        self.lock().rate
    }

    pub(crate) fn set_rate(&self, rate: Option<u64>) {
        {
            let mut b = self.lock();
            b.rate = rate;
            b.tokens = 0.0;
            b.last = Instant::now();
        }
        self.changed.notify_waiters();
    }

    /// Largest piece accounted at once: ~50 ms of traffic at the current rate (1–64 KiB),
    /// so a big network chunk does not turn into one long sleep. Unlimited: no slicing.
    pub(crate) fn slice_len(&self) -> usize {
        match self.lock().rate {
            None => usize::MAX,
            Some(r) => usize::try_from(r / 20).unwrap_or(usize::MAX).clamp(1024, 64 * 1024),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Bucket> {
        // A panic while holding this lock cannot leave the bucket inconsistent.
        self.bucket.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Account for `n` bytes; returns `false` if `cancel` fired while waiting.
    pub(crate) async fn acquire(&self, n: usize, cancel: &CancellationToken) -> bool {
        let changed = self.changed.notified();
        tokio::pin!(changed);
        // Register before reading the bucket so a concurrent `set_rate` is not missed.
        changed.as_mut().enable();
        let wait = {
            let mut b = self.lock();
            let Some(rate) = b.rate else { return true };
            let rate = rate.max(1) as f64;
            let now = Instant::now();
            let cap = (rate * BURST.as_secs_f64()).max(1.0);
            b.tokens = (b.tokens + now.duration_since(b.last).as_secs_f64() * rate).min(cap);
            b.last = now;
            b.tokens -= n as f64;
            if b.tokens >= 0.0 {
                return true;
            }
            Duration::from_secs_f64((-b.tokens / rate).min(3600.0))
        };
        tokio::select! {
            () = tokio::time::sleep(wait) => true,
            () = &mut changed => true,
            () = cancel.cancelled() => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn caps_throughput() {
        let l = RateLimiter::new(Some(200_000));
        let c = CancellationToken::new();
        let t = Instant::now();
        for _ in 0..20 {
            assert!(l.acquire(10_000, &c).await);
        }
        // 200 kB at 200 kB/s ≈ 1 s (minus nothing: the bucket starts empty).
        let s = t.elapsed().as_secs_f64();
        assert!((0.85..1.6).contains(&s), "{s}");
    }

    #[tokio::test]
    async fn rate_change_wakes_sleepers() {
        let l = std::sync::Arc::new(RateLimiter::new(Some(1)));
        let c = CancellationToken::new();
        let l2 = l.clone();
        let h = tokio::spawn(async move { l2.acquire(1_000_000, &c).await });
        tokio::time::sleep(Duration::from_millis(50)).await;
        let t = Instant::now();
        l.set_rate(None);
        assert!(h.await.unwrap());
        assert!(t.elapsed() < Duration::from_secs(1));
        assert_eq!(l.rate(), None);
    }

    #[tokio::test]
    async fn cancel_interrupts_wait() {
        let l = RateLimiter::new(Some(1));
        let c = CancellationToken::new();
        c.cancel();
        assert!(!l.acquire(1_000, &c).await);
    }
}
