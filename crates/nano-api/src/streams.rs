//! Caps on long-lived event streams (SSE of jobs and downloads).
//!
//! An event stream lives for minutes or hours. Holding a request slot of
//! `api.max_concurrent_requests` for that long would starve ordinary requests, so streams
//! do not take one (security-review A-05). Instead they are counted here: at most
//! `api.max_event_streams` open at once, and at most `api.max_event_streams_per_client` per
//! client (API key id, or remote IP without a key). Beyond either cap the stream is refused
//! with `503 resource_exhausted` and `Retry-After`; clients fall back to polling.

use crate::error::ApiError;
use nano_core::NanoError;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Seconds a refused client is told to wait.
pub const RETRY_AFTER_SECS: u64 = 5;

/// Identity a stream is counted against: `key:<id>` or `ip:<addr>` (the rate limiter's).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ClientKey(pub String);

#[derive(Debug, Default)]
struct Counts {
    total: usize,
    per_client: HashMap<String, usize>,
}

#[derive(Debug)]
pub struct EventStreams {
    max_total: usize,
    max_per_client: usize,
    counts: Mutex<Counts>,
}

/// One open stream; dropping it (the client went away, the stream ended, shutdown)
/// frees the place.
#[derive(Debug)]
pub struct StreamPermit {
    owner: Arc<EventStreams>,
    client: String,
}

impl Drop for StreamPermit {
    fn drop(&mut self) {
        let mut c = self.owner.counts.lock().unwrap_or_else(|e| e.into_inner());
        c.total = c.total.saturating_sub(1);
        if let Some(n) = c.per_client.get_mut(&self.client) {
            *n = n.saturating_sub(1);
            if *n == 0 {
                c.per_client.remove(&self.client);
            }
        }
    }
}

impl EventStreams {
    pub fn new(max_total: usize, max_per_client: usize) -> Arc<Self> {
        Arc::new(EventStreams {
            max_total: max_total.max(1),
            max_per_client: max_per_client.max(1),
            counts: Mutex::new(Counts::default()),
        })
    }

    /// Take a place for `client`, or the 503 to answer with.
    pub fn acquire(self: &Arc<Self>, client: &str) -> Result<StreamPermit, ApiError> {
        let mut c = self.counts.lock().unwrap_or_else(|e| e.into_inner());
        let mine = c.per_client.get(client).copied().unwrap_or(0);
        let refused = if c.total >= self.max_total {
            Some(format!("{} event streams are open (api.max_event_streams)", c.total))
        } else if mine >= self.max_per_client {
            Some(format!("this client has {mine} event streams open (api.max_event_streams_per_client)"))
        } else {
            None
        };
        if let Some(m) = refused {
            return Err(ApiError::new(NanoError::ResourceExhausted(m)).with_retry_after(RETRY_AFTER_SECS));
        }
        c.total += 1;
        *c.per_client.entry(client.to_string()).or_insert(0) += 1;
        Ok(StreamPermit { owner: self.clone(), client: client.to_string() })
    }

    /// Streams open now.
    pub fn open(&self) -> usize {
        self.counts.lock().map(|c| c.total).unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn caps_per_client_and_total() {
        let s = EventStreams::new(3, 2);
        let a1 = s.acquire("key:a").unwrap();
        let _a2 = s.acquire("key:a").unwrap();
        let e = s.acquire("key:a").unwrap_err();
        assert_eq!(e.status().as_u16(), 503);
        let _b1 = s.acquire("key:b").unwrap();
        assert!(s.acquire("key:c").is_err(), "global cap");
        assert_eq!(s.open(), 3);
        drop(a1);
        assert_eq!(s.open(), 2);
        let _c = s.acquire("key:c").unwrap();
    }
}
