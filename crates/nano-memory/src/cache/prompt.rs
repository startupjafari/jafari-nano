//! Prompt (KV-prefix) cache: **no storage in this crate.**
//!
//! The KV cache of a prompt prefix lives inside the runtime: llama-server reuses it per
//! slot when `cache_prompt = true`, and `--cache-ram` keeps evicted prefixes in RAM
//! (TD-015, `RuntimeLimits::cache_ram_mb`). Copying KV state into Nano would duplicate
//! hundreds of MiB. What Nano controls is:
//! - the policy: whether a request asks for prefix reuse ([`PromptCachePolicy::cache_prompt`]);
//! - prompt layout: stable parts first (system prompt → memory facts/summary → recent turns →
//!   task) so consecutive requests of a session share the longest prefix;
//! - statistics from the runtime's own report (`GenStats::cached_tokens`), recorded here.

use nano_core::GenStats;
use serde::Serialize;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Debug)]
pub struct PromptCachePolicy {
    enabled: bool,
    requests: AtomicU64,
    requests_with_reuse: AtomicU64,
    prompt_tokens: AtomicU64,
    cached_tokens: AtomicU64,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PromptCacheStats {
    pub enabled: bool,
    /// Generations recorded.
    pub requests: u64,
    /// Generations where the runtime reported at least one reused prompt token.
    pub requests_with_reuse: u64,
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
    /// cached_tokens / prompt_tokens (0 without data).
    pub reuse_ratio: f64,
}

impl PromptCachePolicy {
    pub(crate) fn new(enabled: bool) -> Self {
        PromptCachePolicy {
            enabled,
            requests: AtomicU64::new(0),
            requests_with_reuse: AtomicU64::new(0),
            prompt_tokens: AtomicU64::new(0),
            cached_tokens: AtomicU64::new(0),
        }
    }

    /// Value for `GenRequest::cache_prompt`. Prefix reuse never changes the output for the
    /// same prefix, so it is safe for every class when enabled.
    pub fn cache_prompt(&self) -> bool {
        self.enabled
    }

    /// Record the runtime's report for one generation.
    pub fn record(&self, stats: &GenStats) {
        self.requests.fetch_add(1, Ordering::Relaxed);
        if stats.cached_tokens > 0 {
            self.requests_with_reuse.fetch_add(1, Ordering::Relaxed);
        }
        self.prompt_tokens.fetch_add(u64::from(stats.prompt_tokens), Ordering::Relaxed);
        self.cached_tokens.fetch_add(u64::from(stats.cached_tokens.min(stats.prompt_tokens)), Ordering::Relaxed);
    }

    pub fn stats(&self) -> PromptCacheStats {
        let prompt = self.prompt_tokens.load(Ordering::Relaxed);
        let cached = self.cached_tokens.load(Ordering::Relaxed);
        PromptCacheStats {
            enabled: self.enabled,
            requests: self.requests.load(Ordering::Relaxed),
            requests_with_reuse: self.requests_with_reuse.load(Ordering::Relaxed),
            prompt_tokens: prompt,
            cached_tokens: cached,
            reuse_ratio: if prompt == 0 { 0.0 } else { cached as f64 / prompt as f64 },
        }
    }

    pub(crate) fn reset_stats(&self) {
        for c in [&self.requests, &self.requests_with_reuse, &self.prompt_tokens, &self.cached_tokens] {
            c.store(0, Ordering::Relaxed);
        }
    }
}
