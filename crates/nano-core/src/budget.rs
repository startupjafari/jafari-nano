//! Per-request resource budget (ARCHITECTURE §2.5, §6.6).
//!
//! Every request carries a `Budget`. It is derived from the mode and the effective
//! profile limits, then adjusted by client overrides ([`Budget::narrowed`]):
//! - latency, context, `allow_neural` and `allow_remote` can only be narrowed;
//! - `max_output_tokens` can be lowered, or raised up to the mode's ceiling
//!   ([`Budget::output_ceiling`]); a raise stretches the latency budget by the same factor
//!   (bounded by [`MAX_LATENCY_MS`]) so the longer answer can finish on CPU;
//! - the output never exceeds half of the context window (the other half holds the prompt
//!   and the conversation), so a client can never escape the profile caps.

use crate::profile::ProfileLimits;
use crate::task::{Mode, NeuralTier};
use serde::{Deserialize, Serialize};

/// Upper bound of a latency budget stretched by a raised output budget: the default
/// `api.request_timeout_secs` and `inference.request_timeout_secs` (300 s). A longer
/// deadline would be cut there anyway.
pub const MAX_LATENCY_MS: u64 = 300_000;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Budget {
    pub mode: Mode,
    /// Wall-clock deadline for the whole request, including escalations.
    pub max_latency_ms: u64,
    pub max_output_tokens: u32,
    pub max_context_tokens: u32,
    /// Re-plans on validation failure: Fast 0, Standard 1, Deep 2.
    pub max_escalations: u8,
    pub max_tier: NeuralTier,
    pub retrieval_k: u32,
    pub rerank: bool,
    /// Model "thinking"/reasoning output. Off outside Deep.
    pub thinking: bool,
    pub thinking_budget_tokens: u32,
    /// Self-consistency samples for program-aided math (1 = off).
    pub self_consistency: u8,
    /// False forces non-neural routes only (e.g. a deterministic-only API call).
    pub allow_neural: bool,
    /// Remote providers are used only when both config and request allow them.
    pub allow_remote: bool,
}

/// Client-supplied adjustments of a budget. `None` keeps the mode default. Only
/// `max_output_tokens` may go above the default (up to [`Budget::output_ceiling`]).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BudgetOverrides {
    pub max_latency_ms: Option<u64>,
    pub max_output_tokens: Option<u32>,
    pub max_context_tokens: Option<u32>,
    pub allow_neural: Option<bool>,
    pub allow_remote: Option<bool>,
}

impl Budget {
    /// Mode defaults (ARCHITECTURE §6.6 table) capped by the profile.
    ///
    /// Output and latency are sized so that a full-length answer fits both on the 2-core
    /// CPU reference box (decode ≈ 33 tok/s on 0.8B, ≈ 14 on 2B, ≈ 7 on 4B):
    /// - Fast: 512 tokens / 30 s (0.8B: ~16 s);
    /// - Standard: 1024 tokens / 120 s (2B: ~73 s);
    /// - Deep: 1536 tokens + 1024 thinking / 300 s (4B: ~220 s without thinking).
    pub fn for_mode(mode: Mode, limits: &ProfileLimits) -> Budget {
        let b = match mode {
            Mode::Fast => Budget {
                mode,
                max_latency_ms: 30_000,
                max_output_tokens: 512,
                max_context_tokens: 2048,
                max_escalations: 0,
                max_tier: NeuralTier::Small,
                retrieval_k: 3,
                rerank: false,
                thinking: false,
                thinking_budget_tokens: 0,
                self_consistency: 1,
                allow_neural: true,
                allow_remote: false,
            },
            Mode::Standard => Budget {
                mode,
                max_latency_ms: 120_000,
                max_output_tokens: 1024,
                max_context_tokens: 4096,
                max_escalations: 1,
                max_tier: NeuralTier::Standard,
                retrieval_k: 5,
                rerank: false,
                thinking: false,
                thinking_budget_tokens: 0,
                self_consistency: 1,
                allow_neural: true,
                allow_remote: false,
            },
            Mode::Deep => Budget {
                mode,
                max_latency_ms: 300_000,
                max_output_tokens: 1536,
                max_context_tokens: 8192,
                max_escalations: 2,
                max_tier: NeuralTier::Deep,
                retrieval_k: 8,
                rerank: true,
                thinking: true,
                thinking_budget_tokens: 1024,
                self_consistency: 3,
                allow_neural: true,
                allow_remote: false,
            },
        };
        let max_context_tokens = b.max_context_tokens.min(limits.max_context_tokens);
        Budget {
            max_context_tokens,
            max_output_tokens: b.max_output_tokens.min(output_cap(max_context_tokens)),
            max_tier: b.max_tier.min(limits.max_neural_tier),
            ..b
        }
    }

    /// The largest output budget a client may ask for in this mode: Fast 1024, Standard
    /// 2048, Deep 4096 tokens, and never more than half of the context window.
    pub fn output_ceiling(&self) -> u32 {
        let mode_ceiling = match self.mode {
            Mode::Fast => 1024,
            Mode::Standard => 2048,
            Mode::Deep => 4096,
        };
        mode_ceiling.min(output_cap(self.max_context_tokens))
    }

    /// Apply client overrides (see the module docs). Latency, context, `allow_neural` and
    /// `allow_remote` only narrow; `max_output_tokens` is clamped to
    /// `1..=`[`Budget::output_ceiling`], and a raise above the mode default stretches the
    /// latency budget proportionally (at most [`MAX_LATENCY_MS`]) before the client's own
    /// latency override narrows it.
    pub fn narrowed(mut self, o: &BudgetOverrides) -> Budget {
        if let Some(v) = o.max_context_tokens {
            self.max_context_tokens = self.max_context_tokens.min(v.max(1));
        }
        let default_output = self.max_output_tokens.min(output_cap(self.max_context_tokens));
        self.max_output_tokens = match o.max_output_tokens {
            Some(v) => v.clamp(1, self.output_ceiling().max(1)),
            None => default_output,
        };
        if self.max_output_tokens > default_output && default_output > 0 {
            let stretched =
                u128::from(self.max_latency_ms) * u128::from(self.max_output_tokens) / u128::from(default_output);
            let stretched = u64::try_from(stretched).unwrap_or(u64::MAX);
            self.max_latency_ms = stretched.min(MAX_LATENCY_MS.max(self.max_latency_ms));
        }
        if let Some(v) = o.max_latency_ms {
            self.max_latency_ms = self.max_latency_ms.min(v.max(1));
        }
        if let Some(false) = o.allow_neural {
            self.allow_neural = false;
        }
        if let Some(v) = o.allow_remote {
            // Remote stays off unless the server-side budget already allows it.
            self.allow_remote = self.allow_remote && v;
        }
        self
    }
}

/// Output tokens a context window of `context` tokens leaves room for: half of it (the
/// engine gives the other half to the prompt and the conversation history).
fn output_cap(context: u32) -> u32 {
    (context / 2).max(1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::{HardwareProfile, ResourceProfile};

    #[test]
    fn modes_are_monotonic() {
        let l = HardwareProfile::D.limits();
        let f = Budget::for_mode(Mode::Fast, &l);
        let s = Budget::for_mode(Mode::Standard, &l);
        let d = Budget::for_mode(Mode::Deep, &l);
        assert!(f.max_latency_ms < s.max_latency_ms && s.max_latency_ms < d.max_latency_ms);
        assert!(f.max_output_tokens < s.max_output_tokens && s.max_output_tokens < d.max_output_tokens);
        assert!(f.output_ceiling() < s.output_ceiling() && s.output_ceiling() < d.output_ceiling());
        assert!(f.max_escalations < s.max_escalations && s.max_escalations < d.max_escalations);
        assert!(f.max_tier < s.max_tier && s.max_tier < d.max_tier);
        assert!(f.retrieval_k < s.retrieval_k && s.retrieval_k < d.retrieval_k);
    }

    #[test]
    fn defaults_fit_a_long_answer_on_cpu() {
        // Decode speed on the 2-core reference box per mode's tier (tokens/s).
        let l = HardwareProfile::D.limits();
        for (mode, tps, tokens, latency_s) in
            [(Mode::Fast, 33, 512, 30), (Mode::Standard, 14, 1024, 120), (Mode::Deep, 7, 1536, 300)]
        {
            let b = Budget::for_mode(mode, &l);
            assert_eq!((b.max_output_tokens, b.max_latency_ms), (tokens, latency_s * 1000), "{mode:?}");
            assert!(u64::from(b.max_output_tokens) / tps < b.max_latency_ms / 1000, "{mode:?}");
        }
        let deep = Budget::for_mode(Mode::Deep, &l);
        assert!(deep.thinking && deep.thinking_budget_tokens == 1024);
    }

    #[test]
    fn profile_caps_apply() {
        let a = HardwareProfile::A.limits();
        let d = Budget::for_mode(Mode::Deep, &a);
        assert_eq!(d.max_context_tokens, 2048);
        assert_eq!(d.max_tier, NeuralTier::Small);
        // Output never exceeds half of the (profile-capped) context window.
        assert_eq!(d.max_output_tokens, 1024);
        assert_eq!(d.output_ceiling(), 1024);
        let s = Budget::for_mode(Mode::Standard, &a);
        assert_eq!((s.max_context_tokens, s.max_output_tokens), (2048, 1024));
        let low = HardwareProfile::A.limits().with_policy(ResourceProfile::LowResource, None);
        assert_eq!(Budget::for_mode(Mode::Standard, &low).max_output_tokens, 512);
    }

    #[test]
    fn output_can_be_raised_up_to_the_mode_ceiling() {
        let l = HardwareProfile::D.limits();
        for (mode, ceiling) in [(Mode::Fast, 1024), (Mode::Standard, 2048), (Mode::Deep, 4096)] {
            let b = Budget::for_mode(mode, &l);
            assert_eq!(b.output_ceiling(), ceiling, "{mode:?}");
            let raised =
                b.clone().narrowed(&BudgetOverrides { max_output_tokens: Some(100_000), ..Default::default() });
            assert_eq!(raised.max_output_tokens, ceiling, "{mode:?}");
            // The context and the tier stay at the profile caps.
            assert_eq!(raised.max_context_tokens, b.max_context_tokens);
            assert_eq!(raised.max_tier, b.max_tier);
        }
        // The ceiling follows the context window: Profile B caps Deep's context at 4096.
        let b = Budget::for_mode(Mode::Deep, &HardwareProfile::B.limits());
        let raised = b.narrowed(&BudgetOverrides { max_output_tokens: Some(4096), ..Default::default() });
        assert_eq!(raised.max_output_tokens, 2048);
    }

    #[test]
    fn a_raise_stretches_the_latency_budget() {
        let l = HardwareProfile::D.limits();
        let fast = Budget::for_mode(Mode::Fast, &l);
        let raised = fast.clone().narrowed(&BudgetOverrides { max_output_tokens: Some(1024), ..Default::default() });
        assert_eq!(raised.max_latency_ms, 60_000, "2× the tokens → 2× the time");
        let std = Budget::for_mode(Mode::Standard, &l);
        let raised = std.narrowed(&BudgetOverrides { max_output_tokens: Some(2048), ..Default::default() });
        assert_eq!(raised.max_latency_ms, 240_000);
        // Bounded by the request timeouts.
        let deep = Budget::for_mode(Mode::Deep, &l);
        let raised = deep.narrowed(&BudgetOverrides { max_output_tokens: Some(4096), ..Default::default() });
        assert_eq!(raised.max_latency_ms, MAX_LATENCY_MS);
        // An explicit latency override still narrows the stretched budget, never widens it.
        let both = fast.clone().narrowed(&BudgetOverrides {
            max_output_tokens: Some(1024),
            max_latency_ms: Some(45_000),
            ..Default::default()
        });
        assert_eq!((both.max_output_tokens, both.max_latency_ms), (1024, 45_000));
        let wider = fast.narrowed(&BudgetOverrides {
            max_output_tokens: Some(1024),
            max_latency_ms: Some(u64::MAX),
            ..Default::default()
        });
        assert_eq!(wider.max_latency_ms, 60_000);
    }

    #[test]
    fn other_overrides_only_narrow() {
        let l = HardwareProfile::B.limits();
        let b = Budget::for_mode(Mode::Standard, &l);
        let wider = b.clone().narrowed(&BudgetOverrides {
            max_latency_ms: Some(u64::MAX),
            max_context_tokens: Some(u32::MAX),
            allow_remote: Some(true),
            allow_neural: Some(true),
            ..Default::default()
        });
        assert_eq!(wider, b, "nothing above the mode/profile caps");
        let narrower = b.clone().narrowed(&BudgetOverrides {
            max_output_tokens: Some(16),
            max_latency_ms: Some(1_000),
            allow_neural: Some(false),
            ..Default::default()
        });
        assert_eq!(narrower.max_output_tokens, 16);
        assert_eq!(narrower.max_latency_ms, 1_000, "lowering the output does not touch the latency otherwise");
        assert!(!narrower.allow_neural);
        // A smaller context window shrinks the default output with it.
        let small_ctx = b.narrowed(&BudgetOverrides { max_context_tokens: Some(512), ..Default::default() });
        assert_eq!((small_ctx.max_context_tokens, small_ctx.max_output_tokens), (512, 256));
        assert_eq!(small_ctx.max_latency_ms, 120_000);
    }
}
