//! Per-request resource budget (ARCHITECTURE §2.5, §6.6).
//!
//! Every request carries a `Budget`. It is derived from the mode and the effective
//! profile limits, then optionally *narrowed* by the client. A client can never widen
//! a budget beyond the profile caps.

use crate::profile::ProfileLimits;
use crate::task::{Mode, NeuralTier};
use serde::{Deserialize, Serialize};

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

/// Client-supplied narrowing of a budget. `None` keeps the mode default.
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
    pub fn for_mode(mode: Mode, limits: &ProfileLimits) -> Budget {
        let b = match mode {
            Mode::Fast => Budget {
                mode,
                max_latency_ms: 10_000,
                max_output_tokens: 256,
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
                max_latency_ms: 60_000,
                max_output_tokens: 512,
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
                max_latency_ms: 180_000,
                max_output_tokens: 1024,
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
        Budget {
            max_context_tokens: b.max_context_tokens.min(limits.max_context_tokens),
            max_tier: b.max_tier.min(limits.max_neural_tier),
            ..b
        }
    }

    /// Narrow the budget with client overrides. Values above the current budget are
    /// ignored (clamped), so a client cannot escape the profile caps.
    pub fn narrowed(mut self, o: &BudgetOverrides) -> Budget {
        if let Some(v) = o.max_latency_ms {
            self.max_latency_ms = self.max_latency_ms.min(v.max(1));
        }
        if let Some(v) = o.max_output_tokens {
            self.max_output_tokens = self.max_output_tokens.min(v.max(1));
        }
        if let Some(v) = o.max_context_tokens {
            self.max_context_tokens = self.max_context_tokens.min(v.max(1));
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::HardwareProfile;

    #[test]
    fn modes_are_monotonic() {
        let l = HardwareProfile::D.limits();
        let f = Budget::for_mode(Mode::Fast, &l);
        let s = Budget::for_mode(Mode::Standard, &l);
        let d = Budget::for_mode(Mode::Deep, &l);
        assert!(f.max_latency_ms < s.max_latency_ms && s.max_latency_ms < d.max_latency_ms);
        assert!(f.max_escalations < s.max_escalations && s.max_escalations < d.max_escalations);
        assert!(f.max_tier < s.max_tier && s.max_tier < d.max_tier);
        assert!(f.retrieval_k < s.retrieval_k && s.retrieval_k < d.retrieval_k);
    }

    #[test]
    fn profile_caps_apply() {
        let a = HardwareProfile::A.limits();
        let d = Budget::for_mode(Mode::Deep, &a);
        assert_eq!(d.max_context_tokens, 2048);
        assert_eq!(d.max_tier, NeuralTier::Small);
    }

    #[test]
    fn overrides_only_narrow() {
        let l = HardwareProfile::B.limits();
        let b = Budget::for_mode(Mode::Standard, &l);
        let wider = b.clone().narrowed(&BudgetOverrides {
            max_output_tokens: Some(100_000),
            max_latency_ms: Some(u64::MAX),
            allow_remote: Some(true),
            ..Default::default()
        });
        assert_eq!(wider.max_output_tokens, b.max_output_tokens);
        assert_eq!(wider.max_latency_ms, b.max_latency_ms);
        assert!(!wider.allow_remote);
        let narrower = b.narrowed(&BudgetOverrides { max_output_tokens: Some(16), ..Default::default() });
        assert_eq!(narrower.max_output_tokens, 16);
    }
}
