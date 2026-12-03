//! Hardware profiles (device classes A1–D, BENCHMARK_PLAN §2) and resource profiles
//! (user policy: Low Resource / Balanced / Performance / Custom, ТЗ §2.2).
//!
//! The numbers below are *starting values* derived from the Phase 0 spike. They are
//! enforced limits, not hints, and Phase 9 re-validates them on real hardware.

use crate::task::NeuralTier;
use serde::{Deserialize, Serialize};

/// Device class. Detected from the effective (cgroup-aware) limits, overridable in config.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum HardwareProfile {
    /// 1 vCPU / 2 GB.
    A1,
    /// 2 vCPU / 2 GB.
    A,
    /// 4 vCPU / 4 GB.
    B,
    /// 8 GB.
    C,
    /// 16 GB+, GPU optional.
    D,
}

impl HardwareProfile {
    pub const ALL: [HardwareProfile; 5] =
        [HardwareProfile::A1, HardwareProfile::A, HardwareProfile::B, HardwareProfile::C, HardwareProfile::D];

    /// Classify a machine by the RAM and CPU actually available to this process
    /// (cgroup `memory.max`, `cpu.max`, affinity), not by what the host has.
    /// Pass the *effective total* RAM (see `ResourceSnapshot::effective_ram_bytes`).
    pub fn classify(available_ram_bytes: u64, usable_cores: f32) -> Self {
        const GIB: u64 = 1024 * 1024 * 1024;
        // Thresholds sit between the nominal sizes so that "2 GB" boxes that report
        // 1.9 GiB still land in A, not below.
        if available_ram_bytes < (5 * GIB) / 2 {
            if usable_cores < 1.5 { HardwareProfile::A1 } else { HardwareProfile::A }
        } else if available_ram_bytes < 5 * GIB {
            HardwareProfile::B
        } else if available_ram_bytes < 12 * GIB {
            HardwareProfile::C
        } else {
            HardwareProfile::D
        }
    }

    /// Default limits for the device class (Balanced policy).
    pub fn limits(self) -> ProfileLimits {
        match self {
            HardwareProfile::A1 => ProfileLimits {
                ram_budget_mb: 1400,
                max_loaded_models: 1,
                max_parallel_inference: 1,
                max_context_tokens: 2048,
                queue_capacity: 8,
                max_neural_tier: NeuralTier::Small,
                runtime_cache_ram_mb: 0,
            },
            HardwareProfile::A => ProfileLimits {
                ram_budget_mb: 1400,
                max_loaded_models: 1,
                max_parallel_inference: 1,
                max_context_tokens: 2048,
                queue_capacity: 16,
                max_neural_tier: NeuralTier::Small,
                runtime_cache_ram_mb: 0,
            },
            HardwareProfile::B => ProfileLimits {
                ram_budget_mb: 3000,
                max_loaded_models: 1,
                max_parallel_inference: 1,
                max_context_tokens: 4096,
                queue_capacity: 32,
                max_neural_tier: NeuralTier::Standard,
                runtime_cache_ram_mb: 128,
            },
            HardwareProfile::C => ProfileLimits {
                ram_budget_mb: 6000,
                max_loaded_models: 2,
                max_parallel_inference: 2,
                max_context_tokens: 8192,
                queue_capacity: 64,
                max_neural_tier: NeuralTier::Deep,
                runtime_cache_ram_mb: 512,
            },
            HardwareProfile::D => ProfileLimits {
                ram_budget_mb: 12000,
                max_loaded_models: 3,
                max_parallel_inference: 4,
                max_context_tokens: 16384,
                queue_capacity: 128,
                max_neural_tier: NeuralTier::Deep,
                runtime_cache_ram_mb: 2048,
            },
        }
    }
}

/// User policy on top of the device class.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResourceProfile {
    /// Smallest footprint: 70 % of the RAM budget, half the context, no parallelism.
    LowResource,
    /// Device-class defaults.
    #[default]
    Balanced,
    /// More context and parallel slots where the device class allows it. Still bounded by
    /// the RAM budget; the Resource Manager rejects plans that do not fit.
    Performance,
    /// Values come from `[resources.custom]` in the config file.
    Custom,
}

/// Enforced limits for the engine as a whole (including child inference processes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProfileLimits {
    /// Total RAM the engine may use, including runtimes. Not a guarantee that any model fits.
    pub ram_budget_mb: u64,
    pub max_loaded_models: u32,
    pub max_parallel_inference: u32,
    pub max_context_tokens: u32,
    /// Bounded request queue; requests beyond it are rejected with `resource_exhausted`.
    pub queue_capacity: u32,
    pub max_neural_tier: NeuralTier,
    /// Prompt cache RAM given to the runtime (llama-server `--cache-ram`, TD-015).
    pub runtime_cache_ram_mb: u64,
}

impl ProfileLimits {
    /// Apply a resource policy to device-class defaults. `Custom` returns `custom`
    /// unchanged (validated by the config layer).
    pub fn with_policy(self, policy: ResourceProfile, custom: Option<ProfileLimits>) -> ProfileLimits {
        match policy {
            ResourceProfile::Balanced => self,
            ResourceProfile::LowResource => ProfileLimits {
                ram_budget_mb: self.ram_budget_mb * 7 / 10,
                max_loaded_models: 1,
                max_parallel_inference: 1,
                max_context_tokens: (self.max_context_tokens / 2).max(1024),
                queue_capacity: (self.queue_capacity / 2).max(4),
                max_neural_tier: self.max_neural_tier.min(NeuralTier::Standard),
                runtime_cache_ram_mb: 0,
            },
            ResourceProfile::Performance => ProfileLimits {
                max_parallel_inference: if self.max_loaded_models > 1 {
                    self.max_parallel_inference + 1
                } else {
                    self.max_parallel_inference
                },
                max_context_tokens: self.max_context_tokens.saturating_mul(2).min(32768),
                ..self
            },
            ResourceProfile::Custom => custom.unwrap_or(self),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const GIB: u64 = 1024 * 1024 * 1024;

    #[test]
    fn classify_matches_target_table() {
        assert_eq!(HardwareProfile::classify(2 * GIB, 1.0), HardwareProfile::A1);
        assert_eq!(HardwareProfile::classify(2 * GIB, 2.0), HardwareProfile::A);
        assert_eq!(HardwareProfile::classify(GIB * 19 / 10, 2.0), HardwareProfile::A);
        assert_eq!(HardwareProfile::classify(4 * GIB, 4.0), HardwareProfile::B);
        assert_eq!(HardwareProfile::classify(8 * GIB, 8.0), HardwareProfile::C);
        assert_eq!(HardwareProfile::classify(16 * GIB, 8.0), HardwareProfile::D);
    }

    #[test]
    fn profile_a_budget_is_1_4_gb() {
        assert_eq!(HardwareProfile::A.limits().ram_budget_mb, 1400);
    }

    #[test]
    fn low_resource_never_exceeds_balanced() {
        for hw in HardwareProfile::ALL {
            let b = hw.limits();
            let l = b.with_policy(ResourceProfile::LowResource, None);
            assert!(l.ram_budget_mb <= b.ram_budget_mb);
            assert!(l.max_context_tokens <= b.max_context_tokens.max(1024));
            assert!(l.max_parallel_inference <= b.max_parallel_inference);
            assert!(l.max_neural_tier <= b.max_neural_tier);
        }
    }

    #[test]
    fn performance_keeps_ram_budget() {
        for hw in HardwareProfile::ALL {
            let b = hw.limits();
            assert_eq!(b.with_policy(ResourceProfile::Performance, None).ram_budget_mb, b.ram_budget_mb);
        }
    }
}
