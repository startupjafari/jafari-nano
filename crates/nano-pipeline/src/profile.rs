//! Optimization profiles (ТЗ-3 §17) → concrete targets.
//!
//! A profile is a bit budget for the decoder's linear weights, the codec families the
//! allocator may use, the storage of embeddings / `lm_head`, and the Quality Guard
//! thresholds. The numbers are justified by measurements in `docs/platform/nano-pipeline.md`
//! (§«Профили»); they are defaults, not guarantees — the Quality Guard checks every result.

use crate::hw::Hardware;
use crate::spec::Family;
use nano_core::{NanoError, NanoResult};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ProfileKind {
    Lossless,
    MaximumQuality,
    Balanced,
    MaximumPerformance,
    MaximumCompression,
    Auto,
    Custom,
}

impl ProfileKind {
    pub fn parse(s: &str) -> NanoResult<Self> {
        Ok(match s {
            "lossless" => ProfileKind::Lossless,
            "maximum-quality" | "max-quality" => ProfileKind::MaximumQuality,
            "balanced" => ProfileKind::Balanced,
            "maximum-performance" | "max-performance" => ProfileKind::MaximumPerformance,
            "maximum-compression" | "max-compression" => ProfileKind::MaximumCompression,
            "auto" => ProfileKind::Auto,
            "custom" => ProfileKind::Custom,
            other => {
                return Err(NanoError::InvalidInput(format!(
                    "profile {other:?} (lossless, maximum-quality, balanced, maximum-performance, maximum-compression, auto, custom)"
                )));
            }
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            ProfileKind::Lossless => "lossless",
            ProfileKind::MaximumQuality => "maximum-quality",
            ProfileKind::Balanced => "balanced",
            ProfileKind::MaximumPerformance => "maximum-performance",
            ProfileKind::MaximumCompression => "maximum-compression",
            ProfileKind::Auto => "auto",
            ProfileKind::Custom => "custom",
        }
    }
}

/// How embeddings and `lm_head` are stored (they are not part of the bit allocation: in
/// tied models they are both the input table and the output head).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum EmbeddingPolicy {
    Lossless,
    /// Symmetric 8-bit `rtn`, group 64 (32 when 64 does not divide the width): runs as
    /// `q8gN` in the runtime.
    Int8,
    /// Symmetric 4-bit `rtn`, group 32: runs as `q4g32`.
    Int4,
}

/// Quality Guard thresholds (held-out text, against the source model).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Thresholds {
    /// Mean `KL(p_ref ‖ p_test)` in nats per token.
    pub max_kl: f64,
    /// `ppl_test / ppl_ref`.
    pub max_ppl_ratio: f64,
    /// Share of positions whose argmax agrees with the reference.
    pub min_top1: f64,
}

impl Thresholds {
    pub const EXACT: Thresholds = Thresholds { max_kl: 0.0, max_ppl_ratio: 1.0, min_top1: 1.0 };
}

/// What a profile resolves to.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Targets {
    pub profile: ProfileKind,
    /// For `auto`: the profile it chose, and why.
    pub resolved_from: Option<String>,
    /// Budget for the decoder's linear weights in bits per weight of true stored size;
    /// `None` = lossless.
    pub body_bits: Option<f64>,
    pub families: BTreeSet<Family>,
    /// Only encodings the runtime executes natively (`q4gN`/`q8gN`/`qa` kernels, see
    /// `Spec::runtime_native`).
    pub native_only: bool,
    pub embeddings: EmbeddingPolicy,
    pub thresholds: Thresholds,
    /// Repair iterations of the Quality Guard (ТЗ-3 §18).
    pub max_repairs: usize,
}

/// User-chosen targets for `custom`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CustomProfile {
    pub body_bits: f64,
    pub max_kl: f64,
    pub max_ppl_ratio: f64,
    #[serde(default)]
    pub min_top1: f64,
    pub families: BTreeSet<Family>,
    #[serde(default)]
    pub native_only: bool,
    pub embeddings: EmbeddingPolicy,
}

/// Families whose encodings the runtime executes without decoding (`Spec::runtime_native`
/// still decides per tensor and grid): `rtn` and GPTQ grids → `q4gN`/`q8gN`/`qa`, their
/// Hadamard-rotated forms → `qa` + FWHT of the activation.
pub fn native_families() -> BTreeSet<Family> {
    [Family::Rtn, Family::Gptq, Family::HadamardGptq, Family::HadamardRtn].into()
}

fn all_lossy() -> BTreeSet<Family> {
    Family::ALL.into_iter().collect()
}

/// Resolve a profile. `model_bf16_bytes` (size of the weights as bf16) and `hw` drive `auto`.
pub fn resolve(
    kind: ProfileKind,
    custom: Option<&CustomProfile>,
    hw: &Hardware,
    model_bf16_bytes: u64,
) -> NanoResult<Targets> {
    let t = |profile, body_bits, families, native_only, embeddings, thresholds| Targets {
        profile,
        resolved_from: None,
        body_bits,
        families,
        native_only,
        embeddings,
        thresholds,
        max_repairs: 3,
    };
    Ok(match kind {
        ProfileKind::Lossless => Targets {
            max_repairs: 0,
            ..t(kind, None, [Family::Lossless].into(), false, EmbeddingPolicy::Lossless, Thresholds::EXACT)
        },
        ProfileKind::MaximumQuality => t(
            kind,
            Some(6.0),
            all_lossy(),
            false,
            EmbeddingPolicy::Lossless,
            Thresholds { max_kl: 0.02, max_ppl_ratio: 1.02, min_top1: 0.90 },
        ),
        ProfileKind::Balanced => t(
            kind,
            Some(4.25),
            all_lossy(),
            false,
            EmbeddingPolicy::Int8,
            Thresholds { max_kl: 0.10, max_ppl_ratio: 1.10, min_top1: 0.80 },
        ),
        ProfileKind::MaximumPerformance => t(
            kind,
            Some(4.5),
            native_families(),
            true,
            EmbeddingPolicy::Int8,
            Thresholds { max_kl: 0.15, max_ppl_ratio: 1.15, min_top1: 0.80 },
        ),
        ProfileKind::MaximumCompression => t(
            kind,
            Some(3.0),
            all_lossy(),
            false,
            EmbeddingPolicy::Int8,
            Thresholds { max_kl: 0.60, max_ppl_ratio: 1.80, min_top1: 0.55 },
        ),
        ProfileKind::Custom => {
            let c = custom.ok_or_else(|| NanoError::InvalidInput("profile custom needs its targets".into()))?;
            if !(0.5..=32.0).contains(&c.body_bits) || c.families.is_empty() {
                return Err(NanoError::InvalidInput(format!(
                    "custom profile: body_bits {} (0.5..=32) and at least one codec family",
                    c.body_bits
                )));
            }
            t(
                kind,
                Some(c.body_bits),
                c.families.clone(),
                c.native_only,
                c.embeddings,
                Thresholds { max_kl: c.max_kl, max_ppl_ratio: c.max_ppl_ratio, min_top1: c.min_top1 },
            )
        }
        ProfileKind::Auto => {
            // RAM decides, and what matters is the *runtime* representation, not the file:
            // natively executed encodings (`rtn`/GPTQ grids of 2–8 bits, also in a Hadamard
            // basis) stay compressed in RAM; dense-and-sparse and lossless are decoded to
            // bf16 at load (measured, docs/platform/nano-pipeline.md §6,
            // docs/platform/native-rotation.md). The runtime also executes most VQ natively,
            // but `Spec::runtime_native` does not count VQ yet, so it is left out here. The model may take a quarter of the
            // available memory (the rest is KV cache, activations, the user's programs).
            // `maximum-quality` / `balanced` may pick decoded families, so they are sized
            // as bf16; the native profiles by their measured RAM share of bf16 (embeddings
            // int8 included; SmolLM2-135M / Qwen2.5-0.5B): 0.33–0.35 at 4.5 bits,
            // 0.26–0.28 at 3 bits; 3/8 below keeps a margin over the 4.5-bit share.
            let avail = hw.ram_available_bytes.or(hw.ram_total_bytes).unwrap_or(0);
            let quarter = avail / 4;
            let (pick, why) = if model_bf16_bytes <= quarter / 2 {
                (ProfileKind::MaximumQuality, "bf16-sized runtime weights ≤ 1/8 of available RAM")
            } else if model_bf16_bytes <= quarter {
                (ProfileKind::Balanced, "bf16-sized runtime weights ≤ 1/4 of available RAM")
            } else if model_bf16_bytes.saturating_mul(3) / 8 <= quarter {
                (
                    ProfileKind::MaximumPerformance,
                    "natively executed ≈4.5-bit weights (≈ 0.35 of bf16) fit in 1/4 of available RAM",
                )
            } else {
                (
                    ProfileKind::MaximumCompression,
                    "only natively executed ≈3-bit weights fit: 3 bits, native encodings only",
                )
            };
            let mut r = resolve(pick, None, hw, model_bf16_bytes)?;
            if pick == ProfileKind::MaximumCompression {
                // Compression for RAM, not for the file: VQ / dense-and-sparse would be
                // decoded to bf16 and save nothing in memory.
                r.native_only = true;
                r.families = native_families();
            }
            r.profile = ProfileKind::Auto;
            r.resolved_from = Some(format!("{} ({why}; available RAM {} MiB)", pick.name(), avail >> 20));
            r
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hw(avail_mib: u64) -> Hardware {
        Hardware { ram_available_bytes: Some(avail_mib << 20), ..Hardware::default() }
    }

    #[test]
    fn every_profile_resolves_to_concrete_targets() {
        let h = hw(8192);
        for k in [
            ProfileKind::Lossless,
            ProfileKind::MaximumQuality,
            ProfileKind::Balanced,
            ProfileKind::MaximumPerformance,
            ProfileKind::MaximumCompression,
            ProfileKind::Auto,
        ] {
            let t = resolve(k, None, &h, 1 << 30).unwrap();
            assert_eq!(t.profile, k);
            assert!(!t.families.is_empty());
            assert_eq!(ProfileKind::parse(k.name()).unwrap(), k);
            if k == ProfileKind::Lossless {
                assert_eq!(t.body_bits, None);
                assert_eq!(t.families, [Family::Lossless].into());
                assert_eq!(t.thresholds, Thresholds::EXACT);
            } else {
                assert!(t.body_bits.unwrap() >= 2.0);
                assert!(t.thresholds.max_kl > 0.0 && t.thresholds.max_ppl_ratio > 1.0);
            }
        }
        // Budgets and thresholds are ordered from quality to compression.
        let b = |k| resolve(k, None, &h, 1 << 30).unwrap();
        let (q, bal, c) =
            (b(ProfileKind::MaximumQuality), b(ProfileKind::Balanced), b(ProfileKind::MaximumCompression));
        assert!(q.body_bits > bal.body_bits && bal.body_bits > c.body_bits);
        assert!(q.thresholds.max_kl < bal.thresholds.max_kl && bal.thresholds.max_kl < c.thresholds.max_kl);
        let perf = b(ProfileKind::MaximumPerformance);
        assert!(perf.native_only && perf.families == native_families());
        assert!(perf.families.contains(&Family::HadamardGptq) && !perf.families.contains(&Family::Vq));
        assert!(ProfileKind::parse("fast").is_err());
    }

    #[test]
    fn auto_follows_available_memory() {
        let gib = 1u64 << 30;
        let pick = |avail_mib, model| resolve(ProfileKind::Auto, None, &hw(avail_mib), model).unwrap();
        assert_eq!(pick(16 * 1024, gib).body_bits, Some(6.0)); // 1 GiB of 16 GiB → quality
        assert_eq!(pick(6 * 1024, gib).body_bits, Some(4.25)); // balanced
        let tight = pick(2 * 1024, gib); // native ≈4.5 bits: compressed in RAM
        assert!(tight.native_only && tight.resolved_from.unwrap().starts_with("maximum-performance"));
        // 1 GiB of bf16 weights, 1 GiB available: only native ≈3 bits fit in the quarter.
        let tighter = pick(1024, gib);
        assert_eq!(tighter.body_bits, Some(3.0));
        assert!(tighter.native_only && tighter.families == native_families());
        assert!(tighter.resolved_from.unwrap().starts_with("maximum-compression"));
    }

    #[test]
    fn custom_needs_valid_targets() {
        let h = hw(1024);
        assert!(resolve(ProfileKind::Custom, None, &h, 1).is_err());
        let mut c = CustomProfile {
            body_bits: 3.0,
            max_kl: 0.2,
            max_ppl_ratio: 1.3,
            min_top1: 0.0,
            families: [Family::Gptq].into(),
            native_only: false,
            embeddings: EmbeddingPolicy::Int8,
        };
        let t = resolve(ProfileKind::Custom, Some(&c), &h, 1).unwrap();
        assert_eq!((t.body_bits, t.thresholds.max_kl), (Some(3.0), 0.2));
        c.families.clear();
        assert!(resolve(ProfileKind::Custom, Some(&c), &h, 1).is_err());
    }
}
