//! Memory estimation for a model + runtime limits, refined by measured loads.
//!
//! ТЗ §5: estimates are not guaranteed, so the estimator is deliberately conservative
//! and every real load records the measured RSS of the runtime process
//! ([`MeasuredFootprint`]); later estimates for the same model and limits use the
//! measurement instead (`Confidence::Measured`).
//!
//! Calibration (Phase 0 diagnostics, `research/phase0-spike/RESULTS.md`, ctx 4096, f16 KV):
//! anon memory beyond the KV cache was 56 MiB (Qwen3-0.6B), ~113 MiB (Qwen3.5-0.8B,
//! hybrid with recurrent state) and ~147 MiB (Qwen3.5-4B). Online repack kept a second
//! copy of 32–54 % of the weights in anon memory. The constants below cover all
//! measured models with margin; peak cgroup memory was 7–15 % below the estimate.

use nano_core::model::Confidence;
use nano_core::{Footprint, ModelSpec, RuntimeLimits};
use serde::{Deserialize, Serialize};

const MIB: u64 = 1024 * 1024;

/// Tunables of the estimator. Defaults are the Phase 0 calibration.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EstimatorParams {
    /// RSS of the runtime process without a model (binary, libraries, HTTP threads).
    pub runtime_base_bytes: u64,
    /// Compute buffers + recurrent state: fixed part.
    pub compute_base_bytes: u64,
    /// Compute buffers: part proportional to the weights, in percent.
    pub compute_weight_pct: u64,
    /// Extra anon copy of weights when online repack is on, in percent of the weights.
    pub repack_weight_pct: u64,
    /// Safety margin on top of everything, in percent.
    pub margin_pct: u64,
    /// Extra compute per additional parallel slot.
    pub per_slot_bytes: u64,
    /// Margin applied on top of a measured peak.
    pub measured_margin_pct: u64,
    /// Vision projector (`mmproj`, when loaded): image encoder compute buffer, fixed part.
    pub projector_compute_base_bytes: u64,
    /// Vision projector: compute buffer per image token of the largest accepted image
    /// (a square of `vision_max_side_px`; the encoder's attention grows with the image).
    pub projector_bytes_per_image_token: u64,
    /// `[vision] max_side_px`: the largest image the encoder sees.
    pub vision_max_side_px: u32,
}

/// Calibrated on Qwen3.5 0.8B/2B + mmproj-F16, llama.cpp b12859, CPU (docs/platform/vision.md
/// §2): the encoder buffer measured 87–106 MiB for a 512 px square, 174–197 MiB at 768 px and
/// 291–345 MiB at 1024 px; this formula gives 122 / 227 / 372 MiB for the token caps
/// 289 / 625 / 1089.
const PROJECTOR_COMPUTE_BASE_MIB: u64 = 32;
const PROJECTOR_KIB_PER_IMAGE_TOKEN: u64 = 320;

impl EstimatorParams {
    /// Image encoder compute buffer for a projector with `pixels_per_token` (None: 14, the
    /// densest common geometry) at [`EstimatorParams::vision_max_side_px`].
    pub fn projector_compute_bytes(&self, pixels_per_token: Option<u32>) -> u64 {
        let tokens = crate::llama::image_token_cap(self.vision_max_side_px, pixels_per_token.unwrap_or(14));
        self.projector_compute_base_bytes + u64::from(tokens) * self.projector_bytes_per_image_token
    }
}

impl Default for EstimatorParams {
    fn default() -> Self {
        EstimatorParams {
            runtime_base_bytes: 32 * MIB,
            compute_base_bytes: 64 * MIB,
            compute_weight_pct: 6,
            repack_weight_pct: 55,
            margin_pct: 10,
            per_slot_bytes: 8 * MIB,
            measured_margin_pct: 10,
            projector_compute_base_bytes: PROJECTOR_COMPUTE_BASE_MIB * MIB,
            projector_bytes_per_image_token: PROJECTOR_KIB_PER_IMAGE_TOKEN * 1024,
            vision_max_side_px: nano_core::config::VisionConfig::default().max_side_px,
        }
    }
}

/// KV element size relative to f16, as a fraction `num/den`.
fn kv_type_factor(kv_type: Option<&str>) -> (u64, u64) {
    match kv_type.map(str::to_ascii_lowercase).as_deref() {
        None | Some("f16") | Some("bf16") => (1, 1),
        Some("f32") => (2, 1),
        // q8_0: 34 bytes per 32 elements vs 64 bytes at f16.
        Some("q8_0") => (34, 64),
        Some("q5_0") | Some("q5_1") => (24, 64),
        Some("q4_0") | Some("q4_1") | Some("iq4_nl") => (20, 64),
        Some(_) => (1, 1),
    }
}

/// Quantizations whose weights llama.cpp repacks for AVX2/NEON (keeps an extra copy).
fn repackable(quant: Option<&str>) -> bool {
    !matches!(quant.map(str::to_ascii_uppercase).as_deref(), Some("F32") | Some("F16") | Some("BF16"))
}

/// Estimate RAM (and VRAM, when layers are offloaded) for running `spec` with `limits`.
/// `gpu_layers` is the number of layers actually offloaded (0 on CPU).
pub fn estimate(spec: &ModelSpec, limits: &RuntimeLimits, gpu_layers: u32, p: &EstimatorParams) -> Footprint {
    let file = spec.size_bytes.unwrap_or(0);
    let repack = if !limits.no_repack && repackable(spec.quantization.as_deref()) {
        file * p.repack_weight_pct / 100
    } else {
        0
    };
    // A vision projector is loaded as stored (F16/BF16 are not repacked), plus the image
    // encoder's compute buffer (docs/platform/vision.md: measured on Qwen3.5 0.8B/2B).
    let linked = spec.projector.as_ref().filter(|_| spec.vision_ready());
    let projector = linked.map_or(0, |pr| pr.size_bytes);
    let projector_compute = linked.map_or(0, |pr| p.projector_compute_bytes(pr.pixels_per_token));
    let weights = file + repack + projector;
    // Fallback when metadata did not allow computing KV/token: ~1/4096 of the weights per
    // token (Qwen3-0.6B: 92 KiB estimated vs 112 KiB real) — marked as estimate anyway.
    let kv_per_token = spec.kv_bytes_per_token.unwrap_or(file / 4096);
    let (num, den) = kv_type_factor(limits.kv_cache_type.as_deref());
    let kv = kv_per_token.saturating_mul(u64::from(limits.context_tokens)) * num / den;
    let compute = p.compute_base_bytes
        + file * p.compute_weight_pct / 100
        + u64::from(limits.parallel_slots.saturating_sub(1)) * p.per_slot_bytes
        + projector_compute;
    let cache_ram = limits.cache_ram_mb.saturating_mul(MIB);
    let margin = (weights + kv + compute) * p.margin_pct / 100;
    let overhead = p.runtime_base_bytes + cache_ram + margin;

    let vram = match (gpu_layers, spec.n_layers) {
        (0, _) => 0,
        (n, Some(layers)) if layers > 0 => {
            let n = u64::from(n.min(layers));
            let layers = u64::from(layers);
            file * n / layers + kv * n / layers
        }
        // Unknown layer count: assume full offload when any layer is requested.
        (_, _) => file + kv,
    };

    Footprint {
        weights_bytes: weights,
        kv_bytes: kv,
        compute_bytes: compute,
        overhead_bytes: overhead,
        vram_bytes: vram,
        confidence: Some(Confidence::Estimated),
    }
}

/// Measured memory of a real load, stored in the registry per model and limits key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct MeasuredFootprint {
    /// RSS of the runtime process tree right after it became healthy.
    pub rss_after_load_bytes: u64,
    /// Peak RSS (`VmHWM`) observed, normally read just before unloading.
    pub peak_rss_bytes: u64,
    /// Anonymous part of the RSS after load (KV, compute, repacked weights).
    pub anon_after_load_bytes: u64,
    /// Cold/warm load time in milliseconds.
    pub load_ms: u64,
    /// How many loads contributed (peak keeps the maximum).
    pub samples: u32,
}

impl MeasuredFootprint {
    /// Merge a new observation: keep maxima, count samples.
    pub fn merge(self, other: MeasuredFootprint) -> MeasuredFootprint {
        MeasuredFootprint {
            rss_after_load_bytes: self.rss_after_load_bytes.max(other.rss_after_load_bytes),
            peak_rss_bytes: self.peak_rss_bytes.max(other.peak_rss_bytes),
            anon_after_load_bytes: self.anon_after_load_bytes.max(other.anon_after_load_bytes),
            load_ms: if other.load_ms > 0 { other.load_ms } else { self.load_ms },
            samples: self.samples.saturating_add(other.samples.max(1)),
        }
    }
}

/// Key under which measurements are stored: the limits that change memory use.
pub fn limits_key(limits: &RuntimeLimits) -> String {
    format!(
        "ctx{}-np{}-kv{}-repack{}-ngl{}-cram{}",
        limits.context_tokens,
        limits.parallel_slots,
        limits.kv_cache_type.as_deref().unwrap_or("f16"),
        u8::from(!limits.no_repack),
        limits.gpu_layers.unwrap_or(0),
        limits.cache_ram_mb
    )
}

/// Key of measured footprints: [`limits_key`] plus `-mmproj` when the vision projector is
/// loaded (a load with and without it are measured separately).
pub fn footprint_key(spec: &ModelSpec, limits: &RuntimeLimits) -> String {
    let k = limits_key(limits);
    if spec.vision_ready() { format!("{k}-mmproj") } else { k }
}

/// Replace the estimate's total with the measured peak (+ margin) while keeping the
/// component split informative. The prompt cache (`--cache-ram`) grows after load, so it
/// is added on top of the measurement. Returns the estimate unchanged when nothing was
/// measured.
pub fn refine(
    estimate: Footprint,
    measured: Option<&MeasuredFootprint>,
    limits: &RuntimeLimits,
    p: &EstimatorParams,
) -> Footprint {
    let Some(m) = measured else { return estimate };
    let observed = m.peak_rss_bytes.max(m.rss_after_load_bytes);
    if observed == 0 {
        return estimate;
    }
    let target = observed + observed * p.measured_margin_pct / 100 + limits.cache_ram_mb.saturating_mul(MIB);
    let mut f = estimate;
    let core = f.weights_bytes + f.kv_bytes + f.compute_bytes;
    if target >= core {
        f.overhead_bytes = target - core;
    } else {
        // The runtime touched less than estimated (lazy KV pages, mmap): scale KV and compute.
        let rest = target.saturating_sub(f.weights_bytes.min(target));
        let kc = f.kv_bytes + f.compute_bytes;
        if let Some(kv) = (rest * f.kv_bytes).checked_div(kc) {
            f.kv_bytes = kv;
            f.compute_bytes = rest - kv;
        }
        f.weights_bytes = f.weights_bytes.min(target);
        f.overhead_bytes = 0;
    }
    f.confidence = Some(Confidence::Measured);
    f
}

#[cfg(test)]
mod tests {
    use super::*;
    use nano_core::{DevicePreference, ModelFormat, ModelId, ModelSource};

    pub(crate) fn spec(size_mib: u64, kv_per_token: u64) -> ModelSpec {
        ModelSpec {
            id: ModelId::new("m"),
            display_name: "m".into(),
            format: ModelFormat::Gguf,
            source: ModelSource::Local { path: "/x.gguf".into() },
            sha256: None,
            size_bytes: Some(size_mib * MIB),
            architecture: Some("qwen3".into()),
            quantization: Some("Q4_K_M".into()),
            parameters: None,
            context_length: Some(40960),
            n_layers: Some(28),
            kv_bytes_per_token: Some(kv_per_token),
            tier: None,
            capabilities: vec![],
            license: None,
            projector: None,
        }
    }

    pub(crate) fn limits(ctx: u32, no_repack: bool) -> RuntimeLimits {
        RuntimeLimits {
            threads: 2,
            threads_batch: 2,
            context_tokens: ctx,
            parallel_slots: 1,
            cache_ram_mb: 0,
            device: DevicePreference::Cpu,
            gpu_layers: Some(0),
            no_repack,
            kv_cache_type: None,
            ram_limit_bytes: None,
            load_timeout_ms: 60_000,
        }
    }

    pub(crate) fn projector(size_mib: u64, enabled: bool) -> nano_core::ProjectorSpec {
        nano_core::ProjectorSpec {
            file: "mmproj.gguf".into(),
            path: "/mmproj.gguf".into(),
            sha256: String::new(),
            size_bytes: size_mib * MIB,
            name: None,
            projector_type: None,
            image_size: None,
            pixels_per_token: Some(32),
            license: None,
            enabled,
            mtime_ns: 0,
            inode: 0,
            owned: false,
        }
    }

    #[test]
    fn an_enabled_projector_adds_its_weights_and_compute_and_its_own_key() {
        let p = EstimatorParams::default();
        let l = limits(4096, true);
        let base = spec(1222, 24_576);
        let off = ModelSpec { projector: Some(projector(637, false)), ..base.clone() };
        let on = ModelSpec { projector: Some(projector(637, true)), ..base.clone() };
        let (b, f, n) = (estimate(&base, &l, 0, &p), estimate(&off, &l, 0, &p), estimate(&on, &l, 0, &p));
        assert_eq!(b, f, "a switched-off projector costs nothing");
        assert_eq!(n.weights_bytes - b.weights_bytes, 637 * MIB);
        // 768 px, 32 px per token: (24 + 1)² = 625 tokens.
        assert_eq!(n.compute_bytes - b.compute_bytes, 32 * MIB + 625 * 320 * 1024);
        let small = EstimatorParams { vision_max_side_px: 512, ..p };
        assert_eq!(estimate(&on, &l, 0, &small).compute_bytes - b.compute_bytes, 32 * MIB + 289 * 320 * 1024);
        assert_eq!(footprint_key(&off, &l), limits_key(&l));
        assert_eq!(footprint_key(&on, &l), format!("{}-mmproj", limits_key(&l)));
    }

    #[test]
    fn estimate_covers_phase0_measurements() {
        // Phase 0 diag (cgroup peak, ctx 4096, no-repack): Qwen3-0.6B 890.6 MiB,
        // Qwen3.5-0.8B 697.5 MiB, Qwen3.5-4B 2964.1 MiB. With repack: 1095.7 / 894.1 / 4096 (limit hit).
        let p = EstimatorParams::default();
        let cases = [
            (378, 114_688, true, 890.6),
            (508, 12_288, true, 697.5),
            (2614, 32_768, true, 2964.1),
            (378, 114_688, false, 1095.7),
            (508, 12_288, false, 894.1),
        ];
        for (size, kv, nr, measured_mib) in cases {
            let f = estimate(&spec(size, kv), &limits(4096, nr), 0, &p);
            let est_mib = f.ram_bytes() as f64 / MIB as f64;
            assert!(est_mib >= measured_mib, "{size} MiB model: estimate {est_mib:.0} < measured {measured_mib}");
            assert!(est_mib <= measured_mib * 1.35, "{size} MiB model: estimate {est_mib:.0} too loose");
        }
    }

    #[test]
    fn kv_scales_with_context_and_type() {
        let p = EstimatorParams::default();
        let s = spec(378, 114_688);
        let a = estimate(&s, &limits(2048, true), 0, &p);
        let b = estimate(&s, &limits(4096, true), 0, &p);
        assert_eq!(b.kv_bytes, 2 * a.kv_bytes);
        let mut l = limits(4096, true);
        l.kv_cache_type = Some("q8_0".into());
        let q = estimate(&s, &l, 0, &p);
        assert_eq!(q.kv_bytes, b.kv_bytes * 34 / 64);
        l.cache_ram_mb = 128;
        assert_eq!(estimate(&s, &l, 0, &p).overhead_bytes, q.overhead_bytes + 128 * MIB);
    }

    #[test]
    fn gpu_layers_move_memory_to_vram() {
        let p = EstimatorParams::default();
        let s = spec(378, 114_688);
        let cpu = estimate(&s, &limits(2048, true), 0, &p);
        let half = estimate(&s, &limits(2048, true), 14, &p);
        assert_eq!(cpu.vram_bytes, 0);
        assert!(half.vram_bytes > 0);
        assert!(half.ram_bytes() < cpu.ram_bytes());
    }

    #[test]
    fn refine_uses_measurement() {
        let p = EstimatorParams::default();
        let est = estimate(&spec(378, 114_688), &limits(4096, true), 0, &p);
        let m = MeasuredFootprint { rss_after_load_bytes: 600 * MIB, peak_rss_bytes: 700 * MIB, ..Default::default() };
        let l = limits(4096, true);
        let r = refine(est, Some(&m), &l, &p);
        assert_eq!(r.confidence, Some(Confidence::Measured));
        assert_eq!(r.ram_bytes(), 770 * MIB);
        // Larger than the estimate.
        let big = MeasuredFootprint { peak_rss_bytes: 3000 * MIB, ..Default::default() };
        assert_eq!(refine(est, Some(&big), &l, &p).ram_bytes(), 3300 * MIB);
        assert_eq!(refine(est, None, &l, &p), est);
    }

    #[test]
    fn limits_key_is_stable() {
        assert_eq!(limits_key(&limits(2048, true)), "ctx2048-np1-kvf16-repack0-ngl0-cram0");
    }
}
