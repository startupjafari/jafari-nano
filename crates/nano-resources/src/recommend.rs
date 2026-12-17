//! Recommendation engine (ТЗ-3 §16): hardware facts + model requirements → a plain
//! struct of suggested values. Pure functions, no I/O: the UI/CLI/API show the values and
//! let the user override any of them; nothing here is applied automatically.
//!
//! ## Model
//! - **Memory budget** = min(effective RAM − OS reserve, currently available RAM); the
//!   *usable* budget keeps a safety margin (default 10 %). Effective RAM already respects
//!   the cgroup limit (TD-031).
//! - **Footprint** = weights + KV cache (`kv_bytes_per_token × context × parallel`) +
//!   runtime buffers (default 256 MiB + 2 % of the weights: compute graph, scratch,
//!   tokenizer). The buffer formula is a heuristic, not a measurement; override it.
//! - **Fit**: everything fits in the usable budget → `in_ram`. Otherwise weights are
//!   memory-mapped and partly re-read from disk every token (`offload`), *if* the KV cache
//!   and buffers still fit and the estimated speed stays above a floor (default 0.1 tok/s);
//!   else `cannot_run`. For a **dense** model larger than the page cache every token scans
//!   all weights in the same order, which defeats an LRU cache, so the estimate assumes no
//!   cache hits. For **MoE** only the active experts are read and the cached share is
//!   assumed proportional to the cache size.
//! - **Decode speed** is an *estimated upper bound*: bytes read per token ÷ bandwidth
//!   (memory bandwidth in RAM, storage read speed when offloaded). Real speed is lower
//!   (compute, synchronisation, cache misses on KV). Bandwidth comes from the
//!   [`crate::BandwidthMeasurement`] when measured; without it no speed is estimated.
//! - **Threads**: physical cores of the affinity set within the CPU quota (TD-014/TD-039).
//!   One core is left to the system only when ≥ 3 physical cores are usable *and* the host
//!   already has ≥ 1 core of foreign load: a preempted ggml worker stalls the whole
//!   barrier, which is what TD-014 measured. On 1–2 core machines nothing is left free:
//!   TD-014 measured fewer threads to be slower there. TD-039 autotune overrides this.

use crate::cpu_details::{IsaSummary, VectorClass};
use crate::storage::StorageKind;
use nano_core::ReasonParams;
use serde::{Deserialize, Serialize};

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;

/// Where a rate came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RateSource {
    Measured,
    /// A typical value for the device class, not a measurement.
    Assumed,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Rate {
    pub bytes_per_s: f64,
    pub source: RateSource,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StorageFacts {
    pub kind: StorageKind,
    /// Measured read speed if a read test ran on this volume; else the kind's assumption.
    pub read: Rate,
}

/// The hardware inputs of the engine (a small, explicit subset of the
/// [`crate::HardwareReport`], so callers and tests can build it directly).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HardwareFacts {
    /// RAM the process may use in total: min(host, cgroup limit). 0 = unknown.
    pub ram_total_bytes: u64,
    /// Currently available RAM. 0 = unknown.
    pub ram_available_bytes: u64,
    /// Physical cores inside the affinity set.
    pub physical_cores: u32,
    /// min(affinity, cgroup quota) in cores.
    pub usable_cores: f32,
    pub load_avg_1m: Option<f32>,
    pub isa: IsaSummary,
    /// Memory read bandwidth (decode-relevant), if measured.
    pub memory_bandwidth: Option<Rate>,
    /// The volume holding the model files, if known.
    pub storage: Option<StorageFacts>,
}

/// What the model needs. `weight_bytes` is for the format the user intends to run.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ModelRequirements {
    /// Total parameters.
    pub params: u64,
    /// Parameters used per token (MoE). `None` = dense.
    pub active_params: Option<u64>,
    /// Bytes of all weight tensors in the chosen format (incl. scales and other format
    /// overhead).
    pub weight_bytes: u64,
    /// KV cache bytes per token over all layers (K and V) at the KV precision to run;
    /// see [`kv_bytes_per_token`].
    pub kv_bytes_per_token: u64,
    pub max_context: u32,
}

impl ModelRequirements {
    /// Dense model; `weight_bytes` from parameters × bits.
    pub fn dense(params: u64, bits_per_weight: f64, kv_bytes_per_token: u64, max_context: u32) -> Self {
        ModelRequirements {
            params,
            active_params: None,
            weight_bytes: weight_bytes(params, bits_per_weight),
            kv_bytes_per_token,
            max_context,
        }
    }

    /// Mixture of experts with `active_params` used per token.
    pub fn moe(
        params: u64,
        active_params: u64,
        bits_per_weight: f64,
        kv_bytes_per_token: u64,
        max_context: u32,
    ) -> Self {
        ModelRequirements {
            active_params: Some(active_params),
            ..Self::dense(params, bits_per_weight, kv_bytes_per_token, max_context)
        }
    }

    /// Effective bits per weight of `weight_bytes`.
    pub fn bits_per_weight(&self) -> f64 {
        if self.params == 0 { 0.0 } else { self.weight_bytes as f64 * 8.0 / self.params as f64 }
    }

    /// Share of the weights read per token (1.0 for dense).
    pub fn active_fraction(&self) -> f64 {
        match self.active_params {
            Some(a) if self.params > 0 => (a as f64 / self.params as f64).clamp(0.0, 1.0),
            _ => 1.0,
        }
    }
}

/// `params × bits / 8`, rounded up.
pub fn weight_bytes(params: u64, bits_per_weight: f64) -> u64 {
    (params as f64 * bits_per_weight.max(0.0) / 8.0).ceil() as u64
}

/// KV cache bytes per token: `2 (K and V) × layers × kv_heads × head_dim × bytes/element`
/// (f16 = 2, q8_0 ≈ 1.0625).
pub fn kv_bytes_per_token(layers: u32, kv_heads: u32, head_dim: u32, bytes_per_element: f64) -> u64 {
    (2.0 * layers as f64 * kv_heads as f64 * head_dim as f64 * bytes_per_element).ceil() as u64
}

/// Tunables. Every default is documented; the UI may expose all of them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecommendOptions {
    /// RAM left to the OS and other programs. Default: 10 % of RAM, 512 MiB … 4 GiB.
    pub os_reserve_bytes: Option<u64>,
    /// Safety margin on top of the footprint. Default 0.10.
    pub margin_fraction: f64,
    /// Runtime buffers: base + fraction of the weights. Default 256 MiB + 2 %.
    pub buffer_base_bytes: u64,
    pub buffer_fraction: f64,
    /// Smallest context that counts as "runs". Default 512.
    pub min_context: u32,
    /// Upper limit for the recommended context (long prompts make CPU prefill slow);
    /// `None` = the model's maximum. Default 8192.
    pub context_cap: Option<u32>,
    /// Decode speed considered comfortable for reading, tok/s. Default 5.
    pub target_decode_tps: f64,
    /// Below this estimated speed an offloaded model is reported as `cannot_run`.
    /// Default 0.1 tok/s (10 s per token).
    pub min_offload_tps: f64,
    /// Upper limit for parallel requests. Default 4.
    pub max_parallel: u32,
    /// Force (`Some`) or forbid leaving a core to the system; `None` = rule above.
    pub reserve_core_for_system: Option<bool>,
}

impl Default for RecommendOptions {
    fn default() -> Self {
        RecommendOptions {
            os_reserve_bytes: None,
            margin_fraction: 0.10,
            buffer_base_bytes: 256 * MIB,
            buffer_fraction: 0.02,
            min_context: 512,
            context_cap: Some(8192),
            target_decode_tps: 5.0,
            min_offload_tps: 0.1,
            max_parallel: 4,
            reserve_core_for_system: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Fit {
    InRam,
    /// Runs with weights memory-mapped from disk; slow, see the warning.
    Offload,
    CannotRun,
    /// RAM size unknown: no verdict.
    Unknown,
}

/// Weight precision candidates. Bits include block-scale overhead of the common block
/// formats (q8_0: 32 int8 + one f16 scale = 8.5 bits; q4_0: 4.5 bits).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Precision {
    Bf16,
    Int8,
    Int4,
}

impl Precision {
    pub const ALL: [Precision; 3] = [Precision::Bf16, Precision::Int8, Precision::Int4];

    pub fn bits_per_weight(self) -> f64 {
        match self {
            Precision::Bf16 => 16.0,
            Precision::Int8 => 8.5,
            Precision::Int4 => 4.5,
        }
    }
}

/// How well this CPU executes a precision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KernelSupport {
    /// Dedicated instructions (bf16 dot products, VNNI/dotprod/AMX for int8).
    Native,
    /// Fast SIMD path via conversion/emulation (AVX2, NEON, SVE).
    Simd,
    /// No suitable SIMD: very slow.
    Scalar,
}

pub fn kernel_support(p: Precision, isa: &IsaSummary) -> KernelSupport {
    let simd = isa.fast_quantized_kernels() || matches!(isa.vector, VectorClass::Rvv);
    match p {
        Precision::Bf16 if isa.bf16 => KernelSupport::Native,
        Precision::Int8 if isa.int8_dot => KernelSupport::Native,
        _ if simd => KernelSupport::Simd,
        _ => KernelSupport::Scalar,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OptimizationProfile {
    MaximumQuality,
    Balanced,
    MaximumCompression,
    MaximumPerformance,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrecisionOption {
    pub precision: Precision,
    pub weight_bytes: u64,
    pub fit: Fit,
    pub kernel_support: KernelSupport,
    /// Estimated decode upper bound, tok/s (`None` without a bandwidth figure).
    pub decode_tps_upper_bound: Option<f64>,
}

/// A number that is an *estimate*, with how it was obtained.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Estimate {
    pub value: f64,
    pub unit: String,
    /// Always `estimate`.
    pub kind: String,
    pub basis: String,
}

impl Estimate {
    fn tps(value: f64, basis: String) -> Estimate {
        Estimate { value, unit: "tokens/s".into(), kind: "estimate".into(), basis }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct MemoryEstimate {
    /// Weights resident in RAM (all of them in RAM; the page-cache share when offloaded).
    pub weights_bytes: u64,
    pub kv_bytes: u64,
    pub buffer_bytes: u64,
    pub total_bytes: u64,
    /// min(effective RAM − reserve, available).
    pub budget_bytes: u64,
    /// Budget after the safety margin.
    pub usable_bytes: u64,
}

/// The recommendation. `fit`, `context`, `parallel_requests`, `memory` and the speed
/// estimates describe running the model **in the format given** (`weight_bytes`);
/// `precision` / `precision_options` suggest alternatives (they assume the original
/// higher-precision weights are available to convert from).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Recommendation {
    pub fit: Fit,
    pub fit_reason: String,
    /// Stable code of `fit_reason` for translation (`fit.*`, see `nano_resources::recommend::FIT_TEMPLATES`).
    #[serde(default)]
    pub fit_reason_code: String,
    /// Values of `fit_reason` by name. `storage` and `rate_source` are keys of closed sets
    /// (a client translates them with `@storage.<kind>` / `@rate_source.<value>`).
    #[serde(default, skip_serializing_if = "ReasonParams::is_empty")]
    pub fit_reason_params: ReasonParams,
    /// Set for `offload`: what the user should expect.
    pub offload_warning: Option<String>,
    /// Code of `offload_warning` (`offload.dense` / `offload.moe`) when it is set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offload_warning_code: Option<String>,
    #[serde(default, skip_serializing_if = "ReasonParams::is_empty")]
    pub offload_warning_params: ReasonParams,
    pub threads: u32,
    pub threads_reason: String,
    pub context: u32,
    /// Largest context that fits (single request), for a UI slider.
    pub max_context_that_fits: u32,
    pub parallel_requests: u32,
    pub precision: Precision,
    pub precision_options: Vec<PrecisionOption>,
    pub profile: OptimizationProfile,
    pub profile_reason: String,
    pub memory: MemoryEstimate,
    /// Upper bound at an empty context (weights only).
    pub decode_tps_upper_bound: Option<Estimate>,
    /// Upper bound with the recommended context full (weights + KV read per token).
    pub decode_tps_at_full_context: Option<Estimate>,
    pub notes: Vec<String>,
}

/// Budget arithmetic shared by every assessment.
#[derive(Debug, Clone, Copy)]
struct Budget {
    budget: u64,
    usable: u64,
}

fn budget(hw: &HardwareFacts, o: &RecommendOptions) -> Option<Budget> {
    let total = hw.ram_total_bytes;
    let avail = hw.ram_available_bytes;
    let capacity = match (total, avail) {
        (0, 0) => return None,
        (0, a) => a,
        (t, 0) => t.saturating_sub(o.os_reserve_bytes.unwrap_or_else(|| (t / 10).clamp(512 * MIB, 4 * GIB))),
        (t, a) => {
            let reserve = o.os_reserve_bytes.unwrap_or_else(|| (t / 10).clamp(512 * MIB, 4 * GIB));
            t.saturating_sub(reserve).min(a)
        }
    };
    let usable = (capacity as f64 * (1.0 - o.margin_fraction.clamp(0.0, 0.9))) as u64;
    Some(Budget { budget: capacity, usable })
}

fn buffers(weight: u64, o: &RecommendOptions) -> u64 {
    o.buffer_base_bytes + (weight as f64 * o.buffer_fraction.max(0.0)) as u64
}

fn storage_rate(hw: &HardwareFacts) -> (Rate, StorageKind) {
    match hw.storage {
        Some(s) => (s.read, s.kind),
        None => (
            Rate { bytes_per_s: StorageKind::Unknown.assumed_read_bytes_per_s(), source: RateSource::Assumed },
            StorageKind::Unknown,
        ),
    }
}

/// Outcome of fitting one weight size.
#[derive(Debug, Clone)]
struct Assessment {
    fit: Fit,
    reason: String,
    code: &'static str,
    params: ReasonParams,
    warning: Option<String>,
    warning_code: Option<&'static str>,
    warning_params: ReasonParams,
    /// Page cache available for weights (offload) or 0.
    cache_bytes: u64,
    /// Estimated tok/s when offloaded (storage-bound).
    offload_tps: Option<f64>,
}

fn assess(
    weight: u64,
    m: &ModelRequirements,
    hw: &HardwareFacts,
    o: &RecommendOptions,
    b: Option<Budget>,
) -> Assessment {
    let Some(b) = b else {
        return Assessment {
            fit: Fit::Unknown,
            reason: "RAM size is unknown on this system; set the memory budget explicitly".into(),
            code: "fit.ram_unknown",
            params: ReasonParams::new(),
            warning: None,
            warning_code: None,
            warning_params: ReasonParams::new(),
            cache_bytes: 0,
            offload_tps: None,
        };
    };
    let min_ctx = o.min_context.min(m.max_context.max(1)) as u64;
    let non_weight = m.kv_bytes_per_token.saturating_mul(min_ctx) + buffers(weight, o);
    let gib = |v: u64| v as f64 / GIB as f64;
    if weight.saturating_add(non_weight) <= b.usable {
        let (w, nw, u) =
            (format!("{:.2}", gib(weight)), format!("{:.2}", gib(non_weight)), format!("{:.2}", gib(b.usable)));
        return Assessment {
            fit: Fit::InRam,
            reason: format!("weights {w} GiB + KV({min_ctx} tokens) and buffers {nw} GiB fit into {u} GiB usable RAM"),
            code: "fit.in_ram",
            params: params([
                ("weights_gib", w),
                ("context", min_ctx.to_string()),
                ("other_gib", nw),
                ("usable_gib", u),
            ]),
            warning: None,
            warning_code: None,
            warning_params: ReasonParams::new(),
            cache_bytes: 0,
            offload_tps: None,
        };
    }
    if non_weight >= b.usable {
        let (nw, u) = (format!("{:.2}", gib(non_weight)), format!("{:.2}", gib(b.usable)));
        return Assessment {
            fit: Fit::CannotRun,
            reason: format!(
                "even without weights, KV({min_ctx} tokens) and buffers need {nw} GiB of {u} GiB usable RAM"
            ),
            code: "fit.cannot_run_overhead",
            params: params([("context", min_ctx.to_string()), ("other_gib", nw), ("usable_gib", u)]),
            warning: None,
            warning_code: None,
            warning_params: ReasonParams::new(),
            cache_bytes: 0,
            offload_tps: None,
        };
    }
    let cache = b.usable - non_weight;
    let active = weight as f64 * m.active_fraction();
    let moe = m.active_params.is_some();
    let hit = if moe { (cache as f64 / weight.max(1) as f64).min(1.0) } else { 0.0 };
    let (disk, kind) = storage_rate(hw);
    let mut secs = active * (1.0 - hit) / disk.bytes_per_s.max(1.0);
    if let Some(bw) = hw.memory_bandwidth {
        secs += active * hit / bw.bytes_per_s.max(1.0);
    }
    let tps = if secs > 0.0 { 1.0 / secs } else { f64::INFINITY };
    let rate_source = if disk.source == RateSource::Measured { "measured" } else { "assumed" };
    let mbps = format!("{:.0}", disk.bytes_per_s / 1e6);
    let disk_label = format!("{} {mbps} MB/s ({rate_source})", kind_label(kind));
    // Storage and access pattern params shared by the streaming reasons and the warning.
    let mut stream_params = params([
        ("storage", storage_key(kind).to_string()),
        ("disk_mbps", mbps),
        ("rate_source", rate_source.to_string()),
    ]);
    let pattern = if moe {
        let (active, cached) = (format!("{:.0}", m.active_fraction() * 100.0), format!("{:.0}", hit * 100.0));
        let text = format!("MoE: {active} % of the weights read per token, ~{cached} % of them from the page cache");
        stream_params.insert("active_pct".into(), active);
        stream_params.insert("cache_pct".into(), cached);
        text
    } else {
        "dense: every token scans all weights, larger than the page cache, so almost nothing is served from it".into()
    };
    let (w, u) = (format!("{:.1}", gib(weight)), format!("{:.1}", gib(b.usable)));
    if tps < o.min_offload_tps {
        let secs = format!("{:.0}", 1.0 / tps);
        let mut p = stream_params.clone();
        p.extend(params([("weights_gib", w.clone()), ("usable_gib", u.clone()), ("seconds_per_token", secs.clone())]));
        return Assessment {
            fit: Fit::CannotRun,
            reason: format!(
                "weights {w} GiB do not fit into {u} GiB usable RAM; streaming them from {disk_label} would take \
                 ~{secs} s per token ({pattern})"
            ),
            code: if moe { "fit.cannot_run_streaming.moe" } else { "fit.cannot_run_streaming.dense" },
            params: p,
            warning: None,
            warning_code: None,
            warning_params: ReasonParams::new(),
            cache_bytes: cache,
            offload_tps: Some(tps),
        };
    }
    let tps_text = format!("{tps:.2}");
    let mut warning_params = stream_params;
    warning_params.insert("tps".into(), tps_text.clone());
    Assessment {
        fit: Fit::Offload,
        reason: format!("weights {w} GiB exceed {u} GiB usable RAM; they are memory-mapped and re-read from disk"),
        code: "fit.offload",
        params: params([("weights_gib", w), ("usable_gib", u)]),
        warning: Some(format!(
            "performance warning: weights stream from {disk_label}; estimated ≤ {tps_text} tokens/s ({pattern}). \
             A smaller precision or more RAM avoids this"
        )),
        warning_code: Some(if moe { "offload.moe" } else { "offload.dense" }),
        warning_params,
        cache_bytes: cache,
        offload_tps: Some(tps),
    }
}

/// English templates of [`Recommendation::fit_reason_code`] and
/// [`Recommendation::offload_warning_code`] (the catalog clients copy). Rendering a
/// template with the params, after replacing `storage` and `rate_source` values by their
/// [`PARAM_VALUE_LABELS`], gives the English text exactly.
pub const FIT_TEMPLATES: &[(&str, &str)] = &[
    ("fit.ram_unknown", "RAM size is unknown on this system; set the memory budget explicitly"),
    (
        "fit.in_ram",
        "weights {weights_gib} GiB + KV({context} tokens) and buffers {other_gib} GiB fit into {usable_gib} GiB usable RAM",
    ),
    (
        "fit.cannot_run_overhead",
        "even without weights, KV({context} tokens) and buffers need {other_gib} GiB of {usable_gib} GiB usable RAM",
    ),
    (
        "fit.cannot_run_streaming.dense",
        "weights {weights_gib} GiB do not fit into {usable_gib} GiB usable RAM; streaming them from {storage} {disk_mbps} MB/s ({rate_source}) would take ~{seconds_per_token} s per token (dense: every token scans all weights, larger than the page cache, so almost nothing is served from it)",
    ),
    (
        "fit.cannot_run_streaming.moe",
        "weights {weights_gib} GiB do not fit into {usable_gib} GiB usable RAM; streaming them from {storage} {disk_mbps} MB/s ({rate_source}) would take ~{seconds_per_token} s per token (MoE: {active_pct} % of the weights read per token, ~{cache_pct} % of them from the page cache)",
    ),
    (
        "fit.offload",
        "weights {weights_gib} GiB exceed {usable_gib} GiB usable RAM; they are memory-mapped and re-read from disk",
    ),
    (
        "offload.dense",
        "performance warning: weights stream from {storage} {disk_mbps} MB/s ({rate_source}); estimated ≤ {tps} tokens/s (dense: every token scans all weights, larger than the page cache, so almost nothing is served from it). A smaller precision or more RAM avoids this",
    ),
    (
        "offload.moe",
        "performance warning: weights stream from {storage} {disk_mbps} MB/s ({rate_source}); estimated ≤ {tps} tokens/s (MoE: {active_pct} % of the weights read per token, ~{cache_pct} % of them from the page cache). A smaller precision or more RAM avoids this",
    ),
];

/// English labels of the closed-set param values (`@<param>.<value>` in client catalogs).
pub const PARAM_VALUE_LABELS: &[(&str, &str)] = &[
    ("storage.nvme", "NVMe"),
    ("storage.ssd", "SSD"),
    ("storage.hdd", "HDD"),
    ("storage.network", "network storage"),
    ("storage.virtual", "virtual disk"),
    ("storage.memory", "RAM disk"),
    ("storage.unknown", "storage of unknown type"),
    ("rate_source.measured", "measured"),
    ("rate_source.assumed", "assumed"),
];

fn params<const N: usize>(pairs: [(&str, String); N]) -> ReasonParams {
    pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect()
}

/// The serde key of a storage kind (`nvme`, `network`, ...), a `storage` param value.
fn storage_key(k: StorageKind) -> &'static str {
    match k {
        StorageKind::Nvme => "nvme",
        StorageKind::Ssd => "ssd",
        StorageKind::Hdd => "hdd",
        StorageKind::Network => "network",
        StorageKind::Virtual => "virtual",
        StorageKind::Memory => "memory",
        StorageKind::Unknown => "unknown",
    }
}

fn kind_label(k: StorageKind) -> &'static str {
    match k {
        StorageKind::Nvme => "NVMe",
        StorageKind::Ssd => "SSD",
        StorageKind::Hdd => "HDD",
        StorageKind::Network => "network storage",
        StorageKind::Virtual => "virtual disk",
        StorageKind::Memory => "RAM disk",
        StorageKind::Unknown => "storage of unknown type",
    }
}

/// Threads per TD-014/TD-039 (see the module docs). Returns (threads, reason).
pub fn recommend_threads(hw: &HardwareFacts, o: &RecommendOptions) -> (u32, String) {
    let usable = hw.usable_cores.floor().max(1.0) as u32;
    let base = hw.physical_cores.max(1).min(usable);
    let foreign_load = hw.load_avg_1m.unwrap_or(0.0);
    let reserve = o.reserve_core_for_system.unwrap_or(base >= 3 && foreign_load >= 1.0);
    if reserve && base >= 2 {
        (
            base - 1,
            format!(
                "{base} physical cores usable, one left to the system (host load {foreign_load:.1}: a preempted worker \
                 stalls all others, TD-014)"
            ),
        )
    } else {
        (
            base,
            format!(
                "physical cores usable by the process (affinity and CPU quota), TD-014/TD-039; SMT siblings are not \
                 used{}",
                if base <= 2 {
                    "; on 1–2 cores no core is reserved (fewer threads measured slower, TD-014)"
                } else {
                    ""
                }
            ),
        )
    }
}

/// Compute the recommendation. Pure: same inputs → same output.
pub fn recommend(hw: &HardwareFacts, m: &ModelRequirements, o: &RecommendOptions) -> Recommendation {
    let b = budget(hw, o);
    let mut notes = Vec::new();
    if let Some(b) = b
        && hw.ram_total_bytes > 0
        && hw.ram_available_bytes > 0
    {
        let reserve = o.os_reserve_bytes.unwrap_or_else(|| (hw.ram_total_bytes / 10).clamp(512 * MIB, 4 * GIB));
        let by_total = hw.ram_total_bytes.saturating_sub(reserve);
        if b.budget < by_total {
            notes.push(format!(
                "other programs currently use {:.1} GiB more than the OS reserve; closing them raises the budget",
                (by_total - b.budget) as f64 / GIB as f64
            ));
        }
    }
    let main = assess(m.weight_bytes, m, hw, o, b);
    let (threads, threads_reason) = recommend_threads(hw, o);
    let usable = b.map_or(0, |b| b.usable);
    let buf = buffers(m.weight_bytes, o);
    let kv = m.kv_bytes_per_token;
    let cap = o.context_cap.unwrap_or(m.max_context).min(m.max_context);
    let round = |c: u64| -> u32 {
        let c = c.min(u32::MAX as u64) as u32;
        if c >= 256 { c / 256 * 256 } else { c }
    };

    let (context, max_fit, parallel, weights_resident) = match main.fit {
        Fit::InRam => {
            let room = usable.saturating_sub(m.weight_bytes + buf);
            let max_fit = room.checked_div(kv).map_or(m.max_context, |t| round(t).min(m.max_context));
            let ctx = max_fit.min(cap).max(o.min_context.min(m.max_context));
            let slots_mem = room.checked_div(kv * ctx.max(1) as u64).unwrap_or(u64::MAX);
            let slots_cpu = (hw.physical_cores / 2).clamp(1, o.max_parallel.max(1)) as u64;
            (ctx, max_fit, slots_mem.min(slots_cpu).max(1) as u32, m.weight_bytes)
        }
        Fit::Offload => {
            // Keep most of the RAM as page cache for the weights: KV gets a quarter.
            let room_kv = usable.saturating_sub(buf) / 4;
            let fit = room_kv.checked_div(kv).map_or(m.max_context, |t| round(t).min(m.max_context));
            let ctx = fit.min(cap.min(4096)).max(o.min_context.min(m.max_context));
            (ctx, fit, 1, main.cache_bytes.min(m.weight_bytes))
        }
        Fit::CannotRun | Fit::Unknown => (o.min_context.min(m.max_context), 0, 1, 0),
    };
    let kv_total = kv * context as u64 * parallel as u64;
    let memory = MemoryEstimate {
        weights_bytes: weights_resident,
        kv_bytes: kv_total,
        buffer_bytes: buf,
        total_bytes: weights_resident + kv_total + buf,
        budget_bytes: b.map_or(0, |b| b.budget),
        usable_bytes: usable,
    };

    let active_bytes = |w: u64| w as f64 * m.active_fraction();
    let bw = hw.memory_bandwidth;
    let bw_label = |r: Rate| {
        format!(
            "{:.1} GB/s memory read bandwidth ({})",
            r.bytes_per_s / 1e9,
            if r.source == RateSource::Measured { "measured" } else { "assumed" }
        )
    };
    let (decode_empty, decode_full) = match (main.fit, bw) {
        (Fit::InRam, Some(r)) => {
            let w = active_bytes(m.weight_bytes);
            let full = w + (kv * context as u64) as f64;
            (
                Some(Estimate::tps(
                    r.bytes_per_s / w.max(1.0),
                    format!("{:.2} GB of weights read per token ÷ {}", w / 1e9, bw_label(r)),
                )),
                Some(Estimate::tps(
                    r.bytes_per_s / full.max(1.0),
                    format!("{:.2} GB (weights + KV of {context} tokens) per token ÷ {}", full / 1e9, bw_label(r)),
                )),
            )
        }
        (Fit::Offload, _) => {
            let t = main.offload_tps.unwrap_or(0.0);
            let e = Estimate::tps(t, "weights re-read from storage per token ÷ storage read speed".into());
            (Some(e.clone()), Some(e))
        }
        _ => (None, None),
    };
    if bw.is_none() && main.fit == Fit::InRam {
        notes.push("memory bandwidth not measured: no decode speed estimate".into());
    }

    // Precision alternatives.
    let options: Vec<PrecisionOption> = Precision::ALL
        .iter()
        .map(|&p| {
            let wb = weight_bytes(m.params, p.bits_per_weight());
            let a = assess(wb, m, hw, o, b);
            let tps = match a.fit {
                Fit::InRam => bw.map(|r| r.bytes_per_s / active_bytes(wb).max(1.0)),
                Fit::Offload => a.offload_tps,
                _ => None,
            };
            PrecisionOption {
                precision: p,
                weight_bytes: wb,
                fit: a.fit,
                kernel_support: kernel_support(p, &hw.isa),
                decode_tps_upper_bound: tps,
            }
        })
        .collect();
    let in_ram: Vec<&PrecisionOption> = options.iter().filter(|p| p.fit == Fit::InRam).collect();
    let acceptable = |p: &PrecisionOption| {
        p.kernel_support != KernelSupport::Scalar && p.decode_tps_upper_bound.is_none_or(|t| t >= o.target_decode_tps)
    };
    let (precision, profile, profile_reason) = match in_ram.iter().find(|p| acceptable(p)) {
        _ if in_ram.is_empty() => (
            Precision::Int4,
            OptimizationProfile::MaximumCompression,
            "no precision fits in RAM: the smallest format needs the least RAM and the fewest disk reads".to_string(),
        ),
        Some(p) if p.precision == Precision::Bf16 => (
            Precision::Bf16,
            OptimizationProfile::MaximumQuality,
            "bf16 fits with the margin and meets the speed target".to_string(),
        ),
        Some(p) if p.precision == Precision::Int8 => (
            Precision::Int8,
            OptimizationProfile::Balanced,
            if in_ram.iter().any(|q| q.precision == Precision::Bf16) {
                "bf16 fits but is estimated below the speed target; int8 halves the bytes per token".to_string()
            } else {
                "bf16 does not fit; int8 fits with the margin".to_string()
            },
        ),
        Some(_) if in_ram.len() > 1 => (
            Precision::Int4,
            OptimizationProfile::MaximumPerformance,
            "higher precisions fit but are estimated below the speed target; int4 reads the fewest bytes per token"
                .to_string(),
        ),
        Some(_) => (Precision::Int4, OptimizationProfile::MaximumCompression, "only int4 fits into RAM".to_string()),
        None => (
            in_ram.last().map_or(Precision::Int4, |p| p.precision),
            OptimizationProfile::MaximumPerformance,
            "no precision reaches the speed target (or the CPU lacks SIMD kernels); the smallest format is the fastest"
                .to_string(),
        ),
    };
    if !hw.isa.fast_quantized_kernels() {
        notes.push("no AVX2/AVX-512/NEON/SVE: quantized kernels run without fast SIMD and will be slow".into());
    }

    Recommendation {
        fit: main.fit,
        fit_reason: main.reason,
        fit_reason_code: main.code.to_string(),
        fit_reason_params: main.params,
        offload_warning: main.warning,
        offload_warning_code: main.warning_code.map(str::to_string),
        offload_warning_params: main.warning_params,
        threads,
        threads_reason,
        context,
        max_context_that_fits: max_fit,
        parallel_requests: parallel,
        precision,
        precision_options: options,
        profile,
        profile_reason,
        memory,
        decode_tps_upper_bound: decode_empty,
        decode_tps_at_full_context: decode_full,
        notes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu_details::IsaSummary;

    fn isa(flags: &[&str]) -> IsaSummary {
        IsaSummary::from_flags(&flags.iter().map(|s| s.to_string()).collect::<Vec<_>>())
    }

    fn alder_lake() -> IsaSummary {
        isa(&["sse4_2", "avx", "avx2", "fma", "f16c", "avx_vnni"])
    }

    fn machine(
        ram_gib: u64,
        avail_gib: u64,
        cores: u32,
        bw_gbps: Option<f64>,
        storage: Option<StorageFacts>,
    ) -> HardwareFacts {
        HardwareFacts {
            ram_total_bytes: ram_gib * GIB,
            ram_available_bytes: avail_gib * GIB,
            physical_cores: cores,
            usable_cores: (cores * 2) as f32,
            load_avg_1m: Some(0.2),
            isa: alder_lake(),
            memory_bandwidth: bw_gbps.map(|g| Rate { bytes_per_s: g * 1e9, source: RateSource::Measured }),
            storage,
        }
    }

    fn nvme(gbps: f64) -> Option<StorageFacts> {
        Some(StorageFacts {
            kind: StorageKind::Nvme,
            read: Rate { bytes_per_s: gbps * 1e9, source: RateSource::Measured },
        })
    }

    /// Llama-2-7B: 32 layers, 32 KV heads × 128, f16 KV → 0.5 MiB per token.
    fn llama2_7b(bits: f64) -> ModelRequirements {
        ModelRequirements::dense(6_738_000_000, bits, kv_bytes_per_token(32, 32, 128, 2.0), 4096)
    }

    #[test]
    fn helpers() {
        assert_eq!(kv_bytes_per_token(32, 32, 128, 2.0), 512 * 1024);
        assert_eq!(kv_bytes_per_token(80, 8, 128, 2.0), 327_680);
        assert_eq!(weight_bytes(1_000_000_000, 4.5), 562_500_000);
        let m = ModelRequirements::moe(30_500_000_000, 3_300_000_000, 4.5, 98_304, 32_768);
        assert!((m.bits_per_weight() - 4.5).abs() < 1e-6);
        assert!((m.active_fraction() - 3.3 / 30.5).abs() < 1e-9);
        assert_eq!(llama2_7b(4.5).active_fraction(), 1.0);
    }

    #[test]
    fn seven_b_int4_on_8_gib() {
        let hw = machine(8, 6, 4, Some(20.0), nvme(2.5));
        let r = recommend(&hw, &llama2_7b(4.5), &RecommendOptions::default());
        assert_eq!(r.fit, Fit::InRam, "{}", r.fit_reason);
        // 6 GiB available × 0.9 = 5.4 GiB usable; weights 3.79 GB + buffers 0.34 GB leave
        // ~1.66 GB for 0.5 MiB/token → 3,072 tokens after rounding to 256.
        assert_eq!(r.context, 3072);
        assert_eq!(r.max_context_that_fits, 3072);
        assert_eq!(r.parallel_requests, 1, "the KV room is used by one full-context slot");
        assert_eq!(r.threads, 4);
        assert!(r.memory.total_bytes <= r.memory.usable_bytes);
        let tps = r.decode_tps_upper_bound.as_ref().unwrap();
        assert_eq!(tps.kind, "estimate");
        assert!((tps.value - 20e9 / weight_bytes(6_738_000_000, 4.5) as f64).abs() < 1e-6);
        assert!(r.decode_tps_at_full_context.as_ref().unwrap().value < tps.value);
        // bf16 (13.5 GB) and int8 (7.2 GB) do not fit: only int4 → maximum compression.
        assert_eq!(r.precision, Precision::Int4);
        assert_eq!(r.profile, OptimizationProfile::MaximumCompression);
        let by = |p| r.precision_options.iter().find(|o| o.precision == p).unwrap();
        assert_ne!(by(Precision::Bf16).fit, Fit::InRam);
        assert_ne!(by(Precision::Int8).fit, Fit::InRam);
        assert_eq!(by(Precision::Int8).kernel_support, KernelSupport::Native, "AVX-VNNI");
        assert_eq!(by(Precision::Bf16).kernel_support, KernelSupport::Simd, "no AVX-512 BF16");
        // Serialises for the API/UI.
        let json = serde_json::to_string(&r).unwrap();
        assert!(json.contains("\"fit\":\"in_ram\"") && json.contains("\"profile\":\"maximum_compression\""));
    }

    #[test]
    fn seventy_b_bf16_on_16_gib_cannot_run_and_explains() {
        let m = ModelRequirements::dense(70_000_000_000, 16.0, kv_bytes_per_token(80, 8, 128, 2.0), 8192);
        let hw = machine(16, 14, 8, Some(40.0), None);
        let r = recommend(&hw, &m, &RecommendOptions::default());
        assert_eq!(r.fit, Fit::CannotRun);
        assert!(r.fit_reason.contains("s per token"), "{}", r.fit_reason);
        assert!(r.fit_reason.contains("assumed"), "storage speed not measured: {}", r.fit_reason);
        assert!(r.decode_tps_upper_bound.is_none());
        // Even int4 (39 GB) streams too slowly from an unknown disk.
        assert!(r.precision_options.iter().all(|o| o.fit == Fit::CannotRun));
        assert_eq!((r.precision, r.profile), (Precision::Int4, OptimizationProfile::MaximumCompression));
        // With a very fast measured array (12 GB/s) int4 becomes a (slow) offload.
        let hw = HardwareFacts { storage: nvme(12.0), ..hw };
        let r = recommend(&hw, &m, &RecommendOptions::default());
        assert_eq!(r.fit, Fit::CannotRun, "bf16 140 GB at 12 GB/s is still ~12 s/token");
        let int4 = r.precision_options.iter().find(|o| o.precision == Precision::Int4).unwrap();
        assert_eq!(int4.fit, Fit::Offload);
    }

    #[test]
    fn dense_offload_has_a_warning() {
        // 13B int4 (7.3 GB) on a 6 GiB box with a measured 3 GB/s NVMe.
        let m = ModelRequirements::dense(13_000_000_000, 4.5, kv_bytes_per_token(40, 40, 128, 2.0), 4096);
        let hw = machine(6, 5, 4, Some(20.0), nvme(3.0));
        let r = recommend(&hw, &m, &RecommendOptions::default());
        assert_eq!(r.fit, Fit::Offload, "{}", r.fit_reason);
        let w = r.offload_warning.as_deref().unwrap();
        assert!(w.contains("performance warning") && w.contains("NVMe") && w.contains("measured"), "{w}");
        let t = r.decode_tps_upper_bound.unwrap().value;
        // All weights per token from disk: 3e9 / 7.31e9 ≈ 0.41 tok/s.
        assert!((t - 3e9 / weight_bytes(13_000_000_000, 4.5) as f64).abs() < 1e-3, "{t}");
        assert_eq!(r.parallel_requests, 1);
        assert!(r.context >= 512 && r.context <= 4096);
        assert!(r.memory.weights_bytes < m.weight_bytes, "only the page-cache share is resident");
    }

    #[test]
    fn moe_reads_only_active_params() {
        // Qwen3-30B-A3B-like: 30.5B total, 3.3B active, 48 layers × 4 KV heads × 128.
        let kv = kv_bytes_per_token(48, 4, 128, 2.0);
        let moe = ModelRequirements::moe(30_500_000_000, 3_300_000_000, 4.5, kv, 32_768);
        let dense = ModelRequirements::dense(30_500_000_000, 4.5, kv, 32_768);
        let hw = machine(32, 28, 8, Some(40.0), nvme(3.0));
        let (rm, rd) =
            (recommend(&hw, &moe, &RecommendOptions::default()), recommend(&hw, &dense, &RecommendOptions::default()));
        assert_eq!((rm.fit, rd.fit), (Fit::InRam, Fit::InRam));
        let (tm, td) = (rm.decode_tps_upper_bound.unwrap().value, rd.decode_tps_upper_bound.unwrap().value);
        assert!((tm / td - 30.5 / 3.3).abs() < 1e-6, "{tm} vs {td}");
        // MoE int4 at ~21 tok/s meets the target; int8 (32 GB) does not fit in 28 GiB.
        assert_eq!(rm.precision, Precision::Int4);
        assert_eq!(rm.context, 8192, "capped by the default context cap");
        assert!(rm.max_context_that_fits > 8192);
        assert!(rm.parallel_requests >= 2, "room for several 8k slots: {}", rm.parallel_requests);

        // On 16 GiB the MoE model is offloaded but stays usable: most experts are cached.
        let small = machine(16, 14, 8, Some(40.0), nvme(3.0));
        let r = recommend(&small, &moe, &RecommendOptions::default());
        assert_eq!(r.fit, Fit::Offload, "{}", r.fit_reason);
        assert!(r.decode_tps_upper_bound.unwrap().value > 1.0);
        let rd = recommend(&small, &dense, &RecommendOptions::default());
        assert!(rd.decode_tps_upper_bound.unwrap().value < 0.5, "dense 17 GB streams every token");
    }

    #[test]
    fn profiles_follow_headroom_and_speed() {
        // Qwen2.5-0.5B-like on 32 GiB with 40 GB/s: bf16 (1 GB) reaches ~40 tok/s.
        let small = ModelRequirements::dense(494_000_000, 16.0, kv_bytes_per_token(24, 2, 64, 2.0), 32_768);
        let mut hw = machine(32, 28, 8, Some(40.0), None);
        let r = recommend(&hw, &small, &RecommendOptions::default());
        assert_eq!((r.precision, r.profile), (Precision::Bf16, OptimizationProfile::MaximumQuality));
        // A 7B on the same box: bf16 fits (13.5 GB) but ~3 tok/s; int8 ~5.6 tok/s → balanced.
        let r = recommend(&hw, &llama2_7b(16.0), &RecommendOptions::default());
        assert_eq!((r.precision, r.profile), (Precision::Int8, OptimizationProfile::Balanced), "{}", r.profile_reason);
        // Slower memory (15 GB/s): only int4 (~4 tok/s) is close; none meets 5 → fastest.
        hw.memory_bandwidth = Some(Rate { bytes_per_s: 15e9, source: RateSource::Measured });
        let r = recommend(&hw, &llama2_7b(16.0), &RecommendOptions::default());
        assert_eq!((r.precision, r.profile), (Precision::Int4, OptimizationProfile::MaximumPerformance));
        // A lower target accepts int8 again: the user's choice wins.
        let o = RecommendOptions { target_decode_tps: 2.0, ..Default::default() };
        assert_eq!(recommend(&hw, &llama2_7b(16.0), &o).profile, OptimizationProfile::Balanced);
        // Without SIMD everything is Scalar: the smallest format, with a note.
        hw.isa = isa(&[]);
        let r = recommend(&hw, &small, &RecommendOptions::default());
        assert_eq!(r.profile, OptimizationProfile::MaximumPerformance);
        assert!(r.notes.iter().any(|n| n.contains("SIMD")));
    }

    #[test]
    fn threads_follow_td014() {
        let o = RecommendOptions::default();
        let mut hw = machine(8, 6, 2, None, None);
        hw.load_avg_1m = Some(1.7);
        assert_eq!(recommend_threads(&hw, &o).0, 2, "2 cores: never reserve (TD-014 measurement)");
        hw.physical_cores = 8;
        hw.usable_cores = 16.0;
        assert_eq!(recommend_threads(&hw, &o).0, 7, "busy 8-core host leaves one");
        hw.load_avg_1m = Some(0.3);
        assert_eq!(recommend_threads(&hw, &o).0, 8);
        hw.usable_cores = 1.5;
        assert_eq!(recommend_threads(&hw, &o).0, 1, "CPU quota 1.5 → 1 thread");
        hw.usable_cores = 16.0;
        let force = RecommendOptions { reserve_core_for_system: Some(true), ..Default::default() };
        assert_eq!(recommend_threads(&hw, &force).0, 7);
    }

    /// Every fit reason and offload warning renders from its English template.
    fn assert_fit_reasons(r: &Recommendation, seen: &mut std::collections::BTreeSet<String>) {
        use nano_core::reason::{render_template, template_params};
        let mut check = |code: &str, params: &ReasonParams, message: &str| {
            seen.insert(code.to_string());
            let t = FIT_TEMPLATES.iter().find(|(c, _)| *c == code).map(|(_, t)| *t).expect(code);
            let have: Vec<String> = params.keys().cloned().collect();
            assert_eq!(template_params(t), have, "{code}");
            let shown: ReasonParams = params
                .iter()
                .map(|(k, v)| {
                    let key = format!("{k}.{v}");
                    let label = PARAM_VALUE_LABELS.iter().find(|(c, _)| *c == key).map(|(_, l)| l.to_string());
                    (k.clone(), label.unwrap_or_else(|| v.clone()))
                })
                .collect();
            assert_eq!(render_template(t, &shown), message, "{code}");
        };
        check(&r.fit_reason_code, &r.fit_reason_params, &r.fit_reason);
        match (&r.offload_warning, &r.offload_warning_code) {
            (Some(w), Some(c)) => check(c, &r.offload_warning_params, w),
            (None, None) => assert!(r.offload_warning_params.is_empty()),
            other => panic!("warning and its code disagree: {other:?}"),
        }
    }

    #[test]
    fn fit_reasons_render_from_their_templates() {
        let mut seen = std::collections::BTreeSet::new();
        let o = RecommendOptions::default();
        let kv = kv_bytes_per_token(48, 4, 128, 2.0);
        let moe = ModelRequirements::moe(30_500_000_000, 3_300_000_000, 4.5, kv, 32_768);
        let huge_moe = ModelRequirements::moe(30_500_000_000, 3_300_000_000, 16.0, kv, 32_768);
        let dense13 = ModelRequirements::dense(13_000_000_000, 4.5, kv_bytes_per_token(40, 40, 128, 2.0), 4096);
        let dense70 = ModelRequirements::dense(70_000_000_000, 16.0, kv_bytes_per_token(80, 8, 128, 2.0), 8192);
        let cases = [
            (machine(8, 6, 4, Some(20.0), nvme(2.5)), llama2_7b(4.5)),
            (machine(6, 5, 4, Some(20.0), nvme(3.0)), dense13),
            (machine(16, 14, 8, Some(40.0), None), dense70),
            (machine(16, 14, 8, Some(40.0), nvme(3.0)), moe),
            (machine(16, 14, 8, Some(40.0), None), huge_moe),
            (machine(0, 0, 4, Some(20.0), None), llama2_7b(4.5)),
            (
                HardwareFacts {
                    ram_total_bytes: GIB / 2,
                    ram_available_bytes: GIB / 4,
                    ..machine(1, 1, 4, None, None)
                },
                llama2_7b(4.5),
            ),
        ];
        for (hw, m) in &cases {
            assert_fit_reasons(&recommend(hw, m, &o), &mut seen);
        }
        for code in [
            "fit.ram_unknown",
            "fit.in_ram",
            "fit.cannot_run_overhead",
            "fit.cannot_run_streaming.dense",
            "fit.cannot_run_streaming.moe",
            "fit.offload",
            "offload.dense",
            "offload.moe",
        ] {
            assert!(seen.contains(code), "{code} not produced: {seen:?}");
        }
    }

    #[test]
    fn unknown_ram_and_tiny_ram() {
        let mut hw = machine(0, 0, 4, Some(20.0), None);
        let r = recommend(&hw, &llama2_7b(4.5), &RecommendOptions::default());
        assert_eq!(r.fit, Fit::Unknown);
        assert!(r.decode_tps_upper_bound.is_none());
        hw.ram_total_bytes = GIB / 2;
        hw.ram_available_bytes = GIB / 4;
        let r = recommend(&hw, &llama2_7b(4.5), &RecommendOptions::default());
        assert_eq!(r.fit, Fit::CannotRun);
        assert!(r.fit_reason.contains("even without weights"), "{}", r.fit_reason);
    }
}
