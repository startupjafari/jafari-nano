//! Device selection: CPU-first GPU strategy (ТЗ §5, ARCHITECTURE §2 p.8).
//!
//! - `Auto`: a GPU is used only when the resource snapshot *detected* one **and** the
//!   backend build can drive it (a runtime device with the same API). Otherwise CPU.
//!   When the VRAM budget fits zero layers, Auto falls back to CPU with a note.
//! - `Cpu`: never touches a GPU.
//! - `Gpu(i)`: that GPU or an error — no silent fallback.
//! - Partial offload: the number of layers is derived from the VRAM limit
//!   (`resources.max_vram_mb`, default 90 % of free VRAM).
//!
//! **The GPU path is not hardware-tested** (the development machine has no GPU); it is
//! covered by unit tests with synthetic snapshots only. Reports say so explicitly.

use nano_core::{
    DevicePreference, Footprint, GpuApi, GpuInfo, ModelSpec, NanoError, NanoResult, ReasonDetail, ResourceSnapshot,
};

pub const GPU_UNTESTED_NOTE: &str = "GPU offload path is not hardware-tested in this build of Nano";

/// Outcome of device selection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceChoice {
    /// `cpu` or `<api>:<index>`, e.g. `cuda:0`.
    pub device: String,
    pub gpu: Option<(u32, GpuApi)>,
    /// Layers to offload (`-ngl`); 0 on CPU.
    pub gpu_layers: u32,
    /// VRAM that may be used (budget), bytes.
    pub vram_budget_bytes: u64,
    /// Localizable notes (codes `device.*`), copied into compatibility warnings.
    pub notes: Vec<ReasonDetail>,
}

impl DeviceChoice {
    pub fn cpu(note: Option<ReasonDetail>) -> Self {
        DeviceChoice {
            device: "cpu".into(),
            gpu: None,
            gpu_layers: 0,
            vram_budget_bytes: 0,
            notes: note.into_iter().collect(),
        }
    }
}

fn api_name(a: GpuApi) -> &'static str {
    match a {
        GpuApi::Cuda => "cuda",
        GpuApi::Rocm => "rocm",
        GpuApi::Vulkan => "vulkan",
        GpuApi::Metal => "metal",
        GpuApi::Sycl => "sycl",
    }
}

fn shared_api(gpu: &GpuInfo, backend_apis: &[GpuApi]) -> Option<GpuApi> {
    gpu.apis.iter().copied().find(|a| backend_apis.contains(a))
}

/// VRAM the engine may use on `gpu`: `max_vram_mb` or 90 % of free VRAM.
fn vram_budget(gpu: &GpuInfo, max_vram_mb: Option<u64>) -> u64 {
    let free = gpu.vram_free_bytes.or(gpu.vram_total_bytes).unwrap_or(0);
    match max_vram_mb {
        // An explicit limit never exceeds what is free (when the driver reports it).
        Some(mb) if free > 0 => (mb * 1024 * 1024).min(free),
        Some(mb) => mb * 1024 * 1024,
        None => free / 10 * 9,
    }
}

/// Layers that fit into `budget`. `per_layer` = (weights + KV) / n_layers, plus a fixed
/// reserve for the GPU compute buffer and the output layer.
pub fn layers_that_fit(spec: &ModelSpec, fp: &Footprint, budget: u64) -> u32 {
    let Some(n_layers) = spec.n_layers.filter(|&n| n > 0) else { return 0 };
    let file = spec.size_bytes.unwrap_or(fp.weights_bytes);
    let per_layer = (file + fp.kv_bytes) / u64::from(n_layers);
    // Compute buffer + output layer reserve: compute estimate, at least 256 MiB.
    let reserve = fp.compute_bytes.max(256 * 1024 * 1024);
    if per_layer == 0 || budget <= reserve {
        return 0;
    }
    (((budget - reserve) / per_layer).min(u64::from(n_layers))) as u32
}

/// Choose the device for `spec`. `explicit_layers` comes from `RuntimeLimits.gpu_layers`
/// (`Some(0)` forces CPU). `fp` is the CPU estimate used to size the offload.
pub fn select(
    pref: DevicePreference,
    explicit_layers: Option<u32>,
    backend_apis: &[GpuApi],
    res: &ResourceSnapshot,
    max_vram_mb: Option<u64>,
    spec: &ModelSpec,
    fp: &Footprint,
) -> NanoResult<DeviceChoice> {
    if explicit_layers == Some(0) && !matches!(pref, DevicePreference::Gpu(_)) {
        return Ok(DeviceChoice::cpu(None));
    }
    match pref {
        DevicePreference::Cpu => Ok(DeviceChoice::cpu(None)),
        DevicePreference::Auto => {
            let candidate = res.gpus.iter().find_map(|g| shared_api(g, backend_apis).map(|a| (g, a)));
            let Some((gpu, api)) = candidate else {
                let why = if res.gpus.is_empty() {
                    ReasonDetail::new("device.no_gpu", "no GPU detected; using CPU")
                } else if backend_apis.is_empty() {
                    ReasonDetail::new(
                        "device.cpu_only_build",
                        "GPU detected but the runtime build is CPU-only; using CPU",
                    )
                } else {
                    ReasonDetail::new(
                        "device.gpu_api_unsupported",
                        "detected GPU APIs are not supported by the runtime build; using CPU",
                    )
                };
                return Ok(DeviceChoice::cpu(Some(why)));
            };
            let budget = vram_budget(gpu, max_vram_mb);
            let fit = layers_that_fit(spec, fp, budget);
            let layers = explicit_layers.map_or(fit, |n| n.min(fit));
            if layers == 0 {
                let mib = budget / (1024 * 1024);
                return Ok(DeviceChoice::cpu(Some(
                    ReasonDetail::new(
                        "device.vram_too_small",
                        format!(
                            "GPU {} ({}) has too little VRAM budget ({mib} MiB) for any layer; using CPU",
                            gpu.index, gpu.name
                        ),
                    )
                    .with("index", gpu.index)
                    .with("name", &gpu.name)
                    .with("budget_mib", mib),
                )));
            }
            Ok(gpu_choice(gpu, api, layers, budget, spec))
        }
        DevicePreference::Gpu(i) => {
            let Some(gpu) = res.gpus.iter().find(|g| g.index == i) else {
                return Err(NanoError::Unsupported(format!("GPU {i} requested but not detected")));
            };
            let Some(api) = shared_api(gpu, backend_apis) else {
                return Err(NanoError::Unsupported(format!(
                    "GPU {i} ({}) requested but the runtime build cannot use it (build APIs: {:?}, device APIs: {:?})",
                    gpu.name, backend_apis, gpu.apis
                )));
            };
            let budget = vram_budget(gpu, max_vram_mb);
            let fit = layers_that_fit(spec, fp, budget);
            let layers = explicit_layers.map_or(fit, |n| n.min(fit));
            if layers == 0 {
                return Err(NanoError::ResourceExhausted(format!(
                    "GPU {i} ({}) VRAM budget {} MiB fits no layer of `{}`",
                    gpu.name,
                    budget / (1024 * 1024),
                    spec.id
                )));
            }
            Ok(gpu_choice(gpu, api, layers, budget, spec))
        }
    }
}

fn gpu_choice(gpu: &GpuInfo, api: GpuApi, layers: u32, budget: u64, spec: &ModelSpec) -> DeviceChoice {
    let mut notes = vec![ReasonDetail::new("device.gpu_untested", GPU_UNTESTED_NOTE)];
    if spec.n_layers.is_some_and(|n| layers < n) {
        let total = spec.n_layers.unwrap_or(0);
        notes.push(
            ReasonDetail::new("device.partial_offload", format!("partial offload: {layers}/{total} layers on GPU"))
                .with("layers", layers)
                .with("total", total),
        );
    }
    DeviceChoice {
        device: format!("{}:{}", api_name(api), gpu.index),
        gpu: Some((gpu.index, api)),
        gpu_layers: layers,
        vram_budget_bytes: budget,
        notes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nano_core::{GpuVendor, ModelFormat, ModelId, ModelSource};

    const MIB: u64 = 1024 * 1024;

    fn spec() -> ModelSpec {
        ModelSpec {
            id: ModelId::new("m"),
            display_name: "m".into(),
            format: ModelFormat::Gguf,
            source: ModelSource::Local { path: "/m.gguf".into() },
            sha256: None,
            size_bytes: Some(1000 * MIB),
            architecture: None,
            quantization: None,
            parameters: None,
            context_length: None,
            n_layers: Some(20),
            kv_bytes_per_token: None,
            tier: None,
            capabilities: vec![],
            license: None,
            projector: None,
        }
    }

    fn fp() -> Footprint {
        Footprint { weights_bytes: 1000 * MIB, kv_bytes: 200 * MIB, compute_bytes: 100 * MIB, ..Default::default() }
    }

    fn snap(gpus: Vec<GpuInfo>) -> ResourceSnapshot {
        ResourceSnapshot { gpus, ..Default::default() }
    }

    fn cuda(free_mib: u64) -> GpuInfo {
        GpuInfo {
            index: 0,
            vendor: GpuVendor::Nvidia,
            name: "Synthetic GPU".into(),
            vram_total_bytes: Some(free_mib * MIB),
            vram_free_bytes: Some(free_mib * MIB),
            apis: vec![GpuApi::Cuda],
        }
    }

    #[test]
    fn auto_without_gpu_is_cpu() {
        let c = select(DevicePreference::Auto, None, &[GpuApi::Cuda], &snap(vec![]), None, &spec(), &fp()).unwrap();
        assert_eq!(c.device, "cpu");
        assert_eq!(c.gpu_layers, 0);
        assert!(c.notes[0].message.contains("no GPU detected"));
    }

    #[test]
    fn auto_with_gpu_but_cpu_build_is_cpu() {
        let c = select(DevicePreference::Auto, None, &[], &snap(vec![cuda(8000)]), None, &spec(), &fp()).unwrap();
        assert_eq!(c.device, "cpu");
        assert!(c.notes[0].message.contains("CPU-only"));
    }

    #[test]
    fn auto_full_and_partial_offload() {
        let full = select(DevicePreference::Auto, None, &[GpuApi::Cuda], &snap(vec![cuda(8000)]), None, &spec(), &fp())
            .unwrap();
        assert_eq!(full.device, "cuda:0");
        assert_eq!(full.gpu_layers, 20);
        assert!(full.notes.iter().any(|n| n.message.contains("not hardware-tested")));
        // Limit VRAM to 256 MiB reserve + 5 layers × 60 MiB.
        let part = select(
            DevicePreference::Auto,
            None,
            &[GpuApi::Cuda],
            &snap(vec![cuda(8000)]),
            Some(256 + 300),
            &spec(),
            &fp(),
        )
        .unwrap();
        assert_eq!(part.gpu_layers, 5);
        assert!(part.notes.iter().any(|n| n.message.contains("partial offload")));
        // Too little VRAM: Auto falls back to CPU.
        let none = select(DevicePreference::Auto, None, &[GpuApi::Cuda], &snap(vec![cuda(200)]), None, &spec(), &fp())
            .unwrap();
        assert_eq!(none.device, "cpu");
    }

    #[test]
    fn explicit_gpu_never_falls_back() {
        let e = select(DevicePreference::Gpu(0), None, &[GpuApi::Cuda], &snap(vec![]), None, &spec(), &fp());
        assert!(matches!(e, Err(NanoError::Unsupported(_))));
        let e = select(DevicePreference::Gpu(0), None, &[], &snap(vec![cuda(8000)]), None, &spec(), &fp());
        assert!(matches!(e, Err(NanoError::Unsupported(_))));
        let e = select(DevicePreference::Gpu(0), None, &[GpuApi::Cuda], &snap(vec![cuda(100)]), None, &spec(), &fp());
        assert!(matches!(e, Err(NanoError::ResourceExhausted(_))));
        let ok =
            select(DevicePreference::Gpu(0), Some(4), &[GpuApi::Cuda], &snap(vec![cuda(8000)]), None, &spec(), &fp())
                .unwrap();
        assert_eq!(ok.gpu_layers, 4);
    }

    #[test]
    fn forced_cpu_and_zero_layers() {
        let c = select(DevicePreference::Cpu, None, &[GpuApi::Cuda], &snap(vec![cuda(8000)]), None, &spec(), &fp())
            .unwrap();
        assert_eq!(c.device, "cpu");
        let z = select(DevicePreference::Auto, Some(0), &[GpuApi::Cuda], &snap(vec![cuda(8000)]), None, &spec(), &fp())
            .unwrap();
        assert_eq!(z.device, "cpu");
    }
}
