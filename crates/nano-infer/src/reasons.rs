//! English catalog of the localizable reasons in compatibility reports
//! ([`nano_core::CompatibilityReport::blocker_details`] / `warning_details`) and device
//! notes. Clients translate by `code`; the English template of a code, rendered with the
//! reason's `params`, gives exactly its `message` (see `nano_core::reason`). Codes
//! `error.<NanoError code>` carry the whole error text in `detail` (template `{detail}`).

#[cfg(any(test, feature = "test-util"))]
use nano_core::ReasonDetail;
#[cfg(any(test, feature = "test-util"))]
use nano_core::reason::{render_template, template_params};

/// Template for every `error.*` code.
pub const ERROR_TEMPLATE: &str = "{detail}";

/// code → English template (fixed texts are their own template).
pub const TEMPLATES: &[(&str, &str)] = &[
    ("compat.format_unsupported", "format {format} is not supported by llama-server (GGUF only)"),
    ("compat.file_missing", "file {path} is missing"),
    ("compat.endpoint_needs_provider", "endpoint models are served by a provider backend"),
    ("compat.architecture_unknown", "architecture unknown (no GGUF metadata); runtime support not checked"),
    ("compat.context_exceeds_trained", "context {context} exceeds the trained context {trained}"),
    ("compat.threads_exceed_cores", "{threads} threads > {cores} physical cores (TD-014: slower on SMT siblings)"),
    ("compat.ram_limit_not_enforced", "ram_limit_bytes is not enforced by this backend (use a cgroup/container limit)"),
    ("compat.license_needs_acceptance", "license `{license}` requires explicit acceptance (TD-004)"),
    ("compat.no_tokenizer", "model metadata has no tokenizer"),
    ("compat.insufficient_ram", "insufficient RAM: needs ~{needed_mib} MiB, {available_mib} MiB available"),
    ("compat.ram_over_80_percent", "model would use more than 80% of available RAM"),
    ("compat.memory_estimated", "memory is an estimate from metadata; refined after the first load"),
    ("compat.mock_insufficient_ram", "insufficient RAM (mock)"),
    ("compat.wrong_provider", "model belongs to provider `{provider}`, not `{backend_provider}`"),
    ("compat.local_needs_llama_server", "local files are served by llama-server"),
    ("compat.remote_disabled", "remote providers are disabled (inference.allow_remote = false)"),
    (
        "compat.remote_leaves_machine",
        "remote provider: requests leave this machine; the request must also allow remote",
    ),
    ("compat.external_memory_unaccounted", "external local server: its memory is not accounted by Nano"),
    ("compat.exceeds_ram_budget", "exceeds the profile RAM budget: needs ~{needed_mib} MiB, budget {budget_mib} MiB"),
    (
        "compat.license_not_accepted",
        "permission denied: model `{model}` is under `{license}`, which requires explicit acceptance (jafari-nano models accept-license {model})",
    ),
    (
        "compat.runtime_disabled",
        "{format} models run on the Jafari runtime, which is disabled here; llama-server needs GGUF",
    ),
    ("compat.estimate_weights_only", "memory estimate is the size of the stored weights only"),
    ("compat.no_chat_template", "no chat template: completion only (send `prompt`)"),
    ("compat.chat_unavailable", "chat unavailable: {error}; completion works"),
    ("compat.context_capped", "context capped at the model's {positions} positions"),
    ("compat.not_runnable", "not runnable on the Jafari runtime: {error}"),
    ("compat.cpu_only_runtime", "the Jafari runtime is CPU-only; the GPU is not used"),
    ("device.no_gpu", "no GPU detected; using CPU"),
    ("device.cpu_only_build", "GPU detected but the runtime build is CPU-only; using CPU"),
    ("device.gpu_api_unsupported", "detected GPU APIs are not supported by the runtime build; using CPU"),
    (
        "device.vram_too_small",
        "GPU {index} ({name}) has too little VRAM budget ({budget_mib} MiB) for any layer; using CPU",
    ),
    ("device.gpu_untested", crate::device::GPU_UNTESTED_NOTE),
    ("device.partial_offload", "partial offload: {layers}/{total} layers on GPU"),
    (
        "jng.native_kernels",
        ".jng weights in RAM ≈ {ram_mib} MiB (file {file_mib} MiB, {bits} bits/param): {count} matrices run natively on the int4/int8 kernels ({formats})",
    ),
    ("jng.decoded_at_load", "{count} matrices are decoded to {formats} at load ({mib} MiB; codecs {codecs})"),
    (
        "jng.decoded_to_floats",
        ".jng weights in RAM ≈ {ram_mib} MiB (file {file_mib} MiB, {bits} bits/param): codecs {codecs} are decoded to floats ({formats}) at load — no memory saving over the source model",
    ),
    (
        "jng.float_weights",
        ".jng weights in RAM ≈ {ram_mib} MiB (file {file_mib} MiB, {bits} bits/param): weights are read as floats (bf16/f32), like the source model",
    ),
];

/// The English template of `code`, if the catalog has one.
pub fn template(code: &str) -> Option<&'static str> {
    if code.starts_with("error.") {
        return Some(ERROR_TEMPLATE);
    }
    TEMPLATES.iter().find(|(c, _)| *c == code).map(|(_, t)| *t)
}

/// Panics unless `r` renders from its catalog template exactly, with every placeholder
/// given (and no extra param).
#[cfg(any(test, feature = "test-util"))]
pub fn assert_reason(r: &ReasonDetail) {
    let t = template(&r.code).unwrap_or_else(|| panic!("no English template for {}", r.code));
    let have: Vec<String> = r.params.keys().cloned().collect();
    assert_eq!(template_params(t), have, "{}: template params vs reason params", r.code);
    assert_eq!(render_template(t, &r.params), r.message, "{}", r.code);
}

/// Panics unless the report's structured lists mirror the string lists and every reason
/// renders from the catalog.
#[cfg(any(test, feature = "test-util"))]
pub fn assert_report(report: &nano_core::CompatibilityReport) {
    assert_eq!(ReasonDetail::messages(&report.blocker_details), report.blockers, "blockers mirror");
    assert_eq!(ReasonDetail::messages(&report.warning_details), report.warnings, "warnings mirror");
    for r in report.blocker_details.iter().chain(&report.warning_details) {
        assert_reason(r);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::{DeviceChoice, select};
    use nano_core::{
        DevicePreference, Footprint, GpuApi, GpuInfo, GpuVendor, ModelFormat, ModelId, ModelSource, ModelSpec,
        NanoError, ResourceSnapshot,
    };

    const MIB: u64 = 1024 * 1024;

    fn gpu(apis: Vec<GpuApi>, free_mib: u64) -> GpuInfo {
        GpuInfo {
            index: 0,
            name: "Test GPU".into(),
            vendor: GpuVendor::Nvidia,
            vram_total_bytes: Some(free_mib * MIB),
            vram_free_bytes: Some(free_mib * MIB),
            apis,
        }
    }

    fn spec() -> ModelSpec {
        ModelSpec {
            id: ModelId::new("m"),
            display_name: "m".into(),
            format: ModelFormat::Gguf,
            source: ModelSource::Local { path: "/m.gguf".into() },
            sha256: None,
            size_bytes: Some(4096 * MIB),
            architecture: None,
            quantization: None,
            parameters: None,
            context_length: None,
            n_layers: Some(32),
            kv_bytes_per_token: None,
            tier: None,
            capabilities: vec![],
            license: None,
            projector: None,
        }
    }

    #[test]
    fn device_notes_render_from_the_catalog() {
        let fp = Footprint { weights_bytes: 4096 * MIB, kv_bytes: 512 * MIB, ..Footprint::default() };
        let snaps = [
            (ResourceSnapshot::default(), vec![GpuApi::Cuda]),
            (ResourceSnapshot { gpus: vec![gpu(vec![GpuApi::Cuda], 8192)], ..Default::default() }, vec![]),
            (
                ResourceSnapshot { gpus: vec![gpu(vec![GpuApi::Vulkan], 8192)], ..Default::default() },
                vec![GpuApi::Cuda],
            ),
            (ResourceSnapshot { gpus: vec![gpu(vec![GpuApi::Cuda], 100)], ..Default::default() }, vec![GpuApi::Cuda]),
            (ResourceSnapshot { gpus: vec![gpu(vec![GpuApi::Cuda], 2048)], ..Default::default() }, vec![GpuApi::Cuda]),
            (ResourceSnapshot { gpus: vec![gpu(vec![GpuApi::Cuda], 65536)], ..Default::default() }, vec![GpuApi::Cuda]),
        ];
        let mut codes = std::collections::BTreeSet::new();
        for (snap, apis) in snaps {
            let c: DeviceChoice = select(DevicePreference::Auto, None, &apis, &snap, None, &spec(), &fp).unwrap();
            for n in &c.notes {
                assert_reason(n);
                codes.insert(n.code.clone());
            }
        }
        for code in [
            "device.no_gpu",
            "device.cpu_only_build",
            "device.gpu_api_unsupported",
            "device.vram_too_small",
            "device.gpu_untested",
            "device.partial_offload",
        ] {
            assert!(codes.contains(code), "{code} not produced: {codes:?}");
        }
    }

    #[test]
    fn llama_reports_render_from_the_catalog() {
        use crate::llama::{LlamaServerBackend, LlamaServerConfig};
        use crate::runtime::RuntimeInfo;
        use nano_core::{InferenceBackend, License};
        let runtime = RuntimeInfo {
            id: "llama-b1".into(),
            dir: "/rt".into(),
            server: "/rt/llama-server".into(),
            bench: None,
            version: None,
            build: Some(1),
            commit: None,
            gpu_apis_built: vec![],
            devices: vec![],
            cpu_variants: vec![],
            probe_error: None,
        };
        let b = LlamaServerBackend::unprobed(LlamaServerConfig::new("/rt"), runtime);
        let mut s = spec();
        s.format = ModelFormat::Safetensors;
        s.context_length = Some(512);
        s.capabilities = vec![nano_core::Capability::Chat];
        s.license = Some(License { spdx: None, name: "Gemma".into(), requires_acceptance: true });
        let mut limits = crate::testing::test_limits(4096);
        limits.threads = 64;
        limits.ram_limit_bytes = Some(1);
        limits.device = DevicePreference::Gpu(3);
        let snap = ResourceSnapshot { physical_cores: 4, ram_available_bytes: 100 * MIB, ..Default::default() };
        let r = b.compatibility(&s, &limits, &snap);
        assert_report(&r);
        let codes: Vec<&str> = r.blocker_details.iter().chain(&r.warning_details).map(|d| d.code.as_str()).collect();
        for c in [
            "compat.format_unsupported",
            "compat.file_missing",
            "error.unsupported",
            "compat.architecture_unknown",
            "compat.context_exceeds_trained",
            "compat.threads_exceed_cores",
            "compat.ram_limit_not_enforced",
            "compat.license_needs_acceptance",
            "compat.no_tokenizer",
            "compat.insufficient_ram",
            "compat.memory_estimated",
        ] {
            assert!(codes.contains(&c), "{c} missing in {codes:?}");
        }
        // Invalid limits are an `error.invalid_input` reason.
        let mut bad = crate::testing::test_limits(4096);
        bad.threads = 0;
        let r = b.compatibility(&spec(), &bad, &ResourceSnapshot::default());
        assert_report(&r);
        assert!(r.blocker_details.iter().any(|d| d.code == "error.invalid_input"), "{:?}", r.blocker_details);
    }

    #[test]
    fn mock_reports_render_from_the_catalog() {
        use crate::mock::{MockBackend, MockConfig};
        use nano_core::InferenceBackend;
        let b = MockBackend::new(MockConfig::default());
        let snap = ResourceSnapshot { ram_available_bytes: 1, ..Default::default() };
        let r = b.compatibility(&spec(), &crate::testing::test_limits(512), &snap);
        assert_report(&r);
        assert_eq!(r.blocker_details[0].code, "compat.mock_insufficient_ram");
    }

    #[test]
    fn error_reasons_use_the_generic_template() {
        assert_reason(&ReasonDetail::from_error(&NanoError::Unsupported("GPU 3 requested but not detected".into())));
    }

    #[test]
    fn catalog_codes_are_unique_and_dotted() {
        let mut seen = std::collections::BTreeSet::new();
        for (c, _) in TEMPLATES {
            assert!(seen.insert(*c), "duplicate {c}");
            assert!(
                c.contains('.')
                    && c.chars().all(|x| x.is_ascii_lowercase() || x == '.' || x == '_' || x.is_ascii_digit()),
                "{c}"
            );
        }
    }
}
