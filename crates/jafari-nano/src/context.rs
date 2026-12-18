//! Per-invocation context: the loaded config (or why it failed), lazily detected
//! resources, and the hardware/resource profile resolution shared by commands.

use crate::cli::GlobalArgs;
use crate::err;
use crate::i18n::catalog::config as m;
use nano_core::config::default_config_path;
use nano_core::{HardwareProfile, LoadedConfig, NanoConfig, NanoError, NanoResult, ProfileLimits, ResourceProfile};
use nano_resources::ResourceReport;
use serde::Serialize;
use std::cell::OnceCell;
use std::path::{Path, PathBuf};

/// Config files are small; anything bigger is a mistake (or `/dev/zero`).
const MAX_CONFIG_BYTES: u64 = 1024 * 1024;

#[derive(Debug)]
pub struct Context {
    pub json: bool,
    /// Value of `--config`, if given.
    config_flag: Option<PathBuf>,
    config: Result<LoadedConfig, NanoError>,
    resources: OnceCell<ResourceReport>,
}

impl Context {
    pub fn new(global: &GlobalArgs) -> Self {
        let config = resolve_config_path(global.config.as_deref()).and_then(|p| NanoConfig::load(p.as_deref()));
        Context { json: global.json, config_flag: global.config.clone(), config, resources: OnceCell::new() }
    }

    pub fn config_flag(&self) -> Option<&Path> {
        self.config_flag.as_deref()
    }

    /// The effective config, or the load error (config errors name the field).
    pub fn config(&self) -> NanoResult<&LoadedConfig> {
        self.config.as_ref().map_err(clone_error)
    }

    pub fn config_opt(&self) -> Option<&LoadedConfig> {
        self.config.as_ref().ok()
    }

    /// Detected once per invocation.
    pub fn resources(&self) -> &ResourceReport {
        self.resources.get_or_init(nano_resources::detect_report)
    }

    pub fn profile(&self) -> NanoResult<ProfileSummary> {
        Ok(ProfileSummary::resolve(&self.config()?.config, self.resources()))
    }
}

/// `--config` must name an existing regular file of sane size; without it the default
/// path is used only if it exists.
pub fn resolve_config_path(explicit: Option<&Path>) -> NanoResult<Option<PathBuf>> {
    match explicit {
        Some(p) => check_config_file(p, "--config").map(|()| Some(p.to_path_buf())),
        None => {
            let p = default_config_path();
            if p.exists() {
                check_config_file(&p, "<file>")?;
                Ok(Some(p))
            } else {
                Ok(None)
            }
        }
    }
}

pub fn check_config_file(path: &Path, field: &str) -> NanoResult<()> {
    let meta = std::fs::metadata(path)
        .map_err(|e| NanoError::config(field, err!(m::CANNOT_READ, path = path.display(), error = e)))?;
    if !meta.is_file() {
        return Err(NanoError::config(field, err!(m::NOT_REGULAR, path = path.display())));
    }
    if meta.len() > MAX_CONFIG_BYTES {
        return Err(NanoError::config(
            field,
            err!(m::TOO_BIG, path = path.display(), size = meta.len(), max = MAX_CONFIG_BYTES),
        ));
    }
    Ok(())
}

/// `NanoError` is not `Clone`. Config loading only produces `Config` and `Internal`
/// errors; anything else is carried over by message.
fn clone_error(e: &NanoError) -> NanoError {
    match e {
        NanoError::Config { field, message } => NanoError::config(field.clone(), message.clone()),
        other => NanoError::Internal(other.to_string()),
    }
}

/// Device class and effective limits (detected or configured class + resource policy).
#[derive(Debug, Clone, Serialize)]
pub struct ProfileSummary {
    /// Classified from the effective limits of this process.
    pub detected: HardwareProfile,
    /// `engine.hardware_profile`, if set.
    pub configured: Option<HardwareProfile>,
    pub effective: HardwareProfile,
    pub resource_profile: ResourceProfile,
    pub limits: ProfileLimits,
    /// RAM capacity used for classification: min(host RAM, cgroup limit).
    pub classified_ram_bytes: Option<u64>,
    pub usable_cores: f32,
    /// RAM could not be detected; `detected` is the conservative fallback (A1).
    pub ram_unknown: bool,
}

impl ProfileSummary {
    pub fn resolve(config: &NanoConfig, res: &ResourceReport) -> Self {
        let detected = res.hardware_profile();
        let (effective, limits) = config.effective_limits(detected);
        ProfileSummary {
            detected,
            configured: config.engine.hardware_profile,
            effective,
            resource_profile: config.engine.resource_profile,
            limits,
            classified_ram_bytes: res.effective_ram_bytes(),
            usable_cores: res.snapshot.usable_cores(),
            ram_unknown: res.effective_ram_bytes().is_none(),
        }
    }
}

/// Inference threads: `resources.threads` or the TD-014 default.
pub fn effective_threads(config: &NanoConfig, res: &ResourceReport) -> (u32, bool) {
    match config.resources.threads {
        Some(t) => (t, true),
        None => (res.snapshot.default_threads(), false),
    }
}

/// Short labels used in human output.
pub fn profile_label(p: HardwareProfile) -> &'static str {
    match p {
        HardwareProfile::A1 => "A1 (1 vCPU / 2 GB)",
        HardwareProfile::A => "A (2 vCPU / 2 GB)",
        HardwareProfile::B => "B (4 vCPU / 4 GB)",
        HardwareProfile::C => "C (8 GB)",
        HardwareProfile::D => "D (16 GB+)",
    }
}

pub fn resource_profile_label(p: ResourceProfile) -> &'static str {
    match p {
        ResourceProfile::LowResource => "low_resource",
        ResourceProfile::Balanced => "balanced",
        ResourceProfile::Performance => "performance",
        ResourceProfile::Custom => "custom",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_file_checks() {
        let dir = tempfile::tempdir().unwrap();
        let e = check_config_file(&dir.path().join("missing.toml"), "--config").unwrap_err();
        assert_eq!(e.code(), "config_invalid");
        assert!(e.to_string().contains("--config"));
        let e = check_config_file(dir.path(), "--config").unwrap_err();
        assert!(e.to_string().contains("not a regular file"));
        let big = dir.path().join("big.toml");
        std::fs::write(&big, vec![b'#'; (MAX_CONFIG_BYTES + 1) as usize]).unwrap();
        assert!(check_config_file(&big, "--config").unwrap_err().to_string().contains("limited"));
        let ok = dir.path().join("ok.toml");
        std::fs::write(&ok, "[api]\nport = 9000\n").unwrap();
        check_config_file(&ok, "--config").unwrap();
    }

    #[test]
    fn configured_profile_overrides_detected() {
        let res = nano_resources::detect_report();
        let mut cfg = NanoConfig::default();
        cfg.engine.hardware_profile = Some(HardwareProfile::A);
        let p = ProfileSummary::resolve(&cfg, &res);
        assert_eq!(p.effective, HardwareProfile::A);
        assert_eq!(p.limits.ram_budget_mb, 1400);
        assert_eq!(p.detected, res.hardware_profile());
    }
}
