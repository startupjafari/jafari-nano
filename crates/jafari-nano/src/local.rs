//! In-process services for client commands when no daemon is running.

use nano_api::{PinnedModelEngine, Services, ServicesOptions};
use nano_core::{NanoConfig, NanoResult};
use nano_infer::{ManagerConfig, ModelManager, ModelRegistry};
use std::path::PathBuf;
use std::sync::Arc;

/// `jafari-nano __pdf-worker`: PDF extraction runs in a child process of this binary
/// (address-space and CPU limits, a crash cannot take the daemon down).
pub fn pdf_worker() -> Option<(PathBuf, Vec<String>)> {
    std::env::current_exe().ok().map(|p| (p, vec!["__pdf-worker".to_string()]))
}

/// Full services (inference backend probed, Phase 6 orchestrator attached). Loads no model
/// by itself.
pub fn services(cfg: NanoConfig) -> NanoResult<Arc<Services>> {
    services_with(cfg, None)
}

/// [`services`] with the config origin (file, value sources, CLI flags) that the daemon
/// reports at `GET /api/v1/config`.
pub fn services_with(cfg: NanoConfig, origin: Option<nano_api::admin::ConfigOrigin>) -> NanoResult<Arc<Services>> {
    let pdf = nano_api::pdf_from_config(&cfg, pdf_worker());
    let opts = ServicesOptions { pdf: Some(pdf), config_origin: origin, ..Default::default() };
    let s = Arc::new(Services::open(cfg, opts)?);
    if let Err(e) = nano_api::attach_orchestrator(&s) {
        // Pinned models keep working; `auto` answers `unsupported` and `/ready` shows
        // `router: false` (see nano_api::engine).
        tracing::error!(error = %e, "cannot build the Nano engine; serving pinned models only");
        s.set_engine(Arc::new(PinnedModelEngine::fallback(s.models.clone(), e.to_string())))?;
    }
    Ok(s)
}

/// Registry-only manager (no backend): listing and compatibility without probing llama.cpp.
pub fn registry_manager(cfg: &NanoConfig) -> NanoResult<ModelManager> {
    let (_, limits) = cfg.effective_limits(nano_resources::detect().hardware_profile());
    let registry =
        Arc::new(ModelRegistry::open(&cfg.db_path(), &cfg.models_dir(), &nano_api::services::library_dirs(cfg))?);
    Ok(ModelManager::builder(ManagerConfig::from_config(cfg, limits), registry).build())
}

pub fn to_json<T: serde::Serialize>(v: &T) -> NanoResult<serde_json::Value> {
    serde_json::to_value(v).map_err(|e| nano_core::NanoError::Internal(format!("serialize: {e}")))
}
