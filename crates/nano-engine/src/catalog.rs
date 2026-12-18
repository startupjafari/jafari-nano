//! The planner's view of installed models (`nano_router::ModelCatalog`) over the Model
//! Registry/Manager and the `inference.models_by_*` config (ARCHITECTURE §6.6).
//!
//! Model choice for `(class, tier)`, in order:
//! 1. the client's pinned model;
//! 2. `inference.models_by_class[class]` when that model is of the requested tier;
//! 3. `inference.models_by_tier[tier]`;
//! 4. `inference.default_model` when it is of the requested tier;
//! 5. any installed model whose registry tier (explicit, else derived from the parameter
//!    count) is the requested tier — preferring loaded models, then the id order.
//!
//! The tier always comes from the registry, never from the file size alone.

use nano_core::config::InferenceConfig;
use nano_core::{Capability, ModelId, ModelState, NeuralTier, TaskClass};
use nano_infer::registry::tier_for;
use nano_infer::{ModelManager, ModelRecord};
use nano_router::{CatalogModel, ModelCatalog};

#[derive(Debug, Clone)]
pub struct ManagerCatalog {
    manager: ModelManager,
    cfg: InferenceConfig,
}

/// Registry tier of a record: explicit, else from the parameter count.
pub fn record_tier(rec: &ModelRecord) -> Option<NeuralTier> {
    rec.spec.tier.or_else(|| rec.spec.parameters.and_then(tier_for))
}

/// A generative model in a runnable state, license aside.
fn runnable(rec: &ModelRecord) -> bool {
    let generative =
        rec.spec.capabilities.is_empty() || rec.spec.has(Capability::Chat) || rec.spec.has(Capability::Completion);
    // Safetensors / .jng models run on the Jafari runtime when it accepted them at
    // registration (capabilities set); the ones it refused are never routed to.
    generative
        && !rec.spec.runtime_pending()
        && !matches!(
            rec.state,
            ModelState::Error(_) | ModelState::NotInstalled | ModelState::Downloading { .. } | ModelState::Verifying
        )
}

fn usable(rec: &ModelRecord) -> bool {
    runnable(rec) && rec.check_license().is_ok()
}

impl ManagerCatalog {
    pub fn new(manager: ModelManager, cfg: InferenceConfig) -> Self {
        ManagerCatalog { manager, cfg }
    }

    fn record(&self, id: &str) -> Option<ModelRecord> {
        self.manager.registry().get(&ModelId::new(id)).ok().filter(usable)
    }

    fn describe(&self, rec: &ModelRecord) -> Option<CatalogModel> {
        let tier = record_tier(rec)?;
        let report = self.manager.compatibility(&rec.spec.id).ok()?;
        let loaded = self.manager.loaded().iter().any(|l| l.id == rec.spec.id);
        Some(CatalogModel { id: rec.spec.id.clone(), tier, ram_bytes: report.required_ram_bytes, loaded })
    }

    fn of_tier(&self, id: Option<&String>, tier: NeuralTier) -> Option<CatalogModel> {
        let rec = self.record(id?)?;
        (record_tier(&rec) == Some(tier)).then(|| self.describe(&rec)).flatten()
    }

    /// Model id for a tier without a class (steps that carry no model).
    pub fn model_for_tier(&self, tier: NeuralTier) -> Option<ModelId> {
        self.pick(None, tier).map(|m| m.id)
    }

    fn pick(&self, class: Option<TaskClass>, tier: NeuralTier) -> Option<CatalogModel> {
        if let Some(c) = class
            && let Some(m) = self.of_tier(self.cfg.models_by_class.get(&c), tier)
        {
            return Some(m);
        }
        if let Some(m) = self.of_tier(self.cfg.models_by_tier.get(&tier), tier) {
            return Some(m);
        }
        if let Some(m) = self.of_tier(self.cfg.default_model.as_ref(), tier) {
            return Some(m);
        }
        let mut candidates: Vec<CatalogModel> = self
            .manager
            .registry()
            .list()
            .ok()?
            .into_iter()
            .filter(|r| usable(r) && record_tier(r) == Some(tier))
            .filter_map(|r| self.describe(&r))
            .collect();
        candidates.sort_by(|a, b| b.loaded.cmp(&a.loaded).then_with(|| a.id.as_str().cmp(b.id.as_str())));
        candidates.into_iter().next()
    }
}

impl ModelCatalog for ManagerCatalog {
    fn model_for(&self, class: TaskClass, tier: NeuralTier, pinned: Option<&ModelId>) -> Option<CatalogModel> {
        if let Some(p) = pinned {
            return self.record(p.as_str()).and_then(|r| self.describe(&r));
        }
        self.pick(Some(class), tier)
    }

    fn reclaimable_bytes(&self, except: &ModelId) -> u64 {
        self.manager
            .loaded()
            .iter()
            .filter(|l| &l.id != except && l.active_generations == 0 && l.leases == 0)
            .map(|l| l.footprint.ram_bytes())
            .sum()
    }

    fn blocked(&self) -> Vec<(ModelId, String)> {
        let records = self.manager.registry().list().unwrap_or_default();
        records
            .into_iter()
            .filter(runnable)
            .filter_map(|r| match r.check_license() {
                Err(nano_core::NanoError::PermissionDenied(why)) => Some((r.spec.id.clone(), why)),
                _ => None,
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nano_core::HardwareProfile;
    use nano_infer::testing::{TinyFamily, tiny_runtime_model};
    use nano_infer::{FixedSnapshot, ImportOptions, ManagerConfig, ModelRegistry};
    use std::sync::Arc;

    /// Safetensors models the Jafari runtime accepted are catalog models like GGUF ones
    /// (pinned and by tier); refused ones stay out.
    #[test]
    fn runnable_safetensors_are_routable_and_refused_ones_are_not() {
        let tmp = tempfile::tempdir().unwrap();
        let ok = tiny_runtime_model(&tmp.path().join("ok"), TinyFamily::Qwen2, 1);
        let bad = tiny_runtime_model(&tmp.path().join("bad"), TinyFamily::Qwen2, 1);
        let cfg_path = bad.join("config.json");
        let mut cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(&cfg_path).unwrap()).unwrap();
        cfg["architectures"] = serde_json::json!(["MixtralForCausalLM"]);
        std::fs::write(&cfg_path, serde_json::to_vec(&cfg).unwrap()).unwrap();
        let reg = Arc::new(ModelRegistry::open_in_memory(&tmp.path().join("models"), &[]).unwrap());
        for (dir, id) in [(&ok, "ok"), (&bad, "bad")] {
            let opts = ImportOptions { id: Some(ModelId::new(id)), ..Default::default() };
            reg.add_local(dir, &opts).unwrap();
        }
        let mut snap = nano_infer::testing::host_snapshot();
        snap.ram_available_bytes = 4 << 30;
        let mgr = ModelManager::builder(ManagerConfig::new(HardwareProfile::C.limits()), reg)
            .snapshots(Arc::new(FixedSnapshot(snap)))
            .build();
        let cat = ManagerCatalog::new(mgr, InferenceConfig::default());
        let pinned = cat.model_for(TaskClass::ChatSimple, NeuralTier::Small, Some(&ModelId::new("ok"))).unwrap();
        assert_eq!(pinned.id.as_str(), "ok");
        assert!(pinned.ram_bytes > 0);
        assert!(cat.model_for(TaskClass::ChatSimple, NeuralTier::Small, Some(&ModelId::new("bad"))).is_none());
        let by_tier = cat.model_for(TaskClass::ChatSimple, NeuralTier::Small, None).unwrap();
        assert_eq!(by_tier.id.as_str(), "ok", "the refused model is never picked");
    }
}
