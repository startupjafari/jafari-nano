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

fn usable(rec: &ModelRecord) -> bool {
    let generative =
        rec.spec.capabilities.is_empty() || rec.spec.has(Capability::Chat) || rec.spec.has(Capability::Completion);
    // Safetensors / .jng models wait for nano-runtime: never route to them yet.
    generative
        && !rec.spec.format.runtime_pending()
        && rec.check_license().is_ok()
        && !matches!(
            rec.state,
            ModelState::Error(_) | ModelState::NotInstalled | ModelState::Downloading { .. } | ModelState::Verifying
        )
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
}
