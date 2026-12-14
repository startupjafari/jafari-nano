//! Adaptive Compute policy (ARCHITECTURE §6.6): quality/cost table, model catalog view and
//! the planner.

pub mod catalog;
pub mod planner;
pub mod table;

pub use catalog::{CatalogModel, ModelCatalog, StaticCatalog};
pub use planner::{
    AdaptivePlanner, COMPOSE_REASON, PlannerSettings, REPLAN_PREFIX, compose_validators, is_numeric, validators_for,
};
pub use table::{PlanOption, QualityCostTable, TableEntry, TableSource};
