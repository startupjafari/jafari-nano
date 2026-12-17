//! Stage 8: bit allocation, and the repair step of the Quality Guard.
//!
//! The allocator (`nano_genome::allocate`, multiple-choice knapsack: Lagrangian bisection +
//! DP-on-grid seeds + exchange / repair moves) picks one candidate per tensor to minimize
//! `Σ s_t · D_t` — the predicted KL (see [`crate::sensitivity`]) — subject to the true stored
//! bits of the body fitting `body_bits × body_params`.

use crate::candidates::{Candidate, TensorMenu};
use crate::sensitivity::Sensitivities;
use crate::spec::Family;
use nano_core::{NanoError, NanoResult};
use nano_genome::allocate::{BitOption, TensorOptions, allocate};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// The chosen encoding per body tensor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Plan {
    /// How the plan was made (`allocate`, `uniform:<spec>`, `repair N`).
    pub method: String,
    pub choice: BTreeMap<String, String>,
    /// True stored bits of the chosen body encodings / body parameters.
    pub body_bits: f64,
    pub body_bytes: u64,
    /// `Σ s_t · D_t` (predicted mean KL, nats) when sensitivities are known.
    pub predicted_kl: Option<f64>,
}

/// Candidates a profile may use for one tensor.
pub fn allowed<'a>(m: &'a TensorMenu, families: &BTreeSet<Family>, native_only: bool) -> Vec<&'a Candidate> {
    // `native` is re-derived from the spec: menus cached by an older build may carry the
    // flag of a runtime that executed fewer encodings natively.
    let native = |c: &Candidate| c.native || c.spec.runtime_native(m.tensor.cols);
    let v: Vec<&Candidate> =
        m.candidates.iter().filter(|c| families.contains(&c.family) && (!native_only || native(c))).collect();
    if v.is_empty() {
        // Nothing allowed fits this tensor (e.g. native-only and a width no kernel group
        // divides): keep it lossless rather than fail.
        m.candidates.iter().filter(|c| c.family == Family::Lossless).collect()
    } else {
        v
    }
}

fn summarize(
    method: String,
    menus: &[TensorMenu],
    choice: BTreeMap<String, String>,
    sens: Option<&Sensitivities>,
) -> NanoResult<Plan> {
    let (mut bytes, mut numel, mut kl) = (0u64, 0u64, 0f64);
    for m in menus {
        let id =
            choice.get(&m.tensor.name).ok_or_else(|| NanoError::Internal(format!("plan misses {}", m.tensor.name)))?;
        let c = m.get(id).ok_or_else(|| NanoError::Internal(format!("{}: no candidate {id}", m.tensor.name)))?;
        bytes += c.stored_bytes;
        numel += m.tensor.numel();
        if let Some(s) = sens {
            kl += s.get(&m.tensor.name, c.family) * c.out_err;
        }
    }
    Ok(Plan {
        method,
        choice,
        body_bits: bytes as f64 * 8.0 / numel.max(1) as f64,
        body_bytes: bytes,
        predicted_kl: sens.map(|_| kl),
    })
}

/// Predicted mean KL `Σ s_t·D_t` of a choice under `sens`.
pub fn predict(menus: &[TensorMenu], choice: &BTreeMap<String, String>, sens: &Sensitivities) -> NanoResult<f64> {
    Ok(summarize(String::new(), menus, choice.clone(), Some(sens))?.predicted_kl.unwrap_or(0.0))
}

/// The same spec for every tensor (the uniform baselines of the experiments).
pub fn uniform(menus: &[TensorMenu], spec_id: &str, sens: Option<&Sensitivities>) -> NanoResult<Plan> {
    let mut choice = BTreeMap::new();
    for m in menus {
        if m.get(spec_id).is_none() {
            return Err(NanoError::InvalidInput(format!("{}: candidate {spec_id} missing", m.tensor.name)));
        }
        choice.insert(m.tensor.name.clone(), spec_id.to_string());
    }
    summarize(format!("uniform:{spec_id}"), menus, choice, sens)
}

/// Allocate `body_bits` bits per weight (true size) across tensors.
pub fn allocate_plan(
    menus: &[TensorMenu],
    sens: &Sensitivities,
    families: &BTreeSet<Family>,
    native_only: bool,
    body_bits: f64,
) -> NanoResult<Plan> {
    // Sensitivity folded into the distortion: it may differ per codec family.
    let cost = |m: &TensorMenu, c: &Candidate| sens.get(&m.tensor.name, c.family) * c.out_err;
    let mut plan = allocate_by(menus, families, native_only, body_bits, &cost)?;
    plan.predicted_kl = Some(predict(menus, &plan.choice, sens)?);
    Ok(plan)
}

/// Allocation with an arbitrary per-candidate cost (the experiments compare objectives,
/// e.g. weight-space error against predicted KL). `predicted_kl` is left empty.
pub fn allocate_by(
    menus: &[TensorMenu],
    families: &BTreeSet<Family>,
    native_only: bool,
    body_bits: f64,
    cost: &dyn Fn(&TensorMenu, &Candidate) -> f64,
) -> NanoResult<Plan> {
    let mut opts = Vec::with_capacity(menus.len());
    let mut ids = Vec::with_capacity(menus.len());
    let mut numel = 0u64;
    for m in menus {
        let allowed = allowed(m, families, native_only);
        if allowed.is_empty() {
            return Err(NanoError::InvalidInput(format!("{}: no allowed candidate", m.tensor.name)));
        }
        numel += m.tensor.numel();
        opts.push(TensorOptions {
            name: m.tensor.name.clone(),
            sensitivity: 1.0,
            options: allowed.iter().map(|c| BitOption { bits: c.stored_bytes * 8, distortion: cost(m, c) }).collect(),
        });
        ids.push(allowed.iter().map(|c| c.id.clone()).collect::<Vec<_>>());
    }
    let budget = (body_bits * numel as f64).floor() as u64;
    let a = allocate(&opts, budget)?;
    let choice =
        menus.iter().zip(&a.choice).zip(&ids).map(|((m, &k), ids)| (m.tensor.name.clone(), ids[k].clone())).collect();
    summarize(format!("allocate:{body_bits}"), menus, choice, None)
}

/// One repair step (ТЗ-3 §18): the `k` tensors with the largest predicted contribution
/// `s_t · D_t` that can still improve move to the next point of their own rate–distortion
/// front (the cheapest allowed candidate with lower `D`). `None` when nothing can improve.
pub fn repair(
    plan: &Plan,
    menus: &[TensorMenu],
    sens: &Sensitivities,
    families: &BTreeSet<Family>,
    native_only: bool,
    k: usize,
    iteration: usize,
) -> NanoResult<Option<(Plan, Vec<String>)>> {
    let mut ranked: Vec<(f64, &TensorMenu, &Candidate)> = Vec::new();
    for m in menus {
        let Some(cur) = plan.choice.get(&m.tensor.name).and_then(|id| m.get(id)) else { continue };
        let cost = |c: &Candidate| sens.get(&m.tensor.name, c.family) * c.out_err;
        let now = cost(cur);
        let up = allowed(m, families, native_only)
            .into_iter()
            .filter(|c| cost(c) < now && c.stored_bytes >= cur.stored_bytes)
            .min_by(|a, b| a.stored_bytes.cmp(&b.stored_bytes).then(cost(a).total_cmp(&cost(b))));
        if let Some(up) = up {
            ranked.push((now, m, up));
        }
    }
    if ranked.is_empty() {
        return Ok(None);
    }
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut choice = plan.choice.clone();
    let mut changed = Vec::new();
    for (_, m, up) in ranked.into_iter().take(k.max(1)) {
        choice.insert(m.tensor.name.clone(), up.id.clone());
        changed.push(format!("{}: {} → {}", m.tensor.name, plan.choice[&m.tensor.name], up.id));
    }
    Ok(Some((summarize(format!("repair {iteration}"), menus, choice, Some(sens))?, changed)))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::analyze::LinearInfo;
    use crate::spec::Spec;

    /// A synthetic menu: `D = 4^-bits` for rtn bits 2..=8 and lossless.
    pub(crate) fn fake_menus(n: usize) -> Vec<TensorMenu> {
        (0..n)
            .map(|i| {
                let tensor = LinearInfo {
                    name: format!("t{i}"),
                    layer: i,
                    role: "q".into(),
                    group: "attn_in".into(),
                    rows: 64,
                    cols: 64,
                };
                let mut candidates: Vec<Candidate> = (2..=8u8)
                    .map(|b| {
                        let spec = Spec::Rtn { bits: b, group: 64, sym: false };
                        Candidate {
                            id: spec.id(),
                            family: Family::Rtn,
                            spec,
                            codec: "rtn".into(),
                            stored_bytes: 64 * 64 * u64::from(b) / 8,
                            bits: f64::from(b),
                            out_err: 4f64.powi(-i32::from(b)),
                            rel_fro: 2f64.powi(-i32::from(b)),
                            native: false,
                            encode_seconds: 0.0,
                        }
                    })
                    .collect();
                candidates.push(Candidate {
                    spec: Spec::Lossless,
                    id: "lossless".into(),
                    family: Family::Lossless,
                    codec: "lossless-bf16".into(),
                    stored_bytes: 64 * 64 * 11 / 8,
                    bits: 11.0,
                    out_err: 0.0,
                    rel_fro: 0.0,
                    native: false,
                    encode_seconds: 0.0,
                });
                TensorMenu { tensor, candidates, failures: vec![] }
            })
            .collect()
    }

    #[test]
    fn allocation_meets_the_budget_and_prefers_sensitive_tensors() {
        let menus = fake_menus(4);
        let sens = Sensitivities {
            primary: [("t0", 100.0), ("t1", 1.0), ("t2", 1.0), ("t3", 1.0)]
                .into_iter()
                .map(|(k, v)| (k.to_string(), v))
                .collect(),
            by_family: BTreeMap::new(),
        };
        let fams: BTreeSet<Family> = [Family::Rtn].into();
        let p = allocate_plan(&menus, &sens, &fams, false, 4.0).unwrap();
        assert!(p.body_bits <= 4.0 + 1e-9, "{}", p.body_bits);
        let bits = |n: &str| menus[0].get(&p.choice[n]).unwrap().bits;
        assert!(bits("t0") > bits("t1"), "{:?}", p.choice);
        let u = uniform(&menus, "rtn-b4-g64-asym", Some(&sens)).unwrap();
        assert!(p.predicted_kl.unwrap() <= u.predicted_kl.unwrap());
        assert!(uniform(&menus, "nope", None).is_err());
    }

    #[test]
    fn family_sensitivities_change_cross_family_choices() {
        // Two candidates of equal size and output error, different families: a family probe
        // saying GPTQ errors hurt 10× more must steer the choice to RTN.
        let mut menus = fake_menus(1);
        let mut g = menus[0].get("rtn-b4-g64-asym").unwrap().clone();
        g.spec = Spec::Gptq { bits: 4, group: 64, sym: false, rotate: false };
        g.id = g.spec.id();
        g.family = Family::Gptq;
        g.out_err *= 0.5;
        menus[0].candidates.push(g);
        let fams: BTreeSet<Family> = [Family::Rtn, Family::Gptq].into();
        let mut sens = Sensitivities { primary: [("t0".to_string(), 1.0)].into(), by_family: BTreeMap::new() };
        let p = allocate_plan(&menus, &sens, &fams, false, 4.0).unwrap();
        assert_eq!(p.choice["t0"], "gptq-b4-g64-asym");
        sens.by_family.insert(Family::Gptq, [("t0".to_string(), 10.0)].into());
        assert_eq!(sens.get("t0", Family::Gptq), 10.0);
        assert_eq!(sens.get("t0", Family::Rtn), 1.0);
        let p = allocate_plan(&menus, &sens, &fams, false, 4.0).unwrap();
        assert_eq!(p.choice["t0"], "rtn-b4-g64-asym");
    }

    #[test]
    fn repair_raises_the_largest_contributors_until_lossless() {
        let menus = fake_menus(3);
        let sens = Sensitivities {
            primary: (0..3).map(|i| (format!("t{i}"), 1.0 + i as f64)).collect(),
            by_family: BTreeMap::new(),
        };
        let fams: BTreeSet<Family> = [Family::Rtn, Family::Lossless].into();
        let mut p = uniform(&menus, "rtn-b2-g64-asym", Some(&sens)).unwrap();
        let (next, changed) = repair(&p, &menus, &sens, &fams, false, 1, 1).unwrap().unwrap();
        assert_eq!(changed.len(), 1);
        assert!(changed[0].starts_with("t2:"), "{changed:?}");
        assert!(next.body_bits > p.body_bits && next.predicted_kl < p.predicted_kl);
        let mut steps = 0;
        while let Some((n, _)) = repair(&p, &menus, &sens, &fams, false, 3, steps).unwrap() {
            p = n;
            steps += 1;
            assert!(steps < 20);
        }
        assert!(p.choice.values().all(|v| v == "lossless"));
        assert_eq!(p.predicted_kl, Some(0.0));
    }
}
