//! The optimization overlay: a TOML table with the same keys as `config.toml`, loaded by
//! `nano-core` between the config file and the environment
//! (`<data_dir>/optimize/overrides.toml`, [`nano_core::config::overlay_path_for`]).
//!
//! [`apply_overlay`] is the pure function used to validate an overlay before it is written:
//! the merged config must deserialize (unknown keys are rejected) and pass
//! `NanoConfig::validate`.

use nano_core::{NanoConfig, NanoError, NanoResult};

pub type Overlay = toml::Table;

/// File header written above the managed keys.
pub const HEADER: &str = "# Managed by `jafari-nano optimize` (Phase 9). Do not edit by hand:\n\
# every change is journaled in journal.jsonl next to this file;\n\
# `jafari-nano optimize rollback` restores the previous version.\n";

/// `config` with `overlay` merged on top (tables merge recursively, scalars replace).
pub fn apply_overlay(config: &NanoConfig, overlay: &Overlay) -> NanoResult<NanoConfig> {
    let mut tree = toml::Value::try_from(config).map_err(|e| NanoError::Internal(format!("config to TOML: {e}")))?;
    merge(&mut tree, toml::Value::Table(overlay.clone()));
    let merged: NanoConfig =
        tree.try_into().map_err(|e: toml::de::Error| NanoError::config("<overlay>", e.to_string()))?;
    merged.validate()?;
    Ok(merged)
}

fn merge(base: &mut toml::Value, over: toml::Value) {
    match (base, over) {
        (toml::Value::Table(b), toml::Value::Table(o)) => {
            for (k, v) in o {
                match b.get_mut(&k) {
                    Some(existing) if existing.is_table() && v.is_table() => merge(existing, v),
                    _ => {
                        b.insert(k, v);
                    }
                }
            }
        }
        (b, o) => *b = o,
    }
}

/// Set a dotted key (`resources.threads`), creating intermediate tables.
pub fn set_key(overlay: &mut Overlay, dotted: &str, value: toml::Value) -> NanoResult<()> {
    let parts: Vec<&str> = dotted.split('.').collect();
    if parts.iter().any(|p| p.is_empty()) {
        return Err(NanoError::config(dotted, "empty path segment"));
    }
    let mut cur = overlay;
    for part in &parts[..parts.len() - 1] {
        let entry = cur.entry((*part).to_string()).or_insert_with(|| toml::Value::Table(toml::Table::new()));
        let toml::Value::Table(t) = entry else {
            return Err(NanoError::config(dotted, "path goes through a non-table value"));
        };
        cur = t;
    }
    cur.insert(parts[parts.len() - 1].to_string(), value);
    Ok(())
}

/// Read a dotted key.
pub fn get_key<'a>(overlay: &'a Overlay, dotted: &str) -> Option<&'a toml::Value> {
    let mut parts = dotted.split('.');
    let mut cur = overlay.get(parts.next()?)?;
    for p in parts {
        cur = cur.as_table()?.get(p)?;
    }
    Some(cur)
}

/// Value of a dotted key in the effective config, as JSON (for "before" in the journal).
pub fn config_value(config: &NanoConfig, dotted: &str) -> Option<serde_json::Value> {
    let v = serde_json::to_value(config).ok()?;
    let mut cur = &v;
    for p in dotted.split('.') {
        cur = cur.get(p)?;
    }
    (!cur.is_null()).then(|| cur.clone())
}

pub fn parse(raw: &str) -> NanoResult<Overlay> {
    toml::from_str(raw).map_err(|e| NanoError::config("<overlay>", e.to_string()))
}

pub fn render(overlay: &Overlay) -> NanoResult<String> {
    let body = toml::to_string(overlay).map_err(|e| NanoError::Internal(format!("overlay to TOML: {e}")))?;
    Ok(format!("{HEADER}\n{body}"))
}

/// JSON → TOML for a single value (`null` has no TOML form).
pub fn json_to_toml(v: &serde_json::Value) -> NanoResult<toml::Value> {
    if v.is_null() {
        return Err(NanoError::InvalidInput("null cannot be written to the overlay".into()));
    }
    toml::Value::try_from(v).map_err(|e| NanoError::InvalidInput(format!("value {v} has no TOML form: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlay_merges_over_config_and_validates() {
        let base = NanoConfig::default();
        let mut ov = Overlay::new();
        set_key(&mut ov, "resources.threads", toml::Value::Integer(3)).unwrap();
        set_key(&mut ov, "inference.kv_cache_type", toml::Value::String("q8_0".into())).unwrap();
        let c = apply_overlay(&base, &ov).unwrap();
        assert_eq!(c.resources.threads, Some(3));
        assert_eq!(c.inference.kv_cache_type, "q8_0");
        // Untouched values survive.
        assert_eq!(c.api, base.api);
        assert_eq!(get_key(&ov, "resources.threads"), Some(&toml::Value::Integer(3)));
        assert_eq!(config_value(&c, "inference.no_repack"), Some(serde_json::json!(true)));
    }

    #[test]
    fn invalid_or_unknown_keys_are_rejected() {
        let base = NanoConfig::default();
        let mut ov = Overlay::new();
        set_key(&mut ov, "inference.kv_cache_type", toml::Value::String("q4_0".into())).unwrap();
        assert!(apply_overlay(&base, &ov).is_err());
        let mut ov = Overlay::new();
        set_key(&mut ov, "resources.threadz", toml::Value::Integer(2)).unwrap();
        assert!(apply_overlay(&base, &ov).is_err());
        let mut ov = Overlay::new();
        set_key(&mut ov, "resources.threads", toml::Value::Integer(0)).unwrap();
        assert!(apply_overlay(&base, &ov).is_err());
        assert!(set_key(&mut Overlay::new(), "a..b", toml::Value::Integer(1)).is_err());
    }

    #[test]
    fn render_parse_roundtrip_matches_core_loader() {
        let mut ov = Overlay::new();
        set_key(&mut ov, "resources.threads", toml::Value::Integer(3)).unwrap();
        set_key(&mut ov, "inference.no_repack", toml::Value::Boolean(true)).unwrap();
        let text = render(&ov).unwrap();
        assert!(text.starts_with("# Managed by"));
        assert_eq!(parse(&text).unwrap(), ov);
        // The same file through the real core loader.
        let dir = tempfile::tempdir().unwrap();
        let ovp = nano_core::config::overlay_path_for(dir.path());
        std::fs::create_dir_all(ovp.parent().unwrap()).unwrap();
        std::fs::write(&ovp, &text).unwrap();
        let cfg = dir.path().join("c.toml");
        std::fs::write(&cfg, format!("[engine]\ndata_dir = {:?}\n", dir.path().display().to_string())).unwrap();
        let loaded = NanoConfig::load_with_env(Some(&cfg), Vec::<(String, String)>::new()).unwrap();
        assert_eq!(loaded.config.resources.threads, Some(3));
        let pure =
            apply_overlay(&NanoConfig::from_toml_str(&std::fs::read_to_string(&cfg).unwrap()).unwrap(), &ov).unwrap();
        assert_eq!(pure, loaded.config);
    }
}
