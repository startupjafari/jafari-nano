//! `jafari-nano config show [--sources]` and `config validate [path] [--no-env]`.

use crate::cli::{ConfigCommand, ConfigShowArgs, ConfigValidateArgs};
use crate::context::{Context, check_config_file, resolve_config_path};
use crate::i18n::catalog::{config as m, ui};
use crate::logging::validate_filter;
use crate::output::{Report, Text};
use crate::tr;
use nano_core::config::{ENV_PREFIX, ValueSource};
use nano_core::{LoadedConfig, NanoConfig, NanoError, NanoResult};
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub fn run(ctx: &Context, cmd: &ConfigCommand) -> NanoResult<Report> {
    match cmd {
        ConfigCommand::Show(args) => show(ctx, args),
        ConfigCommand::Validate(args) => validate(ctx, args),
    }
}

/// Paths computed from the config (not stored in it).
#[derive(Debug, Serialize)]
struct Derived {
    data_dir: PathBuf,
    models_dir: PathBuf,
    runtime_dir: PathBuf,
    db_path: PathBuf,
}

impl Derived {
    fn of(c: &NanoConfig) -> Self {
        Derived {
            data_dir: c.data_dir(),
            models_dir: c.models_dir(),
            runtime_dir: c.runtime_dir(),
            db_path: c.db_path(),
        }
    }
}

#[derive(Debug, Serialize)]
struct SourcedValue {
    value: serde_json::Value,
    source: ValueSource,
}

#[derive(Debug, Serialize)]
struct Show<'a> {
    file: Option<&'a Path>,
    config: &'a NanoConfig,
    derived: Derived,
    #[serde(skip_serializing_if = "Option::is_none")]
    sources: Option<BTreeMap<String, SourcedValue>>,
}

fn show(ctx: &Context, args: &ConfigShowArgs) -> NanoResult<Report> {
    let loaded = ctx.config()?;
    let sources = args.sources.then(|| sourced_leaves(loaded)).transpose()?;
    let out =
        Show { file: loaded.file.as_deref(), config: &loaded.config, derived: Derived::of(&loaded.config), sources };

    let mut t = Text::new();
    t.line(tr!(m::SHOW_FILE, file = out.file.map_or_else(|| tr!(m::SHOW_NO_FILE), |p| p.display().to_string())));
    let d = &out.derived;
    t.line(format!("# data_dir = {}", d.data_dir.display()))
        .line(format!("# models_dir = {}", d.models_dir.display()))
        .line(format!("# runtime_dir = {}", d.runtime_dir.display()))
        .line(format!("# db_path = {}", d.db_path.display()))
        .line("");
    match &out.sources {
        Some(map) => {
            let width = map.keys().map(String::len).max().unwrap_or(0);
            for (key, v) in map {
                let value = match &v.value {
                    serde_json::Value::Null => tr!(m::UNSET),
                    other => other.to_string(),
                };
                t.line(format!("{key:<width$} = {value}    # {}", source_label(&v.source)));
            }
        }
        None => {
            let toml = toml::to_string_pretty(&loaded.config)
                .map_err(|e| NanoError::Internal(format!("config not serializable as TOML: {e}")))?;
            t.line(toml.trim_end());
        }
    }
    Report::new(&out, t.finish())
}

fn source_label(s: &ValueSource) -> String {
    match s {
        ValueSource::Default => tr!(m::SOURCE_DEFAULT),
        ValueSource::File(p) => tr!(m::SOURCE_FILE, path = p.display()),
        ValueSource::Env(k) => tr!(m::SOURCE_ENV, name = k),
    }
}

/// Flatten the effective config into dotted leaves, each with its source. `None`
/// values appear as `null` (they are absent from the TOML tree, hence "default").
fn sourced_leaves(loaded: &LoadedConfig) -> NanoResult<BTreeMap<String, SourcedValue>> {
    let tree = serde_json::to_value(&loaded.config).map_err(|e| NanoError::Internal(e.to_string()))?;
    let mut out = BTreeMap::new();
    flatten(&tree, String::new(), &mut |key, value| {
        let source = loaded.sources.get(&key).cloned().unwrap_or(ValueSource::Default);
        out.insert(key, SourcedValue { value, source });
    });
    Ok(out)
}

fn flatten(v: &serde_json::Value, prefix: String, f: &mut dyn FnMut(String, serde_json::Value)) {
    match v {
        serde_json::Value::Object(map) if !map.is_empty() => {
            for (k, child) in map {
                let key = if prefix.is_empty() { k.clone() } else { format!("{prefix}.{k}") };
                flatten(child, key, f);
            }
        }
        leaf => f(prefix, leaf.clone()),
    }
}

#[derive(Debug, Serialize)]
struct Validated {
    valid: bool,
    file: Option<PathBuf>,
    /// `JAFARI_NANO_*` variables applied on top of the file.
    env_overrides: Vec<String>,
}

fn validate(ctx: &Context, args: &ConfigValidateArgs) -> NanoResult<Report> {
    let path = match &args.path {
        Some(p) => {
            check_config_file(p, "<file>")?;
            Some(p.clone())
        }
        // Same resolution as every other command (`--config` or the default path).
        None => resolve_config_path(ctx.config_flag())?,
    };
    let env: Vec<(String, String)> =
        if args.no_env { Vec::new() } else { std::env::vars().filter(|(k, _)| k.starts_with(ENV_PREFIX)).collect() };
    let env_overrides = env.iter().map(|(k, _)| k.clone()).collect();
    let loaded = NanoConfig::load_with_env(path.as_deref(), env)?;
    // nano-core checks that the level is non-empty; the filter syntax is checked here.
    validate_filter(&loaded.config.logging.level).map_err(|e| NanoError::config("logging.level", e))?;

    let out = Validated { valid: true, file: path, env_overrides };
    let human = Text::new()
        .line(tr!(
            m::VALID,
            file = out.file.as_ref().map_or_else(|| tr!(ui::BUILTIN_DEFAULTS), |p| p.display().to_string())
        ))
        .finish();
    Report::new(&out, human)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flatten_keeps_nulls_and_empty_tables() {
        let v = serde_json::json!({"a": {"b": 1, "c": null, "d": {}}, "e": [1, 2]});
        let mut keys = Vec::new();
        flatten(&v, String::new(), &mut |k, _| keys.push(k));
        assert_eq!(keys, vec!["a.b", "a.c", "a.d", "e"]);
    }
}
