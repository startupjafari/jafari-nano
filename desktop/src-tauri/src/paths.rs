//! Where the daemon lives on this machine: data directory (`daemon.json`), the user's
//! config file, the configured port and CORS origins, and the `jafari-nano` binary.
//!
//! Mirrors `nano_core::config` (`default_data_dir`, `default_config_path`, the
//! `JAFARI_NANO_<SECTION>__<KEY>` env overrides) without linking it: the Desktop shell
//! depends on no engine crate. Only the handful of keys needed to find the daemon are
//! read; the daemon itself remains the authority on its configuration.

use serde::Deserialize;
use std::ffi::OsString;
use std::path::{Path, PathBuf};

/// `nano_core::config::DEFAULT_API_PORT`.
pub const DEFAULT_API_PORT: u16 = 8690;
pub const DAEMON_FILE: &str = "daemon.json";
pub const BIN_ENV: &str = "JAFARI_NANO_BIN";

/// Environment access, injectable for tests.
pub trait Env {
    fn var(&self, key: &str) -> Option<OsString>;
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ProcessEnv;

impl Env for ProcessEnv {
    fn var(&self, key: &str) -> Option<OsString> {
        std::env::var_os(key).filter(|v| !v.is_empty())
    }
}

/// Platform base dir, as in `nano_core::config::platform_dir`.
fn platform_dir(env: &dyn Env, xdg_var: &str, home_rel: &str) -> PathBuf {
    let base = if cfg!(windows) {
        env.var("APPDATA").map(PathBuf::from)
    } else if cfg!(target_os = "macos") {
        env.var("HOME").map(|h| PathBuf::from(h).join("Library/Application Support"))
    } else {
        env.var(xdg_var).map(PathBuf::from).or_else(|| env.var("HOME").map(|h| PathBuf::from(h).join(home_rel)))
    };
    base.unwrap_or_else(|| PathBuf::from(".")).join("jafari-nano")
}

pub fn default_data_dir(env: &dyn Env) -> PathBuf {
    platform_dir(env, "XDG_DATA_HOME", ".local/share")
}

pub fn default_config_path(env: &dyn Env) -> PathBuf {
    platform_dir(env, "XDG_CONFIG_HOME", ".config").join("config.toml")
}

/// The few config keys the shell needs. Unknown keys are ignored (the daemon validates).
#[derive(Debug, Default, Deserialize)]
pub struct ConfigSubset {
    #[serde(default)]
    pub engine: EngineSubset,
    #[serde(default)]
    pub api: ApiSubset,
}

#[derive(Debug, Default, Deserialize)]
pub struct EngineSubset {
    pub data_dir: Option<PathBuf>,
}

#[derive(Debug, Default, Deserialize)]
pub struct ApiSubset {
    pub port: Option<u16>,
    pub cors_origins: Option<Vec<String>>,
}

/// Read the default config file; a missing or unreadable file gives defaults (the daemon
/// reports config errors itself when it starts).
pub fn read_config(env: &dyn Env) -> ConfigSubset {
    std::fs::read_to_string(default_config_path(env))
        .ok()
        .and_then(|raw| toml::from_str::<ConfigSubset>(&raw).ok())
        .unwrap_or_default()
}

/// Effective data dir: env override → config file → platform default.
pub fn data_dir(env: &dyn Env, cfg: &ConfigSubset) -> PathBuf {
    env.var("JAFARI_NANO_ENGINE__DATA_DIR")
        .map(PathBuf::from)
        .or_else(|| cfg.engine.data_dir.clone())
        .unwrap_or_else(|| default_data_dir(env))
}

/// Effective API port: env override → config file → default.
pub fn api_port(env: &dyn Env, cfg: &ConfigSubset) -> u16 {
    env.var("JAFARI_NANO_API__PORT")
        .and_then(|v| v.to_str().and_then(|s| s.trim().parse().ok()))
        .or(cfg.api.port)
        .unwrap_or(DEFAULT_API_PORT)
}

/// Origins of the Desktop webview: the Tauri custom protocol (Linux, macOS) and its
/// Windows form; in debug builds also the Vite dev server.
pub fn desktop_origins() -> Vec<String> {
    let mut v = vec!["tauri://localhost".to_string(), "http://tauri.localhost".to_string()];
    if cfg!(debug_assertions) {
        v.push("http://localhost:1430".to_string());
        v.push("http://127.0.0.1:1430".to_string());
    }
    v
}

/// `api.cors_origins` for a sidecar: the user's configured origins plus the Desktop's,
/// as a TOML array for `JAFARI_NANO_API__CORS_ORIGINS` (the env layer replaces lists).
pub fn cors_env_value(cfg: &ConfigSubset) -> String {
    let mut all: Vec<String> = cfg.api.cors_origins.clone().unwrap_or_default();
    for o in desktop_origins() {
        if !all.contains(&o) {
            all.push(o);
        }
    }
    let items: Vec<String> = all.iter().map(|o| toml::Value::String(o.clone()).to_string()).collect();
    format!("[{}]", items.join(", "))
}

fn exe_name(stem: &str) -> String {
    if cfg!(windows) { format!("{stem}.exe") } else { stem.to_string() }
}

fn is_file(p: &Path) -> bool {
    p.metadata().map(|m| m.is_file()).unwrap_or(false)
}

/// Find the `jafari-nano` binary:
/// 1. `JAFARI_NANO_BIN`;
/// 2. next to the Desktop executable (`jafari-nano`, or the Tauri sidecar name
///    `jafari-nano-<target triple>` before bundling);
/// 3. debug builds: the repository's own `target/{debug,release}` (development);
/// 4. `PATH`.
pub fn find_binary(env: &dyn Env, current_exe: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = env.var(BIN_ENV).map(PathBuf::from) {
        return is_file(&p).then_some(p);
    }
    let name = exe_name("jafari-nano");
    if let Some(dir) = current_exe.and_then(Path::parent) {
        let sidecar = exe_name(&format!("jafari-nano-{}", target_triple()));
        for n in [name.as_str(), sidecar.as_str()] {
            let p = dir.join(n);
            if is_file(&p) {
                return Some(p);
            }
        }
    }
    if cfg!(debug_assertions) {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        for profile in ["release", "debug"] {
            let p = repo.join("target").join(profile).join(&name);
            if is_file(&p) {
                return Some(p);
            }
        }
    }
    let path = env.var("PATH")?;
    std::env::split_paths(&path).map(|d| d.join(&name)).find(|p| is_file(p))
}

/// The target triple this shell was built for (Tauri's `externalBin` suffix).
pub fn target_triple() -> String {
    let arch = std::env::consts::ARCH;
    match std::env::consts::OS {
        "linux" => format!("{arch}-unknown-linux-gnu"),
        "macos" => format!("{arch}-apple-darwin"),
        "windows" => format!("{arch}-pc-windows-msvc"),
        os => format!("{arch}-unknown-{os}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    struct MapEnv(HashMap<&'static str, String>);

    impl Env for MapEnv {
        fn var(&self, key: &str) -> Option<OsString> {
            self.0.get(key).map(OsString::from)
        }
    }

    fn env(pairs: &[(&'static str, &str)]) -> MapEnv {
        MapEnv(pairs.iter().map(|(k, v)| (*k, v.to_string())).collect())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn data_dir_follows_xdg_then_home() {
        let cfg = ConfigSubset::default();
        assert_eq!(data_dir(&env(&[("XDG_DATA_HOME", "/x")]), &cfg), PathBuf::from("/x/jafari-nano"));
        assert_eq!(data_dir(&env(&[("HOME", "/h")]), &cfg), PathBuf::from("/h/.local/share/jafari-nano"));
        assert_eq!(default_config_path(&env(&[("HOME", "/h")])), PathBuf::from("/h/.config/jafari-nano/config.toml"));
    }

    #[test]
    fn data_dir_env_beats_config_beats_default() {
        let cfg: ConfigSubset = toml::from_str("[engine]\ndata_dir = \"/cfg\"").unwrap();
        assert_eq!(data_dir(&env(&[("HOME", "/h")]), &cfg), PathBuf::from("/cfg"));
        assert_eq!(data_dir(&env(&[("JAFARI_NANO_ENGINE__DATA_DIR", "/env")]), &cfg), PathBuf::from("/env"));
    }

    #[test]
    fn config_subset_ignores_unknown_keys() {
        let cfg: ConfigSubset = toml::from_str(
            "[api]\nport = 9100\nbind = \"127.0.0.1\"\n[router]\nx = 1\n[engine]\nresource_profile = \"balanced\"",
        )
        .unwrap();
        assert_eq!(cfg.api.port, Some(9100));
        assert_eq!(api_port(&env(&[]), &cfg), 9100);
        assert_eq!(api_port(&env(&[("JAFARI_NANO_API__PORT", "9200")]), &cfg), 9200);
        assert_eq!(api_port(&env(&[]), &ConfigSubset::default()), DEFAULT_API_PORT);
    }

    #[test]
    fn cors_value_is_a_toml_array_with_user_origins_kept() {
        let cfg: ConfigSubset = toml::from_str("[api]\ncors_origins = [\"http://example.test\"]").unwrap();
        let v = cors_env_value(&cfg);
        let parsed: toml::Table = toml::from_str(&format!("v = {v}")).unwrap();
        let list: Vec<String> =
            parsed["v"].as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect();
        assert_eq!(list[0], "http://example.test");
        assert!(list.contains(&"tauri://localhost".to_string()));
        assert!(list.contains(&"http://tauri.localhost".to_string()));
    }

    #[test]
    fn binary_env_override_must_exist() {
        let dir = tempfile::tempdir().unwrap();
        let bin = dir.path().join("jafari-nano-custom");
        std::fs::write(&bin, b"").unwrap();
        let e = env(&[(BIN_ENV, bin.to_str().unwrap())]);
        assert_eq!(find_binary(&e, None), Some(bin));
        let e = env(&[(BIN_ENV, "/definitely/not/here")]);
        assert_eq!(find_binary(&e, None), None);
    }

    #[test]
    fn binary_next_to_the_desktop_exe_wins_over_path() {
        let dir = tempfile::tempdir().unwrap();
        let exe = dir.path().join("jafari-nano-desktop");
        let side = dir.path().join(exe_name(&format!("jafari-nano-{}", target_triple())));
        std::fs::write(&side, b"").unwrap();
        let other = tempfile::tempdir().unwrap();
        std::fs::write(other.path().join(exe_name("jafari-nano")), b"").unwrap();
        let e = env(&[("PATH", other.path().to_str().unwrap())]);
        assert_eq!(find_binary(&e, Some(&exe)), Some(side));
    }
}
