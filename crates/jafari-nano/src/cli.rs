//! The clap command tree. Each subcommand's arguments live next to its variant; the
//! implementation lives in `commands/<group>.rs`.

use clap::{ArgAction, Args, Parser, Subcommand};
use std::path::PathBuf;

#[derive(Debug, Parser)]
#[command(
    name = "jafari-nano",
    version,
    about = "Jafari Nano: a CPU-first local AI engine",
    propagate_version = true,
    disable_help_subcommand = true
)]
pub struct Cli {
    #[command(flatten)]
    pub global: GlobalArgs,
    #[command(subcommand)]
    pub command: Command,
}

/// Flags accepted by every command.
#[derive(Debug, Args)]
pub struct GlobalArgs {
    /// Config file. Default: `$XDG_CONFIG_HOME/jafari-nano/config.toml` (platform
    /// equivalent elsewhere) if it exists, otherwise built-in defaults.
    #[arg(long, global = true, value_name = "PATH")]
    pub config: Option<PathBuf>,

    /// Machine-readable JSON on stdout. Errors become `{"error": {...}}`.
    #[arg(long, global = true)]
    pub json: bool,

    /// More logging on stderr: -v = debug, -vv = trace. Overrides `logging.level`.
    #[arg(short, long, global = true, action = ArgAction::Count, conflicts_with = "log_level")]
    pub verbose: u8,

    /// Log filter (tracing env-filter syntax, e.g. `debug` or `info,nano_resources=trace`).
    /// Overrides `logging.level`.
    #[arg(long, global = true, value_name = "FILTER")]
    pub log_level: Option<String>,
}

#[derive(Debug, Subcommand)]
pub enum Command {
    /// Short summary: version, platform, detected hardware profile, effective limits.
    Info,
    /// Version and build information.
    Version,
    /// Show or validate the configuration.
    #[command(subcommand)]
    Config(ConfigCommand),
    /// Check the environment: SIMD, cgroup limits, cores, profile, data dir, llama.cpp runtime.
    Doctor,
    /// Detected hardware and the limits this process really has (cgroup-aware).
    Hardware(HardwareArgs),
}

#[derive(Debug, Subcommand)]
pub enum ConfigCommand {
    /// Print the effective configuration (defaults → file → `JAFARI_NANO_*` env).
    Show(ConfigShowArgs),
    /// Validate a config file (default: the one in use). Errors name the offending field.
    Validate(ConfigValidateArgs),
}

#[derive(Debug, Args)]
pub struct ConfigShowArgs {
    /// Also print where every value came from (default, file, env).
    #[arg(long)]
    pub sources: bool,
}

#[derive(Debug, Args)]
pub struct ConfigValidateArgs {
    /// File to validate instead of the config in use.
    pub path: Option<PathBuf>,
    /// Ignore `JAFARI_NANO_*` environment overrides.
    #[arg(long)]
    pub no_env: bool,
}

#[derive(Debug, Args)]
pub struct HardwareArgs {
    /// Keep sampling this process and its cgroup every SECONDS (Ctrl-C to stop).
    #[arg(long, value_name = "SECONDS", value_parser = clap::value_parser!(u64).range(1..=3600))]
    pub watch: Option<u64>,
    /// Stop after N samples (with --watch).
    #[arg(long, value_name = "N", requires = "watch", value_parser = clap::value_parser!(u64).range(1..))]
    pub count: Option<u64>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    #[test]
    fn clap_tree_is_consistent() {
        Cli::command().debug_assert();
    }

    #[test]
    fn global_flags_work_after_the_subcommand() {
        let cli = Cli::try_parse_from(["jafari-nano", "config", "show", "--sources", "--json"]).unwrap();
        assert!(cli.global.json);
        assert!(matches!(cli.command, Command::Config(ConfigCommand::Show(ConfigShowArgs { sources: true }))));
        assert!(Cli::try_parse_from(["jafari-nano", "-v", "--log-level", "info", "info"]).is_err());
        assert!(Cli::try_parse_from(["jafari-nano", "hardware", "--count", "2"]).is_err(), "--count needs --watch");
    }
}
