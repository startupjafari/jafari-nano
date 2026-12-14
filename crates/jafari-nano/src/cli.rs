//! The clap command tree. Each subcommand's arguments live next to its variant; the
//! implementation lives in `commands/<group>.rs`.

use clap::{ArgAction, Args, Parser, Subcommand};
use std::ffi::OsString;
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

/// `jafari-nano [global flags] serve [serve flags]` parsed without the rest of the tree.
///
/// clap builds the whole command tree before parsing: every subcommand, including the
/// embedded `benchmark` and `optimize` trees. That runs code spread over the whole binary,
/// and a resident daemon would keep those pages mapped for its lifetime (idle RSS,
/// docs/phases/PHASE-11.md §5).
#[derive(Debug, Parser)]
#[command(name = "jafari-nano", disable_help_subcommand = true, disable_help_flag = true, disable_version_flag = true)]
struct ServeCli {
    #[command(flatten)]
    global: GlobalArgs,
    #[command(subcommand)]
    command: ServeOnly,
}

#[derive(Debug, Subcommand)]
enum ServeOnly {
    Serve(ServeArgs),
}

/// Parse the command line. A plain `serve` invocation takes the [`ServeCli`] shortcut;
/// everything else, and anything the shortcut rejects (help, version, typos, other
/// commands), goes through the full tree, so its output and errors are unchanged.
pub fn parse(args: &[OsString]) -> Result<Cli, clap::Error> {
    let help = |a: &OsString| matches!(a.to_str(), Some("-h" | "--help" | "-V" | "--version"));
    if args.iter().skip(1).any(|a| a.to_str() == Some("serve"))
        && !args.iter().any(help)
        && let Ok(ServeCli { global, command: ServeOnly::Serve(serve) }) = ServeCli::try_parse_from(args)
    {
        return Ok(Cli { global, command: Command::Serve(serve) });
    }
    Cli::try_parse_from(args)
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

    /// Run the HTTP API daemon in the foreground (one per data directory).
    Serve(ServeArgs),
    /// Stop the running daemon (SIGTERM, graceful: in-flight requests drain, models unload).
    Stop(StopArgs),
    /// Is a daemon running for this data directory? Address, uptime, loaded models.
    Status,
    /// Model registry: list, add, remove, inspect, load, unload.
    #[command(subcommand)]
    Models(ModelsCommand),
    /// Installed llama.cpp runtimes and the supervisor status.
    #[command(subcommand)]
    Runtimes(RuntimesCommand),
    /// Interactive chat (streaming; Ctrl-C cancels the answer, Ctrl-D or /exit quits).
    Chat(ChatArgs),
    /// Answer one request and exit.
    Run(RunArgs),
    /// Benchmarks: `list`, `run`, `compare`, and every `nano-bench` suite/tool.
    Benchmark(BenchmarkArgs),
    /// Local knowledge base: add documents, list, search.
    #[command(subcommand)]
    Knowledge(KnowledgeCommand),
    /// Cache statistics.
    #[command(subcommand)]
    Cache(StatsCommand),
    /// Session memory statistics.
    #[command(subcommand)]
    Memory(StatsCommand),
    /// Show the log file (`<data_dir>/logs/jafari-nano.log`, needs `logging.to_file`).
    Logs(LogsArgs),
    /// Write a support bundle: doctor, redacted config, daemon status, recent errors.
    Diagnose(DiagnoseArgs),
    /// Performance optimization: recommend, autotune (measured A/B), apply to the overlay.
    #[command(subcommand)]
    Optimize(nano_optimize::OptimizeCommand),
    /// API keys for `api.require_auth` (stored hashed; a key is shown once).
    #[command(subcommand, name = "api-keys")]
    ApiKeys(ApiKeysCommand),
    /// Internal: sandboxed PDF extraction worker (spawned by the knowledge store).
    #[command(name = "__pdf-worker", hide = true)]
    PdfWorker,
}

#[derive(Debug, Args)]
pub struct ServeArgs {
    /// Listen address (default `api.bind`, 127.0.0.1). Non-loopback needs
    /// `api.allow_external = true` and `api.require_auth = true` in the config.
    #[arg(long, value_name = "ADDR")]
    pub bind: Option<String>,
    /// Port (default `api.port`, 8690; 0 = any free port, see daemon.json).
    #[arg(long)]
    pub port: Option<u16>,
}

#[derive(Debug, Args)]
pub struct StopArgs {
    /// Seconds to wait for a graceful exit.
    #[arg(long, default_value_t = 30, value_parser = clap::value_parser!(u64).range(1..=3600))]
    pub timeout: u64,
    /// Kill the daemon (SIGKILL) if it has not exited after --timeout.
    #[arg(long)]
    pub force: bool,
}

#[derive(Debug, Subcommand)]
pub enum ModelsCommand {
    /// Registered models and their state.
    List,
    /// Register a local GGUF file (hashes it; copies into the models dir by default).
    Add(ModelsAddArgs),
    /// Unregister a model (unloads it first when the daemon has it loaded).
    Remove {
        id: String,
        /// Also delete the weights if the registry owns them.
        #[arg(long)]
        delete_file: bool,
    },
    /// Details, license and whether it fits this machine.
    Inspect { id: String },
    /// Load a model in the daemon (needs a running daemon).
    Load { id: String },
    /// Unload a model from the daemon.
    Unload { id: String },
    /// Accept the license of a model that requires it.
    AcceptLicense { id: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum ImportModeArg {
    Copy,
    Hardlink,
    Move,
    InPlace,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum TierArg {
    Small,
    Standard,
    Deep,
}

#[derive(Debug, Args)]
pub struct ModelsAddArgs {
    pub path: PathBuf,
    /// Registry id (default: from the file name).
    #[arg(long)]
    pub id: Option<String>,
    #[arg(long, value_enum, default_value_t = ImportModeArg::Copy)]
    pub mode: ImportModeArg,
    /// Expected SHA-256; the import fails on mismatch.
    #[arg(long)]
    pub sha256: Option<String>,
    #[arg(long)]
    pub name: Option<String>,
    /// Neural tier the router may use it for.
    #[arg(long, value_enum)]
    pub tier: Option<TierArg>,
}

#[derive(Debug, Subcommand)]
pub enum RuntimesCommand {
    /// llama.cpp builds under `inference.runtime_dir`.
    List,
    /// Active runtime, supervisor counters, loaded models.
    Status,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum ModeArg {
    Fast,
    Standard,
    Deep,
}

/// Options shared by `run` and `chat`.
#[derive(Debug, Args)]
pub struct GenArgs {
    /// Quality/cost mode (default `engine.default_mode`).
    #[arg(long, value_enum)]
    pub mode: Option<ModeArg>,
    /// Pin a registered model instead of letting the router choose (`auto`).
    #[arg(long)]
    pub model: Option<String>,
    /// Cap on generated tokens.
    #[arg(long)]
    pub max_tokens: Option<u32>,
    /// Knowledge collections to answer from (retrieval routes).
    #[arg(long = "collection", value_name = "NAME")]
    pub collections: Vec<String>,
    /// Never use the daemon; run in this process.
    #[arg(long)]
    pub local: bool,
}

#[derive(Debug, Args)]
pub struct RunArgs {
    /// The request text.
    pub text: String,
    #[command(flatten)]
    pub gen_args: GenArgs,
    /// Print tokens as they are generated.
    #[arg(long)]
    pub stream: bool,
    /// Also show how the answer was produced: route, executor, model, decision, stats.
    #[arg(long)]
    pub explain: bool,
}

#[derive(Debug, Args)]
pub struct ChatArgs {
    #[command(flatten)]
    pub gen_args: GenArgs,
    /// System prompt.
    #[arg(long)]
    pub system: Option<String>,
}

#[derive(Debug, Args)]
#[command(disable_help_flag = true)]
pub struct BenchmarkArgs {
    /// `list [--limit N] [--full]`, `run <suite> [...]`, `compare <a> <b> [...]`, or any
    /// nano-bench command (`micro`, `runtime`, `service`, `cold-start`, `quality`, `show`,
    /// `env`, `profiles`, `dataset`, `sample`, `rescore`). `benchmark --help` lists them.
    #[arg(trailing_var_arg = true, allow_hyphen_values = true, value_name = "ARGS")]
    pub args: Vec<std::ffi::OsString>,
}

#[derive(Debug, Subcommand)]
pub enum KnowledgeCommand {
    /// Add files or directories (txt, md, html, docx, pdf, ...).
    Add {
        #[arg(required = true)]
        paths: Vec<PathBuf>,
        #[arg(long, default_value = "default")]
        collection: String,
        /// Keep an existing document with the same source name instead of replacing it.
        #[arg(long)]
        no_replace: bool,
    },
    /// Documents and index statistics.
    List {
        #[arg(long)]
        collection: Option<String>,
    },
    /// Search (hybrid BM25 + dense when an embedder is installed).
    Search {
        query: String,
        #[arg(short = 'k', long, default_value_t = 5, value_parser = clap::value_parser!(u32).range(1..=50))]
        k: u32,
        #[arg(long)]
        collection: Option<String>,
    },
}

#[derive(Debug, Subcommand)]
pub enum StatsCommand {
    /// Counters (from the daemon when it runs, else this process' view of the store).
    Stats,
}

#[derive(Debug, Args)]
pub struct LogsArgs {
    /// Number of lines from the end.
    #[arg(short = 'n', long, default_value_t = 100)]
    pub lines: usize,
    /// Keep printing new lines (Ctrl-C to stop).
    #[arg(short, long)]
    pub follow: bool,
}

#[derive(Debug, Args)]
pub struct DiagnoseArgs {
    /// Output file (default `<data_dir>/diagnose-<unix time>.json`).
    #[arg(long, value_name = "PATH")]
    pub out: Option<PathBuf>,
}

#[derive(Debug, Subcommand)]
pub enum ApiKeysCommand {
    /// Create a key; the secret is printed once.
    Create {
        name: String,
        /// Tenant the key's requests belong to (knowledge, jobs are scoped per tenant).
        #[arg(long)]
        tenant: Option<String>,
        /// May manage keys and read logs/config/optimization advice over the API.
        #[arg(long)]
        admin: bool,
    },
    List,
    /// Revoke a key by id (takes effect in a running daemon immediately).
    Revoke {
        id: String,
    },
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

    #[test]
    fn phase11_commands_parse() {
        let cli = Cli::try_parse_from(["jafari-nano", "run", "2+2", "--mode", "fast", "--explain", "--json"]).unwrap();
        assert!(cli.global.json);
        assert!(matches!(cli.command, Command::Run(RunArgs { explain: true, .. })));
        let cli = Cli::try_parse_from(["jafari-nano", "benchmark", "compare", "a.json", "b.json", "--json"]).unwrap();
        match cli.command {
            Command::Benchmark(b) => assert_eq!(b.args.len(), 4, "passthrough keeps every argument"),
            _ => panic!("benchmark"),
        }
        assert!(Cli::try_parse_from(["jafari-nano", "api-keys", "create", "ci"]).is_ok());
        assert!(Cli::try_parse_from(["jafari-nano", "__pdf-worker"]).is_ok());
        assert!(Cli::try_parse_from(["jafari-nano", "serve", "--port", "0"]).is_ok());
        let cli =
            Cli::try_parse_from(["jafari-nano", "--config", "x.toml", "optimize", "recommend", "--json"]).unwrap();
        assert!(cli.global.json && cli.global.config.is_some());
        assert!(matches!(cli.command, Command::Optimize(_)));
    }

    #[test]
    fn serve_shortcut_matches_the_full_tree() {
        ServeCli::command().debug_assert();
        let os = |a: &[&str]| a.iter().map(OsString::from).collect::<Vec<_>>();
        for argv in [
            &["jafari-nano", "serve"][..],
            &["jafari-nano", "serve", "--port", "0", "--json"],
            &["jafari-nano", "--config", "c.toml", "-v", "serve", "--bind", "127.0.0.1"],
            &["jafari-nano", "--log-level", "debug", "serve", "--port", "9"],
        ] {
            let fast = parse(&os(argv)).unwrap();
            let full = Cli::try_parse_from(argv).unwrap();
            assert_eq!(format!("{fast:?}"), format!("{full:?}"), "{argv:?}");
        }
        // Not a plain `serve`: the full tree answers, with its own errors and help.
        for argv in [
            &["jafari-nano", "serve", "--help"][..],
            &["jafari-nano", "serve", "--port", "x"],
            &["jafari-nano", "serve", "--nope"],
            &["jafari-nano", "models", "serve"],
            &["jafari-nano", "-v", "--log-level", "info", "serve"],
        ] {
            let fast = parse(&os(argv)).map(|c| format!("{c:?}")).map_err(|e| e.to_string());
            let full = Cli::try_parse_from(argv).map(|c| format!("{c:?}")).map_err(|e| e.to_string());
            assert_eq!(fast, full, "{argv:?}");
        }
        let cli = parse(&os(&["jafari-nano", "--config", "serve", "info"])).unwrap();
        assert!(matches!(cli.command, Command::Info), "`serve` as a flag value is not the command");
    }
}
