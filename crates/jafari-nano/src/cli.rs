//! The clap command tree. Each subcommand's arguments live next to its variant; the
//! implementation lives in `commands/<group>.rs`.

use clap::{ArgAction, Args, CommandFactory, FromArgMatches, Parser, Subcommand};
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
    let matches = crate::i18n::help::localized(Cli::command()).try_get_matches_from(args)?;
    Cli::from_arg_matches(&matches)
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

    /// Language of the human output and help: kk, ru or en. Default: `JAFARI_NANO_LANG`, then
    /// the locale (`LC_ALL`, `LC_MESSAGES`, `LANG`), then en. `--json` is never translated.
    #[arg(long, global = true, value_enum, value_name = "LANG")]
    pub lang: Option<crate::i18n::Lang>,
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
    /// Detected hardware and the limits this process really has (cgroup-aware);
    /// `analyze` for the full report, `recommend <model>` for run settings.
    #[command(args_conflicts_with_subcommands = true)]
    Hardware(HardwareArgs),

    /// Run the HTTP API daemon in the foreground (one per data directory).
    Serve(ServeArgs),
    /// Stop the running daemon (SIGTERM, graceful: in-flight requests drain, models unload).
    Stop(StopArgs),
    /// Is a daemon running for this data directory? Address, uptime, loaded models.
    Status,
    /// MCP server on stdin/stdout for AI clients (Claude Desktop, Claude Code, Cursor):
    /// a bridge to the running daemon's tools, model cards and agents.
    Mcp,
    /// Agents of the running daemon: list, show, run (streamed tool calls and answer), runs;
    /// create, update, delete with an admin key.
    #[command(subcommand)]
    Agents(AgentsCommand),
    /// Model library: list, add, remove, inspect, load, unload, move, rename, clone, export.
    #[command(subcommand)]
    Models(ModelsCommand),
    /// Search a model catalog (Hugging Face, ModelScope, GitHub, local folders).
    Search(SearchArgs),
    /// Download a model through the daemon and register it (license and free space are
    /// checked first; progress until the model is in the library).
    Pull(PullArgs),
    /// Register a local model: a GGUF file, a `.jng` set or a safetensors directory
    /// (same as `models add`).
    Import(ModelsAddArgs),
    /// Downloads of the running daemon: list, pause, resume, cancel, settings.
    #[command(subcommand)]
    Downloads(DownloadsCommand),
    /// License checks and decisions for registered models.
    #[command(subcommand)]
    License(LicenseCommand),
    /// Jafari Neural Genome (.jng) and fusion: inspect, verify, convert, compat, merge.
    #[command(subcommand)]
    Genome(GenomeCommand),
    /// Installed llama.cpp runtimes and the supervisor status.
    #[command(subcommand)]
    Runtimes(RuntimesCommand),
    /// Interactive chat (streaming; Ctrl-C cancels the answer, Ctrl-D or /exit quits).
    Chat(ChatArgs),
    /// Answer one request and exit.
    Run(RunArgs),
    /// Benchmarks: `list`, `run`, `compare`, and every `nano-bench` suite/tool.
    Benchmark(BenchmarkArgs),
    /// Local knowledge base: add documents, list, search, read a whole document.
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
pub enum AgentsCommand {
    /// Agents with their model (or auto), tools and preset flag.
    List,
    /// Full definition of an agent, including its system prompt.
    Show { id: String },
    /// Run an agent: tool calls and results on stderr, the answer on stdout as it is
    /// generated, then steps, finish reason and run id. Ctrl-C cancels the run.
    Run(AgentRunArgs),
    /// Recent runs of an agent (newest first); with a run id, that run's transcript.
    Runs {
        id: String,
        /// Show this run: task, tool calls and results, answer or error.
        run: Option<String>,
        /// Show at most N runs.
        #[arg(long, default_value_t = 20, value_parser = clap::value_parser!(u32).range(1..=50))]
        limit: u32,
    },
    /// Create an agent (admin key).
    Create(AgentCreateArgs),
    /// Change an agent; options not given stay as they are (admin key).
    Update(AgentUpdateArgs),
    /// Delete an agent and its runs (admin key).
    Delete { id: String },
}

#[derive(Debug, Args)]
pub struct AgentRunArgs {
    /// Agent id (`agents list`).
    pub id: String,
    /// The task for the agent.
    pub input: String,
    /// Wait for the finished run and print it at once (`--json` always does).
    #[arg(long)]
    pub no_stream: bool,
}

/// Fields shared by `agents create` and `agents update`.
#[derive(Debug, Args)]
pub struct AgentFields {
    #[arg(long)]
    pub description: Option<String>,
    /// A registered chat model, or `auto` (the daemon picks one at run time).
    #[arg(long)]
    pub model: Option<String>,
    /// System prompt text.
    #[arg(long, conflicts_with = "system_prompt_file")]
    pub system_prompt: Option<String>,
    /// Read the system prompt from a UTF-8 file.
    #[arg(long, value_name = "PATH")]
    pub system_prompt_file: Option<PathBuf>,
    /// Tools the agent may call, comma-separated (`""` = none). See `GET /api/v1/tools`.
    #[arg(long, value_delimiter = ',', num_args = 1)]
    pub tools: Option<Vec<String>>,
    /// Model turns per run, 1-16.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..=16))]
    pub max_steps: Option<u32>,
    /// Sampling temperature, 0-2.
    #[arg(long)]
    pub temperature: Option<f32>,
}

#[derive(Debug, Args)]
pub struct AgentCreateArgs {
    /// Display name.
    pub name: String,
    /// Agent id (`[a-z0-9][a-z0-9_-]*`); default: made from the name.
    #[arg(long)]
    pub id: Option<String>,
    #[command(flatten)]
    pub fields: AgentFields,
}

#[derive(Debug, Args)]
pub struct AgentUpdateArgs {
    pub id: String,
    /// New display name.
    #[arg(long)]
    pub name: Option<String>,
    #[command(flatten)]
    pub fields: AgentFields,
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
    /// Files of a model with sizes and recorded SHA-256.
    Files { id: String },
    /// Origin, license (with the original text) and operations of a model.
    Provenance { id: String },
    /// Change the display name (the id stays).
    Rename { id: String, display_name: String },
    /// Copy the weights to a new model id.
    Clone {
        id: String,
        new_id: String,
        #[arg(long)]
        name: Option<String>,
    },
    /// Move the files to another directory or drive (inside the models dir or
    /// `inference.allowed_dirs`).
    Move { id: String, destination: PathBuf },
    /// Image input of a GGUF model: show, switch on/off, link or unlink its projector.
    Vision {
        id: String,
        /// `on` or `off` (the projector stays linked; off saves its memory).
        #[arg(value_enum)]
        state: Option<OnOffArg>,
        /// Link this vision projector (`mmproj-*.gguf`) in place.
        #[arg(long, value_name = "FILE")]
        mmproj: Option<PathBuf>,
        /// Accept a projector license that differs from the model's.
        #[arg(long)]
        accept_license: bool,
        /// Forget the projector.
        #[arg(long, conflicts_with_all = ["state", "mmproj"])]
        unlink: bool,
        /// With `--unlink`: also delete the projector file if the registry owns it.
        #[arg(long, requires = "unlink")]
        delete_file: bool,
    },
    /// Copy a model out to `<destination>/<id>/`.
    Export {
        id: String,
        destination: PathBuf,
        /// Decode a `.jng` model to safetensors.
        #[arg(long)]
        safetensors: bool,
    },
}

#[derive(Debug, Args)]
pub struct SearchArgs {
    /// Free text (model name).
    pub query: Option<String>,
    /// huggingface, modelscope, github, url, local.
    #[arg(long, default_value = "huggingface")]
    pub source: String,
    #[arg(long)]
    pub author: Option<String>,
    /// Task, e.g. text-generation.
    #[arg(long)]
    pub task: Option<String>,
    /// gguf, safetensors or other.
    #[arg(long)]
    pub format: Option<String>,
    /// downloads, likes or updated.
    #[arg(long)]
    pub sort: Option<String>,
    #[arg(long, default_value_t = 20, value_parser = clap::value_parser!(u32).range(1..=100))]
    pub limit: u32,
    /// Next page (from the previous `next_cursor`).
    #[arg(long)]
    pub cursor: Option<String>,
}

#[derive(Debug, Args)]
pub struct PullArgs {
    /// `[source:]id`: `owner/name` (Hugging Face), `modelscope:owner/name`,
    /// `github:owner/repo`, `url:https://...`.
    pub model: String,
    /// Variant from the model card (`gguf:Q4_K_M`, `safetensors:BF16`).
    #[arg(long)]
    pub variant: Option<String>,
    #[arg(long)]
    pub revision: Option<String>,
    /// Destination directory on the daemon host (inside the allowed dirs); the files go
    /// to `<path>/<name>/`.
    #[arg(long, value_name = "DIR")]
    pub path: Option<PathBuf>,
    /// Registry id (default: the repository name, lower-cased).
    #[arg(long)]
    pub name: Option<String>,
    #[arg(long)]
    pub display_name: Option<String>,
    /// Confirm the license terms the previous attempt showed.
    #[arg(long)]
    pub accept_license: bool,
    /// The model will be used commercially (stricter license check).
    #[arg(long)]
    pub commercial: bool,
    /// Return after enqueueing instead of following the progress.
    #[arg(long)]
    pub no_wait: bool,
}

#[derive(Debug, Subcommand)]
pub enum DownloadsCommand {
    /// Downloads with state and progress.
    List,
    Pause {
        id: String,
    },
    Resume {
        id: String,
    },
    /// Cancel a download (temporary files deleted) and forget it.
    Cancel {
        id: String,
    },
    /// Throughput and concurrency for this daemon run.
    Settings {
        /// Bytes per second; 0 = unlimited.
        #[arg(long)]
        rate_limit: Option<u64>,
        #[arg(long)]
        max_files: Option<usize>,
        #[arg(long)]
        max_files_per_download: Option<usize>,
    },
}

#[derive(Debug, Args)]
pub struct LicenseOpArgs {
    /// Registered model ids (several = combination check).
    #[arg(required = true)]
    pub models: Vec<String>,
    /// local_use, commercial_use, modify_weights, quantize, merge, create_derivative,
    /// distill, redistribute, redistribute_derivative.
    #[arg(long, default_value = "local_use")]
    pub op: String,
    #[arg(long)]
    pub commercial: bool,
    /// The result will be distributed.
    #[arg(long)]
    pub distribute: bool,
}

#[derive(Debug, Subcommand)]
pub enum LicenseCommand {
    /// Verdict for an operation (allowed / conditions / needs confirmation / forbidden).
    Check(LicenseOpArgs),
    /// Record your confirmation of the license terms for an operation.
    Accept(LicenseOpArgs),
    /// Stored license decisions.
    List,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum OnOffArg {
    On,
    Off,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum CodecArg {
    /// Raw bf16 (exact for bf16 sources).
    RawBf16,
    /// Bit-exact (lossless bf16/f16 packing, raw f32).
    Lossless,
    /// Round-to-nearest scalar quantization of matrices.
    Rtn,
    /// RTN in a randomized Hadamard basis.
    HadamardRtn,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum MergeMethodArg {
    Linear,
    Slerp,
    TaskArithmetic,
    Ties,
    Dare,
}

#[derive(Debug, Args)]
pub struct OutputArgs {
    /// Id (and directory name) of the new model.
    #[arg(long)]
    pub name: String,
    #[arg(long)]
    pub display_name: Option<String>,
    /// Directory to create `<name>/` in (default: the models directory).
    #[arg(long, value_name = "DIR")]
    pub path: Option<PathBuf>,
    #[arg(long)]
    pub accept_license: bool,
    #[arg(long)]
    pub commercial: bool,
}

/// How to merge: a method with its parameters, or a nano-fusion recipe file.
#[derive(Debug, Args)]
pub struct MergeMethodArgs {
    #[arg(long, value_enum, default_value_t = MergeMethodArg::Linear)]
    pub method: MergeMethodArg,
    /// Per-input weights (linear, ties, dare), comma-separated.
    #[arg(long, value_delimiter = ',')]
    pub weights: Vec<f64>,
    /// Interpolation factor (slerp).
    #[arg(long)]
    pub t: Option<f64>,
    /// Per-input task-vector scales (task-arithmetic), comma-separated.
    #[arg(long, value_delimiter = ',')]
    pub lambdas: Vec<f64>,
    /// Kept fraction (ties).
    #[arg(long)]
    pub density: Option<f64>,
    /// Dropped fraction (dare).
    #[arg(long)]
    pub drop: Option<f64>,
    /// nano-fusion `MergeMethod` JSON file (any method, schedules); overrides --method.
    #[arg(long, value_name = "FILE")]
    pub recipe: Option<PathBuf>,
}

#[derive(Debug, Subcommand)]
pub enum GenomeCommand {
    /// Container facts of a `.jng` model: volumes, codecs, sections, tensors.
    Inspect { model: String },
    /// Full integrity check (`.jng`: blob checksums + set digest; others: SHA-256).
    Verify { model: String },
    /// Convert a safetensors model to `.jng` with one codec policy (a format conversion,
    /// not the optimization pipeline).
    Convert {
        model: String,
        #[arg(long, value_enum, default_value_t = CodecArg::Lossless)]
        codec: CodecArg,
        /// Bits per weight for rtn / hadamard-rtn (2..=8).
        #[arg(long, default_value_t = 4)]
        bits: u8,
        /// Columns per scale group (0 = per row).
        #[arg(long, default_value_t = 128)]
        group: usize,
        #[arg(long)]
        symmetric: bool,
        /// Scale search steps (0 = plain RTN).
        #[arg(long, default_value_t = 0)]
        search: u32,
        #[command(flatten)]
        out: OutputArgs,
    },
    /// Optimize a safetensors model with the Jafari Nano Optimization pipeline: profile →
    /// per-tensor bit allocation over measured encodings → `.jng` → Quality Guard →
    /// report. Registered only if the Quality Guard passes (exit code 10 otherwise).
    Optimize(Box<OptimizeArgs>),
    /// Merge compatibility of two or more safetensors models.
    Compat {
        #[arg(required = true, num_args = 2..)]
        models: Vec<String>,
        #[arg(long)]
        base: Option<String>,
    },
    /// Merge safetensors models into a new model (license combination check first).
    Merge {
        #[arg(required = true)]
        models: Vec<String>,
        #[arg(long)]
        base: Option<String>,
        #[command(flatten)]
        method: MergeMethodArgs,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        #[command(flatten)]
        out: OutputArgs,
    },
}

#[derive(Debug, Args)]
pub struct OptimizeArgs {
    pub model: String,
    /// lossless, maximum-quality, balanced, maximum-performance, maximum-compression,
    /// auto, custom.
    #[arg(long, default_value = "balanced")]
    pub profile: String,
    /// custom: bits per weight of the decoder's linear weights (true stored size).
    #[arg(long)]
    pub target_bits: Option<f64>,
    /// custom: max mean KL(source ‖ optimized) per token on the evaluation text.
    #[arg(long)]
    pub max_kl: Option<f64>,
    /// custom: max perplexity ratio optimized / source.
    #[arg(long)]
    pub max_ppl_ratio: Option<f64>,
    /// custom: min share of positions whose top-1 token agrees with the source.
    #[arg(long)]
    pub min_top1: Option<f64>,
    /// custom: only encodings the runtime executes natively (int4/int8 kernels).
    #[arg(long)]
    pub native_only: bool,
    /// custom: embeddings / lm_head storage (lossless, int8, int4).
    #[arg(long)]
    pub embeddings: Option<String>,
    /// Calibration text (default `<data_dir>/optimize/texts/calibration.txt`). With a
    /// daemon: a path on the daemon's host inside the allowed dirs.
    #[arg(long, value_name = "FILE")]
    pub calib: Option<PathBuf>,
    /// Held-out evaluation text, a different file (default
    /// `<data_dir>/optimize/texts/evaluation.txt`).
    #[arg(long = "eval", value_name = "FILE")]
    pub eval: Option<PathBuf>,
    /// Calibration tokens (default 8192).
    #[arg(long)]
    pub calib_tokens: Option<usize>,
    /// Evaluation tokens (default 8192).
    #[arg(long)]
    pub eval_tokens: Option<usize>,
    /// Id (and directory name) of the new model; default `<model>-<profile>`.
    #[arg(long)]
    pub name: Option<String>,
    #[arg(long)]
    pub display_name: Option<String>,
    /// Directory to create `<name>/` in (default: the models directory).
    #[arg(long, value_name = "DIR")]
    pub out: Option<PathBuf>,
    #[arg(long)]
    pub accept_license: bool,
    #[arg(long)]
    pub commercial: bool,
}

#[derive(Debug, Subcommand)]
pub enum HardwareCommand {
    /// Full hardware report: CPU, ISA, caches, NUMA, memory, GPUs/NPUs, storage.
    Analyze {
        /// Measure memory bandwidth (~1 s).
        #[arg(long)]
        bandwidth: bool,
        /// Measure sequential read speed in DIR (writes a 256 MiB temp file).
        #[arg(long, value_name = "DIR")]
        disk: Option<PathBuf>,
    },
    /// Can this machine run a registered model, and with which settings?
    Recommend {
        model: String,
        #[arg(long)]
        context: Option<u32>,
    },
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
    /// Vision projector (`mmproj-*.gguf`) to link to the model (image input). A directory
    /// import links the one it contains.
    #[arg(long, value_name = "FILE")]
    pub mmproj: Option<PathBuf>,
    /// Accept a projector license that differs from the model's.
    #[arg(long)]
    pub accept_projector_license: bool,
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
    /// Attach a file (txt, md, html, docx, pdf) to every message; repeatable.
    #[arg(long = "attach", value_name = "FILE")]
    pub attach: Vec<PathBuf>,
    /// Never use the daemon; run in this process.
    #[arg(long)]
    pub local: bool,
    /// Attach an image (PNG, JPEG or WebP) to the first message; repeatable. Needs a model
    /// with vision (`models vision`).
    #[arg(long = "image", value_name = "FILE")]
    pub images: Vec<PathBuf>,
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
    /// Read a whole document with a local model (in parts, then merged) and print a summary or the answer to
    /// `--instruction`, written in the `--lang` language. Ctrl-C cancels.
    Digest {
        /// Document id (`knowledge list --json` shows them).
        document_id: String,
        /// Task for the whole document (a question, "list all dates", ...); default: a summary.
        #[arg(long)]
        instruction: Option<String>,
        /// Part sizes and model tier (default `engine.default_mode`).
        #[arg(long, value_enum)]
        mode: Option<ModeArg>,
        /// A registered model id (default: the model for the mode's tier).
        #[arg(long)]
        model: Option<String>,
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
    #[command(subcommand)]
    pub command: Option<HardwareCommand>,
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
    fn platform_commands_parse() {
        let p = |a: &[&str]| Cli::try_parse_from(a);
        assert!(matches!(
            p(&["jafari-nano", "search", "smollm", "--source", "modelscope", "--limit", "5"]).unwrap().command,
            Command::Search(SearchArgs { limit: 5, .. })
        ));
        let cli = p(&[
            "jafari-nano",
            "pull",
            "hf:owner/name",
            "--variant",
            "gguf:Q4_K_M",
            "--accept-license",
            "--path",
            "/m",
        ])
        .unwrap();
        assert!(matches!(cli.command, Command::Pull(PullArgs { accept_license: true, path: Some(_), .. })));
        assert!(matches!(p(&["jafari-nano", "import", "/x/dir"]).unwrap().command, Command::Import(_)));
        for sub in
            [&["list"][..], &["pause", "j"], &["resume", "j"], &["cancel", "j"], &["settings", "--rate-limit", "0"]]
        {
            let mut argv = vec!["jafari-nano", "downloads"];
            argv.extend_from_slice(sub);
            assert!(matches!(p(&argv).unwrap().command, Command::Downloads(_)), "{sub:?}");
        }
        let cli = p(&["jafari-nano", "license", "check", "a", "b", "--op", "merge", "--commercial"]).unwrap();
        match cli.command {
            Command::License(LicenseCommand::Check(a)) => {
                assert!(a.models.len() == 2 && a.commercial && a.op == "merge")
            }
            _ => panic!("license"),
        }
        assert!(p(&["jafari-nano", "license", "check"]).is_err(), "models required");
        let cli = p(&["jafari-nano", "hardware", "analyze", "--bandwidth", "--disk", "/tmp", "--json"]).unwrap();
        assert!(cli.global.json);
        assert!(matches!(
            cli.command,
            Command::Hardware(HardwareArgs { command: Some(HardwareCommand::Analyze { bandwidth: true, .. }), .. })
        ));
        assert!(p(&["jafari-nano", "hardware", "recommend", "m", "--context", "4096"]).is_ok());
        assert!(p(&["jafari-nano", "hardware", "--watch", "1", "--count", "2"]).is_ok(), "old form kept");
        assert!(p(&["jafari-nano", "hardware", "--watch", "1", "analyze"]).is_err());
        let cli =
            p(&["jafari-nano", "genome", "convert", "m", "--codec", "hadamard-rtn", "--bits", "3", "--name", "m3"])
                .unwrap();
        assert!(matches!(
            cli.command,
            Command::Genome(GenomeCommand::Convert { codec: CodecArg::HadamardRtn, bits: 3, .. })
        ));
        assert!(p(&["jafari-nano", "genome", "convert", "m"]).is_err(), "--name required");
        let cli = p(&["jafari-nano", "genome", "merge", "a", "b", "--weights", "0.3,0.7", "--name", "ab"]).unwrap();
        match cli.command {
            Command::Genome(GenomeCommand::Merge { method, .. }) => {
                assert_eq!(method.weights, vec![0.3, 0.7]);
                assert_eq!(method.method, MergeMethodArg::Linear);
            }
            _ => panic!("merge"),
        }
        assert!(p(&["jafari-nano", "genome", "compat", "a"]).is_err(), "two models");
        let cli = p(&[
            "jafari-nano",
            "genome",
            "optimize",
            "m",
            "--profile",
            "custom",
            "--target-bits",
            "4.5",
            "--max-kl",
            "0.2",
            "--max-ppl-ratio",
            "1.2",
            "--calib",
            "/t/train.txt",
            "--eval",
            "/t/test.txt",
            "--out",
            "/d",
            "--accept-license",
        ])
        .unwrap();
        match cli.command {
            Command::Genome(GenomeCommand::Optimize(a)) => {
                assert_eq!((a.profile.as_str(), a.target_bits, a.max_kl), ("custom", Some(4.5), Some(0.2)));
                assert_eq!(a.eval.as_deref(), Some(std::path::Path::new("/t/test.txt")));
                assert!(a.accept_license && a.name.is_none());
            }
            _ => panic!("optimize"),
        }
        for argv in [
            &["jafari-nano", "models", "move", "m", "/d"][..],
            &["jafari-nano", "models", "rename", "m", "New name"],
            &["jafari-nano", "models", "clone", "m", "m2", "--name", "Copy"],
            &["jafari-nano", "models", "export", "m", "/out", "--safetensors"],
            &["jafari-nano", "models", "files", "m"],
            &["jafari-nano", "models", "provenance", "m"],
            &["jafari-nano", "genome", "inspect", "m"],
            &["jafari-nano", "genome", "verify", "m"],
        ] {
            assert!(p(argv).is_ok(), "{argv:?}");
        }
    }

    #[test]
    fn agents_commands_parse() {
        let p = |a: &[&str]| Cli::try_parse_from(a);
        assert!(matches!(
            p(&["jafari-nano", "agents", "list", "--json"]).unwrap().command,
            Command::Agents(AgentsCommand::List)
        ));
        let cli = p(&["jafari-nano", "agents", "show", "calculator"]).unwrap();
        assert!(matches!(cli.command, Command::Agents(AgentsCommand::Show { ref id }) if id == "calculator"));
        let cli =
            p(&["jafari-nano", "--lang", "kk", "agents", "run", "calculator", "17% of 2350", "--no-stream"]).unwrap();
        match cli.command {
            Command::Agents(AgentsCommand::Run(a)) => {
                assert_eq!((a.id.as_str(), a.input.as_str(), a.no_stream), ("calculator", "17% of 2350", true))
            }
            _ => panic!("agents run"),
        }
        assert!(p(&["jafari-nano", "agents", "run", "calculator"]).is_err(), "the task is required");
        assert!(p(&["jafari-nano", "agents", "run", "calculator", "x", "--model", "m"]).is_err(), "no per-run model");
        match p(&["jafari-nano", "agents", "runs", "calculator"]).unwrap().command {
            Command::Agents(AgentsCommand::Runs { run: None, limit: 20, .. }) => {}
            other => panic!("{other:?}"),
        }
        match p(&["jafari-nano", "agents", "runs", "calculator", "run-1", "--limit", "5"]).unwrap().command {
            Command::Agents(AgentsCommand::Runs { run: Some(r), limit: 5, .. }) => assert_eq!(r, "run-1"),
            other => panic!("{other:?}"),
        }
        assert!(p(&["jafari-nano", "agents", "runs", "c", "--limit", "51"]).is_err());
        let cli = p(&[
            "jafari-nano",
            "agents",
            "create",
            "My agent",
            "--id",
            "mine",
            "--tools",
            "calculate",
            "--max-steps",
            "3",
        ])
        .unwrap();
        assert!(matches!(cli.command, Command::Agents(AgentsCommand::Create(ref a)) if a.name == "My agent"));
        assert!(p(&["jafari-nano", "agents", "create", "x", "--max-steps", "17"]).is_err(), "1-16 steps");
        assert!(
            p(&["jafari-nano", "agents", "update", "x", "--system-prompt", "a", "--system-prompt-file", "f"]).is_err(),
            "one prompt source"
        );
        assert!(p(&["jafari-nano", "agents", "delete", "x"]).is_ok());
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
