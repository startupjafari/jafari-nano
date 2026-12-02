//! `benchmark ...`: our `list`/`run`/`compare` plus every nano-bench command, passed
//! through to `nano_bench::cli` unchanged (`jafari-nano benchmark micro ...` ==
//! `nano-bench micro ...`). Differences from the standalone binary:
//! - results go to `bench.results_dir` (default `<data_dir>/bench`) unless `--out-dir`/
//!   `--out`/`JN_OUT_DIR` is given, so `benchmark list` and the API find them;
//! - suites that start their own llama-server (`runtime`, `cold-start`, `quality`, and
//!   `service --model`) refuse to run while the daemon is up: a second model copy would
//!   share RAM/CPU with it and distort both (`--ignore-daemon` overrides);
//! - `--json` (global) is forwarded to `compare`.

use crate::cli::BenchmarkArgs;
use crate::context::Context;
use crate::daemon::{self, from_client};
use crate::output::Report;
use crate::rt;
use clap::Parser;
use nano_core::{NanoError, NanoResult};
use std::ffi::OsString;
use std::path::PathBuf;
use std::time::Duration;

const HELP: &str = "\
Usage: jafari-nano benchmark <COMMAND> [ARGS]

Commands:
  list [--limit N] [--full]   Result files in bench.results_dir (via the daemon when it runs)
  run <SUITE> [ARGS]          Run a suite: micro | runtime | service | cold-start | quality
                              (`run micro` goes through the daemon's job API when it runs)
  compare <A> <B> [ARGS]      Compare two result files with noise bands (--json for JSON)
  micro | runtime | service | cold-start | quality | show | env | profiles | dataset |
  sample | rescore            Same as `nano-bench <command>`; `jafari-nano benchmark <command> --help`

Options:
  --ignore-daemon             Run llama-server suites even while the daemon is up
";

/// Options of `benchmark list`.
#[derive(Debug, Parser)]
#[command(name = "jafari-nano benchmark list")]
struct ListArgs {
    #[arg(long, default_value_t = 20)]
    limit: usize,
    #[arg(long)]
    full: bool,
}

fn s(a: &OsString) -> &str {
    a.to_str().unwrap_or("")
}

fn spawns_runtime(cmd: &str, args: &[OsString]) -> bool {
    match cmd {
        "runtime" | "cold-start" | "quality" => true,
        "service" => args.iter().any(|a| s(a) == "--model" || s(a).starts_with("--model=")),
        _ => false,
    }
}

fn has_out(args: &[OsString]) -> bool {
    std::env::var_os("JN_OUT_DIR").is_some()
        || args.iter().any(|a| {
            let a = s(a);
            a == "--out-dir" || a.starts_with("--out-dir=") || a == "--out" || a.starts_with("--out=")
        })
}

pub fn run(ctx: &Context, b: &BenchmarkArgs) -> NanoResult<Report> {
    let json_flag = b.args.iter().any(|a| s(a) == "--json");
    let r = match run_inner(ctx, b) {
        Ok(r) => r,
        Err(e) if json_flag && !ctx.json => {
            crate::output::print_error(&e, true);
            return Ok(Report::empty().with_exit_code(e.exit_code()));
        }
        Err(e) => return Err(e),
    };
    if json_flag && !ctx.json {
        // `--json` after `benchmark` was captured by the passthrough: print as JSON here.
        let code = crate::output::print(&r, true);
        return Ok(Report::empty().with_exit_code(code));
    }
    Ok(r)
}

fn run_inner(ctx: &Context, b: &BenchmarkArgs) -> NanoResult<Report> {
    let mut args: Vec<OsString> = b.args.clone();
    // Global flags captured by the passthrough.
    let mut json = ctx.json;
    let mut ignore_daemon = false;
    args.retain(|a| match s(a) {
        "--json" => {
            json = true;
            false
        }
        "--ignore-daemon" => {
            ignore_daemon = true;
            false
        }
        _ => true,
    });
    let Some(first) = args.first().map(|a| s(a).to_string()) else {
        print!("{HELP}");
        return Ok(Report::empty().with_exit_code(2));
    };
    let cfg = ctx.config()?.config.clone();
    let bench_dir = cfg.bench.results_dir.clone().unwrap_or_else(|| cfg.data_dir().join("bench"));
    match first.as_str() {
        "-h" | "--help" | "help" => {
            print!("{HELP}");
            Ok(Report::empty())
        }
        "list" => {
            let la = ListArgs::try_parse_from(std::iter::once(OsString::from("list")).chain(args[1..].iter().cloned()))
                .map_err(|e| NanoError::InvalidInput(e.to_string()))?;
            list(&cfg, &bench_dir, la)
        }
        "run" => {
            let rest = &args[1..];
            let Some(suite) = rest.first().map(|a| s(a).to_string()) else {
                return Err(NanoError::InvalidInput(
                    "benchmark run needs a suite: micro | runtime | service | cold-start | quality".into(),
                ));
            };
            if !matches!(suite.as_str(), "micro" | "runtime" | "service" | "cold-start" | "quality") {
                return Err(NanoError::InvalidInput(format!("unknown suite `{suite}`")));
            }
            if suite == "micro"
                && !rest.iter().any(|a| s(a) == "--list")
                && !has_out(rest)
                && let Some(r) = micro_via_daemon(&cfg, &rest[1..], json)?
            {
                return Ok(r);
            }
            passthrough(&cfg, &bench_dir, rest.to_vec(), ignore_daemon)
        }
        "compare" => {
            if json {
                args.push("--json".into());
            }
            passthrough(&cfg, &bench_dir, args, ignore_daemon)
        }
        _ => passthrough(&cfg, &bench_dir, args, ignore_daemon),
    }
}

fn passthrough(
    cfg: &nano_core::NanoConfig,
    bench_dir: &std::path::Path,
    mut args: Vec<OsString>,
    ignore_daemon: bool,
) -> NanoResult<Report> {
    let cmd = args.first().map(|a| s(a).to_string()).unwrap_or_default();
    let help = args.iter().any(|a| matches!(s(a), "-h" | "--help"));
    if spawns_runtime(&cmd, &args)
        && !help
        && !ignore_daemon
        && let Some(info) = daemon::running(&cfg.data_dir())
    {
        return Err(NanoError::ResourceExhausted(format!(
            "the daemon (pid {}) is running: `benchmark {cmd}` would start a second llama-server next to it \
             and measure both. Stop it (`jafari-nano stop`) or pass --ignore-daemon",
            info.pid
        )));
    }
    let wants_out = matches!(cmd.as_str(), "micro" | "runtime" | "service" | "cold-start" | "quality");
    if wants_out && !help && !has_out(&args) {
        std::fs::create_dir_all(bench_dir)?;
        args.push("--out-dir".into());
        args.push(bench_dir.as_os_str().to_owned());
    }
    let argv = std::iter::once(OsString::from("jafari-nano benchmark")).chain(args);
    let parsed = match nano_bench::cli::Cli::try_parse_from(argv) {
        Ok(c) => c,
        Err(e) => {
            let _ = e.print();
            return Ok(Report::empty().with_exit_code(if e.use_stderr() { 2 } else { 0 }));
        }
    };
    // nano-bench builds its own reqwest clients (service suite).
    nano_client::ensure_tls_provider();
    let code = nano_bench::cli::run(parsed.command);
    Ok(Report::empty().with_exit_code(code))
}

/// `benchmark run micro` with a daemon: run it as a daemon job (results land in the
/// daemon's results dir; the CLI waits and prints the summary).
fn micro_via_daemon(cfg: &nano_core::NanoConfig, args: &[OsString], json: bool) -> NanoResult<Option<Report>> {
    #[derive(Debug, Parser)]
    #[command(name = "jafari-nano benchmark run micro")]
    struct MicroArgs {
        #[arg(long)]
        filter: Option<String>,
        #[arg(long)]
        rounds: Option<u32>,
        #[arg(long)]
        iters: Option<u32>,
        #[arg(long)]
        warmup_ms: Option<u64>,
        #[arg(long)]
        label: Option<String>,
    }
    // Options the job API does not take → run in-process instead.
    let Ok(m) = MicroArgs::try_parse_from(std::iter::once(OsString::from("micro")).chain(args.iter().cloned())) else {
        return Ok(None);
    };
    let _ = json;
    rt::block_on(async {
        let Some((c, _)) = daemon::connect(cfg).await? else { return Ok(None) };
        let job = c
            .run_benchmark(&nano_client::BenchRun {
                suite: "micro".into(),
                filter: m.filter,
                rounds: m.rounds,
                iters: m.iters,
                warmup_ms: m.warmup_ms,
                label: m.label,
            })
            .await
            .map_err(from_client)?;
        let job = c.wait_job(&job.id, Duration::from_millis(200), None).await.map_err(from_client)?;
        if !job.succeeded() {
            let msg = job.error.map_or(job.state, |e| e.message);
            return Err(NanoError::Internal(format!("benchmark job failed: {msg}")));
        }
        let r = job.result.unwrap_or_default();
        let mut human = format!(
            "micro benchmarks ({}): {}\n",
            r["status"].as_str().unwrap_or("?"),
            r["file"].as_str().unwrap_or("?")
        );
        if let Some(m) = r["metrics"].as_object() {
            for (k, v) in m {
                human.push_str(&format!("  {k:<40} {}\n", v));
            }
        }
        Ok(Some(Report::new(&r, human)?))
    })?
}

fn list(cfg: &nano_core::NanoConfig, bench_dir: &std::path::Path, a: ListArgs) -> NanoResult<Report> {
    let v = rt::block_on(async {
        match daemon::connect(cfg).await? {
            Some((c, _)) => c.benchmarks(a.limit, a.full).await.map_err(from_client),
            None => {
                let (results, skipped) =
                    nano_api::routes::system::list_results(bench_dir, a.limit.clamp(1, 1000), a.full)?;
                Ok(
                    serde_json::json!({ "results_dir": PathBuf::from(bench_dir), "results": results, "skipped": skipped }),
                )
            }
        }
    })??;
    let mut human = format!("results dir: {}\n", v["results_dir"].as_str().unwrap_or("?"));
    let empty = Vec::new();
    let results = v["results"].as_array().unwrap_or(&empty);
    if results.is_empty() {
        human.push_str("no results yet (jafari-nano benchmark run micro)\n");
    }
    for r in results {
        human.push_str(&format!(
            "  {:<20} {:<8} {:<10} {}\n",
            r["created_utc"].as_str().unwrap_or("?"),
            r["suite"].as_str().unwrap_or("?"),
            r["status"].as_str().unwrap_or("?"),
            r["file"].as_str().unwrap_or("?")
        ));
    }
    Report::new(&v, human)
}
