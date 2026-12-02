//! `nano-optimize`: thin wrapper around [`nano_optimize::cli::run`] with the same global
//! `--config` / `--json` flags as `jafari-nano`.

use clap::Parser;
use std::path::PathBuf;

#[derive(Debug, Parser)]
#[command(name = "nano-optimize", version, about = "Jafari Nano optimization engine (Phase 9)")]
struct Cli {
    /// Config file (default: the platform config path, if it exists).
    #[arg(long, global = true, value_name = "PATH")]
    config: Option<PathBuf>,
    /// Print one JSON document instead of text.
    #[arg(long, global = true)]
    json: bool,
    #[command(subcommand)]
    command: nano_optimize::OptimizeCommand,
}

fn main() {
    let cli = Cli::parse();
    let ctx = match nano_optimize::RunContext::load(cli.config.as_deref(), cli.json) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("nano-optimize: {e}");
            std::process::exit(e.exit_code());
        }
    };
    std::process::exit(nano_optimize::cli::run(&cli.command, &ctx));
}
