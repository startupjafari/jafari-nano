//! `jafari-nano`: command-line interface of Jafari Nano (TD-009).
//!
//! The binary is deliberately not called `nano`, which is the GNU nano editor. Users who
//! want a short name can add a shell alias (`alias jn=jafari-nano`).
//!
//! Layout (later phases add commands without touching a central file beyond one enum
//! variant and one match arm):
//! - `cli.rs`: the clap tree;
//! - `commands/<group>.rs`: one file per command group;
//! - `context.rs`: config loading, resource detection, profile resolution;
//! - `output.rs`: human / `--json` printing and error rendering;
//! - `logging.rs`: `tracing` setup (stderr, so `--json` stdout stays clean).

mod cli;
mod commands;
mod context;
mod logging;
mod output;

use clap::Parser;
use std::process::ExitCode;

fn main() -> ExitCode {
    ExitCode::from(u8::try_from(run()).unwrap_or(1))
}

fn run() -> i32 {
    let args: Vec<std::ffi::OsString> = std::env::args_os().collect();
    let cli = match cli::Cli::try_parse_from(&args) {
        Ok(cli) => cli,
        Err(e) => return output::clap_error(&e, args.iter().any(|a| a.to_str() == Some("--json"))),
    };
    let ctx = context::Context::new(&cli.global);
    if let Err(e) = logging::init(&cli.global, ctx.config_opt()) {
        output::print_error(&e, ctx.json);
        return e.exit_code();
    }
    if let Err(e) = ctx.config() {
        tracing::debug!(error = %e, "configuration could not be loaded");
    }
    match commands::run(&ctx, &cli.command) {
        Ok(report) => output::print(&report, ctx.json),
        Err(e) => {
            output::print_error(&e, ctx.json);
            e.exit_code()
        }
    }
}
