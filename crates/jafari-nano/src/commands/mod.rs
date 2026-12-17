//! One module per command group. A new command = a new file here, a variant in
//! `cli::Command` and one arm below.

pub mod admin;
pub mod agents;
pub mod bench;
pub mod chat;
pub mod config;
pub mod doctor;
pub mod hardware;
pub mod info;
pub mod knowledge;
pub mod mcp;
pub mod models;
pub mod platform;
pub mod reasons;
pub mod serve;
pub mod version;

use crate::cli::Command;
use crate::context::Context;
use crate::output::Report;
use nano_core::NanoResult;

pub fn run(ctx: &Context, command: &Command) -> NanoResult<Report> {
    match command {
        Command::Info => info::run(ctx),
        Command::Version => version::run(ctx),
        Command::Config(cmd) => config::run(ctx, cmd),
        Command::Doctor => doctor::run(ctx),
        Command::Hardware(args) => hardware::run(ctx, args),
        Command::Serve(args) => serve::serve(ctx, args),
        Command::Stop(args) => serve::stop(ctx, args),
        Command::Status => serve::status(ctx),
        Command::Mcp => mcp::run(ctx),
        Command::Agents(cmd) => agents::run(ctx, cmd),
        Command::Models(cmd) => models::run(ctx, cmd),
        Command::Search(args) => platform::search(ctx, args),
        Command::Pull(args) => platform::pull(ctx, args),
        Command::Import(args) => models::add_cmd(ctx, args),
        Command::Downloads(cmd) => platform::downloads(ctx, cmd),
        Command::License(cmd) => platform::license(ctx, cmd),
        Command::Genome(cmd) => platform::genome(ctx, cmd),
        Command::Runtimes(cmd) => models::runtimes(ctx, cmd),
        Command::Chat(args) => chat::chat(ctx, args),
        Command::Run(args) => chat::run(ctx, args),
        Command::Benchmark(args) => bench::run(ctx, args),
        Command::Knowledge(cmd) => knowledge::run(ctx, cmd),
        Command::Cache(cmd) => knowledge::cache(ctx, cmd),
        Command::Memory(cmd) => knowledge::memory(ctx, cmd),
        Command::Logs(args) => admin::logs(ctx, args),
        Command::Diagnose(args) => admin::diagnose(ctx, args),
        Command::ApiKeys(cmd) => admin::api_keys(ctx, cmd),
        Command::Optimize(cmd) => {
            let loaded = ctx.config()?;
            let rc = nano_optimize::RunContext::from_loaded(loaded, ctx.json);
            // nano-optimize prints its own output (human or --json).
            Ok(Report::empty().with_exit_code(nano_optimize::cli::run(cmd, &rc)))
        }
        Command::PdfWorker => Ok(Report::empty().with_exit_code(nano_knowledge::pdf_worker_main())),
    }
}
