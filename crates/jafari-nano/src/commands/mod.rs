//! One module per command group. A new command = a new file here, a variant in
//! `cli::Command` and one arm below.

pub mod config;
pub mod doctor;
pub mod hardware;
pub mod info;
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
    }
}
