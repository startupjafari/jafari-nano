//! `nano-bench` binary: thin wrapper over `nano_bench::cli`.

use clap::Parser;

fn main() {
    let cli = nano_bench::cli::Cli::parse();
    std::process::exit(nano_bench::cli::run(cli.command));
}
