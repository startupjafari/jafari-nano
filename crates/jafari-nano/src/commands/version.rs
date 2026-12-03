//! `jafari-nano version`.

use crate::context::Context;
use crate::output::{Report, Text};
use nano_core::NanoResult;
use serde::Serialize;

#[derive(Debug, Serialize)]
struct VersionInfo {
    name: &'static str,
    version: &'static str,
    os: &'static str,
    arch: &'static str,
    /// `release` or `debug` build.
    build: &'static str,
}

pub fn run(_ctx: &Context) -> NanoResult<Report> {
    let v = VersionInfo {
        name: "jafari-nano",
        version: nano_core::VERSION,
        os: std::env::consts::OS,
        arch: std::env::consts::ARCH,
        build: if cfg!(debug_assertions) { "debug" } else { "release" },
    };
    let human = Text::new().line(format!("jafari-nano {} ({}-{}, {})", v.version, v.os, v.arch, v.build)).finish();
    Report::new(&v, human)
}
