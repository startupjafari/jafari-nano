//! Link options of the `jafari-nano` executable on Linux/glibc. They shrink what a freshly
//! started process maps, which is most of the daemon's idle RSS (docs/phases/PHASE-11.md §5):
//!
//! - `-z keep-text-section-prefix`: functions LLVM marks cold (panic and error paths) go to
//!   `.text.unlikely`, away from code that runs. The kernel maps the executable in 64 KiB
//!   fault-around windows, so cold code mixed into hot code is resident too.
//! - `-z pack-relative-relocs` (DT_RELR): the ~45k relative relocations of the
//!   position-independent executable become a ~15 KiB bitmap instead of a ~1 MiB
//!   `.rela.dyn` table that the dynamic loader reads on every start. The linker records a
//!   `GLIBC_ABI_DT_RELR` (glibc ≥ 2.36) version need, so it is only used when the glibc we
//!   link against has it: a build on an older distribution (packages for older targets)
//!   keeps the classic table and still loads there.
//!
//! Both are understood by lld (the toolchain's default linker) and GNU ld ≥ 2.38.

use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let env = std::env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    if os != "linux" || env != "gnu" {
        return;
    }
    println!("cargo:rustc-link-arg-bins=-Wl,-z,keep-text-section-prefix");
    if native_glibc_at_least(2, 36) {
        println!("cargo:rustc-link-arg-bins=-Wl,-z,pack-relative-relocs");
    }
}

/// The host glibc version when building for the host itself (then it is the glibc the
/// binary links against); `false` for cross builds or when it cannot be determined.
fn native_glibc_at_least(major: u32, minor: u32) -> bool {
    if std::env::var("HOST").ok() != std::env::var("TARGET").ok() {
        return false;
    }
    let Ok(out) = Command::new("getconf").arg("GNU_LIBC_VERSION").output() else { return false };
    // "glibc 2.39"
    let text = String::from_utf8_lossy(&out.stdout);
    let Some(version) = text.trim().strip_prefix("glibc ") else { return false };
    let mut parts = version.split('.').map(|p| p.parse::<u32>().unwrap_or(0));
    let found = (parts.next().unwrap_or(0), parts.next().unwrap_or(0));
    found >= (major, minor)
}
