//! Short-lived helper commands (`sysctl`, `diskutil`, `mount`, PowerShell CIM) with a hard
//! timeout and a cap on the output size.
//!
//! Unlike `gpu::run_with_timeout` (tiny outputs only), stdout is drained on a separate
//! thread, so a command whose answer is larger than the pipe buffer cannot dead-lock
//! until the timeout fires.

#![cfg_attr(target_os = "linux", allow(dead_code))]

use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Upper bound for a helper's stdout. `sysctl hw` is a few KiB, a CIM answer with
/// dozens of volumes a few tens of KiB.
pub(crate) const MAX_OUTPUT_BYTES: u64 = 1024 * 1024;

/// Run `program args`; stdout (lossy UTF-8, capped at `MAX_OUTPUT_BYTES`) on exit code 0.
/// `None` when the program is missing, fails, or exceeds `timeout` (it is then killed).
pub(crate) fn run_capture(program: &Path, args: &[&str], timeout: Duration) -> Option<String> {
    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let stdout = child.stdout.take()?;
    let reader = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let mut limited = stdout.take(MAX_OUTPUT_BYTES);
        let _ = limited.read_to_end(&mut buf);
        // Drain (and drop) anything above the cap so the child is never blocked on a full pipe.
        let _ = std::io::copy(&mut limited.into_inner(), &mut std::io::sink());
        buf
    });
    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(10)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                tracing::debug!(program = %program.display(), "helper command timed out or failed");
                break None;
            }
        }
    };
    // On success the pipe is closed and the reader finishes. On a timeout the reader is
    // left detached: a grandchild may still hold the pipe open, and joining would block.
    status.filter(|s| s.success())?;
    let out = reader.join().ok()?;
    Some(String::from_utf8_lossy(&out).into_owned())
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn large_output_does_not_deadlock() {
        // ~1.2 MiB of output: larger than any pipe buffer, larger than the cap.
        let out = run_capture(
            Path::new("/bin/sh"),
            &["-c", "i=0; while [ $i -lt 20000 ]; do echo 0123456789012345678901234567890123456789012345678901234567; i=$((i+1)); done"],
            Duration::from_secs(20),
        )
        .expect("runs");
        assert_eq!(out.len() as u64, MAX_OUTPUT_BYTES);
    }

    #[test]
    fn timeout_and_failure() {
        let start = Instant::now();
        assert!(run_capture(Path::new("/bin/sleep"), &["5"], Duration::from_millis(150)).is_none());
        assert!(start.elapsed() < Duration::from_secs(3));
        assert!(run_capture(Path::new("/bin/sh"), &["-c", "exit 3"], Duration::from_secs(5)).is_none());
        assert!(run_capture(Path::new("/nonexistent/binary"), &[], Duration::from_secs(1)).is_none());
    }
}
