//! Phase 1 exit criterion: `doctor` detects the limits of a Profile A / A1 Docker container.
//!
//! Ignored by default (needs Docker and python3). Run with
//! `cargo test -p jafari-nano --test docker_doctor -- --ignored` or directly with
//! `scripts/docker-doctor-test.sh [binary]` (CI runs the script on the release binary).

#[test]
#[ignore = "needs Docker; run with --ignored"]
fn doctor_detects_profile_a_limits_in_docker() {
    if !cfg!(target_os = "linux") {
        return;
    }
    let script = concat!(env!("CARGO_MANIFEST_DIR"), "/../../scripts/docker-doctor-test.sh");
    let status = std::process::Command::new("bash")
        .arg(script)
        .arg(env!("CARGO_BIN_EXE_jafari-nano"))
        .status()
        .expect("run scripts/docker-doctor-test.sh");
    assert!(status.success(), "docker doctor test failed: {status}");
}
