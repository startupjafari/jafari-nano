/// Every command the webview may invoke (shared by build.rs and the invoke handler test).
/// Daemon management only: engine data never crosses IPC, it comes over HTTP.
pub const COMMANDS: &[&str] = &["daemon_status", "daemon_start", "daemon_stop", "daemon_log"];
