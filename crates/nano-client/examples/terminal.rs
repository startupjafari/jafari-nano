//! Jafari Terminal ↔ Jafari Nano: start/stop/status of the local daemon and a status
//! panel from `GET /api/v1/system` (what a Tauri command would do).
//!
//! ```text
//! cargo run -p nano-client --example terminal -- start    # spawns `jafari-nano serve`
//! cargo run -p nano-client --example terminal -- status
//! cargo run -p nano-client --example terminal -- stop
//! ```
//!
//! The daemon is found through `<data_dir>/daemon.json` (pid, address), never by a
//! hard-coded port. `JAFARI_NANO_BIN` overrides the binary, `JAFARI_NANO_API_KEY` is
//! sent when auth is on.

use nano_client::{DaemonInfo, NanoClient};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Same rule as nano-core's `default_data_dir` on Linux (`$XDG_DATA_HOME/jafari-nano`).
fn data_dir() -> PathBuf {
    if let Some(d) = std::env::var_os("XDG_DATA_HOME") {
        return PathBuf::from(d).join("jafari-nano");
    }
    PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".local/share/jafari-nano")
}

fn bin() -> String {
    std::env::var("JAFARI_NANO_BIN").unwrap_or_else(|_| "jafari-nano".into())
}

async fn running() -> Option<(DaemonInfo, NanoClient)> {
    let info = DaemonInfo::read(&data_dir()).ok()??;
    let client = NanoClient::from_daemon(&info, std::env::var("JAFARI_NANO_API_KEY").ok()).ok()?;
    let ok = tokio::time::timeout(Duration::from_secs(2), client.health()).await.ok()?.is_ok();
    ok.then_some((info, client))
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    match std::env::args().nth(1).as_deref().unwrap_or("status") {
        "start" => {
            if let Some((info, _)) = running().await {
                println!("already running: pid {} at {}", info.pid, info.address);
                return Ok(());
            }
            let log = std::fs::File::create(std::env::temp_dir().join("jafari-nano-serve.log"))?;
            let child =
                Command::new(bin()).arg("serve").stdin(Stdio::null()).stdout(Stdio::null()).stderr(log).spawn()?;
            let start = Instant::now();
            while start.elapsed() < Duration::from_secs(30) {
                if let Some((info, client)) = running().await {
                    let ready = client.ready().await?;
                    println!("started pid {} at {} (ready: {})", info.pid, info.address, ready.ready);
                    return Ok(());
                }
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
            Err(format!("daemon (pid {}) did not become healthy in 30 s", child.id()).into())
        }
        "stop" => {
            // `jafari-nano stop` signals the lock holder and waits for the graceful exit.
            let status = Command::new(bin()).args(["stop", "--json"]).status()?;
            std::process::exit(status.code().unwrap_or(1));
        }
        _ => {
            let Some((info, client)) = running().await else {
                println!("Jafari Nano: stopped");
                std::process::exit(7);
            };
            let s = client.system().await?;
            println!("Jafari Nano {} — pid {}, {}", info.version, info.address, s["hardware_profile"]);
            println!("  uptime:        {} s", s["uptime_secs"]);
            println!("  RSS:           {:.1} MiB", s["process"]["rss_bytes"].as_f64().unwrap_or(0.0) / 1048576.0);
            println!("  models loaded: {}", s["models_loaded"]);
            println!("  engine:        {}", s["engine"]);
            println!("  in flight:     {}", s["requests_in_flight"]);
            Ok(())
        }
    }
}
