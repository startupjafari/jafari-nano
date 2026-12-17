//! Process memory counters for reports (Linux `/proc/self/status`; `None` elsewhere).

/// Resident set size now and its peak (`VmRSS`, `VmHWM`), in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub struct Rss {
    pub current_bytes: u64,
    pub peak_bytes: u64,
}

/// Read the process RSS counters, if the platform exposes them.
pub fn rss() -> Option<Rss> {
    let text = std::fs::read_to_string("/proc/self/status").ok()?;
    parse_status(&text)
}

fn parse_status(text: &str) -> Option<Rss> {
    let field = |key: &str| {
        text.lines()
            .find_map(|l| l.strip_prefix(key))
            .and_then(|rest| rest.trim().strip_suffix("kB"))
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map(|kb| kb * 1024)
    };
    Some(Rss { current_bytes: field("VmRSS:")?, peak_bytes: field("VmHWM:")? })
}

/// User + system CPU time of the whole process in seconds (`/proc/self/stat`, assuming the
/// usual 100 Hz clock tick). Lets throughput be stated per CPU-second, which stays
/// meaningful on a loaded machine where wall time does not.
pub fn cpu_seconds() -> Option<f64> {
    let text = std::fs::read_to_string("/proc/self/stat").ok()?;
    parse_cpu(&text)
}

fn parse_cpu(stat: &str) -> Option<f64> {
    // The command name (field 2) may contain spaces; fields after the last ')' are fixed.
    let rest = &stat[stat.rfind(')')? + 1..];
    let f: Vec<&str> = rest.split_whitespace().collect();
    // After ')': state is field 3, so utime (14) and stime (15) are at indices 11 and 12.
    let utime: u64 = f.get(11)?.parse().ok()?;
    let stime: u64 = f.get(12)?.parse().ok()?;
    Some((utime + stime) as f64 / 100.0)
}

#[cfg(test)]
mod tests {
    #[test]
    fn parses_proc_stat_cpu_time() {
        let stat = "123 (nano rt) R 1 2 3 4 5 6 7 8 9 10 250 50 0 0 20 0 4 0";
        assert_eq!(super::parse_cpu(stat), Some(3.0));
    }

    #[test]
    fn parses_proc_status() {
        let r = super::parse_status("Name:\tx\nVmHWM:\t    5120 kB\nVmRSS:\t    4096 kB\n").unwrap();
        assert_eq!((r.current_bytes, r.peak_bytes), (4096 * 1024, 5120 * 1024));
        assert!(super::parse_status("Name:\tx\n").is_none());
    }
}
