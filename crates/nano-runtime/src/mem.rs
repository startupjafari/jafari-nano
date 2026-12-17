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

#[cfg(test)]
mod tests {
    #[test]
    fn parses_proc_status() {
        let r = super::parse_status("Name:\tx\nVmHWM:\t    5120 kB\nVmRSS:\t    4096 kB\n").unwrap();
        assert_eq!((r.current_bytes, r.peak_bytes), (4096 * 1024, 5120 * 1024));
        assert!(super::parse_status("Name:\tx\n").is_none());
    }
}
