//! NUMA topology (Linux `/sys/devices/system/node`).
//!
//! Why it matters for inference: on a multi-socket machine, weights read from the remote
//! node's memory cost the inter-socket link bandwidth. A runtime that knows the nodes can
//! pin threads and allocate per node; the analyzer only reports what exists.
//! macOS and Windows: not reported (`source = "unavailable"`); consumer Macs and most
//! Windows desktops are single-node anyway.

#![cfg_attr(not(target_os = "linux"), allow(dead_code))]

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NumaNode {
    pub id: u32,
    /// CPUs of this node (`cpulist`). Empty for memory-only nodes (CXL, HBM).
    pub cpus: Vec<u32>,
    pub mem_total_bytes: Option<u64>,
    pub mem_free_bytes: Option<u64>,
    /// SLIT distances to every node, in node order (10 = local).
    pub distances: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct NumaInfo {
    pub nodes: Vec<NumaNode>,
    /// `sysfs` or `unavailable`.
    pub source: String,
}

impl NumaInfo {
    /// More than one node with CPUs: thread placement matters.
    pub fn is_multi_node(&self) -> bool {
        self.nodes.iter().filter(|n| !n.cpus.is_empty()).count() > 1
    }
}

/// `Node 0 MemTotal: 12251692 kB` lines → (total, free) bytes.
pub(crate) fn parse_node_meminfo(s: &str) -> (Option<u64>, Option<u64>) {
    let (mut total, mut free) = (None, None);
    for line in s.lines() {
        let Some((key, rest)) = line.split_once(':') else { continue };
        let kb = rest.split_whitespace().next().and_then(|v| v.parse::<u64>().ok()).and_then(|v| v.checked_mul(1024));
        if key.ends_with("MemTotal") {
            total = kb;
        } else if key.ends_with("MemFree") {
            free = kb;
        }
    }
    (total, free)
}

/// Hard cap on nodes read (the kernel's MAX_NUMNODES is 1024).
const MAX_NODES: usize = 1024;

#[cfg(target_os = "linux")]
pub(crate) fn linux_numa(root: &crate::fs::SysRoot) -> NumaInfo {
    use crate::parse::parse_cpu_list;
    let Ok(rd) = std::fs::read_dir(root.path("/sys/devices/system/node")) else {
        return NumaInfo { nodes: Vec::new(), source: "unavailable".into() };
    };
    let mut ids: Vec<u32> = rd
        .flatten()
        .filter_map(|e| e.file_name().to_str()?.strip_prefix("node")?.parse::<u32>().ok())
        .take(MAX_NODES)
        .collect();
    ids.sort_unstable();
    let nodes: Vec<NumaNode> = ids
        .into_iter()
        .map(|id| {
            let read = |f: &str| root.read(&format!("/sys/devices/system/node/node{id}/{f}"));
            let (mem_total_bytes, mem_free_bytes) = read("meminfo").map(|s| parse_node_meminfo(&s)).unwrap_or_default();
            NumaNode {
                id,
                cpus: read("cpulist").and_then(|s| parse_cpu_list(&s)).unwrap_or_default(),
                mem_total_bytes,
                mem_free_bytes,
                distances: read("distance")
                    .map(|s| s.split_whitespace().take(MAX_NODES).filter_map(|d| d.parse().ok()).collect())
                    .unwrap_or_default(),
            }
        })
        .collect();
    let source = if nodes.is_empty() { "unavailable" } else { "sysfs" };
    NumaInfo { nodes, source: source.into() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn node_meminfo() {
        let (t, f) = parse_node_meminfo("Node 0 MemTotal:       12251692 kB\nNode 0 MemFree:         1127000 kB\n");
        assert_eq!(t, Some(12251692 * 1024));
        assert_eq!(f, Some(1127000 * 1024));
        assert_eq!(parse_node_meminfo("junk"), (None, None));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn single_node_wsl_and_two_socket_server() {
        let t = crate::testutil::tree(include_str!("../tests/fixtures/sysfs_wsl_i5_12400.txt"));
        let n = linux_numa(&crate::fs::SysRoot::at(t.path()));
        assert_eq!(n.source, "sysfs");
        assert_eq!(n.nodes.len(), 1);
        assert_eq!(n.nodes[0].cpus, vec![0, 1, 2, 3]);
        assert_eq!(n.nodes[0].distances, vec![10]);
        assert_eq!(n.nodes[0].mem_total_bytes, Some(12251692 * 1024));
        assert!(!n.is_multi_node());

        let t = crate::testutil::tree(include_str!("../tests/fixtures/sysfs_server_2s.txt"));
        let n = linux_numa(&crate::fs::SysRoot::at(t.path()));
        assert_eq!(n.nodes.len(), 2);
        assert_eq!(n.nodes[1].cpus, vec![2, 3]);
        assert_eq!(n.nodes[1].distances, vec![21, 10]);
        assert!(n.is_multi_node());

        let empty = tempfile::tempdir().unwrap();
        assert_eq!(linux_numa(&crate::fs::SysRoot::at(empty.path())).source, "unavailable");
    }
}
