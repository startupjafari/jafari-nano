//! `micro`: run the built-in in-process micro benchmarks (`crate::micro::builtin`).

use super::{CommonOpts, finish, new_result, result_path};
use crate::error::BenchResultT;
use crate::micro::{self, MicroConfig};
use crate::schema::{BenchResult, Suite};
use clap::Args;
use std::time::Duration;

#[derive(Debug, Clone, Args)]
pub struct MicroOpts {
    #[command(flatten)]
    pub common: CommonOpts,
    /// Only cases whose name contains this substring.
    #[arg(long)]
    pub filter: Option<String>,
    #[arg(long, default_value_t = 200)]
    pub warmup_ms: u64,
    #[arg(long, default_value_t = 10)]
    pub rounds: u32,
    #[arg(long, default_value_t = 200)]
    pub iters: u32,
    /// List cases and exit.
    #[arg(long)]
    pub list: bool,
}

pub fn run(o: &MicroOpts) -> BenchResultT<BenchResult> {
    let cases: Vec<_> =
        micro::builtin().into_iter().filter(|c| o.filter.as_deref().is_none_or(|f| c.name.contains(f))).collect();
    let mut r = new_result(Suite::Micro, "micro.builtin", &o.common);
    let path = result_path(&o.common, Suite::Micro, None);
    let cfg = MicroConfig { warmup: Duration::from_millis(o.warmup_ms), rounds: o.rounds, iters_per_round: o.iters };
    r.repeats.warmup = 1;
    r.repeats.repeats = o.rounds;
    r.repeats.max_repeats = o.rounds;
    let mut outcomes = Vec::new();
    for c in cases {
        let out = (c.run)(cfg);
        eprintln!(
            "{:<26} p50 {:>10.1} ns  p99 {:>10.1} ns  batch {:>5}  round CV {:>5.1}%",
            out.name,
            out.per_call_ns.median,
            out.per_call_ns.p99,
            out.batch,
            out.round_cv * 100.0
        );
        r.put(&out.name, out.metric(o.common.cv_threshold));
        outcomes.push(out);
    }
    r.extra = serde_json::json!({ "config": cfg, "cases": outcomes });
    finish(r, &path)
}
