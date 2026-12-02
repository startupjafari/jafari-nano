//! `quality`: run a dataset against an endpoint and record quality + cost. With a spawned
//! single model and default settings this **is baseline B-0** (BENCHMARK_PLAN §7): one
//! model answers everything, no router, no cache (`--cache-ram 0`, `cache_prompt=false`),
//! no retrieval.

use super::{CommonOpts, ServerOpts, Session, finish, log_path, model_hint, new_result, profile_info, result_path};
use crate::dataset::{self, Filter, Split};
use crate::error::BenchResultT;
use crate::quality::{self, DatasetInfo, GenSettings, QualityReport};
use crate::sampler;
use crate::schema::{BenchResult, Better, Metric, MetricDef, Status, Suite};
use clap::Args;
use nano_core::{Language, TaskClass};
use std::path::PathBuf;

#[derive(Debug, Clone, Args)]
pub struct QualityOpts {
    #[command(flatten)]
    pub common: CommonOpts,
    #[command(flatten)]
    pub server: ServerOpts,
    /// Dataset files or directories (JSONL).
    #[arg(long = "dataset", default_value = "datasets/quality")]
    pub datasets: Vec<PathBuf>,
    /// Splits to run (repeatable: --split dev --split test). The test split is for final
    /// measurements only, never for tuning.
    #[arg(long = "split", default_value = "dev")]
    pub splits: Vec<String>,
    /// Restrict to classes (snake_case TaskClass, repeatable).
    #[arg(long = "class")]
    pub classes: Vec<String>,
    /// Restrict to languages (ru|en, repeatable).
    #[arg(long = "lang")]
    pub langs: Vec<String>,
    /// At most N tasks per class (RU/EN taken round-robin).
    #[arg(long)]
    pub limit_per_class: Option<usize>,
    /// Only the task ids listed in this file (one per line).
    #[arg(long)]
    pub ids_file: Option<PathBuf>,
    #[arg(long, default_value_t = 256)]
    pub max_tokens: u32,
    #[arg(long, default_value_t = 0.0)]
    pub temperature: f64,
    /// off | on | default (see GenSettings).
    #[arg(long, default_value = "off")]
    pub thinking: String,
    #[arg(long)]
    pub system_prompt: Option<String>,
    #[arg(long, default_value = "local")]
    pub model_alias: String,
    /// B-0 naive retrieval (BENCHMARK_PLAN §7): a task that names a knowledge collection but
    /// carries no context gets the first N KB of the collection's files (name order).
    #[arg(long, default_value_t = 8)]
    pub naive_context_kb: usize,
    /// Directory that task `collection` paths are relative to.
    #[arg(long, default_value = "datasets")]
    pub collections_root: PathBuf,
    /// Print every task verdict to stderr.
    #[arg(long)]
    pub verbose: bool,
}

fn parse_list<T: serde::de::DeserializeOwned>(items: &[String], what: &str) -> BenchResultT<Vec<T>> {
    items
        .iter()
        .map(|s| {
            serde_json::from_value::<T>(serde_json::Value::String(s.clone()))
                .map_err(|_| crate::error::BenchError::Config(format!("unknown {what} `{s}`")))
        })
        .collect()
}

pub async fn run(o: &QualityOpts) -> BenchResultT<BenchResult> {
    let mut r = new_result(Suite::Quality, "quality.b0", &o.common);
    let path = result_path(&o.common, Suite::Quality, model_hint(&o.server, &o.common).as_deref());
    let ds = dataset::load(&o.datasets).map_err(crate::error::BenchError::Dataset)?;
    let filter = Filter {
        splits: o
            .splits
            .iter()
            .map(|s| s.parse::<Split>())
            .collect::<Result<_, _>>()
            .map_err(crate::error::BenchError::Config)?,
        classes: parse_list::<TaskClass>(&o.classes, "class")?,
        langs: parse_list::<Language>(&o.langs, "lang")?,
        limit_per_class: o.limit_per_class,
        ids: match &o.ids_file {
            Some(p) => std::fs::read_to_string(p)
                .map_err(|e| crate::error::BenchError::Config(format!("{}: {e}", p.display())))?
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .map(String::from)
                .collect(),
            None => Vec::new(),
        },
    };
    let tasks = filter.apply(&ds.tasks);
    let naive = dataset::naive_contexts(&tasks, &o.collections_root, o.naive_context_kb * 1024)
        .map_err(crate::error::BenchError::Dataset)?;
    if tasks.is_empty() {
        r.status = crate::schema::Status::Skipped;
        r.error = Some("no tasks selected".into());
        return finish(r, &path);
    }
    let settings = GenSettings {
        model_alias: o.model_alias.clone(),
        temperature: o.temperature,
        max_tokens: o.max_tokens,
        seed: 42,
        thinking: o.thinking.clone(),
        system_prompt: o.system_prompt.clone(),
        cache_prompt: false,
    };
    let mut sess = match Session::start(&o.server, &o.common, &r.env, &log_path(&path, "server")).await {
        Ok(s) => s,
        Err(e) => {
            r.status = Status::Failed;
            r.error = Some(e.to_string());
            return finish(r, &path);
        }
    };
    r.runtime = Some(sess.runtime.clone());
    r.model = sess.model.clone();
    r.profile = profile_info(&o.common, &r.env, sess.threads, sess.ctx);
    r.repeats.warmup = 1;
    r.repeats.repeats = 1;
    r.repeats.max_repeats = 1;
    r.repeats.key_metrics = Vec::new();

    // Warm-up request (not recorded).
    let _ = sess.http.chat(&settings.body("Hi")).await;
    let sampler = sess.pid().map(|p| sampler::start(p, sampler::DEFAULT_INTERVAL));
    let pid = sess.pid();
    let verbose = o.verbose;
    let t0 = std::time::Instant::now();
    // Every outcome is appended as it arrives, so an interrupted run keeps its answers
    // (`<result>.tasks.jsonl`, one TaskOutcome per line).
    let partial_path = path.with_extension("tasks.jsonl");
    let mut partial = std::fs::File::create(&partial_path)
        .map_err(|e| eprintln!("[nano-bench] {}: {e} (no per-task log)", partial_path.display()))
        .ok();
    let outcomes = quality::run_tasks(&sess.http, &tasks, &settings, &naive, pid, |i, n, t| {
        if let Some(f) = partial.as_mut() {
            use std::io::Write as _;
            let _ = serde_json::to_writer(&mut *f, t).map(|()| f.write_all(b"\n"));
        }
        if verbose {
            eprintln!("[{i}/{n}] {} {} {}", t.id, if t.pass { "PASS" } else { "FAIL" }, t.detail);
        } else if i % 25 == 0 || i == n {
            eprintln!("[nano-bench] quality {i}/{n} ({:.0} s)", t0.elapsed().as_secs_f64());
        }
    })
    .await;
    let resources = sampler.map(|s| {
        let mut rep = s.stop();
        rep.downsample(o.common.max_series);
        rep
    });
    sess.stop();

    let mut q = QualityReport::from_outcomes(outcomes);
    q.dataset = DatasetInfo {
        files: ds.files.iter().map(|f| f.display().to_string()).collect(),
        sha256: ds.sha256.clone(),
        n_selected: tasks.len(),
        filter: format!(
            "splits={:?} classes={:?} langs={:?} limit_per_class={:?} naive_context_kb={}",
            o.splits, o.classes, o.langs, o.limit_per_class, o.naive_context_kb
        ),
    };
    q.endpoint = sess.http.base().to_string();
    q.generation = Some(settings);
    if let Some(rep) = &resources {
        q.cost.peak_rss_mib = Some(rep.peak_rss_mib);
        q.cost.vm_hwm_mib = Some(rep.vm_hwm_sum_mib);
        if let Some(c) = &rep.cgroup {
            q.cost.cgroup_peak_mib = c.peak_mib;
            q.cost.cgroup_cpu_s_total = c.cpu_s;
        }
    }
    put_quality_metrics(&mut r, &q);
    let errors = q.overall.errors;
    eprintln!("{}", render_summary(&q));
    r.quality = Some(q);
    r.resources = resources;
    if errors > 0 {
        r.notes.push(format!("{errors} requests failed (counted as incorrect)"));
    }
    finish(r, &path)
}

/// Top-level metrics derived from a quality report.
fn put_quality_metrics(r: &mut BenchResult, q: &QualityReport) {
    let inf = f64::INFINITY;
    r.put("accuracy", Metric::single(MetricDef::Quality, "fraction", Better::Higher, q.overall.accuracy));
    r.metrics.remove("cpu_s_per_correct");
    if let Some(c) = q.cost.cpu_s_per_correct {
        r.put("cpu_s_per_correct", Metric::single(MetricDef::CpuSecondsPerCorrect, "s", Better::Lower, c));
    }
    let cpu: Vec<f64> = q.tasks.iter().filter_map(|t| t.cpu_s).collect();
    if !cpu.is_empty() {
        r.put("cpu_s_per_task", Metric::new(MetricDef::CpuSeconds, "s", Better::Lower, cpu, inf));
    }
    r.put(
        "latency_ms",
        Metric::new(MetricDef::TotalLatency, "ms", Better::Lower, q.tasks.iter().map(|t| t.latency_ms).collect(), inf),
    );
    if let Some(p) = q.cost.vm_hwm_mib {
        r.put("peak_rss_mib", Metric::single(MetricDef::PeakRam, "MiB", Better::Lower, p));
    }
    if let Some(p) = q.cost.cgroup_peak_mib {
        r.put("cgroup_peak_mib", Metric::single(MetricDef::PeakRam, "MiB", Better::Lower, p));
    }
}

/// Re-grade the stored answers of a quality result with the current checker and `ds`
/// (no model is run). Resource and cost measurements are kept; scores, metrics and the
/// verdict of each task are recomputed. Returns a one-line summary (also added to notes).
pub fn rescore(r: &mut BenchResult, ds: &dataset::Dataset) -> Result<String, String> {
    use crate::checker::{self, Answer};
    let old = r.quality.take().ok_or("result has no quality section")?;
    let by_id: std::collections::HashMap<&str, &dataset::Task> = ds.tasks.iter().map(|t| (t.id.as_str(), t)).collect();
    let (mut gained, mut lost, mut truncated) = (0usize, 0usize, 0usize);
    let mut tasks = old.tasks.clone();
    for o in &mut tasks {
        if o.error.is_some() {
            continue;
        }
        let Some(t) = by_id.get(o.id.as_str()) else {
            r.quality = Some(old);
            return Err(format!("task `{}` is not in the dataset", o.id));
        };
        let n = o.answer.chars().count();
        if n == quality::ANSWER_CAP_OLD || n >= quality::ANSWER_CAP {
            truncated += 1;
        }
        let v = checker::check(t, &Answer::Text(&o.answer));
        match (o.pass, v.pass) {
            (false, true) => gained += 1,
            (true, false) => lost += 1,
            _ => {}
        }
        o.pass = v.pass;
        o.detail = v.detail;
    }
    let mut q = QualityReport::from_outcomes(tasks);
    q.dataset = old.dataset.clone();
    q.endpoint = old.endpoint.clone();
    q.generation = old.generation.clone();
    q.cost.peak_rss_mib = old.cost.peak_rss_mib;
    q.cost.vm_hwm_mib = old.cost.vm_hwm_mib;
    q.cost.cgroup_peak_mib = old.cost.cgroup_peak_mib;
    q.cost.cgroup_cpu_s_total = old.cost.cgroup_cpu_s_total;
    let mut msg = format!(
        "rescored {} by nano-bench {}: accuracy {:.4} → {:.4} ({gained} gained, {lost} lost)",
        crate::env::utc_now(),
        crate::VERSION,
        old.overall.accuracy,
        q.overall.accuracy
    );
    if ds.sha256 != old.dataset.sha256 {
        msg.push_str(&format!("; dataset sha256 changed {} → {}", old.dataset.sha256, ds.sha256));
        q.dataset.sha256 = ds.sha256.clone();
    }
    if truncated > 0 {
        msg.push_str(&format!("; {truncated} answer(s) were stored truncated, their verdicts may be inexact"));
    }
    put_quality_metrics(r, &q);
    r.quality = Some(q);
    r.notes.push(msg.clone());
    Ok(msg)
}

/// Terminal table: per-class accuracy with Wilson CI and cost.
pub fn render_summary(q: &QualityReport) -> String {
    let mut s = format!(
        "{:<20} {:>5} {:>7} {:>17} {:>10} {:>12} {:>9}\n",
        "class", "n", "acc", "95% CI (Wilson)", "CPU-s", "CPU-s/corr", "lat p50"
    );
    let row = |name: &str, sc: &quality::Score| {
        format!(
            "{:<20} {:>5} {:>6.1}% [{:>5.1}%, {:>5.1}%] {:>10} {:>12} {:>7.0}ms\n",
            name,
            sc.n,
            sc.accuracy * 100.0,
            sc.ci95_low * 100.0,
            sc.ci95_high * 100.0,
            sc.cpu_s.map_or("n/a".into(), |c| format!("{c:.1}")),
            sc.cpu_s_per_correct.map_or("n/a".into(), |c| format!("{c:.2}")),
            sc.latency_ms_median
        )
    };
    for (k, sc) in &q.by_class {
        s.push_str(&row(k, sc));
    }
    for (k, sc) in &q.by_lang {
        s.push_str(&row(&format!("lang:{k}"), sc));
    }
    s.push_str(&row("OVERALL", &q.overall));
    s.push_str(&format!(
        "peak RSS (VmHWM) {} MiB, cgroup peak {} MiB, wall {:.0} s\n",
        q.cost.vm_hwm_mib.map_or("n/a".into(), |v| format!("{v:.0}")),
        q.cost.cgroup_peak_mib.map_or("n/a".into(), |v| format!("{v:.0}")),
        q.cost.wall_s_total
    ));
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::Noise;
    use crate::quality::TaskOutcome;

    #[test]
    fn rescore_regrades_stored_answers_and_keeps_cost() {
        let line = r#"{"id":"t1","suite":"s","split":"dev","class":"arith","lang":"en","input":"512 mod 5?","context":null,"expected":"2","check":{"type":"numeric","tolerance":0},"trap":false,"tags":[]}"#;
        let task: dataset::Task = serde_json::from_str(line).unwrap();
        let ds = dataset::Dataset { files: Vec::new(), tasks: vec![task], sha256: "abc".into() };
        let outcome = TaskOutcome {
            id: "t1".into(),
            class: "arith".into(),
            lang: "en".into(),
            split: "dev".into(),
            trap: false,
            pass: false,
            detail: "old".into(),
            answer: "512 ÷ 5 = 102 with a remainder of 2.\n\n2".into(),
            latency_ms: 10.0,
            cpu_s: Some(1.5),
            prompt_tokens: Some(5),
            completion_tokens: Some(9),
            finish_reason: Some("stop".into()),
            error: None,
        };
        let mut q = QualityReport::from_outcomes(vec![outcome]);
        q.dataset.sha256 = "abc".into();
        q.cost.vm_hwm_mib = Some(700.0);
        let mut r = BenchResult::new(Suite::Quality, "quality.b0", Noise::default());
        r.quality = Some(q);
        let msg = rescore(&mut r, &ds).unwrap();
        assert!(msg.contains("1 gained, 0 lost"), "{msg}");
        let q = r.quality.as_ref().unwrap();
        assert!(q.tasks[0].pass);
        assert_eq!(q.cost.vm_hwm_mib, Some(700.0));
        assert_eq!(r.metrics["accuracy"].summary.mean, 1.0);
        assert_eq!(r.metrics["cpu_s_per_correct"].summary.mean, 1.5);
        let empty = dataset::Dataset { files: Vec::new(), tasks: Vec::new(), sha256: String::new() };
        assert!(rescore(&mut r, &empty).is_err());
        assert!(r.quality.is_some(), "quality section restored on error");
    }
}
