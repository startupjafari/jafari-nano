//! Quality runner (BENCHMARK_PLAN §8): run a task set against an OpenAI-compatible
//! endpoint, grade every answer programmatically, and report accuracy with a 95 % Wilson
//! interval per class / language / split, plus cost: CPU seconds per task and **per
//! correct answer**, latency, tokens and peak RAM (BENCHMARK_PLAN §3).

use crate::checker::{self, Answer};
use crate::dataset::Task;
use crate::llama::Http;
use crate::stats::{Summary, Z95, wilson};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::BTreeMap;

/// Generation settings sent with every task (recorded in the report).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenSettings {
    pub model_alias: String,
    pub temperature: f64,
    pub max_tokens: u32,
    pub seed: u64,
    /// `off` sends `chat_template_kwargs.enable_thinking=false`; `on` sends true;
    /// `default` sends nothing.
    pub thinking: String,
    pub system_prompt: Option<String>,
    /// llama-server prompt cache per request (B-0: false).
    pub cache_prompt: bool,
}

impl Default for GenSettings {
    fn default() -> Self {
        GenSettings {
            model_alias: "local".into(),
            temperature: 0.0,
            max_tokens: 256,
            seed: 42,
            thinking: "off".into(),
            system_prompt: None,
            cache_prompt: false,
        }
    }
}

impl GenSettings {
    pub fn body(&self, user: &str) -> serde_json::Value {
        let mut messages = Vec::new();
        if let Some(s) = &self.system_prompt {
            messages.push(json!({"role": "system", "content": s}));
        }
        messages.push(json!({"role": "user", "content": user}));
        let mut b = json!({
            "model": self.model_alias,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "seed": self.seed,
            "stream": false,
            "cache_prompt": self.cache_prompt,
        });
        match self.thinking.as_str() {
            "off" => b["chat_template_kwargs"] = json!({"enable_thinking": false}),
            "on" => b["chat_template_kwargs"] = json!({"enable_thinking": true}),
            _ => {}
        }
        b
    }
}

/// Result of one task.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TaskOutcome {
    pub id: String,
    pub class: String,
    pub lang: String,
    pub split: String,
    pub trap: bool,
    pub pass: bool,
    pub detail: String,
    /// Answer text (truncated to 600 chars).
    pub answer: String,
    pub latency_ms: f64,
    pub cpu_s: Option<f64>,
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub finish_reason: Option<String>,
    pub error: Option<String>,
}

/// Accuracy and cost of a group of tasks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct Score {
    pub n: u64,
    pub correct: u64,
    /// Requests that failed (HTTP error, timeout); counted as incorrect.
    pub errors: u64,
    pub accuracy: f64,
    pub ci95_low: f64,
    pub ci95_high: f64,
    pub cpu_s: Option<f64>,
    /// Σ CPU-s / correct; `None` when CPU is unknown or nothing is correct.
    pub cpu_s_per_correct: Option<f64>,
    pub latency_ms_median: f64,
    pub completion_tokens: u64,
}

impl Score {
    pub fn of<'a>(items: impl Iterator<Item = &'a TaskOutcome>) -> Score {
        let items: Vec<&TaskOutcome> = items.collect();
        let n = items.len() as u64;
        let correct = items.iter().filter(|t| t.pass).count() as u64;
        let (lo, hi) = wilson(correct, n, Z95);
        let cpu: Option<f64> = items.iter().map(|t| t.cpu_s).sum::<Option<f64>>();
        Score {
            n,
            correct,
            errors: items.iter().filter(|t| t.error.is_some()).count() as u64,
            accuracy: if n > 0 { correct as f64 / n as f64 } else { 0.0 },
            ci95_low: lo,
            ci95_high: hi,
            cpu_s: cpu,
            cpu_s_per_correct: cpu.filter(|_| correct > 0).map(|c| c / correct as f64),
            latency_ms_median: Summary::of(&items.iter().map(|t| t.latency_ms).collect::<Vec<_>>()).median,
            completion_tokens: items.iter().filter_map(|t| t.completion_tokens).sum(),
        }
    }
}

/// Cost summary (BENCHMARK_PLAN §3 "Сводные метрики эффективности").
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct Cost {
    /// `proc_tree` (utime+stime of the server process tree) or `unknown` for an external
    /// endpoint we cannot observe.
    pub cpu_source: String,
    pub cpu_s_total: Option<f64>,
    pub cpu_s_per_task: Summary,
    pub cpu_s_per_correct: Option<f64>,
    pub wall_s_total: f64,
    pub latency_ms: Summary,
    pub prompt_tokens_total: u64,
    pub completion_tokens_total: u64,
    /// Peak RSS of the server tree (10 Hz samples) and kernel VmHWM.
    pub peak_rss_mib: Option<f64>,
    pub vm_hwm_mib: Option<f64>,
    /// cgroup memory.peak / CPU when the cgroup is dedicated (profile container).
    pub cgroup_peak_mib: Option<f64>,
    pub cgroup_cpu_s_total: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct DatasetInfo {
    pub files: Vec<String>,
    pub sha256: String,
    pub n_selected: usize,
    pub filter: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct QualityReport {
    pub dataset: DatasetInfo,
    pub endpoint: String,
    pub generation: Option<GenSettings>,
    pub overall: Score,
    pub by_class: BTreeMap<String, Score>,
    pub by_lang: BTreeMap<String, Score>,
    pub by_split: BTreeMap<String, Score>,
    pub traps: Option<Score>,
    pub cost: Cost,
    pub tasks: Vec<TaskOutcome>,
}

impl QualityReport {
    /// Build scores from outcomes. `cost` resource fields are filled by the caller.
    pub fn from_outcomes(tasks: Vec<TaskOutcome>) -> QualityReport {
        let mut by_class: BTreeMap<String, Vec<&TaskOutcome>> = BTreeMap::new();
        let mut by_lang: BTreeMap<String, Vec<&TaskOutcome>> = BTreeMap::new();
        let mut by_split: BTreeMap<String, Vec<&TaskOutcome>> = BTreeMap::new();
        for t in &tasks {
            by_class.entry(t.class.clone()).or_default().push(t);
            by_lang.entry(t.lang.clone()).or_default().push(t);
            by_split.entry(t.split.clone()).or_default().push(t);
        }
        let score = |m: BTreeMap<String, Vec<&TaskOutcome>>| -> BTreeMap<String, Score> {
            m.into_iter().map(|(k, v)| (k, Score::of(v.into_iter()))).collect()
        };
        let overall = Score::of(tasks.iter());
        let traps = tasks.iter().any(|t| t.trap).then(|| Score::of(tasks.iter().filter(|t| t.trap)));
        let cpu: Vec<f64> = tasks.iter().filter_map(|t| t.cpu_s).collect();
        let cost = Cost {
            cpu_source: if cpu.len() == tasks.len() && !tasks.is_empty() { "proc_tree" } else { "unknown" }.into(),
            cpu_s_total: overall.cpu_s,
            cpu_s_per_task: Summary::of(&cpu),
            cpu_s_per_correct: overall.cpu_s_per_correct,
            wall_s_total: tasks.iter().map(|t| t.latency_ms).sum::<f64>() / 1000.0,
            latency_ms: Summary::of(&tasks.iter().map(|t| t.latency_ms).collect::<Vec<_>>()),
            prompt_tokens_total: tasks.iter().filter_map(|t| t.prompt_tokens).sum(),
            completion_tokens_total: tasks.iter().filter_map(|t| t.completion_tokens).sum(),
            ..Default::default()
        };
        QualityReport {
            overall,
            by_class: score(by_class),
            by_lang: score(by_lang),
            by_split: score(by_split),
            traps,
            cost,
            tasks,
            ..Default::default()
        }
    }
}

/// Stored answers are capped (bounded by `max_tokens` anyway) so results can be re-graded
/// with `nano-bench rescore` after checker changes.
pub const ANSWER_CAP: usize = 8000;
/// Cap of results written before 2026-12-02: an answer of exactly this length may be cut.
pub const ANSWER_CAP_OLD: usize = 600;

/// Run every task sequentially (concurrency 1). `cpu_pid` = server pid for per-task CPU.
pub async fn run_tasks(
    http: &Http,
    tasks: &[Task],
    settings: &GenSettings,
    naive: &crate::dataset::NaiveContexts,
    cpu_pid: Option<u32>,
    mut progress: impl FnMut(usize, usize, &TaskOutcome),
) -> Vec<TaskOutcome> {
    let mut out = Vec::with_capacity(tasks.len());
    for (i, t) in tasks.iter().enumerate() {
        let cpu0 = cpu_pid.and_then(crate::procfs::cpu_seconds_of);
        let res = http.chat(&settings.body(&t.prompt_with(naive))).await;
        let cpu1 = cpu_pid.and_then(crate::procfs::cpu_seconds_of);
        let cpu_s = match (cpu0, cpu1) {
            (Some(a), Some(b)) => Some((b - a).max(0.0)),
            _ => None,
        };
        let o = match res {
            Ok(r) => {
                let v = checker::check(t, &Answer::Text(&r.text));
                TaskOutcome {
                    id: t.id.clone(),
                    class: t.class.as_str().into(),
                    lang: lang_str(t),
                    split: t.split.as_str().into(),
                    trap: t.trap,
                    pass: v.pass,
                    detail: v.detail,
                    answer: r.text.chars().take(ANSWER_CAP).collect(),
                    latency_ms: r.total_ms,
                    cpu_s,
                    prompt_tokens: r.prompt_tokens,
                    completion_tokens: r.completion_tokens,
                    finish_reason: r.finish_reason,
                    error: None,
                }
            }
            Err(e) => TaskOutcome {
                id: t.id.clone(),
                class: t.class.as_str().into(),
                lang: lang_str(t),
                split: t.split.as_str().into(),
                trap: t.trap,
                pass: false,
                detail: "request failed".into(),
                answer: String::new(),
                latency_ms: 0.0,
                cpu_s,
                prompt_tokens: None,
                completion_tokens: None,
                finish_reason: None,
                error: Some(e.to_string()),
            },
        };
        progress(i + 1, tasks.len(), &o);
        out.push(o);
    }
    out
}

fn lang_str(t: &Task) -> String {
    serde_json::to_value(t.lang).ok().and_then(|v| v.as_str().map(str::to_string)).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn o(class: &str, pass: bool, cpu: Option<f64>) -> TaskOutcome {
        TaskOutcome {
            id: "x".into(),
            class: class.into(),
            lang: "ru".into(),
            split: "dev".into(),
            trap: false,
            pass,
            detail: String::new(),
            answer: String::new(),
            latency_ms: 100.0,
            cpu_s: cpu,
            prompt_tokens: Some(10),
            completion_tokens: Some(5),
            finish_reason: None,
            error: None,
        }
    }

    #[test]
    fn scores_and_cost_per_correct() {
        let r = QualityReport::from_outcomes(vec![
            o("arith", true, Some(1.0)),
            o("arith", false, Some(1.0)),
            o("classify", true, Some(2.0)),
        ]);
        assert_eq!(r.overall.n, 3);
        assert_eq!(r.overall.correct, 2);
        assert!((r.overall.cpu_s_per_correct.unwrap() - 2.0).abs() < 1e-12);
        assert_eq!(r.by_class["arith"].correct, 1);
        assert!(r.by_class["arith"].ci95_low < 0.5 && r.by_class["arith"].ci95_high > 0.5);
        assert_eq!(r.cost.cpu_source, "proc_tree");
        assert_eq!(r.cost.completion_tokens_total, 15);
    }

    #[test]
    fn unknown_cpu_gives_no_cost_per_correct() {
        let r = QualityReport::from_outcomes(vec![o("arith", true, None)]);
        assert!(r.overall.cpu_s_per_correct.is_none());
        assert_eq!(r.cost.cpu_source, "unknown");
    }

    #[test]
    fn body_has_thinking_switch() {
        let g = GenSettings::default();
        let b = g.body("hi");
        assert_eq!(b["chat_template_kwargs"]["enable_thinking"], false);
        assert_eq!(b["messages"][0]["content"], "hi");
        let g = GenSettings { thinking: "default".into(), ..Default::default() };
        assert!(g.body("hi").get("chat_template_kwargs").is_none());
    }
}
