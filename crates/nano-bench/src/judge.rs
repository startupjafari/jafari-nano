//! LLM judge (Phase 10, BENCHMARK_PLAN §8.2): grades open-ended answers where the
//! programmatic check is incomplete (summaries, translations, rewrites, document answers).
//!
//! - The judge is the largest local model (Qwen3.5-4B by default) behind the pinned
//!   llama-server: temperature 0, fixed seed, reasoning off, output constrained by a JSON
//!   schema (`{"reasoning", "verdict": "pass"|"fail", "score": 1..5}`).
//! - The rubric is written in the task language (RU/EN) and lists class-specific criteria;
//!   the judge sees the instruction, the context (truncated), the reference answer and the
//!   candidate (truncated).
//! - `calibrate` compares the judge with hand labels on **dev** tasks (test tasks are
//!   refused) and reports accuracy and Cohen's κ per class. A class is *accepted* for
//!   judging only when κ ≥ `min_kappa`, accuracy ≥ `min_accuracy` and n ≥ `min_n`.
//! - `run` judges the answers of a stored quality result for accepted classes only and
//!   reports judge scores **separately** from the programmatic scores (never merged).

use crate::dataset::{self, Split, Task};
use crate::error::{BenchError, BenchResultT};
use crate::llama::Http;
use crate::scenarios::{CommonOpts, ServerOpts, Session};
use crate::stats::wilson;
use clap::Args;
use nano_core::Language;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const SCHEMA: &str = "jafari-nano.judge.v1";
pub const LABELS_SCHEMA: &str = "jafari-nano.judge-labels.v1";
/// Upper bound on the judge's `reasoning` string (JSON-schema `maxLength`, enforced by the grammar).
pub const REASONING_MAX_CHARS: usize = 240;
const CONTEXT_CAP: usize = 3000;
const CANDIDATE_CAP: usize = 1500;

// ------------------------------------------------------------------ rubric and request

const RUBRIC_EN: &str = "You are a strict, fair grader of answers produced by an AI assistant.
Decide whether the CANDIDATE answer correctly fulfils the INSTRUCTION. The REFERENCE answer is \
one correct answer; a different wording that is equally correct must pass.
Criteria by task type:
- summarize: keeps every key fact of the reference (who, where, how many), adds no fact or \
number that the text does not state as confirmed, is short (1-2 sentences) and in the language \
of the instruction;
- translate: faithful meaning with nothing important added or omitted, written entirely in the \
target language, fluent;
- rewrite: does what the rewrite instruction asks (style, length, spelling, politeness, person, \
list format) and keeps all facts of the original;
- doc_qa: the answer agrees with the document and the reference; if the reference says the \
document does not contain the answer, the candidate must say so instead of guessing;
- other: correct and complete with respect to the instruction.
Fail answers that are wrong, incomplete, in the wrong language, or that ignore the instruction.
Reply with JSON only: {\"reasoning\": short explanation (at most two sentences), \"verdict\": \
\"pass\" or \"fail\", \"score\": 1-5}.";

const RUBRIC_RU: &str = "Ты строгий и справедливый проверяющий ответов ИИ-ассистента.
Реши, правильно ли ОТВЕТ-КАНДИДАТ выполняет ИНСТРУКЦИЮ. ЭТАЛОН — один из правильных ответов; \
другая формулировка, столь же верная, должна проходить.
Критерии по типу задачи:
- summarize (пересказ): сохранены все ключевые факты эталона (кто, где, сколько), не добавлены \
факты и числа, которые текст не подтверждает, кратко (1–2 предложения), на языке инструкции;
- translate (перевод): смысл передан точно, ничего важного не добавлено и не потеряно, текст \
целиком на целевом языке, естественный;
- rewrite (переписывание): выполнено требование инструкции (стиль, длина, орфография, \
вежливость, лицо, формат списка), все факты исходного текста сохранены;
- doc_qa (вопрос по документу): ответ согласуется с документом и эталоном; если по эталону \
в документе ответа нет, кандидат должен сказать об этом, а не угадывать;
- остальное: ответ верный и полный относительно инструкции.
Ставь fail за неверный или неполный ответ, не тот язык или игнорирование инструкции.
Ответь только JSON: {\"reasoning\": краткое пояснение (не больше двух предложений), \
\"verdict\": \"pass\" или \"fail\", \"score\": 1–5}.";

fn judge_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            // Bounded so one judgement costs a few seconds of decode, not a minute.
            "reasoning": {"type": "string", "maxLength": REASONING_MAX_CHARS},
            "verdict": {"type": "string", "enum": ["pass", "fail"]},
            "score": {"type": "integer", "minimum": 1, "maximum": 5}
        },
        "required": ["reasoning", "verdict", "score"],
        "additionalProperties": false
    })
}

fn clip(s: &str, max: usize) -> String {
    if s.chars().count() <= max { s.to_string() } else { format!("{} […]", s.chars().take(max).collect::<String>()) }
}

/// The user message for one judgement.
pub fn judge_prompt(task: &Task, candidate: &str) -> String {
    let ru = task.lang == Language::Ru;
    let ctx = task.context.as_deref().filter(|c| !c.trim().is_empty()).map(|c| clip(c, CONTEXT_CAP));
    let (h_type, h_instr, h_ctx, h_ref, h_cand) = if ru {
        ("Тип задачи", "ИНСТРУКЦИЯ", "КОНТЕКСТ", "ЭТАЛОН", "ОТВЕТ-КАНДИДАТ")
    } else {
        ("Task type", "INSTRUCTION", "CONTEXT", "REFERENCE", "CANDIDATE")
    };
    let mut s = format!("{h_type}: {}\n\n{h_instr}:\n{}\n\n", task.class.as_str(), task.input.trim());
    if let Some(c) = ctx {
        s.push_str(&format!("{h_ctx}:\n{c}\n\n"));
    }
    s.push_str(&format!(
        "{h_ref}:\n{}\n\n{h_cand}:\n{}\n",
        task.reference_answer().trim(),
        clip(candidate.trim(), CANDIDATE_CAP)
    ));
    s
}

pub fn judge_body(task: &Task, candidate: &str) -> Value {
    let rubric = if task.lang == Language::Ru { RUBRIC_RU } else { RUBRIC_EN };
    json!({
        "model": "judge",
        "messages": [
            {"role": "system", "content": rubric},
            {"role": "user", "content": judge_prompt(task, candidate)}
        ],
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": 300,
        "stream": false,
        "cache_prompt": false,
        "chat_template_kwargs": {"enable_thinking": false},
        "response_format": {"type": "json_schema", "json_schema": {"name": "verdict", "strict": true, "schema": judge_schema()}},
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Judgement {
    /// `Some(true)` = pass; `None` = unparseable output or request error.
    pub verdict: Option<bool>,
    pub score: Option<u8>,
    pub reasoning: String,
    pub latency_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Parse the judge's JSON output.
pub fn parse_judgement(text: &str) -> Result<(bool, Option<u8>, String), String> {
    let v: Value = crate::checker::extract_json(text).ok_or_else(|| format!("no JSON in `{}`", clip(text, 120)))?;
    let verdict = match v["verdict"].as_str().map(str::to_ascii_lowercase).as_deref() {
        Some("pass") => true,
        Some("fail") => false,
        other => return Err(format!("bad verdict {other:?}")),
    };
    let score = v["score"].as_u64().and_then(|s| u8::try_from(s).ok());
    Ok((verdict, score, v["reasoning"].as_str().unwrap_or_default().to_string()))
}

pub async fn judge_one(http: &Http, task: &Task, candidate: &str) -> Judgement {
    let t0 = Instant::now();
    let res = http.chat(&judge_body(task, candidate)).await;
    let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
    match res {
        Ok(r) => match parse_judgement(&r.text) {
            Ok((v, score, reasoning)) => Judgement { verdict: Some(v), score, reasoning, latency_ms, error: None },
            Err(e) => Judgement { verdict: None, score: None, reasoning: String::new(), latency_ms, error: Some(e) },
        },
        Err(e) => {
            Judgement { verdict: None, score: None, reasoning: String::new(), latency_ms, error: Some(e.to_string()) }
        }
    }
}

// ------------------------------------------------------------------ labels and agreement

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LabelFile {
    pub schema: String,
    /// How the labels were made (who, blind to what, rules).
    pub protocol: String,
    pub items: Vec<LabelItem>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LabelItem {
    pub task_id: String,
    /// Where the candidate came from (model, run).
    pub source: String,
    pub candidate: String,
    /// Hand label: `pass` or `fail`.
    pub label: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub note: String,
}

/// Agreement of judge verdicts with hand labels.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Agreement {
    pub n: usize,
    pub agree: usize,
    pub accuracy: f64,
    pub accuracy_ci95: [f64; 2],
    pub kappa: Option<f64>,
    /// Confusion: human pass/judge pass, human pass/judge fail, human fail/judge pass, both fail.
    pub tp: usize,
    pub fn_: usize,
    pub fp: usize,
    pub tn: usize,
    /// Judge outputs that could not be parsed (counted as `fail`).
    pub unparsed: usize,
    pub human_pass_rate: f64,
    pub judge_pass_rate: f64,
}

/// Cohen's κ for two binary raters; `None` when chance agreement is 1 (degenerate).
pub fn cohen_kappa(tp: usize, fn_: usize, fp: usize, tn: usize) -> Option<f64> {
    let n = (tp + fn_ + fp + tn) as f64;
    if n == 0.0 {
        return None;
    }
    let po = (tp + tn) as f64 / n;
    let h_yes = (tp + fn_) as f64 / n;
    let j_yes = (tp + fp) as f64 / n;
    let pe = h_yes * j_yes + (1.0 - h_yes) * (1.0 - j_yes);
    ((1.0 - pe).abs() > 1e-12).then(|| (po - pe) / (1.0 - pe))
}

pub fn agreement(pairs: &[(bool, Option<bool>)]) -> Agreement {
    let mut a = Agreement::default();
    for &(h, j) in pairs {
        if j.is_none() {
            a.unparsed += 1;
        }
        match (h, j.unwrap_or(false)) {
            (true, true) => a.tp += 1,
            (true, false) => a.fn_ += 1,
            (false, true) => a.fp += 1,
            (false, false) => a.tn += 1,
        }
    }
    a.n = pairs.len();
    a.agree = a.tp + a.tn;
    a.accuracy = a.agree as f64 / a.n.max(1) as f64;
    let (lo, hi) = wilson(a.agree as u64, a.n as u64, 1.959_963_985);
    a.accuracy_ci95 = [lo, hi];
    a.kappa = cohen_kappa(a.tp, a.fn_, a.fp, a.tn);
    a.human_pass_rate = (a.tp + a.fn_) as f64 / a.n.max(1) as f64;
    a.judge_pass_rate = (a.tp + a.fp) as f64 / a.n.max(1) as f64;
    a
}

// ------------------------------------------------------------------ CLI options

#[derive(Debug, Clone, Args)]
pub struct JudgeServer {
    #[command(flatten)]
    pub common: CommonOpts,
    /// Judge server (default model: Qwen3.5-4B-Q4_K_M.gguf).
    #[command(flatten)]
    pub server: ServerOpts,
    #[arg(long = "dataset", default_value = "datasets/quality")]
    pub datasets: Vec<PathBuf>,
    #[arg(long)]
    pub json: Option<PathBuf>,
}

#[derive(Debug, Clone, Args)]
pub struct CalibrateOpts {
    #[command(flatten)]
    pub s: JudgeServer,
    #[arg(long, default_value = "datasets/quality/judge/calibration.json")]
    pub labels: PathBuf,
    #[arg(long, default_value_t = 0.6)]
    pub min_kappa: f64,
    #[arg(long, default_value_t = 0.8)]
    pub min_accuracy: f64,
    #[arg(long, default_value_t = 20)]
    pub min_n: usize,
}

#[derive(Debug, Clone, Args)]
pub struct RunOpts {
    #[command(flatten)]
    pub s: JudgeServer,
    /// Quality result (nano-bench `quality`) whose answers are judged.
    #[arg(long)]
    pub result: PathBuf,
    /// Calibration report; only its accepted classes are judged.
    #[arg(long)]
    pub calibration: PathBuf,
}

async fn start_judge(s: &JudgeServer, label: &str) -> BenchResultT<(Session, PathBuf)> {
    let mut server = s.server.clone();
    if server.model.is_none() && server.endpoint.is_none() {
        server.model = Some("Qwen3.5-4B-Q4_K_M.gguf".into());
    }
    std::fs::create_dir_all(&s.common.out_dir).map_err(|e| BenchError::Config(e.to_string()))?;
    let stamp: String = crate::env::utc_now().chars().filter(char::is_ascii_alphanumeric).collect();
    let env = crate::env::Environment::capture();
    let log = s.common.out_dir.join(format!("judge-{label}-{stamp}.server.log"));
    let sess = Session::start(&server, &s.common, &env, &log).await?;
    let out = s.json.clone().unwrap_or_else(|| s.common.out_dir.join(format!("judge-{label}-{stamp}.json")));
    Ok((sess, out))
}

fn session_meta(sess: &Session) -> Value {
    json!({
        "model": sess.model.as_ref().map(|m| json!({"file": m.file, "sha256": m.sha256, "quant": m.quant})),
        "runtime": sess.runtime.build,
        "threads": sess.threads,
        "ctx": sess.ctx,
        "server_args": sess.cfg.as_ref().map(|c| c.recorded_args()),
        "generation": {"temperature": 0.0, "seed": 42, "max_tokens": 300, "thinking": "off",
            "response_format": format!("json_schema(reasoning ≤ {REASONING_MAX_CHARS} chars, verdict pass|fail, score 1..5)")},
    })
}

fn load_tasks(paths: &[PathBuf]) -> BenchResultT<BTreeMap<String, Task>> {
    let ds = dataset::load(paths).map_err(BenchError::Dataset)?;
    Ok(ds.tasks.into_iter().map(|t| (t.id.clone(), t)).collect())
}

fn loadavg() -> [f64; 3] {
    crate::procfs::loadavg().unwrap_or([f64::NAN; 3])
}

/// Judge every labelled item and report agreement per class.
pub async fn calibrate(o: &CalibrateOpts) -> BenchResultT<Value> {
    let tasks = load_tasks(&o.s.datasets)?;
    let text =
        std::fs::read_to_string(&o.labels).map_err(|e| BenchError::Config(format!("{}: {e}", o.labels.display())))?;
    let labels: LabelFile =
        serde_json::from_str(&text).map_err(|e| BenchError::Config(format!("{}: {e}", o.labels.display())))?;
    if labels.schema != LABELS_SCHEMA {
        return Err(BenchError::Config(format!("labels schema `{}` ≠ {LABELS_SCHEMA}", labels.schema)));
    }
    for it in &labels.items {
        let t = tasks.get(&it.task_id).ok_or_else(|| BenchError::Config(format!("unknown task {}", it.task_id)))?;
        if t.split != Split::Dev {
            return Err(BenchError::Config(format!("{}: calibration uses dev tasks only (R-06)", it.task_id)));
        }
        if it.label != "pass" && it.label != "fail" {
            return Err(BenchError::Config(format!("{}: label must be pass|fail", it.task_id)));
        }
    }
    let load0 = loadavg();
    let (mut sess, out) = start_judge(&o.s, "calibration").await?;
    let t0 = Instant::now();
    let mut rows = Vec::new();
    for (i, it) in labels.items.iter().enumerate() {
        let t = &tasks[&it.task_id];
        let j = judge_one(&sess.http, t, &it.candidate).await;
        if (i + 1) % 10 == 0 || i + 1 == labels.items.len() {
            eprintln!("[judge] {}/{} ({:.0} s)", i + 1, labels.items.len(), t0.elapsed().as_secs_f64());
        }
        rows.push((t.class.as_str().to_string(), it, j));
    }
    let meta = session_meta(&sess);
    sess.stop();
    let mut by_class: BTreeMap<String, Vec<(bool, Option<bool>)>> = BTreeMap::new();
    for (c, it, j) in &rows {
        by_class.entry(c.clone()).or_default().push((it.label == "pass", j.verdict));
    }
    let all: Vec<(bool, Option<bool>)> = by_class.values().flatten().copied().collect();
    let mut classes = serde_json::Map::new();
    let mut accepted = Vec::new();
    for (c, pairs) in &by_class {
        let a = agreement(pairs);
        let ok = a.n >= o.min_n && a.accuracy >= o.min_accuracy && a.kappa.is_some_and(|k| k >= o.min_kappa);
        if ok {
            accepted.push(c.clone());
        }
        classes.insert(c.clone(), json!({"agreement": a, "accepted": ok}));
    }
    let report = json!({
        "schema": SCHEMA,
        "kind": "calibration",
        "created_utc": crate::env::utc_now(),
        "labels": o.labels.display().to_string(),
        "labels_protocol": labels.protocol,
        "judge": meta,
        "thresholds": {"min_kappa": o.min_kappa, "min_accuracy": o.min_accuracy, "min_n": o.min_n},
        "overall": agreement(&all),
        "classes": classes,
        "accepted_classes": accepted,
        "wall_s": t0.elapsed().as_secs_f64(),
        "loadavg_before": load0,
        "loadavg_after": loadavg(),
        "items": rows.iter().map(|(c, it, j)| json!({"task_id": it.task_id, "class": c, "source": it.source,
            "human": it.label, "judge": j.verdict.map(|v| if v { "pass" } else { "fail" }), "score": j.score,
            "reasoning": j.reasoning, "error": j.error, "latency_ms": j.latency_ms})).collect::<Vec<_>>(),
    });
    write(&out, &report)?;
    eprintln!("[judge] calibration → {} (accepted: {accepted:?})", out.display());
    Ok(report)
}

/// Judge stored answers of accepted classes; programmatic and judge scores side by side.
pub async fn run(o: &RunOpts) -> BenchResultT<Value> {
    let tasks = load_tasks(&o.s.datasets)?;
    let cal: Value = serde_json::from_str(
        &std::fs::read_to_string(&o.calibration)
            .map_err(|e| BenchError::Config(format!("{}: {e}", o.calibration.display())))?,
    )
    .map_err(|e| BenchError::Config(e.to_string()))?;
    let accepted: Vec<String> = cal["accepted_classes"]
        .as_array()
        .map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect())
        .unwrap_or_default();
    let res: crate::schema::BenchResult = serde_json::from_str(
        &std::fs::read_to_string(&o.result).map_err(|e| BenchError::Config(format!("{}: {e}", o.result.display())))?,
    )
    .map_err(|e| BenchError::Config(e.to_string()))?;
    let q = res.quality.as_ref().ok_or_else(|| BenchError::Config("result has no quality section".into()))?;
    let todo: Vec<&crate::quality::TaskOutcome> =
        q.tasks.iter().filter(|t| accepted.contains(&t.class) && t.error.is_none()).collect();
    let load0 = loadavg();
    let (mut sess, out) = start_judge(&o.s, "run").await?;
    let t0 = Instant::now();
    let mut per: BTreeMap<String, (u64, u64, u64)> = BTreeMap::new(); // n, programmatic pass, judge pass
    let mut items = Vec::new();
    for (i, o_) in todo.iter().enumerate() {
        let Some(t) = tasks.get(&o_.id) else { continue };
        let j = judge_one(&sess.http, t, &o_.answer).await;
        let e = per.entry(o_.class.clone()).or_default();
        e.0 += 1;
        e.1 += u64::from(o_.pass);
        e.2 += u64::from(j.verdict == Some(true));
        items.push(json!({"task_id": o_.id, "class": o_.class, "programmatic": o_.pass,
            "judge": j.verdict, "score": j.score, "reasoning": j.reasoning, "error": j.error}));
        if (i + 1) % 10 == 0 {
            eprintln!("[judge] {}/{}", i + 1, todo.len());
        }
    }
    let meta = session_meta(&sess);
    sess.stop();
    let z = 1.959_963_985;
    let classes: serde_json::Map<String, Value> = per
        .iter()
        .map(|(c, (n, kp, kj))| {
            let (pl, ph) = wilson(*kp, *n, z);
            let (jl, jh) = wilson(*kj, *n, z);
            (
                c.clone(),
                json!({"n": n, "programmatic": {"accuracy": *kp as f64 / *n as f64, "ci95": [pl, ph]},
                "judge": {"accuracy": *kj as f64 / *n as f64, "ci95": [jl, jh]}}),
            )
        })
        .collect();
    let report = json!({
        "schema": SCHEMA, "kind": "run", "created_utc": crate::env::utc_now(),
        "result": o.result.display().to_string(), "calibration": o.calibration.display().to_string(),
        "accepted_classes": accepted, "judge": meta, "classes": classes,
        "wall_s": t0.elapsed().as_secs_f64(), "loadavg_before": load0, "loadavg_after": loadavg(), "items": items,
    });
    write(&out, &report)?;
    eprintln!("[judge] → {}", out.display());
    Ok(report)
}

fn write(path: &Path, v: &Value) -> BenchResultT<()> {
    std::fs::write(path, serde_json::to_string_pretty(v).unwrap_or_default() + "\n")
        .map_err(|e| BenchError::Config(format!("{}: {e}", path.display())))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kappa_reference_values() {
        // Perfect agreement with both classes present → 1.
        assert!((cohen_kappa(10, 0, 0, 10).unwrap() - 1.0).abs() < 1e-12);
        // Classic textbook example: 20/5/10/15 → κ = 0.4.
        assert!((cohen_kappa(20, 5, 10, 15).unwrap() - 0.4).abs() < 1e-12);
        // Judge always says pass → κ = 0.
        assert!(cohen_kappa(10, 0, 10, 0).unwrap().abs() < 1e-12);
        assert_eq!(cohen_kappa(0, 0, 0, 0), None);
    }

    #[test]
    fn agreement_counts_unparsed_as_fail() {
        let a = agreement(&[(true, Some(true)), (false, None), (true, None), (false, Some(true))]);
        assert_eq!((a.tp, a.fn_, a.fp, a.tn, a.unparsed), (1, 1, 1, 1, 2));
        assert!((a.accuracy - 0.5).abs() < 1e-12);
    }

    #[test]
    fn parses_constrained_output() {
        let (v, s, r) = parse_judgement(r#"{"reasoning": "ok", "verdict": "pass", "score": 5}"#).unwrap();
        assert!(v && s == Some(5) && r == "ok");
        assert!(!parse_judgement(r#"{"reasoning":"x","verdict":"FAIL","score":1}"#).unwrap().0);
        assert!(parse_judgement("no json here").is_err());
        assert!(parse_judgement(r#"{"verdict":"maybe"}"#).is_err());
    }

    #[test]
    fn prompt_has_reference_candidate_and_language() {
        let t: Task = serde_json::from_value(json!({"id": "x", "suite": "s", "split": "dev", "class": "summarize",
            "lang": "ru", "input": "Перескажи.", "context": "Текст.", "expected": "Эталон.",
            "check": {"type": "contains_all", "values": ["Эталон"]}}))
        .unwrap();
        let p = judge_prompt(&t, "Кандидат.");
        assert!(p.contains("ЭТАЛОН:\nЭталон.") && p.contains("ОТВЕТ-КАНДИДАТ:\nКандидат.") && p.contains("КОНТЕКСТ"));
        let b = judge_body(&t, "Кандидат.");
        assert_eq!(b["temperature"], 0.0);
        assert_eq!(b["response_format"]["type"], "json_schema");
        assert!(b["messages"][0]["content"].as_str().unwrap().starts_with("Ты строгий"));
    }
}
