//! `docs/bench/schema-v1.json` must describe what the Rust types actually serialize:
//! a fully populated synthetic result and every committed result file are validated
//! against it with a minimal JSON Schema subset ($ref, type, const, enum, oneOf,
//! properties, required, additionalProperties, items, min/maxItems, minimum, pattern).

use nano_bench::env::{CgroupLimitsInfo, Noise};
use nano_bench::quality::{QualityReport, TaskOutcome};
use nano_bench::sampler::{CgroupReport, ResourceReport, Sample};
use nano_bench::schema::{BenchResult, Better, Metric, MetricDef, ModelInfo, RuntimeInfo, Suite};
use serde_json::{Value, json};
use std::path::PathBuf;

fn repo() -> PathBuf {
    std::fs::canonicalize(env!("CARGO_MANIFEST_DIR")).expect("manifest dir").join("../..")
}

fn load_schema() -> Value {
    let raw = std::fs::read_to_string(repo().join("docs/bench/schema-v1.json")).expect("schema file");
    serde_json::from_str(&raw).expect("schema is JSON")
}

fn type_ok(v: &Value, t: &str) -> bool {
    match t {
        "null" => v.is_null(),
        "boolean" => v.is_boolean(),
        "string" => v.is_string(),
        "number" => v.is_number(),
        "integer" => v.is_i64() || v.is_u64(),
        "array" => v.is_array(),
        "object" => v.is_object(),
        _ => panic!("unsupported type {t}"),
    }
}

fn validate(root: &Value, s: &Value, v: &Value, path: &str, errs: &mut Vec<String>) {
    if let Some(r) = s.get("$ref").and_then(Value::as_str) {
        let name = r.strip_prefix("#/$defs/").expect("local $ref");
        validate(root, &root["$defs"][name], v, path, errs);
    }
    if let Some(t) = s.get("type") {
        let ok = match t {
            Value::String(t) => type_ok(v, t),
            Value::Array(ts) => ts.iter().any(|t| type_ok(v, t.as_str().unwrap())),
            _ => panic!("bad type"),
        };
        if !ok {
            errs.push(format!("{path}: {v} is not of type {t}"));
            return;
        }
    }
    if let Some(c) = s.get("const")
        && c != v
    {
        errs.push(format!("{path}: {v} != const {c}"));
    }
    if let Some(e) = s.get("enum").and_then(Value::as_array)
        && !e.contains(v)
    {
        errs.push(format!("{path}: {v} not in enum"));
    }
    if let Some(alts) = s.get("oneOf").and_then(Value::as_array) {
        let ok = alts
            .iter()
            .filter(|a| {
                let mut e = Vec::new();
                validate(root, a, v, path, &mut e);
                e.is_empty()
            })
            .count();
        if ok != 1 {
            errs.push(format!("{path}: matches {ok} oneOf alternatives"));
        }
    }
    if let (Some(min), Some(x)) = (s.get("minimum").and_then(Value::as_f64), v.as_f64())
        && x < min
    {
        errs.push(format!("{path}: {x} < minimum {min}"));
    }
    if let (Some(p), Some(x)) = (s.get("pattern").and_then(Value::as_str), v.as_str())
        && !regex::Regex::new(p).unwrap().is_match(x)
    {
        errs.push(format!("{path}: `{x}` does not match {p}"));
    }
    if let Some(a) = v.as_array() {
        if let Some(n) = s.get("minItems").and_then(Value::as_u64)
            && (a.len() as u64) < n
        {
            errs.push(format!("{path}: fewer than {n} items"));
        }
        if let Some(n) = s.get("maxItems").and_then(Value::as_u64)
            && (a.len() as u64) > n
        {
            errs.push(format!("{path}: more than {n} items"));
        }
        if let Some(items) = s.get("items") {
            for (i, x) in a.iter().enumerate() {
                validate(root, items, x, &format!("{path}[{i}]"), errs);
            }
        }
    }
    if let Some(o) = v.as_object() {
        let props = s.get("properties").and_then(Value::as_object);
        for k in s.get("required").and_then(Value::as_array).into_iter().flatten() {
            if !o.contains_key(k.as_str().unwrap()) {
                errs.push(format!("{path}: missing required `{k}`"));
            }
        }
        for (k, x) in o {
            let sub = format!("{path}.{k}");
            match (props.and_then(|p| p.get(k)), s.get("additionalProperties")) {
                (Some(ps), _) => validate(root, ps, x, &sub, errs),
                (None, Some(Value::Bool(false))) => errs.push(format!("{sub}: not declared in the schema")),
                (None, Some(ap)) if ap.is_object() => validate(root, ap, x, &sub, errs),
                _ => {}
            }
        }
    }
}

fn check(v: &Value, what: &str) {
    let schema = load_schema();
    let mut errs = Vec::new();
    validate(&schema, &schema, v, "$", &mut errs);
    assert!(errs.is_empty(), "{what}:\n{}", errs.join("\n"));
}

fn outcome(id: &str, class: &str, pass: bool) -> TaskOutcome {
    TaskOutcome {
        id: id.into(),
        class: class.into(),
        lang: "ru".into(),
        split: "dev".into(),
        trap: false,
        pass,
        detail: "d".into(),
        answer: "4".into(),
        latency_ms: 12.5,
        cpu_s: Some(0.5),
        prompt_tokens: Some(20),
        completion_tokens: Some(3),
        finish_reason: Some("stop".into()),
        error: None,
    }
}

#[test]
fn populated_result_conforms_to_schema_v1() {
    let mut r = BenchResult::new(Suite::Quality, "quality.b0", Noise::begin(0.5));
    r.noise.end();
    r.env.cgroup = Some(CgroupLimitsInfo { path: "/".into(), memory_max_mib: Some(4096), ..Default::default() });
    r.runtime =
        Some(RuntimeInfo { backend: "llama-server".into(), args: vec!["-t".into(), "2".into()], ..Default::default() });
    r.model = Some(ModelInfo {
        id: "m".into(),
        file: "m.gguf".into(),
        sha256: Some("a".repeat(64)),
        size_bytes: Some(1),
        quant: Some("Q4_K_M".into()),
    });
    r.put("accuracy", Metric::single(MetricDef::Quality, "fraction", Better::Higher, 0.5));
    r.put("latency_ms", Metric::new(MetricDef::TotalLatency, "ms", Better::Lower, vec![1.0, 2.0, f64::NAN], 0.05));
    let sample = Sample {
        t_ms: 0.0,
        rss_mib: 1.0,
        anon_mib: 0.5,
        file_mib: 0.5,
        cpu_s: 0.1,
        procs: 1,
        cgroup_current_mib: Some(2.0),
    };
    r.resources = Some(ResourceReport {
        cgroup: Some(CgroupReport { path: "/".into(), dedicated: true, peak_mib: Some(3.0), ..Default::default() }),
        series: vec![sample, Sample { cgroup_current_mib: None, ..sample }],
        ..Default::default()
    });
    let mut trap = outcome("b", "logic", false);
    trap.trap = true;
    trap.error = Some("timeout".into());
    r.quality = Some(QualityReport::from_outcomes(vec![outcome("a", "arith", true), trap]));
    r.extra = json!({"llama_bench": [{"n_prompt": 512}]});
    r.finalize_noise();
    check(&serde_json::to_value(&r).unwrap(), "synthetic result");

    let minimal = BenchResult::new(Suite::Micro, "micro", Noise::default());
    check(&serde_json::to_value(&minimal).unwrap(), "minimal result");
}

#[test]
fn committed_result_files_conform_to_schema_v1() {
    let dir = repo().join("docs/bench/results");
    let mut files = Vec::new();
    let mut stack = vec![dir];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().is_some_and(|x| x == "json") {
                files.push(p);
            }
        }
    }
    // Other phases keep their own report formats next to ours (algo-eval, router_eval,
    // engine-eval); only files that declare result schema v1 are held to it.
    let mut checked = 0;
    for p in &files {
        let v: Value = serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap();
        if v.get("schema").and_then(Value::as_str) != Some(nano_bench::schema::SCHEMA_ID) {
            eprintln!("[schema] skip (not result schema v1): {}", p.display());
            continue;
        }
        check(&v, &p.display().to_string());
        BenchResult::read(p).unwrap_or_else(|e| panic!("{e}"));
        checked += 1;
    }
    assert!(checked > 0 || files.is_empty(), "no result schema v1 file found under docs/bench/results");
    eprintln!("[schema] {checked} committed result file(s) validated");
}
