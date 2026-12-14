//! The Phase 10 product-hypothesis harness (`nano-bench hypothesis`) against the API served
//! by the Phase 6 orchestrator (`attach_orchestrator`, as `jafari-nano serve` does), with a
//! mock inference backend: `model: auto` goes through the router and planner, arithmetic is
//! answered by the Algorithmic Engine, a fact question by a tiered model, a collection
//! question by retrieval + model (the retrieved chunk must reach the model prompt), and the
//! harness pairs the Nano arm with a stored B-0 result and reports a comparison.

mod common;

use common::{Harness, Setup};
use nano_bench::hypothesis::{self, HypothesisOpts};
use nano_bench::quality::{QualityReport, TaskOutcome};
use nano_bench::scenarios::{CommonOpts, ServerOpts};
use nano_bench::schema::{BenchResult, Suite};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Only the stored chunk carries the password; the question does not.
const PASSWORD: &str = "orchid-42";

fn task(id: &str, class: &str, input: &str, check: Value, collection: Option<&str>) -> Value {
    let mut t = json!({
        "id": id, "suite": "hyp-e2e", "split": "test", "class": class, "lang": "ru", "input": input,
        "context": null, "expected": "", "check": check, "trap": false, "tags": [],
    });
    if let Some(c) = collection {
        t["collection"] = json!(c);
    }
    t
}

fn write_dataset(root: &Path) -> PathBuf {
    let ds = root.join("quality");
    std::fs::create_dir_all(&ds).unwrap();
    let tasks = [
        task(
            "e2e-arith-1",
            "arith",
            "Сколько будет 19 * 13? Ответь только числом.",
            json!({"type": "numeric", "tolerance": 0}),
            None,
        ),
        task(
            "e2e-chat-1",
            "chat_simple",
            "Какой город — столица Италии? Ответь одним словом.",
            json!({"type": "contains_any", "values": ["Рим"]}),
            None,
        ),
        task(
            "e2e-search-1",
            "search",
            "Ответь кратко, пользуясь базой знаний компании.\nВопрос: Какой пароль у гостевой сети Wi-Fi?",
            json!({"type": "contains_any", "values": [PASSWORD]}),
            Some("knowledge/corpus"),
        ),
        task(
            "e2e-translate-1",
            "translate",
            "Переведи на английский: «Доброе утро».",
            json!({"type": "contains_any", "values": ["Good morning"]}),
            None,
        ),
    ];
    let mut text = String::new();
    for mut t in tasks {
        if t["class"] == "arith" {
            t["expected"] = json!("247");
        }
        text.push_str(&t.to_string());
        text.push('\n');
    }
    std::fs::write(ds.join("e2e.jsonl"), text).unwrap();
    // B-0's naive context source for `knowledge/corpus` (the Nano arm uses the collection).
    let corpus = root.join("knowledge").join("corpus");
    std::fs::create_dir_all(&corpus).unwrap();
    std::fs::write(corpus.join("office.md"), "# Офис\nОфис открыт с 9 до 18.\n").unwrap();
    ds
}

/// A stored B-0 arm: right on arithmetic and the fact, wrong on the collection question
/// (its naive context lacks the answer) and on the translation.
fn write_b0(path: &Path) {
    let outcome = |id: &str, class: &str, pass: bool, answer: &str| TaskOutcome {
        id: id.into(),
        class: class.into(),
        lang: "ru".into(),
        split: "test".into(),
        trap: false,
        pass,
        detail: String::new(),
        answer: answer.into(),
        latency_ms: 500.0,
        cpu_s: Some(2.0),
        prompt_tokens: None,
        completion_tokens: None,
        finish_reason: Some("stop".into()),
        error: None,
    };
    let mut r = BenchResult::new(Suite::Quality, "quality.b0", nano_bench::env::Noise::begin(1000.0));
    r.quality = Some(QualityReport::from_outcomes(vec![
        outcome("e2e-arith-1", "arith", true, "247"),
        outcome("e2e-chat-1", "chat_simple", true, "Рим"),
        outcome("e2e-search-1", "search", false, "нет информации"),
        outcome("e2e-translate-1", "translate", false, "не знаю"),
    ]));
    std::fs::write(path, serde_json::to_string_pretty(&r).unwrap()).unwrap();
}

fn opts(root: &Path, base: &str, collection: &str) -> HypothesisOpts {
    HypothesisOpts {
        common: CommonOpts { out_dir: root.join("out"), max_quiet_load: 1000.0, ..CommonOpts::default() },
        server: ServerOpts::default(),
        datasets: vec![root.join("quality")],
        split: "test".into(),
        limit_per_class: None,
        b0_result: Some(root.join("b0.json")),
        skip_b0: true,
        nano_endpoint: Some(base.into()),
        nano_api_key: None,
        // The server runs in this process.
        nano_pid: Some(std::process::id()),
        nano_cmd: None,
        nano_ready_timeout_s: 20,
        modes: "fast,standard".into(),
        primary_mode: "standard".into(),
        nano_model: "auto".into(),
        nano_collection: collection.into(),
        collection_mode: "reference".into(),
        skip_nano: false,
        target_ratio: 3.0,
        margin: 0.02,
        bootstrap: 200,
        naive_context_kb: 8,
        collections_root: root.to_path_buf(),
        max_tokens: 64,
        json: Some(root.join("out").join(format!("hypothesis-{collection}.json"))),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn hypothesis_harness_measures_the_orchestrated_api() {
    let mock = nano_infer::mock::MockConfig {
        rules: vec![
            (PASSWORD.into(), format!("Пароль гостевой сети: {PASSWORD}.")),
            ("столица Италии".into(), "Рим".into()),
        ],
        default_response: "не знаю".into(),
        ..Default::default()
    };
    let h = Harness::start(Setup { orchestrator: true, mock, ..Setup::default() }).await;
    let c = h.client(None);
    // One model per tier, so every mode has a model to plan with.
    let models_dir = h.server.state().services.config.models_dir();
    for (id, tier) in [("tiny", "small"), ("mid", "standard"), ("big", "deep")] {
        let p = nano_infer::testing::write_synthetic_model(&models_dir, &format!("{id}.gguf"));
        let add = nano_client::AddModel {
            path: p.display().to_string(),
            id: Some(id.into()),
            tier: Some(tier.into()),
            ..Default::default()
        };
        let j = c.add_model(&add).await.unwrap();
        let j = c.wait_job(&j.id, Duration::from_millis(20), Some(Duration::from_secs(20))).await.unwrap();
        assert!(j.succeeded(), "{j:?}");
    }
    let doc = nano_client::AddDocument {
        collection: Some("corpus".into()),
        source: Some("wifi.md".into()),
        content: Some(format!("# Гостевая сеть\nПароль гостевой сети Wi-Fi: {PASSWORD}. Меняется раз в квартал.\n")),
        ..Default::default()
    };
    let j = c.add_document(&doc).await.unwrap();
    assert!(c.wait_job(&j.id, Duration::from_millis(20), Some(Duration::from_secs(20))).await.unwrap().succeeded());

    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    write_dataset(root);
    write_b0(&root.join("b0.json"));

    // A collection the server does not have: the Nano arm refuses to start instead of
    // failing every collection task for a setup reason.
    let r = hypothesis::run(&opts(root, &h.base, "missing")).await.unwrap();
    let status = r["nano"]["status"].as_str().unwrap();
    assert!(status.starts_with("error:") && status.contains("`missing`"), "{status}");
    assert_eq!(r["primary"]["verdict"], "pending");

    let r = hypothesis::run(&opts(root, &h.base, "corpus")).await.unwrap();
    assert_eq!(r["nano"]["status"], "complete", "{}", r["nano"]);
    assert_eq!(r["nano"]["server"]["engine"], "nano-engine");
    assert_eq!(r["nano"]["server"]["router"], true);
    assert_eq!(r["nano"]["server"]["collection"]["documents"], 1);
    for mode in ["fast", "standard"] {
        let tasks: Vec<&Value> = r["tasks"]["nano"][mode].as_array().unwrap().iter().collect();
        let by_id = |id: &str| *tasks.iter().find(|t| t["id"] == id).unwrap();
        assert!(tasks.iter().all(|t| t["error"].is_null()), "{mode}: {tasks:?}");
        let arith = by_id("e2e-arith-1");
        assert_eq!(arith["pass"], true, "{arith}");
        assert_eq!(arith["answer"], "247");
        assert!(matches!(arith["route"].as_str(), Some("algorithmic" | "cache")), "{arith}");
        assert!(arith["model"].as_str().is_none_or(|m| !["tiny", "mid", "big"].contains(&m)), "{arith}");
        let fact = by_id("e2e-chat-1");
        assert_eq!(fact["pass"], true, "{fact}");
        assert_eq!(fact["route"], "neural", "{fact}");
        let search = by_id("e2e-search-1");
        assert_eq!(search["pass"], true, "the retrieved chunk reached the model: {search}");
        assert_ne!(search["route"], "algorithmic", "{search}");
        let tr = by_id("e2e-translate-1");
        assert_eq!(tr["pass"], false, "checks are real: {tr}");
        assert_eq!(r["nano"]["modes"][mode]["correct"], 3, "{}", r["nano"]["modes"][mode]);
    }
    // The fast mode plans with the small tier; standard with the standard tier unless the
    // planner downgrades for the host's live resource snapshot (seen on Windows runners).
    let model_of = |mode: &str| {
        r["tasks"]["nano"][mode].as_array().unwrap().iter().find(|t| t["id"] == "e2e-chat-1").unwrap()["model"].clone()
    };
    assert_eq!(model_of("fast"), "tiny");
    assert!(["mid", "tiny"].contains(&model_of("standard").as_str().unwrap_or("")), "{}", model_of("standard"));

    // Paired with the stored B-0 arm: Nano 3/4, B-0 2/4 on the same four tasks.
    let cmp = &r["comparisons"]["standard"];
    assert_eq!(cmp["n_paired"], 4, "{cmp}");
    assert!((cmp["delta_accuracy"].as_f64().unwrap() - 0.25).abs() < 1e-9, "{cmp}");
    assert_eq!(r["primary"]["mode"], "standard");
    assert!(["confirmed", "refuted", "inconclusive"].contains(&r["primary"]["verdict"].as_str().unwrap()), "{r}");
    if cfg!(target_os = "linux") {
        // CPU of the serving process is measured per request (procfs).
        let tasks = r["tasks"]["nano"]["standard"].as_array().unwrap();
        assert!(tasks.iter().all(|t| t["cpu_s"].is_number()), "{tasks:?}");
    }
    assert!(root.join("out").join("hypothesis-corpus.json").exists());
    let stats = c.stats().await.unwrap();
    assert!(stats["by_route"]["neural"].as_u64().unwrap_or(0) >= 2, "{stats}");
    h.shutdown().await;
}
