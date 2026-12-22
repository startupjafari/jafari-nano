//! Engine behaviour with the mock inference backend and fake executors (no real model).

use async_trait::async_trait;
use nano_core::config::NanoConfig;
use nano_core::{
    BackendCapabilities, CancellationToken, CompatibilityReport, ExecCtx, ExecutionPlan, Executor, FinishReason,
    Footprint, GenOutput, GenRequest, GenStats, HardwareProfile, InferenceBackend, Message, Mode, ModelHandle, ModelId,
    ModelSpec, NanoError, NanoResult, NeuralTier, NormalizedRequest, Output, Planner, ProfileLimits, Request,
    ResourceSnapshot, Role, RouteDecision, RouteKind, RuntimeLimits, SessionId, Step, StepKind, StepOutput, TaskClass,
    TenantId, TokenSink,
};
use nano_engine::{Engine, EngineBuilder, Sampling};
use nano_infer::mock::{MockBackend, MockConfig};
use nano_infer::testing::{host_snapshot, write_synthetic_model};
use nano_infer::{BackendEntry, FixedSnapshot, ImportMode, ImportOptions, ManagerConfig, ModelManager, ModelRegistry};
use nano_router::{CatalogModel, QualityCostTable, StaticCatalog};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tempfile::TempDir;

const MIB: u64 = 1024 * 1024;

fn limits() -> ProfileLimits {
    HardwareProfile::C.limits()
}

fn snapshot(ram_mb: u64) -> Arc<FixedSnapshot> {
    let mut s = host_snapshot();
    s.ram_available_bytes = ram_mb * MIB;
    Arc::new(FixedSnapshot(s))
}

/// A Model Manager over `MockBackend` with synthetic models `small`/`std`/`deep`.
fn mock_manager(dir: &TempDir, mock: MockConfig, lim: ProfileLimits) -> ModelManager {
    mock_manager_and_backend(dir, mock, lim).0
}

/// The manager and the mock backend behind it (its counters record cancellations).
fn mock_manager_and_backend(dir: &TempDir, mock: MockConfig, lim: ProfileLimits) -> (ModelManager, Arc<MockBackend>) {
    let backend = Arc::new(MockBackend::new(mock));
    let registry = ModelRegistry::open_in_memory(dir.path(), &[]).unwrap();
    for (name, tier) in [("small", NeuralTier::Small), ("std", NeuralTier::Standard), ("deep", NeuralTier::Deep)] {
        let path = write_synthetic_model(dir.path(), &format!("{name}.gguf"));
        registry
            .add_local(
                &path,
                &ImportOptions {
                    id: Some(ModelId::new(name)),
                    mode: ImportMode::InPlace,
                    tier: Some(tier),
                    ..ImportOptions::default()
                },
            )
            .unwrap();
    }
    let m = ModelManager::builder(ManagerConfig::new(lim), Arc::new(registry))
        .local_backend(BackendEntry::new(backend.clone()))
        .snapshots(snapshot(8000))
        .build();
    (m, backend)
}

fn mock_engine(mock: MockConfig, lim: ProfileLimits) -> (Arc<Engine>, TempDir) {
    mock_engine_with(mock, lim, None)
}

/// `table: None` = the built-in measured table; `Some(empty)` = architectural defaults only.
fn mock_engine_with(mock: MockConfig, lim: ProfileLimits, table: Option<QualityCostTable>) -> (Arc<Engine>, TempDir) {
    let dir = TempDir::new().unwrap();
    let m = mock_manager(&dir, mock, lim);
    let mut b = EngineBuilder::new(NanoConfig::default())
        .limits(HardwareProfile::C, lim)
        .snapshots(snapshot(8000))
        .model_manager(m);
    if let Some(t) = table {
        b = b.quality_table(Arc::new(t));
    }
    (Arc::new(b.build().unwrap()), dir)
}

fn prompt(text: &str, mode: Mode) -> Request {
    let mut r = Request::prompt(text);
    r.mode = mode;
    r
}

/// A fake neural executor: answers per model id and records the prompts it saw.
#[derive(Debug, Default)]
struct FakeNeural {
    answers: Vec<(&'static str, &'static str)>,
    /// Probability of the least likely token per model id (reported when the step asks).
    min_prob: Vec<(&'static str, f32)>,
    seen: Mutex<Vec<Vec<Message>>>,
}

#[async_trait]
impl Executor for FakeNeural {
    fn route(&self) -> RouteKind {
        RouteKind::Neural
    }
    async fn execute(&self, step: &Step, ctx: &ExecCtx) -> NanoResult<StepOutput> {
        let StepKind::Neural { model, logprobs, .. } = &step.kind else { unreachable!() };
        let model = model.clone().unwrap();
        self.seen.lock().unwrap().push(ctx.request.request.messages.clone());
        let text = self.answers.iter().find(|(m, _)| *m == model.as_str()).map_or("ok", |(_, a)| *a);
        let logprob_min = self.min_prob.iter().find(|(m, _)| *logprobs && *m == model.as_str()).map(|(_, p)| p.ln());
        Ok(StepOutput {
            output: Output::Text(text.into()),
            executor: format!("fake:{model}"),
            confidence: 0.0,
            model: Some(model),
            gen_stats: Some(GenStats { prompt_tokens: 3, completion_tokens: 2, logprob_min, ..GenStats::default() }),
            elapsed_ms: 1.0,
        })
    }
}

fn static_catalog() -> Arc<StaticCatalog> {
    Arc::new(StaticCatalog {
        models: vec![
            CatalogModel { id: ModelId::new("small"), tier: NeuralTier::Small, ram_bytes: 700 * MIB, loaded: false },
            CatalogModel { id: ModelId::new("std"), tier: NeuralTier::Standard, ram_bytes: 1500 * MIB, loaded: false },
            CatalogModel { id: ModelId::new("deep"), tier: NeuralTier::Deep, ram_bytes: 3000 * MIB, loaded: false },
        ],
        by_class: vec![],
    })
}

fn fake_engine(fake: Arc<FakeNeural>, table: Option<&str>, ram_mb: u64, cfg: NanoConfig) -> Engine {
    let mut b = EngineBuilder::new(cfg)
        .limits(HardwareProfile::D, HardwareProfile::D.limits())
        .snapshots(snapshot(ram_mb))
        .neural_executor(fake)
        .catalog(static_catalog());
    if let Some(t) = table {
        b = b.quality_table(Arc::new(QualityCostTable::from_json(t).unwrap()));
    }
    b.build().unwrap()
}

#[tokio::test]
async fn algorithmic_answer_needs_no_model() {
    let e = EngineBuilder::new(NanoConfig::default())
        .limits(HardwareProfile::A, HardwareProfile::A.limits())
        .snapshots(Arc::new(FixedSnapshot(ResourceSnapshot::default())))
        .build()
        .unwrap();
    let r = e.run(Request::prompt("Сколько будет 19 * 13? Ответь только числом."), None).await.unwrap();
    assert_eq!(r.text(), "247");
    assert_eq!(r.provenance.route, RouteKind::Algorithmic);
    assert_eq!(r.provenance.executor, "algo.arith");
    assert!(r.provenance.model.is_none());
    let d = r.provenance.decision.as_ref().unwrap();
    assert_eq!(d.decided_by, "detector:arith");
    assert!(d.reasons.iter().any(|x| x.starts_with("attempt: algorithmic")), "{:?}", d.reasons);
    // Without any model a neural request fails with a clear error, not a fake answer.
    let err = e.run(Request::prompt("Напиши стихотворение про осень"), None).await.unwrap_err();
    assert!(matches!(err, NanoError::NotFound { .. } | NanoError::Unsupported(_)), "{err:?}");
}

#[tokio::test]
async fn neural_path_streams_and_reports_provenance() {
    let mock = MockConfig { default_response: "The cat is sleeping.".into(), ..MockConfig::default() };
    let (e, _d) = mock_engine(mock, limits());
    let (tx, mut rx) = tokio::sync::mpsc::channel(64);
    let r = e.run(prompt("Переведи на английский: «Кошка спит.»", Mode::Fast), Some(tx)).await.unwrap();
    assert_eq!(r.text(), "The cat is sleeping.");
    assert_eq!(r.provenance.route, RouteKind::Neural);
    assert_eq!(r.provenance.model.as_ref().unwrap().as_str(), "small");
    assert!(r.stats.completion_tokens > 0 && r.stats.ttft_ms.is_some());
    let mut streamed = String::new();
    while let Ok(t) = rx.try_recv() {
        streamed.push_str(&t);
    }
    assert_eq!(streamed, r.text(), "Fast mode cannot escalate: tokens stream live");
    let s = e.stats();
    assert_eq!(s.by_route.get("neural"), Some(&1));
    assert_eq!(s.loaded_models.len(), 1);
    e.shutdown().await;
}

#[tokio::test]
async fn math_word_is_program_aided() {
    let mock = MockConfig {
        rules: vec![("Выражение:".into(), "5+3*4".into())],
        default_response: "не знаю".into(),
        ..MockConfig::default()
    };
    // Architectural default (no formalize-vs-direct measurement): HYBRID.
    let (e, _d) = mock_engine_with(mock, limits(), Some(QualityCostTable::empty()));
    let q = "В корзине было 5 яблок. Положили ещё 3 пакета по 4 яблока. Сколько яблок стало в корзине? Ответь только числом.";
    let r = e.run(prompt(q, Mode::Standard), None).await.unwrap();
    let d = r.provenance.decision.clone().unwrap();
    assert_eq!(d.class, TaskClass::MathWord, "{:?}", d.reasons);
    assert_eq!(r.provenance.route, RouteKind::Hybrid, "{:#?} {:?}", d.reasons, r.text());
    assert_eq!(r.provenance.executor, "algo.arith");
    assert_eq!(r.text(), "17");
    assert!(r.provenance.model.is_some(), "the model that formalized is reported");
    e.shutdown().await;
}

#[tokio::test]
async fn refused_compute_step_replans_to_direct_neural() {
    let mock = MockConfig { default_response: "Стало 17 яблок.".into(), ..MockConfig::default() };
    let (e, _d) = mock_engine_with(mock, limits(), Some(QualityCostTable::empty()));
    let q = "В корзине было 5 яблок. Положили ещё 3 пакета по 4 яблока. Сколько яблок стало в корзине?";
    let r = e.run(prompt(q, Mode::Fast), None).await.unwrap();
    assert_eq!(r.provenance.route, RouteKind::Neural);
    let d = r.provenance.decision.unwrap();
    assert!(d.decided_by.starts_with("replan:"), "{}", d.decided_by);
    assert_eq!(e.stats().replans, 1);
    assert_eq!(e.router().stats().replans, 1);
    e.shutdown().await;
}

/// A table where the small tier measures better for every class, so Standard starts small.
fn escalation_table() -> String {
    let entries: Vec<String> = TaskClass::ALL
        .iter()
        .flat_map(|c| {
            [("small", 0.9), ("standard", 0.8)].map(|(t, q)| {
                format!(r#"{{"class":"{}","option":"neural:{t}","n":25,"quality":{q},"source":"t"}}"#, c.as_str())
            })
        })
        .collect();
    format!(r#"{{"version":1,"sources":[{{"id":"t","kind":"test"}}],"entries":[{}]}}"#, entries.join(","))
}

/// A cascade keeps the small model's confident answer and escalates an unsure one.
#[tokio::test]
async fn cascade_escalates_only_unsure_answers() {
    let table = r#"{"version":1,"sources":[{"id":"t","kind":"test"}],"entries":[
        {"class":"chat_simple","option":"neural:small","n":50,"quality":0.80,"cpu_s_per_task":0.4,"source":"t"},
        {"class":"chat_simple","option":"neural:standard","n":50,"quality":0.90,"cpu_s_per_task":1.0,"source":"t"},
        {"class":"chat_simple","option":"cascade:small","n":50,"quality":0.90,"cpu_s_per_task":0.6,"gate_min_prob":0.7,"source":"t"}
    ]}"#;
    let q = "Какой город — столица Казахстана? Ответь одним словом.";
    for (p, want, escalated) in [(0.95, "Астана", 0), (0.3, "Астана (std)", 1)] {
        let fake = Arc::new(FakeNeural {
            answers: vec![("small", "Астана"), ("std", "Астана (std)")],
            min_prob: vec![("small", p)],
            ..Default::default()
        });
        let e = fake_engine(fake, Some(table), 8000, NanoConfig::default());
        let r = e.run(prompt(q, Mode::Standard), None).await.unwrap();
        let d = r.provenance.decision.clone().unwrap();
        assert_eq!(r.text(), want, "{:?}", d.reasons);
        assert_eq!(r.provenance.escalations.len(), escalated, "{:?}", r.provenance.escalations);
        if escalated > 0 {
            assert!(
                r.provenance.escalations[0].reason.starts_with("min_token_prob>="),
                "{:?}",
                r.provenance.escalations
            );
        }
    }
}

#[tokio::test]
async fn miscopied_extraction_escalates() {
    let table = r#"{"version":1,"sources":[{"id":"t","kind":"test"}],"entries":[
        {"class":"extract_structured","option":"neural:small","n":50,"quality":1.0,"cpu_s_per_task":2.7,"source":"t"},
        {"class":"extract_structured","option":"neural:standard","n":50,"quality":1.0,"cpu_s_per_task":6.2,"source":"t"}
    ]}"#;
    let q = "Извлеки данные и верни только JSON с ключами \"city\", \"people\" (число). Текст: \"Встреча в Алматы, придут 5 человек.\"";
    for (small, want, escalated) in [
        (r#"{"city": "Алматы", "people": 5}"#, r#"{"city": "Алматы", "people": 5}"#, 0),
        (r#"{"city": "Алмата", "people": 5}"#, r#"{"city": "Алматы", "people": 5} "#, 1),
    ] {
        let fake = Arc::new(FakeNeural {
            answers: vec![("small", small), ("std", r#"{"city": "Алматы", "people": 5} "#)],
            ..Default::default()
        });
        let e = fake_engine(fake, Some(table), 8000, NanoConfig::default());
        let r = e.run(prompt(q, Mode::Standard), None).await.unwrap();
        let d = r.provenance.decision.clone().unwrap();
        assert_eq!(d.class, TaskClass::ExtractStructured, "{:?}", d.reasons);
        assert_eq!(r.text(), want, "{:?}", d.reasons);
        assert_eq!(r.provenance.escalations.len(), escalated, "{:?}", r.provenance.escalations);
        if escalated > 0 {
            assert!(
                r.provenance.escalations[0].reason.starts_with("json_values_in_text: not in the request: Алмата"),
                "{:?}",
                r.provenance.escalations
            );
        }
    }
}

#[tokio::test]
async fn validation_failure_escalates_to_the_next_tier() {
    let fake = Arc::new(FakeNeural {
        answers: vec![("small", "примерно восемь тысяч"), ("std", "8849")],
        ..Default::default()
    });
    let table = escalation_table();
    let e = fake_engine(fake.clone(), Some(&table), 8000, NanoConfig::default());
    let q = "Какая высота Эвереста в метрах? Ответь только числом.";
    let r = e.run(prompt(q, Mode::Standard), None).await.unwrap();
    let d = r.provenance.decision.clone().unwrap();
    assert_eq!(r.text(), "8849", "{:?}", d.reasons);
    assert_eq!(r.provenance.escalations.len(), 1);
    assert!(r.provenance.escalations[0].reason.starts_with("format_length"), "{:?}", r.provenance.escalations);
    assert_eq!(r.provenance.model.unwrap().as_str(), "std");
    assert_eq!(e.router().stats().escalations, 1);
    // Fast mode never escalates: the failing answer is returned as is.
    let r = e.run(prompt(q, Mode::Fast), None).await.unwrap();
    assert_eq!(r.text(), "примерно восемь тысяч");
    assert!(r.provenance.escalations.is_empty());
}

#[tokio::test]
async fn plan_is_downgraded_under_memory_pressure() {
    let fake = Arc::new(FakeNeural::default());
    let e = fake_engine(fake, None, 1200, NanoConfig::default());
    let r = e.run(prompt("Напиши короткий рассказ про дракона", Mode::Deep), None).await.unwrap();
    assert!(r.provenance.degraded);
    assert_eq!(r.provenance.model.unwrap().as_str(), "small");
    let d = r.provenance.decision.unwrap();
    assert!(d.reasons.iter().any(|x| x.contains("does not fit")), "{:?}", d.reasons);
}

#[tokio::test]
async fn cancel_stops_a_running_request() {
    let mock = MockConfig {
        token_delay: Duration::from_millis(50),
        default_response: "word ".repeat(200),
        ..MockConfig::default()
    };
    let (e, _d) = mock_engine(mock, limits());
    let req = prompt("Напиши длинную историю про море", Mode::Fast);
    let id = req.id.clone();
    let e2 = e.clone();
    let h = tokio::spawn(async move { e2.run(req, None).await });
    for _ in 0..200 {
        if e.cancel(&id) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let res = tokio::time::timeout(Duration::from_secs(5), h).await.unwrap().unwrap();
    assert!(matches!(res, Err(NanoError::Cancelled)), "{res:?}");
    assert!(!e.cancel(&id), "finished requests leave the registry");
    assert_eq!(e.stats().errors_by_code.get("cancelled"), Some(&1));
    e.shutdown().await;
}

/// A cancel or a timeout must reach the backend's cancel token (so nano-infer can confirm
/// the stop and kill a runtime stuck in prompt processing), not just drop the step future.
#[tokio::test]
async fn cancel_and_timeout_reach_the_backend() {
    let mock = MockConfig {
        token_delay: Duration::from_millis(50),
        default_response: "word ".repeat(200),
        ..MockConfig::default()
    };
    let dir = TempDir::new().unwrap();
    let (m, backend) = mock_manager_and_backend(&dir, mock, limits());
    let e = Arc::new(
        EngineBuilder::new(NanoConfig::default())
            .limits(HardwareProfile::C, limits())
            .snapshots(snapshot(8000))
            .model_manager(m)
            .quality_table(Arc::new(QualityCostTable::empty()))
            .build()
            .unwrap(),
    );
    let cancels = || backend.counters.cancels.load(std::sync::atomic::Ordering::SeqCst);
    let active = || backend.counters.active.load(std::sync::atomic::Ordering::SeqCst);

    // Cancel while the backend is generating.
    let req = prompt("Напиши длинную историю про море", Mode::Fast);
    let id = req.id.clone();
    let e2 = e.clone();
    let h = tokio::spawn(async move { e2.run(req, None).await });
    for _ in 0..400 {
        if active() > 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(active(), 1, "generation started");
    assert!(e.cancel(&id));
    let res = tokio::time::timeout(Duration::from_secs(5), h).await.unwrap().unwrap();
    assert!(matches!(res, Err(NanoError::Cancelled)), "{res:?}");
    assert_eq!(cancels(), 1, "the backend observed the cancellation");
    assert_eq!(active(), 0, "the generation has finished when run() returns");

    // Step timeout (request deadline).
    let mut req = prompt("Напиши длинную историю про горы", Mode::Fast);
    req.overrides.max_latency_ms = Some(300);
    let res = e.run(req, None).await;
    assert!(matches!(res, Err(NanoError::Timeout(_))), "{res:?}");
    assert_eq!(cancels(), 2, "the backend observed the timeout's cancellation");
    assert_eq!(active(), 0);
    e.shutdown().await;
}

#[tokio::test]
async fn deadline_is_enforced() {
    let mock = MockConfig {
        token_delay: Duration::from_millis(100),
        default_response: "word ".repeat(100),
        ..MockConfig::default()
    };
    let mut req = prompt("Напиши длинную историю про горы", Mode::Fast);
    req.overrides.max_latency_ms = Some(150);

    // With the measured table the planner refuses up front: the smallest tier's measured
    // p95 latency is far above 150 ms, so no compute is spent on a request that cannot fit.
    let (e, _d) = mock_engine(mock.clone(), limits());
    let res = e.run(req.clone(), None).await;
    assert!(matches!(&res, Err(NanoError::ResourceExhausted(m)) if m.contains("latency")), "{res:?}");
    e.shutdown().await;

    // Without latency measurements the plan runs and the engine enforces the deadline.
    let dir = TempDir::new().unwrap();
    let e = EngineBuilder::new(NanoConfig::default())
        .limits(HardwareProfile::C, limits())
        .snapshots(snapshot(8000))
        .model_manager(mock_manager(&dir, mock, limits()))
        .quality_table(Arc::new(QualityCostTable::empty()))
        .build()
        .unwrap();
    let t0 = std::time::Instant::now();
    let res = e.run(req, None).await;
    assert!(matches!(res, Err(NanoError::Timeout(_))), "{res:?}");
    assert!(t0.elapsed() < Duration::from_secs(2), "stopped at the deadline, not after the generation");
    e.shutdown().await;
}

#[tokio::test]
async fn full_queue_is_rejected() {
    let lim = ProfileLimits { max_parallel_inference: 1, queue_capacity: 1, ..limits() };
    let mock = MockConfig {
        token_delay: Duration::from_millis(50),
        default_response: "word ".repeat(100),
        ..MockConfig::default()
    };
    let (e, _d) = mock_engine(mock, lim);
    let mut handles = Vec::new();
    for i in 0..2 {
        let e2 = e.clone();
        handles.push(tokio::spawn(async move {
            e2.run(prompt(&format!("Напиши историю номер {i}"), Mode::Fast), None).await
        }));
    }
    for _ in 0..200 {
        if e.in_flight() == 2 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(e.in_flight(), 2);
    let res = e.run(prompt("Ещё одна история", Mode::Fast), None).await;
    assert!(matches!(res, Err(NanoError::ResourceExhausted(_))), "{res:?}");
    assert_eq!(e.stats().queue_depth, 1, "one request waits for the single neural slot");
    e.shutdown().await;
    for h in handles {
        assert!(matches!(h.await.unwrap(), Err(NanoError::Cancelled)));
    }
    assert!(matches!(e.run(Request::prompt("2+2"), None).await, Err(NanoError::NotReady(_))));
}

#[tokio::test]
async fn repeated_algorithmic_request_hits_the_exact_cache() {
    let (e, _d) = mock_engine(MockConfig::default(), limits());
    let a = e.run(Request::prompt("Переведи 5 км в мили"), None).await.unwrap();
    assert!(a.provenance.cache_layer.is_none());
    let b = e.run(Request::prompt("переведи   5 КМ в мили"), None).await.unwrap();
    assert_eq!(b.provenance.cache_layer.as_deref(), Some("exact"));
    assert_eq!(b.text(), a.text());
    // Neural answers are not cached.
    let c1 = e.run(prompt("Напиши стихотворение про осень", Mode::Fast), None).await.unwrap();
    let c2 = e.run(prompt("Напиши стихотворение про осень", Mode::Fast), None).await.unwrap();
    assert!(c1.provenance.cache_layer.is_none() && c2.provenance.cache_layer.is_none());
    assert_eq!(e.stats().cache_hits.get("exact"), Some(&1));
    e.shutdown().await;
}

#[tokio::test]
async fn memory_is_isolated_per_tenant() {
    let fake = Arc::new(FakeNeural::default());
    let e = fake_engine(fake.clone(), None, 8000, NanoConfig::default());
    let session = SessionId::new("s1");
    let ask = |tenant: &str, text: &str| {
        let mut r = prompt(text, Mode::Fast);
        r.tenant = TenantId::new(tenant);
        r.session = Some(session.clone());
        r.use_memory = true;
        r
    };
    e.run(ask("alice", "Меня зовут Анна, запомни это."), None).await.unwrap();
    e.run(ask("bob", "Как меня зовут?"), None).await.unwrap();
    e.run(ask("alice", "Как меня зовут?"), None).await.unwrap();
    let seen = fake.seen.lock().unwrap();
    let has_anna = |msgs: &Vec<Message>| msgs.iter().any(|m| m.content.contains("Анна"));
    assert!(!has_anna(&seen[1]), "bob must not see alice's session: {:?}", seen[1]);
    assert!(has_anna(&seen[2]), "alice sees her own history: {:?}", seen[2]);
    assert_eq!(seen[2].last().unwrap().role, Role::User);
    assert_eq!(seen[2].last().unwrap().content, "Как меня зовут?");
}

#[tokio::test]
async fn explain_plans_without_running() {
    let fake = Arc::new(FakeNeural::default());
    let e = fake_engine(fake.clone(), None, 8000, NanoConfig::default());
    let x = e.explain(prompt("Найди документы про отпуск", Mode::Standard));
    assert_eq!(x.decision.class, TaskClass::Search);
    assert!(x.plan.is_none() && x.plan_error.unwrap().contains("knowledge engine"));
    let x = e.explain(prompt("Напиши стихотворение про осень", Mode::Deep));
    assert!(matches!(x.plan.unwrap().steps[0].kind, StepKind::Neural { thinking: true, .. }));
    assert!(fake.seen.lock().unwrap().is_empty());
    assert_eq!(e.router().stats().decisions, 0, "explain does not record history");
}

// ------------------------------------------------------------------ compose, sampling,
// memory history, deadline (interactive-quality fix 2026-12-03)

/// Mock backend that records every generation request (messages and sampling).
#[derive(Debug)]
struct Recording {
    inner: MockBackend,
    seen: Mutex<Vec<GenRequest>>,
}

impl Recording {
    fn seen(&self) -> Vec<GenRequest> {
        self.seen.lock().unwrap().clone()
    }
}

#[async_trait]
impl InferenceBackend for Recording {
    fn id(&self) -> &str {
        self.inner.id()
    }
    fn capabilities(&self) -> BackendCapabilities {
        self.inner.capabilities()
    }
    fn footprint(&self, spec: &ModelSpec, limits: &RuntimeLimits) -> Footprint {
        self.inner.footprint(spec, limits)
    }
    fn compatibility(&self, spec: &ModelSpec, limits: &RuntimeLimits, res: &ResourceSnapshot) -> CompatibilityReport {
        self.inner.compatibility(spec, limits, res)
    }
    async fn load(
        &self,
        spec: &ModelSpec,
        limits: &RuntimeLimits,
        cancel: CancellationToken,
    ) -> NanoResult<ModelHandle> {
        self.inner.load(spec, limits, cancel).await
    }
    async fn unload(&self, handle: &ModelHandle) -> NanoResult<()> {
        self.inner.unload(handle).await
    }
    async fn generate(
        &self,
        handle: &ModelHandle,
        req: GenRequest,
        sink: Option<TokenSink>,
        cancel: CancellationToken,
    ) -> NanoResult<GenOutput> {
        self.seen.lock().unwrap().push(req.clone());
        self.inner.generate(handle, req, sink, cancel).await
    }
    async fn tokenize(&self, handle: &ModelHandle, text: &str) -> NanoResult<Vec<u32>> {
        self.inner.tokenize(handle, text).await
    }
    async fn health(&self, handle: &ModelHandle) -> NanoResult<()> {
        self.inner.health(handle).await
    }
}

/// Plans what the test says: `plan` first, `fallback` after a re-plan, `escalation` after a
/// validation failure of `plan`.
#[derive(Debug)]
struct FixedPlanner {
    plan: ExecutionPlan,
    fallback: ExecutionPlan,
    escalation: Option<ExecutionPlan>,
}

impl Planner for FixedPlanner {
    fn plan(&self, d: &RouteDecision, _req: &NormalizedRequest, _res: &ResourceSnapshot) -> NanoResult<ExecutionPlan> {
        Ok(if d.decided_by.starts_with(nano_router::REPLAN_PREFIX) { self.fallback.clone() } else { self.plan.clone() })
    }
    fn escalate(
        &self,
        failed: &ExecutionPlan,
        _reason: &str,
        _req: &NormalizedRequest,
        _res: &ResourceSnapshot,
    ) -> Option<ExecutionPlan> {
        self.escalation.clone().filter(|_| *failed == self.plan)
    }
}

fn neural_step(formalize: bool, compose: bool) -> Step {
    Step {
        kind: StepKind::Neural {
            tier: NeuralTier::Standard,
            model: Some(ModelId::new("std")),
            max_tokens: 256,
            context_tokens: 4096,
            thinking: false,
            formalize,
            compose,
            json_schema: None,
            logprobs: false,
        },
        timeout_ms: 60_000,
    }
}

fn algo_step() -> Step {
    Step { kind: StepKind::Algorithmic { handler: "auto".into() }, timeout_ms: 5_000 }
}

fn fixed_plan(route: RouteKind, steps: Vec<Step>) -> ExecutionPlan {
    ExecutionPlan {
        route,
        steps,
        validators: Vec::new(),
        max_escalations: 0,
        degraded: false,
        reasons: vec!["fixed test plan".into()],
    }
}

/// An engine with the real `NeuralExecutor` over a recording mock backend and a fixed planner.
fn recording_engine(
    mock: MockConfig,
    plan: ExecutionPlan,
    sampling: Option<Sampling>,
) -> (Arc<Engine>, Arc<Recording>, TempDir) {
    recording_engine_with(mock, plan, None, sampling)
}

fn recording_engine_with(
    mock: MockConfig,
    plan: ExecutionPlan,
    escalation: Option<ExecutionPlan>,
    sampling: Option<Sampling>,
) -> (Arc<Engine>, Arc<Recording>, TempDir) {
    recording_engine_full(mock, plan, escalation, sampling, None)
}

fn recording_engine_full(
    mock: MockConfig,
    plan: ExecutionPlan,
    escalation: Option<ExecutionPlan>,
    sampling: Option<Sampling>,
    retrieval: Option<Arc<dyn Executor>>,
) -> (Arc<Engine>, Arc<Recording>, TempDir) {
    let dir = TempDir::new().unwrap();
    let backend = Arc::new(Recording { inner: MockBackend::new(mock), seen: Mutex::new(Vec::new()) });
    let registry = ModelRegistry::open_in_memory(dir.path(), &[]).unwrap();
    let path = write_synthetic_model(dir.path(), "std.gguf");
    registry
        .add_local(
            &path,
            &ImportOptions {
                id: Some(ModelId::new("std")),
                mode: ImportMode::InPlace,
                tier: Some(NeuralTier::Standard),
                ..ImportOptions::default()
            },
        )
        .unwrap();
    let m = ModelManager::builder(ManagerConfig::new(limits()), Arc::new(registry))
        .local_backend(BackendEntry::new(backend.clone()))
        .snapshots(snapshot(8000))
        .build();
    let fallback = fixed_plan(RouteKind::Neural, vec![neural_step(false, false)]);
    let mut b = EngineBuilder::new(NanoConfig::default())
        .limits(HardwareProfile::C, limits())
        .snapshots(snapshot(8000))
        .model_manager(m)
        .planner(Arc::new(FixedPlanner { plan, fallback, escalation }));
    if let Some(s) = sampling {
        b = b.sampling(s);
    }
    if let Some(r) = retrieval {
        b = b.retrieval_executor(r, false);
    }
    (Arc::new(b.build().unwrap()), backend, dir)
}

/// A retrieval executor that returns fixed citations.
#[derive(Debug)]
struct FixedRetrieval(Vec<nano_core::Citation>);

#[async_trait]
impl Executor for FixedRetrieval {
    fn route(&self) -> RouteKind {
        RouteKind::Retrieval
    }
    async fn execute(&self, _step: &Step, _ctx: &ExecCtx) -> NanoResult<StepOutput> {
        Ok(StepOutput {
            output: Output::Chunks(self.0.clone()),
            executor: "fixed.retrieval".into(),
            confidence: 0.5,
            model: None,
            gen_stats: None,
            elapsed_ms: 0.1,
        })
    }
}

fn cite(document_id: &str, text: &str) -> nano_core::Citation {
    nano_core::Citation {
        document_id: document_id.into(),
        source: "message".into(),
        chunk_id: format!("{document_id}#0"),
        text: text.into(),
        start: 0,
        end: text.len(),
        score: 1.0,
    }
}

#[tokio::test]
async fn passages_of_an_inline_document_replace_it_in_the_prompt() {
    let document = (0..8)
        .map(|i| format!("Section {i}. The depot in town {i} opens at {} o'clock and closes in the evening.", 7 + i))
        .collect::<Vec<_>>()
        .join("\n\n");
    let question = "When does the depot in town 3 open?";
    let text = format!("{document}\n\n{question}");
    let retrieval_step =
        Step { kind: StepKind::Retrieval { k: 3, rerank: false, collections: Vec::new() }, timeout_ms: 5_000 };
    let plan = fixed_plan(RouteKind::Hybrid, vec![retrieval_step.clone(), neural_step(false, false)]);
    let passage = "Section 3. The depot in town 3 opens at 10 o'clock and closes in the evening.";
    let mock = MockConfig { rules: vec![("Section 3.".into(), "At 10 o'clock.".into())], ..MockConfig::default() };
    let (e, rec, _d) =
        recording_engine_full(mock, plan, None, None, Some(Arc::new(FixedRetrieval(vec![cite("inline", passage)]))));
    let r = e.run(prompt(&text, Mode::Standard), None).await.unwrap();
    assert_eq!(r.text(), "At 10 o'clock.");
    let user = rec.seen()[0].messages.iter().rev().find(|m| m.role == Role::User).unwrap().content.clone();
    assert_eq!(user, format!("{passage}\n\n{question}"), "the user's message with the passages only");
    // The passages are the user's own text: no data block of knowledge-base fragments.
    assert!(rec.seen()[0].messages.iter().all(|m| !m.content.contains("<documents")));
    assert_eq!(r.citations.len(), 1, "the passages are still the cited sources");
    e.shutdown().await;

    // Passages from the knowledge base: the question stays as the user wrote it.
    let plan = fixed_plan(RouteKind::Hybrid, vec![retrieval_step, neural_step(false, false)]);
    let mock = MockConfig { rules: vec![("Section 3.".into(), "At 10.".into())], ..MockConfig::default() };
    let (e, rec, _d) =
        recording_engine_full(mock, plan, None, None, Some(Arc::new(FixedRetrieval(vec![cite("kb-doc", passage)]))));
    e.run(prompt(&text, Mode::Standard), None).await.unwrap();
    let user = rec.seen()[0].messages.iter().rev().find(|m| m.role == Role::User).unwrap().content.clone();
    assert!(user.contains("Section 6."), "{user}");
    e.shutdown().await;
}

fn drain(rx: &mut tokio::sync::mpsc::Receiver<String>) -> String {
    let mut s = String::new();
    while let Ok(t) = rx.try_recv() {
        s.push_str(&t);
    }
    s
}

#[tokio::test]
async fn compose_writes_the_answer_around_the_computed_value() {
    let q = "Сколько будет 19 * 13?";
    let answer = "Умножим по шагам: 19 * 10 = 190, 19 * 3 = 57, итого 190 + 57 = 247.";
    let mock = MockConfig { rules: vec![(q.into(), answer.into())], ..MockConfig::default() };
    let plan = fixed_plan(RouteKind::Hybrid, vec![algo_step(), neural_step(false, true)]);
    let (e, rec, _d) = recording_engine(mock, plan, None);
    let (tx, mut rx) = tokio::sync::mpsc::channel(256);
    let r = e.run(prompt(q, Mode::Standard), Some(tx)).await.unwrap();
    assert_eq!(r.text(), answer);
    assert_eq!(drain(&mut rx), answer, "the compose step streams to the client");
    assert_eq!(r.provenance.route, RouteKind::Hybrid, "the route stays as planned");
    assert!(r.provenance.executor.starts_with("mock:std"), "{}", r.provenance.executor);
    assert_eq!(r.provenance.model.as_ref().unwrap().as_str(), "std");
    assert_eq!(r.finish_reason, Some(FinishReason::Stop));
    let seen = rec.seen();
    assert_eq!(seen.len(), 1);
    let msgs = &seen[0].messages;
    assert_eq!(msgs.len(), 2, "{msgs:?}");
    assert_eq!(msgs[0].role, Role::System);
    assert!(msgs[0].content.contains("используй именно эти значения): 247."), "{}", msgs[0].content);
    assert_eq!(msgs[1], Message::user(q));
    // Default config: chat sampling with the full step budget.
    let p = &seen[0].params;
    assert_eq!((p.temperature, p.top_p, p.top_k, p.presence_penalty), (0.7, 0.8, 20, 1.0));
    assert_eq!((p.max_tokens, p.seed), (256, Some(42)));
    // Not cached as an algorithmic answer: the model wrote it.
    let again = e.run(prompt(q, Mode::Standard), None).await.unwrap();
    assert!(again.provenance.cache_layer.is_none());
    e.shutdown().await;
}

#[tokio::test]
async fn formalize_compute_compose_and_greedy_sampling() {
    let q = "В корзине было 5 яблок. Положили ещё 3 пакета по 4 яблока. Сколько яблок стало? Объясни по шагам.";
    let answer = "Было 5 яблок, добавили 3 * 4 = 12, стало 5 + 12 = 17.";
    let mock = MockConfig {
        rules: vec![("Выражение:".into(), "5+3*4".into()), ("В корзине".into(), answer.into())],
        ..MockConfig::default()
    };
    let plan = fixed_plan(RouteKind::Hybrid, vec![neural_step(true, false), algo_step(), neural_step(false, true)]);
    let (e, rec, _d) = recording_engine(mock, plan, Some(Sampling::Greedy));
    let (tx, mut rx) = tokio::sync::mpsc::channel(256);
    let r = e.run(prompt(q, Mode::Standard), Some(tx)).await.unwrap();
    assert_eq!(r.text(), answer);
    assert_eq!(drain(&mut rx), answer, "only the compose step streams");
    assert_eq!(r.provenance.route, RouteKind::Hybrid);
    let seen = rec.seen();
    assert_eq!(seen.len(), 2, "formalize + compose");
    assert!(seen[0].messages[1].content.ends_with("Выражение:"));
    assert_eq!(seen[0].params.temperature, 0.0, "formalize is greedy");
    let sys = &seen[1].messages[0];
    assert_eq!(sys.role, Role::System);
    assert!(sys.content.contains("): 5+3*4 = 17."), "{}", sys.content);
    assert_eq!(seen[1].messages[1], Message::user(q));
    let p = &seen[1].params;
    assert_eq!((p.temperature, p.presence_penalty, p.seed), (0.0, 0.0, Some(42)), "greedy setting");
    e.shutdown().await;
}

#[tokio::test]
async fn self_consistency_composes_around_the_winning_sample_only() {
    let q = "В корзине было 5 яблок. Положили ещё 3 пакета по 4 яблока. Сколько яблок стало? Объясни по шагам.";
    let mock = MockConfig {
        rules: vec![("Выражение:".into(), "5+3*4".into()), ("В корзине".into(), "Стало 17.".into())],
        ..MockConfig::default()
    };
    let plan = fixed_plan(RouteKind::Hybrid, vec![neural_step(true, false), algo_step(), neural_step(false, true)]);
    let (e, rec, _d) = recording_engine(mock, plan, None);
    // Deep mode: three program-aided samples at most; two equal values are a majority.
    let r = e.run(prompt(q, Mode::Deep), None).await.unwrap();
    assert_eq!(r.text(), "Стало 17.");
    let seen = rec.seen();
    assert_eq!(seen.len(), 3, "two formalize samples, then one compose");
    assert_eq!((seen[0].params.temperature, seen[0].params.seed), (0.0, Some(42)));
    assert_eq!((seen[1].params.temperature, seen[1].params.seed), (0.7, Some(43)));
    let sys = &seen[2].messages[0].content;
    assert_eq!(sys.matches("5+3*4 = 17").count(), 1, "{sys}");
    assert_eq!((seen[2].params.temperature, seen[2].params.seed), (0.7, Some(42)), "chat answer, not a sample");
    e.shutdown().await;
}

#[tokio::test]
async fn compose_plan_replans_when_the_algorithm_refuses() {
    let q = "Напиши стихотворение про осень";
    let mock = MockConfig {
        default_response: "Листья кружат над землёй.".into(), ..MockConfig::default()
    };
    let plan = fixed_plan(RouteKind::Hybrid, vec![algo_step(), neural_step(false, true)]);
    let (e, rec, _d) = recording_engine(mock, plan, None);
    let r = e.run(prompt(q, Mode::Standard), None).await.unwrap();
    assert_eq!(r.text(), "Листья кружат над землёй.");
    assert_eq!(r.provenance.route, RouteKind::Neural);
    assert!(r.provenance.decision.unwrap().decided_by.starts_with(nano_router::REPLAN_PREFIX));
    assert_eq!(e.stats().replans, 1);
    let seen = rec.seen();
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].messages, vec![Message::user(q)], "a direct answer: no verified values");
    e.shutdown().await;
}

#[tokio::test]
async fn cancel_stops_a_streaming_compose_step() {
    let q = "Сколько будет 19 * 13?";
    let mock = MockConfig {
        token_delay: Duration::from_millis(50),
        rules: vec![(q.into(), "шаг ".repeat(200))],
        ..MockConfig::default()
    };
    let plan = fixed_plan(RouteKind::Hybrid, vec![algo_step(), neural_step(false, true)]);
    let (e, _rec, _d) = recording_engine(mock, plan, None);
    let req = prompt(q, Mode::Standard);
    let id = req.id.clone();
    let (tx, mut rx) = tokio::sync::mpsc::channel(256);
    let e2 = e.clone();
    let h = tokio::spawn(async move { e2.run(req, Some(tx)).await });
    // Cancel once text is streaming: the partial text is not turned into an answer.
    assert!(tokio::time::timeout(Duration::from_secs(5), rx.recv()).await.unwrap().is_some());
    assert!(e.cancel(&id));
    let res = tokio::time::timeout(Duration::from_secs(5), h).await.unwrap().unwrap();
    assert!(matches!(res, Err(NanoError::Cancelled)), "{res:?}");
    assert_eq!(e.stats().errors_by_code.get("cancelled"), Some(&1));
    e.shutdown().await;
}

/// The deadline stops the final, streaming step after text reached the client: the client
/// gets that text with finish reason `length`, not an error after a half-streamed answer.
#[tokio::test]
async fn deadline_during_streaming_finishes_with_the_partial_text() {
    let mock = MockConfig {
        token_delay: Duration::from_millis(40),
        default_response: "word ".repeat(200),
        ..MockConfig::default()
    };
    // 256 output tokens at 40 ms each cannot finish within 600 ms.
    let plan = fixed_plan(RouteKind::Neural, vec![neural_step(false, false)]);
    let (e, rec, _d) = recording_engine(mock, plan, None);
    let mut req = prompt("Напиши длинную историю про горы", Mode::Fast);
    req.overrides.max_latency_ms = Some(600);
    let (tx, mut rx) = tokio::sync::mpsc::channel(1024);
    let t0 = std::time::Instant::now();
    let r = e.run(req, Some(tx)).await.unwrap();
    assert!(t0.elapsed() < Duration::from_secs(3), "stopped at the deadline");
    let streamed = drain(&mut rx);
    assert!(!r.text().is_empty() && r.text().starts_with("word"), "{:?}", r.text());
    assert_eq!(r.text(), streamed.trim(), "the response is exactly what the client saw");
    assert!(r.text().len() < "word ".repeat(200).trim().len(), "the answer was cut");
    assert_eq!(r.finish_reason, Some(FinishReason::Length));
    assert!(r.stats.completion_tokens > 0);
    assert_eq!(rec.inner.counters.cancels.load(std::sync::atomic::Ordering::SeqCst), 1, "the backend was stopped");
    assert_eq!(e.stats().errors, 0);
    // Without a client stream nothing was delivered: the deadline stays an error.
    let mut req = prompt("Напиши длинную историю про море", Mode::Fast);
    req.overrides.max_latency_ms = Some(300);
    assert!(matches!(e.run(req, None).await, Err(NanoError::Timeout(_))));
    e.shutdown().await;
}

#[tokio::test]
async fn memory_turns_are_not_repeated_when_the_client_sends_the_history() {
    let fake = Arc::new(FakeNeural::default());
    let e = fake_engine(fake.clone(), None, 8000, NanoConfig::default());
    let tenant = TenantId::local();
    let session = SessionId::new("s-history");
    e.memory().unwrap().remember_fact(&tenant, "Любимый цвет — зелёный", 0.9, Some(&session)).unwrap();
    let with = |messages: Vec<Message>| {
        let mut r = Request::prompt("x");
        r.messages = messages;
        r.mode = Mode::Fast;
        r.session = Some(session.clone());
        r.use_memory = true;
        r
    };
    e.run(with(vec![Message::user("Меня зовут Анна.")]), None).await.unwrap();
    // Playground with session memory: the whole history comes with the request.
    let history = vec![Message::user("Меня зовут Анна."), Message::assistant("ok"), Message::user("Как меня зовут?")];
    e.run(with(history.clone()), None).await.unwrap();
    // A client that sends only the last message still gets the earlier turns from memory.
    e.run(with(vec![Message::user("А какой мой любимый цвет?")]), None).await.unwrap();
    let seen = fake.seen.lock().unwrap();
    let count = |msgs: &Vec<Message>, s: &str| msgs.iter().filter(|m| m.content.contains(s)).count();
    assert_eq!(count(&seen[1], "Меня зовут Анна."), 1, "each turn once: {:?}", seen[1]);
    assert_eq!(count(&seen[1], "зелёный"), 1, "memory notes are kept: {:?}", seen[1]);
    assert_eq!(seen[1].iter().filter(|m| m.role != Role::System).cloned().collect::<Vec<_>>(), history);
    assert!(count(&seen[2], "Меня зовут Анна.") >= 1, "turns from memory: {:?}", seen[2]);
    assert_eq!(seen[2].last().unwrap(), &Message::user("А какой мой любимый цвет?"));
}

/// A streaming client sees the answer as it is written even when the plan could escalate;
/// a validation failure after streaming is recorded, not escalated. Without a stream the
/// engine validates first and escalates as before.
#[tokio::test]
async fn streamed_answers_are_not_escalated_after_a_failed_validation() {
    let q = "Какая высота Эвереста в метрах? Ответь только числом.";
    let mock = MockConfig {
        rules: vec![(q.into(), "примерно восемь тысяч".into())], ..MockConfig::default()
    };
    let mut plan = fixed_plan(RouteKind::Neural, vec![neural_step(false, false)]);
    plan.validators = vec!["format_length".into()];
    plan.max_escalations = 1;
    let mut next = plan.clone();
    next.max_escalations = 0;
    next.reasons = vec!["escalated test plan".into()];
    let (e, rec, _d) = recording_engine_with(mock, plan, Some(next), None);

    // Streaming: one generation, streamed live, returned although the validator fails.
    let (tx, mut rx) = tokio::sync::mpsc::channel(256);
    let r = e.run(prompt(q, Mode::Standard), Some(tx)).await.unwrap();
    assert_eq!(r.text(), "примерно восемь тысяч");
    assert_eq!(drain(&mut rx), "примерно восемь тысяч", "streamed as it was written");
    assert!(r.provenance.escalations.is_empty());
    let reasons = r.provenance.decision.as_ref().unwrap().reasons.clone();
    assert!(
        reasons
            .iter()
            .any(|x| x.starts_with("validation failed after streaming: format_length") && x.ends_with("not escalated")),
        "{reasons:?}"
    );
    assert!(r.stats.ttft_ms.is_some_and(|t| t < r.stats.total_ms));
    assert_eq!(rec.seen().len(), 1);
    assert_eq!(e.router().stats().escalations, 0);

    // Not streaming: validate first, escalate as before.
    let r = e.run(prompt(q, Mode::Standard), None).await.unwrap();
    assert_eq!(r.provenance.escalations.len(), 1, "{:?}", r.provenance.decision);
    assert!(r.provenance.escalations[0].reason.starts_with("format_length"));
    let reasons = r.provenance.decision.as_ref().unwrap().reasons.clone();
    assert!(reasons.iter().any(|x| x.starts_with("validation failed, no escalation left")), "{reasons:?}");
    assert_eq!(rec.seen().len(), 3, "the first attempt and the escalation");
    e.shutdown().await;
}

/// Under chat sampling an explicit short-answer request is still answered greedily.
#[tokio::test]
async fn short_answer_requests_are_greedy_under_chat_sampling() {
    let mock = MockConfig::default();
    let plan = fixed_plan(RouteKind::Neural, vec![neural_step(false, false)]);
    let (e, rec, _d) = recording_engine(mock, plan, None);
    e.run(prompt("Какая высота Эвереста в метрах? Ответь только числом.", Mode::Fast), None).await.unwrap();
    e.run(prompt("Расскажи, почему Эверест такой высокий.", Mode::Fast), None).await.unwrap();
    let seen = rec.seen();
    let short = &seen[0].params;
    assert_eq!((short.temperature, short.presence_penalty, short.seed), (0.0, 0.0, Some(42)), "short: greedy");
    let prose = &seen[1].params;
    assert_eq!((prose.temperature, prose.top_k, prose.presence_penalty), (0.7, 20, 1.0), "prose: chat sampling");
    e.shutdown().await;
}
