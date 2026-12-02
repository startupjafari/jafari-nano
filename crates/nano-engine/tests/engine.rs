//! Engine behaviour with the mock inference backend and fake executors (no real model).

use async_trait::async_trait;
use nano_core::config::NanoConfig;
use nano_core::{
    ExecCtx, Executor, GenStats, HardwareProfile, Message, Mode, ModelId, NanoError, NanoResult, NeuralTier, Output,
    ProfileLimits, Request, ResourceSnapshot, Role, RouteKind, SessionId, Step, StepKind, StepOutput, TaskClass,
    TenantId,
};
use nano_engine::{Engine, EngineBuilder};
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
    seen: Mutex<Vec<Vec<Message>>>,
}

#[async_trait]
impl Executor for FakeNeural {
    fn route(&self) -> RouteKind {
        RouteKind::Neural
    }
    async fn execute(&self, step: &Step, ctx: &ExecCtx) -> NanoResult<StepOutput> {
        let StepKind::Neural { model, .. } = &step.kind else { unreachable!() };
        let model = model.clone().unwrap();
        self.seen.lock().unwrap().push(ctx.request.request.messages.clone());
        let text = self.answers.iter().find(|(m, _)| *m == model.as_str()).map_or("ok", |(_, a)| *a);
        Ok(StepOutput {
            output: Output::Text(text.into()),
            executor: format!("fake:{model}"),
            confidence: 0.0,
            model: Some(model),
            gen_stats: Some(GenStats { prompt_tokens: 3, completion_tokens: 2, ..GenStats::default() }),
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
        rules: vec![("Задача:".into(), "5+3*4".into())],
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
