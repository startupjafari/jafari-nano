//! End-to-end with a real llama-server and a real GGUF model. Skipped unless
//! `NANO_TEST_LLAMA_DIR` (llama.cpp build dir) and `NANO_TEST_MODELS_DIR` are set; the
//! model is `NANO_TEST_MODEL` or the first of the small Qwen models found there.

use nano_core::config::NanoConfig;
use nano_core::{HardwareProfile, Mode, NeuralTier, Request, RouteKind};
use nano_engine::{EngineBuilder, Sampling};
use nano_infer::testing::{find_model, real_env};
use nano_infer::{
    BackendEntry, ImportMode, ImportOptions, LlamaServerBackend, LlamaServerConfig, ManagerConfig, ModelManager,
    ModelRegistry,
};
use std::sync::Arc;

const SMALL: [&str; 3] = ["Qwen3.5-0.8B-Q4_K_M.gguf", "Qwen3-0.6B-Q4_K_M.gguf", "SmolLM2-135M-Instruct-Q4_K_M.gguf"];

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn real_model_end_to_end() {
    let Some((llama, models)) = real_env() else {
        eprintln!("skipped: set NANO_TEST_LLAMA_DIR and NANO_TEST_MODELS_DIR to run the real-model engine test");
        return;
    };
    let model = match std::env::var_os("NANO_TEST_MODEL") {
        Some(m) => Some(models.join(m)).filter(|p| p.is_file()),
        None => find_model(&models, &SMALL),
    };
    let Some(model) = model else {
        eprintln!("skipped: no small GGUF model in NANO_TEST_MODELS_DIR");
        return;
    };
    let dir = tempfile::TempDir::new().unwrap();
    let registry = ModelRegistry::open(&dir.path().join("nano.db"), &models, &[]).unwrap();
    let rec = registry
        .add_local(
            &model,
            &ImportOptions { mode: ImportMode::InPlace, tier: Some(NeuralTier::Small), ..Default::default() },
        )
        .unwrap();
    let limits = HardwareProfile::B.limits();
    let mut mc = ManagerConfig::new(limits);
    mc.threads = Some(2);
    let backend = LlamaServerBackend::new(LlamaServerConfig::new(&llama)).expect("usable llama.cpp runtime");
    let manager =
        ModelManager::builder(mc, Arc::new(registry)).local_backend(BackendEntry::llama(Arc::new(backend))).build();
    // The assertions below check model text: greedy keeps them reproducible.
    let engine = EngineBuilder::new(NanoConfig::default())
        .limits(HardwareProfile::B, limits)
        .model_manager(manager)
        .sampling(Sampling::Greedy)
        .build()
        .unwrap();

    // Algorithmic: no model is loaded for it.
    let r = engine.run(Request::prompt("Сколько будет 19 * 13? Ответь только числом."), None).await.unwrap();
    assert_eq!(r.text(), "247");
    assert!(engine.stats().loaded_models.is_empty());

    // Neural, streamed.
    let mut req = Request::prompt("Переведи на английский: «Кошка спит на диване.» Ответь только переводом.");
    req.mode = Mode::Fast;
    let (tx, mut rx) = tokio::sync::mpsc::channel(256);
    let r = engine.run(req, Some(tx)).await.unwrap();
    let mut streamed = String::new();
    while let Ok(t) = rx.try_recv() {
        streamed.push_str(&t);
    }
    eprintln!("answer: {:?}; stats {:?}", r.text(), r.stats);
    assert_eq!(r.provenance.route, RouteKind::Neural);
    assert_eq!(r.provenance.model.as_ref(), Some(&rec.spec.id));
    assert!(r.text().to_lowercase().contains("cat"), "{}", r.text());
    assert!(!streamed.is_empty());
    assert!(r.stats.completion_tokens > 0 && r.stats.decode_tokens_per_s.is_some());
    if cfg!(target_os = "linux") {
        assert!(r.stats.cpu_ms.is_some_and(|c| c > 0.0), "{:?}", r.stats.cpu_ms);
    }
    let pids: Vec<u32> = engine.stats().loaded_models.iter().filter_map(|l| l.pid).collect();
    assert_eq!(pids.len(), 1);
    engine.shutdown().await;
    assert!(engine.stats().loaded_models.is_empty(), "shutdown unloads every model");
    assert!(!nano_infer::proc_stats::is_alive(pids[0]), "llama-server is stopped");
}
