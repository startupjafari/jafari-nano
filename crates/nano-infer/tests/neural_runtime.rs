//! The `jafari-runtime` backend on tiny random-weight models written by the test
//! (safetensors + byte-level tokenizer + ChatML template): the backend contract, greedy
//! determinism, streaming, stop strings, prefix reuse, `.jng` sets (lossless and raw give
//! the same greedy tokens as the source; rtn 4-bit runs), all three families, unsupported
//! configs, and the Model Manager path (register → load → generate → unload).

use nano_core::{
    CancellationToken, Capability, FinishReason, GenParams, GenRequest, InferenceBackend, Message, ModelFormat,
    ModelId, ModelSource, ModelSpec, NanoError, ProfileLimits, ResourceSnapshot,
};
use nano_infer::contract::{ContractCase, run_backend_contract};
use nano_infer::neural::{BACKEND_ID, NeuralRuntimeBackend, model_capabilities};
use nano_infer::testing::{TINY_VOCAB, TinyFamily, test_limits, tiny_runtime_model};
use nano_infer::{FixedSnapshot, ImportOptions, ManagerConfig, ModelManager, ModelRegistry};
use nano_jng::{ConvertOptions, safetensors_to_jng};
use nano_tensor::{DType, SafetensorsModel, TensorInfo, TensorSource};
use std::path::Path;
use std::sync::Arc;

fn spec(path: &Path, format: ModelFormat, id: &str) -> ModelSpec {
    let caps = model_capabilities(format, path).expect("runnable tiny model");
    ModelSpec { capabilities: caps, ..spec_unchecked(path, format, id) }
}

fn spec_unchecked(path: &Path, format: ModelFormat, id: &str) -> ModelSpec {
    ModelSpec {
        id: ModelId::new(id),
        display_name: id.into(),
        format,
        source: ModelSource::Local { path: path.to_path_buf() },
        sha256: Some(format!("{id}-sha")),
        size_bytes: None,
        architecture: None,
        quantization: None,
        parameters: None,
        context_length: Some(512),
        n_layers: None,
        kv_bytes_per_token: None,
        tier: None,
        capabilities: Vec::new(),
        license: None,
        projector: None,
    }
}

fn greedy(prompt: &str, max: u32) -> GenRequest {
    GenRequest {
        messages: Vec::new(),
        prompt: Some(prompt.into()),
        params: GenParams { max_tokens: max, temperature: 0.0, seed: Some(1), ..GenParams::default() },
        json_schema: None,
        cache_prompt: false,
    }
}

fn chat(text: &str, max: u32) -> GenRequest {
    GenRequest { messages: vec![Message::user(text)], prompt: None, ..greedy("", max) }
}

async fn run(b: &NeuralRuntimeBackend, s: &ModelSpec, reqs: Vec<GenRequest>) -> Vec<String> {
    let h = b.load(s, &test_limits(256), CancellationToken::new()).await.unwrap();
    let mut out = Vec::new();
    for r in reqs {
        out.push(b.generate(&h, r, None, CancellationToken::new()).await.unwrap().text);
    }
    b.unload(&h).await.unwrap();
    out
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn backend_contract_on_a_tiny_llama() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tiny_runtime_model(&tmp.path().join("tiny"), TinyFamily::Llama, 1);
    let s = spec(&dir, ModelFormat::Safetensors, "tiny-llama");
    assert_eq!(
        s.capabilities,
        vec![Capability::Chat, Capability::Completion, Capability::Streaming, Capability::Tokenize]
    );
    let b = NeuralRuntimeBackend::new();
    let case = ContractCase::new(s, test_limits(512));
    let report = run_backend_contract(&b, &case).await;
    for n in &report.notes {
        println!("{n}");
    }
    report.assert_ok();
    assert_eq!(b.loaded(), 0, "unload freed the instance");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn greedy_is_deterministic_streams_and_honours_stops() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tiny_runtime_model(&tmp.path().join("tiny"), TinyFamily::Llama, 7);
    let s = spec(&dir, ModelFormat::Safetensors, "tiny");
    let b = NeuralRuntimeBackend::new();
    let h = b.load(&s, &test_limits(256), CancellationToken::new()).await.unwrap();
    assert_eq!(h.backend, BACKEND_ID);

    let a = b.generate(&h, greedy("Hello there", 40), None, CancellationToken::new()).await.unwrap();
    let (tx, mut rx) = tokio::sync::mpsc::channel(4);
    let collect = tokio::spawn(async move {
        let mut v = Vec::new();
        while let Some(c) = rx.recv().await {
            v.push(c);
        }
        v
    });
    let streamed = b.generate(&h, greedy("Hello there", 40), Some(tx), CancellationToken::new()).await.unwrap();
    let chunks = collect.await.unwrap();
    assert_eq!(a.text, streamed.text, "greedy is deterministic");
    assert_eq!(chunks.concat(), streamed.text);
    assert_eq!(a.stats.completion_tokens, 40);
    assert_eq!(a.finish_reason, FinishReason::Length);
    assert!(a.text.chars().all(|c| (' '..='~').contains(&c)), "printable fixture: {:?}", a.text);
    assert!(a.stats.ttft_ms > 0.0 && a.stats.ttft_ms <= a.stats.total_ms);
    assert!(a.stats.decode_tokens_per_s > 0.0 && a.stats.prefill_tokens_per_s > 0.0);
    assert_eq!(a.stats.prompt_tokens, "Hello there".len() as u32);

    // A stop string cuts the text before it, with finish = stop.
    let cut = &a.text[10..13];
    let mut req = greedy("Hello there", 40);
    req.params.stop = vec![cut.to_string()];
    let s1 = b.generate(&h, req, None, CancellationToken::new()).await.unwrap();
    assert_eq!(s1.finish_reason, FinishReason::Stop);
    assert_eq!(s1.text, a.text[..a.text.find(cut).unwrap()]);

    // Prefix reuse gives the same tokens as a fresh prefill.
    let mut warm = greedy("Hello there, general", 20);
    warm.cache_prompt = true;
    let first = b.generate(&h, warm.clone(), None, CancellationToken::new()).await.unwrap();
    let again = b.generate(&h, warm, None, CancellationToken::new()).await.unwrap();
    assert_eq!(again.stats.cached_tokens, first.stats.prompt_tokens - 1);
    assert_eq!(first.text, again.text);

    // Sampling is seeded; a presence penalty changes a looping greedy output.
    let mut t = greedy("Hello there", 30);
    t.params.temperature = 0.9;
    t.params.seed = Some(42);
    let x = b.generate(&h, t.clone(), None, CancellationToken::new()).await.unwrap();
    let y = b.generate(&h, t, None, CancellationToken::new()).await.unwrap();
    assert_eq!(x.text, y.text);
    let mut pp = greedy("Hello there", 40);
    pp.params.presence_penalty = 50.0;
    let p = b.generate(&h, pp, None, CancellationToken::new()).await.unwrap();
    let distinct = |s: &str| s.chars().collect::<std::collections::BTreeSet<_>>().len();
    assert!(distinct(&p.text) > distinct(&a.text) || distinct(&p.text) >= 30, "{:?} vs {:?}", p.text, a.text);

    // Chat: ChatML prompt with the template's default system message; tokens count it.
    let c = b.generate(&h, chat("Hi", 8), None, CancellationToken::new()).await.unwrap();
    let rendered = "<|im_start|>system\nYou are a tiny test model.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n";
    let ids = b.tokenize(&h, rendered).await.unwrap();
    assert_eq!(c.stats.prompt_tokens as usize, ids.len());
    assert_eq!(ids.iter().filter(|&&t| t == nano_infer::testing::TINY_IM_START).count(), 3);

    // Over-long prompt and json_schema are refused.
    let long = "x".repeat(300);
    assert!(matches!(
        b.generate(&h, greedy(&long, 4), None, CancellationToken::new()).await,
        Err(NanoError::InvalidInput(_))
    ));
    let mut js = greedy("a", 4);
    js.json_schema = Some(serde_json::json!({"type": "object"}));
    assert!(matches!(b.generate(&h, js, None, CancellationToken::new()).await, Err(NanoError::Unsupported(_))));

    // ignore_eos=false + a context smaller than prompt + max: finish = length at the context.
    b.unload(&h).await.unwrap();
    let h = b.load(&s, &test_limits(16), CancellationToken::new()).await.unwrap();
    let full = b.generate(&h, greedy("abcd", 100), None, CancellationToken::new()).await.unwrap();
    assert_eq!(full.finish_reason, FinishReason::Length);
    assert_eq!(full.stats.completion_tokens, 16 - 4 + 1, "the last token is sampled without being fed back");
    b.unload(&h).await.unwrap();
    assert!(matches!(b.health(&h).await, Err(NanoError::NotFound { .. })));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stop_token_ends_the_answer() {
    // Rewrite the output row of <|im_end|> as 2 × the row of the first greedy token: for
    // that prompt <|im_end|> becomes the argmax, so the answer is empty with finish =
    // stop; `ignore_eos` keeps generating.
    let tmp = tempfile::tempdir().unwrap();
    let dir = tiny_runtime_model(&tmp.path().join("tiny"), TinyFamily::Llama, 3);
    let b = NeuralRuntimeBackend::new();
    let first = run(&b, &spec(&dir, ModelFormat::Safetensors, "tiny"), vec![greedy("Hi", 1)]).await;
    let t = first[0].as_bytes()[0] as usize; // byte-level fixture: token id = byte
    let st = SafetensorsModel::open(&dir).unwrap();
    let mut tensors: Vec<(TensorInfo, Vec<f32>)> =
        st.tensors().iter().map(|i| (i.clone(), nano_tensor::TensorSource::read_f32(&st, &i.name).unwrap())).collect();
    let (_, head) = tensors.iter_mut().find(|(i, _)| i.name == "lm_head.weight").unwrap();
    let (hidden, end) = (64, nano_infer::testing::TINY_IM_END as usize);
    let row: Vec<f32> = head[t * hidden..(t + 1) * hidden].iter().map(|x| 2.0 * x).collect();
    head[end * hidden..(end + 1) * hidden].copy_from_slice(&row);
    let out = tmp.path().join("stopper");
    std::fs::create_dir_all(&out).unwrap();
    for f in ["config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json"] {
        std::fs::copy(dir.join(f), out.join(f)).unwrap();
    }
    let decl: Vec<(String, DType, Vec<u64>)> =
        tensors.iter().map(|(i, _)| (i.name.clone(), DType::F32, i.shape.clone())).collect();
    let mut w =
        nano_tensor::SafetensorsWriter::create(&out.join("model.safetensors"), &decl, &Default::default()).unwrap();
    for (i, v) in &tensors {
        w.write_f32(&i.name, v).unwrap();
    }
    w.finish().unwrap();
    let s = spec(&out, ModelFormat::Safetensors, "stopper");
    let h = b.load(&s, &test_limits(128), CancellationToken::new()).await.unwrap();
    let o = b.generate(&h, greedy("Hi", 8), None, CancellationToken::new()).await.unwrap();
    assert_eq!((o.stats.completion_tokens, o.finish_reason, o.text.as_str()), (0, FinishReason::Stop, ""));
    let mut r = greedy("Hi", 8);
    r.params.ignore_eos = true;
    let o = b.generate(&h, r, None, CancellationToken::new()).await.unwrap();
    assert_eq!(o.stats.completion_tokens, 8, "ignore_eos generates past <|im_end|>");
    b.unload(&h).await.unwrap();
}

fn convert(src: &Path, out: &Path, codec: &str) {
    use nano_genome::TensorCodec;
    let st = SafetensorsModel::open(src).unwrap();
    let policy = |info: &TensorInfo| -> Box<dyn TensorCodec> {
        match codec {
            "raw-bf16" => Box::new(nano_genome::raw::Raw { dtype: DType::BF16 }),
            "lossless" => Box::new(nano_genome::lossless::Lossless { kind: nano_genome::lossless::Half::Bf16 }),
            _ if info.shape.len() >= 2 => {
                Box::new(nano_genome::scalar::Rtn { cfg: nano_genome::scalar::RtnConfig::new(4, 32, false) })
            }
            _ => Box::new(nano_genome::raw::Raw { dtype: info.dtype }),
        }
    };
    safetensors_to_jng(&st, &policy, out, &ConvertOptions::default()).unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn jng_sets_run_and_lossless_ones_match_the_source() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tiny_runtime_model(&tmp.path().join("src"), TinyFamily::Qwen2, 11);
    let b = NeuralRuntimeBackend::new();
    let reqs = || vec![greedy("The quick brown fox", 32), chat("Who are you?", 24)];
    let want = run(&b, &spec(&dir, ModelFormat::Safetensors, "src"), reqs()).await;
    for codec in ["raw-bf16", "lossless"] {
        let jng = tmp.path().join(format!("{codec}.jng"));
        convert(&dir, &jng, codec);
        let s = spec(&jng, ModelFormat::Jng, codec);
        assert!(s.has(Capability::Chat), "tokenizer and template travel inside the .jng");
        let report = b.compatibility(&s, &test_limits(256), &ResourceSnapshot::default());
        nano_infer::reasons::assert_report(&report);
        assert!(report.compatible, "{report:?}");
        assert!(report.warnings.iter().any(|w| w.contains("floats")), "{:?}", report.warnings);
        assert_eq!(run(&b, &s, reqs()).await, want, "{codec}: same greedy tokens as the source");
    }
    let jng = tmp.path().join("rtn4.jng");
    convert(&dir, &jng, "rtn");
    // Row blocks of a decoded codec come from one decode per tensor and equal the reader's.
    let reader = std::sync::Arc::new(nano_jng::JngReader::open(&jng).unwrap());
    let rows = nano_infer::neural::probe::JngRows::new(reader.clone());
    let name = "model.embed_tokens.weight";
    let full = reader.read_f32(name).unwrap();
    let cols = full.len() / TINY_VOCAB;
    let mut got = Vec::new();
    for start in (0..TINY_VOCAB as u64).step_by(100) {
        let n = (TINY_VOCAB as u64 - start).min(100);
        got.extend(rows.read_rows_f32(name, start, n).unwrap());
        assert_eq!(rows.holds_decoded(), start + n < TINY_VOCAB as u64, "released after the last block");
    }
    assert_eq!((got.len(), got == full), (TINY_VOCAB * cols, true));
    assert!(rows.read_rows_f32(name, TINY_VOCAB as u64, 1).is_err());
    let s = spec(&jng, ModelFormat::Jng, "rtn4");
    let report = b.compatibility(&s, &test_limits(256), &ResourceSnapshot::default());
    nano_infer::reasons::assert_report(&report);
    // Asymmetric rtn (zero points) runs natively on the bit-width kernels since wave D.
    assert!(report.warnings.iter().any(|w| w.contains("natively") && w.contains("qa4g32")), "{:?}", report.warnings);
    assert!(!report.warnings.iter().any(|w| w.contains("no memory saving")), "{:?}", report.warnings);
    let out = run(&b, &s, reqs()).await;
    assert_eq!(out[0].len(), 32, "asymmetric rtn 4-bit runs natively: {out:?}");
}

/// Symmetric 4-bit `rtn` (group 32) is repacked into the int4 kernel layout: the backend
/// loads it through `nano_runtime::jng`, its footprint is the int4 size (smaller than the
/// bf16 source), the compatibility report says so, and greedy decoding gives exactly the
/// tokens of `jng::open` used directly. A RAM ceiling below the plan refuses the load.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn symmetric_rtn4_jng_loads_natively_and_matches_the_runtime() {
    use nano_runtime::jng::{JngRunOptions, open, tokenizer_of};
    let tmp = tempfile::tempdir().unwrap();
    let dir = tiny_runtime_model(&tmp.path().join("src"), TinyFamily::Llama, 5);
    let jng = tmp.path().join("q4.jng");
    {
        use nano_genome::TensorCodec;
        let st = SafetensorsModel::open(&dir).unwrap();
        let policy = |info: &TensorInfo| -> Box<dyn TensorCodec> {
            if info.shape.len() >= 2 {
                Box::new(nano_genome::scalar::Rtn { cfg: nano_genome::scalar::RtnConfig::new(4, 32, true) })
            } else {
                Box::new(nano_genome::raw::Raw { dtype: info.dtype })
            }
        };
        safetensors_to_jng(&st, &policy, &jng, &ConvertOptions::default()).unwrap();
    }
    let b = NeuralRuntimeBackend::new();
    let limits = test_limits(256);
    let src = spec(&dir, ModelFormat::Safetensors, "src");
    let q4 = spec(&jng, ModelFormat::Jng, "q4");
    let (fp_src, fp_q4) = (b.footprint(&src, &limits), b.footprint(&q4, &limits));
    assert!(
        fp_q4.weights_bytes * 2 < fp_src.weights_bytes,
        "int4 weights {} vs bf16 {}",
        fp_q4.weights_bytes,
        fp_src.weights_bytes
    );
    let report = b.compatibility(&q4, &limits, &ResourceSnapshot::default());
    nano_infer::reasons::assert_report(&report);
    assert!(report.compatible, "{report:?}");
    assert!(report.warnings.iter().any(|w| w.contains("natively") && w.contains("q4g32")), "{:?}", report.warnings);
    assert!(!report.warnings.iter().any(|w| w.contains("no memory saving")), "{:?}", report.warnings);
    // The structured runtime plan agrees with the footprint and the notes.
    let rp = report.runtime_plan.as_ref().expect("runtime plan");
    assert_eq!(rp.weights_bytes, fp_q4.weights_bytes);
    assert!(rp.native_tensors > 0 && rp.decoded_tensors == 0 && rp.decoded_codecs.is_empty(), "{rp:?}");
    assert!(rp.formats.iter().any(|f| f.format == "q4g32"), "{:?}", rp.formats);
    assert_eq!(rp.formats.iter().map(|f| f.bytes).sum::<u64>(), rp.weights_bytes);
    assert!(rp.peak_load_bytes.is_some_and(|p| p >= rp.weights_bytes));
    assert_eq!(rp.kv_dtype, "f32");
    assert_eq!(rp.kv_bytes_per_token * u64::from(limits.context_tokens), fp_q4.kv_bytes);
    let sp = b.compatibility(&src, &limits, &ResourceSnapshot::default()).runtime_plan.expect("float plan");
    assert_eq!(sp.weights_bytes, fp_src.weights_bytes);
    assert_eq!(sp.formats.iter().map(|f| f.bytes).sum::<u64>(), sp.weights_bytes);
    assert!(sp.formats.iter().any(|f| f.format == "bf16" || f.format == "f32") && sp.native_tensors == 0, "{sp:?}");
    assert_eq!(sp.kv_bytes_per_token, rp.kv_bytes_per_token, "same architecture, same f32 KV");

    // The runtime directly: same plan, same weights, greedy tokens.
    let opts = JngRunOptions { threads: limits.threads as usize, ..JngRunOptions::default() };
    let (model, plan) = open(&jng, &opts).unwrap();
    assert_eq!(plan.decoded_tensors, 0, "every matrix repacks: {:?}", plan.tensors);
    assert!(plan.native_tensors > 0);
    let mem = model.mem_stats();
    assert_eq!(mem.resident_bytes + mem.all_layers_bytes, fp_q4.weights_bytes, "footprint = what the runtime holds");
    let reader = nano_jng::JngReader::open(&jng).unwrap();
    let tok = tokenizer_of(&reader).unwrap().unwrap();
    let prompt = "The quick brown fox";
    let ids = tok.encode(prompt, true).unwrap();
    let mut session = nano_runtime::Session::new(&model, 256).unwrap();
    let params = nano_runtime::GenParams {
        max_new_tokens: 24,
        stop_tokens: Vec::new(),
        sampling: nano_runtime::SamplingParams { temperature: 0.0, top_k: 0, top_p: 1.0, seed: 1 },
    };
    let direct = session.generate(&ids, &params, |_| Ok(true)).unwrap();
    let want = tok.decode(&direct.tokens, false).unwrap();
    drop(session);
    drop(model);
    let got = run(&b, &q4, vec![greedy(prompt, 24)]).await;
    assert_eq!(got[0], want, "backend and jng::open produce the same greedy tokens");

    // A RAM ceiling below the planned weights refuses the load before decoding.
    let mut tight = limits.clone();
    tight.ram_limit_bytes = Some(fp_q4.weights_bytes / 2);
    let e = b.load(&q4, &tight, CancellationToken::new()).await.unwrap_err();
    assert!(matches!(e, NanoError::ResourceExhausted(_)), "{e:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn all_families_run_and_qwen3_thinking_switch_changes_the_prompt() {
    let tmp = tempfile::tempdir().unwrap();
    let b = NeuralRuntimeBackend::new();
    for (i, fam) in [TinyFamily::Llama, TinyFamily::Qwen2, TinyFamily::Qwen3].into_iter().enumerate() {
        let dir = tiny_runtime_model(&tmp.path().join(format!("m{i}")), fam, 20 + i as u64);
        let s = spec(&dir, ModelFormat::Safetensors, &format!("m{i}"));
        let h = b.load(&s, &test_limits(256), CancellationToken::new()).await.unwrap();
        let o = b.generate(&h, chat("Hi", 12), None, CancellationToken::new()).await.unwrap();
        assert_eq!(o.stats.completion_tokens, 12, "{fam:?}");
        if fam == TinyFamily::Qwen3 {
            let mut think = chat("Hi", 4);
            think.params.thinking = true;
            let t = b.generate(&h, think, None, CancellationToken::new()).await.unwrap();
            // Without thinking the prompt carries the empty <think></think> block.
            let block = b.tokenize(&h, "<think>\n\n</think>\n\n").await.unwrap().len() as u32;
            assert_eq!(o.stats.prompt_tokens, t.stats.prompt_tokens + block);
        }
        b.unload(&h).await.unwrap();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unsupported_models_say_why() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tiny_runtime_model(&tmp.path().join("yarn"), TinyFamily::Qwen2, 5);
    let mut cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("config.json")).unwrap()).unwrap();
    cfg["rope_scaling"] = serde_json::json!({"rope_type": "yarn", "factor": 4.0});
    std::fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
    let why = model_capabilities(ModelFormat::Safetensors, &dir).unwrap_err();
    assert!(why.contains("rope_scaling"), "{why}");

    let other = tiny_runtime_model(&tmp.path().join("gemma"), TinyFamily::Llama, 5);
    cfg = serde_json::from_slice(&std::fs::read(other.join("config.json")).unwrap()).unwrap();
    cfg["architectures"] = serde_json::json!(["Gemma2ForCausalLM"]);
    std::fs::write(other.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
    let s = spec_unchecked(&other, ModelFormat::Safetensors, "other");
    let b = NeuralRuntimeBackend::new();
    let r = b.compatibility(&s, &test_limits(256), &ResourceSnapshot::default());
    nano_infer::reasons::assert_report(&r);
    assert!(!r.compatible);
    assert!(r.blockers[0].contains("Gemma2ForCausalLM"), "{:?}", r.blockers);
    assert!(matches!(b.load(&s, &test_limits(256), CancellationToken::new()).await, Err(NanoError::Unsupported(_))));

    let notok = tiny_runtime_model(&tmp.path().join("notok"), TinyFamily::Llama, 5);
    std::fs::remove_file(notok.join("tokenizer.json")).unwrap();
    assert!(model_capabilities(ModelFormat::Safetensors, &notok).unwrap_err().contains("tokenizer.json"));

    // Not enough RAM is a blocker with the numbers.
    let ok = tiny_runtime_model(&tmp.path().join("ok"), TinyFamily::Llama, 5);
    let s = spec(&ok, ModelFormat::Safetensors, "ok");
    let snap = ResourceSnapshot { ram_available_bytes: 1 << 20, ..ResourceSnapshot::default() };
    let r = b.compatibility(&s, &test_limits(256), &snap);
    nano_infer::reasons::assert_report(&r);
    assert!(!r.compatible && r.blockers[0].contains("insufficient RAM"), "{:?}", r.blockers);
    // Footprint: bf16 weights 2 B/param (lm_head untied), f32 KV per token.
    let fp = b.footprint(&s, &test_limits(256));
    let params: u64 = SafetensorsModel::open(&ok).unwrap().tensors().iter().map(|t| t.numel()).sum();
    let vectors: u64 =
        SafetensorsModel::open(&ok).unwrap().tensors().iter().filter(|t| t.shape.len() == 1).map(|t| t.numel()).sum();
    assert_eq!(fp.weights_bytes, (params - vectors) * 2 + vectors * 4);
    assert_eq!(fp.kv_bytes, 256 * 2 * 2 * 32 * 4);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn load_cancellation_returns_promptly() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tiny_runtime_model(&tmp.path().join("tiny"), TinyFamily::Llama, 9);
    let s = spec(&dir, ModelFormat::Safetensors, "tiny");
    let b = NeuralRuntimeBackend::new();
    let c = CancellationToken::new();
    c.cancel();
    assert!(matches!(b.load(&s, &test_limits(64), c).await, Err(NanoError::Cancelled)));
    let mut l = test_limits(64);
    l.load_timeout_ms = 0;
    // A zero timeout cannot be met by a real load (it is clamped to 1 ms).
    let r = b.load(&s, &l, CancellationToken::new()).await;
    assert!(matches!(r, Err(NanoError::Timeout(_)) | Ok(_)), "{r:?}");
    if let Ok(h) = r {
        b.unload(&h).await.unwrap();
    }
    assert_eq!(b.loaded(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn registry_and_manager_run_safetensors_models() {
    let tmp = tempfile::tempdir().unwrap();
    let src = tiny_runtime_model(&tmp.path().join("TinyChat"), TinyFamily::Llama, 2);
    let reg = Arc::new(ModelRegistry::open(&tmp.path().join("nano.db"), &tmp.path().join("models"), &[]).unwrap());
    let rec = reg.add_local(&src, &ImportOptions { id: Some(ModelId::new("tinychat")), ..Default::default() }).unwrap();
    assert!(!rec.spec.runtime_pending(), "{:?}", rec.spec.capabilities);
    assert!(rec.spec.has(Capability::Chat));
    let limits = ProfileLimits {
        ram_budget_mb: 4096,
        max_loaded_models: 2,
        max_parallel_inference: 1,
        max_context_tokens: 512,
        queue_capacity: 4,
        max_neural_tier: nano_core::NeuralTier::Deep,
        runtime_cache_ram_mb: 0,
    };
    let snap = ResourceSnapshot { physical_cores: 2, logical_cores: 2, ..ResourceSnapshot::default() };
    let mgr =
        ModelManager::builder(ManagerConfig::new(limits), reg.clone()).snapshots(Arc::new(FixedSnapshot(snap))).build();
    let report = mgr.compatibility(&rec.spec.id).unwrap();
    nano_infer::reasons::assert_report(&report);
    assert!(report.compatible, "{report:?}");
    assert_eq!(report.backend.as_deref(), Some(BACKEND_ID));
    let info = mgr.load(&rec.spec.id).await.unwrap();
    assert_eq!(info.backend, BACKEND_ID);
    assert_eq!(info.limits.context_tokens, 512);
    let out = mgr.generate(&rec.spec.id, chat("Hello", 10), None, CancellationToken::new()).await.unwrap();
    assert_eq!(out.stats.completion_tokens, 10);
    mgr.unload(&rec.spec.id).await.unwrap();
    assert!(mgr.loaded().is_empty());

    // A record registered without capabilities (an older build) is upgraded on reopen.
    let mut stale = reg.get(&rec.spec.id).unwrap().spec;
    stale.capabilities.clear();
    reg.rename(&rec.spec.id, "TinyChat").unwrap();
    rusqlite_update(&tmp.path().join("nano.db"), &stale);
    drop(mgr);
    drop(reg);
    let reg = ModelRegistry::open(&tmp.path().join("nano.db"), &tmp.path().join("models"), &[]).unwrap();
    assert!(reg.get(&rec.spec.id).unwrap().spec.has(Capability::Chat), "capabilities restored on open");
}

/// Write a spec straight into `nano.db` (simulates a record from an older build).
fn rusqlite_update(db: &Path, spec: &ModelSpec) {
    let conn = rusqlite::Connection::open(db).unwrap();
    conn.execute(
        "UPDATE infer_models SET spec_json = ?2 WHERE id = ?1",
        rusqlite::params![spec.id.as_str(), serde_json::to_string(spec).unwrap()],
    )
    .unwrap();
}
