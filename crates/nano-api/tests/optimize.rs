//! `POST /api/v1/genome/optimize` end to end on a tiny random Llama: preflight errors
//! (texts, paths, profile), license confirmation, a passing run registered as a derived
//! `.jng` with provenance and an embedded report, a resumed run whose Quality Guard fails
//! (nothing registered, true numbers in the result), the stage progress of the job, and
//! cancellation. No network: models and texts are written by the test.

mod common;

use common::{Harness, Setup};
use serde_json::{Value, json};
use std::path::Path;
use std::time::Duration;

async fn get(h: &Harness, path: &str) -> (u16, Value) {
    let r = h.http().get(h.url(path)).send().await.unwrap();
    let s = r.status().as_u16();
    (s, r.json().await.unwrap_or(Value::Null))
}

async fn post(h: &Harness, path: &str, body: Value) -> (u16, Value) {
    let r = h.http().post(h.url(path)).json(&body).send().await.unwrap();
    let s = r.status().as_u16();
    (s, r.json().await.unwrap_or(Value::Null))
}

/// Poll a job to its end; also returns every stage name seen while it ran.
async fn wait_job(h: &Harness, id: &str) -> (Value, Vec<String>) {
    let start = std::time::Instant::now();
    let mut stages: Vec<String> = Vec::new();
    loop {
        let (_, j) = get(h, &format!("/api/v1/jobs/{id}")).await;
        if let Some(s) = j["stage"]["name"].as_str()
            && stages.last().map(String::as_str) != Some(s)
        {
            stages.push(s.to_string());
        }
        if matches!(j["state"].as_str(), Some("succeeded" | "failed" | "cancelled")) {
            return (j, stages);
        }
        assert!(start.elapsed() < Duration::from_secs(600), "job {id} did not finish: {j}");
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
}

/// Words with structure (a noisy cycle), so the text is not uniform noise.
fn write_text(path: &Path, seed: u64, words: usize) {
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut w = 1u64;
    let mut s = String::new();
    for _ in 0..words {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        w = if x.is_multiple_of(3) { x % 40 } else { (w + 1) % 40 };
        s.push_str(&format!("w{w} "));
    }
    std::fs::write(path, s).unwrap();
}

async fn register(h: &Harness, dir: &Path, id: &str) {
    let (s, job) = post(h, "/api/v1/models", json!({ "path": dir, "id": id })).await;
    assert_eq!(s, 202, "{job}");
    let (j, _) = wait_job(h, job["id"].as_str().unwrap()).await;
    assert_eq!(j["state"], "succeeded", "{j}");
}

fn small(body: Value) -> Value {
    let mut b = body;
    let o = b.as_object_mut().unwrap();
    o.insert("calibration_tokens".into(), json!(512));
    o.insert("evaluation_tokens".into(), json!(256));
    o.insert("sensitivity_tokens".into(), json!(64));
    o.insert("context".into(), json!(64));
    b
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn optimize_preflight_license_pass_fail_resume_and_cancel() {
    // Jobs are polled often to see their stages: no request rate limit here.
    let h = Harness::start(Setup::default().config(|c| c.api.rate_limit_per_minute = 0)).await;
    let services = &h.server.state().services;
    let models = services.config.models_dir();
    let data = services.data_dir();
    let dir =
        nano_infer::testing::tiny_runtime_model(&models.join("tiny-src"), nano_infer::testing::TinyFamily::Llama, 3);
    register(&h, &dir, "tiny").await;
    let texts = models.join("texts");
    std::fs::create_dir_all(&texts).unwrap();
    let (calib, eval) = (texts.join("train.txt"), texts.join("test.txt"));
    write_text(&calib, 1, 3000);
    write_text(&eval, 2, 1000);

    // Preflight: no default texts, same text twice, a path outside, custom targets on a
    // fixed profile, an unknown model.
    let (s, e) = post(&h, "/api/v1/genome/optimize", json!({ "model": "tiny", "profile": "balanced" })).await;
    assert_eq!(s, 400, "{e}");
    let default = data.join("optimize").join("texts").join("calibration.txt");
    assert!(e["error"]["message"].as_str().unwrap().contains(&default.display().to_string()), "{e}");
    let (s, e) = post(
        &h,
        "/api/v1/genome/optimize",
        json!({ "model": "tiny", "profile": "balanced", "calibration": calib, "evaluation": calib }),
    )
    .await;
    assert_eq!(s, 400, "{e}");
    let outside = h.dir.path().join("outside.txt");
    write_text(&outside, 3, 10);
    let (s, e) = post(
        &h,
        "/api/v1/genome/optimize",
        json!({ "model": "tiny", "profile": "balanced", "calibration": outside, "evaluation": eval }),
    )
    .await;
    assert_eq!(s, 403, "{e}");
    let (s, e) = post(
        &h,
        "/api/v1/genome/optimize",
        json!({ "model": "tiny", "profile": "balanced", "calibration": calib, "evaluation": eval,
                "custom": { "target_bits": 4.0, "max_kl": 1.0, "max_ppl_ratio": 2.0 } }),
    )
    .await;
    assert_eq!(s, 400, "{e}");
    let (s, _) = post(
        &h,
        "/api/v1/genome/optimize",
        json!({ "model": "nope", "profile": "balanced", "calibration": calib, "evaluation": eval }),
    )
    .await;
    assert_eq!(s, 404);

    // Default texts under the data dir are used when the request names none.
    let tdir = data.join("optimize").join("texts");
    std::fs::create_dir_all(&tdir).unwrap();
    std::fs::copy(&calib, tdir.join("calibration.txt")).unwrap();
    std::fs::copy(&eval, tdir.join("evaluation.txt")).unwrap();

    // A passing run (lenient custom targets, native int4/int8 only): registered.
    let lenient = small(json!({
        "model": "tiny", "profile": "custom", "name": "tiny-q",
        "custom": { "target_bits": 4.5, "max_kl": 50.0, "max_ppl_ratio": 50.0, "min_top1": 0.0,
                    "native_only": true, "families": ["rtn", "gptq"] },
    }));
    let (s, job) = post(&h, "/api/v1/genome/optimize", lenient).await;
    assert_eq!(s, 202, "{job}");
    assert_eq!(job["kind"], "genome_optimize");
    let (j, stages) = wait_job(&h, job["id"].as_str().unwrap()).await;
    assert_eq!(j["state"], "succeeded", "{j}");
    assert!(stages.len() >= 5, "stages are reported while it runs: {stages:?}");
    assert!(stages.iter().any(|s| s == "calibrate") && stages.iter().any(|s| s == "sensitivity"), "{stages:?}");
    assert_eq!(j["stage"]["count"], 11);
    let r = &j["result"];
    assert_eq!((r["passed"].as_bool(), r["status"].as_str()), (Some(true), Some("passed")), "{r}");
    assert_eq!(r["model"]["spec"]["id"], "tiny-q");
    assert_eq!(r["model"]["spec"]["format"], "jng");
    let report = &r["report"];
    assert!(report["quality_after"]["mean_kl"].as_f64().unwrap() >= 0.0, "{report}");
    assert!(report["effective_bits_file"].as_f64().unwrap() < 16.0);
    assert!(report["runtime"]["native_tensors"].as_u64().unwrap() > 0, "{}", report["runtime"]);
    assert!(Path::new(r["report_json"].as_str().unwrap()).is_file());
    assert!(Path::new(r["report_md"].as_str().unwrap()).is_file());
    let (_, p) = get(&h, "/api/v1/models/tiny-q/provenance").await;
    let op = &p["provenance"]["operations"][0];
    assert_eq!(op["kind"], "quantize", "{p}");
    assert_eq!(op["params_json"]["report"]["guard"]["kept"], 0, "{op}");
    assert!(op["params_json"]["report"].get("tensors").is_none(), "per-tensor table stays in the report file");
    // The runtime plan of the result: native int4/int8 matrices.
    let (s, ins) = get(&h, "/api/v1/genome/inspect/tiny-q").await;
    assert_eq!(s, 200, "{ins}");
    assert!(ins["runtime"]["native_tensors"].as_u64().unwrap() > 0, "{}", ins["runtime"]);
    assert!(
        ins["runtime"]["formats"].as_array().unwrap().iter().any(|f| f["format"].as_str().unwrap().starts_with('q')),
        "{}",
        ins["runtime"]
    );

    // Same model again, a target no encoding can meet: the work dir is reused (resumed
    // stages) and nothing is registered; the result carries the measured numbers.
    let strict = small(json!({
        "model": "tiny", "profile": "custom", "name": "tiny-strict",
        "custom": { "target_bits": 2.5, "max_kl": 0.0, "max_ppl_ratio": 1.0, "min_top1": 1.0,
                    "families": ["rtn", "gptq"] },
    }));
    let (s, job) = post(&h, "/api/v1/genome/optimize", strict).await;
    assert_eq!(s, 202, "{job}");
    let (j, _) = wait_job(&h, job["id"].as_str().unwrap()).await;
    assert_eq!(j["state"], "succeeded", "{j}");
    let r = &j["result"];
    assert_eq!((r["passed"].as_bool(), r["status"].as_str()), (Some(false), Some("failed-quality-guard")), "{r}");
    assert!(r["model"].is_null());
    let attempts = r["report"]["guard"]["attempts"].as_array().unwrap();
    assert!(!attempts.is_empty() && attempts.iter().all(|a| a["passed"] == false), "{attempts:?}");
    assert!(attempts[0]["quality"]["mean_kl"].as_f64().unwrap() > 0.0);
    assert!(!attempts[0]["failures"].as_array().unwrap().is_empty());
    let resumed: Vec<&str> = r["report"]["stages"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|s| s["resumed"] == true)
        .map(|s| s["stage"].as_str().unwrap())
        .collect();
    assert!(resumed.contains(&"calibrate"), "Hessians come from the work dir: {resumed:?}");
    let (s, _) = get(&h, "/api/v1/models/tiny-strict").await;
    assert_eq!(s, 404, "a model that failed the Quality Guard is not registered");
    assert!(!models.join("tiny-strict").exists());

    // Cancellation: the job ends `cancelled`, nothing registered, no staging left.
    let body = small(json!({ "model": "tiny", "profile": "balanced", "name": "tiny-cancel" }));
    let (s, job) = post(&h, "/api/v1/genome/optimize", body).await;
    assert_eq!(s, 202, "{job}");
    let id = job["id"].as_str().unwrap().to_string();
    let (s, _) = post(&h, &format!("/api/v1/jobs/{id}/cancel"), json!({})).await;
    assert_eq!(s, 200);
    let (j, _) = wait_job(&h, &id).await;
    assert_eq!(j["state"], "cancelled", "{j}");
    let (s, _) = get(&h, "/api/v1/models/tiny-cancel").await;
    assert_eq!(s, 404);
    let partial =
        std::fs::read_dir(&models).unwrap().flatten().any(|e| e.file_name().to_string_lossy().starts_with(".partial-"));
    assert!(!partial, "staging is removed");

    // An unidentified license needs confirmation for the three operations.
    let bare = models.join("bare-src");
    nano_infer::testing::tiny_runtime_model(&bare, nano_infer::testing::TinyFamily::Llama, 4);
    std::fs::remove_file(bare.join("LICENSE")).unwrap();
    register(&h, &bare, "bare").await;
    let body = small(json!({ "model": "bare", "profile": "lossless" }));
    let (s, e) = post(&h, "/api/v1/genome/optimize", body.clone()).await;
    assert_eq!(s, 409, "{e}");
    assert_eq!(e["error"]["code"], "license_confirmation_required", "{e}");
    let mut accepted = body;
    accepted["accept_license"] = json!(true);
    let (s, job) = post(&h, "/api/v1/genome/optimize", accepted).await;
    assert_eq!(s, 202, "{job}");
    let (j, _) = wait_job(&h, job["id"].as_str().unwrap()).await;
    assert_eq!(j["state"], "succeeded", "{j}");
    assert_eq!(j["result"]["passed"], true, "lossless passes bit-exactly: {}", j["result"]["report"]["guard"]);
    assert_eq!(j["result"]["model"]["spec"]["id"], "bare-lossless");
}
