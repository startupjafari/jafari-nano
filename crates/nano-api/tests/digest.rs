//! "Read the whole document" (`POST /api/v1/knowledge/documents/{id}/digest`) over HTTP
//! with the mock runtime: job lifecycle, progress details, result, validation,
//! cancellation, and that a running digest does not hold up ingestion.

mod common;

use common::{Harness, Setup};
use nano_client::{AddDocument, DigestRequest, NanoClient};
use nano_infer::mock::MockConfig;
use std::time::Duration;

/// A text of `paragraphs` paragraphs of ~60 words each (distinct, so chunks differ).
fn book(paragraphs: usize) -> String {
    (0..paragraphs)
        .map(|p| {
            (0..6)
                .map(|s| {
                    format!("In chapter {p} the captain counted {} barrels and wrote a long letter home.", p * 10 + s)
                })
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect::<Vec<_>>()
        .join("\n\n")
}

async fn start(token_delay: Duration, answer: &str) -> Harness {
    let mock = MockConfig { token_delay, default_response: answer.to_string(), ..MockConfig::default() };
    Harness::start(Setup {
        pinned: true,
        mock,
        // A small context makes a short book need several parts.
        tweak: Box::new(|c| {
            c.inference.context_tokens = Some(2048);
            // The tests poll jobs every 20 ms: on a loaded host that exceeds the default
            // 120 requests per minute and the client gets 429 instead of the job.
            c.api.rate_limit_per_minute = 0;
        }),
        ..Setup::default()
    })
    .await
}

async fn add_model(h: &Harness, c: &NanoClient) {
    let models_dir = h.server.state().services.config.models_dir();
    let p = nano_infer::testing::write_synthetic_model(&models_dir, "reader.gguf");
    let j = c
        .add_model(&nano_client::AddModel {
            path: p.display().to_string(),
            id: Some("reader".into()),
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(c.wait_job(&j.id, Duration::from_millis(20), Some(Duration::from_secs(20))).await.unwrap().succeeded());
}

async fn add_doc(c: &NanoClient, name: &str, text: String) -> String {
    let j = c
        .add_document(&AddDocument {
            collection: Some("books".into()),
            source: Some(name.into()),
            content: Some(text),
            ..Default::default()
        })
        .await
        .unwrap();
    let j = c.wait_job(&j.id, Duration::from_millis(20), Some(Duration::from_secs(60))).await.unwrap();
    assert!(j.succeeded(), "{:?}", j.error);
    j.result.unwrap()["documents"][0]["document"]["id"].as_str().unwrap().to_string()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn digest_reads_a_long_document_in_parts() {
    let h = start(Duration::from_millis(1), "- the captain counted barrels").await;
    let c = h.client(None);
    assert!(c.ready().await.unwrap().capabilities.knowledge_digest);
    add_model(&h, &c).await;
    let id = add_doc(&c, "voyage.txt", book(80)).await;

    let first = c
        .digest_document(
            &id,
            &DigestRequest {
                instruction: Some("How many barrels?".into()),
                lang: Some("ru".into()),
                model: Some("reader".into()),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!((first.kind.as_str(), first.state.as_str()), ("knowledge_digest", "queued"));
    let mut seen = Vec::new();
    let job = c.follow_job(first, Duration::from_millis(50), |j| seen.push(j.clone())).await.unwrap();
    assert!(job.succeeded(), "{:?}", job.error);
    let r = job.result.unwrap();
    assert!(r["parts"].as_u64().unwrap() >= 2, "{r}");
    assert!(r["calls"].as_u64().unwrap() > r["parts"].as_u64().unwrap(), "map calls + final");
    assert_eq!(r["text"], "- the captain counted barrels");
    assert_eq!(r["model"], "reader");
    assert_eq!(r["document"]["id"], id.as_str());
    assert_eq!(r["lang"], "ru");
    assert_eq!(r["instruction"], "How many barrels?");
    assert!(r["tokens_in"].as_u64().unwrap() > 1000 && r["tokens_out"].as_u64().unwrap() > 0, "{r}");
    let phases: Vec<&str> = r["call_stats"].as_array().unwrap().iter().map(|c| c["phase"].as_str().unwrap()).collect();
    assert_eq!(phases.last(), Some(&"final"));
    assert!(phases.iter().take(r["parts"].as_u64().unwrap() as usize).all(|p| *p == "map"), "{phases:?}");
    // Progress details reached the client: phases, done/total, and the final job's details.
    assert!(seen.iter().any(|j| j.details.as_ref().is_some_and(|d| d["phase"] == "map")), "map progress seen");
    let d = job.details.unwrap();
    assert_eq!(d["phase"], "done");
    assert_eq!(d["done"], d["total"]);

    // A short document is answered with one call.
    let short = add_doc(&c, "note.txt", "The captain counted seven barrels.".into()).await;
    let j =
        c.digest_document(&short, &DigestRequest { model: Some("reader".into()), ..Default::default() }).await.unwrap();
    let j = c.wait_job(&j.id, Duration::from_millis(20), Some(Duration::from_secs(30))).await.unwrap();
    let r = j.result.unwrap();
    assert_eq!((r["parts"].as_u64(), r["calls"].as_u64()), (Some(1), Some(1)));

    // Chat attachments live in the hidden `_chat` collection: they are read like any other
    // document, with the request shape the chat chip sends (`{mode, lang}`).
    let store = h.server.state().services.knowledge().await.unwrap();
    let tenant = nano_core::TenantId::local();
    let added = tokio::task::spawn_blocking(move || {
        store.add_bytes_owned(&tenant, "_chat", "upload.txt", book(3).into_bytes(), false)
    })
    .await
    .unwrap()
    .unwrap();
    let chat_doc = added.document.id.clone();
    let http = h.http();
    let r = http
        .post(h.url(&format!("/api/v1/knowledge/documents/{chat_doc}/digest")))
        .json(&serde_json::json!({ "mode": "fast", "lang": "kk" }))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 202);
    let job: nano_client::Job = r.json().await.unwrap();
    let j = c.wait_job(&job.id, Duration::from_millis(20), Some(Duration::from_secs(30))).await.unwrap();
    assert!(j.succeeded(), "{:?}", j.error);
    let r = j.result.unwrap();
    assert!(r["text"].is_string());
    assert_eq!((r["document"]["collection"].as_str(), r["lang"].as_str()), (Some("_chat"), Some("kk")));
    h.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn digest_validates_its_input() {
    let h = start(Duration::from_millis(1), "ok").await;
    let c = h.client(None);
    // No model installed yet.
    let id = add_doc(&c, "a.txt", book(2)).await;
    let e = c.digest_document(&id, &DigestRequest::default()).await.unwrap_err();
    assert_eq!(e.code(), "not_ready", "{e}");
    add_model(&h, &c).await;
    let e = c.digest_document("doc_missing", &DigestRequest::default()).await.unwrap_err();
    assert_eq!((e.code(), e.status()), ("not_found", Some(404)));
    let long = DigestRequest { instruction: Some("x".repeat(2001)), ..Default::default() };
    assert_eq!(c.digest_document(&id, &long).await.unwrap_err().code(), "invalid_input");
    let bad = DigestRequest { model: Some("no-such-model".into()), ..Default::default() };
    assert_eq!(c.digest_document(&id, &bad).await.unwrap_err().code(), "not_found");
    // Unknown fields and modes are refused.
    let http = h.http();
    let r = http
        .post(h.url(&format!("/api/v1/knowledge/documents/{id}/digest")))
        .json(&serde_json::json!({ "mode": "turbo" }))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 400);
    let r = http
        .post(h.url(&format!("/api/v1/knowledge/documents/{id}/digest")))
        .json(&serde_json::json!({ "language": "ru" }))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 400);
    h.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn digest_cancels_and_does_not_block_ingestion() {
    // Slow model: ~50 tokens × 20 ms per call.
    let answer = "word ".repeat(50);
    let h = start(Duration::from_millis(20), &answer).await;
    let c = h.client(None);
    add_model(&h, &c).await;
    let id = add_doc(&c, "voyage.txt", book(80)).await;
    let job =
        c.digest_document(&id, &DigestRequest { model: Some("reader".into()), ..Default::default() }).await.unwrap();
    // Wait until it runs, then ingest another document meanwhile: the ingestion job has
    // its own slot and finishes while the digest is still running.
    let running = c.wait_job(&job.id, Duration::from_millis(20), Some(Duration::from_millis(300))).await;
    assert!(running.is_err(), "the digest is still running");
    // Past loading the model (slow on some CI runners): the cancel below lands in a call.
    let t = std::time::Instant::now();
    while c
        .job(&job.id)
        .await
        .unwrap()
        .details
        .as_ref()
        .and_then(|d| d["phase"].as_str())
        .is_none_or(|p| p == "loading")
    {
        assert!(t.elapsed() < Duration::from_secs(30), "the model loads");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let t = std::time::Instant::now();
    add_doc(&c, "other.txt", "Another short document about ships.".into()).await;
    assert!(t.elapsed() < Duration::from_secs(10));
    assert_eq!(c.job(&job.id).await.unwrap().state, "running");

    let j = c.cancel_job(&job.id).await.unwrap();
    assert!(j.cancel_requested);
    let j = c.wait_job(&job.id, Duration::from_millis(20), Some(Duration::from_secs(10))).await.unwrap();
    assert_eq!(j.state, "cancelled");
    let details = j.details.clone().unwrap();
    let cancel = &details["cancel"];
    assert!(["decode", "between_calls", "call_finished"].contains(&cancel["at"].as_str().unwrap_or("")), "{details}");
    assert_eq!(j.details.unwrap()["phase"], "cancelled");
    h.shutdown().await;
}
