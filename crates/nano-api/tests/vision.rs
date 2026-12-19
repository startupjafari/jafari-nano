//! Image input (`image_url` parts) of `/v1/chat/completions` over the mock backend: model
//! choice, `vision.*` errors with reasons, limits, the vision switch and `/v1/models`.

mod common;

use common::{Harness, Setup};
use serde_json::{Value as Json, json};
use std::io::Cursor;
use std::time::Duration;

fn png(w: u32, h: u32) -> Vec<u8> {
    let img = image::RgbImage::from_fn(w, h, |x, y| image::Rgb([(x % 256) as u8, (y % 256) as u8, 128]));
    let mut out = Vec::new();
    image::DynamicImage::ImageRgb8(img).write_to(&mut Cursor::new(&mut out), image::ImageFormat::Png).unwrap();
    out
}

fn data_url(mime: &str, bytes: &[u8]) -> String {
    format!("data:{mime};base64,{}", nano_api::b64::encode(bytes))
}

fn image_message(text: &str, urls: &[String]) -> Json {
    let mut parts = vec![json!({"type": "text", "text": text})];
    parts.extend(urls.iter().map(|u| json!({"type": "image_url", "image_url": {"url": u}})));
    json!({"role": "user", "content": parts})
}

async fn post(h: &Harness, body: &Json) -> (u16, Json) {
    let r = h.http().post(h.url("/v1/chat/completions")).json(body).send().await.unwrap();
    let status = r.status().as_u16();
    (status, r.json().await.unwrap_or(Json::Null))
}

fn reason(v: &Json) -> &str {
    v["error"]["reason"]["code"].as_str().unwrap_or("")
}

/// A harness with vision on, a text model `plain` and a vision model `vis` (GGUF + projector).
async fn harness(tweak: impl FnOnce(&mut nano_core::NanoConfig) + 'static) -> Harness {
    let h = Harness::start(Setup { pinned: true, ..Setup::default() }.config(move |c| {
        c.vision.enabled = Some(true);
        tweak(c);
    }))
    .await;
    let c = h.client(None);
    let models = h.server.state().services.config.models_dir();
    let plain = nano_infer::testing::write_synthetic_model(&models, "plain.gguf");
    let vis_dir = models.join("vis");
    std::fs::create_dir_all(&vis_dir).unwrap();
    let vis = nano_infer::testing::write_synthetic_model(&vis_dir, "tiny-vl.gguf");
    let mmproj = vis_dir.join("mmproj-tiny-vl-F16.gguf");
    std::fs::write(&mmproj, nano_infer::testing::projector_gguf(128, "apache-2.0")).unwrap();
    for (path, id, projector) in [(plain, "plain", None), (vis, "vis", Some(mmproj))] {
        let add = nano_client::AddModel {
            path: path.display().to_string(),
            id: Some(id.into()),
            projector: projector.map(|p| p.display().to_string()),
            ..Default::default()
        };
        let j = c.add_model(&add).await.unwrap();
        let j = c.wait_job(&j.id, Duration::from_millis(20), Some(Duration::from_secs(20))).await.unwrap();
        assert!(j.succeeded(), "{id}: {:?}", j.error);
    }
    h
}

#[tokio::test]
async fn an_image_reaches_the_vision_model_downscaled() {
    let h = harness(|_| {}).await;
    let url = data_url("image/png", &png(2000, 1000));
    // `auto` picks the model that accepts images.
    let (s, v) =
        post(&h, &json!({"model": "auto", "messages": [image_message("what is this?", std::slice::from_ref(&url))]}))
            .await;
    assert_eq!(s, 200, "{v}");
    assert_eq!(v["model"], "vis");
    assert_eq!(v["choices"][0]["message"]["content"], "Mock vision: 1 image(s): 768x384 image/png");
    let img = &v["nano"]["images"][0];
    assert_eq!((img["original_width"].as_u64(), img["original_height"].as_u64()), (Some(2000), Some(1000)));
    assert_eq!((img["width"].as_u64(), img["height"].as_u64()), (Some(768), Some(384)));
    assert_eq!(img["format"], "png");
    assert_eq!(v["nano"]["provenance"]["route"], "neural");

    // Pinned, streamed, through the Rust client; an image-only message (no text) is fine.
    let c = h.client(None);
    let mut req = nano_client::ChatRequest::new(vec![nano_client::ChatMessage::user_with_images("", vec![url])]);
    req.model = "vis".into();
    let (text, _) = c.chat_collect(&req).await.unwrap();
    assert_eq!(text, "Mock vision: 1 image(s): 768x384 image/png");

    // A text request still works on the text model.
    let (s, v) = post(&h, &json!({"model": "plain", "messages": [{"role": "user", "content": "hi"}]})).await;
    assert_eq!(s, 200, "{v}");
    h.shutdown().await;
}

#[tokio::test]
async fn models_without_vision_refuse_images_with_a_reason() {
    let h = harness(|_| {}).await;
    let msg = image_message("x", &[data_url("image/png", &png(8, 8))]);
    let (s, v) = post(&h, &json!({"model": "plain", "messages": [msg.clone()]})).await;
    assert_eq!((s, reason(&v)), (400, "vision.model_without_vision"), "{v}");
    assert_eq!(v["error"]["reason"]["params"]["model"], "plain");
    assert_eq!(v["error"]["code"], "invalid_input");

    // The switch: off → a clear reason; `/v1/models` follows; on again → accepted.
    let c = h.client(None);
    let off = c
        .set_model_vision("vis", &nano_client::VisionChange { enabled: Some(false), ..Default::default() })
        .await
        .unwrap();
    assert_eq!(off["capabilities"]["vision"], false);
    assert_eq!(off["vision"]["reason"], "disabled");
    let (s, v) = post(&h, &json!({"model": "vis", "messages": [msg.clone()]})).await;
    assert_eq!((s, reason(&v)), (400, "vision.model_vision_off"), "{v}");
    let (s, v) = post(&h, &json!({"model": "auto", "messages": [msg.clone()]})).await;
    assert_eq!((s, reason(&v)), (400, "vision.no_vision_model"), "{v}");
    let models = c.openai_models().await.unwrap();
    let caps = |id: &str| {
        models["data"].as_array().unwrap().iter().find(|m| m["id"] == id).unwrap()["nano"]["capabilities"].clone()
    };
    assert!(!caps("vis").as_array().unwrap().contains(&json!("vision")));
    c.set_model_vision("vis", &nano_client::VisionChange { enabled: Some(true), ..Default::default() }).await.unwrap();
    let models = c.openai_models().await.unwrap();
    let vis = models["data"].as_array().unwrap().iter().find(|m| m["id"] == "vis").unwrap().clone();
    assert!(vis["nano"]["capabilities"].as_array().unwrap().contains(&json!("vision")), "{vis}");
    let plain = models["data"].as_array().unwrap().iter().find(|m| m["id"] == "plain").unwrap().clone();
    assert!(!plain["nano"]["capabilities"].as_array().unwrap().contains(&json!("vision")));
    let detail = c.model("vis").await.unwrap();
    assert_eq!(detail["capabilities"]["vision"], true);
    assert_eq!(detail["vision"]["projector"], "mmproj-tiny-vl-F16.gguf");
    let (s, _) = post(&h, &json!({"model": "vis", "messages": [msg]})).await;
    assert_eq!(s, 200);

    // The Hardware Analyzer counts the projector while vision is on.
    let rec: Json =
        h.http().get(h.url("/api/v1/hardware/recommend?model=vis")).send().await.unwrap().json().await.unwrap();
    let projector = rec["vision"]["projector_bytes"].as_u64().unwrap();
    assert!(rec["vision"]["included_bytes"].as_u64().unwrap() > projector, "{rec}");
    assert!(rec["notes"].as_array().unwrap().iter().any(|n| n.as_str().unwrap().contains("vision projector")), "{rec}");

    // Loaded with vision, then switched off: the daemon unloads the instance.
    let off = c
        .set_model_vision("vis", &nano_client::VisionChange { enabled: Some(false), ..Default::default() })
        .await
        .unwrap();
    assert_eq!(off["unloaded"], true, "{off}");
    let rec: Json =
        h.http().get(h.url("/api/v1/hardware/recommend?model=vis")).send().await.unwrap().json().await.unwrap();
    assert_eq!(rec["vision"]["included_bytes"], 0, "vision off costs nothing: {rec}");
    h.shutdown().await;
}

#[tokio::test]
async fn bad_images_are_refused_before_any_model_work() {
    let h = harness(|c| c.vision.max_image_mb = 1).await;
    let good = data_url("image/png", &png(8, 8));
    let cases: Vec<(Json, u16, &str)> = vec![
        (image_message("x", &["https://example.com/cat.png".into()]), 400, "vision.not_data_url"),
        (image_message("x", &[data_url("image/gif", b"GIF89a\x01\x00\x01\x00")]), 400, "vision.unsupported_format"),
        (image_message("x", &["data:image/png;base64,@@@".into()]), 400, "vision.bad_base64"),
        (image_message("x", &[data_url("image/png", &png(8, 8)[..40])]), 400, "vision.undecodable"),
        (image_message("x", &[data_url("image/png", &vec![0x89; 1_200_000])]), 413, "vision.too_large"),
        (image_message("x", &vec![good.clone(); 5]), 400, "vision.too_many_images"),
        (
            json!({"role": "system", "content": [{"type": "image_url", "image_url": {"url": good.clone()}}]}),
            400,
            "vision.not_user",
        ),
        (json!({"role": "user", "content": [{"type": "image_url"}]}), 400, "vision.bad_part"),
    ];
    for (msg, status, code) in cases {
        let mut messages = vec![msg];
        if code == "vision.not_user" {
            messages.push(json!({"role": "user", "content": "x"}));
        }
        let (s, v) = post(&h, &json!({"model": "vis", "messages": messages})).await;
        assert_eq!((s, reason(&v)), (status, code), "{v}");
        assert!(v["error"]["reason"]["message"].as_str().is_some_and(|m| !m.is_empty()));
    }
    let tools = json!([{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]);
    let (s, v) = post(
        &h,
        &json!({"model": "vis", "tools": tools, "messages": [image_message("x", std::slice::from_ref(&good))]}),
    )
    .await;
    assert_eq!((s, reason(&v)), (400, "vision.with_tools"), "{v}");
    let (s, v) = post(
        &h,
        &json!({"model": "vis", "nano": {"force_route": "algorithmic"}, "messages": [image_message("x", &[good])]}),
    )
    .await;
    assert_eq!(s, 400, "{v}");
    assert_eq!(h.mock.loaded(), 0, "no model was loaded for refused requests");
    h.shutdown().await;
}

#[tokio::test]
async fn vision_switched_off_globally_is_explained() {
    let h = harness(|c| c.vision.enabled = Some(false)).await;
    let msg = image_message("x", &[data_url("image/png", &png(8, 8))]);
    let (s, v) = post(&h, &json!({"model": "vis", "messages": [msg.clone()]})).await;
    assert_eq!((s, reason(&v)), (400, "vision.disabled_globally"), "{v}");
    let (s, v) = post(&h, &json!({"model": "auto", "messages": [msg]})).await;
    assert_eq!((s, reason(&v)), (400, "vision.disabled_globally"), "{v}");
    let detail = h.client(None).model("vis").await.unwrap();
    assert_eq!(detail["vision"]["globally_enabled"], false);
    h.shutdown().await;
}

#[tokio::test]
async fn a_large_image_fits_the_chat_body_limit_but_not_other_routes() {
    // 3 MB of base64 is above `api.max_body_kb` (1 MB) but within the chat route's limit.
    let h = harness(|_| {}).await;
    let mut noisy = image::RgbImage::new(1400, 1000);
    let mut x = 1u32;
    for p in noisy.pixels_mut() {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        *p = image::Rgb([x as u8, (x >> 8) as u8, (x >> 16) as u8]);
    }
    let mut bytes = Vec::new();
    image::DynamicImage::ImageRgb8(noisy).write_to(&mut Cursor::new(&mut bytes), image::ImageFormat::Png).unwrap();
    assert!(bytes.len() > 2 * 1024 * 1024, "{}", bytes.len());
    let (s, v) =
        post(&h, &json!({"model": "vis", "messages": [image_message("x", &[data_url("image/png", &bytes)])]})).await;
    assert_eq!(s, 200, "{v}");
    let r = h
        .http()
        .post(h.url("/v1/completions"))
        .json(&json!({"model": "vis", "prompt": "x".repeat(2 * 1024 * 1024)}))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 413);
    h.shutdown().await;
}
