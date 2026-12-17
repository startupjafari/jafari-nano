//! Admin, memory, knowledge-management and statistics endpoints added for the Desktop
//! (Phase 12 gaps): `/api/v1/keys`, `/logs`, `/config`, `/optimize/recommendations`,
//! `/memory/{sessions,facts,clear}`, `/knowledge/{documents/{id},collections}`, `/stats`,
//! `router/stats` recent decisions.

mod common;

use common::{Harness, Setup};
use nano_api::KeyStore;
use nano_core::{Message, SessionId, TenantId};
use serde_json::Value as Json;
use std::time::Duration;

fn auth_on() -> Setup {
    Setup::default().config(|c| {
        c.api.require_auth = true;
        c.api.rate_limit_per_minute = 0;
    })
}

async fn json(resp: reqwest::Response) -> (u16, Json) {
    let status = resp.status().as_u16();
    (status, resp.json::<Json>().await.unwrap_or(Json::Null))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn admin_endpoints_need_an_admin_key_and_manage_keys() {
    let h = Harness::start(auth_on()).await;
    let keys = KeyStore::for_config(&h.server.state().services.config);
    let admin = keys.create_with("ops", None, true).unwrap();
    let user = keys.create("app", Some("tenant-a")).unwrap();
    let cu = h.client(Some(user.key.clone()));
    let ca = h.client(Some(admin.key.clone()));

    for e in [
        cu.keys().await.unwrap_err(),
        cu.create_key("x", None, false).await.unwrap_err(),
        cu.revoke_key(&admin.info.id).await.unwrap_err(),
        cu.logs(10).await.unwrap_err(),
        cu.config().await.unwrap_err(),
        cu.optimize_recommendations(None, None).await.unwrap_err(),
    ] {
        assert_eq!((e.code(), e.status()), ("permission_denied", Some(403)), "{e:?}");
    }

    let list = ca.keys().await.unwrap();
    assert_eq!(list["require_auth"], true);
    let ks = list["keys"].as_array().unwrap();
    assert_eq!(ks.len(), 2);
    let me = ks.iter().find(|k| k["id"] == admin.info.id.as_str()).unwrap();
    assert_eq!(me["admin"], true);
    assert_eq!(me["prefix"], format!("jnk_{}_", admin.info.id));
    assert!(me["last_used_at"].is_i64(), "last use is tracked: {me}");
    let text = list.to_string();
    assert!(!text.contains("sha256") && !text.contains("salt") && !text.contains(&admin.key), "no secrets: {text}");

    // Create → use → revoke → refused.
    let created = ca.create_key("desktop", Some("tenant-d"), false).await.unwrap();
    let new_key = created["key"].as_str().unwrap().to_string();
    assert!(new_key.starts_with("jnk_"));
    assert_eq!(created["info"]["tenant"], "tenant-d");
    let cn = h.client(Some(new_key));
    assert!(cn.system().await.is_ok());
    let revoked = ca.revoke_key(created["info"]["id"].as_str().unwrap()).await.unwrap();
    assert!(revoked["revoked_at"].is_i64());
    assert_eq!(cn.system().await.unwrap_err().status(), Some(401));
    assert_eq!(ca.revoke_key("ffffffff").await.unwrap_err().code(), "not_found");

    // Body validation.
    let r = h
        .http()
        .post(h.url("/api/v1/keys"))
        .bearer_auth(&admin.key)
        .json(&serde_json::json!({"name": "x", "role": "root"}))
        .send()
        .await
        .unwrap();
    assert_eq!(json(r).await.0, 400, "unknown fields are refused");
    assert_eq!(ca.create_key("bad/name", None, false).await.unwrap_err().code(), "invalid_input");
    h.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn logs_and_config_are_redacted() {
    let h = Harness::start(Setup::default().config(|c| c.logging.to_file = true)).await;
    let c = h.client(None); // auth off: loopback caller is admin
    let e = c.logs(10).await.unwrap_err();
    assert_eq!(e.code(), "unsupported", "no log file yet: {e:?}");

    let cfg = &h.server.state().services.config;
    let path = nano_api::admin::log_path(cfg);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let home = nano_api::admin::home_dir().unwrap_or_else(|| "/home/someone".into());
    let key = format!("jnk_0123abcd_{}", "a".repeat(64));
    std::fs::write(
        &path,
        format!(
            "first line\nINFO loaded {home}/models/x.gguf\nWARN provider http://user:pw@example.org/v1 key {key}\n"
        ),
    )
    .unwrap();
    let logs = c.logs(2).await.unwrap();
    let lines: Vec<&str> = logs["lines"].as_array().unwrap().iter().map(|l| l.as_str().unwrap()).collect();
    assert_eq!(lines.len(), 2, "{logs}");
    if nano_api::admin::home_dir().is_some() {
        assert_eq!(lines[0], "INFO loaded ~/models/x.gguf");
    }
    assert_eq!(lines[1], "WARN provider http://***@example.org/v1 key jnk_0123abcd_***");
    assert!(logs["file_bytes"].as_u64().unwrap() > 0);
    assert_eq!(c.logs(0).await.unwrap_err().code(), "invalid_input");
    assert_eq!(c.logs(100_000).await.unwrap_err().code(), "invalid_input");

    let conf = c.config().await.unwrap();
    assert_eq!(conf["config"]["api"]["port"], 0);
    assert_eq!(conf["config"]["logging"]["to_file"], true);
    assert!(conf["redaction"].as_str().unwrap().contains("URL credentials"));
    assert!(conf["sources"].is_object());
    h.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn optimize_recommendations_are_read_only_advice() {
    let h = Harness::start(Setup::default()).await;
    let c = h.client(None);
    let r = c.optimize_recommendations(None, Some("short")).await.unwrap();
    assert_eq!(r["workload"], "short", "{r}");
    assert!(r["recommendations"].is_array() && r["machine"].is_object(), "{r}");
    for bad in ["../x.gguf", "a/b.gguf"] {
        assert_eq!(c.optimize_recommendations(Some(bad), None).await.unwrap_err().code(), "invalid_input");
    }
    assert_eq!(c.optimize_recommendations(None, Some("huge")).await.unwrap_err().code(), "invalid_input");
    h.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn memory_sessions_and_facts_are_tenant_scoped() {
    let h = Harness::start(auth_on()).await;
    let keys = KeyStore::for_config(&h.server.state().services.config);
    let a = h.client(Some(keys.create("a", Some("tenant-a")).unwrap().key));
    let b = h.client(Some(keys.create("b", Some("tenant-b")).unwrap().key));
    let mem = h.server.state().services.memory().await.unwrap();
    let (ta, tb) = (TenantId::new("tenant-a"), TenantId::new("tenant-b"));
    let (s1, s2) = (SessionId::new("s1"), SessionId::new("s2"));
    mem.append(&ta, &s1, &Message::user("Меня зовут Аня")).unwrap();
    mem.append(&ta, &s1, &Message::assistant("Приятно познакомиться")).unwrap();
    mem.append(&tb, &s2, &Message::user("hello")).unwrap();
    let fact = mem.remember_fact(&ta, "Пользователя зовут Аня", 0.9, Some(&s1)).unwrap().expect("memory enabled");

    let sa = a.memory_sessions().await.unwrap();
    let ids: Vec<&str> = sa["sessions"].as_array().unwrap().iter().map(|s| s["session"].as_str().unwrap()).collect();
    assert_eq!(ids, ["s1"], "{sa}");
    let detail = a.memory_session("s1").await.unwrap();
    assert_eq!(detail["messages"].as_array().unwrap().len(), 2);
    assert_eq!(detail["info"]["messages"], 2);
    assert_eq!(a.memory_session("s2").await.unwrap_err().code(), "not_found", "other tenant's session");
    assert_eq!(b.delete_memory_session("s1").await.unwrap_err().code(), "not_found");

    let facts = a.memory_facts().await.unwrap();
    assert_eq!(facts["facts"].as_array().unwrap().len(), 1);
    assert_eq!(b.memory_facts().await.unwrap()["facts"].as_array().unwrap().len(), 0);
    assert_eq!(b.delete_memory_fact(fact).await.unwrap_err().code(), "not_found");
    assert_eq!(a.delete_memory_fact(fact).await.unwrap()["deleted"], true);
    assert_eq!(a.delete_memory_fact(fact).await.unwrap_err().code(), "not_found");
    let r = h.http().delete(h.url("/api/v1/memory/facts/abc")).bearer_auth(keys.create("c", None).unwrap().key).send();
    assert_eq!(json(r.await.unwrap()).await.0, 400);

    let cleared = a.delete_memory_session("s1").await.unwrap();
    assert_eq!(cleared["messages"], 2, "{cleared}");
    let all = b.clear_memory().await.unwrap();
    assert_eq!(all["sessions"], 1, "{all}");
    assert_eq!(a.memory_sessions().await.unwrap()["sessions"].as_array().unwrap().len(), 0);
    assert_eq!(b.memory_sessions().await.unwrap()["sessions"].as_array().unwrap().len(), 0);
    h.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn knowledge_documents_and_collections_can_be_deleted() {
    let h = Harness::start(auth_on()).await;
    let keys = KeyStore::for_config(&h.server.state().services.config);
    let a = h.client(Some(keys.create("a", Some("tenant-a")).unwrap().key));
    let b = h.client(Some(keys.create("b", Some("tenant-b")).unwrap().key));
    for (collection, source, text) in [("notes", "n.txt", "Jafari Nano runs on a CPU."), ("docs", "d.txt", "Routing.")]
    {
        let doc = nano_client::AddDocument {
            collection: Some(collection.into()),
            source: Some(source.into()),
            content: Some(text.into()),
            ..Default::default()
        };
        let job = a.add_document(&doc).await.unwrap();
        assert!(
            a.wait_job(&job.id, Duration::from_millis(20), Some(Duration::from_secs(20))).await.unwrap().succeeded()
        );
    }
    let cols = a.collections().await.unwrap();
    let mut names: Vec<(String, u64)> = cols["collections"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| (c["name"].as_str().unwrap().to_string(), c["documents"].as_u64().unwrap()))
        .collect();
    names.sort();
    assert_eq!(names, [("docs".to_string(), 1), ("notes".to_string(), 1)]);
    assert!(b.collections().await.unwrap()["collections"].as_array().unwrap().is_empty());

    let overview = a.knowledge(Some("notes")).await.unwrap();
    let id = overview["documents"][0]["id"].as_str().unwrap().to_string();
    assert_eq!(b.delete_document(&id).await.unwrap_err().code(), "not_found", "other tenant");
    let deleted = a.delete_document(&id).await.unwrap();
    assert_eq!(deleted["id"], id.as_str());
    assert_eq!(a.delete_document(&id).await.unwrap_err().code(), "not_found");
    assert_eq!(b.delete_collection("docs").await.unwrap_err().code(), "not_found");
    assert_eq!(a.delete_collection("docs").await.unwrap()["deleted_documents"], 1);
    assert_eq!(a.knowledge(None).await.unwrap()["total_documents"], 0);
    h.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn engine_stats_and_recent_decisions_respect_tenants() {
    let h = Harness::start(Setup { orchestrator: true, ..auth_on() }).await;
    let keys = KeyStore::for_config(&h.server.state().services.config);
    let admin = h.client(Some(keys.create_with("ops", None, true).unwrap().key));
    let a = h.client(Some(keys.create("a", Some("tenant-a")).unwrap().key));
    let b = h.client(Some(keys.create("b", Some("tenant-b")).unwrap().key));
    assert_eq!(
        a.chat(&nano_client::ChatRequest::user("Сколько будет 2 + 3? Ответь только числом."), None)
            .await
            .unwrap()
            .text(),
        "5"
    );
    assert_eq!(
        b.chat(&nano_client::ChatRequest::user("Сколько будет 7 * 6? Ответь только числом."), None)
            .await
            .unwrap()
            .text(),
        "42"
    );

    let tenants = |v: &Json| -> Vec<String> {
        v["recent"].as_array().unwrap().iter().map(|d| d["tenant"].as_str().unwrap().to_string()).collect()
    };
    assert_eq!(tenants(&a.router_stats().await.unwrap()), ["tenant-a"]);
    assert_eq!(tenants(&b.router_stats().await.unwrap()), ["tenant-b"]);
    let all = admin.router_stats().await.unwrap();
    assert_eq!(tenants(&all), ["tenant-b", "tenant-a"], "admin sees every tenant, newest first");
    assert_eq!(all["router"]["decisions"], 2);
    let r = h.http().get(h.url("/api/v1/router/stats?recent=5000")).send().await.unwrap();
    assert_eq!(r.status(), 401, "auth first");
    let stats = a.stats().await.unwrap();
    assert_eq!(stats["requests"], 2, "{stats}");
    assert_eq!(stats["by_route"]["algorithmic"], 2);
    h.shutdown().await;
}

/// The model library is shared by all tenants and `delete_file` deletes weights from the
/// server's disk: only an admin may import or remove models (TD-042).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn importing_and_removing_models_needs_an_admin_key() {
    let h = Harness::start(auth_on()).await;
    let keys = KeyStore::for_config(&h.server.state().services.config);
    let admin = keys.create_with("ops", None, true).unwrap();
    let user = keys.create("app", Some("tenant-a")).unwrap();
    let cu = h.client(Some(user.key.clone()));
    let ca = h.client(Some(admin.key.clone()));
    let models_dir = h.server.state().services.config.models_dir();
    let path = nano_infer::testing::write_synthetic_model(&models_dir, "tiny.gguf");
    let add = nano_client::AddModel { path: path.display().to_string(), id: Some("tiny".into()), ..Default::default() };

    let e = cu.add_model(&add).await.unwrap_err();
    assert_eq!((e.code(), e.status()), ("permission_denied", Some(403)), "{e:?}");
    let job = ca.add_model(&add).await.unwrap();
    let job = ca.wait_job(&job.id, Duration::from_millis(20), Some(Duration::from_secs(20))).await.unwrap();
    assert!(job.succeeded(), "{job:?}");
    let stored = ca.model("tiny").await.unwrap()["record"]["path"].as_str().unwrap().to_string();
    assert!(std::path::Path::new(&stored).exists());

    let e = cu.remove_model("tiny", true).await.unwrap_err();
    assert_eq!((e.code(), e.status()), ("permission_denied", Some(403)), "{e:?}");
    assert!(std::path::Path::new(&stored).exists(), "a non-admin key cannot delete weights");
    assert_eq!(ca.model("tiny").await.unwrap()["record"]["spec"]["id"], "tiny");
    ca.remove_model("tiny", true).await.unwrap();
    assert_eq!(ca.model("tiny").await.unwrap_err().code(), "not_found");
    h.shutdown().await;
}
