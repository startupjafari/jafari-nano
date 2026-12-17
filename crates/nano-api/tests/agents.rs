//! Agents, tools, OpenAI tool calling and MCP over Streamable HTTP (ТЗ-3 §23), against
//! the in-process daemon with the deterministic mock backend. The mock answers by rules
//! matched against the raw prompt the daemon renders, so these tests also check what the
//! model sees (tool definitions, tool results).

mod common;

use common::{Harness, Setup, sse_payloads};
use nano_api::KeyStore;
use nano_infer::mock::MockConfig;
use nano_infer::testing::GgufBuilder;
use serde_json::{Value, json};
use std::time::Duration;

/// A ChatML (Qwen2.5-style) chat template: the daemon renders tools in the Hermes format.
const CHATML: &str = "{%- if tools %}<|im_start|>system\n{{ tools }}<|im_end|>\n{%- endif %}{%- for message in \
                      messages %}<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n{%- endfor %}";
const LLAMA3: &str = "{{- bos_token }}<|start_header_id|>system<|end_header_id|>\n\n{{ system }}<|eot_id|>";

const WEATHER_CALL: &str =
    "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";

fn gguf(template: &str) -> Vec<u8> {
    GgufBuilder::default()
        .str("general.architecture", "llama")
        .str("general.name", "Tiny Chat")
        .str("general.license", "apache-2.0")
        .u32("general.file_type", 15)
        .u32("llama.context_length", 8192)
        .u32("llama.block_count", 4)
        .u32("llama.embedding_length", 128)
        .u32("llama.attention.head_count", 8)
        .u32("llama.attention.head_count_kv", 2)
        .str("tokenizer.ggml.model", "gpt2")
        .str_array("tokenizer.ggml.tokens", 5000)
        .str("tokenizer.chat_template", template)
        .tensor("token_embd.weight", &[128, 5000])
        .tensor("blk.0.attn_q.weight", &[128, 128])
        .build()
}

fn rules() -> MockConfig {
    let r = |a: &str, b: &str| (a.to_string(), b.to_string());
    MockConfig {
        rules: vec![
            // Checked first: this model never stops calling tools.
            r("Loop forever", "<tool_call>\n{\"name\": \"current_time\", \"arguments\": {}}\n</tool_call>"),
            // A tool result is in the prompt: the final answer.
            r("<tool_response>", "It is 21 degrees in Paris."),
            r("<|start_header_id|>ipython", "Llama says 21 degrees."),
            // Llama 3 format: a bare JSON call.
            r(
                "<|start_header_id|>user<|end_header_id|>\n\nweather in Paris",
                "{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\"}}",
            ),
            r("weather in Paris", WEATHER_CALL),
            r(
                "Compute 2+2*3",
                "<tool_call>\n{\"name\": \"calculate\", \"arguments\": {\"expression\": \"2+2*3\"}}\n</tool_call>",
            ),
            r(
                "Use the admin tool",
                "<tool_call>\n{\"name\": \"download_model\", \"arguments\": {\"repo\": \"a/b\"}}\n</tool_call>",
            ),
        ],
        ..MockConfig::default()
    }
}

async fn start(setup: Setup) -> Harness {
    Harness::start(Setup { pinned: true, mock: rules(), ..setup }).await
}

async fn add(h: &Harness, id: &str, template: &str) {
    add_as(h, id, template, None).await
}

async fn add_as(h: &Harness, id: &str, template: &str, key: Option<&str>) {
    let dir = h.server.state().services.config.models_dir();
    let p = dir.join(format!("{id}.gguf"));
    std::fs::write(&p, gguf(template)).unwrap();
    let c = h.client(key.map(str::to_string));
    let j = c
        .add_model(&nano_client::AddModel { path: p.display().to_string(), id: Some(id.into()), ..Default::default() })
        .await
        .unwrap();
    assert!(c.wait_job(&j.id, Duration::from_millis(20), Some(Duration::from_secs(20))).await.unwrap().succeeded());
}

fn weather_tools() -> Value {
    json!([{ "type": "function", "function": {
        "name": "get_weather", "description": "Current weather in a city",
        "parameters": { "type": "object", "properties": { "city": { "type": "string" } }, "required": ["city"] },
    }}])
}

async fn post(h: &Harness, path: &str, key: Option<&str>, body: &Value) -> (u16, Value) {
    let mut rb = h.http().post(h.url(path)).json(body);
    if let Some(k) = key {
        rb = rb.bearer_auth(k);
    }
    let r = rb.send().await.unwrap();
    let status = r.status().as_u16();
    (status, r.json().await.unwrap_or(Value::Null))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn openai_tool_calling_round_trip() {
    let h = start(Setup::default()).await;
    add(&h, "qwen", CHATML).await;
    let body = json!({
        "model": "qwen",
        "messages": [{ "role": "user", "content": "What is the weather in Paris?" }],
        "tools": weather_tools(),
    });
    let (st, r) = post(&h, "/v1/chat/completions", None, &body).await;
    assert_eq!(st, 200, "{r}");
    let choice = &r["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls", "{r}");
    assert!(choice["message"]["content"].is_null());
    let call = &choice["message"]["tool_calls"][0];
    assert_eq!(call["type"], "function");
    assert_eq!(call["function"]["name"], "get_weather");
    let args: Value = serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args, json!({"city": "Paris"}));
    assert!(call["id"].as_str().unwrap().starts_with("call_"));
    assert_eq!(r["nano"]["tool_format"], "hermes");

    // Second turn with the tool result: the model sees it inside <tool_response>.
    let body2 = json!({
        "model": "qwen",
        "messages": [
            { "role": "user", "content": "What is the weather in Paris?" },
            { "role": "assistant", "content": null, "tool_calls": [call] },
            { "role": "tool", "tool_call_id": call["id"], "content": "{\"temp_c\": 21}" },
        ],
        "tools": weather_tools(),
    });
    let (st, r) = post(&h, "/v1/chat/completions", None, &body2).await;
    assert_eq!(st, 200, "{r}");
    assert_eq!(r["choices"][0]["finish_reason"], "stop");
    assert_eq!(r["choices"][0]["message"]["content"], "It is 21 degrees in Paris.");
    assert!(r["choices"][0]["message"].get("tool_calls").is_none());

    // tool_choice none: the call text is not parsed as a call (and tools are not offered).
    let mut none = body.clone();
    none["tool_choice"] = json!("none");
    let (_, r) = post(&h, "/v1/chat/completions", None, &none).await;
    assert_eq!(r["choices"][0]["finish_reason"], "stop", "{r}");

    // Streaming: deltas never show the call markup; the call arrives as delta.tool_calls.
    let mut sbody = body.clone();
    sbody["stream"] = json!(true);
    sbody["stream_options"] = json!({"include_usage": true});
    let resp = h.http().post(h.url("/v1/chat/completions")).json(&sbody).send().await.unwrap();
    assert_eq!(resp.status(), 200);
    let events = sse_payloads(resp).await;
    assert_eq!(events.last().unwrap(), "[DONE]");
    let chunks: Vec<Value> =
        events.iter().filter(|e| *e != "[DONE]").map(|e| serde_json::from_str(e).unwrap()).collect();
    let text: String =
        chunks.iter().filter_map(|c| c["choices"][0]["delta"]["content"].as_str()).collect::<Vec<_>>().join("");
    assert!(!text.contains("<tool_call>"), "markup leaked: {text:?}");
    let calls: Vec<&Value> = chunks.iter().filter_map(|c| c["choices"][0]["delta"].get("tool_calls")).collect();
    assert_eq!(calls.len(), 1, "{chunks:?}");
    assert_eq!(calls[0][0]["index"], 0);
    assert_eq!(calls[0][0]["function"]["name"], "get_weather");
    assert!(chunks.iter().any(|c| c["choices"][0]["finish_reason"] == "tool_calls"));
    assert!(chunks.iter().any(|c| c["usage"]["total_tokens"].as_u64().is_some_and(|t| t > 0)));

    // Llama 3 models: JSON calls with `parameters`.
    add(&h, "llama", LLAMA3).await;
    let mut lb = json!({
        "model": "llama",
        "messages": [{ "role": "user", "content": "weather in Paris" }],
        "tools": weather_tools(),
    });
    let (st, r) = post(&h, "/v1/chat/completions", None, &lb).await;
    assert_eq!(st, 200, "{r}");
    assert_eq!(r["nano"]["tool_format"], "llama3");
    assert_eq!(r["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "get_weather", "{r}");
    let call = r["choices"][0]["message"]["tool_calls"][0].clone();
    lb["messages"] = json!([
        { "role": "user", "content": "weather in Paris" },
        { "role": "assistant", "tool_calls": [call] },
        { "role": "tool", "tool_call_id": call["id"], "content": "21" },
    ]);
    let (_, r) = post(&h, "/v1/chat/completions", None, &lb).await;
    assert_eq!(r["choices"][0]["message"]["content"], "Llama says 21 degrees.", "{r}");

    // Refusals: `auto` model, bad tools, legacy functions.
    for (b, code) in [
        (
            json!({"model": "auto", "messages": [{"role": "user", "content": "x"}], "tools": weather_tools()}),
            "unsupported",
        ),
        (
            json!({"model": "qwen", "messages": [{"role": "user", "content": "x"}], "tools": [{"type": "function", "function": {"name": "bad name"}}]}),
            "invalid_input",
        ),
        (
            json!({"model": "qwen", "messages": [{"role": "user", "content": "x"}], "functions": [{"name": "f"}]}),
            "unsupported",
        ),
        (
            json!({"model": "qwen", "messages": [{"role": "user", "content": "x"}], "tools": weather_tools(), "tool_choice": "sometimes"}),
            "invalid_input",
        ),
    ] {
        let (st, r) = post(&h, "/v1/chat/completions", None, &b).await;
        assert_eq!(r["error"]["code"], code, "{st} {r}");
    }
    h.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tools_and_agents_crud_with_admin_gating() {
    let h = start(Setup::default().config(|c| {
        c.api.require_auth = true;
        c.api.rate_limit_per_minute = 0;
    }))
    .await;
    let keys = KeyStore::for_config(&h.server.state().services.config);
    let admin = keys.create_with("ops", None, true).unwrap().key;
    let user = keys.create("app", Some("tenant-a")).unwrap().key;
    let get = |path: &str, key: &str| {
        let rb = h.http().get(h.url(path)).bearer_auth(key);
        async move {
            let r = rb.send().await.unwrap();
            (r.status().as_u16(), r.json::<Value>().await.unwrap_or(Value::Null))
        }
    };

    let (st, tools) = get("/api/v1/tools", &user).await;
    assert_eq!(st, 200);
    let list = tools["tools"].as_array().unwrap();
    assert!(list.len() >= 14);
    let dl = list.iter().find(|t| t["name"] == "download_model").unwrap();
    assert_eq!((dl["admin_only"].as_bool(), dl["available"].as_bool()), (Some(true), Some(false)));
    let (_, tools) = get("/api/v1/tools", &admin).await;
    assert!(tools["tools"].as_array().unwrap().iter().any(|t| t["name"] == "download_model" && t["available"] == true));

    // Presets on first start.
    let (st, agents) = get("/api/v1/agents", &user).await;
    assert_eq!(st, 200);
    let ids: Vec<&str> = agents["agents"].as_array().unwrap().iter().map(|a| a["id"].as_str().unwrap()).collect();
    assert_eq!(ids, ["calculator", "model-scout", "optimizer-assistant"]);

    let body = json!({"name": "Helper Bot", "system_prompt": "Be brief.", "tools": ["calculate"], "max_steps": 3});
    let (st, r) = post(&h, "/api/v1/agents", Some(&user), &body).await;
    assert_eq!((st, r["error"]["code"].as_str()), (403, Some("permission_denied")), "{r}");
    let (st, r) = post(&h, "/api/v1/agents", Some(&admin), &body).await;
    assert_eq!(st, 201, "{r}");
    assert_eq!(r["id"], "helper-bot");
    assert_eq!(r["max_steps"], 3);
    let (st, r) = post(&h, "/api/v1/agents", Some(&admin), &json!({"name": "X", "tools": ["rm_rf"]})).await;
    assert_eq!((st, r["error"]["code"].as_str()), (400, Some("invalid_input")), "unknown tool: {r}");
    let (st, _) = post(&h, "/api/v1/agents", Some(&admin), &json!({"name": "X", "max_steps": 99})).await;
    assert_eq!(st, 400, "max_steps ≤ 16");
    let (st, _) = post(&h, "/api/v1/agents", Some(&admin), &json!({"id": "helper-bot", "name": "dup"})).await;
    assert_eq!(st, 400, "duplicate id");

    let put = |key: &str, b: Value| {
        let rb = h.http().put(h.url("/api/v1/agents/helper-bot")).bearer_auth(key).json(&b);
        async move {
            let r = rb.send().await.unwrap();
            (r.status().as_u16(), r.json::<Value>().await.unwrap_or(Value::Null))
        }
    };
    assert_eq!(put(&user, json!({"name": "Hacked"})).await.0, 403);
    let (st, r) = put(&admin, json!({"description": "Arithmetic", "temperature": 0.5})).await;
    assert_eq!(st, 200, "{r}");
    assert_eq!((r["name"].as_str(), r["description"].as_str()), (Some("Helper Bot"), Some("Arithmetic")));
    let (st, r) = put(&admin, json!({"model": "no-such-model"})).await;
    assert_eq!((st, r["error"]["code"].as_str()), (404, Some("not_found")), "{r}");
    let (_, r) = get("/api/v1/agents/helper-bot", &user).await;
    assert_eq!(r["description"], "Arithmetic");

    let del = |key: &str| h.http().delete(h.url("/api/v1/agents/helper-bot")).bearer_auth(key.to_string()).send();
    assert_eq!(del(&user).await.unwrap().status(), 403);
    assert_eq!(del(&admin).await.unwrap().status(), 200);
    assert_eq!(get("/api/v1/agents/helper-bot", &admin).await.0, 404);
    h.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn agent_runs_call_tools_and_keep_transcripts() {
    let h = start(Setup::default().config(|c| {
        c.api.require_auth = true;
        c.api.rate_limit_per_minute = 0;
    }))
    .await;
    let keys = KeyStore::for_config(&h.server.state().services.config);
    let admin = keys.create_with("ops", None, true).unwrap().key;
    let user = keys.create("app", Some("tenant-a")).unwrap().key;
    let other = keys.create("other", Some("tenant-b")).unwrap().key;
    // No chat model yet: a clear error.
    let (st, r) =
        post(&h, "/api/v1/agents/calculator/runs", Some(&user), &json!({"input": "hi", "stream": false})).await;
    assert_eq!((st, r["error"]["code"].as_str()), (503, Some("not_ready")), "{r}");
    add_as(&h, "qwen", CHATML, Some(&admin)).await;

    // Streaming run: step → tool_call → tool_result (real calculator) → final.
    let resp = h
        .http()
        .post(h.url("/api/v1/agents/calculator/runs"))
        .bearer_auth(&user)
        .json(&json!({"input": "Compute 2+2*3"}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let run_id = resp.headers()["x-nano-run-id"].to_str().unwrap().to_string();
    let events = sse_payloads(resp).await;
    assert_eq!(events.last().unwrap(), "[DONE]");
    let ev: Vec<Value> = events.iter().filter(|e| *e != "[DONE]").map(|e| serde_json::from_str(e).unwrap()).collect();
    let types: Vec<&str> = ev.iter().map(|e| e["type"].as_str().unwrap()).collect();
    assert_eq!(types.first(), Some(&"run"));
    assert!(types.contains(&"tool_call") && types.contains(&"tool_result"), "{types:?}");
    let result = ev.iter().find(|e| e["type"] == "tool_result").unwrap();
    assert_eq!(result["ok"], true, "{result}");
    assert_eq!(result["result"]["value"], "8", "{result}");
    let fin = ev.iter().find(|e| e["type"] == "final").unwrap();
    assert_eq!(fin["content"], "It is 21 degrees in Paris.");
    assert_eq!(fin["steps"], 2);

    // Transcript: owner and admin see it, another tenant does not.
    let get = |path: String, key: &str| {
        let rb = h.http().get(h.url(&path)).bearer_auth(key);
        async move {
            let r = rb.send().await.unwrap();
            (r.status().as_u16(), r.json::<Value>().await.unwrap_or(Value::Null))
        }
    };
    let path = format!("/api/v1/agents/calculator/runs/{run_id}");
    let (st, run) = get(path.clone(), &user).await;
    assert_eq!(st, 200, "{run}");
    assert_eq!(
        (run["status"].as_str(), run["output"].as_str()),
        (Some("completed"), Some("It is 21 degrees in Paris."))
    );
    assert!(run["events"].as_array().unwrap().iter().any(|e| e["type"] == "tool_result"));
    assert_eq!(get(path.clone(), &admin).await.0, 200);
    assert_eq!(get(path, &other).await.0, 404);
    let (_, runs) = get("/api/v1/agents/calculator/runs".into(), &other).await;
    assert_eq!(runs["runs"], json!([]));
    let (_, runs) = get("/api/v1/agents/calculator/runs".into(), &user).await;
    assert_eq!(runs["runs"].as_array().unwrap().len(), 1);

    // Admin-only tools are refused for a non-admin at call time.
    let body = json!({"id": "dl", "name": "Downloader", "tools": ["download_model"], "max_steps": 2});
    assert_eq!(post(&h, "/api/v1/agents", Some(&admin), &body).await.0, 201);
    let (st, run) =
        post(&h, "/api/v1/agents/dl/runs", Some(&user), &json!({"input": "Use the admin tool", "stream": false})).await;
    assert_eq!(st, 200, "{run}");
    let res = run["events"].as_array().unwrap().iter().find(|e| e["type"] == "tool_result").cloned().unwrap();
    assert_eq!(res["ok"], false);
    assert!(res["error"].as_str().unwrap().contains("admin"), "{res}");

    // A model that keeps calling tools stops at max_steps with a forced answer.
    let (_, run) =
        post(&h, "/api/v1/agents/calculator/runs", Some(&user), &json!({"input": "Loop forever", "stream": false}))
            .await;
    assert_eq!(run["status"], "completed", "{run}");
    assert!(run["steps"].as_u64().unwrap() <= 4, "{run}");
    let fin = run["events"].as_array().unwrap().iter().find(|e| e["type"] == "final").cloned().unwrap();
    assert_eq!(fin["finish_reason"], "max_steps", "{fin}");

    // Cancel of an unknown run is a no-op.
    let (_, r) = post(&h, "/api/v1/agents/calculator/runs/run-nope/cancel", Some(&user), &json!({})).await;
    assert_eq!(r["cancelled"], false);
    h.shutdown().await;
}

async fn mcp(h: &Harness, sid: Option<&str>, body: &Value) -> reqwest::Response {
    let mut rb = h.http().post(h.url("/mcp")).header("accept", "application/json, text/event-stream").json(body);
    if let Some(s) = sid {
        rb = rb.header("mcp-session-id", s).header("mcp-protocol-version", "2025-06-18");
    }
    rb.send().await.unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mcp_streamable_http() {
    let h = start(Setup::default()).await;
    add(&h, "qwen", CHATML).await;
    let init = json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "1"}}});
    let r = mcp(&h, None, &init).await;
    assert_eq!(r.status(), 200);
    let sid = r.headers()["mcp-session-id"].to_str().unwrap().to_string();
    let v: Value = r.json().await.unwrap();
    assert_eq!(v["result"]["protocolVersion"], "2025-06-18");
    assert_eq!(v["result"]["serverInfo"]["name"], "jafari-nano");
    let r = mcp(&h, Some(&sid), &json!({"jsonrpc": "2.0", "method": "notifications/initialized"})).await;
    assert_eq!(r.status(), 202);

    let v: Value =
        mcp(&h, Some(&sid), &json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})).await.json().await.unwrap();
    let names: Vec<&str> =
        v["result"]["tools"].as_array().unwrap().iter().map(|t| t["name"].as_str().unwrap()).collect();
    assert!(names.contains(&"hardware_report") && names.contains(&"chat") && names.contains(&"calculate"), "{names:?}");

    let call = |id: u32, name: &str, args: Value| json!({"jsonrpc": "2.0", "id": id, "method": "tools/call", "params": {"name": name, "arguments": args}});
    let v: Value = mcp(&h, Some(&sid), &call(3, "calculate", json!({"expression": "6*7"}))).await.json().await.unwrap();
    assert_eq!(v["result"]["isError"], false, "{v}");
    assert_eq!(v["result"]["structuredContent"]["value"], "42", "{v}");
    let v: Value = mcp(&h, Some(&sid), &call(4, "hardware_report", json!({}))).await.json().await.unwrap();
    assert_eq!(v["result"]["isError"], false, "{v}");
    assert!(v["result"]["content"][0]["text"].as_str().unwrap().contains("cpu"), "{v}");
    let v: Value =
        mcp(&h, Some(&sid), &call(5, "chat", json!({"prompt": "hello", "model": "qwen"}))).await.json().await.unwrap();
    assert_eq!(v["result"]["isError"], false, "{v}");
    assert!(v["result"]["content"][0]["text"].as_str().unwrap().contains("deterministic mock answer"), "{v}");
    let v: Value = mcp(&h, Some(&sid), &call(6, "calculate", json!({}))).await.json().await.unwrap();
    assert_eq!(v["result"]["isError"], true, "schema violation is a tool error: {v}");
    let v: Value = mcp(&h, Some(&sid), &call(7, "nope", json!({}))).await.json().await.unwrap();
    assert_eq!(v["error"]["code"], -32602, "{v}");

    let v: Value = mcp(&h, Some(&sid), &json!({"jsonrpc": "2.0", "id": 8, "method": "resources/list"}))
        .await
        .json()
        .await
        .unwrap();
    assert_eq!(v["result"]["resources"][0]["uri"], "nano://models/qwen", "{v}");
    let v: Value = mcp(
        &h,
        Some(&sid),
        &json!({"jsonrpc": "2.0", "id": 9, "method": "resources/read", "params": {"uri": "nano://models/qwen"}}),
    )
    .await
    .json()
    .await
    .unwrap();
    assert!(v["result"]["contents"][0]["text"].as_str().unwrap().contains("qwen"), "{v}");
    let v: Value =
        mcp(&h, Some(&sid), &json!({"jsonrpc": "2.0", "id": 10, "method": "prompts/list"})).await.json().await.unwrap();
    assert!(v["result"]["prompts"].as_array().unwrap().iter().any(|p| p["name"] == "calculator"), "{v}");

    // Session errors, foreign Origin, GET, DELETE.
    let r = mcp(&h, None, &json!({"jsonrpc": "2.0", "id": 11, "method": "tools/list"})).await;
    assert_eq!(r.status(), 400);
    let r = mcp(&h, Some("nope"), &json!({"jsonrpc": "2.0", "id": 12, "method": "tools/list"})).await;
    assert_eq!(r.status(), 404);
    let r = h.http().post(h.url("/mcp")).header("origin", "https://evil.example").json(&init).send().await.unwrap();
    assert_eq!(r.status(), 403);
    assert_eq!(h.http().get(h.url("/mcp")).send().await.unwrap().status(), 405);
    let info: Value = h.http().get(h.url("/api/v1/mcp")).send().await.unwrap().json().await.unwrap();
    assert_eq!(info["protocol_version"], "2025-06-18");
    assert_eq!(info["stdio"]["args"], json!(["mcp"]));
    assert_eq!(info["sessions"], 1);
    let r = h.http().delete(h.url("/mcp")).header("mcp-session-id", &sid).send().await.unwrap();
    assert_eq!(r.status(), 204);
    let r = mcp(&h, Some(&sid), &json!({"jsonrpc": "2.0", "id": 13, "method": "tools/list"})).await;
    assert_eq!(r.status(), 404);
    h.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mcp_hides_and_refuses_admin_tools_for_non_admin_keys() {
    let h = start(Setup::default().config(|c| {
        c.api.require_auth = true;
        c.api.rate_limit_per_minute = 0;
    }))
    .await;
    let keys = KeyStore::for_config(&h.server.state().services.config);
    let user = keys.create("app", Some("tenant-a")).unwrap().key;
    let admin = keys.create_with("ops", None, true).unwrap().key;
    let c = h.client(Some(user.clone()));
    // No key: 401 before MCP.
    let r = mcp(
        &h,
        None,
        &json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}}),
    )
    .await;
    assert_eq!(r.status(), 401);
    let init = json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}});
    let r = c.mcp_post(&init, None, None).await.unwrap();
    let sid = r.session_id.unwrap();
    let list = c
        .mcp_post(&json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}), Some(&sid), Some("2025-06-18"))
        .await
        .unwrap();
    let names: Vec<String> = list.body.unwrap()["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap().to_string())
        .collect();
    assert!(!names.iter().any(|n| n == "download_model" || n == "optimize_model"), "{names:?}");
    let call = json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "optimize_model", "arguments": {"model": "x"}}});
    let r = c.mcp_post(&call, Some(&sid), Some("2025-06-18")).await.unwrap();
    let body = r.body.unwrap();
    assert_eq!(body["result"]["isError"], true, "{body}");
    // Another key cannot use this session.
    let ca = h.client(Some(admin));
    let r = ca.mcp_post(&json!({"jsonrpc": "2.0", "id": 4, "method": "tools/list"}), Some(&sid), None).await.unwrap();
    assert_eq!(r.status, 404);
    assert_eq!(c.mcp_delete(&sid).await.unwrap(), 204);
    h.shutdown().await;
}
