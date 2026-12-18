//! Platform commands through the real binary (ТЗ-3 §22 → docs/api/CLI_MAP.md): import,
//! library operations, license checks, genome convert/inspect/verify/merge in-process, and
//! `search` / `pull` / `downloads` / `genome convert` through a daemon that downloads from a
//! local fixture "Hugging Face" on 127.0.0.1:0. No internet, tiny synthetic models.

use nano_tensor::{DType, SafetensorsWriter};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

const APACHE: &str = "\n                                 Apache License\n                           Version 2.0, January 2004\n                        http://www.apache.org/licenses/\n\n   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION\n\n   1. Definitions.\n\n      \"License\" shall mean the terms and conditions for use, reproduction,\n      and distribution as defined by Sections 1 through 9 of this document.\n\n   2. Grant of Copyright License. Subject to the terms and conditions of\n      this License, each Contributor hereby grants to You a perpetual,\n      worldwide, non-exclusive, no-charge, royalty-free, irrevocable\n      copyright license to reproduce, prepare Derivative Works of,\n\n   3. Grant of Patent License.\n\n   4. Redistribution. You may reproduce and distribute copies of the\n";

// ------------------------------------------------------------------ tiny models

const TOKENIZER: &str = r#"{"version":"1.0","added_tokens":[{"id":0,"content":"<s>","special":true}],
"model":{"type":"BPE","vocab":{"<s>":0,"a":1,"b":2,"c":3,"d":4,"ab":5,"cd":6,"abcd":7},"merges":["a b","c d","ab cd"]}}"#;

fn write_model(dir: &Path, seed: u32, license: Option<&str>) {
    std::fs::create_dir_all(dir).unwrap();
    let config = json!({
        "architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_size": 4,
        "intermediate_size": 6, "num_hidden_layers": 1, "num_attention_heads": 2,
        "num_key_value_heads": 1, "vocab_size": 8, "tie_word_embeddings": true,
        "max_position_embeddings": 64, "torch_dtype": "float32", "bos_token_id": 0, "eos_token_id": 0
    });
    std::fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&config).unwrap()).unwrap();
    std::fs::write(dir.join("tokenizer.json"), TOKENIZER).unwrap();
    if let Some(l) = license {
        std::fs::write(dir.join("LICENSE"), l).unwrap();
    }
    let p = "model.layers.0";
    let tensors: Vec<(String, Vec<u64>)> = vec![
        ("model.embed_tokens.weight".into(), vec![8, 4]),
        (format!("{p}.input_layernorm.weight"), vec![4]),
        (format!("{p}.self_attn.q_proj.weight"), vec![4, 4]),
        (format!("{p}.self_attn.k_proj.weight"), vec![2, 4]),
        (format!("{p}.self_attn.v_proj.weight"), vec![2, 4]),
        (format!("{p}.self_attn.o_proj.weight"), vec![4, 4]),
        (format!("{p}.post_attention_layernorm.weight"), vec![4]),
        (format!("{p}.mlp.gate_proj.weight"), vec![6, 4]),
        (format!("{p}.mlp.up_proj.weight"), vec![6, 4]),
        (format!("{p}.mlp.down_proj.weight"), vec![4, 6]),
        ("model.norm.weight".into(), vec![4]),
    ];
    let decl: Vec<(String, DType, Vec<u64>)> =
        tensors.iter().map(|(n, s)| (n.clone(), DType::F32, s.clone())).collect();
    let mut w = SafetensorsWriter::create(&dir.join("model.safetensors"), &decl, &BTreeMap::new()).unwrap();
    for (i, (n, s)) in tensors.iter().enumerate() {
        let len = s.iter().product::<u64>() as usize;
        let v: Vec<f32> = if n.contains("norm") {
            vec![1.0; len]
        } else {
            (0..len).map(|j| ((j as f32 + 1.0) * 0.37 + seed as f32 * 1.3 + i as f32).sin() * 0.5).collect()
        };
        w.write_f32(n, &v).unwrap();
    }
    w.finish().unwrap();
}

// ------------------------------------------------------------------ fixture hub (std only)

struct Repo {
    id: String,
    license: Option<String>,
    files: Vec<(String, Vec<u8>)>,
}

fn details(r: &Repo) -> Value {
    let siblings: Vec<Value> = r.files.iter().map(|(n, b)| json!({ "rfilename": n, "size": b.len() })).collect();
    let mut tags = vec!["safetensors".to_string(), "llama".into(), "text-generation".into()];
    let mut v = json!({
        "id": r.id, "modelId": r.id, "author": r.id.split('/').next(), "private": false, "gated": false,
        "sha": "0123456789abcdef0123456789abcdef01234567", "pipeline_tag": "text-generation",
        "downloads": 10, "likes": 1, "siblings": siblings,
        "config": { "architectures": ["LlamaForCausalLM"], "model_type": "llama" },
    });
    if let Some(l) = &r.license {
        tags.push(format!("license:{l}"));
        v["cardData"] = json!({ "license": l });
    }
    v["tags"] = json!(tags);
    v
}

fn respond(mut s: std::net::TcpStream, repos: &[Repo]) {
    let mut reader = BufReader::new(s.try_clone().unwrap());
    let mut line = String::new();
    if reader.read_line(&mut line).is_err() {
        return;
    }
    let mut parts = line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let target = parts.next().unwrap_or("/").to_string();
    let mut range: Option<usize> = None;
    loop {
        let mut h = String::new();
        if reader.read_line(&mut h).unwrap_or(0) == 0 || h == "\r\n" {
            break;
        }
        let lower = h.to_ascii_lowercase();
        if let Some(v) = lower.strip_prefix("range: bytes=") {
            range = v.trim().split('-').next().and_then(|x| x.parse().ok());
        }
    }
    let path = target.split('?').next().unwrap_or("/").to_string();
    let (status, ctype, body): (&str, &str, Vec<u8>) = if path == "/api/models" {
        let items: Vec<Value> = repos.iter().map(details).collect();
        ("200 OK", "application/json", serde_json::to_vec(&items).unwrap())
    } else if let Some(rest) = path.strip_prefix("/api/models/") {
        let id = rest.split("/revision/").next().unwrap_or_default();
        match repos.iter().find(|r| r.id == id) {
            Some(r) => ("200 OK", "application/json", serde_json::to_vec(&details(r)).unwrap()),
            None => ("404 Not Found", "text/plain", b"no".to_vec()),
        }
    } else {
        let p: Vec<&str> = path.trim_start_matches('/').splitn(5, '/').collect();
        let file = (p.len() == 5 && p[2] == "resolve")
            .then(|| repos.iter().find(|r| r.id == format!("{}/{}", p[0], p[1])))
            .flatten()
            .and_then(|r| r.files.iter().find(|(n, _)| n == p[4]));
        match file {
            Some((_, bytes)) => {
                let start = range.filter(|s| *s < bytes.len());
                let body = bytes[start.unwrap_or(0)..].to_vec();
                let mut head = format!(
                    "HTTP/1.1 {}\r\nContent-Length: {}\r\nAccept-Ranges: bytes\r\nConnection: close\r\n",
                    if start.is_some() { "206 Partial Content" } else { "200 OK" },
                    body.len()
                );
                if let Some(s) = start {
                    head.push_str(&format!("Content-Range: bytes {s}-{}/{}\r\n", bytes.len() - 1, bytes.len()));
                }
                head.push_str("\r\n");
                let _ = s.write_all(head.as_bytes());
                if method != "HEAD" {
                    let _ = s.write_all(&body);
                }
                return;
            }
            None => ("404 Not Found", "text/plain", b"no".to_vec()),
        }
    };
    let head = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = s.write_all(head.as_bytes());
    if method != "HEAD" {
        let _ = s.write_all(&body);
    }
}

fn start_hub(repos: Vec<Repo>) -> String {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap();
    let repos = Arc::new(repos);
    std::thread::spawn(move || {
        for s in l.incoming().flatten() {
            let repos = repos.clone();
            std::thread::spawn(move || respond(s, &repos));
        }
    });
    format!("http://{addr}")
}

fn repo(id: &str, dir: &Path, license: Option<&str>) -> Repo {
    let mut files: Vec<(String, Vec<u8>)> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap())
        .map(|e| (e.file_name().to_string_lossy().into_owned(), std::fs::read(e.path()).unwrap()))
        .collect();
    files.sort();
    Repo { id: id.into(), license: license.map(str::to_string), files }
}

// ------------------------------------------------------------------ binary harness

struct Env {
    dir: tempfile::TempDir,
    extra: Vec<(String, String)>,
}

impl Env {
    fn new() -> Self {
        Env { dir: tempfile::tempdir().unwrap(), extra: Vec::new() }
    }

    fn data_dir(&self) -> PathBuf {
        self.dir.path().join("data").join("jafari-nano")
    }

    fn path(&self, p: &str) -> PathBuf {
        self.dir.path().join(p)
    }

    fn run(&self, args: &[&str]) -> Output {
        let mut c = Command::new(env!("CARGO_BIN_EXE_jafari-nano"));
        for (k, _) in std::env::vars_os() {
            let k = k.to_string_lossy().into_owned();
            if k.starts_with("JAFARI_NANO_") || k.ends_with("_TOKEN") {
                c.env_remove(k);
            }
        }
        let home = self.path("home");
        std::fs::create_dir_all(&home).unwrap();
        c.env("HOME", &home)
            .env("XDG_CONFIG_HOME", self.path("config"))
            .env("APPDATA", self.path("appdata"))
            .env("JAFARI_NANO_ENGINE__DATA_DIR", self.data_dir())
            .env("NO_PROXY", "127.0.0.1,localhost")
            .env("JAFARI_NANO_INFERENCE__RUNTIME_DIR", self.path("no-runtime"))
            // Human output is asserted in English whatever the locale of the machine (TD-052).
            .env("JAFARI_NANO_LANG", "en");
        for (k, v) in &self.extra {
            c.env(k, v);
        }
        c.args(args).output().unwrap()
    }

    fn serve(&self) -> Daemon {
        let mut c = Command::new(env!("CARGO_BIN_EXE_jafari-nano"));
        for (k, _) in std::env::vars_os() {
            let k = k.to_string_lossy().into_owned();
            if k.starts_with("JAFARI_NANO_") || k.ends_with("_TOKEN") {
                c.env_remove(k);
            }
        }
        c.env("HOME", self.path("home"))
            .env("XDG_CONFIG_HOME", self.path("config"))
            .env("JAFARI_NANO_ENGINE__DATA_DIR", self.data_dir())
            .env("NO_PROXY", "127.0.0.1,localhost")
            .env("JAFARI_NANO_INFERENCE__RUNTIME_DIR", self.path("no-runtime"))
            // Human output is asserted in English whatever the locale of the machine (TD-052).
            .env("JAFARI_NANO_LANG", "en");
        for (k, v) in &self.extra {
            c.env(k, v);
        }
        std::fs::create_dir_all(self.path("home")).unwrap();
        let child = c.args(["serve", "--port", "0"]).stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap();
        let info = self.data_dir().join("daemon.json");
        let start = Instant::now();
        while !std::fs::read(&info).ok().is_some_and(|b| serde_json::from_slice::<Value>(&b).is_ok()) {
            assert!(start.elapsed() < Duration::from_secs(20), "daemon did not start");
            std::thread::sleep(Duration::from_millis(50));
        }
        Daemon(child)
    }
}

struct Daemon(Child);

impl Drop for Daemon {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn ok(out: &Output) -> Value {
    assert_eq!(
        out.status.code(),
        Some(0),
        "stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout)
        .unwrap_or_else(|e| panic!("not JSON ({e}): {}", String::from_utf8_lossy(&out.stdout)))
}

fn err(out: &Output) -> (i32, Value) {
    let v: Value = serde_json::from_slice(&out.stdout).unwrap_or(Value::Null);
    (out.status.code().unwrap_or(-1), v)
}

// ------------------------------------------------------------------ tests

#[test]
fn library_license_and_genome_without_a_daemon() {
    let env = Env::new();
    let (a, b) = (env.path("src/a"), env.path("src/b"));
    write_model(&a, 1, Some(APACHE));
    write_model(&b, 2, Some(APACHE));
    let s = |p: &Path| p.to_str().unwrap().to_string();

    let m = ok(&env.run(&["import", &s(&a), "--id", "a", "--json"]));
    assert_eq!(m["spec"]["format"], "safetensors", "{m}");
    assert_eq!(m["spec"]["license"]["spdx"], "Apache-2.0");
    ok(&env.run(&["models", "add", &s(&b), "--id", "b", "--json"]));

    let f = ok(&env.run(&["models", "files", "a", "--json"]));
    assert_eq!(f["files"].as_array().unwrap().len(), 4, "{f}");
    let r = ok(&env.run(&["models", "rename", "a", "Model A", "--json"]));
    assert_eq!(r["spec"]["display_name"], "Model A");
    let c = ok(&env.run(&["models", "clone", "a", "a2", "--json"]));
    assert_eq!(c["spec"]["id"], "a2");
    // Moving is limited to the models dir and `inference.allowed_dirs`; a refused move
    // creates nothing.
    let outside = env.path("outside/x");
    let (code, e) = err(&env.run(&["models", "move", "a2", &s(&outside), "--json"]));
    assert_eq!((code, e["error"]["code"].as_str()), (9, Some("permission_denied")), "{e}");
    assert!(!outside.exists());
    let inside = env.data_dir().join("models").join("moved");
    let mv = ok(&env.run(&["models", "move", "a2", &s(&inside), "--json"]));
    assert!(mv["path"].as_str().unwrap().contains("moved"), "{mv}");

    let l = ok(&env.run(&["license", "check", "a", "b", "--op", "merge", "--json"]));
    assert_eq!(l["allowed"], true, "{l}");
    let l = ok(&env.run(&["license", "check", "a", "--op", "redistribute-derivative", "--json"]));
    assert_eq!(l["forbidden"], false, "{l}");

    let compat = ok(&env.run(&["genome", "compat", "a", "b", "--json"]));
    assert!(compat["compatible_methods"].as_array().unwrap().iter().any(|m| m == "linear"), "{compat}");
    let merged = ok(&env.run(&["genome", "merge", "a", "b", "--weights", "0.5,0.5", "--name", "ab", "--json"]));
    assert_eq!(merged["model"]["spec"]["id"], "ab", "{merged}");
    let p = ok(&env.run(&["models", "provenance", "ab", "--json"]));
    assert_eq!(p["provenance"]["parents"].as_array().unwrap().len(), 2, "{p}");

    let conv = ok(&env.run(&["genome", "convert", "a", "--codec", "lossless", "--name", "a-jng", "--json"]));
    assert_eq!(conv["spec"]["format"], "jng", "{conv}");
    let i = ok(&env.run(&["genome", "inspect", "a-jng", "--json"]));
    assert_eq!(i["tensor_count"], 11, "{i}");
    let v = ok(&env.run(&["genome", "verify", "a-jng", "--json"]));
    assert_eq!(v["ok"], true, "{v}");
    let out = env.path("export");
    let x = ok(&env.run(&["models", "export", "a-jng", &s(&out), "--safetensors", "--json"]));
    assert!(x["files"].as_array().unwrap().iter().any(|f| f.as_str().unwrap().ends_with(".safetensors")), "{x}");
    // Lossless f32 round trip: the exported tensors are the original bytes.
    let orig = nano_tensor::SafetensorsModel::open(&a).unwrap();
    let back = nano_tensor::SafetensorsModel::open(&out.join("a-jng")).unwrap();
    for t in orig.tensors() {
        assert_eq!(orig.read_bytes(&t.name).unwrap(), back.read_bytes(&t.name).unwrap(), "{}", t.name);
    }

    let rec = ok(&env.run(&["hardware", "recommend", "a", "--json"]));
    assert!(rec["recommendation"]["fit"].is_string(), "{rec}");
    let (code, e) = err(&env.run(&["pull", "test/x", "--json"]));
    assert_eq!((code, e["error"]["code"].as_str()), (7, Some("not_ready")), "pull needs the daemon: {e}");
}

#[test]
fn pull_and_convert_through_the_daemon() {
    let src = tempfile::tempdir().unwrap();
    let (open, unknown) = (src.path().join("open"), src.path().join("unknown"));
    write_model(&open, 3, Some(APACHE));
    write_model(&unknown, 4, None);
    let hub =
        start_hub(vec![repo("test/Tiny-Open", &open, Some("apache-2.0")), repo("test/Tiny-Unknown", &unknown, None)]);
    let mut env = Env::new();
    env.extra.push(("JAFARI_NANO_HUB__HUGGINGFACE_URL".into(), hub));
    let _d = env.serve();

    let s = ok(&env.run(&["search", "tiny", "--json"]));
    assert_eq!(s["items"].as_array().unwrap().len(), 2, "{s}");

    let p = ok(&env.run(&["pull", "hf:test/Tiny-Open", "--json"]));
    assert_eq!(p["registration"], json!({ "status": "registered", "model_id": "tiny-open" }), "{p}");
    let m = ok(&env.run(&["models", "inspect", "tiny-open", "--json"]));
    assert_eq!(m["record"]["install"], "downloaded");

    // No license metadata: the daemon asks for a confirmation; the CLI says how to give it.
    let out = env.run(&["pull", "test/Tiny-Unknown", "--json"]);
    let (code, e) = err(&out);
    assert_eq!((code, e["error"]["code"].as_str()), (9, Some("permission_denied")), "{e}");
    assert!(e["error"]["message"].as_str().unwrap().contains("--accept-license"), "{e}");
    let p = ok(&env.run(&["pull", "test/Tiny-Unknown", "--accept-license", "--json"]));
    assert_eq!(p["registration"]["status"], "registered", "{p}");

    let list = ok(&env.run(&["downloads", "list", "--json"]));
    assert_eq!(list["downloads"].as_array().unwrap().len(), 2);
    let id = list["downloads"][0]["id"].as_str().unwrap().to_string();
    let set = ok(&env.run(&["downloads", "settings", "--rate-limit", "1048576", "--json"]));
    assert_eq!(set["rate_limit_bps"], 1048576);
    ok(&env.run(&["downloads", "cancel", &id, "--json"]));
    assert_eq!(ok(&env.run(&["downloads", "list", "--json"]))["downloads"].as_array().unwrap().len(), 1);

    // Jobs in the daemon, followed by the CLI.
    let conv = ok(&env.run(&[
        "genome",
        "convert",
        "tiny-open",
        "--codec",
        "rtn",
        "--bits",
        "4",
        "--group",
        "0",
        "--name",
        "tiny-q4",
        "--json",
    ]));
    assert_eq!(conv["spec"]["format"], "jng", "{conv}");
    let v = ok(&env.run(&["genome", "verify", "tiny-q4", "--json"]));
    assert_eq!(v["ok"], true, "{v}");
    let l = ok(&env.run(&["license", "list", "--json"]));
    assert!(l["acceptances"].as_array().unwrap().iter().any(|a| a["operation"] == "local_use"), "{l}");
}

/// ТЗ-3 §30 steps 6 and 13 from the CLI: a safetensors model and its rtn 4-bit `.jng` run
/// on the Jafari runtime in-process (`run --model`) and through the daemon
/// (`models load` / `run` / `models unload`).
#[test]
fn safetensors_and_jng_run_on_the_jafari_runtime() {
    let env = Env::new();
    let src =
        nano_infer::testing::tiny_runtime_model(&env.path("src/TinyChat"), nano_infer::testing::TinyFamily::Llama, 5);
    let m = ok(&env.run(&["models", "add", src.to_str().unwrap(), "--id", "tiny", "--json"]));
    assert_eq!(m["spec"]["capabilities"], serde_json::json!(["chat", "completion", "streaming", "tokenize"]), "{m}");

    let r = ok(&env.run(&["run", "--model", "tiny", "--max-tokens", "8", "Hello!", "--json"]));
    assert_eq!(r["provenance"]["executor"], "jafari-runtime:tiny", "{r}");
    assert_eq!(r["stats"]["completion_tokens"], 8, "{r}");
    assert!(!r["text"].as_str().unwrap().is_empty(), "{r}");

    let conv =
        ok(&env.run(&["genome", "convert", "tiny", "--codec", "rtn", "--group", "32", "--name", "tiny-q4", "--json"]));
    assert!(conv.to_string().contains("tiny-q4"), "{conv}");
    let q = ok(&env.run(&["run", "--model", "tiny-q4", "--max-tokens", "8", "Hello!", "--json"]));
    assert_eq!(q["provenance"]["executor"], "jafari-runtime:tiny-q4", "{q}");

    let _d = env.serve();
    let l = ok(&env.run(&["models", "load", "tiny", "--json"]));
    assert!(l.to_string().contains("jafari-runtime"), "{l}");
    let r2 = ok(&env.run(&["run", "--model", "tiny", "--max-tokens", "8", "Hello!", "--json"]));
    assert_eq!(r2["provenance"]["executor"], "jafari-runtime:tiny", "{r2}");
    assert!(r2["via"].as_str().unwrap().starts_with("daemon"), "{r2}");
    assert_eq!(r2["text"], r["text"], "seeded sampling: same answer in-process and through the daemon");
    ok(&env.run(&["models", "unload", "tiny", "--json"]));
}

fn write_words(path: &Path, seed: u64, words: usize) {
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
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, s).unwrap();
}

/// `genome optimize` (ТЗ-3 §9, §22): in this process with the default texts under the
/// data dir (lossless: registered, bit-exact), then through the daemon with explicit
/// texts and targets nothing can meet (exit code 10, nothing registered, the numbers in
/// the JSON report).
#[test]
fn genome_optimize_in_process_and_through_the_daemon() {
    let env = Env::new();
    let src = nano_infer::testing::tiny_runtime_model(&env.path("src/Tiny"), nano_infer::testing::TinyFamily::Llama, 6);
    ok(&env.run(&["models", "add", src.to_str().unwrap(), "--id", "tiny", "--json"]));

    // No texts given and none at the default place: the error names where they go.
    let (code, e) = err(&env.run(&["genome", "optimize", "tiny", "--profile", "lossless", "--json"]));
    assert_eq!(code, 2, "{e}");
    let msg = e["error"]["message"].as_str().unwrap().replace('\\', "/");
    assert!(msg.contains("optimize/texts/calibration.txt"), "{e}");
    let texts = env.data_dir().join("optimize").join("texts");
    write_words(&texts.join("calibration.txt"), 1, 4000);
    write_words(&texts.join("evaluation.txt"), 2, 4000);
    let v = ok(&env.run(&["genome", "optimize", "tiny", "--profile", "lossless", "--json"]));
    assert_eq!((v["passed"].as_bool(), v["model"]["spec"]["id"].as_str()), (Some(true), Some("tiny-lossless")), "{v}");
    assert!(v["report"]["bit_exact_tensors"].as_u64().is_some(), "{}", v["report"]);
    let (code, _) = err(&env.run(&["genome", "optimize", "tiny", "--profile", "balanced", "--max-kl", "1", "--json"]));
    assert_eq!(code, 2, "targets belong to --profile custom");

    let _d = env.serve();
    let (calib, eval) = (env.data_dir().join("models/texts/a.txt"), env.data_dir().join("models/texts/b.txt"));
    write_words(&calib, 3, 4000);
    write_words(&eval, 4, 4000);
    let out = env.run(&[
        "genome",
        "optimize",
        "tiny",
        "--profile",
        "custom",
        "--target-bits",
        "2.5",
        "--max-kl",
        "0",
        "--max-ppl-ratio",
        "1",
        "--min-top1",
        "1",
        "--calib",
        calib.to_str().unwrap(),
        "--eval",
        eval.to_str().unwrap(),
        "--name",
        "tiny-strict",
        "--json",
    ]);
    let (code, v) = err(&out);
    assert_eq!(code, 10, "Quality Guard failed: {v}\n{}", String::from_utf8_lossy(&out.stderr));
    assert_eq!((v["passed"].as_bool(), v["status"].as_str()), (Some(false), Some("failed-quality-guard")), "{v}");
    assert!(v["model"].is_null());
    assert!(v["report"]["guard"]["attempts"][0]["quality"]["mean_kl"].as_f64().unwrap() > 0.0, "{v}");
    let (code, _) = err(&env.run(&["models", "inspect", "tiny-strict", "--json"]));
    assert_eq!(code, 4, "nothing registered");
}
