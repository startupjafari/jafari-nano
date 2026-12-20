//! `knowledge add|list|search|digest`, `cache stats`, `memory stats`.
//!
//! With a daemon, files are uploaded over loopback (the daemon may not be allowed to read
//! the user's paths: `knowledge.ingest_roots`); directories are walked here and each
//! supported file is uploaded. Without a daemon the store is opened in this process.

use crate::cli::{KnowledgeCommand, ModeArg, StatsCommand};
use crate::context::Context;
use crate::daemon::{self, from_client};
use crate::i18n::catalog::knowledge as m;
use crate::local::{self, to_json};
use crate::output::{Report, Text, bytes};
use crate::rt;
use crate::{err, tr};
use nano_client::NanoClient;
use nano_core::{NanoError, NanoResult, TenantId};
use nano_knowledge::{AddRequest, DocType, SearchOptions};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::time::Duration;

const MAX_FILES: usize = 10_000;
const MAX_DEPTH: usize = 16;

fn supported(p: &Path) -> bool {
    p.extension().and_then(|e| e.to_str()).and_then(DocType::from_extension).is_some()
}

/// Supported files under `dir` (no symlink following, bounded depth/count, sorted).
fn walk(dir: &Path) -> NanoResult<Vec<PathBuf>> {
    let mut out = Vec::new();
    let mut stack = vec![(dir.to_path_buf(), 0usize)];
    while let Some((d, depth)) = stack.pop() {
        for entry in std::fs::read_dir(&d)? {
            let entry = entry?;
            let ft = entry.file_type()?;
            let p = entry.path();
            if ft.is_dir() && depth < MAX_DEPTH {
                stack.push((p, depth + 1));
            } else if ft.is_file() && supported(&p) {
                out.push(p);
                if out.len() > MAX_FILES {
                    return Err(NanoError::ResourceExhausted(err!(
                        m::TOO_MANY_FILES,
                        max = MAX_FILES,
                        dir = dir.display()
                    )));
                }
            }
        }
    }
    out.sort();
    Ok(out)
}

fn files_of(paths: &[PathBuf]) -> NanoResult<Vec<(PathBuf, String)>> {
    let mut files = Vec::new();
    for p in paths {
        let meta = std::fs::metadata(p).map_err(|e| NanoError::InvalidInput(format!("{}: {e}", p.display())))?;
        if meta.is_dir() {
            for f in walk(p)? {
                let name = f.strip_prefix(p).unwrap_or(&f).to_string_lossy().replace('\\', "/");
                files.push((f, name));
            }
        } else {
            let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            files.push((p.clone(), name));
        }
    }
    Ok(files)
}

async fn add_remote(c: &NanoClient, paths: &[PathBuf], collection: &str, replace: bool) -> NanoResult<Value> {
    let mut documents = Vec::new();
    let mut errors = Vec::new();
    for (path, source) in files_of(paths)? {
        let res: NanoResult<Value> = async {
            let bytes = std::fs::read(&path)?;
            let job = if replace {
                c.upload_document(Some(collection), &source, bytes).await.map_err(from_client)?
            } else {
                c.add_document(&nano_client::AddDocument {
                    collection: Some(collection.to_string()),
                    source: Some(source.clone()),
                    content_base64: Some(nano_api::b64::encode(&bytes)),
                    replace: Some(false),
                    ..Default::default()
                })
                .await
                .map_err(from_client)?
            };
            let job = c.wait_job(&job.id, Duration::from_millis(50), None).await.map_err(from_client)?;
            match (job.succeeded(), job.error) {
                (true, _) => Ok(job.result.unwrap_or_default()),
                (false, Some(e)) => Err(NanoError::InvalidInput(e.message)),
                (false, None) => Err(NanoError::Internal(err!(m::INGEST_ENDED, state = job.state))),
            }
        }
        .await;
        match res {
            Ok(v) => documents.extend(v["documents"].as_array().cloned().unwrap_or_default()),
            Err(e) => errors.push(serde_json::json!({ "source": source, "error": e.to_body() })),
        }
    }
    Ok(serde_json::json!({ "collection": collection, "documents": documents, "errors": errors }))
}

async fn add_local(
    cfg: &nano_core::NanoConfig,
    paths: &[PathBuf],
    collection: &str,
    replace: bool,
) -> NanoResult<Value> {
    let services = local::services(cfg.clone())?;
    let store = services.knowledge().await?;
    let tenant = TenantId::local();
    let mut documents = Vec::new();
    let mut errors = Vec::new();
    for (path, source) in files_of(paths)? {
        let r = std::fs::read(&path).map_err(NanoError::from).and_then(|bytes| {
            store.add_bytes(&AddRequest {
                tenant: &tenant,
                collection,
                source: &source,
                bytes: &bytes,
                replace_same_source: replace,
            })
        });
        match r {
            Ok(o) => documents.push(to_json(&o)?),
            Err(e) => errors.push(serde_json::json!({ "source": source, "error": e.to_body() })),
        }
    }
    services.shutdown().await;
    Ok(serde_json::json!({ "collection": collection, "documents": documents, "errors": errors }))
}

/// One progress line of a digest (from the job's `details`).
fn digest_status(d: &Value) -> String {
    let n = |k: &str| d[k].as_u64().unwrap_or(0);
    let line = match d["phase"].as_str().unwrap_or("") {
        "loading" => tr!(m::DIGEST_LOADING, model = d["model"].as_str().unwrap_or("?")),
        "planning" => tr!(m::DIGEST_PLANNING),
        "map" => tr!(m::DIGEST_MAP, n = (n("done") + 1).min(n("parts").max(1)), parts = n("parts")),
        "reduce" => tr!(m::DIGEST_REDUCE, level = n("level"), n = n("done") + 1, total = n("total").max(n("done") + 1)),
        "final" => tr!(m::DIGEST_FINAL),
        other => other.to_string(),
    };
    let pct = match (n("total"), n("done")) {
        (t, done) if t > 0 => format!("{:>3}% ", done * 100 / t),
        _ => String::new(),
    };
    match d["eta_ms"].as_u64() {
        Some(ms) if ms > 0 => format!("{pct}{line} · {}", tr!(m::DIGEST_ETA, eta = human_ms(ms))),
        _ => format!("{pct}{line}"),
    }
}

/// `95 s`, `12 min`, `1 h 05 min`.
fn human_ms(ms: u64) -> String {
    let s = ms.div_ceil(1000);
    match s {
        0..=99 => format!("{s} s"),
        100..=3599 => format!("{} min", s.div_ceil(60)),
        _ => format!("{} h {:02} min", s / 3600, (s % 3600) / 60),
    }
}

fn mode_str(m: ModeArg) -> &'static str {
    match m {
        ModeArg::Fast => "fast",
        ModeArg::Standard => "standard",
        ModeArg::Deep => "deep",
    }
}

/// `knowledge digest`: through the daemon (a job; Ctrl-C cancels it) or in this process.
async fn digest(
    cfg: &nano_core::NanoConfig,
    daemon: Option<&NanoClient>,
    id: &str,
    req: nano_client::DigestRequest,
    json: bool,
) -> NanoResult<Value> {
    use crate::commands::platform::{end_status, status_line};
    let show = |d: &Value| status_line(json, &digest_status(d));
    let res = match daemon {
        Some(c) => {
            let first = c.digest_document(id, &req).await.map_err(from_client)?;
            let job_id = first.id.clone();
            let follow = c.follow_job(first, Duration::from_millis(600), |j| {
                if let Some(d) = &j.details
                    && !j.is_final()
                {
                    show(d);
                }
            });
            tokio::pin!(follow);
            let job = tokio::select! {
                j = &mut follow => j.map_err(from_client)?,
                _ = tokio::signal::ctrl_c() => {
                    let _ = c.cancel_job(&job_id).await;
                    follow.await.map_err(from_client)?
                }
            };
            end_status(json);
            match (job.succeeded(), job.error) {
                (true, _) => Ok(job.result.unwrap_or_default()),
                (false, Some(e)) if e.code == "cancelled" => Err(NanoError::Cancelled),
                (false, Some(e)) => Err(from_client(nano_client::ClientError::Api {
                    status: 0,
                    code: e.code,
                    message: e.message,
                    retryable: e.retryable,
                    request_id: None,
                    retry_after_secs: None,
                    reason: None,
                })),
                (false, None) => Err(NanoError::Cancelled),
            }
        }
        None => {
            let services = local::services(cfg.clone())?;
            let body = nano_api::digest::DigestBody {
                instruction: req.instruction,
                mode: req.mode.as_deref().map(str::parse).transpose()?,
                lang: req.lang.as_deref().and_then(|l| serde_json::from_value(Value::String(l.to_string())).ok()),
                model: req.model,
            };
            let prepared = nano_api::digest::prepare(&services, &TenantId::local(), id, body).await;
            let token = nano_core::CancellationToken::new();
            let out = match prepared {
                Ok(p) => {
                    let report = |p: &nano_api::digest::DigestProgress| {
                        show(&serde_json::to_value(p).unwrap_or_default());
                    };
                    let task = nano_api::digest::execute(services.clone(), p, token.clone(), report);
                    tokio::pin!(task);
                    tokio::select! {
                        r = &mut task => r,
                        _ = tokio::signal::ctrl_c() => {
                            token.cancel();
                            task.await
                        }
                    }
                }
                Err(e) => Err(e),
            };
            end_status(json);
            services.shutdown().await;
            out
        }
    };
    if matches!(res, Err(NanoError::Cancelled)) {
        status_line(json, &tr!(m::DIGEST_CANCELLED));
        end_status(json);
    }
    res
}

fn render_digest(v: &Value) -> String {
    let n = |k: &str| v[k].as_u64().unwrap_or(0);
    let mut out = v["text"].as_str().unwrap_or("").trim().to_string();
    out.push_str("\n\n");
    out.push_str(&tr!(
        m::DIGEST_SUMMARY,
        parts = n("parts"),
        calls = n("calls"),
        tokens_in = n("tokens_in"),
        tokens_out = n("tokens_out"),
        elapsed = human_ms(n("elapsed_ms")),
        model = v["model"].as_str().unwrap_or("?")
    ));
    out.push('\n');
    if n("truncated_calls") > 0 {
        out.push_str(&tr!(m::DIGEST_TRUNCATED, n = n("truncated_calls")));
        out.push('\n');
    }
    out
}

pub fn run(ctx: &Context, cmd: &KnowledgeCommand) -> NanoResult<Report> {
    let cfg = ctx.config()?.config.clone();
    let json = ctx.json;
    rt::block_on(async {
        let daemon = daemon::connect(&cfg).await?;
        match cmd {
            KnowledgeCommand::Digest { document_id, instruction, mode, model } => {
                let req = nano_client::DigestRequest {
                    instruction: instruction.clone(),
                    mode: mode.map(|m| mode_str(m).to_string()),
                    // The answer is written in the language of the CLI output.
                    lang: Some(crate::i18n::lang().code().to_string()),
                    model: model.clone(),
                };
                let v = digest(&cfg, daemon.as_ref().map(|(c, _)| c), document_id, req, json).await?;
                let human = render_digest(&v);
                Report::new(&v, human)
            }
            KnowledgeCommand::Add { paths, collection, no_replace } => {
                nano_knowledge::store::validate_collection(collection)?;
                let v = match &daemon {
                    Some((c, _)) => add_remote(c, paths, collection, !no_replace).await?,
                    None => add_local(&cfg, paths, collection, !no_replace).await?,
                };
                let docs = v["documents"].as_array().map_or(0, |a| a.len());
                let mut human = tr!(m::ADDED, n = docs, collection = collection);
                human.push('\n');
                for d in v["documents"].as_array().into_iter().flatten() {
                    human.push_str(&format!(
                        "  {:<9} {} ({})\n",
                        d["status"].as_str().unwrap_or("?"),
                        d["document"]["source"].as_str().unwrap_or("?"),
                        tr!(m::CHUNKS, n = d["document"]["chunks"].as_u64().unwrap_or(0))
                    ));
                }
                let errs = v["errors"].as_array().cloned().unwrap_or_default();
                for e in &errs {
                    human.push_str(&format!(
                        "  {:<9} {}: {}\n",
                        tr!(m::FAILED),
                        e["source"].as_str().unwrap_or("?"),
                        crate::i18n::localize_detail(e["error"]["message"].as_str().unwrap_or("?"))
                    ));
                }
                let code = if errs.is_empty() { 0 } else { 2 };
                Ok(Report::new(&v, human)?.with_exit_code(code))
            }
            KnowledgeCommand::List { collection } => {
                let v = match &daemon {
                    Some((c, _)) => c.knowledge(collection.as_deref()).await.map_err(from_client)?,
                    None => {
                        let services = local::services(cfg.clone())?;
                        let store = services.knowledge().await?;
                        let t = TenantId::local();
                        let docs = store.list(&t, collection.as_deref())?;
                        serde_json::json!({
                            "tenant": t.0, "stats": to_json(&store.stats(Some(&t))?)?,
                            "total_documents": docs.len(), "documents": to_json(&docs)?,
                        })
                    }
                };
                let s = &v["stats"];
                let mut t = Text::new();
                let no_embedder = tr!(m::EMBEDDER_NONE);
                t.section(&tr!(m::SECTION_KB))
                    .kv(&tr!(m::DOCUMENTS), s["documents"].as_u64().unwrap_or(0))
                    .kv(&tr!(m::CHUNKS_KEY), s["chunks"].as_u64().unwrap_or(0))
                    .kv(&tr!(m::TEXT), bytes(s["text_bytes"].as_u64().unwrap_or(0)))
                    .kv(&tr!(m::EMBEDDER), s["embedder"].as_str().unwrap_or(&no_embedder));
                for d in v["documents"].as_array().into_iter().flatten() {
                    t.line(format!(
                        "  {:<12} {} ({})",
                        d["collection"].as_str().unwrap_or("?"),
                        d["source"].as_str().unwrap_or("?"),
                        tr!(m::CHUNKS, n = d["chunks"].as_u64().unwrap_or(0))
                    ));
                }
                Report::new(&v, t.finish())
            }
            KnowledgeCommand::Search { query, k, collection } => {
                let v = match &daemon {
                    Some((c, _)) => c.search(query, *k as usize, collection.as_deref()).await.map_err(from_client)?,
                    None => {
                        let services = local::services(cfg.clone())?;
                        let store = services.knowledge().await?;
                        let kc = &cfg.knowledge;
                        let opts = SearchOptions {
                            k: *k as usize,
                            collections: collection.iter().cloned().collect(),
                            bm25_weight: kc.bm25_weight,
                            min_dense_score: kc.dense_floor,
                            ..SearchOptions::default()
                        };
                        to_json(&store.search(&TenantId::local(), query, &opts)?)?
                    }
                };
                let mut human = String::new();
                let hits = v["hits"].as_array().cloned().unwrap_or_default();
                if hits.is_empty() {
                    human.push_str(&tr!(m::NO_RESULTS));
                    human.push('\n');
                }
                for (i, h) in hits.iter().enumerate() {
                    let text: String = h["text"].as_str().unwrap_or("").chars().take(200).collect();
                    human.push_str(&format!(
                        "{}. {} [{}] {}\n   {}\n",
                        i + 1,
                        h["source"].as_str().unwrap_or("?"),
                        h["collection"].as_str().unwrap_or("?"),
                        tr!(m::SCORE, score = h["score"].as_f64().map_or("-".into(), |s| format!("{s:.3}"))),
                        text.replace('\n', " ")
                    ));
                }
                Report::new(&v, human)
            }
        }
    })?
}

pub fn cache(ctx: &Context, _cmd: &StatsCommand) -> NanoResult<Report> {
    let cfg = ctx.config()?.config.clone();
    rt::block_on(async {
        let v = match daemon::connect(&cfg).await? {
            Some((c, _)) => c.cache_stats().await.map_err(from_client)?,
            None => {
                let services = local::services(cfg.clone())?;
                let (cache, engine) = services.cache().await?;
                let mut v = to_json(&cache.stats())?;
                v["engine"] = engine.into();
                v
            }
        };
        let mut t = Text::new();
        t.section(&if v["engine"] == true { tr!(m::CACHE_ENGINE) } else { tr!(m::CACHE_NO_ENGINE) });
        for l in v["layers"].as_array().into_iter().flatten() {
            t.kv(
                l["layer"].as_str().unwrap_or("?"),
                tr!(
                    m::CACHE_LINE,
                    entries = l["entries"].as_u64().unwrap_or(0),
                    hits = l["hits"].as_u64().unwrap_or(0),
                    misses = l["misses"].as_u64().unwrap_or(0)
                ),
            );
        }
        Report::new(&v, t.finish())
    })?
}

pub fn memory(ctx: &Context, _cmd: &StatsCommand) -> NanoResult<Report> {
    let cfg = ctx.config()?.config.clone();
    rt::block_on(async {
        let v = match daemon::connect(&cfg).await? {
            Some((c, _)) => c.memory_stats().await.map_err(from_client)?,
            None => {
                let services = local::services(cfg.clone())?;
                to_json(&services.memory().await?.stats()?)?
            }
        };
        let mut t = Text::new();
        t.section(&tr!(m::SECTION_MEMORY));
        if let Some(o) = v.as_object() {
            for (k, val) in o {
                t.kv(k, val);
            }
        }
        Report::new(&v, t.finish())
    })?
}
