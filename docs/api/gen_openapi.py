"""Generates docs/api/openapi.json (OpenAPI 3.1) for the Jafari Nano API v1.

    python3 docs/api/gen_openapi.py docs/api/openapi.json

The route table of crates/nano-api is the source of truth: the contract test
(crates/nano-api/tests/contract.rs) fails when this spec and the mounted routes differ.
"""
import json, sys

def ref(n): return {"$ref": f"#/components/schemas/{n}"}
def obj(props, required=None, desc=None, extra=True):
    o = {"type": "object", "properties": props}
    if required: o["required"] = required
    if desc: o["description"] = desc
    if not extra: o["additionalProperties"] = False
    return o
S = {"type": "string"}
I = {"type": "integer"}
N = {"type": "number"}
B = {"type": "boolean"}
def nul(t): 
    t = dict(t)
    if "type" in t: t["type"] = [t["type"], "null"]
    else: t = {"anyOf": [t, {"type": "null"}]}
    return t
def arr(t): return {"type": "array", "items": t}
ANY = {}

def jresp(schema, desc="OK"):
    return {"description": desc, "content": {"application/json": {"schema": schema}}}

ERR = {"$ref": "#/components/responses/Error"}
def errs(*codes):
    return {str(c): ERR for c in codes}
COMMON = (401, 429, 500)

def op(op_id, summary, tags, responses, desc=None, params=None, body=None, security=True):
    o = {"operationId": op_id, "summary": summary, "tags": tags, "responses": responses}
    if desc: o["description"] = desc
    if params: o["parameters"] = params
    if body: o["requestBody"] = body
    if not security: o["security"] = []
    return o

def qp(name, schema, desc, required=False):
    return {"name": name, "in": "query", "required": required, "schema": schema, "description": desc}
ID = {"name": "id", "in": "path", "required": True, "schema": S}
def jbody(schema, required=True, desc=None):
    b = {"required": required, "content": {"application/json": {"schema": schema}}}
    if desc: b["description"] = desc
    return b

schemas = {
 "Error": obj({"error": obj({
    "code": {"type": "string", "description": "Stable machine-readable code (see the table in docs/api/README.md).",
             "enum": ["invalid_input","not_applicable","not_found","resource_exhausted","timeout","cancelled","unsupported",
                      "backend_error","integrity_failed","permission_denied","rate_limited","not_ready","io_error","internal",
                      "license_confirmation_required"]},
    "message": S, "retryable": B,
    "type": {"type": "string", "description": "OpenAI-style error type (invalid_request_error, authentication_error, rate_limit_error, server_error, ...)."},
    "request_id": nul(S)}, ["code","message","retryable","type"])}, ["error"]),
 "Health": obj({"status": {"type":"string","enum":["ok"]}, "version": S, "uptime_secs": I}, ["status","version","uptime_secs"]),
 "Ready": obj({"ready": B, "status": {"type":"string","description":"`ready`, `not_ready` or `shutting_down`."},
    "capabilities": obj({"chat": {"type":"boolean","description":"chat/completion endpoints are mounted"}, "router": {"type":"boolean","description":"`model: auto` is served by the Nano Router; otherwise only pinned models"}, "local_inference": B, "embeddings": B, "auth_required": B}, ["chat","router","local_inference","embeddings","auth_required"]),
    "notes": arr(S)}, ["ready","status","capabilities","notes"]),
 "ErrorBody": obj({"code": S, "message": S, "retryable": B}, ["code","message","retryable"]),
 "Job": obj({"id": S, "kind": {"type":"string","description":"`benchmark_run`, `knowledge_ingest`, `model_add`, `model_load`."},
    "state": {"type":"string","enum":["queued","running","succeeded","failed","cancelled"]},
    "progress": nul({"type":"number","minimum":0,"maximum":1}), "message": nul(S),
    "created_at": I, "started_at": nul(I), "finished_at": nul(I), "cancel_requested": B,
    "result": {"description":"Kind-specific result (only when succeeded)."}, "error": nul(ref("ErrorBody"))},
    ["id","kind","state","created_at","cancel_requested"]),
 "JobList": obj({"jobs": arr(ref("Job"))}, ["jobs"]),
 "System": obj({"name": S, "version": S, "pid": I, "started_at": I, "uptime_secs": I,
    "platform": {"type":"object"}, "hardware_profile": {"type":"string","enum":["A","B","C","D"]},
    "resource_profile": S, "limits": {"type":"object"},
    "api": obj({"bind":S,"port":I,"auth_required":B,"max_body_kb":I,"rate_limit_per_minute":I,"max_concurrent_requests":I,"request_timeout_secs":I}),
    "data_dir": S, "process": nul({"type":"object","description":"Measured RSS/CPU of the daemon process (null when unavailable)."}),
    "models_loaded": arr(S), "inference_queue_depth": I, "engine_attached": B, "engine": nul({"type":"string","description":"`nano-engine` (router) or `pinned-model` (no routing)."}), "local_backend": nul(S),
    "runtime": nul(S), "runtime_note": nul(S), "jobs": obj({"queued":I,"running":I}),
    "requests_in_flight": I, "http_requests_total": I},
    ["name","version","pid","uptime_secs","hardware_profile","api","engine_attached"], "Daemon status for dashboards (Jafari Terminal)."),
 "Hardware": {"type":"object","description":"Same document as `jafari-nano hardware --json`: snapshot, os, cgroup, topology, notes + derived fields.",
    "properties": {"snapshot": {"type":"object"}, "os": {"type":"object"}, "usable_cores": N, "default_threads": I,
                   "effective_ram_bytes": nul(I), "hardware_profile": S}, "required": ["snapshot","usable_cores","hardware_profile"]},
 "ModelStatus": {"type":"object","description":"Registry record + lifecycle state (+ runtime info when loaded).",
    "properties": {"record": {"type":"object"}, "state": {"type":"object","description":"`{\"state\": \"ready\"|\"loaded\"|..., \"detail\": ...}`"},
                   "loaded": nul({"type":"object"})}, "required": ["record","state"]},
 "ModelList": obj({"models": arr(ref("ModelStatus"))}, ["models"]),
 "ModelDetail": {"allOf": [ref("ModelStatus"), obj({"compatibility": nul({"type":"object"}), "compatibility_error": nul(ref("ErrorBody"))})]},
 "AddModel": obj({"path": {"type":"string","description":"Server path of a GGUF file, a `.jng` set or a safetensors model directory (`config.json` + shards), inside `inference.models_dir` or `inference.allowed_dirs`."},
    "id": nul(S), "mode": {"type":"string","enum":["copy","hardlink","move","in_place"],"default":"in_place"},
    "sha256": nul(S), "display_name": nul(S), "tier": nul({"type":"string","enum":["small","standard","deep"]})}, ["path"], extra=False),
 "Removed": obj({"removed": S, "was_loaded": B}, ["removed","was_loaded"]),
 "LicenseError": obj({"error": obj({"code": {"type":"string","enum":["license_confirmation_required","permission_denied"]},
        "message": S, "retryable": B, "type": S, "request_id": nul(S)}, ["code","message","retryable","type"]),
    "license": {"type":"object","description":"nano-license `Combined`: operation, context, matrix_version, verdict (`allowed`, `allowed_with_conditions`, `requires_confirmation` with reasons/conditions, `forbidden` with reasons), per-input verdicts, conflicts."}},
    ["error","license"], desc="409 `license_confirmation_required`: repeat with `accept_license: true` after showing the reasons/conditions to the user. 403 `permission_denied`: the license forbids the operation."),
 "ModelFiles": obj({"model": S, "format": {"type":"string","enum":["gguf","safetensors","jng","model2vec","onnx","remote"]}, "path": nul(S),
    "install": S, "total_bytes": I, "files": arr(obj({"path": S, "size": I, "sha256": nul(S)}, ["path","size"]))},
    ["model","format","files"]),
 "ModelProvenance": obj({"model": S, "license": nul({"type":"object"}), "license_key": S,
    "identification": {"type":"object","description":"nano-license `Identified` (license, confidence, signals, text_sha256)."},
    "license_file": nul(S),
    "provenance": nul({"type":"object","description":"nano-license `Provenance`: source, repo, revision, files (path, sha256, size), license (id, name, spdx, sha256, original text), parents, operations."})},
    ["model","license_key","identification"]),
 "Rename": obj({"display_name": S}, ["display_name"], extra=False),
 "Clone": obj({"new_id": S, "display_name": nul(S)}, ["new_id"], extra=False),
 "Move": obj({"destination": {"type":"string","description":"Server directory inside the models directory or `inference.allowed_dirs`."}}, ["destination"], extra=False),
 "Export": obj({"destination": {"type":"string","description":"Server directory (allowed dirs); the model is written to `<destination>/<id>/`."},
    "format": {"type":"string","enum":["original","safetensors"],"default":"original","description":"`safetensors` decodes a `.jng` model."}}, ["destination"], extra=False),
 "HubSources": obj({"sources": arr(obj({"source": S, "token_configured": B}, ["source","token_configured"])), "note": nul(S)}, ["sources"]),
 "SearchPage": obj({"items": arr({"type":"object","description":"nano-hub `ModelSummary`: source, id, author, name, task, tags, formats, downloads, likes, updated, license, gate, private."}),
    "next_cursor": nul(S)}, ["items"]),
 "HubModel": obj({"details": {"type":"object","description":"nano-hub `ModelDetails` (files with sizes/sha256, gate, license, config, gguf facts). Download URLs are redacted."},
    "card": {"type":"object","description":"nano-hub `ModelCard`: architecture, context, capabilities, runnable_by, variants (format, precision, size, bits/weight), requirements."},
    "license": obj({"name": S, "identification": {"type":"object"}, "local_use": {"type":"object","description":"Verdict for local, personal use."}})},
    ["details","card","license"]),
 "PlanRequest": obj({"source": {"type":"string","enum":["huggingface","modelscope","github","url","local"]}, "id": {"type":"string","description":"Repository id (`owner/name`), URL or path."},
    "revision": nul(S), "variant": nul({"type":"string","description":"Variant id from the card (`gguf:Q4_K_M`, `safetensors:BF16`)."}),
    "components": nul(obj({"config": B, "generation_config": B, "tokenizer": B, "license": B, "readme": B, "projector": B})),
    "include": arr(S), "exclude": arr(S)}, ["source","id"], extra=False),
 "PlanResponse": obj({"plan": {"type":"object","description":"nano-hub `DownloadPlan`: files (path, size, sha256, kind), total_bytes, unknown_sizes, requires_auth, sha."},
    "license": obj({"name": S, "local_use": {"type":"object"}}), "destination": S, "free_bytes": nul(I), "enough_space": nul(B)},
    ["plan","license","destination"]),
 "EnqueueDownload": {"allOf": [ref("PlanRequest"), obj({"name": nul({"type":"string","description":"Registry id (default: repository name, lower-cased)."}),
    "display_name": nul(S), "destination": nul({"type":"string","description":"Server directory (allowed dirs); files go to `<destination>/<name>/`. Default `downloads.dir` or the models directory."}),
    "accept_license": {"type":"boolean","default":False,"description":"The user confirmed the license terms shown by a previous 409."},
    "commercial": {"type":"boolean","default":False}, "priority": {"type":"integer","default":0}})]},
 "Download": {"type":"object","description":"nano-download `JobRecord` (id, name, dest_dir, state: queued|running|paused|verifying|completed|failed|cancelled, error, files[], speed_bps, eta_secs; URLs redacted) plus `model_id`, `bytes_done`, `total_bytes` and `registration` (`registered` with model_id, or `failed` with error).",
    "properties": {"id": S, "name": S, "state": S, "model_id": nul(S), "bytes_done": I, "total_bytes": nul(I), "registration": nul({"type":"object"})},
    "required": ["id","name","state"]},
 "DownloadList": obj({"downloads": arr(ref("Download")), "settings": ref("DownloadSettings")}, ["downloads","settings"]),
 "DownloadSettings": obj({"max_concurrent_files": I, "max_files_per_download": I, "rate_limit_bps": nul(I)}),
 "LicenseRequest": obj({"models": arr(S), "operation": {"type":"string","enum":["local_use","commercial_use","modify_weights","quantize","merge","create_derivative","distill","redistribute","redistribute_derivative"]},
    "commercial": B, "will_distribute": B}, ["models","operation"], extra=False),
 "LicenseEvaluation": obj({"operation": S, "context": {"type":"object"}, "allowed": B, "needs_confirmation": B, "forbidden": B,
    "combined": {"type":"object","description":"nano-license `Combined` (combination check over all models)."},
    "models": arr(obj({"model": S, "license": S, "identification": {"type":"object"}, "license_key": S}))},
    ["operation","allowed","needs_confirmation","forbidden","combined","models"]),
 "Acceptances": obj({"acceptances": arr(obj({"license_hash": S, "operation": S, "context": {"type":"object"}, "accepted_at": I, "by": S}))}, ["acceptances"]),
 "Accepted": obj({"accepted": arr({"type":"object"})}, ["accepted"]),
 "HardwareReport": {"type":"object","description":"nano-resources `HardwareReport` (schema 1): cpu details, ISA, caches, NUMA, memory, GPUs/NPUs, storage volumes, optional memory bandwidth and disk read measurements, notes."},
 "Recommendation": obj({"model": S, "format": S, "requirements": {"type":"object"}, "recommendation": {"type":"object","description":"nano-resources `Recommendation`: fit, memory estimate, threads, context, expected speed, precision options."}, "notes": arr(S)},
    ["model","requirements","recommendation","notes"]),
 "GenomeInspect": obj({"model": S, "version": S, "set_uuid": S, "set_digest": S, "writer": S, "volumes": arr(S), "total_bytes": I, "tensor_count": I,
    "logical_params": I, "effective_bits_per_param": N, "codecs": arr({"type":"object"}), "sections": arr({"type":"object"}),
    "tensors": arr({"type":"object"}), "tensors_truncated": B}, ["model","version","tensor_count","codecs","sections"]),
 "GenomeConvert": obj({"model": {"type":"string","description":"Registered safetensors model."},
    "codec": {"type":"object","description":"`{\"policy\": \"raw-bf16\"}`, `{\"policy\": \"lossless\"}`, `{\"policy\": \"rtn\", \"bits\": 4, \"group\": 128, \"symmetric\": false, \"search\": 0}` or `{\"policy\": \"hadamard-rtn\", ...}` (matrices only; vectors stay raw)."},
    "name": {"type":"string","description":"Id and directory name of the new model."}, "display_name": nul(S), "destination": nul(S),
    "accept_license": B, "commercial": B}, ["model","codec","name"]),
 "FusionAnalyze": obj({"models": arr(S), "base": nul(S), "similarity": {"type":"boolean","default":True}}, ["models"], extra=False),
 "FusionReport": {"type":"object","description":"nano-fusion `CompatibilityReport`: models, architecture_equal, dims, tensors, tokenizers, lineage, compatible_methods, blockers, warnings, suggestions."},
 "FusionMerge": obj({"models": arr(S), "base": nul(S),
    "method": {"type":"object","description":"nano-fusion `MergeMethod`: `{\"method\": \"linear\", \"weights\": [0.5, 0.5]}`, `slerp` (t), `task_arithmetic` (lambdas), `ties`, `dare`, `passthrough` (slices)."},
    "seed": I, "name": S, "display_name": nul(S), "destination": nul(S), "accept_license": B, "commercial": B}, ["models","method","name"]),
 "Unloaded": obj({"unloaded": S}, ["unloaded"]),
 "Runtimes": obj({"runtime_dir": S, "active": nul(S), "runtimes": arr({"type":"object"})}, ["runtime_dir","runtimes"]),
 "RuntimeStatus": obj({"local_backend": nul(S), "runtime": nul({"type":"object"}), "note": nul(S),
    "stats": nul({"type":"object","description":"llama-server supervisor counters (spawns, crashes, restarts, cancel kills)."}),
    "loaded": arr({"type":"object"}), "inference_queue_depth": I, "max_parallel_inference": I, "queue_capacity": I},
    ["loaded","inference_queue_depth","max_parallel_inference","queue_capacity"]),
 "RouterDecisionStats": obj({"decisions": I, "by_route": {"type":"object","additionalProperties": I},
                   "by_class": {"type":"object","additionalProperties": I}, "by_stage": {"type":"object","additionalProperties": I},
                   "by_detector": {"type":"object","additionalProperties": I}, "escalations": I, "replans": I,
                   "latency": obj({"n": I, "p50_us": N, "p99_us": N, "max_us": N}), "history_len": I, "history_capacity": I,
                   "classifier_id": S, "classifier_bytes": I},
                  ["decisions","by_route","by_class","by_stage"], desc="Router decision statistics (nano-router `RouterStats`)."),
 "DecisionRecord": obj({"seq": I, "unix_ms": I, "request_id": S, "tenant": S, "language": S,
                   "preview": {"type":"string","description":"First 48 characters of the request text."},
                   "class": S, "route": {"type":"string","enum":["algorithmic","specialist","retrieval","neural","hybrid"]},
                   "confidence": N, "complexity": N, "decided_by": S, "latency_us": N},
                  ["seq","unix_ms","request_id","tenant","class","route","decided_by"], desc="One router decision (nano-router history)."),
 "RouterStats": obj({"router": ref("RouterDecisionStats"),
                   "recent": arr(ref("DecisionRecord"))}, ["router","recent"],
                  desc="Router statistics and the latest decisions, newest first. A non-admin key sees only its tenant's decisions."),
 "EngineStats": obj({
    "uptime_s": N, "hardware_profile": S, "requests": I, "succeeded": I, "errors": I,
    "errors_by_code": {"type":"object","additionalProperties": I, "description":"Errors by code (`cancelled`, `timeout`, ...)."},
    "by_route": {"type":"object","additionalProperties": I, "description":"Final route of successful responses (`cache` for cache hits)."},
    "cache_hits": {"type":"object","additionalProperties": I},
    "escalations": I, "replans": I, "degraded": I,
    "latency": obj({"n": I, "avg_ms": nul(N), "p50_ms": nul(N), "p95_ms": nul(N)}, desc="Window of the last 1024 successful requests."),
    "prompt_tokens": I, "completion_tokens": I, "decode_tokens_per_s_avg": nul(N),
    "cpu_ms_avg": nul({"type":"number","description":"Only requests that ran alone are measured."}), "cpu_measured_requests": I,
    "in_flight": I, "queue_depth": I, "queue_capacity": I, "max_parallel_inference": I,
    "cache": nul({"type":"object","description":"Per-layer hits/misses/entries (nano-memory `CacheStats`)."}),
    "loaded_models": arr({"type":"object"}), "router": ref("RouterDecisionStats"),
  }, ["requests","succeeded","errors","errors_by_code","by_route","escalations","replans","latency","in_flight","queue_depth","router"],
  desc="Engine counters since start (nano-engine `EngineStats`)."),
 "KeyInfo": obj({"id": S, "prefix": {"type":"string","description":"Non-secret start of the key: `jnk_<id>_`."}, "name": S, "tenant": S,
                 "admin": B, "created_at": I, "revoked_at": nul(I),
                 "last_used_at": nul({"type":"integer","description":"Last authentication seen by this daemon (in memory, unix s)."})},
                ["id","prefix","name","tenant","admin","created_at"], desc="An API key without its secret."),
 "KeyList": obj({"require_auth": B, "keys": arr(ref("KeyInfo"))}, ["require_auth","keys"]),
 "CreateKey": obj({"name": {"type":"string","description":"1-64 letters, digits, spaces or `_-.`."}, "tenant": nul(S), "admin": {"type":"boolean","default":False}},
                  ["name"], extra=False),
 "CreatedKey": obj({"key": {"type":"string","description":"The secret key, shown only in this response."}, "info": ref("KeyInfo")}, ["key","info"]),
 "Logs": obj({"file": S, "file_bytes": I, "lines": arr(S), "redaction": S}, ["file","lines","redaction"]),
 "ConfigView": obj({"file": nul(S), "config": {"type":"object","description":"Effective configuration (config.toml schema)."},
                    "sources": {"type":"object","additionalProperties": obj({"kind": {"type":"string","enum":["default","file","env","cli"]}, "detail": {}}),
                                "description":"Dotted key → where its value came from."},
                    "redaction": S}, ["config","sources","redaction"]),
 "Recommendations": {"type":"object","description":"nano-optimize `Report`: machine, hardware profile, limits, workload, model, `recommendations[]` (id, param, config_key, current, proposed, expected, evidence, confidence, risk, status, rationale, warnings), notes, energy."},
 "Sessions": obj({"tenant": S, "sessions": arr(obj({"session": S, "created_ms": I, "last_active_ms": I, "messages": I, "tokens": I, "has_summary": B}))}, ["tenant","sessions"]),
 "SessionDetail": obj({"info": {"type":"object"}, "summary": nul({"type":"object"}),
                       "messages": arr(obj({"seq": I, "role": S, "content": S, "tokens": I, "created_ms": I}))}, ["info","messages"]),
 "Facts": obj({"tenant": S, "facts": arr(obj({"id": I, "text": S, "importance": N, "access_count": I, "created_ms": I,
                                               "last_access_ms": I, "source_session": nul(S), "score": N}))}, ["tenant","facts"]),
 "ClearReport": obj({"sessions": I, "messages": I, "facts": I, "knowledge_refs": I}, ["sessions","messages","facts","knowledge_refs"]),
 "Collections": obj({"tenant": S, "collections": arr(obj({"name": S, "documents": I}, ["name","documents"]))}, ["tenant","collections"]),
 "DocumentInfo": {"type":"object","description":"nano-knowledge `DocumentInfo` (id, tenant, collection, source, doc_type, content_hash, sizes, chunks, timestamps)."},
 "BenchSummary": obj({"file": S, "suite": S, "name": S, "created_utc": S, "status": S, "noisy": B, "metrics": arr(S),
    "model": nul(S), "error": nul(S), "result": {"type":"object","description":"Full schema-v1 result (only with `full=true`)."}},
    ["file","suite","name","created_utc","status","noisy","metrics"]),
 "BenchList": obj({"results_dir": S, "results": arr(ref("BenchSummary")), "skipped": arr(S)}, ["results_dir","results","skipped"]),
 "BenchRun": obj({"suite": {"type":"string","enum":["micro"],"default":"micro","description":"Only `micro` runs in the daemon; other suites start their own llama-server and are CLI-only (`unsupported`)."},
    "filter": nul(S), "rounds": nul(I), "iters": nul(I), "warmup_ms": nul(I), "label": nul(S)}, extra=False),
 "KnowledgeOverview": obj({"tenant": S, "stats": {"type":"object"}, "documents": arr({"type":"object"}), "total_documents": I},
    ["tenant","stats","documents","total_documents"]),
 "SearchResults": {"type":"object","description":"Ranked chunks with scores and citations (nano-knowledge `SearchResults`)."},
 "AddDocument": obj({"collection": nul(S), "source": nul({"type":"string","description":"File name/title; path components are stripped."}),
    "content": nul({"type":"string","description":"UTF-8 text (txt, md, html)."}),
    "content_base64": nul({"type":"string","description":"Any supported format (docx, pdf, ...)."}),
    "path": nul({"type":"string","description":"File or directory on the daemon host inside `knowledge.ingest_roots`."}),
    "replace": nul(B)}, extra=False, desc="Exactly one of `content`, `content_base64`, `path`."),
 "CacheStats": {"type":"object","description":"`engine` = these are the engine's caches; plus per-layer hits/misses/entries.",
    "properties": {"engine": B, "layers": arr({"type":"object"})}, "required": ["engine","layers"]},
 "MemoryStats": {"type":"object","description":"Session memory counters (nano-memory `MemoryStats`)."},
 "Cancelled": obj({"id": S, "cancelled": B}, ["id","cancelled"]),
 "NanoExt": obj({"mode": {"type":"string","enum":["fast","standard","deep"]}, "collections": arr(S), "session_id": S, "use_memory": B,
    "force_route": {"type":"string","enum":["cache","algorithmic","specialist","retrieval","neural","hybrid"]},
    "allow_neural": B, "max_latency_ms": I}, extra=False, desc="Jafari Nano extension: router controls."),
 "ChatMessage": obj({"role": {"type":"string","enum":["system","developer","user","assistant"]},
    "content": {"anyOf": [S, arr(obj({"type": {"type":"string","enum":["text"]}, "text": S}, ["type","text"])), {"type":"null"}]}}, ["role"]),
 "ChatCompletionRequest": obj({"model": {"type":"string","default":"auto","description":"`auto` = the router decides; a registered model id pins it."},
    "messages": arr(ref("ChatMessage")), "stream": B, "stream_options": obj({"include_usage": B}),
    "max_tokens": nul(I), "max_completion_tokens": nul(I), "n": {"type":"integer","enum":[1]},
    "temperature": {"type":"number","description":"Accepted, not applied (reported in X-Nano-Ignored-Params)."},
    "top_p": N, "stop": ANY, "seed": I, "presence_penalty": N, "frequency_penalty": N, "logit_bias": {"type":"object"}, "user": S,
    "nano": ref("NanoExt")}, ["messages"]),
 "Usage": obj({"prompt_tokens": I, "completion_tokens": I, "total_tokens": I}, ["prompt_tokens","completion_tokens","total_tokens"]),
 "NanoResult": obj({"request_id": S, "provenance": {"type":"object","description":"route, executor, model, cache_layer, decision, escalations, degraded."},
    "stats": {"type":"object","description":"Measured: total_ms, ttft_ms, queue_ms, cpu_ms, tokens, decode_tokens_per_s."},
    "citations": arr({"type":"object"}), "output_type": {"type":"string","enum":["text","json","chunks"]}, "ignored_params": arr(S),
    "final_output": {"type":"string","description":"Streaming only: the final answer when an escalation replaced a streamed draft."}}),
 "ChatCompletion": obj({"id": S, "object": {"type":"string","enum":["chat.completion"]}, "created": I, "model": S, "system_fingerprint": {"type":"null"},
    "choices": arr(obj({"index": I, "message": obj({"role": S, "content": S}, ["role","content"]), "logprobs": {"type":"null"},
                        "finish_reason": {"type":"string","enum":["stop","length"]}}, ["index","message","finish_reason"])),
    "usage": ref("Usage"), "nano": ref("NanoResult")}, ["id","object","created","model","choices"]),
 "ChatCompletionChunk": obj({"id": S, "object": {"type":"string","enum":["chat.completion.chunk"]}, "created": I, "model": S,
    "choices": arr(obj({"index": I, "delta": obj({"role": S, "content": S}), "logprobs": {"type":"null"},
                        "finish_reason": nul({"type":"string","enum":["stop","length"]})}, ["index","delta"])),
    "usage": ref("Usage"), "nano": ref("NanoResult")}, ["id","object","created","model","choices"],
    "One `data:` event. The stream ends with `data: [DONE]`; a failure after the start is `data: {\"error\": {...}}` then `[DONE]`."),
 "CompletionRequest": obj({"model": {"type":"string","default":"auto"}, "prompt": {"anyOf": [S, {"type":"array","items":S,"maxItems":1}]},
    "stream": B, "stream_options": obj({"include_usage": B}), "max_tokens": nul(I), "n": {"type":"integer","enum":[1]},
    "temperature": N, "top_p": N, "stop": ANY, "seed": I, "user": S, "nano": ref("NanoExt")}, ["prompt"]),
 "Completion": obj({"id": S, "object": {"type":"string","enum":["text_completion"]}, "created": I, "model": S,
    "choices": arr(obj({"index": I, "text": S, "logprobs": {"type":"null"}, "finish_reason": nul(S)}, ["index","text"])),
    "usage": ref("Usage"), "nano": ref("NanoResult")}, ["id","object","created","model","choices"], "Also the shape of each streamed `data:` event."),
 "EmbeddingsRequest": obj({"model": {"type":"string","description":"`static` or the embedder id from /v1/models."},
    "input": {"anyOf": [S, arr(S)], "description":"Up to 2048 strings."},
    "encoding_format": {"type":"string","enum":["float","base64"],"default":"float"},
    "dimensions": {"type":"integer","description":"Must equal the embedder dimension (no truncation)."}, "user": S}, ["model","input"]),
 "EmbeddingsResponse": obj({"object": {"type":"string","enum":["list"]},
    "data": arr(obj({"object": {"type":"string","enum":["embedding"]}, "index": I, "embedding": {"anyOf": [arr(N), S]}}, ["object","index","embedding"])),
    "model": S, "usage": obj({"prompt_tokens": I, "total_tokens": I}, ["prompt_tokens","total_tokens"])}, ["object","data","model","usage"]),
 "OpenAiModelList": obj({"object": {"type":"string","enum":["list"]},
    "data": arr(obj({"id": S, "object": {"type":"string","enum":["model"]}, "created": I, "owned_by": S,
                     "nano": {"type":"object","description":"kind (router|llm|embedder), state, tier, dimension."}}, ["id","object","created","owned_by"]))},
    ["object","data"]),
}

ok = lambda s, d="OK": {"200": jresp(s, d)}
acc = lambda: {"202": jresp(ref("Job"), "Accepted: a job was created; poll `/api/v1/jobs/{id}`.")}
def R(d, *codes): 
    out = dict(d)
    out.update(errs(*codes))
    return out

sse_content = {"text/event-stream": {"schema": {"type":"string","description":"`data: <ChatCompletionChunk|Completion JSON>` events, then `data: [DONE]`."}}}

ADMIN = 'Admin only: an admin API key, or unauthenticated loopback access when `api.require_auth = false` (403 otherwise).'
NAME = {'name': 'name', 'in': 'path', 'required': True, 'schema': {'type': 'string'}}
FID_INT = {"name": "id", "in": "path", "required": True, "schema": {"type": "integer"}}
paths = {
 "/health": {"get": op("health","Liveness",["service"], ok(ref("Health")), "Never needs auth; not rate limited.", security=False)},
 "/ready": {"get": op("ready","Readiness",["service"], {"200": jresp(ref("Ready")), "503": jresp(ref("Ready"), "Not ready (shutting down or registry unreadable).")},
                      "Never needs auth. 503 while shutting down.", security=False)},
 "/metrics": {"get": op("metrics","Prometheus metrics",["service"], R({"200": {"description":"Prometheus text exposition 0.0.4.",
        "content": {"text/plain": {"schema": S}}}}, 401, 500), "Needs auth when auth is on; not rate limited.")},
 "/openapi.json": {"get": op("openapi","This document",["service"], R(ok({"type":"object"}), *COMMON))},
 "/v1/models": {"get": op("openaiModels","List models (OpenAI format)",["openai"], R(ok(ref("OpenAiModelList")), *COMMON),
        "Registered LLMs, `auto` (the router, only when an engine is attached) and the static embedder if installed.")},
 "/v1/chat/completions": {"post": op("chatCompletions","Chat completion (router-driven)",["openai"],
        R({"200": {"description":"JSON (`stream: false`) or SSE (`stream: true`). Header `X-Nano-Ignored-Params` lists accepted-but-not-applied parameters.",
               "content": {"application/json": {"schema": ref("ChatCompletion")}, **sse_content}}}, 400, 401, 404, 413, 415, 429, 499, 500, 501, 502, 503, 504),
        "Mounted only when an engine is attached. `jafari-nano serve` attaches the Nano engine (router + Adaptive Compute): `auto` is routed (ALGORITHMIC / RETRIEVAL / NEURAL / HYBRID), the decision is in `nano.provenance.decision`. In the fallback without the router (`/ready` → `capabilities.router = false`) only pinned models are served and `model: auto` is `unsupported`. Cancel: close the connection, or `POST /api/v1/requests/{X-Request-Id}/cancel`.",
        params=[{"name":"x-request-id","in":"header","required":False,"schema":S,"description":"Client-chosen id (≤64 chars [A-Za-z0-9._-]) used for cancellation."}],
        body=jbody(ref("ChatCompletionRequest")))},
 "/v1/completions": {"post": op("completions","Text completion (one prompt = one task)",["openai"],
        R({"200": {"description":"JSON or SSE.", "content": {"application/json": {"schema": ref("Completion")}, **sse_content}}},
          400, 401, 404, 413, 415, 429, 499, 500, 501, 502, 503, 504),
        "Mounted only when an engine is attached. `echo`, `suffix`, `logprobs`, `best_of`>1 and batched prompts are `unsupported`.",
        params=[{"name":"x-request-id","in":"header","required":False,"schema":S}], body=jbody(ref("CompletionRequest")))},
 "/v1/embeddings": {"post": op("embeddings","Embeddings (static embedder)",["openai"], R(ok(ref("EmbeddingsResponse")), 400, 401, 404, 413, 415, 429, 500, 501),
        "Uses the installed static embedder (no neural model). `not_found` when none is installed.", body=jbody(ref("EmbeddingsRequest")))},
 "/api/v1/system": {"get": op("system","Daemon status",["system"], R(ok(ref("System")), *COMMON))},
 "/api/v1/hardware": {"get": op("hardware","Hardware report",["system"], R(ok(ref("Hardware")), *COMMON))},
 "/api/v1/models": {
    "get": op("listModels","List registered models",["models"], R(ok(ref("ModelList")), *COMMON)),
    "post": op("addModel","Register a local model (job)",["models"], R(acc(), 400, 401, 403, 404, 415, 429, 503),
        "GGUF, `.jng` or a safetensors directory (format detected); only paths inside `inference.models_dir` or `inference.allowed_dirs` (the CLI imports other paths itself). Safetensors and `.jng` models of the architectures the Jafari runtime runs (dense Llama / Qwen2 / Qwen3 with `tokenizer.json`) load and chat on the in-process `jafari-runtime` backend; others are stored, inspected, merged and converted, and their compatibility report names the reason.", body=jbody(ref("AddModel")))},
 "/api/v1/models/{id}": {
    "get": op("getModel","Model detail + compatibility",["models"], R(ok(ref("ModelDetail")), 401, 404, 429, 500), params=[ID]),
    "delete": op("removeModel","Unregister a model",["models"], R(ok(ref("Removed")), 401, 404, 429, 500), "Unloads it first if loaded.",
        params=[ID, qp("delete_file", B, "Also delete the weights if the registry owns them.")])},
 "/api/v1/models/{id}/load": {"post": op("loadModel","Load a model (job)",["models"], R(acc(), 401, 404, 429, 503), params=[ID])},
 "/api/v1/models/{id}/unload": {"post": op("unloadModel","Unload a model",["models"], R(ok(ref("Unloaded")), 401, 404, 429, 500), params=[ID])},
 "/api/v1/runtimes": {"get": op("runtimes","Installed llama.cpp runtimes",["runtimes"], R(ok(ref("Runtimes")), *COMMON))},
 "/api/v1/runtimes/status": {"get": op("runtimeStatus","Runtime supervisor status",["runtimes"], R(ok(ref("RuntimeStatus")), *COMMON))},
 "/api/v1/router/stats": {"get": op("routerStats","Router statistics and recent decisions",["engine"], R(ok(ref("RouterStats")), 400, 401, 429, 500, 501),
        "Mounted only when an engine is attached; `unsupported` (501) for the pinned-model fallback without the router.",
        params=[qp("recent", {"type":"integer","default":50,"minimum":0,"maximum":1000}, "Latest decisions to include.")])},
 "/api/v1/stats": {"get": op("engineStats","Engine statistics",["engine"], R(ok(ref("EngineStats")), 401, 429, 500, 501),
        "Requests, errors by code, routes, latency window, tokens/s, queue, cache hit rates, loaded models. `unsupported` (501) for the pinned-model fallback.")},
 "/api/v1/benchmark": {"get": op("listBenchmarks","Benchmark results",["benchmark"], R(ok(ref("BenchList")), 400, 401, 429, 500),
        params=[qp("limit", {"type":"integer","default":50,"minimum":1,"maximum":1000}, "Newest first."), qp("full", B, "Include full schema-v1 documents.")])},
 "/api/v1/benchmark/run": {"post": op("runBenchmark","Run a benchmark (job)",["benchmark"], R(acc(), 400, 401, 415, 429, 501, 503), body=jbody(ref("BenchRun")))},
 "/api/v1/knowledge": {"get": op("knowledge","Knowledge base overview",["knowledge"], R(ok(ref("KnowledgeOverview")), 400, 401, 429, 500),
        params=[qp("collection", S, "Filter by collection."), qp("limit", {"type":"integer","default":200}, "Max documents listed.")])},
 "/api/v1/knowledge/search": {"get": op("searchKnowledge","Search the knowledge base",["knowledge"], R(ok(ref("SearchResults")), 400, 401, 429, 500),
        params=[qp("q", S, "Query (≤ 4096 bytes).", True), qp("k", {"type":"integer","default":5,"minimum":1,"maximum":50}, "Results."),
                qp("collection", S, "Restrict to a collection."), qp("mode", {"type":"string","enum":["bm25","dense","hybrid"]}, "Default hybrid.")])},
 "/api/v1/knowledge/documents": {"post": op("addDocuments","Add documents (job)",["knowledge"], R(acc(), 400, 401, 403, 413, 429, 503),
        "JSON (`AddDocument`) or a raw file body with `?source=name.ext`.",
        params=[qp("source", S, "Raw upload: file name (extension selects the parser)."), qp("collection", S, "Raw upload: collection."),
                qp("replace", B, "Raw upload: replace a document with the same source.")],
        body={"required": True, "content": {"application/json": {"schema": ref("AddDocument")},
                                            "application/octet-stream": {"schema": {"type":"string","format":"binary"}}}})},
 "/api/v1/cache/stats": {"get": op("cacheStats","Cache statistics",["memory"], R(ok(ref("CacheStats")), *COMMON))},
 "/api/v1/memory/stats": {"get": op("memoryStats","Session memory statistics",["memory"], R(ok(ref("MemoryStats")), *COMMON))},
 "/api/v1/jobs": {"get": op("listJobs","List jobs",["jobs"], R(ok(ref("JobList")), 400, 401, 429, 500),
        params=[qp("state", {"type":"string","enum":["queued","running","succeeded","failed","cancelled"]}, "Filter."),
                qp("limit", {"type":"integer","default":50,"minimum":1,"maximum":1000}, "Newest first.")])},
 "/api/v1/jobs/{id}": {"get": op("getJob","Job status",["jobs"], R(ok(ref("Job")), 401, 404, 429), params=[ID])},
 "/api/v1/jobs/{id}/cancel": {"post": op("cancelJob","Cancel a job",["jobs"], R(ok(ref("Job")), 401, 404, 429), params=[ID])},
 "/api/v1/requests/{id}/cancel": {"post": op("cancelRequest","Cancel a running completion",["jobs"], R(ok(ref("Cancelled")), 401, 404, 429),
        "`id` is the request's `X-Request-Id`.", params=[ID])},
 "/api/v1/knowledge/documents/{id}": {"delete": op("deleteDocument","Delete a document",["knowledge"], R(ok(ref("DocumentInfo")), 401, 404, 429, 500),
        "Removes the document with its chunks and vectors (caller's tenant). Returns what was deleted.", params=[ID])},
 "/api/v1/knowledge/collections": {"get": op("listCollections","Collections of the caller's tenant",["knowledge"], R(ok(ref("Collections")), *COMMON))},
 "/api/v1/knowledge/collections/{name}": {"delete": op("deleteCollection","Delete a collection",["knowledge"],
        R(ok(obj({"collection": S, "deleted_documents": I}, ["collection","deleted_documents"])), 401, 404, 429, 500),
        "Every document of the caller's tenant in it; 404 when it has none.", params=[NAME])},
 "/api/v1/memory/sessions": {"get": op("listSessions","Memory sessions of the caller's tenant",["memory"], R(ok(ref("Sessions")), *COMMON))},
 "/api/v1/memory/sessions/{id}": {
    "get": op("getSession","Session messages and summary",["memory"], R(ok(ref("SessionDetail")), 400, 401, 404, 429, 500), params=[ID]),
    "delete": op("deleteSession","Delete a session",["memory"], R(ok(ref("ClearReport")), 400, 401, 404, 429, 500), params=[ID])},
 "/api/v1/memory/facts": {"get": op("listFacts","Remembered facts of the caller's tenant",["memory"], R(ok(ref("Facts")), *COMMON))},
 "/api/v1/memory/facts/{id}": {"delete": op("deleteFact","Forget a fact",["memory"],
        R(ok(obj({"id": I, "deleted": B}, ["id","deleted"])), 400, 401, 404, 429, 500), params=[FID_INT])},
 "/api/v1/memory/clear": {"post": op("clearMemory","Delete all memory of the caller's tenant",["memory"], R(ok(ref("ClearReport")), *COMMON),
        "Sessions, messages, facts and knowledge references. No request body.")},
 "/api/v1/keys": {
    "get": op("listKeys","API keys",["admin"], R(ok(ref("KeyList")), 401, 403, 429, 500), ADMIN + " Never returns secrets or hashes."),
    "post": op("createKey","Create an API key",["admin"], R({"201": jresp(ref("CreatedKey"), "Created; `key` is shown only here.")}, 400, 401, 403, 415, 429, 500),
               ADMIN, body=jbody(ref("CreateKey")))},
 "/api/v1/keys/{id}": {"delete": op("revokeKey","Revoke an API key",["admin"], R(ok(ref("KeyInfo")), 401, 403, 404, 429, 500),
        ADMIN + " Revoked keys stay listed (audit) and never authenticate again.", params=[ID])},
 "/api/v1/logs": {"get": op("logs","Daemon log tail",["admin"], R(ok(ref("Logs")), 400, 401, 403, 429, 500, 501),
        ADMIN + " Redacted. `unsupported` (501) when file logging is off (`logging.to_file = false`).",
        params=[qp("tail", {"type":"integer","default":200,"minimum":1,"maximum":5000}, "Lines from the end.")])},
 "/api/v1/config": {"get": op("config","Effective configuration",["admin"], R(ok(ref("ConfigView")), 401, 403, 429, 500),
        ADMIN + " With the source of every value; secrets and home paths redacted. Read-only.")},
 "/api/v1/optimize/recommendations": {"get": op("optimizeRecommendations","Optimization recommendations",["admin"],
        R(ok(ref("Recommendations")), 400, 401, 403, 404, 429, 500),
        ADMIN + " nano-optimize `recommend` for this machine (read-only; `jafari-nano optimize apply` applies). Hashes the model file for the autotune lookup: the first call for a large model takes seconds.",
        params=[qp("model", S, "GGUF file name in the models dir (default `inference.default_model`)."),
                qp("workload", {"type":"string","enum":["short","mixed","long"],"default":"mixed"}, "Prompt-length profile.")])},
 "/api/v1/models/{id}/files": {"get": op("modelFiles","Files of a model",["library"], R(ok(ref("ModelFiles")), 401, 404, 429, 500),
        "Current sizes and the SHA-256 recorded at import.", params=[ID])},
 "/api/v1/models/{id}/provenance": {"get": op("modelProvenance","Provenance and license of a model",["library"], R(ok(ref("ModelProvenance")), 401, 404, 429, 500),
        "Origin, files, original license text, parents and operations.", params=[ID])},
 "/api/v1/models/{id}/rename": {"post": op("renameModel","Change the display name",["library"], R(ok({"type":"object"}), 400, 401, 403, 404, 429),
        ADMIN, params=[ID], body=jbody(ref("Rename")))},
 "/api/v1/models/{id}/clone": {"post": op("cloneModel","Copy a model to a new id (job)",["library"], R(acc(), 400, 401, 403, 404, 429, 503),
        ADMIN + " The copy is hashed and must equal the original.", params=[ID], body=jbody(ref("Clone")))},
 "/api/v1/models/{id}/move": {"post": op("moveModel","Move the files to another directory or drive (job)",["library"], R(acc(), 400, 401, 403, 404, 429, 503),
        ADMIN + " One rename on the same filesystem; otherwise copy + verify + delete. The registry is updated after the copy is complete.", params=[ID], body=jbody(ref("Move")))},
 "/api/v1/models/{id}/export": {"post": op("exportModel","Copy a model out (job)",["library"], R(acc(), 400, 401, 403, 404, 429, 503),
        ADMIN + " Never overwrites; `.jng` can be decoded to safetensors.", params=[ID], body=jbody(ref("Export")))},
 "/api/v1/hub/sources": {"get": op("hubSources","Catalog sources",["hub"], R(ok(ref("HubSources")), *COMMON), "Tokens are never returned, only whether one is configured.")},
 "/api/v1/hub/search": {"get": op("hubSearch","Search a catalog",["hub"], R(ok(ref("SearchPage")), 400, 401, 404, 429, 502, 503),
        params=[qp("source", {"type":"string","default":"huggingface"}, "huggingface, modelscope, github, url, local."), qp("q", S, "Free text."),
                qp("author", S, "Owner."), qp("task", S, "e.g. text-generation."), qp("format", {"type":"string","enum":["gguf","safetensors","other"]}, "Weights format."),
                qp("sort", {"type":"string","enum":["downloads","likes","updated"]}, "Descending."), qp("limit", {"type":"integer","default":20,"maximum":100}, "Page size."),
                qp("cursor", S, "From `next_cursor`.")])},
 "/api/v1/hub/models/{source}/{id}": {"get": op("hubModel","Model card, files and variants",["hub"], R(ok(ref("HubModel")), 400, 401, 403, 404, 429, 502),
        "`id` is URL-encoded (`owner%2Fname`).",
        params=[{"name":"source","in":"path","required":True,"schema":S}, ID, qp("revision", S, "Branch, tag or commit.")])},
 "/api/v1/hub/plan": {"post": op("hubPlan","Files and total size of a variant",["hub"], R(ok(ref("PlanResponse")), 400, 401, 404, 415, 429, 502),
        "Also the local-use license verdict and free space of the default destination.", body=jbody(ref("PlanRequest")))},
 "/api/v1/downloads": {
    "get": op("listDownloads","Downloads",["downloads"], R(ok(ref("DownloadList")), *COMMON)),
    "post": op("enqueueDownload","Download a model (plan → queue → auto-register)",["downloads"],
        R({"202": jresp(ref("Download"), "Queued."), "409": jresp(ref("LicenseError"), "The license needs the user's confirmation."),
           "403": jresp(ref("LicenseError"), "Forbidden by the license, or not an admin.")}, 400, 401, 404, 415, 429, 501, 502, 503),
        ADMIN + " License check (local use) and free-space check before anything is written. When all files are verified the model is registered (format detected), with its LICENSE text and provenance.",
        body=jbody(ref("EnqueueDownload")))},
 "/api/v1/downloads/events": {"get": op("downloadEvents","Download events (SSE)",["downloads"],
        R({"200": {"description":"`data: {\"type\": \"state\"|\"file_state\"|\"progress\"|\"removed\"|\"lagged\", ...}` events.",
               "content": {"text/event-stream": {"schema": S}}}}, *COMMON))},
 "/api/v1/downloads/settings": {
    "get": op("downloadSettings","Download throughput and concurrency",["downloads"], R(ok(ref("DownloadSettings")), *COMMON)),
    "post": op("setDownloadSettings","Change download throughput and concurrency",["downloads"], R(ok(ref("DownloadSettings")), 400, 401, 403, 415, 429),
        ADMIN + " For this daemon run; `rate_limit_bps: 0` = unlimited.", body=jbody(ref("DownloadSettings")))},
 "/api/v1/downloads/{id}": {
    "get": op("getDownload","Download status",["downloads"], R(ok(ref("Download")), 401, 404, 429), params=[ID]),
    "delete": op("removeDownload","Cancel and forget a download",["downloads"], R(ok(obj({"removed": S, "was": S})), 400, 401, 403, 404, 429),
        ADMIN + " Temporary files are deleted; completed files stay.", params=[ID])},
 "/api/v1/downloads/{id}/pause": {"post": op("pauseDownload","Pause a download",["downloads"], R(ok(ref("Download")), 400, 401, 403, 404, 429), ADMIN, params=[ID])},
 "/api/v1/downloads/{id}/resume": {"post": op("resumeDownload","Resume a download",["downloads"], R(ok(ref("Download")), 400, 401, 403, 404, 429), ADMIN, params=[ID])},
 "/api/v1/license/evaluate": {"post": op("evaluateLicense","License verdict for an operation over one or more models",["license"],
        R(ok(ref("LicenseEvaluation")), 400, 401, 404, 415, 429), "Combination check; stored decisions are applied. Read-only.", body=jbody(ref("LicenseRequest")))},
 "/api/v1/license/accept": {"post": op("acceptLicense","Record the user's confirmation",["license"], R(ok(ref("Accepted")), 400, 401, 403, 404, 415, 429),
        ADMIN + " Per model license (text hash, or the weights hash for an unknown license). `local_use` also allows loading.", body=jbody(ref("LicenseRequest")))},
 "/api/v1/license/acceptances": {"get": op("licenseAcceptances","Stored license decisions",["license"], R(ok(ref("Acceptances")), *COMMON))},
 "/api/v1/hardware/report": {"get": op("hardwareReport","Detailed hardware report",["system"], R(ok(ref("HardwareReport")), 400, 401, 403, 429),
        "Measurements run only when asked and need an admin key.",
        params=[qp("bandwidth", B, "Measure memory bandwidth (~1 s)."), qp("disk", S, "Measure sequential read in this server directory (allowed dirs; writes a 256 MiB file).")])},
 "/api/v1/hardware/recommend": {"get": op("hardwareRecommend","Can this machine run a model, and how",["system"], R(ok(ref("Recommendation")), 400, 401, 404, 429),
        params=[qp("model", S, "Registered model id.", True), qp("context", I, "Context tokens (default: the model's).")])},
 "/api/v1/genome/inspect/{model}": {"get": op("genomeInspect","Inspect a .jng model",["genome"], R(ok(ref("GenomeInspect")), 400, 401, 404, 422, 429),
        params=[{"name":"model","in":"path","required":True,"schema":S}])},
 "/api/v1/genome/verify/{model}": {"post": op("genomeVerify","Verify a model's integrity (job)",["genome"], R(acc(), 401, 404, 429, 503),
        "`.jng`: every blob checksum and the set digest; other formats: the registered SHA-256. The job result has `ok`.",
        params=[{"name":"model","in":"path","required":True,"schema":S}])},
 "/api/v1/genome/convert": {"post": op("genomeConvert","Convert safetensors to .jng (job)",["genome"],
        R({"202": jresp(ref("Job"), "Accepted."), "409": jresp(ref("LicenseError"), "The license needs the user's confirmation."),
           "403": jresp(ref("LicenseError"), "Forbidden by the license, or not an admin.")}, 400, 401, 404, 415, 429, 503),
        ADMIN + " One codec policy for the whole model (not the optimization pipeline). License: `quantize` for lossy policies, `local_use` for lossless. The output is registered as a new model with provenance.",
        body=jbody(ref("GenomeConvert")))},
 "/api/v1/fusion/analyze": {"post": op("fusionAnalyze","Merge compatibility of models",["fusion"], R(ok(ref("FusionReport")), 400, 401, 404, 415, 422, 429),
        body=jbody(ref("FusionAnalyze")))},
 "/api/v1/fusion/merge": {"post": op("fusionMerge","Merge models (job)",["fusion"],
        R({"202": jresp(ref("Job"), "Accepted."), "409": jresp(ref("LicenseError"), "The license needs the user's confirmation."),
           "403": jresp(ref("LicenseError"), "Forbidden by the license, or not an admin.")}, 400, 401, 404, 415, 429, 503),
        ADMIN + " License combination check (`merge`, `create_derivative`) first. The output (with NOTICE) is registered as a new model with the inputs as provenance parents. Cancellation takes effect after the merge pass (the output is then deleted).",
        body=jbody(ref("FusionMerge")))},
}

doc = {
 "openapi": "3.1.0",
 "info": {"title": "Jafari Nano API", "version": "1.0.0",
          "description": "Local AI engine API (Phase 11 + platform wave B: hub, downloads, library, license, genome, fusion; web UI at `/` when `api.web_ui = true`). Binds 127.0.0.1:8690 by default. Errors: `{\"error\": {code, message, retryable, type, request_id}}`. Every response carries `X-Request-Id`. See docs/api/README.md."},
 "servers": [{"url": "http://127.0.0.1:8690"}],
 "security": [{"bearer": []}],
 "tags": [{"name": t} for t in ["service","openai","system","models","library","hub","downloads","license","genome","fusion","runtimes","engine","benchmark","knowledge","memory","jobs","admin"]],
 "paths": paths,
 "components": {
   "securitySchemes": {"bearer": {"type": "http", "scheme": "bearer", "description": "API key `jnk_...` (only when `api.require_auth = true`)."}},
   "responses": {"Error": {"description": "Structured error.", "headers": {
        "Retry-After": {"schema": I, "description": "Seconds (429, 503)."}, "X-Request-Id": {"schema": S}},
        "content": {"application/json": {"schema": ref("Error")}}}},
   "schemas": schemas}
}

# sanity: every $ref resolves
def walk(x):
    if isinstance(x, dict):
        for k, v in x.items():
            if k == "$ref":
                parts = v.lstrip("#/").split("/")
                cur = doc
                for p in parts: cur = cur[p]
            else: walk(v)
    elif isinstance(x, list):
        for v in x: walk(v)
walk(doc)
json.dump(doc, open(sys.argv[1], "w"), indent=2, ensure_ascii=False)
open(sys.argv[1], "a").write("\n")
print(len(paths), "paths", sum(len(v) for v in paths.values()), "operations")
