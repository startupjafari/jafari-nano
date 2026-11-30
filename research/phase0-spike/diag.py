#!/usr/bin/env python3
"""Phase 0 follow-up diagnostics for findings of the main run (each answers one question):

  repack   — does online weight repacking keep a second copy of weights in anon memory,
             and what does --no-repack cost in speed?
  sampler  — is the llama-server vs llama-bench decode gap of Qwen3.5 caused by sampling
             over its 248K vocabulary (default chain vs top_k=1 only)?
  threads  — server decode at 2 vs 3 threads on the 2C/4T host.
  kvq8     — KV cache q8_0 vs f16 on a dense model (memory and speed).

Usage:  python3 diag.py           Output: results/diag.json
"""
from __future__ import annotations

import json
import pathlib
import statistics

import harness as H
from bench_llama import SERVER_ARGS, SHORT_PROMPT, LONG_PROMPT

HERE = pathlib.Path(__file__).parent
B = dict(H.PROFILES["B"])
A = dict(H.PROFILES["A"])


def decode_runs(prompt: str, extra_body: dict | None = None, reps: int = 3) -> dict:
    vals, cpu = [], []
    for _ in range(reps):
        body = {"prompt": prompt, "n_predict": 64, "ignore_eos": True, "temperature": 0.0,
                "cache_prompt": False, **(extra_body or {})}
        c0 = H.cgroup_cpu_usec()
        r = H.post_json("/completion", body)
        cpu.append((H.cgroup_cpu_usec() - c0) / 1e6)
        vals.append(r["timings"]["predicted_per_second"])
    return {"decode_tps_median": round(statistics.median(vals), 2), "decode_tps_all": [round(v, 2) for v in vals],
            "cpu_s_median": round(statistics.median(cpu), 2)}


def case(name: str, model: str, prof: dict, server_extra: list[str], body: dict | None = None,
         prompt: str = SHORT_PROMPT) -> dict:
    rec = {"case": name, "model": model, "profile": prof["desc"], "threads": prof["threads"], "ctx": prof["ctx"],
           "server_extra": server_extra, "request_extra": body, "noise": H.host_noise()}
    try:
        H.start_server(model, prof, cold=True, extra=SERVER_ARGS + server_extra)
        rec["mem_after_load"] = H.memory_snapshot()
        H.stream_completion(SHORT_PROMPT, 8)
        rec.update(decode_runs(prompt, body))
        rec["mem_peak"] = H.memory_snapshot()
        rec["status"] = "ok"
    except Exception as e:
        rec["status"], rec["error"] = "failed", str(e)[-800:]
    finally:
        H.stop_server()
    m = rec.get("mem_after_load", {})
    print(f"{name:28} {model:28} decode={rec.get('decode_tps_median')} anon={m.get('cgroup_anon_mib')} "
          f"file={m.get('cgroup_file_mib')} {rec['status']}", flush=True)
    return rec


def main():
    q08, q4b, q06 = "Qwen3.5-0.8B-Q4_K_M.gguf", "Qwen3.5-4B-Q4_K_M.gguf", "Qwen3-0.6B-Q4_K_M.gguf"
    B3 = dict(B, threads=3)
    out = []
    # repack
    for m in (q08, q06, q4b):
        out.append(case("repack(default)", m, B, []))
        out.append(case("no-repack", m, B, ["--no-repack"]))
    # sampler: default chain vs greedy-only chain
    out.append(case("sampler(default)", q08, B, []))
    out.append(case("sampler(top_k=1 only)", q08, B, [], {"samplers": ["top_k"], "top_k": 1}))
    out.append(case("sampler(default)", q06, B, []))
    out.append(case("sampler(top_k=1 only)", q06, B, [], {"samplers": ["top_k"], "top_k": 1}))
    # threads
    out.append(case("threads=3", q08, B3, []))
    out.append(case("threads=3", q06, B3, []))
    # KV q8_0 on the dense model, long prompt, Profile A
    out.append(case("kv f16 (A, long)", q06, A, [], prompt=LONG_PROMPT))
    out.append(case("kv q8_0 (A, long)", q06, A, ["-ctk", "q8_0", "-ctv", "q8_0"], prompt=LONG_PROMPT))
    path = HERE / "results" / "diag.json"
    path.write_text(json.dumps({"env": H.environment(), "results": out}, ensure_ascii=False, indent=2))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
