#!/usr/bin/env python3
"""Phase 0 resource spike: small GGUF models on llama.cpp under Docker CPU/RAM limits.

Per (profile, model) it records: cold/warm time-to-ready, TTFT, prefill and decode speed,
CPU-seconds, cgroup memory peak (incl. mmap'd weights), process RSS, OOM events,
prompt-cache effect and RU/EN tokenizer fertility. Plus llama-bench pp/tg throughput.

Usage:  python3 bench_llama.py --profile A [--models a.gguf,b.gguf] [--reps 3] [--no-llama-bench]
Output: results/<profile>.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import sys
import time

import harness as H

HERE = pathlib.Path(__file__).parent
RESULTS = HERE / "results"

# Fixed texts: identical for every model so tokenizer fertility and prefill are comparable.
RU_TEXT = (
    "Jafari Nano — это компактный интеллектуальный движок, который работает на обычном процессоре "
    "без видеокарты. Он сам решает, какой вычислительный путь выбрать: простые задачи вроде арифметики, "
    "дат и разбора JSON выполняются детерминированными алгоритмами, а нейросеть подключается только там, "
    "где без неё не обойтись. Такой подход экономит оперативную память, время процессора и электроэнергию, "
    "а ещё делает ответы предсказуемыми и проверяемыми."
)
EN_TEXT = (
    "Jafari Nano is a compact intelligent engine that runs on an ordinary processor without a graphics card. "
    "It decides which computational path to take on its own: simple tasks such as arithmetic, dates and JSON "
    "parsing are handled by deterministic algorithms, while the neural network is used only where it is truly "
    "needed. This approach saves memory, processor time and energy, and it also makes answers predictable "
    "and verifiable."
)
SHORT_PROMPT = "Question: What are the main benefits of running language models locally on a CPU?\nAnswer:"
# 3 RU+EN pairs: ~600-1300 tokens depending on the tokenizer, fits ctx 2048 of Profile A.
LONG_PROMPT = ("Context:\n" + "\n".join([RU_TEXT, EN_TEXT] * 3)
               + "\n\nQuestion: Summarize the context in one sentence.\nAnswer:")
N_PREDICT = 64
# Disable llama-server's host-RAM prompt cache (default 8192 MiB in this build): it would hide
# prefill cost on repeated prompts and inflate memory. Slot-level KV reuse still works.
SERVER_ARGS = ["--cache-ram", "0"]


def tokenizer_fertility() -> dict:
    out = {}
    for lang, text in (("ru", RU_TEXT), ("en", EN_TEXT)):
        n_tok = len(H.post_json("/tokenize", {"content": text})["tokens"])
        n_words = len(text.split())
        out[f"{lang}_tokens"] = n_tok
        out[f"{lang}_tokens_per_word"] = round(n_tok / n_words, 3)
    out["ru_en_ratio"] = round(out["ru_tokens"] / out["en_tokens"], 3)
    return out


def median_of(runs: list[dict]) -> dict:
    keys = [k for k in runs[0] if isinstance(runs[0][k], (int, float))]
    med = {k: round(statistics.median(r[k] for r in runs if r[k] is not None), 2) for k in keys}
    for k in ("decode_tps", "ttft_ms"):
        vals = [r[k] for r in runs if r[k] is not None]
        if len(vals) > 1:
            med[f"{k}_stdev"] = round(statistics.stdev(vals), 2)
    return med


def llama_bench(model_file: str, prof: dict, threads: str, reps: int) -> list[dict]:
    cmd = ["docker", "run", "--rm", "--cpuset-cpus", prof["cpuset"], "--memory", prof["mem"],
           "--memory-swap", prof["mem"], "-v", f"{H.JN_HOME}:/jn:ro", H.IMAGE,
           f"{H.BIN_DIR}/llama-bench", "-m", f"/jn/models/{model_file}", "-t", threads,
           "-p", "512", "-n", "128", "-r", str(reps), "-o", "json"]
    res = H.sh(cmd, check=False)
    if res.returncode != 0:
        return [{"error": res.stderr[-800:]}]
    rows = json.loads(res.stdout)
    return [{"test": "pp512" if r["n_prompt"] else "tg128", "threads": r["n_threads"],
             "tps": round(r["avg_ts"], 2), "tps_stdev": round(r["stddev_ts"], 2),
             "model_size_mib": round(r["model_size"] / 2**20, 1), "n_params_m": round(r["model_n_params"] / 1e6, 1)}
            for r in rows]


def bench_model(model_file: str, prof: dict, reps: int, do_llama_bench: bool, bench_threads: str) -> dict:
    rec: dict = {"model": model_file, "file_mib": round(H.model_path(model_file).stat().st_size / 2**20, 1),
                 "host_noise_before": H.host_noise()}
    limit_mib = int(prof["mem"].rstrip("g")) * 1024
    if rec["file_mib"] > 0.9 * limit_mib:
        # mmap'd weights larger than the cgroup limit would thrash page cache for hours, not OOM.
        rec["status"] = "skipped"
        rec["error"] = f"weights {rec['file_mib']} MiB exceed 90% of memory limit {limit_mib} MiB"
        return rec
    try:
        cold = H.start_server(model_file, prof, cold=True, extra=SERVER_ARGS)
        rec["cold_ready_s"] = cold["ready_s"]
        rec["cold_page_cache_before"] = cold["page_cache_before"]
        rec["mem_after_load"] = H.memory_snapshot()
        rec["tokenizer"] = tokenizer_fertility()
        H.stream_completion(SHORT_PROMPT, 8)  # warm-up request, not recorded
        rec["short"] = median_of([H.stream_completion(SHORT_PROMPT, N_PREDICT) for _ in range(reps)])
        rec["long"] = median_of([H.stream_completion(LONG_PROMPT, N_PREDICT) for _ in range(reps)])
        # Prompt cache: same long prompt twice with cache_prompt=true; second call should skip prefill.
        # A short request first replaces the slot contents, so the first long call starts cold.
        H.stream_completion(SHORT_PROMPT, 4)
        first = H.stream_completion(LONG_PROMPT, N_PREDICT, cache_prompt=True)
        second = H.stream_completion(LONG_PROMPT, N_PREDICT, cache_prompt=True)
        rec["prompt_cache"] = {"first_ttft_ms": first["ttft_ms"], "second_ttft_ms": second["ttft_ms"],
                               "second_prompt_tokens_evaluated": second["prompt_tokens"]}
        rec["mem_peak"] = H.memory_snapshot()
        H.stop_server()
        warm = H.start_server(model_file, prof, cold=False, extra=SERVER_ARGS)
        rec["warm_ready_s"] = warm["ready_s"]
        rec["warm_page_cache_before"] = warm["page_cache_before"]
        rec["status"] = "ok"
    except Exception as e:  # record failures (OOM, timeouts) instead of hiding them
        rec["status"] = "failed"
        rec["error"] = str(e)[-1500:]
    finally:
        H.stop_server()
    rec["host_noise_after"] = H.host_noise()
    if do_llama_bench:
        rec["llama_bench"] = llama_bench(model_file, prof, bench_threads, max(reps, 3))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True, choices=sorted(H.PROFILES))
    ap.add_argument("--models", help="comma-separated GGUF filenames (default: all in models.txt)")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--no-llama-bench", action="store_true")
    ap.add_argument("--bench-threads", help="llama-bench thread list, e.g. 1,2,3,4 (default: profile threads)")
    ap.add_argument("--threads", type=int, help="override profile thread count for llama-server")
    ap.add_argument("--out", help="output JSON path (default: results/<profile>.json)")
    args = ap.parse_args()

    prof = dict(H.PROFILES[args.profile])
    if args.threads:
        prof["threads"] = args.threads
    if args.models:
        models = args.models.split(",")
    else:
        models = [l.split()[1] for f in ("models.txt", "models_2026.txt") for l in (HERE / f).read_text().splitlines()
                  if l.strip() and not l.startswith("#")]

    out = {"profile": args.profile, "profile_config": prof, "env": H.environment(),
           "container_start_overhead_s": round(H.container_overhead_s(), 3),
           "workloads": {"short_prompt": SHORT_PROMPT, "long_prompt_chars": len(LONG_PROMPT), "n_predict": N_PREDICT,
                         "sampling": "temperature 0, ignore_eos, cache_prompt=false unless noted",
                         "server_args": SERVER_ARGS},
           "results": []}
    RESULTS.mkdir(exist_ok=True)
    path = pathlib.Path(args.out) if args.out else RESULTS / f"{args.profile}.json"
    for m in models:
        t = time.time()
        rec = bench_model(m, prof, args.reps, not args.no_llama_bench, args.bench_threads or str(prof["threads"]))
        out["results"].append(rec)
        path.write_text(json.dumps(out, ensure_ascii=False, indent=2))
        s = rec.get("short", {})
        print(f"[{args.profile}] {m}: {rec['status']} decode={s.get('decode_tps')} t/s "
              f"peak={rec.get('mem_peak', {}).get('cgroup_peak_mib')} MiB ({time.time()-t:.0f}s)", flush=True)
    print(f"wrote {path}")


if __name__ == "__main__":
    sys.exit(main())
