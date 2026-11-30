#!/usr/bin/env python3
"""Render RESULTS.md from results/*.json. No number in RESULTS.md is typed by hand."""
from __future__ import annotations

import json
import pathlib

HERE = pathlib.Path(__file__).parent
R = HERE / "results"


def load(name):
    p = R / name
    return json.loads(p.read_text()) if p.exists() else None


def fmt(v, nd=1):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def short(m: str) -> str:
    return m.replace(".gguf", "").replace("-Instruct", "").replace("-it", "")


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(fmt(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def profile_section(pid: str, d: dict) -> str:
    cfg = d["profile_config"]
    s = [f"### {cfg['desc']}",
         f"cpuset `{cfg['cpuset']}`, memory `{cfg['mem']}` (swap off), threads {cfg['threads']}, ctx {cfg['ctx']}; "
         f"container start overhead {d['container_start_overhead_s']} s (included in ready times).", ""]
    rows = []
    for r in d["results"]:
        sh, lo = r.get("short", {}), r.get("long", {})
        mp, pc = r.get("mem_peak", {}), r.get("prompt_cache", {})
        tok = r.get("tokenizer", {})
        ru_wps = sh.get("decode_tps") / tok["ru_tokens_per_word"] if sh.get("decode_tps") and tok else None
        rows.append([short(r["model"]), r["file_mib"], r["status"], r.get("cold_ready_s"), r.get("warm_ready_s"),
                     sh.get("ttft_ms"), sh.get("decode_tps"), ru_wps, sh.get("cpu_ms_per_gen_token"),
                     lo.get("prompt_tokens"), lo.get("ttft_ms"), lo.get("prefill_tps"), pc.get("second_ttft_ms"),
                     mp.get("cgroup_peak_mib"), mp.get("cgroup_anon_mib"), mp.get("cgroup_file_mib"),
                     mp.get("proc_VmHWM_mib"), mp.get("oom_kill")])
    s.append(table(["model", "file MiB", "status", "cold ready s", "warm ready s",
                    "short TTFT ms", "decode t/s", "RU words/s*", "CPU ms/out tok",
                    "long prompt tok", "long TTFT ms", "prefill t/s", "cached TTFT ms",
                    "cgroup peak MiB", "anon MiB", "file MiB", "RSS HWM MiB", "OOM kills"], rows))
    fails = [r for r in d["results"] if r["status"] != "ok"]
    if fails:
        s += ["", "Failures / skips:"] + [f"- `{short(r['model'])}`: {r.get('error', '')[:300]}" for r in fails]
    # llama-bench: one row per model, columns per (test, threads)
    combos, rows_lb = [], []
    for r in d["results"]:
        for b in r.get("llama_bench", []):
            if "tps" in b and (b["test"], b["threads"]) not in combos:
                combos.append((b["test"], b["threads"]))
    combos.sort()
    for r in d["results"]:
        lb = {(b["test"], b["threads"]): b for b in r.get("llama_bench", []) if "tps" in b}
        if lb:
            rows_lb.append([short(r["model"])] + [f"{lb[c]['tps']:.1f} ±{lb[c]['tps_stdev']:.1f}" if c in lb else "—"
                                                  for c in combos])
    if rows_lb:
        s += ["", "llama-bench inside the same limits (`-r 3`, t/s ± stdev):", "",
              table(["model"] + [f"{t} t={n}" for t, n in combos], rows_lb)]
    loads = [r["host_noise_before"]["loadavg_1_5_15"][0] for r in d["results"] if "host_noise_before" in r]
    if loads:
        s += ["", f"Host loadavg(1m) before each model: min {min(loads)}, max {max(loads)} "
                  f"(4 vCPU host, not isolated; see README)."]
    return "\n".join(s)


def tokenizer_section(d: dict) -> str:
    rows = []
    for r in d["results"]:
        t = r.get("tokenizer")
        if t:
            rows.append([short(r["model"]), t["ru_tokens"], t["ru_tokens_per_word"], t["en_tokens"],
                         t["en_tokens_per_word"], t["ru_en_ratio"]])
    return table(["model", "RU tokens", "RU tok/word", "EN tokens", "EN tok/word", "RU/EN"], rows)


def quality_section(q: dict) -> str:
    rows, cats = [], {}
    for r in q["results"]:
        rows.append([short(r["model"]), r.get("status"), r.get("pass_total"), r.get("pass_algorithmic"),
                     r.get("pass_language"), r.get("pass_ru"), r.get("pass_en"), r.get("median_latency_ms")])
        for it in r.get("items", []):
            cats.setdefault(it["category"], {}).setdefault(short(r["model"]), []).append(it["pass"])
    s = [table(["model", "status", "total", "algorithmic-solvable", "needs language", "RU", "EN",
                "median latency ms"], rows), ""]
    models = [short(r["model"]) for r in q["results"]]
    crow = []
    for c, per in cats.items():
        crow.append([c] + [f"{sum(per.get(m, []))}/{len(per.get(m, []))}" for m in models])
    s += ["Pass by category:", "", table(["category"] + models, crow)]
    return "\n".join(s)


def embed_section(e: dict) -> str:
    rows = []
    for r in e["results"]:
        if "error" in r:
            rows.append([r["embedder"], r["threads"], "error", "", "", "", "", "", "", ""])
            continue
        rp, rss = r["retrieval_pilot"], r["rss_increase_mib"]
        rows.append([r["embedder"], r["threads"], r.get("ort_mem_arena"), r["load_s"], rss["after_load"],
                     rss["after_long_batches"], r["query_latency_ms_median"], r["long_passage_docs_per_s"],
                     f"{rp['all']['recall@1']:.3f}", f"{rp['cross_lingual']['recall@1']:.3f}"])
    return table(["embedder", "threads", "ORT arena", "load s", "RSS after load MiB", "RSS after batches MiB",
                  "query ms (median)", "long docs/s", "R@1 all (32)", "R@1 cross-lingual (8)"], rows)


def main():
    parts = ["# Phase 0 spike — measured results", "",
             "> Generated by `report.py` from `results/*.json`. Do not edit by hand.",
             "> Test host and caveats: see [README.md](README.md). All numbers are from a non-isolated WSL2 "
             "host; treat absolute values as indicative, comparisons within a profile as the signal.", "",
             "\\* RU words/s = decode t/s ÷ RU tokens per word (user-visible generation speed for Russian).", ""]
    env = None
    for pid in ("B", "A", "A1"):
        d = load(f"{pid}.json")
        if d:
            env = env or d["env"]
            parts += [profile_section(pid, d), ""]
    if env:
        parts.insert(4, f"Environment: {env['cpu']}, SIMD {', '.join(env['simd'])}, {env['host_vcpus']} vCPU, "
                        f"{env['host_mem_gib']} GiB, kernel {env['kernel']}, llama.cpp {env['llama_cpp_build']}, "
                        f"Docker {env['docker']}, measured {env['date_utc']}.\n")
    prof = {pid: load(f"{pid}.json") for pid in ("A1", "A", "B")}
    q = load("quality_pilot.json")
    qmap = {r["model"]: r for r in (q or {}).get("results", [])}
    models = [r["model"] for r in (prof["B"] or {"results": []})["results"]]
    if models:
        rows = []
        for m in models:
            rec = {pid: next((r for r in (d or {"results": []})["results"] if r["model"] == m), {}) for pid, d in prof.items()}
            tok = rec["B"].get("tokenizer", {})
            def dec(pid):
                return rec[pid].get("short", {}).get("decode_tps") if rec[pid].get("status") == "ok" else rec[pid].get("status")
            def peak(pid):
                return rec[pid].get("mem_peak", {}).get("cgroup_peak_mib") if rec[pid].get("status") == "ok" else None
            ru = tok.get("ru_tokens_per_word")
            a_dec = dec("A")
            rows.append([short(m), rec["B"].get("file_mib"), ru,
                         dec("A1"), a_dec, dec("B"),
                         a_dec / ru if isinstance(a_dec, float) and ru else None,
                         peak("A"), peak("B"),
                         rec["A"].get("long", {}).get("ttft_ms"),
                         qmap.get(m, {}).get("pass_total"), qmap.get(m, {}).get("pass_algorithmic"),
                         qmap.get(m, {}).get("pass_language")])
        parts.insert(7, "\n".join(["## Summary across profiles", "",
            table(["model", "file MiB", "RU tok/word", "decode t/s A1 (1c)", "decode t/s A (2c)", "decode t/s B",
                   "RU words/s A", "peak MiB A (ctx 2K)", "peak MiB B (ctx 4K)", "long-prompt TTFT ms A",
                   "pilot total", "pilot algorithmic", "pilot language"], rows),
            "", "Peak = cgroup memory.peak incl. page cache of mmap'd weights; equal to the limit means the kernel "
                "was reclaiming pages (no OOM kill was recorded unless stated).", ""]))
    b = load("B.json")
    if b:
        parts += ["## Tokenizer fertility (same RU/EN paragraph for every model)", "", tokenizer_section(b), ""]
    if q:
        parts += ["## Quality pilot (n=28, temperature 0, single run — a signal, not a ranking)", "",
                  quality_section(q), ""]
    e = load("embedders.json")
    if e:
        parts += [f"## Embedders (CPU affinity {e['cpu_affinity']}; Python harness)", "", e["note"], "",
                  embed_section(e), ""]
    dg = load("diag.json")
    if dg:
        rows = []
        for r in dg["results"]:
            m, pk = r.get("mem_after_load", {}), r.get("mem_peak", {})
            rows.append([r["case"], short(r["model"]), r["threads"], r["ctx"], r.get("decode_tps_median"),
                         r.get("cpu_s_median"), m.get("cgroup_anon_mib"), pk.get("cgroup_anon_mib"),
                         pk.get("cgroup_peak_mib"), r["noise"]["loadavg_1_5_15"][0]])
        parts += ["## Diagnostics (diag.py, 3 reps, median)", "",
                  table(["case", "model", "threads", "ctx", "decode t/s", "CPU s/request", "anon after load MiB",
                         "anon peak MiB", "cgroup peak MiB", "loadavg"], rows), ""]
    (HERE / "RESULTS.md").write_text("\n".join(parts))
    print("wrote RESULTS.md")


if __name__ == "__main__":
    main()
