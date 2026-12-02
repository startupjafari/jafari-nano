#!/usr/bin/env python3
"""TD-005 check: static vs transformer embedders on the MIRACL-ru dev subset (dense only).

Passage-level dense retrieval (no chunking, no BM25): every judged passage is embedded
as "title\\n\\ntext", every dev query is embedded, cosine top-10 by brute force. Metrics
match crates/nano-knowledge/examples/eval.rs: recall@5 (= success@5), MRR@10, nDCG@10.

Embedder implementations are reused from research/phase0-spike/embed_bench.py (numpy +
tokenizers + onnxruntime; models from ~/.cache/jafari-nano/embedders, see fetch_models.py).

Usage:
  python3 -P compare_embedders.py [miracl_dir] [--threads 2] [--only NAME] [--out results.json]
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import sys
import time

REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "research" / "phase0-spike"))
import embed_bench  # noqa: E402


def load(miracl: pathlib.Path):
    passages = [json.loads(line) for line in open(miracl / "passages.jsonl", encoding="utf-8") if line.strip()]
    qrels: dict[str, set[str]] = {}
    for line in open(miracl / "qrels.tsv", encoding="utf-8"):
        p = line.split()
        if len(p) >= 4 and p[3] == "1":
            qrels.setdefault(p[0], set()).add(p[2])
    topics = [tuple(line.rstrip("\n").split("\t", 1)) for line in open(miracl / "topics.tsv", encoding="utf-8") if "\t" in line]
    # Same dedup as the Rust eval (identical passage text is stored once).
    seen, kept = set(), []
    for p in passages:
        body = f"{p['title']}\n\n{p['text']}"
        if body in seen:
            continue
        seen.add(body)
        kept.append((p["docid"], body))
    ids = {d for d, _ in kept}
    queries = [(q, t, qrels[q] & ids) for q, t in topics if q in qrels and qrels[q] & ids]
    return kept, queries


def encode_all(model, texts, kind, batch=32):
    import numpy as np
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # less padding for ORT
    out = [None] * len(texts)
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        vecs = model.encode([texts[i] for i in idx], kind)
        for i, v in zip(idx, vecs):
            out[i] = v
    return np.stack(out).astype(np.float32)


def run(name: str, threads: int, passages, queries) -> dict:
    import numpy as np
    cfg = embed_bench.EMBEDDERS[name]
    rss0 = embed_bench.rss_mib()
    t = time.perf_counter()
    model = embed_bench.Static(cfg, threads) if cfg["kind"] == "static" else embed_bench.Onnx(cfg, threads, arena=False)
    model.encode(["warm up"], "query")
    load_s = time.perf_counter() - t
    t = time.perf_counter()
    P = encode_all(model, [b for _, b in passages], "passage")
    index_s = time.perf_counter() - t
    t = time.perf_counter()
    Q = encode_all(model, [q[1] for q in queries], "query")
    query_s = time.perf_counter() - t
    scores = Q @ P.T
    top = np.argsort(-scores, axis=1)[:, :10]
    hit5 = rr = ndcg = 0.0
    for qi, (_, _, pos) in enumerate(queries):
        ranked = [passages[j][0] for j in top[qi]]
        rank = next((i + 1 for i, d in enumerate(ranked) if d in pos), None)
        hit5 += 1.0 if rank is not None and rank <= 5 else 0.0
        rr += 1.0 / rank if rank is not None else 0.0
        dcg = sum(1.0 / math.log2(i + 2) for i, d in enumerate(ranked) if d in pos)
        idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(pos), 10)))
        ndcg += dcg / idcg
    n = len(queries)
    return {
        "embedder": name,
        "threads": threads,
        "passages": len(passages),
        "queries": n,
        "recall@5": hit5 / n,
        "mrr@10": rr / n,
        "ndcg@10": ndcg / n,
        "load_s": load_s,
        "index_passages_per_s": len(passages) / index_s,
        "query_ms_mean": query_s / n * 1000.0,
        "rss_mib_delta": embed_bench.rss_mib() - rss0,
    }


def main() -> None:
    args = sys.argv[1:]

    def opt(flag, default):
        if flag in args:
            i = args.index(flag)
            v = args[i + 1]
            del args[i:i + 2]
            return v
        return default

    threads = int(opt("--threads", "2"))
    only = opt("--only", None)
    out = opt("--out", None)
    miracl = pathlib.Path(args[0] if args else os.path.expanduser("~/.cache/jafari-nano/datasets/miracl-ru-dev"))
    passages, queries = load(miracl)
    names = [only] if only else list(embed_bench.EMBEDDERS)
    results = []
    for name in names:
        r = run(name, threads, passages, queries)
        print(json.dumps(r, ensure_ascii=False), flush=True)
        results.append(r)
    if out:
        pathlib.Path(out).write_text(json.dumps(results, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
