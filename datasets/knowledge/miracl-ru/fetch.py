#!/usr/bin/env python3
"""Build the MIRACL-ru dev subset used by the Phase 7 retrieval eval.

Subset = all 1252 dev topics + every passage judged for them (positives and judged
negatives, ~12.6k passages). Judged negatives are the top results of strong retrievers,
so this is a hard-negative pool, not the full 9.5M-passage corpus: numbers are NOT
comparable with official MIRACL leaderboards.

Sources (Hugging Face):
  miracl/miracl         topics + qrels   (Apache-2.0)
  miracl/miracl-corpus  passages         (Wikipedia, CC BY-SA 4.0)
The corpus is streamed shard by shard (~1.6 GB compressed) and only judged passages are
kept, so nothing large touches the disk. The output is NOT committed to git (size,
CC BY-SA); it goes to ~/.cache/jafari-nano/datasets/miracl-ru-dev/ by default.

Optional scale test (TD-006, "10k / 100k fragments"): `--distractors N` additionally keeps
the first N *unjudged* passages of the corpus (shard order) in distractors.jsonl. They are
assumed non-relevant; a few may in fact be relevant (unjudged), which can only lower the
measured recall.

Usage: python3 fetch.py [out_dir] [--distractors N]
"""
from __future__ import annotations

import gzip
import json
import os
import sys
import urllib.request

BASE = "https://huggingface.co/datasets"
TOPICS = f"{BASE}/miracl/miracl/resolve/main/miracl-v1.0-ru/topics/topics.miracl-v1.0-ru-dev.tsv"
QRELS = f"{BASE}/miracl/miracl/resolve/main/miracl-v1.0-ru/qrels/qrels.miracl-v1.0-ru-dev.tsv"
SHARD = f"{BASE}/miracl/miracl-corpus/resolve/main/miracl-corpus-v1.0-ru/docs-{{i}}.jsonl.gz"
SHARDS = 20


def fetch(url: str, dst: str) -> None:
    with urllib.request.urlopen(url, timeout=120) as r, open(dst, "wb") as f:
        f.write(r.read())


def main() -> None:
    args = sys.argv[1:]
    distractors = 0
    if "--distractors" in args:
        i = args.index("--distractors")
        distractors = int(args[i + 1])
        del args[i:i + 2]
    out = args[0] if args else os.path.expanduser("~/.cache/jafari-nano/datasets/miracl-ru-dev")
    os.makedirs(out, exist_ok=True)
    topics, qrels = os.path.join(out, "topics.tsv"), os.path.join(out, "qrels.tsv")
    passages = os.path.join(out, "passages.jsonl")
    if not os.path.exists(passages):
        fetch(TOPICS, topics)
        fetch(QRELS, qrels)
    want = {line.split()[2] for line in open(qrels, encoding="utf-8") if len(line.split()) >= 4}
    if not os.path.exists(passages):
        kept = 0
        with open(passages + ".part", "w", encoding="utf-8") as f:
            for i in range(SHARDS):
                with urllib.request.urlopen(SHARD.format(i=i), timeout=600) as r:
                    for line in gzip.GzipFile(fileobj=r):
                        d = json.loads(line)
                        if d.get("docid") in want:
                            rec = {"docid": d["docid"], "title": d.get("title", ""), "text": d.get("text", "")}
                            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            kept += 1
                print(f"shard {i}: kept {kept} so far", file=sys.stderr)
        os.replace(passages + ".part", passages)
        print(f"{kept} judged passages of {len(want)} -> {out}")
    if distractors > 0:
        kept = 0
        dst = os.path.join(out, "distractors.jsonl")
        with open(dst + ".part", "w", encoding="utf-8") as f:
            for i in range(SHARDS):
                with urllib.request.urlopen(SHARD.format(i=i), timeout=600) as r:
                    for line in gzip.GzipFile(fileobj=r):
                        d = json.loads(line)
                        if d.get("docid") in want:
                            continue
                        rec = {"docid": d["docid"], "title": d.get("title", ""), "text": d.get("text", "")}
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        kept += 1
                        if kept >= distractors:
                            break
                if kept >= distractors:
                    break
        os.replace(dst + ".part", dst)
        print(f"{kept} unjudged distractor passages -> {dst}")


if __name__ == "__main__":
    main()
