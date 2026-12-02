#!/usr/bin/env python3
"""Jafari Storage → Jafari Nano embeddings (/v1/embeddings), stdlib only.

Indexes text files of a folder into a small local vector file and searches it, the way
Jafari Storage can add semantic search without shipping a model: the vectors come from
the Nano daemon's static embedder (no neural model is loaded, ~64 MB table, CPU-only).

    jafari-nano serve &                       # or point NANO_URL at a running daemon
    python3 examples/storage/embed_files.py index ~/Documents/notes  --out notes.vec.json
    python3 examples/storage/embed_files.py search "договор аренды"  --index notes.vec.json

Without an installed embedder the API answers `not_found` (no fake vectors).
"""

import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "sdk", "python"))
from jafari_nano import NanoClient, NanoError  # noqa: E402

BATCH = 64          # inputs per request (server limit: 2048)
CHUNK_CHARS = 1200  # naive fixed-size chunks; Storage would chunk by its own rules
EXTS = (".txt", ".md", ".markdown", ".csv", ".json", ".html")


def chunks(text):
    for i in range(0, len(text), CHUNK_CHARS):
        part = text[i:i + CHUNK_CHARS].strip()
        if part:
            yield part


def embed(client, texts):
    out = []
    for i in range(0, len(texts), BATCH):
        r = client.embeddings(texts[i:i + BATCH])
        out.extend(d["embedding"] for d in sorted(r["data"], key=lambda d: d["index"]))
    return out, r["model"]


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["index", "search"])
    p.add_argument("arg", help="folder (index) or query (search)")
    p.add_argument("--index", "--out", dest="index", default="storage.vec.json")
    p.add_argument("-k", type=int, default=5)
    a = p.parse_args()
    client = NanoClient(os.environ.get("NANO_URL", "http://127.0.0.1:8690"), api_key=os.environ.get("JAFARI_NANO_API_KEY"))
    try:
        if a.cmd == "index":
            items = []
            for root, _, files in os.walk(a.arg):
                for f in sorted(files):
                    if f.lower().endswith(EXTS):
                        path = os.path.join(root, f)
                        with open(path, encoding="utf-8", errors="replace") as fh:
                            for n, c in enumerate(chunks(fh.read())):
                                items.append({"path": path, "chunk": n, "text": c})
            vectors, model = embed(client, [it["text"] for it in items]) if items else ([], None)
            for it, v in zip(items, vectors):
                it["vector"] = v
            with open(a.index, "w", encoding="utf-8") as fh:
                json.dump({"model": model, "items": items}, fh)
            print(f"indexed {len(items)} chunks with {model} → {a.index}")
        else:
            with open(a.index, encoding="utf-8") as fh:
                idx = json.load(fh)
            [q], model = embed(client, [a.arg])
            if model != idx["model"]:
                sys.exit(f"index was built with {idx['model']}, the daemon now embeds with {model}: re-index")
            ranked = sorted(idx["items"], key=lambda it: cosine(q, it["vector"]), reverse=True)[: a.k]
            for it in ranked:
                print(f"{cosine(q, it['vector']):.3f}  {it['path']}#{it['chunk']}  {it['text'][:100]!r}")
    except NanoError as e:
        sys.exit(f"nano: {e.code}: {e}")


if __name__ == "__main__":
    main()
