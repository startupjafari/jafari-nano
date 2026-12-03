#!/usr/bin/env python3
"""Re-run the interactive probe through Nano only (after the fixes) and merge with the
first run: nano_before / nano_after / raw. Usage: probe2.py <first.jsonl> <out.jsonl>"""
import json
import sys
import time
import urllib.request

NANO = "http://127.0.0.1:8690/v1/chat/completions"
first = [json.loads(line) for line in open(sys.argv[1], encoding="utf-8")]
OUT = sys.argv[2]
DOCKER_Q = next(r["prompt"] for r in first if r["id"] == "docker")


def nano(messages):
    body = {"model": "auto", "messages": messages, "nano": {"mode": "standard"}}
    req = urllib.request.Request(NANO, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t = time.time()
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            d = json.load(r)
    except Exception as e:  # noqa: BLE001
        msg = e.read().decode()[:500] if hasattr(e, "read") else ""
        return {"error": f"{e} {msg}", "wall_s": time.time() - t}
    c = d["choices"][0]
    return {
        "text": c["message"]["content"],
        "finish_reason": c.get("finish_reason"),
        "usage": d.get("usage"),
        "nano": d.get("nano"),
        "wall_s": time.time() - t,
    }


for r in first:
    if r["id"] == "docker_followup":
        n1 = nano([{"role": "user", "content": DOCKER_Q}])
        msgs = [
            {"role": "user", "content": DOCKER_Q},
            {"role": "assistant", "content": n1.get("text", "")},
            {"role": "user", "content": r["prompt"]},
        ]
    else:
        msgs = [{"role": "user", "content": r["prompt"]}]
    after = nano(msgs)
    rec = {"id": r["id"], "prompt": r["prompt"], "nano_before": r["nano"], "nano": after, "raw": r["raw"]}
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    prov = ((after.get("nano") or {}).get("provenance") or {})
    print(
        f"[{time.strftime('%H:%M:%S')}] {r['id']:16} route={prov.get('route')} exec={prov.get('executor')} "
        f"finish={after.get('finish_reason')} tokens={(after.get('usage') or {}).get('completion_tokens')} "
        f"{after.get('wall_s', 0):.1f}s err={after.get('error')}",
        flush=True,
    )
print("DONE", flush=True)
