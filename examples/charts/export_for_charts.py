#!/usr/bin/env python3
"""Jafari Charts ← Jafari Nano: `/metrics` time series + benchmark history as chart rows.

Samples the daemon's Prometheus endpoint every --interval seconds and writes rows that
`@startupjafari/charts` consumes directly (`data` + `xKey` + series keys), plus one row
per benchmark result (`/api/v1/benchmark?full=true`).

    python3 examples/charts/export_for_charts.py --samples 30 --interval 2 --out nano-charts.json

    // React (Jafari Charts)
    import data from './nano-charts.json';
    <LineChart data={data.metrics} xKey="time" series={[{ key: 'rss_mib', label: 'RSS, MiB' }]} />
    <LineChart data={data.metrics} xKey="time" series={[{ key: 'requests_per_s', label: 'req/s' }]} />
    <BarChart data={data.benchmarks} xKey="date" yKey="value" />

Only numbers the daemon reports are exported; missing metrics stay absent (no zeros).
"""

import argparse
import datetime as dt
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "sdk", "python"))
from jafari_nano import NanoClient, NanoError  # noqa: E402


def parse_prometheus(text):
    """{metric_name: [(labels_dict, value)]} for the text exposition format 0.0.4."""
    out = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name_labels, _, value = line.rpartition(" ")
        labels = {}
        name = name_labels
        if "{" in name_labels:
            name, _, rest = name_labels.partition("{")
            for pair in rest.rstrip("}").split('",'):
                if "=" in pair:
                    k, _, v = pair.partition("=")
                    labels[k.strip()] = v.strip().strip('"')
        try:
            out.setdefault(name, []).append((labels, float(value)))
        except ValueError:
            pass
    return out


def total(m, name):
    return sum(v for _, v in m.get(name, [])) if name in m else None


def one(m, name):
    vals = m.get(name)
    return vals[0][1] if vals else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--samples", type=int, default=10)
    p.add_argument("--interval", type=float, default=1.0)
    p.add_argument("--out", default="nano-charts.json")
    a = p.parse_args()
    c = NanoClient(os.environ.get("NANO_URL", "http://127.0.0.1:8690"), api_key=os.environ.get("JAFARI_NANO_API_KEY"))
    rows, prev = [], None
    try:
        for i in range(a.samples):
            t = time.time()
            m = parse_prometheus(c.metrics())
            req = total(m, "nano_http_requests_total")
            row = {"time": dt.datetime.fromtimestamp(t, dt.timezone.utc).isoformat(timespec="seconds")}
            rss = one(m, "nano_process_resident_memory_bytes")
            if rss is not None:
                row["rss_mib"] = round(rss / 2**20, 2)
            if req is not None:
                row["requests_total"] = req
                if prev:
                    row["requests_per_s"] = round((req - prev[1]) / max(t - prev[0], 1e-9), 3)
                prev = (t, req)
            for key, metric in (("in_flight", "nano_http_in_flight"), ("models_loaded", "nano_models_loaded"),
                                ("queue_depth", "nano_inference_queue_depth")):
                v = one(m, metric)
                if v is not None:
                    row[key] = v
            rows.append(row)
            if i + 1 < a.samples:
                time.sleep(a.interval)
        bench = []
        for r in c.benchmarks(limit=200, full=True)["results"]:
            for name, metric in ((r.get("result") or {}).get("metrics") or {}).items():
                value = metric.get("median") if isinstance(metric, dict) else None
                if isinstance(value, (int, float)):
                    bench.append({"date": r["created_utc"], "suite": r["suite"], "metric": name, "value": value, "p95": metric.get("p95"),
                                  "unit": metric.get("unit"), "noisy": r["noisy"]})
    except NanoError as e:
        sys.exit(f"nano: {e.code}: {e}")
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump({"metrics": rows, "benchmarks": bench}, fh, ensure_ascii=False, indent=1)
    print(f"{len(rows)} metric rows, {len(bench)} benchmark rows → {a.out}")


if __name__ == "__main__":
    main()
