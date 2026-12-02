#!/usr/bin/env python3
"""Queue + worker pool in front of several Jafari Nano instances (stdlib only).

A SQLite table stands in for StudentHub's BullMQ queue. `work` starts
`per_instance × len(NANO_URLS)` worker processes; each worker is bound to one instance,
honours Retry-After on 429/503 by re-queueing the task with a delay, cancels requests
that exceed --timeout, and never retries non-retryable errors.

    python3 worker_pool.py enqueue --model smol "question 1" "question 2"
    NANO_URLS=http://127.0.0.1:8691,http://127.0.0.1:8692 python3 worker_pool.py work --per-instance 1
    python3 worker_pool.py results
"""

import argparse
import json
import multiprocessing as mp
import os
import sqlite3
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "sdk", "python"))
from jafari_nano import NanoClient, NanoError  # noqa: E402

DB = os.environ.get("QUEUE_DB", "nano-queue.sqlite")


def db():
    c = sqlite3.connect(DB, timeout=30, isolation_level=None)
    c.execute("PRAGMA journal_mode=WAL")
    c.execute("""CREATE TABLE IF NOT EXISTS tasks(
        id INTEGER PRIMARY KEY, model TEXT, prompt TEXT, state TEXT DEFAULT 'queued',
        not_before REAL DEFAULT 0, attempts INTEGER DEFAULT 0, worker TEXT, result TEXT, error TEXT)""")
    return c


def claim(c, worker):
    """Atomically take the oldest due task."""
    c.execute("BEGIN IMMEDIATE")
    row = c.execute("SELECT id, model, prompt, attempts FROM tasks WHERE state='queued' AND not_before<=? "
                    "ORDER BY id LIMIT 1", (time.time(),)).fetchone()
    if row:
        c.execute("UPDATE tasks SET state='running', worker=?, attempts=attempts+1 WHERE id=?", (worker, row[0]))
    c.execute("COMMIT")
    return row


def worker(url, name, timeout, max_attempts):
    c = db()
    client = NanoClient(url, api_key=os.environ.get("JAFARI_NANO_API_KEY"), timeout=timeout + 5)
    idle_since = time.time()
    while True:
        task = claim(c, name)
        if not task:
            if time.time() - idle_since > 3:
                return  # queue drained
            time.sleep(0.2)
            continue
        idle_since = time.time()
        tid, model, prompt, attempts = task
        rid = f"task-{tid}-{attempts}"
        # Cancel in the daemon when the task runs too long (frees the inference slot).
        timer = threading.Timer(timeout, lambda: _cancel(client, rid))
        timer.start()
        try:
            r = client.chat({"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 256},
                            request_id=rid)
            c.execute("UPDATE tasks SET state='done', result=? WHERE id=?",
                      (json.dumps({"text": r["choices"][0]["message"]["content"], "instance": url,
                                   "stats": r["nano"]["stats"]}, ensure_ascii=False), tid))
            print(f"[{name}] task {tid} done on {url}")
        except NanoError as e:
            if e.retryable and attempts < max_attempts:
                delay = e.retry_after_secs or min(2 ** attempts, 30)
                c.execute("UPDATE tasks SET state='queued', not_before=?, error=? WHERE id=?",
                          (time.time() + delay, f"{e.code}: retry in {delay}s", tid))
                print(f"[{name}] task {tid}: {e.code}, re-queued for {delay}s")
            else:
                c.execute("UPDATE tasks SET state='failed', error=? WHERE id=?", (f"{e.code}: {e}", tid))
                print(f"[{name}] task {tid} failed: {e.code}")
        finally:
            timer.cancel()


def _cancel(client, rid):
    try:
        client.cancel_request(rid)
    except NanoError:
        pass


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("enqueue")
    e.add_argument("--model", default="auto")
    e.add_argument("prompts", nargs="+")
    w = sub.add_parser("work")
    w.add_argument("--per-instance", type=int, default=1, help="= max_parallel_inference of each instance")
    w.add_argument("--timeout", type=float, default=120)
    w.add_argument("--max-attempts", type=int, default=5)
    sub.add_parser("results")
    a = p.parse_args()
    c = db()
    if a.cmd == "enqueue":
        for pr in a.prompts:
            c.execute("INSERT INTO tasks(model, prompt) VALUES(?, ?)", (a.model, pr))
        print(f"enqueued {len(a.prompts)} task(s) into {DB}")
    elif a.cmd == "work":
        urls = [u for u in os.environ.get("NANO_URLS", "http://127.0.0.1:8690").split(",") if u]
        for u in urls:
            slots = NanoClient(u).system()["limits"]["max_parallel_inference"]
            if a.per_instance > slots:
                print(f"warning: {u} has {slots} inference slot(s); {a.per_instance} workers will queue/503")
        procs = [mp.Process(target=worker, args=(u, f"w{i}-{k}", a.timeout, a.max_attempts))
                 for i, u in enumerate(urls) for k in range(a.per_instance)]
        for pr in procs:
            pr.start()
        for pr in procs:
            pr.join()
    else:
        for row in c.execute("SELECT id, state, attempts, worker, result, error FROM tasks ORDER BY id"):
            print(json.dumps(dict(zip(("id", "state", "attempts", "worker", "result", "error"), row)), ensure_ascii=False))


if __name__ == "__main__":
    main()
