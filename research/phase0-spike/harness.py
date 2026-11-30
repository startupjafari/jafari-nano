"""Shared harness: run llama-server inside a CPU/RAM-limited Docker container and measure it.

Everything here uses only the Python standard library. Paths are configurable via env:
  JN_HOME   (default ~/.cache/jafari-nano)  - holds runtimes/ and models/
  JN_BUILD  (default b12859)               - pinned llama.cpp build
"""
from __future__ import annotations

import json
import os
import pathlib
import platform
import subprocess
import time
import urllib.error
import urllib.request

from pagecache import cached_fraction, evict

JN_HOME = pathlib.Path(os.environ.get("JN_HOME", pathlib.Path.home() / ".cache/jafari-nano"))
BUILD = os.environ.get("JN_BUILD", "b12859")
BIN_DIR = f"/jn/runtimes/llama-{BUILD}/llama-{BUILD}"  # path inside the container
IMAGE = "jafari-nano-bench:phase0"
CONTAINER = "jn-phase0-bench"
PORT = 18080

# Hardware profiles from the master prompt, emulated with cgroup v2 limits.
# CPU topology of the test host (lscpu -e): vCPU 0,1 = core 0; vCPU 2,3 = core 1.
PROFILES = {
    "A1": dict(cpuset="0", mem="2g", threads=1, ctx=2048, desc="Profile A (min): 1 vCPU, 2 GB, no swap"),
    "A": dict(cpuset="0,2", mem="2g", threads=2, ctx=2048, desc="Profile A: 2 physical cores, 2 GB, no swap"),
    # threads=2, not 4: on this 2C/4T host 4 threads (with HT) measured slower (see RESULTS.md).
    "B": dict(cpuset="0-3", mem="4g", threads=2, ctx=4096, desc="Profile B: 2C/4T, 4 GB, no swap"),
}


def sh(cmd: list[str], check=True, **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=check, capture_output=True, text=True, **kw)


def model_path(fname: str) -> pathlib.Path:
    return JN_HOME / "models" / fname


def environment() -> dict:
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "?")
    flags = next((l.split(":", 1)[1].split() for l in open("/proc/cpuinfo") if l.startswith("flags")), [])
    simd = sorted(f for f in flags if f in {"avx", "avx2", "fma", "f16c", "avx512f", "avx512_vnni", "avx_vnni", "amx_int8"})
    return {
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cpu": cpu,
        "simd": simd,
        "host_vcpus": os.cpu_count(),
        "host_mem_gib": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1),
        "kernel": platform.release(),
        "llama_cpp_build": BUILD,
        "docker": sh(["docker", "version", "--format", "{{.Server.Version}}"]).stdout.strip(),
    }


def host_noise() -> dict:
    """Background load on the (non-isolated) test host, recorded next to every result."""
    load = open("/proc/loadavg").read().split()[:3]
    top = sh(["ps", "-eo", "pcpu,comm", "--sort=-pcpu", "--no-headers"]).stdout.splitlines()[:3]
    return {"loadavg_1_5_15": [float(x) for x in load], "top_cpu": [l.strip() for l in top]}


def container_overhead_s(reps: int = 3) -> float:
    """Median wall time of starting an empty container (subtract from load times)."""
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        sh(["docker", "run", "--rm", IMAGE, "true"])
        ts.append(time.perf_counter() - t)
    return sorted(ts)[len(ts) // 2]


def _http(method: str, path: str, body: dict | None = None, timeout: float = 600):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def get_json(path: str):
    with _http("GET", path) as r:
        return json.load(r)


def post_json(path: str, body: dict, timeout: float = 600):
    with _http("POST", path, body, timeout) as r:
        return json.load(r)


def docker_exec(cmd: str) -> str:
    return sh(["docker", "exec", CONTAINER, "sh", "-c", cmd], check=False).stdout


def cgroup_cpu_usec() -> int:
    for line in docker_exec("cat /sys/fs/cgroup/cpu.stat").splitlines():
        if line.startswith("usage_usec"):
            return int(line.split()[1])
    return -1


def memory_snapshot() -> dict:
    """cgroup memory (includes page cache of mmap'd weights) + server process RSS."""
    out = {}
    raw = docker_exec("cat /sys/fs/cgroup/memory.peak /sys/fs/cgroup/memory.current").split()
    if len(raw) == 2:
        out["cgroup_peak_mib"] = round(int(raw[0]) / 2**20, 1)
        out["cgroup_current_mib"] = round(int(raw[1]) / 2**20, 1)
    for line in docker_exec("cat /sys/fs/cgroup/memory.stat").splitlines():
        k, v = line.split()
        if k in ("anon", "file", "file_mapped"):
            out[f"cgroup_{k}_mib"] = round(int(v) / 2**20, 1)
    for line in docker_exec("cat /sys/fs/cgroup/memory.events").splitlines():
        k, v = line.split()
        if k in ("oom", "oom_kill"):
            out[k] = int(v)
    for line in docker_exec("cat /proc/1/status").splitlines():
        k, _, v = line.partition(":")
        if k in ("VmHWM", "VmRSS", "RssAnon", "RssFile"):
            out[f"proc_{k}_mib"] = round(int(v.split()[0]) / 1024, 1)
    return out


def stop_server():
    sh(["docker", "rm", "-f", CONTAINER], check=False)


def start_server(model_file: str, profile: dict, *, cold: bool, extra: list[str] | None = None,
                 timeout_s: float = 300) -> dict:
    """Start llama-server in a limited container; returns load timing info or raises on failure."""
    stop_server()
    mp = model_path(model_file)
    cached_before = evict(str(mp)) if cold else cached_fraction(str(mp))
    cmd = [
        "docker", "run", "-d", "--name", CONTAINER, "--network", "host",
        "--cpuset-cpus", profile["cpuset"], "--memory", profile["mem"], "--memory-swap", profile["mem"],
        "-v", f"{JN_HOME}:/jn:ro", IMAGE,
        f"{BIN_DIR}/llama-server", "-m", f"/jn/models/{model_file}",
        "-t", str(profile["threads"]), "-c", str(profile["ctx"]), "-np", "1", "-fit", "off",
        "--host", "127.0.0.1", "--port", str(PORT), "--no-webui",
        *(extra or []),
    ]
    t0 = time.perf_counter()
    sh(cmd)
    while True:
        if time.perf_counter() - t0 > timeout_s:
            raise TimeoutError("server did not become healthy")
        state = sh(["docker", "inspect", "-f", "{{.State.Status}} {{.State.OOMKilled}} {{.State.ExitCode}}", CONTAINER],
                   check=False).stdout.split()
        if state and state[0] == "exited":
            logs = sh(["docker", "logs", "--tail", "15", CONTAINER], check=False)
            raise RuntimeError(f"server exited: oom_killed={state[1]} code={state[2]}\n{logs.stderr[-1500:]}")
        try:
            with _http("GET", "/health", timeout=2) as r:
                if r.status == 200:
                    break
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            pass
        time.sleep(0.05)
    return {"ready_s": round(time.perf_counter() - t0, 3), "page_cache_before": round(cached_before, 3)}


def stream_completion(prompt: str, n_predict: int, cache_prompt: bool = False) -> dict:
    """Raw /completion with fixed output length; client-side TTFT + server timings + CPU time."""
    body = {"prompt": prompt, "n_predict": n_predict, "ignore_eos": True, "temperature": 0.0,
            "cache_prompt": cache_prompt, "stream": True}
    cpu0 = cgroup_cpu_usec()
    t0 = time.perf_counter()
    ttft = None
    final = None
    with _http("POST", "/completion", body) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            chunk = json.loads(line[5:])
            if ttft is None and chunk.get("content"):
                ttft = time.perf_counter() - t0
            if chunk.get("stop"):
                final = chunk
                break
    total = time.perf_counter() - t0
    cpu1 = cgroup_cpu_usec()
    tm = (final or {}).get("timings", {})
    n_gen = tm.get("predicted_n", n_predict)
    return {
        "prompt_tokens": tm.get("prompt_n"),
        "gen_tokens": n_gen,
        "ttft_ms": round(ttft * 1000, 1) if ttft else None,
        "total_ms": round(total * 1000, 1),
        "prefill_tps": round(tm.get("prompt_per_second", 0), 1),
        "decode_tps": round(tm.get("predicted_per_second", 0), 1),
        "cpu_s": round((cpu1 - cpu0) / 1e6, 3),
        "cpu_ms_per_gen_token": round((cpu1 - cpu0) / 1e3 / max(n_gen, 1), 2),
    }
