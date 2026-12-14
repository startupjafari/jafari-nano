#!/usr/bin/env python3
"""Regenerate crates/jafari-nano/link/hot-functions.txt: the functions `jafari-nano serve`
runs at startup and on its first requests, which the release link places next to each
other (see crates/jafari-nano/build.rs and docs/phases/PHASE-11.md §5.1).

How: the daemon is started under ptrace with a breakpoint (int3) on the first byte of every
function of the executable. The first hit of a function records it and restores the byte,
so every function costs one trap and the daemon runs at almost full speed afterwards.
Scenarios: a fresh data dir without a llama.cpp runtime and a second start on the same data
dir with the runtime (if one is installed); in each, 3 s idle after `listening`, then a few
API calls and `auto` chat requests (ALGORITHMIC route), then SIGTERM.

Linux x86_64 only. Needs `nm` (binutils) and a release binary with symbols:

    CARGO_PROFILE_RELEASE_STRIP=false cargo build --release -p jafari-nano
    python3 scripts/hot-functions.py target/release/jafari-nano

Patterns drop what changes between builds and toolchains: crate disambiguators and
back-references of v0 mangling become `*`, and the ThinLTO `.llvm.<n>` suffix is matched
separately by build.rs. A stale list only costs RSS (crates/jafari-nano/tests/idle_rss.rs
notices); it never breaks the build.
"""

import argparse
import ctypes
import http.client
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse

PTRACE_TRACEME, PTRACE_CONT, PTRACE_GETREGS, PTRACE_SETREGS = 0, 7, 12, 13
PTRACE_SETOPTIONS, PTRACE_O_TRACECLONE = 0x4200, 0x8
WALL = 0x40000000

libc = ctypes.CDLL(None, use_errno=True)
libc.ptrace.restype = ctypes.c_long
libc.ptrace.argtypes = [ctypes.c_long, ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p]


class Regs(ctypes.Structure):
    _fields_ = [(n, ctypes.c_ulonglong) for n in (
        "r15 r14 r13 r12 rbp rbx r11 r10 r9 r8 rax rcx rdx rsi rdi orig_rax rip cs eflags rsp ss "
        "fs_base gs_base ds es fs gs").split()]


def functions(binary):
    out = subprocess.run(["nm", "-S", "--defined-only", binary], capture_output=True, text=True,
                         errors="replace", check=True).stdout
    syms = {}
    for line in out.splitlines():
        p = line.split()
        if len(p) == 4 and p[2] in "tT" and int(p[1], 16) > 0:
            syms.setdefault(int(p[0], 16), p[3])
    if len(syms) < 1000:
        sys.exit(f"{binary}: only {len(syms)} function symbols; build with CARGO_PROFILE_RELEASE_STRIP=false")
    return syms


def trace(binary, syms, args, env, on_ready):
    """Runs `binary args` under ptrace; returns [(monotonic time, symbol)] of first calls."""
    pid = os.fork()
    if pid == 0:
        devnull = os.open(os.devnull, os.O_RDWR)
        for fd in (0, 1, 2):
            os.dup2(devnull, fd)
        libc.ptrace(PTRACE_TRACEME, 0, None, None)
        os.execve(binary, [binary] + args, env)
    _, status = os.waitpid(pid, 0)
    if not os.WIFSTOPPED(status):
        sys.exit(f"{binary} did not stop at exec")
    libc.ptrace(PTRACE_SETOPTIONS, pid, None, ctypes.c_void_p(PTRACE_O_TRACECLONE))
    real = os.path.realpath(binary)
    base = next(int(p[0].split("-")[0], 16) for p in (line.split() for line in open(f"/proc/{pid}/maps"))
                if len(p) >= 6 and os.path.realpath(p[5]) == real and int(p[2], 16) == 0)
    mem = open(f"/proc/{pid}/mem", "r+b", buffering=0)
    original = {}
    for va in syms:
        mem.seek(base + va)
        byte = mem.read(1)
        if byte:
            original[base + va] = byte
            mem.seek(base + va)
            mem.write(b"\xcc")
    hits = []
    threading.Thread(target=on_ready, args=(pid,), daemon=True).start()
    libc.ptrace(PTRACE_CONT, pid, None, None)
    while True:
        try:
            tid, status = os.waitpid(-1, WALL)
        except ChildProcessError:
            break
        if os.WIFEXITED(status) or os.WIFSIGNALED(status):
            if tid == pid:
                break
            continue
        if not os.WIFSTOPPED(status):
            continue
        sig, deliver = os.WSTOPSIG(status), 0
        if sig == signal.SIGTRAP and status >> 16 == 0:
            regs = Regs()
            libc.ptrace(PTRACE_GETREGS, tid, None, ctypes.byref(regs))
            addr = regs.rip - 1
            if addr in original:
                mem.seek(addr)
                mem.write(original.pop(addr))
                hits.append((time.monotonic(), syms[addr - base]))
            if addr - base in syms:  # ours (also when another thread restored it first)
                regs.rip = addr
                libc.ptrace(PTRACE_SETREGS, tid, None, ctypes.byref(regs))
            else:
                deliver = sig
        elif sig not in (signal.SIGTRAP, signal.SIGSTOP):
            deliver = sig
        libc.ptrace(PTRACE_CONT, tid, None, ctypes.c_void_p(deliver))
    return hits


def drive(data_dir, marks):
    """Waits for daemon.json, idles, sends requests, stops the daemon (runs in a thread)."""
    def run(_pid):
        path = os.path.join(data_dir, "daemon.json")
        deadline = time.monotonic() + 300
        info = None
        while time.monotonic() < deadline:
            try:
                info = json.load(open(path))
                break
            except (OSError, ValueError):
                time.sleep(0.1)
        if info is None:
            os.kill(_pid, signal.SIGKILL)
            return
        time.sleep(3)
        marks["idle"] = time.monotonic()
        url = urllib.parse.urlparse(info["address"])
        conn = http.client.HTTPConnection(url.hostname, url.port, timeout=120)
        for path in ["/health", "/ready", "/api/v1/system", "/v1/models", "/metrics"]:
            conn.request("GET", path)
            conn.getresponse().read()
        for i in range(5):
            body = {"model": "auto", "messages": [{"role": "user",
                                                    "content": f"Сколько будет {19 + i}*13? Ответь только числом."}]}
            conn.request("POST", "/v1/chat/completions", json.dumps(body), {"content-type": "application/json"})
            conn.getresponse().read()
        time.sleep(1)
        marks["requests"] = time.monotonic()
        os.kill(info["pid"], signal.SIGTERM)
    return run


def pattern(symbol):
    symbol = re.sub(r"\.llvm\.\d+$", "", symbol)
    if symbol.startswith("_R"):
        symbol = re.sub(r"Cs[0-9A-Za-z]+_", "Cs*_", symbol)
        symbol = re.sub(r"B[0-9A-Za-z]*_", "B*_", symbol)
    return symbol


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("binary")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "crates", "jafari-nano",
                                                  "link", "hot-functions.txt"))
    ap.add_argument("--runtime-dir", default=os.path.expanduser("~/.cache/jafari-nano/runtimes"))
    a = ap.parse_args()
    binary = os.path.realpath(a.binary)
    syms = functions(binary)
    startup, requests = [], []
    with tempfile.TemporaryDirectory() as tmp:
        data = os.path.join(tmp, "data")
        env = {k: v for k, v in os.environ.items() if not k.startswith("JAFARI_NANO_")}
        env.update(HOME=os.path.join(tmp, "home"), XDG_CONFIG_HOME=os.path.join(tmp, "config"),
                   JAFARI_NANO_ENGINE__DATA_DIR=data)
        os.makedirs(env["HOME"])
        scenarios = [("fresh data dir, no runtime", os.path.join(tmp, "no-runtime"))]
        if os.path.isdir(a.runtime_dir):
            scenarios.append(("existing data dir, runtime", a.runtime_dir))
        for name, runtime in scenarios:
            marks = {}
            env["JAFARI_NANO_INFERENCE__RUNTIME_DIR"] = runtime
            hits = trace(binary, syms, ["serve", "--port", "0"], env, drive(data, marks))
            if "requests" not in marks:
                sys.exit(f"{name}: the daemon did not come up")
            startup += [s for t, s in hits if t < marks["idle"]]
            requests += [s for t, s in hits if marks["idle"] <= t < marks["requests"]]
            print(f"{name}: {len(hits)} functions called", file=sys.stderr)
    seen = set()
    groups = []
    for group in (startup, requests):
        pats = []
        for s in group:
            p = pattern(s)
            if p not in seen:
                seen.add(p)
                pats.append(p)
        groups.append(pats)
    with open(a.out, "w") as f:
        f.write("# Functions `jafari-nano serve` calls at startup ([startup]) and on its first requests\n"
                "# ([requests]), in first-call order. The release link puts them next to each other\n"
                "# (crates/jafari-nano/build.rs). Generated by scripts/hot-functions.py; do not edit.\n")
        for title, pats in zip(("startup", "requests"), groups):
            f.write(f"[{title}]\n")
            f.writelines(p + "\n" for p in pats)
    print(f"{a.out}: {len(groups[0])} startup + {len(groups[1])} request patterns", file=sys.stderr)


if __name__ == "__main__":
    main()
