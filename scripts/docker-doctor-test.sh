#!/usr/bin/env bash
# Phase 1 exit criterion: `jafari-nano doctor --json` must report the limits of a Docker
# container emulating Profile A / A1 (BENCHMARK_PLAN §2): the cgroup memory limit
# (~2 GiB), the usable cores, the physical cores inside the cpuset, and the class.
#
# Usage: scripts/docker-doctor-test.sh [path/to/jafari-nano]
#   default binary: target/release/jafari-nano (cargo build --release -p jafari-nano)
#   NANO_DOCKER_IMAGE: glibc image to run the host-built binary in (default ubuntu:24.04;
#   it must have a glibc at least as new as the build host's).
#
# The binary is bind-mounted read-only; the container has no network, a read-only root
# filesystem and runs as the calling user. Expected physical cores are computed from the
# host's sysfs topology, so the check is meaningful on any SMT layout.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
BIN=$(realpath "${1:-$ROOT/target/release/jafari-nano}")
IMAGE=${NANO_DOCKER_IMAGE:-ubuntu:24.04}

[ -x "$BIN" ] || { echo "binary not found: $BIN (cargo build --release -p jafari-nano)" >&2; exit 2; }
command -v docker >/dev/null || { echo "docker is not available" >&2; exit 2; }
command -v python3 >/dev/null || { echo "python3 is needed for the assertions" >&2; exit 2; }
docker image inspect "$IMAGE" >/dev/null 2>&1 || docker pull "$IMAGE"

# Physical cores among the given CPUs, from the host topology (distinct sibling sets).
host_physical() {
  local cpus=$1 c
  for c in ${cpus//,/ }; do
    cat "/sys/devices/system/cpu/cpu$c/topology/thread_siblings_list" 2>/dev/null || echo "cpu$c"
  done | sort -u | wc -l
}

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
fail=0

run_case() {
  local name=$1 cpuset=$2 profile=$3
  local ncpu physical rc=0
  ncpu=$(tr ',' '\n' <<<"$cpuset" | wc -l)
  physical=$(host_physical "$cpuset")
  docker run --rm --network none --read-only --tmpfs /tmp \
    --cpuset-cpus="$cpuset" --memory=2g --memory-swap=2g \
    --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -v "$BIN:/usr/local/bin/jafari-nano:ro" --entrypoint /usr/local/bin/jafari-nano \
    "$IMAGE" --json doctor >"$TMP/$name.json" || rc=$?
  if [ "$rc" -gt 1 ]; then
    echo "FAIL $name: doctor exited with $rc" >&2
    cat "$TMP/$name.json" >&2
    fail=1
    return
  fi
  python3 -I - "$TMP/$name.json" "$name" "$cpuset" "$ncpu" "$physical" "$profile" <<'PY' || fail=1
import json, sys
path, name, cpuset, ncpu, physical, profile = sys.argv[1:]
ncpu, physical = int(ncpu), int(physical)
d = json.load(open(path))
r, s = d["resources"], d["resources"]["snapshot"]
cg = r["cgroup"] or {}
GIB = 1024 ** 3
limit = cg.get("memory_max_bytes")
checks = [
    ("cgroup detected", bool(cg), cg.get("version")),
    ("cgroup memory.max ~2 GiB", limit is not None and abs(limit - 2 * GIB) <= 0.02 * GIB, limit),
    ("snapshot.ram_limit_bytes = memory.max", s["ram_limit_bytes"] == limit, s["ram_limit_bytes"]),
    ("ram_available <= limit", s["ram_available_bytes"] <= (limit or 0), s["ram_available_bytes"]),
    (f"affinity = {ncpu} CPUs", s["affinity_cores"] == ncpu, s["affinity_cores"]),
    (f"usable cores = {ncpu}", abs(d["usable_cores"] - ncpu) < 1e-6, d["usable_cores"]),
    (f"physical cores = {physical} (host topology)", s["physical_cores"] == physical, s["physical_cores"]),
    (f"default threads = {min(physical, ncpu)}", d["default_threads"] == min(physical, ncpu), d["default_threads"]),
    (f"hardware profile {profile}", d["profile"]["detected"] == profile, d["profile"]["detected"]),
    ("container = docker", r["os"]["container"] == "docker", r["os"]["container"]),
]
bad = [c for c in checks if not c[1]]
for label, ok, value in checks:
    print(f"  [{'ok' if ok else 'FAIL'}] {name}: {label} (got {value})")
print(f"  {name}: cpuset={cpuset} limit={limit} usable={d['usable_cores']} physical={s['physical_cores']} "
      f"profile={d['profile']['detected']} checks: {d['summary']}")
sys.exit(1 if bad else 0)
PY
}

NCPU=$(nproc --all)
echo "image: $IMAGE, binary: $BIN, host CPUs: $NCPU"
[ "$NCPU" -ge 2 ] || { echo "need at least 2 host CPUs" >&2; exit 2; }
run_case A-0,1 0,1 A
if [ "$NCPU" -ge 3 ]; then run_case A-0,2 0,2 A; fi
run_case A1-0 0 A1

if [ "$fail" -ne 0 ]; then
  echo "docker doctor test: FAILED" >&2
  exit 1
fi
echo "docker doctor test: passed"
