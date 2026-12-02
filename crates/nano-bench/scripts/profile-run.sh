#!/usr/bin/env bash
# Run one nano-bench scenario inside Docker with hardware-profile cgroup limits (TD-018).
#
#   crates/nano-bench/scripts/profile-run.sh <A1|A|B> <scenario> [nano-bench args...]
#   e.g. profile-run.sh B quality --split dev --label smoke
#
# Limits come from `nano-bench profiles` (single source of truth): --cpuset-cpus,
# --memory = --memory-swap (no swap), --network none (llama-server is reached over the
# container's loopback). Results and raw logs land in $JN_OUT_DIR (default
# target/nano-bench). Env: JN_HOME (~/.cache/jafari-nano), JN_BUILD (b12859),
# NANO_BENCH_BIN (skip the cargo build), JN_BENCH_IMAGE.
set -euo pipefail

PROFILE=${1:?usage: profile-run.sh <A1|A|B> <scenario> [args...]}
shift
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
JN_HOME=${JN_HOME:-$HOME/.cache/jafari-nano}
BUILD=${JN_BUILD:-b12859}
IMAGE=${JN_BENCH_IMAGE:-jafari-nano-bench:phase2}
OUT_DIR=${JN_OUT_DIR:-$REPO/target/nano-bench}

if [[ -z "${NANO_BENCH_BIN:-}" ]]; then
  (cd "$REPO" && CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-2} cargo build --release -p nano-bench --bin nano-bench)
  NANO_BENCH_BIN=$REPO/target/release/nano-bench
fi
BIN=$(readlink -f "$NANO_BENCH_BIN")

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  ctx=$(mktemp -d)
  cp "$HERE/docker/Dockerfile" "$ctx/"
  cp -L "$(ldconfig -p | awk '/libgomp\.so\.1 /{print $NF; exit}')" "$ctx/libgomp.so.1"
  docker build -q -t "$IMAGE" "$ctx" >/dev/null
  rm -rf "$ctx"
fi

read -r CPUSET MEM _ <<<"$("$BIN" profiles --get "$PROFILE")"
mkdir -p "$OUT_DIR"
GIT_SHA=$(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)
DIRTY=0
[[ -n "$(git -C "$REPO" status --porcelain --untracked-files=no 2>/dev/null)" ]] && DIRTY=1
# The container only sees its own processes: record host-wide noise here as well.
echo "[profile-run] $PROFILE cpuset=$CPUSET mem=$MEM host loadavg=$(cut -d' ' -f1-3 /proc/loadavg)" \
  "top: $(ps -eo pcpu,comm --sort=-pcpu --no-headers | head -3 | tr -s ' ' | paste -sd ';')" >&2

exec docker run --rm --name "jn-bench-$PROFILE-$$" \
  --cpuset-cpus "$CPUSET" --memory "$MEM" --memory-swap "$MEM" --network none \
  --user "$(id -u):$(id -g)" -w / \
  -v "$JN_HOME:/jn:ro" -v "$BIN:/opt/nano-bench:ro" -v "$REPO/datasets:/datasets:ro" -v "$OUT_DIR:/out" \
  -e JN_PROFILE="$PROFILE" -e JN_OUT_DIR=/out \
  -e JN_RUNTIME_DIR="/jn/runtimes/llama-$BUILD/llama-$BUILD" -e JN_MODELS_DIR=/jn/models \
  -e JN_GIT_SHA="$GIT_SHA" -e JN_GIT_DIRTY="$DIRTY" \
  -e JN_DOCKER_VERSION="$(docker version --format '{{.Server.Version}}' 2>/dev/null || true)" \
  "$IMAGE" /opt/nano-bench "$@"
