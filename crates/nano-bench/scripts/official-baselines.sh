#!/usr/bin/env bash
# Official Phase 2 baselines for profiles A and B (BENCHMARK_PLAN §5, §7):
#   B-runtime (llama-bench) + runtime through llama-server, run twice (repeat-run CV check),
#   service, cold-start, and B-0 quality on the dev AND test splits.
# Each profile uses its B-0 model from `nano-bench profiles` (A: Qwen3.5-0.8B, B: Qwen3.5-2B).
#
# Quiet host only (loadavg(1m) < 0.5, BENCHMARK_PLAN §5.2): refuses otherwise unless FORCE=1.
#   crates/nano-bench/scripts/official-baselines.sh            # profiles A and B
#   PROFILES="B" crates/nano-bench/scripts/official-baselines.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
export JN_OUT_DIR=${JN_OUT_DIR:-$REPO/target/nano-bench/official-$(date -u +%Y%m%dT%H%M%SZ)}

load=$(cut -d' ' -f1 /proc/loadavg)
if awk -v l="$load" 'BEGIN { exit !(l >= 0.5) }' && [[ "${FORCE:-0}" != 1 ]]; then
  echo "host is not quiet: loadavg(1m)=$load ≥ 0.5 (set FORCE=1 to run anyway; results will be flagged noisy)" >&2
  exit 1
fi

if [[ -z "${NANO_BENCH_BIN:-}" ]]; then
  (cd "$REPO" && CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-2} cargo build --release -p nano-bench --bin nano-bench)
  export NANO_BENCH_BIN=$REPO/target/release/nano-bench
fi

for P in ${PROFILES:-A B}; do
  "$HERE/profile-run.sh" "$P" runtime --label run1
  "$HERE/profile-run.sh" "$P" runtime --label run2 --no-llama-bench
  "$HERE/profile-run.sh" "$P" service
  "$HERE/profile-run.sh" "$P" cold-start --repeats 3
  "$HERE/profile-run.sh" "$P" quality --split dev --split test --label b0
  r1=$(ls -t "$JN_OUT_DIR"/runtime-"$P"-*-run1-*.json | head -1)
  r2=$(ls -t "$JN_OUT_DIR"/runtime-"$P"-*-run2-*.json | head -1)
  echo "== repeat-run comparison, profile $P" >&2
  "$NANO_BENCH_BIN" compare "$r1" "$r2" | tee "$JN_OUT_DIR/compare-runtime-$P.txt" || true
done
echo "results: $JN_OUT_DIR" >&2
