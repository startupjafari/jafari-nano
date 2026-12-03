#!/usr/bin/env bash
# End-to-end: the whole daemon (router + algorithmic + knowledge + Qwen3.5-0.8B via llama-server)
# inside Docker with Profile A limits (cpuset 0,2 = 2 vCPU, memory = memory-swap = 2 GiB).
# Measures cgroup memory.peak / cpu.stat for the whole container (daemon + llama-server).
set -uo pipefail
# Usage: scripts/profile-a-e2e.sh   (after `cargo build --release -p jafari-nano`)
# Env: JN_HOME (~/.cache/jafari-nano: runtimes/, models/, embedders/), OUT (target/profile-a-e2e),
#      JN_BENCH_IMAGE (jafari-nano-bench:phase2, built by crates/nano-bench/scripts/profile-run.sh),
#      COLD=1 evicts the model file from the page cache first (no root needed).
REPO=$(cd "$(dirname "$0")/.." && pwd)
JN_HOME=${JN_HOME:-$HOME/.cache/jafari-nano}
OUT=${OUT:-$REPO/target/profile-a-e2e}
IMAGE=${JN_BENCH_IMAGE:-jafari-nano-bench:phase2}
MODEL=${MODEL:-Qwen3.5-0.8B-Q4_K_M.gguf}
[[ "${COLD:-0}" == 1 ]] && dd if="$JN_HOME/models/$MODEL" iflag=nocache count=0 status=none
rm -rf "$OUT"; mkdir -p "$OUT/data" "$OUT/config"
BIN=$(readlink -f "$REPO/target/release/jafari-nano")
NAME=jn-e2e-A-$$
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
X() { docker exec "$NAME" "$@"; }

docker run -d --name "$NAME" --cpuset-cpus 0,2 --memory 2g --memory-swap 2g --network none \
  --user "$(id -u):$(id -g)" -w / \
  -v "$JN_HOME:/home/jn/.cache/jafari-nano:ro" -v "$BIN:/opt/jafari-nano:ro" -v "$OUT:/out" \
  -e HOME=/home/jn -e XDG_CONFIG_HOME=/out/config \
  -e JAFARI_NANO_ENGINE__DATA_DIR=/out/data \
  -e JAFARI_NANO_INFERENCE__SAMPLING=greedy \
  -e JAFARI_NANO_INFERENCE__RUNTIME_DIR=/home/jn/.cache/jafari-nano/runtimes \
  -e JAFARI_NANO_INFERENCE__MODELS_DIR=/home/jn/.cache/jafari-nano/models \
  "$IMAGE" sleep infinity >/dev/null || { log "docker run failed"; exit 1; }
trap 'docker rm -f "$NAME" >/dev/null 2>&1' EXIT

X /opt/jafari-nano --json doctor >"$OUT/doctor.json" 2>"$OUT/doctor.err"
log "doctor exit=$? profile=$(python3 -c "import json;d=json.load(open('$OUT/doctor.json'));print([c.get('summary') for c in d.get('checks',[]) if c.get('id')=='profile'])" 2>/dev/null)"
X /opt/jafari-nano --json models add "/home/jn/.cache/jafari-nano/models/$MODEL" \
  --mode in-place --tier small --id qwen3.5-0.8b >"$OUT/add.json" 2>&1
log "models add exit=$?"
docker exec -d "$NAME" sh -c '/opt/jafari-nano serve >/out/serve.log 2>&1'
for _ in $(seq 1 100); do [[ -f "$OUT/data/daemon.json" ]] && break; sleep 0.2; done
log "daemon: $(tr -d '\n ' <"$OUT/data/daemon.json" 2>/dev/null | cut -c1-120)"
X cat /sys/fs/cgroup/memory.current >"$OUT/mem-idle.txt"
pid=$(python3 -c "import json;print(json.load(open('$OUT/data/daemon.json'))['pid'])")
X grep -E "VmRSS|VmHWM" "/proc/$pid/status" >"$OUT/daemon-rss-idle.txt"
log "idle: cgroup memory.current $(cat "$OUT/mem-idle.txt") B; daemon $(tr '\n' ' ' <"$OUT/daemon-rss-idle.txt")"

i=0
while IFS= read -r q; do
  i=$((i + 1))
  X /opt/jafari-nano --json run "$q" >"$OUT/run-$i.json" 2>"$OUT/run-$i.err"
  rc=$?
  log "run $i exit=$rc $(python3 -c "
import json
try:
    d=json.load(open('$OUT/run-$i.json'))
    p=d.get('provenance',{}); s=d.get('stats',{})
    print(repr(d.get('text','')[:60]), p.get('route'), p.get('executor'), p.get('model'), 'cpu_ms', s.get('cpu_ms'), 'total_ms', round(s.get('total_ms') or 0))
except Exception as e: print('parse error', e)
")"
done <<'EOF'
Сколько будет 17% от 2450?
Какой день недели будет 1 марта 2027 года?
Переведи 5 миль в километры.
Переведи на английский: Кошка спит на диване.
Кратко объясни, что такое фотосинтез, в двух предложениях.
Классифицируй тональность отзыва как positive или negative: «Доставка опоздала на неделю, больше не закажу».
Сколько будет 17% от 2450?
EOF

printf '# Отпуск\n\nКаждый сотрудник имеет право на 24 календарных дня оплачиваемого отпуска в году.\n' >"$OUT/policy.md"
X /opt/jafari-nano --json knowledge add /out/policy.md >"$OUT/kn-add.json" 2>&1
log "knowledge add exit=$?"
X /opt/jafari-nano --json knowledge search "сколько дней отпуска" >"$OUT/kn-search.json" 2>&1
log "knowledge search exit=$? hits=$(python3 -c "import json;d=json.load(open('$OUT/kn-search.json'));print(len(d.get('hits',[])), d.get('mode'))" 2>/dev/null)"

X cat /sys/fs/cgroup/memory.peak >"$OUT/mem-peak.txt"
X cat /sys/fs/cgroup/memory.current >"$OUT/mem-end.txt"
X cat /sys/fs/cgroup/memory.events >"$OUT/mem-events.txt"
X cat /sys/fs/cgroup/cpu.stat >"$OUT/cpu.stat"
X grep -E "VmRSS|VmHWM" "/proc/$pid/status" >"$OUT/daemon-rss-end.txt"
X /opt/jafari-nano --json status >"$OUT/status.json" 2>&1
log "peak: cgroup memory.peak $(cat "$OUT/mem-peak.txt") B ($(($(cat "$OUT/mem-peak.txt") / 1048576)) MiB); end $(($(cat "$OUT/mem-end.txt") / 1048576)) MiB; oom: $(grep -E '^oom' "$OUT/mem-events.txt" | tr '\n' ' '); daemon $(tr '\n' ' ' <"$OUT/daemon-rss-end.txt")"
log "cpu.stat: $(tr '\n' ' ' <"$OUT/cpu.stat")"
X /opt/jafari-nano stop >"$OUT/stop.txt" 2>&1
log "stop exit=$? $(cat "$OUT/stop.txt")"
log "DONE-A"
