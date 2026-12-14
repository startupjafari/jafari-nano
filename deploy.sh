#!/usr/bin/env bash
# Jafari Nano: the single entry point for running, stopping, switching versions and
# installing on a server. `./deploy.sh help` lists the commands.
#
# Components: api (default) = `jafari-nano serve` as a background daemon managed by this
# script; desktop = the Tauri 2 app in desktop/ (dev mode, needs a display).
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$ROOT"

# Settings precedence: the defaults below < deploy.env < environment variables.
_env_overrides=""
if _names=$(compgen -v DEPLOY_); then
  # shellcheck disable=SC2086
  _env_overrides=$(declare -p $_names)
fi
if [[ -f "$ROOT/deploy.env" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT/deploy.env"
fi
eval "$_env_overrides"
unset _env_overrides _names

# ---------------------------------------------------------------------------------------
# Defaults (every variable is documented in deploy.env.example)
# ---------------------------------------------------------------------------------------
: "${DEPLOY_STATE_DIR:=.deploy}"            # pids/, logs/, data/, seed/, state
: "${DEPLOY_PORT_API:=8690}"                # jafari-nano serve
: "${DEPLOY_PORT_DESKTOP:=1430}"            # Vite dev server of the desktop app
: "${DEPLOY_API_BIND:=127.0.0.1}"           # non-loopback needs api.allow_external + require_auth
: "${DEPLOY_DATA_DIR:=}"                    # empty = $DEPLOY_STATE_DIR/data
: "${DEPLOY_CONFIG_FILE:=}"                 # empty = jafari-nano's own default config path
: "${DEPLOY_RELEASE:=1}"                    # 1 = cargo --release, 0 = debug build
: "${DEPLOY_SKIP_BUILD:=0}"                 # 1 = never build, use the existing binary
: "${DEPLOY_START_TIMEOUT:=60}"             # seconds to wait for /health
: "${DEPLOY_API_KEY:=}"                     # only when api.require_auth = true (seed/unseed)
: "${DEPLOY_MODEL_TIER:=small}"             # `model add` default tier: small|standard|deep
: "${DEPLOY_HOST:=}"                        # ssh target for `server`, e.g. nano@203.0.113.10
: "${DEPLOY_SSH_OPTS:=}"                    # extra ssh/scp options, e.g. "-p 2222"
: "${DEPLOY_SERVER_RUNTIME:=1}"             # 1 = `server install` also installs llama.cpp
: "${DEPLOY_BACKUP_MODELS:=0}"              # 1 = `server backup` includes models/ and runtimes/
: "${DEPLOY_DRY_RUN:=0}"                    # 1 = print desktop/server commands instead of running
: "${DEPLOY_TEST_DOCKER:=1}"                # `test`: doctor in Profile A/A1 containers (CI job)
: "${DEPLOY_TEST_DENY:=1}"                  # `test`: cargo deny (when installed)
: "${DEPLOY_TEST_GATES:=0}"                 # `test`: quality gates, ci profile (slow, ~1 h)
: "${DEPLOY_TEST_DESKTOP:=0}"               # `test`: desktop typecheck, lint, unit and e2e tests

# Pinned llama.cpp runtime (TD-002). SHA-256 from the GitHub release asset digests.
LLAMA_BUILD=b12859
LLAMA_URL_BASE="https://github.com/ggml-org/llama.cpp/releases/download/$LLAMA_BUILD"
LLAMA_SHA256_UBUNTU_X64=a004673e64cf0a3233051fecad49189ae41d4448f47d80058aed58a675e63e84
LLAMA_SHA256_UBUNTU_ARM64=648f6f3b93323196db82eacd9739a323e85663f97fb5989d004589da1003477a
LLAMA_SHA256_MACOS_ARM64=9b707737264d11dc6dac579734dc69549a893783a478f0e18f799dc79a4be6c4
LLAMA_SHA256_MACOS_X64=57a4c7863db018f51340f5e23ec59dfc47c9faf36ba096eae7c6208d272e6799

COMPONENTS="api desktop"
DEFAULT_COMPONENT=api
SERVER_UNIT=jafari-nano.service

[[ "$DEPLOY_STATE_DIR" == /* ]] || DEPLOY_STATE_DIR="$ROOT/$DEPLOY_STATE_DIR"
[[ -n "$DEPLOY_DATA_DIR" ]] || DEPLOY_DATA_DIR="$DEPLOY_STATE_DIR/data"
[[ "$DEPLOY_DATA_DIR" == /* ]] || DEPLOY_DATA_DIR="$ROOT/$DEPLOY_DATA_DIR"
if [[ -n "$DEPLOY_CONFIG_FILE" && "$DEPLOY_CONFIG_FILE" != /* ]]; then
  DEPLOY_CONFIG_FILE="$ROOT/$DEPLOY_CONFIG_FILE"
fi
STATE="$DEPLOY_STATE_DIR"
TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/target}"
[[ "$TARGET_DIR" == /* ]] || TARGET_DIR="$ROOT/$TARGET_DIR"
if [[ "$DEPLOY_RELEASE" == 1 ]]; then PROFILE_DIR=release; else PROFILE_DIR=debug; fi
BIN="$TARGET_DIR/$PROFILE_DIR/jafari-nano"
CLIENT_HOST="$DEPLOY_API_BIND"
[[ "$CLIENT_HOST" == 0.0.0.0 || "$CLIENT_HOST" == "::" ]] && CLIENT_HOST=127.0.0.1
[[ "$CLIENT_HOST" == *:* ]] && CLIENT_HOST="[$CLIENT_HOST]"
API_URL="http://$CLIENT_HOST:$DEPLOY_PORT_API"

# ---------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------
say() { printf '%s\n' "$*"; }
warn() { printf 'warning: %s\n' "$*" >&2; }
die() { printf 'error: %s\n' "$1" >&2; exit "${2:-1}"; }
row() { printf '%-9s %-9s %s\n' "$1" "$2" "${3:--}"; }
have() { command -v "$1" >/dev/null 2>&1; }

# Print a command instead of running it when DEPLOY_DRY_RUN=1.
run() {
  if [[ "$DEPLOY_DRY_RUN" == 1 ]]; then
    printf '+'; printf ' %q' "$@"; printf '\n'
  else
    "$@"
  fi
}

# Run "$@" with a script on stdin (ssh host bash -s), or print both in dry-run mode.
run_script() {
  local script=$1; shift
  if [[ "$DEPLOY_DRY_RUN" == 1 ]]; then
    printf '+'; printf ' %q' "$@"; printf " <<'SCRIPT'\n%s\nSCRIPT\n" "$script"
  else
    "$@" <<<"$script"
  fi
}

confirm() { # confirm "question" yes_flag
  [[ "$2" == 1 ]] && return 0
  [[ -t 0 ]] || die "$1 Refusing without a terminal: pass --yes." 2
  local answer
  read -r -p "$1 [y/N] " answer
  [[ "$answer" == [yY] || "$answer" == [yY][eE][sS] ]]
}

check_component() {
  [[ " $COMPONENTS " == *" $1 "* ]] || die "unknown component '$1' (components: $COMPONENTS)" 2
}

# The jafari-nano CLI pinned to the deploy-managed data dir (and config, if set).
nano() {
  local args=()
  [[ -n "$DEPLOY_CONFIG_FILE" ]] && args+=(--config "$DEPLOY_CONFIG_FILE")
  JAFARI_NANO_ENGINE__DATA_DIR="$DEPLOY_DATA_DIR" "$BIN" "${args[@]}" "$@"
}

port_busy() { (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }

pid_alive() { [[ -n "$1" ]] && kill -0 "$1" 2>/dev/null; }

# pid from a pid file, only if that process is still the one this script started.
our_pid() { # our_pid name pattern
  local f="$STATE/pids/$1.pid" pid cmd
  [[ -f "$f" ]] || return 1
  pid=$(<"$f")
  if pid_alive "$pid" && cmd=$(ps -o command= -p "$pid" 2>/dev/null) && [[ "$cmd" == *$2* ]]; then
    printf '%s' "$pid"
    return 0
  fi
  rm -f "$f"
  return 1
}

need_python() { have python3 || die "python3 is required for '$1'" 1; }

ensure_dirs() { mkdir -p "$STATE/pids" "$STATE/logs" "$DEPLOY_DATA_DIR"; }

# Effective jafari-nano settings as shell assignments (NANO_DATA_DIR, NANO_MODELS_DIR,
# NANO_RUNTIME_DIR, NANO_REQUIRE_AUTH, NANO_CORS_JSON, NANO_CONFIG_PATH).
nano_settings() {
  need_python config
  local json
  json=$(nano --json config show) || die "jafari-nano config show failed (invalid config?)" 1
  python3 -I -c '
import json, shlex, sys
d = json.loads(sys.stdin.read())
c, der = d["config"], d["derived"]
out = {
    "NANO_DATA_DIR": der["data_dir"],
    "NANO_MODELS_DIR": der["models_dir"],
    "NANO_RUNTIME_DIR": der["runtime_dir"],
    "NANO_REQUIRE_AUTH": "1" if c["api"].get("require_auth") else "0",
    "NANO_CORS_JSON": json.dumps(c["api"].get("cors_origins") or []),
    "NANO_CONFIG_PATH": d.get("file") or "(none: built-in defaults)",
}
for k, v in out.items():
    print(f"{k}={shlex.quote(str(v))}")
' <<<"$json"
}

load_settings() {
  local s
  s=$(nano_settings) || exit 1
  eval "$s"
}

# ---------------------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------------------
build_api() {
  if [[ "$DEPLOY_SKIP_BUILD" == 1 ]]; then
    [[ -x "$BIN" ]] || die "DEPLOY_SKIP_BUILD=1 but there is no binary at $BIN" 1
    return 0
  fi
  have cargo || die "cargo not found (install rustup; rust-toolchain.toml picks the version)" 1
  local flags=(-p jafari-nano --locked)
  [[ "$DEPLOY_RELEASE" == 1 ]] && flags+=(--release)
  say "building jafari-nano ($PROFILE_DIR)..."
  cargo build "${flags[@]}"
}

need_bin() {
  if [[ ! -x "$BIN" ]]; then
    build_api
  fi
}

# Node from desktop/.nvmrc via nvm, then pnpm.
use_node() {
  export NVM_DIR="${NVM_DIR:-$HOME/.nvm}"
  if [[ -s "$NVM_DIR/nvm.sh" ]]; then
    set +u
    # shellcheck disable=SC1091
    source "$NVM_DIR/nvm.sh" --no-use
    (cd "$ROOT/desktop" && nvm use >/dev/null 2>&1) || (cd "$ROOT/desktop" && nvm install)
    cd "$ROOT/desktop" && nvm use >/dev/null && cd "$ROOT"
    set -u
  elif ! have node; then
    die "Node $(<"$ROOT/desktop/.nvmrc") is needed for the desktop: install nvm (https://github.com/nvm-sh/nvm)" 1
  fi
  PNPM=(pnpm)
  have pnpm || PNPM=(corepack pnpm)
}

desktop_deps() {
  use_node
  local stamp="$ROOT/desktop/node_modules/.modules.yaml"
  if [[ ! -f "$stamp" || "$ROOT/desktop/pnpm-lock.yaml" -nt "$stamp" ]]; then
    (cd "$ROOT/desktop" && run "${PNPM[@]}" install --frozen-lockfile)
  fi
}

build_desktop() {
  build_api
  desktop_deps
  (cd "$ROOT/desktop" && run "${PNPM[@]}" tauri build)
}

# ---------------------------------------------------------------------------------------
# api component
# ---------------------------------------------------------------------------------------
api_line() {
  local pid
  if pid=$(our_pid api "jafari-nano"); then
    local details="pid $pid"
    if [[ -x "$BIN" ]] && have python3; then
      details=$(api_details "$pid") || true
    fi
    row api running "$API_URL  $details"
    return 0
  fi
  row api stopped "$API_URL"
  return 1
}

# "pid N, models=K, runtime=ok|missing, auth=off|api key" from the running daemon.
api_details() {
  local status models
  status=$(nano --json status 2>/dev/null) || true
  models=$(nano --json models list 2>/dev/null) || true
  python3 -I -c '
import json, sys
pid, status, models = sys.argv[1], sys.argv[2], sys.argv[3]
parts = ["pid " + pid]
try:
    m = json.loads(models).get("models", [])
    parts.append("models=%d%s" % (len(m), "" if m else " (Algorithmic Engine only)"))
except Exception:
    pass
try:
    s = json.loads(status)
    notes = (s.get("ready") or {}).get("notes") or []
    parts.append("runtime=" + ("missing" if any("runtime" in n for n in notes) else "ok"))
    parts.append("auth=" + ("api key" if (s.get("daemon") or {}).get("auth_required") else "off"))
except Exception:
    pass
print(", ".join(parts))
' "$1" "$status" "$models"
}

api_up() {
  local pid
  if pid=$(our_pid api "jafari-nano"); then
    api_line
    return 0
  fi
  build_api
  ensure_dirs
  local st
  if st=$(nano --json status 2>/dev/null) && [[ "$st" == *'"running": true'* ]]; then
    die "a jafari-nano daemon not started by deploy.sh already runs for $DEPLOY_DATA_DIR (stop it with: ./deploy.sh cli stop)" 1
  fi
  port_busy "$DEPLOY_PORT_API" && die "port $DEPLOY_PORT_API is busy: set DEPLOY_PORT_API or stop the other process" 1

  # The desktop webview is a cross-origin client: allow its origins on top of the config.
  local cors
  load_settings
  cors=$(python3 -I -c '
import json, sys
o = json.loads(sys.argv[1])
p = sys.argv[2]
for x in ["tauri://localhost", "http://tauri.localhost", f"http://localhost:{p}", f"http://127.0.0.1:{p}"]:
    if x not in o:
        o.append(x)
print("[" + ", ".join(json.dumps(x) for x in o) + "]")
' "$NANO_CORS_JSON" "$DEPLOY_PORT_DESKTOP")

  local log="$STATE/logs/api.log" args=()
  [[ -n "$DEPLOY_CONFIG_FILE" ]] && args+=(--config "$DEPLOY_CONFIG_FILE")
  printf '\n=== %s up (%s)\n' "$(date -u +%FT%TZ)" "$(git -C "$ROOT" describe --always --dirty 2>/dev/null || echo unknown)" >>"$log"
  JAFARI_NANO_ENGINE__DATA_DIR="$DEPLOY_DATA_DIR" JAFARI_NANO_API__CORS_ORIGINS="$cors" \
    nohup "$BIN" "${args[@]}" serve --bind "$DEPLOY_API_BIND" --port "$DEPLOY_PORT_API" >>"$log" 2>&1 </dev/null &
  pid=$!
  echo "$pid" >"$STATE/pids/api.pid"

  local deadline=$((SECONDS + DEPLOY_START_TIMEOUT))
  until curl -fsS -o /dev/null --max-time 2 "$API_URL/health" 2>/dev/null; do
    if ! pid_alive "$pid"; then
      rm -f "$STATE/pids/api.pid"
      tail -n 20 "$log" >&2
      die "jafari-nano serve exited during start (log: $log)" 1
    fi
    if ((SECONDS >= deadline)); then
      die "no answer from $API_URL/health after ${DEPLOY_START_TIMEOUT}s (log: $log)" 1
    fi
    sleep 0.3
  done
  api_line
}

stop_pid() { # stop_pid name pid group(0/1)
  local name=$1 pid=$2 group=$3 target=$2
  [[ "$group" == 1 ]] && target="-$pid"
  kill -TERM -- "$target" 2>/dev/null || true
  local i
  for ((i = 0; i < 90; i++)); do # 45 s: drain (10 s) + engine stop + unload
    pid_alive "$pid" || break
    sleep 0.5
  done
  if pid_alive "$pid"; then
    warn "$name did not stop in 45 s, killing it"
    kill -KILL -- "$target" 2>/dev/null || true
  fi
  rm -f "$STATE/pids/$name.pid"
}

api_down() {
  local pid
  if pid=$(our_pid api "jafari-nano"); then
    stop_pid api "$pid" 0
    row api stopped "$API_URL"
  else
    row api stopped "$API_URL  (nothing started by deploy.sh)"
  fi
}

# ---------------------------------------------------------------------------------------
# desktop component
# ---------------------------------------------------------------------------------------
DESKTOP_URL="http://localhost:$DEPLOY_PORT_DESKTOP"

desktop_line() {
  local pid
  if pid=$(our_pid desktop "tauri"); then
    row desktop running "$DESKTOP_URL  pid $pid (window; API $API_URL)"
    return 0
  fi
  row desktop stopped "$DESKTOP_URL"
  return 1
}

desktop_up() {
  local pid
  if pid=$(our_pid desktop "tauri"); then
    desktop_line
    return 0
  fi
  [[ "$DEPLOY_DRY_RUN" == 1 ]] || [[ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]] || [[ "$(uname -s)" == Darwin ]] ||
    die "the desktop needs a graphical session (DISPLAY/WAYLAND_DISPLAY is not set)" 1
  if [[ "$DEPLOY_DRY_RUN" == 1 ]]; then
    say "# dry run: the api would be started first (./deploy.sh up api)"
  else
    api_up
  fi
  desktop_deps
  port_busy "$DEPLOY_PORT_DESKTOP" && die "port $DEPLOY_PORT_DESKTOP is busy: set DEPLOY_PORT_DESKTOP" 1
  ensure_dirs
  local tauri_cfg log="$STATE/logs/desktop.log"
  tauri_cfg=$(printf '{"build":{"devUrl":"%s","beforeDevCommand":"pnpm dev --port %s"}}' \
    "$DESKTOP_URL" "$DEPLOY_PORT_DESKTOP")
  local env_args=(env "JAFARI_NANO_ENGINE__DATA_DIR=$DEPLOY_DATA_DIR" "JAFARI_NANO_API__PORT=$DEPLOY_PORT_API"
    "JAFARI_NANO_BIN=$BIN")
  local cmd=("${env_args[@]}" "${PNPM[@]}" tauri dev --config "$tauri_cfg")
  if [[ "$DEPLOY_DRY_RUN" == 1 ]]; then
    (cd "$ROOT/desktop" && run "${cmd[@]}")
    return 0
  fi
  local setsid=()
  have setsid && setsid=(setsid)
  (cd "$ROOT/desktop" && exec "${setsid[@]}" nohup "${cmd[@]}" >>"$log" 2>&1 </dev/null) &
  pid=$!
  echo "$pid" >"$STATE/pids/desktop.pid"
  local deadline=$((SECONDS + 120))
  until port_busy "$DEPLOY_PORT_DESKTOP"; do
    pid_alive "$pid" || { rm -f "$STATE/pids/desktop.pid"; tail -n 20 "$log" >&2; die "desktop dev exited (log: $log)" 1; }
    ((SECONDS < deadline)) || break
    sleep 0.5
  done
  say "desktop: the first build of src-tauri can take several minutes; follow it with ./deploy.sh logs desktop"
  desktop_line || true
}

desktop_down() {
  local pid
  if pid=$(our_pid desktop "tauri"); then
    local group=0
    [[ "$(ps -o pgid= -p "$pid" | tr -d ' ')" == "$pid" ]] && group=1
    stop_pid desktop "$pid" "$group"
    row desktop stopped "$DESKTOP_URL"
  else
    row desktop stopped "$DESKTOP_URL  (nothing started by deploy.sh)"
  fi
}

# ---------------------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------------------
cmd_help() {
  cat <<EOF
Jafari Nano: ./deploy.sh <command> [component] [options]

Components: api (default): jafari-nano serve on $API_URL, data in $DEPLOY_DATA_DIR
            desktop: Tauri app in dev mode (starts the api first), Vite on $DESKTOP_URL

  help                          this list
  doctor                        tools and versions, free ports, llama.cpp runtime, registered models
  up [component]                build if needed and start in the background
  down [component]              stop what deploy.sh started (all components without an argument); data stays
  restart [component]           down + up
  status                        name, state, address; exit 1 if the api is not running
  logs [component] [--no-follow] tail the log (follows by default)
  reset [component] [--yes]     down + delete local data (api: the data dir, seed ledger)
  build [api|desktop]           cargo build -p jafari-nano (desktop: tauri bundles)
  test                          what CI runs: fmt, clippy, tests, doctor in Docker, cargo deny
  switch <ref> | switch -       clean tree required: down, git switch, build, up; '-' = previous ref
  config                        effective settings: ports, directories (secrets hidden)
  seed [api]                    load the demo knowledge base from seed.json (safe to repeat)
  unseed [api] [--yes]          remove exactly what seed created; your own documents stay
  server <action> [--host H]    ssh to a Linux host (DEPLOY_HOST): systemd user service
         install                binary + unit + config template, llama.cpp runtime, enable
         update [ref|version]   new binary (built from ref), restart, roll back if unhealthy
         status | logs [--no-follow] | down | backup

Project commands:
  runtime                       download llama.cpp $LLAMA_BUILD (SHA-256 checked) into the runtime dir
  model add <file.gguf|url> [jafari-nano models add options]   default: --tier $DEPLOY_MODEL_TIER
  model list | model remove <id>
  cli <args...>                 run jafari-nano against the deploy-managed data dir, e.g. cli chat

Settings: deploy.env (see deploy.env.example), then DEPLOY_* environment variables.
DEPLOY_DRY_RUN=1 prints the desktop and server commands instead of running them.
Exit codes: 0 ok, 1 failure / not running, 2 invalid call or not applicable.
EOF
}

cmd_doctor() {
  local fail=0
  check_tool() { # check_tool name required(1/0) why
    if have "$1"; then
      local v
      v=$("$1" --version 2>/dev/null | head -n 1) || v="present"
      row "[ ok ]" "$1" "${v:0:60}"
    elif [[ "$2" == 1 ]]; then
      row "[fail]" "$1" "missing: $3"
      fail=1
    else
      row "[warn]" "$1" "missing: $3"
    fi
  }
  say "tools"
  check_tool git 1 "switch, build info"
  check_tool cargo 1 "builds jafari-nano (rustup installs the toolchain from rust-toolchain.toml)"
  check_tool curl 1 "health checks, runtime/model downloads"
  check_tool python3 1 "status details, config, seed"
  check_tool tar 1 "runtime unpacking, server backup"
  if have sha256sum || have shasum; then row "[ ok ]" sha256 "runtime checksum"; else row "[fail]" sha256 "sha256sum/shasum missing"; fail=1; fi
  check_tool ssh 0 "only for ./deploy.sh server"
  check_tool docker 0 "only for ./deploy.sh test (doctor in Profile A containers)"
  if [[ -s "${NVM_DIR:-$HOME/.nvm}/nvm.sh" ]]; then
    row "[ ok ]" nvm "Node $(<"$ROOT/desktop/.nvmrc") for the desktop is selected from desktop/.nvmrc"
  else
    check_tool node 0 "only for the desktop (Node $(<"$ROOT/desktop/.nvmrc"), via nvm)"
  fi

  say "ports"
  local pid
  if our_pid api "jafari-nano" >/dev/null; then
    row "[ ok ]" api "$DEPLOY_PORT_API used by the api deploy.sh started"
  elif port_busy "$DEPLOY_PORT_API"; then
    row "[fail]" api "$DEPLOY_PORT_API is busy (another process; set DEPLOY_PORT_API)"
    fail=1
  else
    row "[ ok ]" api "$DEPLOY_PORT_API free"
  fi
  if pid=$(our_pid desktop "tauri"); then
    row "[ ok ]" desktop "$DEPLOY_PORT_DESKTOP used by the desktop deploy.sh started (pid $pid)"
  elif port_busy "$DEPLOY_PORT_DESKTOP"; then
    row "[warn]" desktop "$DEPLOY_PORT_DESKTOP is busy (set DEPLOY_PORT_DESKTOP)"
  else
    row "[ ok ]" desktop "$DEPLOY_PORT_DESKTOP free"
  fi

  say "jafari-nano"
  if [[ ! -x "$BIN" ]]; then
    row "[warn]" binary "not built yet ($BIN): ./deploy.sh build"
  else
    row "[ ok ]" binary "$BIN ($("$BIN" --version 2>/dev/null))"
    load_settings
    if compgen -G "$NANO_RUNTIME_DIR/llama-*/*/llama-server" >/dev/null || compgen -G "$NANO_RUNTIME_DIR/*/llama-server" >/dev/null; then
      row "[ ok ]" runtime "llama.cpp in $NANO_RUNTIME_DIR"
    else
      row "[warn]" runtime "no llama.cpp in $NANO_RUNTIME_DIR: ./deploy.sh runtime"
    fi
    local n
    n=$(nano --json models list 2>/dev/null | python3 -I -c 'import json,sys; print(len(json.load(sys.stdin).get("models", [])))' 2>/dev/null) || n="?"
    if [[ "$n" == 0 ]]; then
      row "[warn]" models "NO MODEL REGISTERED: only the Algorithmic Engine answers (arithmetic, dates, units,"
      row "" "" "JSON, regex...); chat and knowledge answers need a GGUF: ./deploy.sh model add <file.gguf|url>"
    else
      row "[ ok ]" models "$n registered"
    fi
    say "jafari-nano doctor"
    nano doctor | sed 's/^/  /' || true
  fi
  return "$fail"
}

cmd_up() {
  local c=${1:-$DEFAULT_COMPONENT}
  check_component "$c"
  case "$c" in
    api) api_up ;;
    desktop) desktop_up ;;
  esac
}

cmd_down() {
  if [[ -n "${1:-}" ]]; then
    check_component "$1"
    case "$1" in
      api) api_down ;;
      desktop) desktop_down ;;
    esac
  else
    desktop_down
    api_down
  fi
}

cmd_status() {
  local rc=0
  api_line || rc=1
  if ! desktop_line && [[ -f "$STATE/pids/desktop.pid" ]]; then rc=1; fi
  return "$rc"
}

cmd_logs() {
  local c="" follow=1 a
  for a in "$@"; do
    case "$a" in
      --no-follow) follow=0 ;;
      -f | --follow) follow=1 ;;
      *) c=$a ;;
    esac
  done
  c=${c:-$DEFAULT_COMPONENT}
  check_component "$c"
  local log="$STATE/logs/$c.log"
  [[ -f "$log" ]] || die "no log yet: $log (start it with ./deploy.sh up $c)" 1
  if [[ "$follow" == 1 ]]; then tail -n 100 -F "$log"; else tail -n 100 "$log"; fi
}

cmd_reset() {
  local c="" yes=0 a
  for a in "$@"; do
    case "$a" in
      --yes | -y) yes=1 ;;
      *) check_component "$a"; c=$a ;;
    esac
  done
  local targets=${c:-$COMPONENTS}
  if [[ " $targets " == *" api "* ]]; then
    case "$DEPLOY_DATA_DIR" in
      / | "$HOME" | "$HOME/" | "$ROOT" | "") die "refusing to delete DEPLOY_DATA_DIR=$DEPLOY_DATA_DIR" 2 ;;
    esac
    confirm "Delete the api data dir $DEPLOY_DATA_DIR (knowledge base, registered models, keys, cache)?" "$yes" ||
      die "cancelled" 1
  fi
  local t
  for t in $targets; do
    case "$t" in
      api)
        api_down
        rm -rf -- "$DEPLOY_DATA_DIR" "$STATE/seed/api.json" "$STATE/logs/api.log"
        row api reset "$DEPLOY_DATA_DIR deleted"
        ;;
      desktop)
        desktop_down
        rm -f -- "$STATE/logs/desktop.log"
        row desktop reset "no local data of its own (log removed)"
        ;;
    esac
  done
}

cmd_build() {
  local c=${1:-$DEFAULT_COMPONENT}
  check_component "$c"
  case "$c" in
    api) build_api && say "built: $BIN" ;;
    desktop) build_desktop ;;
  esac
}

cmd_test() {
  have cargo || die "cargo not found" 1
  say "== cargo fmt"; cargo fmt --all --check
  say "== cargo clippy"; cargo clippy --workspace --all-targets --all-features --locked -- -D warnings
  say "== cargo test"; cargo test --workspace --locked
  if [[ "$DEPLOY_TEST_DOCKER" == 1 ]]; then
    if have docker && docker info >/dev/null 2>&1; then
      say "== doctor in Profile A/A1 containers"
      cargo build --release -p jafari-nano --locked
      "$ROOT/scripts/docker-doctor-test.sh" "$TARGET_DIR/release/jafari-nano"
    else
      warn "docker is not available: skipping the doctor-in-docker check (DEPLOY_TEST_DOCKER=0 to silence)"
    fi
  fi
  if [[ "$DEPLOY_TEST_DENY" == 1 ]]; then
    if have cargo-deny; then
      say "== cargo deny"; cargo deny check advisories bans licenses sources
    else
      warn "cargo-deny is not installed: skipping (cargo install cargo-deny, or DEPLOY_TEST_DENY=0)"
    fi
  fi
  if [[ "$DEPLOY_TEST_GATES" == 1 ]]; then
    say "== quality gates (ci profile)"
    cargo build --release --locked -p nano-bench --bin nano-bench
    "$TARGET_DIR/release/nano-bench" dataset verify datasets/quality/jafari-mix/test
    "$TARGET_DIR/release/nano-bench" gate --profile ci --out-dir "$TARGET_DIR/gates"
  fi
  if [[ "$DEPLOY_TEST_DESKTOP" == 1 ]]; then
    say "== desktop"
    desktop_deps
    (cd "$ROOT/desktop" && "${PNPM[@]}" typecheck && "${PNPM[@]}" lint && "${PNPM[@]}" test && "${PNPM[@]}" e2e)
  fi
  say "test: ok"
}

state_get() { [[ -f "$STATE/state" ]] && sed -n "s/^$1=//p" "$STATE/state" | tail -n 1; }

current_ref() { git -C "$ROOT" symbolic-ref -q --short HEAD || git -C "$ROOT" rev-parse --short HEAD; }

cmd_switch() {
  local ref=${1:-}
  [[ -n "$ref" ]] || die "usage: ./deploy.sh switch <branch|tag|commit> | switch -" 2
  if [[ "$ref" == - ]]; then
    ref=$(state_get previous)
    [[ -n "$ref" ]] || die "no previous ref recorded in $STATE/state" 1
  fi
  [[ -z "$(git -C "$ROOT" status --porcelain --untracked-files=no)" ]] ||
    die "the working tree has uncommitted changes: commit or stash them first" 1
  git -C "$ROOT" rev-parse --verify -q "$ref^{commit}" >/dev/null ||
    git -C "$ROOT" fetch -q origin "$ref" 2>/dev/null || true
  local from was_desktop=0
  from=$(current_ref)
  our_pid desktop "tauri" >/dev/null && was_desktop=1
  cmd_down
  if git -C "$ROOT" show-ref -q --verify "refs/heads/$ref" || git -C "$ROOT" show-ref -q --verify "refs/remotes/origin/$ref"; then
    git -C "$ROOT" switch "$ref"
  else
    git -C "$ROOT" switch --detach "$ref"
  fi
  mkdir -p "$STATE"
  printf 'current=%s\nprevious=%s\n' "$(current_ref)" "$from" >"$STATE/state"
  # The new checkout's own deploy.sh builds and starts it.
  "$ROOT/deploy.sh" build
  "$ROOT/deploy.sh" up api
  if [[ "$was_desktop" == 1 ]]; then "$ROOT/deploy.sh" up desktop; fi
}

cmd_config() {
  local v
  say "deploy.sh settings (defaults < deploy.env < environment)"
  for v in $(compgen -v DEPLOY_); do
    if [[ "$v" == *KEY* || "$v" == *TOKEN* || "$v" == *SECRET* || "$v" == *PASSWORD* ]]; then
      local shown=""
      [[ -n "${!v}" ]] && shown="***"
      printf '  %-24s %s\n' "$v" "$shown"
    else
      printf '  %-24s %s\n' "$v" "${!v}"
    fi
  done
  say "derived"
  printf '  %-24s %s\n' api "$API_URL" desktop "$DESKTOP_URL" binary "$BIN" deploy.env \
    "$([[ -f "$ROOT/deploy.env" ]] && echo "$ROOT/deploy.env" || echo "(none)")" seed.json "$ROOT/seed.json"
  if [[ -x "$BIN" ]]; then
    load_settings
    say "jafari-nano (effective, via config show)"
    printf '  %-24s %s\n' config_file "${DEPLOY_CONFIG_FILE:-$NANO_CONFIG_PATH}" \
      data_dir "$NANO_DATA_DIR" models_dir "$NANO_MODELS_DIR" runtime_dir "$NANO_RUNTIME_DIR" \
      require_auth "$NANO_REQUIRE_AUTH"
  else
    say "jafari-nano: not built yet, run ./deploy.sh build for the effective engine directories"
  fi
}

# --- llama.cpp runtime ---------------------------------------------------------------
# A self-contained script (also sent to servers over ssh) that installs the pinned build
# into the directory given as $1.
runtime_script() {
  cat <<EOF
set -euo pipefail
case "\$1" in /*) dir=\$1 ;; *) dir=\$HOME/\$1 ;; esac
case "\$(uname -s) \$(uname -m)" in
  "Linux x86_64") asset=llama-$LLAMA_BUILD-bin-ubuntu-x64.tar.gz; sum=$LLAMA_SHA256_UBUNTU_X64 ;;
  "Linux aarch64" | "Linux arm64") asset=llama-$LLAMA_BUILD-bin-ubuntu-arm64.tar.gz; sum=$LLAMA_SHA256_UBUNTU_ARM64 ;;
  "Darwin arm64") asset=llama-$LLAMA_BUILD-bin-macos-arm64.tar.gz; sum=$LLAMA_SHA256_MACOS_ARM64 ;;
  "Darwin x86_64") asset=llama-$LLAMA_BUILD-bin-macos-x64.tar.gz; sum=$LLAMA_SHA256_MACOS_X64 ;;
  *) echo "no pinned llama.cpp $LLAMA_BUILD build for \$(uname -sm)" >&2; exit 2 ;;
esac
dest="\$dir/llama-$LLAMA_BUILD"
if ls "\$dest"/*/llama-server >/dev/null 2>&1; then
  echo "runtime   present   \$dest"; exit 0
fi
mkdir -p "\$dir"
tmp=\$(mktemp -d "\$dir/.download.XXXXXX")
trap 'rm -rf "\$tmp"' EXIT
echo "downloading \$asset ..."
curl -fL# --retry 3 -o "\$tmp/\$asset" "$LLAMA_URL_BASE/\$asset"
if command -v sha256sum >/dev/null; then got=\$(sha256sum "\$tmp/\$asset" | cut -d' ' -f1); else got=\$(shasum -a 256 "\$tmp/\$asset" | cut -d' ' -f1); fi
[ "\$got" = "\$sum" ] || { echo "checksum mismatch for \$asset: \$got (expected \$sum)" >&2; exit 1; }
mkdir -p "\$tmp/x" && tar -xzf "\$tmp/\$asset" -C "\$tmp/x"
rm -rf "\$dest" && mv "\$tmp/x" "\$dest"
echo "runtime   installed \$dest (sha256 ok)"
EOF
}

cmd_runtime() {
  need_bin
  load_settings
  run_script "$(runtime_script)" bash -s -- "$NANO_RUNTIME_DIR"
}

cmd_model() {
  local action=${1:-}
  shift || true
  need_bin
  case "$action" in
    list) nano models list ;;
    remove) [[ -n "${1:-}" ]] || die "usage: ./deploy.sh model remove <id>" 2; nano models remove "$@" ;;
    add)
      local src=${1:-}
      [[ -n "$src" ]] || die "usage: ./deploy.sh model add <file.gguf|https://...gguf> [--id ID] [--tier T]" 2
      shift
      local extra=("$@") mode=()
      [[ " ${extra[*]} " == *" --tier "* || " ${extra[*]} " == *" --tier="* ]] || extra+=(--tier "$DEPLOY_MODEL_TIER")
      if [[ "$src" == http://* || "$src" == https://* ]]; then
        mkdir -p "$STATE/downloads"
        local file
        file="$STATE/downloads/$(basename "${src%%\?*}")"
        say "downloading $src"
        curl -fL --retry 3 -C - -o "$file" "$src"
        src=$file
        mode=(--mode move) # the download becomes the registered file, no second copy
      fi
      [[ -f "$src" ]] || die "no such file: $src" 2
      nano models add "$src" "${mode[@]}" "${extra[@]}"
      ;;
    *) die "usage: ./deploy.sh model add <file|url> | list | remove <id>" 2 ;;
  esac
}

cmd_cli() {
  need_bin
  nano "$@"
}

# --- demo data -------------------------------------------------------------------------
SEED_PY=$(cat <<'PY'
import hashlib, json, sys, time, urllib.error, urllib.parse, urllib.request
action, base, seed_path, ledger_path, key = sys.argv[1:6]

def call(method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    for _ in range(30):
        req = urllib.request.Request(base + path, data=data, method=method)
        req.add_header("content-type", "application/json")
        if key:
            req.add_header("authorization", "Bearer " + key)
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, json.loads(r.read() or b"null")
        except urllib.error.HTTPError as e:
            if e.code != 429:  # api.rate_limit_per_minute: wait as told and retry
                return e.code, None
            time.sleep(min(float(e.headers.get("retry-after") or 2), 30))
    return 429, None

def load_ledger():
    try:
        with open(ledger_path, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return {"documents": []}

def save_ledger(l):
    with open(ledger_path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(l, f, ensure_ascii=False, indent=1)
    import os
    os.replace(ledger_path + ".tmp", ledger_path)

def existing(collection):
    st, body = call("GET", "/api/v1/knowledge?limit=1000&collection=" + urllib.parse.quote(collection))
    if st != 200:
        sys.exit(f"cannot list collection {collection}: HTTP {st}")
    return {d["source"]: d["id"] for d in body["documents"]}

def resolve_pending(ledger):
    """Entries whose ingest job was submitted but not confirmed (an interrupted run)."""
    for d in list(ledger["documents"]):
        if d.get("id"):
            continue
        st, job = call("GET", "/api/v1/jobs/" + d["job"])
        docs = (job or {}).get("result") or {}
        docs = docs.get("documents") or []
        if st == 200 and job["state"] == "succeeded" and docs:
            d["id"] = docs[0]["document"]["id"]
        elif st == 200 and job["state"] in ("queued", "running"):
            sys.exit(f"ingest job {d['job']} is still running, try again in a moment")
        else:
            ledger["documents"].remove(d)
        save_ledger(ledger)

ledger = load_ledger()
resolve_pending(ledger)
if action == "seed":
    with open(seed_path, encoding="utf-8") as f:
        seed = json.load(f)
    kb = seed["components"]["api"]["knowledge"]
    added = updated = kept = foreign = 0
    for col in kb["collections"]:
        have = existing(col["name"])
        mine = {(d["collection"], d["source"]): d for d in ledger["documents"]}  # all resolved
        for doc in col["documents"]:
            k = (col["name"], doc["source"])
            digest = hashlib.sha256(doc["content"].encode()).hexdigest()
            ours = k in mine and have.get(doc["source"]) == mine[k]["id"]
            if ours and mine[k].get("sha256") == digest:
                kept += 1
                continue
            if doc["source"] in have and not ours:
                print(f"  {col['name']}/{doc['source']}: already exists and was not created by seed, left as is")
                foreign += 1
                continue
            st, job = call("POST", "/api/v1/knowledge/documents",
                           {"collection": col["name"], "source": doc["source"], "content": doc["content"], "replace": ours})
            if st not in (200, 202) or not job:
                sys.exit(f"adding {col['name']}/{doc['source']} failed: HTTP {st}")
            ledger["documents"] = [x for x in ledger["documents"] if (x["collection"], x["source"]) != k]
            entry = {"collection": col["name"], "source": doc["source"], "job": job["id"], "id": None, "sha256": digest}
            ledger["documents"].append(entry)
            save_ledger(ledger)  # recorded before waiting: an interrupted run is resolved next time
            deadline = time.time() + 120
            while job.get("state") not in ("succeeded", "failed", "cancelled"):
                if time.time() > deadline:
                    sys.exit(f"ingest job {job['id']} did not finish in 120 s")
                time.sleep(0.3)
                st, polled = call("GET", "/api/v1/jobs/" + job["id"])
                if st != 200 or not polled:
                    sys.exit(f"polling ingest job {job['id']} failed: HTTP {st}")
                job = polled
            if job["state"] != "succeeded" or not job["result"]["documents"]:
                sys.exit(f"ingest of {col['name']}/{doc['source']} {job['state']}: {job.get('error') or job['result'].get('errors')}")
            entry["id"] = job["result"]["documents"][0]["document"]["id"]
            save_ledger(ledger)
            if ours:
                updated += 1
            else:
                added += 1
    print(f"seed: {added} document(s) added, {updated} updated from seed.json, {kept} already seeded, {foreign} left alone; "
          f"{len(kb['collections'])} collection(s): " + ", ".join(c["name"] for c in kb["collections"]))
else:
    removed = gone = 0
    for d in list(ledger["documents"]):
        st, _ = call("DELETE", "/api/v1/knowledge/documents/" + urllib.parse.quote(d["id"]))
        if st == 200:
            removed += 1
        elif st == 404:
            gone += 1
        else:
            sys.exit(f"deleting {d['id']} failed: HTTP {st}")
        ledger["documents"].remove(d)
        save_ledger(ledger)
    print(f"unseed: {removed} document(s) removed, {gone} were already gone")
PY
)

seed_component() {
  local c=${1:-$DEFAULT_COMPONENT}
  check_component "$c"
  [[ "$c" == desktop ]] && die "the desktop keeps no data of its own: it shows the api's data (./deploy.sh $2 api)" 2
  [[ -f "$ROOT/seed.json" ]] || die "seed.json is missing in $ROOT" 1
  need_python "$2"
}

cmd_seed() {
  local c=""
  [[ $# -gt 0 ]] && c=$1
  seed_component "$c" seed
  our_pid api "jafari-nano" >/dev/null || api_up
  mkdir -p "$STATE/seed"
  python3 -I -c "$SEED_PY" seed "$API_URL" "$ROOT/seed.json" "$STATE/seed/api.json" "$DEPLOY_API_KEY"
}

cmd_unseed() {
  local c="" yes=0 a
  for a in "$@"; do
    case "$a" in
      --yes | -y) yes=1 ;;
      *) c=$a ;;
    esac
  done
  seed_component "$c" unseed
  local ledger="$STATE/seed/api.json" n
  [[ -f "$ledger" ]] || { say "unseed: nothing to remove (no seed ledger in $STATE/seed)"; return 0; }
  n=$(python3 -I -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["documents"]))' "$ledger")
  confirm "Remove the $n knowledge document(s) created by seed?" "$yes" || die "cancelled" 1
  our_pid api "jafari-nano" >/dev/null || api_up
  python3 -I -c "$SEED_PY" unseed "$API_URL" "$ROOT/seed.json" "$ledger" "$DEPLOY_API_KEY"
  rm -f "$ledger"
}

# --- server (systemd user service over ssh) -------------------------------------------
SERVER_HOST=""
# Remote paths stay unexpanded here: the remote shell expands $HOME.
# shellcheck disable=SC2016
REMOTE_BIN='$HOME/.local/bin/jafari-nano'

ssh_cmd() { # word-split DEPLOY_SSH_OPTS on purpose
  # shellcheck disable=SC2086
  run ssh $DEPLOY_SSH_OPTS "$SERVER_HOST" "$@"
}
ssh_script() {
  # shellcheck disable=SC2086
  run_script "$1" ssh $DEPLOY_SSH_OPTS "$SERVER_HOST" bash -s -- "${@:2}"
}
# Upload a file over the same ssh connection settings (scp spells -p/-P differently).
upload() { # upload local_file remote_path_relative_to_home
  if [[ "$DEPLOY_DRY_RUN" == 1 ]]; then
    printf '+ ssh %s %q %q < %q\n' "$DEPLOY_SSH_OPTS" "$SERVER_HOST" "cat > '$2'" "$1"
    return 0
  fi
  # shellcheck disable=SC2086,SC2029 # the remote path is meant to be expanded here
  ssh $DEPLOY_SSH_OPTS "$SERVER_HOST" "cat > '$2'" <"$1"
}

# Build the Linux binary to upload: the current checkout, or <ref> in a temporary worktree.
server_binary() {
  local ref=${1:-}
  [[ "$(uname -s)" == Linux ]] || die "the server form needs a Linux build machine (the binary is uploaded as is)" 2
  if [[ -z "$ref" ]]; then
    if [[ "$DEPLOY_DRY_RUN" == 1 && ! -x "$TARGET_DIR/release/jafari-nano" ]]; then
      say "# dry run: would build $TARGET_DIR/release/jafari-nano"
    else
      DEPLOY_RELEASE=1 PROFILE_DIR=release BIN="$TARGET_DIR/release/jafari-nano" build_api >&2
    fi
    SERVER_BIN="$TARGET_DIR/release/jafari-nano"
    SERVER_VERSION=$(git -C "$ROOT" describe --always --dirty 2>/dev/null || echo unknown)
    return 0
  fi
  git -C "$ROOT" rev-parse --verify -q "$ref^{commit}" >/dev/null || git -C "$ROOT" fetch -q origin "$ref" ||
    die "unknown ref: $ref" 2
  local wt="$STATE/worktrees/server-build"
  SERVER_VERSION=$(git -C "$ROOT" describe --always "$ref^{commit}" 2>/dev/null || echo "$ref")
  SERVER_BIN="$TARGET_DIR/deploy-server/release/jafari-nano"
  if [[ "$DEPLOY_DRY_RUN" == 1 ]]; then
    say "# dry run: would build $ref in $wt into $SERVER_BIN"
    return 0
  fi
  git -C "$ROOT" worktree remove --force "$wt" 2>/dev/null || true
  git -C "$ROOT" worktree add -q --detach "$wt" "$ref"
  (cd "$wt" && cargo build --release -p jafari-nano --locked --target-dir "$TARGET_DIR/deploy-server") >&2
  git -C "$ROOT" worktree remove --force "$wt"
}

# Remote: wait until the service answers, else exit 1.
# shellcheck disable=SC2016
REMOTE_WAIT='
for _ in $(seq 1 60); do
  if "$HOME/.local/bin/jafari-nano" --json status 2>/dev/null | grep -q "\"responding\": true"; then exit 0; fi
  sleep 1
done
exit 1'

server_preflight() {
  local local_arch remote
  local_arch=$(uname -m)
  [[ "$DEPLOY_DRY_RUN" == 1 ]] && { ssh_cmd uname -sm; return 0; }
  remote=$(ssh_cmd uname -sm) || die "ssh $SERVER_HOST failed" 1
  [[ "$remote" == "Linux $local_arch" ]] ||
    die "$SERVER_HOST is '$remote', the local build is 'Linux $local_arch'" 2
  ssh_cmd 'command -v systemctl >/dev/null' || die "$SERVER_HOST has no systemd (systemctl)" 2
}

server_upload() {
  upload "$SERVER_BIN" ".local/bin/jafari-nano.new"
  upload "$ROOT/packaging/systemd/$SERVER_UNIT" ".config/systemd/user/$SERVER_UNIT.new"
}

cmd_server() {
  local action=${1:-} args=() a
  [[ $# -gt 0 ]] && shift
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --host) SERVER_HOST=${2:-}; shift 2 || die "--host needs a value" 2 ;;
      --host=*) SERVER_HOST=${1#--host=}; shift ;;
      *) args+=("$1"); shift ;;
    esac
  done
  case "$action" in
    install | update | status | logs | down | backup) ;;
    "") die "usage: ./deploy.sh server install|update [ref]|status|logs|down|backup [--host user@host]" 2 ;;
    *) die "unknown server action '$action' (install, update, status, logs, down, backup)" 2 ;;
  esac
  [[ -n "$SERVER_HOST" ]] || SERVER_HOST=$DEPLOY_HOST
  [[ -n "$SERVER_HOST" ]] || die "no server host: set DEPLOY_HOST or pass --host user@host" 2
  have ssh || die "ssh not found" 1

  case "$action" in
    install)
      [[ ${#args[@]} -eq 0 ]] || die "server install takes no arguments (update takes a ref)" 2
      server_binary ""
      server_preflight
      # shellcheck disable=SC2016
      ssh_cmd 'mkdir -p "$HOME/.local/bin" "$HOME/.config/systemd/user" "$HOME/.config/jafari-nano" "$HOME/.local/share/jafari-nano/runtimes"'
      server_upload
      upload "$ROOT/packaging/systemd/config.toml" ".config/jafari-nano/config.toml.template"
      ssh_script "$(cat <<'EOF'
set -euo pipefail
cd "$HOME"
mv -f .local/bin/jafari-nano.new .local/bin/jafari-nano && chmod 755 .local/bin/jafari-nano
mv -f ".config/systemd/user/$1.new" ".config/systemd/user/$1"
if [ -f .config/jafari-nano/config.toml ]; then
  rm -f .config/jafari-nano/config.toml.template
  echo "config    kept      ~/.config/jafari-nano/config.toml"
else
  mv .config/jafari-nano/config.toml.template .config/jafari-nano/config.toml
  echo "config    created   ~/.config/jafari-nano/config.toml (require_auth = true)"
fi
.local/bin/jafari-nano config validate
EOF
)" "$SERVER_UNIT"
      if [[ "$DEPLOY_SERVER_RUNTIME" == 1 ]]; then
        ssh_script "$(runtime_script)" .local/share/jafari-nano/runtimes
      fi
      ssh_script "$(cat <<EOF
set -eu
systemctl --user daemon-reload
systemctl --user enable --now $SERVER_UNIT
loginctl enable-linger "\$(id -un)" 2>/dev/null || echo "warning: could not enable lingering; the service stops at logout (ask an admin: loginctl enable-linger \$(id -un))" >&2
$REMOTE_WAIT
EOF
)" || die "the service did not come up: ./deploy.sh server logs --host $SERVER_HOST" 1
      row server running "$SERVER_HOST  127.0.0.1:8690 on the host, $SERVER_VERSION"
      say "API keys (require_auth = true): ssh $SERVER_HOST '$REMOTE_BIN api-keys create <app> [--tenant T]'"
      ;;
    update)
      [[ ${#args[@]} -le 1 ]] || die "usage: ./deploy.sh server update [ref|version]" 2
      server_binary "${args[0]:-}"
      server_preflight
      ssh_cmd "test -f \"\$HOME/.config/systemd/user/$SERVER_UNIT\"" ||
        die "not installed on $SERVER_HOST: run ./deploy.sh server install first" 1
      server_upload
      ssh_script "$(cat <<EOF
set -eu
cd "\$HOME"
cp -f .local/bin/jafari-nano .local/bin/jafari-nano.prev
mv -f .local/bin/jafari-nano.new .local/bin/jafari-nano && chmod 755 .local/bin/jafari-nano
mv -f .config/systemd/user/$SERVER_UNIT.new .config/systemd/user/$SERVER_UNIT
systemctl --user daemon-reload
systemctl --user enable $SERVER_UNIT >/dev/null 2>&1 || true
systemctl --user restart $SERVER_UNIT
if ( $REMOTE_WAIT ); then exit 0; fi
echo "new version is unhealthy: rolling back" >&2
mv -f .local/bin/jafari-nano.prev .local/bin/jafari-nano
systemctl --user restart $SERVER_UNIT
exit 1
EOF
)" || die "update failed and was rolled back (data untouched): ./deploy.sh server logs --host $SERVER_HOST" 1
      row server running "$SERVER_HOST  updated to $SERVER_VERSION (data kept; previous binary: ~/.local/bin/jafari-nano.prev)"
      ;;
    status)
      local st
      if [[ "$DEPLOY_DRY_RUN" == 1 ]]; then ssh_cmd systemctl --user is-active "$SERVER_UNIT"; return 0; fi
      st=$(ssh_cmd systemctl --user is-active "$SERVER_UNIT" 2>/dev/null) || true
      if [[ "$st" == active ]]; then
        row server running "$SERVER_HOST  127.0.0.1:8690 on the host"
        ssh_cmd "$REMOTE_BIN status" || true
      else
        row server "${st:-unknown}" "$SERVER_HOST"
        return 1
      fi
      ;;
    logs)
      local follow=(-f)
      [[ " ${args[*]} " == *" --no-follow "* ]] && follow=()
      # shellcheck disable=SC2086
      run ssh -t $DEPLOY_SSH_OPTS "$SERVER_HOST" journalctl --user -u "$SERVER_UNIT" -n 100 "${follow[@]}"
      ;;
    down)
      ssh_cmd systemctl --user disable --now "$SERVER_UNIT"
      row server stopped "$SERVER_HOST  (data kept; ./deploy.sh server update or install starts it again)"
      ;;
    backup)
      mkdir -p "$STATE/backups"
      local out
      out="$STATE/backups/jafari-nano-${SERVER_HOST//[^A-Za-z0-9._-]/_}-$(date -u +%Y%m%dT%H%M%SZ).tar.gz"
      local excludes="--exclude=.local/share/jafari-nano/models --exclude=.local/share/jafari-nano/runtimes"
      [[ "$DEPLOY_BACKUP_MODELS" == 1 ]] && excludes=""
      # The service is stopped while nano.db is archived (a consistent SQLite copy).
      local script
      script=$(cat <<EOF
set -eu
was_active=0
if systemctl --user is-active -q $SERVER_UNIT; then was_active=1; systemctl --user stop $SERVER_UNIT; fi
trap 'if [ \$was_active = 1 ]; then systemctl --user start $SERVER_UNIT; fi' EXIT
tar -czf - -C "\$HOME" $excludes .local/share/jafari-nano .config/jafari-nano
EOF
)
      if [[ "$DEPLOY_DRY_RUN" == 1 ]]; then
        ssh_script "$script"
        say "# dry run: the archive would be written to $out"
        return 0
      fi
      if ssh_script "$script" >"$out"; then
        row server backup "$out ($(du -h "$out" | cut -f1))"
      else
        rm -f "$out"
        die "backup failed" 1
      fi
      ;;
  esac
}

# ---------------------------------------------------------------------------------------
main() {
  local command=${1:-help}
  [[ $# -gt 0 ]] && shift
  case "$command" in
    help | -h | --help) cmd_help ;;
    doctor) cmd_doctor ;;
    up) [[ $# -le 1 ]] || die "usage: ./deploy.sh up [component]" 2; cmd_up "$@" ;;
    down) [[ $# -le 1 ]] || die "usage: ./deploy.sh down [component]" 2; cmd_down "$@" ;;
    restart)
      [[ $# -le 1 ]] || die "usage: ./deploy.sh restart [component]" 2
      cmd_down "$@"
      cmd_up "$@"
      ;;
    status) cmd_status ;;
    logs) cmd_logs "$@" ;;
    reset) cmd_reset "$@" ;;
    build) [[ $# -le 1 ]] || die "usage: ./deploy.sh build [api|desktop]" 2; cmd_build "$@" ;;
    test) cmd_test ;;
    switch) [[ $# -eq 1 ]] || die "usage: ./deploy.sh switch <ref> | switch -" 2; cmd_switch "$1" ;;
    config) cmd_config ;;
    seed) [[ $# -le 1 ]] || die "usage: ./deploy.sh seed [api]" 2; cmd_seed "$@" ;;
    unseed) cmd_unseed "$@" ;;
    server) cmd_server "$@" ;;
    runtime) [[ $# -eq 0 ]] || die "usage: ./deploy.sh runtime" 2; cmd_runtime ;;
    model) cmd_model "$@" ;;
    cli) cmd_cli "$@" ;;
    *) die "unknown command '$command' (./deploy.sh help)" 2 ;;
  esac
}

main "$@"
