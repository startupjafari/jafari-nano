#!/bin/sh
# A tour of the CLI. Every command takes --json (one JSON document on stdout; errors as
# {"error": {...}}) and has stable exit codes: 0 ok, 2 invalid input, 4 not found,
# 5 resource limit, 6 unsupported, 7 not ready/backend, 8 timeout, 9 permission, 130 cancelled.
set -u
MODEL_FILE=${1:-$HOME/.cache/jafari-nano/models/SmolLM2-135M-Instruct-Q4_K_M.gguf}

jafari-nano doctor
jafari-nano models add "$MODEL_FILE" --id demo        # hashes + copies into the models dir
jafari-nano models list
jafari-nano models inspect demo                        # license, footprint estimate, fits?

# One-shot, in-process (loads, answers, unloads):
jafari-nano run --model demo --explain "What is 17 * 23?"

# Daemon: the model stays loaded; every CLI command below goes through it.
jafari-nano serve & sleep 1
jafari-nano status
jafari-nano run --model demo --stream "Write a haiku about CPUs."
jafari-nano run --model demo --json "Say hi" | python3 -c 'import json,sys; print(json.load(sys.stdin)["stats"])'
jafari-nano knowledge add ./docs --collection docs
jafari-nano knowledge search "graceful shutdown" -k 3
jafari-nano benchmark run micro --rounds 3
jafari-nano benchmark list
jafari-nano cache stats
jafari-nano diagnose --out /tmp/nano-support.json     # redacted support bundle
jafari-nano stop
