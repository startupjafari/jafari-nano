#!/usr/bin/env bash
# Reproduce the Phase 0 resource spike. Profiles run sequentially so they never share CPU.
set -euo pipefail
cd "$(dirname "$0")"
python3 fetch_models.py models.txt models_2026.txt
python3 bench_llama.py --profile B --bench-threads 1,2,3,4
python3 bench_llama.py --profile A
python3 bench_llama.py --profile A1
python3 quality_pilot.py
