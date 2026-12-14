#!/usr/bin/env bash
# Fetch the external resources of the Phase 10 quality gates into ~/.cache/jafari-nano
# (the paths datasets/gates.toml and nano-bench look in), pinned and sha256-verified:
#
#   embedder   static embedder blink-multilingual-64M-int8 (gates `retrieval`,
#              `semantic-cache-calibration`)                              ~76 MB
#   runtime    llama.cpp b12859, Linux x64 CPU build (llama-server)        ~23 MB
#   0.8b       Qwen3.5-0.8B-Q4_K_M.gguf (gate `quality-baseline`)          ~533 MB
#   2b         Qwen3.5-2B-Q4_K_M.gguf  (B-0 on test, gate `nano-pipeline`) ~1.3 GB
#   4b         Qwen3.5-4B-Q4_K_M.gguf  (LLM judge)                         ~2.7 GB
#
# Usage: scripts/fetch-quality-assets.sh embedder runtime 0.8b [2b] [4b]
# Files already present with the right sha256 are kept. JN_HOME overrides the cache root.
set -euo pipefail

ROOT="${JN_HOME:-$HOME/.cache/jafari-nano}"
HF=https://huggingface.co

sha_of() {
    if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

# fetch URL DEST SHA256
fetch() {
    local url=$1 dest=$2 sha=$3
    if [[ -f $dest && $(sha_of "$dest") == "$sha" ]]; then
        echo "ok      $dest"
        return
    fi
    mkdir -p "$(dirname "$dest")"
    echo "fetch   $url"
    curl -fL --retry 5 --retry-delay 5 --retry-all-errors -sS -o "$dest.part" "$url"
    local got
    got=$(sha_of "$dest.part")
    if [[ $got != "$sha" ]]; then
        rm -f "$dest.part"
        echo "sha256 mismatch for $url: got $got, want $sha" >&2
        exit 1
    fi
    mv "$dest.part" "$dest"
    echo "ok      $dest"
}

embedder() {
    local rev=6221f95907a4522e78e9e7663ec65bf86edcffa7
    local base=$HF/minishlab/blink-multilingual-64M-int8/resolve/$rev
    local dir=$ROOT/embedders/blink-multilingual-64M-int8
    fetch "$base/config.json" "$dir/config.json" 829feadfefd9a20c0b23995cbc0d946b49c9b52f055580576d9f305facc55280
    fetch "$base/tokenizer.json" "$dir/tokenizer.json" ef35c27d219591f17dede1e0c14f4c5b9ccf5240faad4b1bb24bcbf51470b97d
    fetch "$base/model.safetensors" "$dir/model.safetensors" 728507cfe6788644c6186c18d883c3804468cd14fa317d938a596c12b34df88d
}

runtime() {
    local build=b12859
    local tgz=$ROOT/runtimes/llama-$build-bin-ubuntu-x64.tar.gz
    fetch "https://github.com/ggml-org/llama.cpp/releases/download/$build/llama-$build-bin-ubuntu-x64.tar.gz" \
        "$tgz" a004673e64cf0a3233051fecad49189ae41d4448f47d80058aed58a675e63e84
    local dir=$ROOT/runtimes/llama-$build
    if [[ ! -x $dir/llama-$build/llama-server ]]; then
        rm -rf "$dir" && mkdir -p "$dir"
        tar -xzf "$tgz" -C "$dir"
    fi
    "$dir/llama-$build/llama-server" --version 2>&1 | head -n 2
}

# model REPO REVISION FILE SHA256
model() {
    fetch "$HF/$1/resolve/$2/$3" "$ROOT/models/$3" "$4"
}

[[ $# -gt 0 ]] || { sed -n '2,15p' "$0"; exit 2; }
for what in "$@"; do
    case $what in
        embedder) embedder ;;
        runtime) runtime ;;
        0.8b) model unsloth/Qwen3.5-0.8B-GGUF 6ab461498e2023f6e3c1baea90a8f0fe38ab64d0 Qwen3.5-0.8B-Q4_K_M.gguf \
            bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517 ;;
        2b) model unsloth/Qwen3.5-2B-GGUF f6d5376be1edb4d416d56da11e5397a961aca8ae Qwen3.5-2B-Q4_K_M.gguf \
            aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223 ;;
        4b) model unsloth/Qwen3.5-4B-GGUF e87f176479d0855a907a41277aca2f8ee7a09523 Qwen3.5-4B-Q4_K_M.gguf \
            00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4 ;;
        *) echo "unknown asset: $what (embedder | runtime | 0.8b | 2b | 4b)" >&2; exit 2 ;;
    esac
done
