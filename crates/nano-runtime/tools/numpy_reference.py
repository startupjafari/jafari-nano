#!/usr/bin/env python3
"""Independent reference forward (numpy, float64) for LlamaForCausalLM / Qwen2ForCausalLM /
Qwen3ForCausalLM checkpoints in safetensors, written from the HF modeling definitions.

Used as correctness evidence for the Jafari Neural Runtime where torch is unavailable:

    nano-rt logits --model DIR --prompt "..." > run.json
    python3 -I tools/numpy_reference.py DIR run.json

It reruns the token ids from run.json and reports the max |Δ| of the last-position logits,
their scale, and whether the top-5 agree. Only numpy is needed (weights are memory-mapped).
"""
import json
import struct
import sys

import numpy as np


def open_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    base = 8 + n

    def get(name):
        e = header[name]
        a, b = e["data_offsets"]
        raw = np.asarray(mm[base + a : base + b])
        if e["dtype"] == "BF16":
            x = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif e["dtype"] == "F32":
            x = raw.view(np.float32)
        elif e["dtype"] == "F16":
            x = raw.view(np.float16)
        else:
            raise ValueError(e["dtype"])
        return x.reshape(e["shape"]).astype(np.float64)

    return get, header


def main():
    model_dir, run_json = sys.argv[1], sys.argv[2]
    cfg = json.load(open(f"{model_dir}/config.json"))
    run = json.load(open(run_json))
    ids = run["ids"]
    got = np.array(run["last_logits"], dtype=np.float64)
    get, header = open_safetensors(f"{model_dir}/model.safetensors")
    arch = cfg["architectures"][0]
    H = cfg["hidden_size"]
    nh = cfg["num_attention_heads"]
    nkv = cfg.get("num_key_value_heads", nh)
    hd = cfg.get("head_dim") or H // nh
    eps = cfg["rms_norm_eps"]
    theta = cfg.get("rope_theta", 10000.0)
    T = len(ids)

    def rms(x, w):
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w

    def lin(name, x):
        y = x @ get(name + ".weight").T
        if name + ".bias" in header:
            y = y + get(name + ".bias")
        return y

    inv = 1.0 / theta ** (np.arange(0, hd, 2) / hd)
    ang = np.arange(T)[:, None] * inv[None, :]
    cos, sin = np.cos(ang), np.sin(ang)

    def rope(x):  # [T, heads, hd]
        a, b = x[..., : hd // 2], x[..., hd // 2 :]
        c, s = cos[:, None, :], sin[:, None, :]
        return np.concatenate([a * c - b * s, b * c + a * s], -1)

    x = get("model.embed_tokens.weight")[ids]
    mask = np.triu(np.full((T, T), -np.inf), 1)
    for l in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{l}."
        h = rms(x, get(p + "input_layernorm.weight"))
        q = lin(p + "self_attn.q_proj", h).reshape(T, nh, hd)
        k = lin(p + "self_attn.k_proj", h).reshape(T, nkv, hd)
        v = lin(p + "self_attn.v_proj", h).reshape(T, nkv, hd)
        if arch == "Qwen3ForCausalLM":
            q = rms(q, get(p + "self_attn.q_norm.weight"))
            k = rms(k, get(p + "self_attn.k_norm.weight"))
        q, k = rope(q), rope(k)
        rep = nh // nkv
        k = np.repeat(k, rep, axis=1)
        v = np.repeat(v, rep, axis=1)
        s = np.einsum("thd,uhd->htu", q, k) / np.sqrt(hd) + mask
        s = np.exp(s - s.max(-1, keepdims=True))
        s = s / s.sum(-1, keepdims=True)
        o = np.einsum("htu,uhd->thd", s, v).reshape(T, nh * hd)
        x = x + lin(p + "self_attn.o_proj", o)
        h = rms(x, get(p + "post_attention_layernorm.weight"))
        g = lin(p + "mlp.gate_proj", h)
        u = lin(p + "mlp.up_proj", h)
        x = x + lin(p + "mlp.down_proj", g / (1 + np.exp(-g)) * u)
    x = rms(x[-1:], get("model.norm.weight"))
    tied = cfg.get("tie_word_embeddings", False) or "lm_head.weight" not in header
    head = "model.embed_tokens.weight" if tied else "lm_head.weight"
    want = (x @ get(head).T)[0]
    diff = np.abs(got - want)
    top_w, top_g = np.argsort(-want)[:5], np.argsort(-got)[:5]
    print(
        json.dumps(
            {
                "tokens": T,
                "max_abs_diff": float(diff.max()),
                "mean_abs_diff": float(diff.mean()),
                "logit_scale": float(np.abs(want).max()),
                "top5_ref": top_w.tolist(),
                "top5_runtime": top_g.tolist(),
                "top5_equal": bool((top_w == top_g).all()),
            }
        )
    )


if __name__ == "__main__":
    main()
