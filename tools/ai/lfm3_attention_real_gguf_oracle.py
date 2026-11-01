#!/usr/bin/env python3
"""Read-only independent GGUF attention layer-2, token-0 reference.

This is a transparent NumPy + Python gguf external oracle, not a self-test
of Rudy C, and not yet official LiquidAI full-model logits equivalence.
Attention of a single token has softmax weight 1, so Q/K/RoPE do not affect
the output and V + sigmoid gate + O-projection are independently verifiable.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import gguf
import numpy as np
from gguf.quants import dequantize

MODEL = Path("G:/project/cika/build/lfm3_rudy/LFM3-1.7B-Q4_K_M.gguf")
OUT = Path("docs/audits/2026-11-02-rudy-r8d2b-real-gguf-attention-layer2-oracle.json")
EXPECTED_SIZE = 1_099_627_808


def tensor_f32(t):
    if int(t.tensor_type) == 0:
        return np.asarray(t.data, dtype=np.float32)
    return np.asarray(dequantize(t.data, t.tensor_type), dtype=np.float32)


def rmsnorm(x, scale, eps=1e-5):
    x64 = np.asarray(x, dtype=np.float64)
    mean = float(np.mean(x64 * x64))
    return np.asarray(x64 / np.sqrt(mean + eps) * np.asarray(scale, dtype=np.float64),
                      dtype=np.float32)


def matvec(t, x):
    mat = tensor_f32(t)
    if mat.ndim != 2 or mat.shape[1] != len(x):
        raise ValueError(f"Shape mismatch on {t.name}: {mat.shape} x {len(x)}")
    y = mat.astype(np.float64) @ np.asarray(x, dtype=np.float64)
    return np.asarray(y, dtype=np.float32)


def main():
    if MODEL.stat().st_size != EXPECTED_SIZE:
        raise SystemExit("GGUF source size differs from verified canonical model")
    gg = gguf.GGUFReader(str(MODEL))
    tensors = {t.name: t for t in gg.tensors}
    def get(name):
        if name not in tensors: raise ValueError("Missing tensor " + name)
        return tensors[name]
    emb = tensor_f32(get("token_embd.weight"))[0]
    norm = tensor_f32(get("blk.2.attn_norm.weight"))
    normalized = rmsnorm(emb, norm)
    q = matvec(get("blk.2.attn_q.weight"), normalized)
    k = matvec(get("blk.2.attn_k.weight"), normalized)
    v = matvec(get("blk.2.attn_v.weight"), normalized)
    gate_logits = matvec(get("blk.2.attn_gate.weight"), normalized)
    if q.size != 2048 or k.size != 512 or v.size != 512 or gate_logits.size != 16:
        raise ValueError("Unexpected LFM3 QKV shape")

    q_scale = tensor_f32(get("blk.2.attn_q_norm.weight"))
    k_scale = tensor_f32(get("blk.2.attn_k_norm.weight"))
    qn = np.concatenate([rmsnorm(x, q_scale) for x in q.reshape(16,128)])
    kn = np.concatenate([rmsnorm(x, k_scale) for x in k.reshape(4,128)])
    # Causal softmax for token0 is exactly 1. KV group mapping 4-to-1.
    gates = 1.0 / (1.0 + np.exp(-gate_logits.astype(np.float64)))
    gated_v = np.concatenate([
        (v.reshape(4,128)[h // 4].astype(np.float64) * gates[h]).astype(np.float32)
        for h in range(16)
    ])
    attention_output = matvec(get("blk.2.attn_output.weight"), gated_v)
    post_scale = tensor_f32(get("blk.2.post_attention_norm.weight"))
    post = rmsnorm(attention_output, post_scale)
    residual = emb + post

    def stats(x):
        x = np.asarray(x, dtype=np.float32)
        return {
            "l2_norm": float(np.linalg.norm(x.astype(np.float64))),
            "first_16": [float(t) for t in x[:16]],
            "f32_le_sha256": hashlib.sha256(x.astype("<f4").tobytes()).hexdigest(),
        }

    result = {
        "reference": "Python NumPy + gguf.quants independent from Rudy",
        "model": str(MODEL),
        "model_size_bytes": EXPECTED_SIZE,
        "block": 2,
        "token_id": 0,
        "softmax_note": "One token, causal attention weight exactly one",
        "stats": {
            "embedding": stats(emb),
            "normalized_input": stats(normalized),
            "q_projection": stats(q),
            "k_projection": stats(k),
            "v_projection": stats(v),
            "q_norm": stats(qn),
            "k_norm": stats(kn),
            "gate_logits": stats(gate_logits),
            "gated_attention": stats(gated_v),
            "out_projection": stats(attention_output),
            "sandwich_post_norm": stats(post),
            "residual": stats(residual),
        },
        "out_projection_f32_hex": attention_output.astype("<f4").tobytes().hex(),
        "residual_f32_hex": residual.astype("<f4").tobytes().hex(),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("LFM3 real GGUF layer-2 external numerical oracle generated:")
    for key, val in result["stats"].items():
        print(f"  {key:<22} L2={val['l2_norm']:.9f}")
    print("Oracle:", OUT)


if __name__ == "__main__":
    main()
