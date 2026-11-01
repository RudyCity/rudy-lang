#!/usr/bin/env python3
"""Independent GGUF LFM3 attention layer-2 two-token causal oracle.

Requires NumPy + gguf; does not call Rudy. Generates token-0 and token-1
residuals after all Q/K/V, QKNorm, partial RoPE, softmax, sigmoid head gate,
out-projection, sandwich post norm, and residual, using the real GGUF weights.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import hashlib

import gguf
import numpy as np
from gguf.quants import dequantize

MODEL = Path("G:/project/cika/build/lfm3_rudy/LFM3-1.7B-Q4_K_M.gguf")
OUT_TEMPLATE = "docs/audits/2026-11-02-rudy-r8d2b-real-gguf-attention-layer{}-two-token-oracle.json"


def f32(x):
    return np.asarray(x, dtype=np.float32)


def tensor_as_f32(t):
    if int(t.tensor_type) == 0:
        return f32(t.data)
    return f32(dequantize(t.data, t.tensor_type))


def rms(x, gamma):
    x64 = np.asarray(x, dtype=np.float64)
    g64 = np.asarray(gamma, dtype=np.float64)
    return f32(x64 / math.sqrt(float(np.mean(x64*x64)) + 1e-5) * g64)


def matvec(mat, x):
    return f32(mat.astype(np.float64) @ np.asarray(x, dtype=np.float64))


def rotary(vec, t, layer):
    v = np.array(vec, dtype=np.float32, copy=True).reshape((-1, 128))
    for h in range(v.shape[0]):
        for j in range(32 if layer == 2 else 64):
            theta = 1000000.0 if layer == 2 else 10000.0
            angle = t * (theta ** (-2.0*j/128.0))
            co = np.float32(math.cos(angle))
            si = np.float32(math.sin(angle))
            left = v[h, j]
            right = v[h, j+64]
            v[h,j] = np.float32(np.float32(left*co) - np.float32(right*si))
            v[h,j+64] = np.float32(np.float32(left*si) + np.float32(right*co))
    return v


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", type=int, choices=[2,4], default=2)
    args = parser.parse_args()
    layer = args.layer
    prefix = f"blk.{layer}"
    out_path = Path(OUT_TEMPLATE.format(layer))
    if MODEL.stat().st_size != 1099627808: raise ValueError("Unexpected model byte size")
    ts = {t.name: t for t in gguf.GGUFReader(str(MODEL)).tensors}
    def get(n): return tensor_as_f32(ts[n])
    emb_raw = ts["token_embd.weight"].data
    emb0 = f32(dequantize(emb_raw[0], ts["token_embd.weight"].tensor_type)).reshape(2048)
    emb1 = f32(dequantize(emb_raw[1], ts["token_embd.weight"].tensor_type)).reshape(2048)
    pre = get(f"{prefix}.attn_norm.weight")
    post = get(f"{prefix}.post_attention_norm.weight")
    qscale = get(f"{prefix}.attn_q_norm.weight")
    kscale = get(f"{prefix}.attn_k_norm.weight")
    proj = {
        a: get(f"{prefix}.attn_{b}.weight")
        for a,b in [
            ("q","q"),("k","k"),("v","v"),
            ("gate","gate"),("out","output")
        ]
    }
    hist = []
    outputs = []
    for t, embedding in enumerate((emb0, emb1)):
        x = rms(embedding, pre)
        q = matvec(proj["q"], x).reshape((16,128))
        k = matvec(proj["k"], x).reshape((4,128))
        v = matvec(proj["v"], x).reshape((4,128))
        gate_logit = matvec(proj["gate"], x)
        qn = np.stack([rms(h,qscale) for h in q])
        kn = np.stack([rms(h,kscale) for h in k])
        qrot = rotary(qn,t,layer)
        krot = rotary(kn,t,layer)
        hist.append((krot, v))
        context = np.zeros((16,128), dtype=np.float32)
        for h in range(16):
            kvh = h // 4
            scores = [float(np.dot(qrot[h].astype(np.float64),
                                   pk[kvh].astype(np.float64))/math.sqrt(128))
                      for pk,pv in hist]
            maximum = max(scores)
            probs = [math.exp(z-maximum) for z in scores]
            denom = sum(probs)
            gate = 1.0/(1.0+math.exp(-float(gate_logit[h])))
            for j in range(128):
                numer = sum(s * float(pv[kvh,j]) for s,(pk,pv) in zip(probs,hist))
                context[h,j] = np.float32(gate * numer/denom)
        attention_out = matvec(proj["out"], context.reshape(2048))
        resid = f32(embedding + rms(attention_out,post))
        outputs.append(resid)
        print(f"token {t}: residual l2={np.linalg.norm(resid.astype(np.float64)):.9f}, "
              f"sha256={hashlib.sha256(resid.astype('<f4').tobytes()).hexdigest()}")
    record = {
        "reference": "Python gguf.quants + numpy independent causal GQA 16/4, global partial or SWA full RoPE",
        "gguf_model": str(MODEL),
        "layer":layer,
        "token_ids":[0,1],
        "step0_residual_f32_hex": outputs[0].astype("<f4").tobytes().hex(),
        "step1_residual_f32_hex": outputs[1].astype("<f4").tobytes().hex(),
        "step0_l2":float(np.linalg.norm(outputs[0].astype(np.float64))),
        "step1_l2":float(np.linalg.norm(outputs[1].astype(np.float64))),
        "max_difference_from_previous":None,
        "limitations":"This is independent GGUF+NumPy reconstruction, not a traced HF PyTorch activation dump."
    }
    out_path.parent.mkdir(parents=True,exist_ok=True)
    out_path.write_text(json.dumps(record,indent=2)+"\n",encoding="utf-8")
    print("Reference:", out_path)


if __name__ == "__main__":
    main()
