#!/usr/bin/env python3
"""Independent NumPy+gguf reference for LFM3 FFN SwiGLU, GGUF model read-only.
Generates real token 0 and 1 layer 0/2 FFN output after pre/post RMSNorm.
No Rudy native runtime or C code invoked.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import gguf
import numpy as np
from gguf.quants import dequantize

MODEL = Path("G:/project/cika/build/lfm3_rudy/LFM3-1.7B-Q4_K_M.gguf")
OUT = Path("docs/audits/2026-11-02-rudy-r8d3-ffn-real-gguf-oracle.json")


def tensor(t):
    if int(t.tensor_type) == 0:
        return np.asarray(t.data, dtype=np.float32)
    return np.asarray(dequantize(t.data, t.tensor_type), dtype=np.float32)


def norm(x, g):
    v = x.astype(np.float64)
    return (v / np.sqrt(np.mean(v * v) + 1e-5) * g.astype(np.float64)).astype(np.float32)


def project(t, x):
    w = tensor(t)
    if w.ndim != 2 or w.shape[1] != len(x):
        raise ValueError(f"Unexpected GGUF orientation for {t.name}: {w.shape}")
    return np.einsum("ij,j->i", w, x, dtype=np.float64).astype(np.float32)


def main():
    if MODEL.stat().st_size != 1099627808:
        raise ValueError("Unexpected original GGUF model size")
    ts = {t.name:t for t in gguf.GGUFReader(str(MODEL)).tensors}
    em = ts["token_embd.weight"]
    def get(name):
        return ts[name]
    vectors = []
    for layer in (0, 2):
        prefix = f"blk.{layer}"
        pre = tensor(get(prefix + ".ffn_norm.weight"))
        post = tensor(get(prefix + ".post_ffw_norm.weight"))
        gate_t = get(prefix + ".ffn_gate.weight")
        up_t = get(prefix + ".ffn_up.weight")
        down_t = get(prefix + ".ffn_down.weight")
        for token in (0, 1):
            hidden = np.asarray(dequantize(em.data[token], em.tensor_type),dtype=np.float32).reshape(-1)
            x = norm(hidden, pre)
            gate = project(gate_t,x)
            up = project(up_t,x)
            if len(gate) != 7680 or len(up) != 7680:
                raise ValueError("Unexpected FFN width")
            silu = (gate.astype(np.float64) /
                    (1.0 + np.exp(-gate.astype(np.float64)))).astype(np.float32)
            fused = (silu * up).astype(np.float32)
            down = project(down_t, fused)
            post_ffn = norm(down,post)
            result = np.asarray(hidden + post_ffn,dtype=np.float32)
            print(f"layer {layer} token {token}: rmsnorm FFN residual l2={np.linalg.norm(result):.9f}")
            vectors.append({
                "layer":layer, "token_id":token,
                "sha256_f32_le":hashlib.sha256(result.astype("<f4").tobytes()).hexdigest(),
                "output_l2":float(np.linalg.norm(result.astype(np.float64))),
                "first8":[float(v) for v in result[:8]],
                "output_f32_hex":result.astype("<f4").tobytes().hex()
            })
    data = {
        "reference":"Independent Python NumPy + gguf.quants; weight dequantization float32, accumulation float64; SwiGLU",
        "gguf":str(MODEL),
        "source_size":1099627808,
        "output_vectors":vectors,
        "limitations":"FFN isolated sublayer with embedding input, not post-attention/post-ShortConv hidden. Not complete transformer parity."
    }
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    print("wrote",OUT)

if __name__=="__main__":
    main()
