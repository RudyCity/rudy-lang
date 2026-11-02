#!/usr/bin/env python3
"""Independent GGUF+NumPy LFM3-1.7B full 24-layer token-0 forward oracle.

No Rudy native API is imported. Token0 is causal length 1, therefore
attention softmax is exactly 1 and Q/K/RoPE are no-ops for the output.
Conv state is initially zero, thus width-7 causal conv contributes only
the final tap (index 6). Uses actual quantized GGUF model, streams
individual tensor dequantizations, never materializes the entire model.
Not official HF PyTorch reference; verifies internal implementation math.
"""
from __future__ import annotations
import hashlib
import json
import math
import time
from pathlib import Path

import gguf
import numpy as np
from gguf.quants import dequantize

MODEL = Path("G:/project/cika/build/lfm3_rudy/LFM3-1.7B-Q4_K_M.gguf")
OUT = Path("docs/audits/2026-11-02-rudy-r8d3-full24-token0-independent-oracle.json")
D, FFN = 2048, 7680


def get_tensor(t):
    if int(t.tensor_type) == 0:
        return np.asarray(t.data, dtype=np.float32)
    return np.asarray(dequantize(t.data, t.tensor_type), dtype=np.float32)


def norm(x, gamma):
    xx = np.asarray(x, dtype=np.float64)
    inv = np.float32(1.0 / math.sqrt(float(np.mean(xx * xx)) + 1e-5))
    return (np.asarray(x, dtype=np.float32) * inv * gamma).astype(np.float32)


def matvec(t, input_):
    w = get_tensor(t)
    if w.ndim != 2 or w.shape[1] != len(input_):
        raise ValueError(f"unexpected matrix {t.name} {w.shape} x {len(input_)}")
    out = np.einsum("ij,j->i", w, input_, dtype=np.float64).astype(np.float32)
    if not np.isfinite(out).all(): raise ValueError(f"Nonfinite matvec {t.name}")
    return out


def stats(x):
    return {
        "l2": float(np.linalg.norm(np.asarray(x, dtype=np.float64))),
        "first8": [float(z) for z in x[:8]],
        "sha256_f32_le": hashlib.sha256(
            np.asarray(x, dtype="<f4").tobytes()).hexdigest(),
    }


def main():
    started = time.monotonic()
    if MODEL.stat().st_size != 1099627808:
        raise SystemExit("Model size mismatch")
    reader = gguf.GGUFReader(str(MODEL))
    t = {q.name:q for q in reader.tensors}
    def tensor(name):
        return t[name]

    emb = tensor("token_embd.weight")
    hidden = np.asarray(dequantize(emb.data[0], emb.tensor_type),
                        dtype=np.float32).reshape(D).copy()
    layers = []
    for i in range(24):
        prefix = f"blk.{i}"
        conv = i == 0 or i % 2 == 1
        normed = norm(hidden, get_tensor(tensor(prefix + ".attn_norm.weight")))
        if conv:
            bcx = matvec(tensor(prefix + ".shortconv.in_proj.weight"), normed)
            B, C, x = np.split(bcx, 3)
            gated = np.asarray(B * x, dtype=np.float32)
            kernel = get_tensor(tensor(prefix + ".shortconv.conv.weight"))
            if kernel.shape != (D,7):
                raise ValueError("Unexpected Conv layout " + str(kernel.shape))
            conv_out = np.asarray(gated * kernel[:,6],dtype=np.float32)
            y = np.asarray(C * conv_out, dtype=np.float32)
            projected = matvec(tensor(prefix + ".shortconv.out_proj.weight"), y)
        else:
            value = matvec(tensor(prefix + ".attn_v.weight"), normed).reshape(4,128)
            gate_logits = matvec(tensor(prefix + ".attn_gate.weight"), normed)
            # length=1 => softmax =1; head-index to KV-index is h//4
            gates = (1.0 / (1.0 + np.exp(
                -np.asarray(gate_logits, dtype=np.float64)))).astype(np.float32)
            attended = np.asarray(
                np.stack([value[h//4] * gates[h] for h in range(16)]),
                dtype=np.float32).reshape(D)
            projected = matvec(tensor(prefix + ".attn_output.weight"), attended)
        post = norm(projected, get_tensor(
            tensor(prefix + ".post_attention_norm.weight")))
        hidden = np.asarray(hidden + post, dtype=np.float32)

        ffn_in = norm(hidden, get_tensor(tensor(prefix + ".ffn_norm.weight")))
        gate = matvec(tensor(prefix + ".ffn_gate.weight"),ffn_in)
        up = matvec(tensor(prefix + ".ffn_up.weight"),ffn_in)
        silu = np.asarray(gate / (1.0 + np.exp(-gate.astype(np.float64))),
                          dtype=np.float32)
        fused = np.asarray(silu * up,dtype=np.float32)
        down = matvec(tensor(prefix + ".ffn_down.weight"),fused)
        postffn = norm(down, get_tensor(tensor(prefix + ".post_ffw_norm.weight")))
        hidden = np.asarray(hidden + postffn, dtype=np.float32)
        rec={"layer":i,"type":"conv" if conv else
             ("attn_swa" if i%4==0 else "attn_global"),
             "after_layer":stats(hidden)}
        layers.append(rec)
        print(f"L{i:02d} {rec['type']:11s} l2={rec['after_layer']['l2']:.8g}",flush=True)

    normalized = norm(hidden, get_tensor(tensor("output_norm.weight")))
    # Only dequantize the two requested tied-head rows, never the 128k x 2k
    # embedding matrix (would allocate >1 GiB unnecessarily).
    emb0 = np.asarray(dequantize(emb.data[0], emb.tensor_type),
                      dtype=np.float32).reshape(D)
    emb_eos = np.asarray(dequantize(emb.data[124900], emb.tensor_type),
                         dtype=np.float32).reshape(D)
    logit0 = float(np.sum(np.asarray(normalized,dtype=np.float64) *
                          np.asarray(emb0,dtype=np.float64)))
    logit_eos = float(np.sum(normalized.astype(np.float64) *
                             emb_eos.astype(np.float64)))
    # Native row-dot returns F32; compare rounded values.
    result={
        "reference":"Independent Python NumPy + GGUF quantization, single token",
        "token_id":0,
        "model_path":str(MODEL),
        "source_size":1099627808,
        "model_layer_count":24,
        "layers":layers,
        "last_hidden":stats(hidden),
        "last_hidden_f32_le_hex":hidden.astype("<f4").tobytes().hex(),
        "final_normed":stats(normalized),
        "final_normed_f32_le_hex":normalized.astype("<f4").tobytes().hex(),
        "logit_0_f32":float(np.float32(logit0)),
        "logit_eos_f32":float(np.float32(logit_eos)),
        "elapsed_seconds":time.monotonic()-started,
        "scope_note":"One token only: QK/RoPE output degenerates to causal softmax 1, though the native code computes them. No official PyTorch full-trace claim."
    }
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(f"FINAL last_l2={result['last_hidden']['l2']:.9g} norm_l2={result['final_normed']['l2']:.9g} logit0={result['logit_0_f32']:.9g} eos={result['logit_eos_f32']:.9g}",flush=True)
    print("Wrote:",OUT,flush=True)


if __name__=="__main__":
    main()
