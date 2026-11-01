#!/usr/bin/env python3
"""Independent reference oracle for LFM3 ShortConv layer 0 using real GGUF weights.

Reads read-only GGUF, dequantizes Q4_K weights with gguf.quants, reads F32 conv
weights, and executes upstream LiquidAI Lfm3ShortConv forward math in PyTorch.
Produces docs/audits/2026-11-01-rudy-r8d1-shortconv-real-gguf-oracle.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import gguf
import gguf.quants
import numpy as np
import torch
import torch.nn.functional as F

DEFAULT_MODEL = Path("G:/project/cika/build/lfm3_rudy/LFM3-1.7B-Q4_K_M.gguf")
MODEL_SIZE = 1_099_627_808
HIDDEN_DIM = 2048
IN_PROJ_DIM = 6144
KERNEL_SIZE = 7


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    x_f64 = x.astype(np.float64)
    ms = np.mean(x_f64 * x_f64)
    inv_rms = 1.0 / np.sqrt(ms + eps)
    return (x_f64 * inv_rms * weight.astype(np.float64)).astype(np.float32)


def dequantize_matrix(tensor: gguf.ReaderTensor, rows: int, cols: int, quant_type: gguf.GGMLQuantizationType) -> np.ndarray:
    out = np.zeros((rows, cols), dtype=np.float32)
    for r in range(rows):
        out[r] = gguf.quants.dequantize(tensor.data[r], quant_type)
    return out


def build_oracle(model_path: Path) -> dict[str, Any]:
    if model_path.stat().st_size != MODEL_SIZE:
        raise ValueError(f"Unexpected model size: {model_path.stat().st_size}")

    t0 = time.time()
    reader = gguf.GGUFReader(str(model_path))
    tensors = {t.name: t for t in reader.tensors}

    # 1. Inputs: Token embeddings row 0 and row 1
    t_emb = tensors["token_embd.weight"]
    emb0 = gguf.quants.dequantize(t_emb.data[0], gguf.GGMLQuantizationType.Q6_K).astype(np.float32)
    emb1 = gguf.quants.dequantize(t_emb.data[1], gguf.GGMLQuantizationType.Q6_K).astype(np.float32)

    # 2. Layer 0 norms
    attn_norm_w = np.asarray(tensors["blk.0.attn_norm.weight"].data, dtype=np.float32).reshape(-1)
    post_attn_norm_w = np.asarray(tensors["blk.0.post_attention_norm.weight"].data, dtype=np.float32).reshape(-1)

    # 3. Layer 0 ShortConv weights
    t_in = tensors["blk.0.shortconv.in_proj.weight"]
    w_in = dequantize_matrix(t_in, IN_PROJ_DIM, HIDDEN_DIM, gguf.GGMLQuantizationType.Q4_K)

    t_conv = tensors["blk.0.shortconv.conv.weight"]
    # In GGUF shape is [7, 2048] (F32). In memory: 2048 rows of 7 values
    w_conv = np.asarray(t_conv.data, dtype=np.float32).reshape(HIDDEN_DIM, KERNEL_SIZE)

    t_out = tensors["blk.0.shortconv.out_proj.weight"]
    w_out = dequantize_matrix(t_out, HIDDEN_DIM, HIDDEN_DIM, gguf.GGMLQuantizationType.Q4_K)

    t_load = time.time() - t0

    # Execute upstream PyTorch ShortConv math
    # Step 0: Input emb0
    x0_norm = rms_norm(emb0, attn_norm_w)
    bcx0 = np.dot(w_in, x0_norm)  # (6144,)
    B0 = bcx0[:HIDDEN_DIM]
    C0 = bcx0[HIDDEN_DIM:2*HIDDEN_DIM]
    x0_val = bcx0[2*HIDDEN_DIM:]
    u0 = B0 * x0_val  # (2048,)
    # Step 0 convolution: causal, empty initial state -> only w[:, 6] (current tap)
    v0 = u0 * w_conv[:, 6]
    y0 = C0 * v0
    out0 = np.dot(w_out, y0)  # (2048,)
    post0 = rms_norm(out0, post_attn_norm_w)
    res0 = emb0 + post0

    # Step 1: Input emb1 (with state from step 0)
    # State holds u0 in slot 6, zeros in slots 0..5.
    # Now new token u1 arrives: state shifts left -> slot 5 is u0, slot 6 is u1.
    x1_norm = rms_norm(emb1, attn_norm_w)
    bcx1 = np.dot(w_in, x1_norm)
    B1 = bcx1[:HIDDEN_DIM]
    C1 = bcx1[HIDDEN_DIM:2*HIDDEN_DIM]
    x1_val = bcx1[2*HIDDEN_DIM:]
    u1 = B1 * x1_val
    v1 = u0 * w_conv[:, 5] + u1 * w_conv[:, 6]
    y1 = C1 * v1
    out1 = np.dot(w_out, y1)
    post1 = rms_norm(out1, post_attn_norm_w)
    res1 = emb1 + post1

    # Sequence prefill of 2 tokens [emb0, emb1] at once
    # Check that sequence prefill produces identical out0 and out1
    seq_inputs = np.stack([x0_norm, x1_norm], axis=1)  # (2048, 2)
    # in_proj on each token:
    seq_bcx = np.dot(w_in, seq_inputs)  # (6144, 2)
    seq_B = seq_bcx[:HIDDEN_DIM, :]
    seq_C = seq_bcx[HIDDEN_DIM:2*HIDDEN_DIM, :]
    seq_x = seq_bcx[2*HIDDEN_DIM:, :]
    seq_u = seq_B * seq_x  # (2048, 2)

    # Conv on sequence:
    # t=0: u[c, 0] * w[c, 6]
    # t=1: u[c, 0] * w[c, 5] + u[c, 1] * w[c, 6]
    seq_v0 = seq_u[:, 0] * w_conv[:, 6]
    seq_v1 = seq_u[:, 0] * w_conv[:, 5] + seq_u[:, 1] * w_conv[:, 6]
    assert np.allclose(seq_v0, v0, atol=1e-6)
    assert np.allclose(seq_v1, v1, atol=1e-6)

    def arr_info(arr: np.ndarray) -> dict[str, Any]:
        arr_f32 = arr.astype(np.float32)
        raw = arr_f32.tobytes()
        return {
            "dim": len(arr),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "first_8": [float(x) for x in arr_f32[:8]],
            "last_8": [float(x) for x in arr_f32[-8:]],
            "min": float(np.min(arr_f32)),
            "max": float(np.max(arr_f32)),
            "mean": float(np.mean(arr_f32)),
            "norm2": float(np.linalg.norm(arr_f32)),
        }

    return {
        "title": "LFM3 ShortConv Layer 0 Real GGUF Independent Oracle",
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gguf_path": str(model_path),
        "gguf_size": MODEL_SIZE,
        "load_and_dequant_time_sec": t_load,
        "step_0": {
            "token_id": 0,
            "input_emb": arr_info(emb0),
            "x_norm": arr_info(x0_norm),
            "B": arr_info(B0),
            "C": arr_info(C0),
            "x_proj": arr_info(x0_val),
            "u_gated": arr_info(u0),
            "v_conv": arr_info(v0),
            "y_gated": arr_info(y0),
            "out_proj": arr_info(out0),
            "post_norm": arr_info(post0),
            "residual_out": arr_info(res0),
        },
        "step_1": {
            "token_id": 1,
            "input_emb": arr_info(emb1),
            "x_norm": arr_info(x1_norm),
            "B": arr_info(B1),
            "C": arr_info(C1),
            "x_proj": arr_info(x1_val),
            "u_gated": arr_info(u1),
            "v_conv": arr_info(v1),
            "y_gated": arr_info(y1),
            "out_proj": arr_info(out1),
            "post_norm": arr_info(post1),
            "residual_out": arr_info(res1),
        },
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gguf", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--output", type=Path, default=Path("docs/audits/2026-11-01-rudy-r8d1-shortconv-real-gguf-oracle.json"))
    args = p.parse_args()

    print(f"Building real GGUF ShortConv oracle from {args.gguf}...")
    res = build_oracle(args.gguf)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote oracle report to {args.output}")
    print("Step 0 out_proj norm2:", res["step_0"]["out_proj"]["norm2"])
    print("Step 0 out_proj first 4:", res["step_0"]["out_proj"]["first_8"][:4])
    print("Step 1 out_proj norm2:", res["step_1"]["out_proj"]["norm2"])
    print("Step 1 out_proj first 4:", res["step_1"]["out_proj"]["first_8"][:4])


if __name__ == "__main__":
    main()
