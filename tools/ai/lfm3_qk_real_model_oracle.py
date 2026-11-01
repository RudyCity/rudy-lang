#!/usr/bin/env python3
"""Read-only GGUF Q4_K / Q6_K independent oracle for future native R8-D kernels.

Uses Python gguf.quants as the external reference; copies only bounded
256-element blocks into tiny JSON fixtures. Does not modify or duplicate GGUF.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import gguf
import gguf.quants
import numpy as np

DEFAULT_MODEL = Path("G:/project/cika/build/lfm3_rudy/LFM3-1.7B-Q4_K_M.gguf")
MODEL_SIZE = 1_099_627_808
BLOCK_ELEMS = 256

SAMPLES = [
    ("blk.0.shortconv.in_proj.weight", 0, 0, "Q4_K", 144),
    ("blk.0.shortconv.in_proj.weight", 0, 4, "Q4_K", 144),
    ("blk.0.ffn_down.weight", 0, 0, "Q6_K", 210),
    ("token_embd.weight", 0, 0, "Q6_K", 210),
    ("token_embd.weight", 1, 3, "Q6_K", 210),
]


def build(model_path: Path) -> dict[str, Any]:
    if model_path.stat().st_size != MODEL_SIZE:
        raise ValueError("Unexpected GGUF size; must recertify the input before use.")
    reader = gguf.GGUFReader(str(model_path))
    tensors = {t.name: t for t in reader.tensors}
    samples: list[dict[str, Any]] = []

    for name, row_index, block_index, quant, block_bytes in SAMPLES:
        tensor = tensors[name]
        quant_type = getattr(gguf.GGMLQuantizationType, quant)
        if tensor.tensor_type != quant_type:
            raise ValueError(f"Unexpected quant type for {name}: {tensor.tensor_type}")
        row = tensor.data[row_index]
        start = block_index * block_bytes
        raw = np.asarray(row[start:start + block_bytes], dtype=np.uint8)
        if len(raw) != block_bytes:
            raise ValueError(f"Tensor row block out of range: {name} [{row_index}, {block_index}]")
        decoded = gguf.quants.dequantize(raw, quant_type)
        floats = np.asarray(decoded, dtype="<f4").reshape(-1)
        if floats.size != BLOCK_ELEMS or not np.all(np.isfinite(floats)):
            raise ValueError(f"Unexpected decoded block values for {name}")
        rawbytes = raw.tobytes()
        output_bytes = floats.tobytes()
        weights = np.array([((i * 17) % 23 - 11) / 10 for i in range(BLOCK_ELEMS)], dtype=np.float64)
        dot = float(np.dot(floats.astype(np.float64), weights))
        samples.append({
            "tensor": name,
            "row": row_index,
            "block": block_index,
            "ggml_quant_type": int(quant_type),
            "type_name": quant,
            "block_elements": BLOCK_ELEMS,
            "block_bytes": block_bytes,
            "packed_block_hex": rawbytes.hex(),
            "reference_f32_le_hex": output_bytes.hex(),
            "reference_f32_sha256": hashlib.sha256(output_bytes).hexdigest(),
            "reference_sample_first_eight": [float(x) for x in floats[:8]],
            "reference_dot_f64": dot,
        })

    return {
        "reference_engine": "Python gguf.quants.dequantize",
        "gguf_path": str(model_path),
        "gguf_size_bytes": MODEL_SIZE,
        "gguf_model_sha256_previous_certification": (
            "3793E1E6E2266919D6E015287221B41100175A98EDDABA92E111AED3B05C93C4"
        ),
        "precision": "reference result float32 little-endian; compare native dequant values with explicit float tolerance",
        "origin": "Raw 256-element packed blocks extracted from real read-only GGUF",
        "sample_count": len(samples),
        "samples": samples,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gguf", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--output", type=Path, default=Path("docs/audits/2026-11-01-rudy-r8d-qk-real-gguf-oracle.json"))
    args = p.parse_args()
    result = build(args.gguf)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"QK real model fixtures: {len(result['samples'])}, quant types: Q4_K + Q6_K")
    for item in result["samples"]:
        print(item["tensor"], item["type_name"], item["block"], item["reference_f32_sha256"])


if __name__ == "__main__":
    main()
