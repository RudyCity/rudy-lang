#!/usr/bin/env python3
"""Translate independent Python+gguf real layer-2 residual into C oracle bits."""
import json
from pathlib import Path
import struct

src = Path("docs/audits/2026-11-02-rudy-r8d2b-real-gguf-attention-layer2-oracle.json")
dst = Path("tests/fixtures/lfm3_attention_real_layer2_reference.inc")
obj = json.loads(src.read_text(encoding="utf-8"))
fbytes = bytes.fromhex(obj["residual_f32_hex"])
if len(fbytes) != 2048 * 4:
    raise ValueError("Expected 2048-F32 residual oracle vector")
bits = struct.unpack("<2048I", fbytes)
lines = [
    "/* Generated from independently dequantized GGUF and NumPy, not Rudy native. */",
    "#ifndef LFM3_ATTENTION_REAL_LAYER2_REFERENCE_INC",
    "#define LFM3_ATTENTION_REAL_LAYER2_REFERENCE_INC",
    "static const uint32_t k_lfm3_attn_layer2_token0_residual_bits[2048] = {",
]
for i in range(0, len(bits), 8):
    lines.append("    " + ", ".join(f"UINT32_C(0x{x:08x})" for x in bits[i:i + 8]) + ",")
lines.extend(["};", "#endif"])
dst.parent.mkdir(parents=True, exist_ok=True)
dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("Emitted independent 2048-F32 LFM3 layer-2 token-0 residual vector")
