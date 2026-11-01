#!/usr/bin/env python3
"""Emit external GGUF+NumPy token-1 residual reference into C integer bits."""
import json
from pathlib import Path
import struct

src = Path("docs/audits/2026-11-02-rudy-r8d2b-real-gguf-attention-layer2-two-token-oracle.json")
dst = Path("tests/fixtures/lfm3_attention_real_layer2_token1_reference.inc")
record = json.loads(src.read_text(encoding="utf-8"))
bits = struct.unpack("<2048I", bytes.fromhex(record["step1_residual_f32_hex"]))
lines = [
    "/* Independent NumPy GGUF layer-2 causal two-token oracle */",
    "#ifndef LFM3_ATTENTION_LAYER2_TOKEN1_REFERENCE_INC",
    "#define LFM3_ATTENTION_LAYER2_TOKEN1_REFERENCE_INC",
    "static const uint32_t k_lfm3_attn_layer2_token1_residual_bits[2048] = {",
]
for i in range(0,2048,8):
    lines.append("    " + ", ".join(f"UINT32_C(0x{v:08x})" for v in bits[i:i+8]) + ",")
lines.extend(["};", "#endif"])
dst.parent.mkdir(parents=True, exist_ok=True)
dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("Emitted 2048-F32 real GGUF causal two-token oracle")
