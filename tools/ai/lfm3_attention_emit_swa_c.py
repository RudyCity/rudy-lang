#!/usr/bin/env python3
"""Emit two independent layer-4 real SWA attention residual oracles for C."""
import json
from pathlib import Path
import struct

src = Path("docs/audits/2026-11-02-rudy-r8d2b-real-gguf-attention-layer4-two-token-oracle.json")
dst = Path("tests/fixtures/lfm3_attention_real_layer4_swa_reference.inc")
obj = json.loads(src.read_text(encoding="utf-8"))
lines = [
    "/* Independently dequantized real GGUF and NumPy layer-4 SWA causal oracle */",
    "#ifndef LFM3_ATTENTION_LAYER4_SWA_REFERENCE_INC",
    "#define LFM3_ATTENTION_LAYER4_SWA_REFERENCE_INC",
]
for step in (0, 1):
    bits = struct.unpack("<2048I", bytes.fromhex(obj[f"step{step}_residual_f32_hex"]))
    lines.append(f"static const uint32_t k_lfm3_attn_layer4_token{step}_residual_bits[2048] = {{")
    for i in range(0, 2048, 8):
        lines.append("    " + ", ".join(f"UINT32_C(0x{v:08x})" for v in bits[i:i+8]) + ",")
    lines.append("};")
lines.append("#endif")
dst.parent.mkdir(parents=True, exist_ok=True)
dst.write_text("\n".join(lines)+"\n", encoding="utf-8")
print("Emitted real LFM3 SWA layer4 token0+token1 vectors: 4096 exact F32 bytes")
