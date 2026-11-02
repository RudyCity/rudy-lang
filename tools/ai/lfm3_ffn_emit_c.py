#!/usr/bin/env python3
"""Freeze independent NumPy GGUF FFN reference as C UINT32 F32 bit arrays."""
import json,struct
from pathlib import Path
p=Path("docs/audits/2026-11-02-rudy-r8d3-ffn-real-gguf-oracle.json")
dst=Path("tests/fixtures/lfm3_ffn_real_vectors.inc")
records=json.loads(p.read_text(encoding="utf-8"))["output_vectors"]
if len(records)!=4: raise ValueError("Expected four reference cases")
out=["/* Generated from independent gguf.quants + NumPy FFN oracle */",
"#ifndef LFM3_FFN_REAL_VECTORS_INC","#define LFM3_FFN_REAL_VECTORS_INC"]
for r in records:
  name=f"k_lfm3_ffn_layer{r['layer']}_token{r['token_id']}"
  bits=struct.unpack("<2048I",bytes.fromhex(r["output_f32_hex"]))
  out.append(f"static const uint32_t {name}[2048] = {{")
  for i in range(0,2048,8):
    out.append("    "+", ".join(f"UINT32_C(0x{x:08x})" for x in bits[i:i+8])+",")
  out.append("};")
out.append("#endif")
dst.parent.mkdir(parents=True,exist_ok=True)
dst.write_text("\n".join(out)+"\n",encoding="utf-8")
print("wrote 4 x 2048 F32 GGUF reference vectors")
