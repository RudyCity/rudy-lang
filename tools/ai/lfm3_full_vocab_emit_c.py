#!/usr/bin/env python3
"""Emit independent full-forward final norm + full-vocab Q6 top1 oracle to C."""
import json, struct
from pathlib import Path
a=json.loads(Path("docs/audits/2026-11-02-rudy-r8d3-full24-token0-independent-oracle.json").read_text(encoding="utf-8"))
b=json.loads(Path("docs/audits/2026-11-02-rudy-r8e1-full-vocab-greedy-token0-oracle.json").read_text(encoding="utf-8"))
bits=struct.unpack("<2048I",bytes.fromhex(a["final_normed_f32_le_hex"]))
if b["vocab_size"]!=128000 or b["best_token_id"]>=128000:
    raise ValueError("Invalid independent reference")
lines=[
 "/* Independent Python GGUF+NumPy full forward and full vocab reference. */",
 "#ifndef LFM3_FULL24_TOP1_GGUF_REFERENCE_INC",
 "#define LFM3_FULL24_TOP1_GGUF_REFERENCE_INC",
 f"static const uint64_t k_lfm3_top1_token_id = UINT64_C({b['best_token_id']});",
 f"static const double k_lfm3_top1_logit = {b['best_logit_f32']:.17g};",
 "static const uint32_t k_lfm3_ref_final_norm_bits[2048] = {",
]
for i in range(0,2048,8):
    lines.append("    "+", ".join(f"UINT32_C(0x{x:08x})" for x in bits[i:i+8])+",")
lines.extend(["};","#endif"])
p=Path("tests/fixtures/lfm3_full24_top1_reference.inc")
p.parent.mkdir(parents=True,exist_ok=True)
p.write_text("\n".join(lines)+"\n",encoding="utf-8")
print("Top1 independent reference",b["best_token_id"],b["best_logit_f32"])
