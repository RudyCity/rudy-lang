#!/usr/bin/env python3
"""Freeze independent GGUF+NumPy full-model third token as C test vectors."""
import json
from pathlib import Path
src=Path("docs/audits/2026-11-02-rudy-r8e6-full24-three-token-gguf-numpy-oracle.json")
out=Path("tests/fixtures/lfm3_full24_three_token_reference.inc")
data=json.loads(src.read_text(encoding="utf-8"))
if data["prompt_token_ids"] != [0,1,2] or len(data["steps"])!=3:
    raise ValueError("Expected three independent full-model token steps")
lines=[
 "/* R8-E6 independent Python GGUF NumPy 3-token reference (not Rudy native). */",
 "#ifndef LFM3_FULL24_THREE_TOKEN_REFERENCE_INC",
 "#define LFM3_FULL24_THREE_TOKEN_REFERENCE_INC",
]
for i,step in enumerate(data["steps"]):
    assert len(step["layers"])==24 and step["input_token_id"]==i
    lines.append(f"static const double k_lfm3_three_tok_{i}_layer_l2[24] = {{")
    lines.extend(f"    {a['output']['l2']:.17g}," for a in step["layers"])
    lines.append("};")
    for k in ("last","final"):
        lines.append(f"static const float k_lfm3_three_tok_{i}_{k}_first8[8] = {{")
        lines.append("    "+", ".join(float(v).hex()+"f" for v in step[k]["first8"])+"};")
        lines.append(f"static const double k_lfm3_three_tok_{i}_{k}_l2 = {step[k]['l2']:.17g};")
    for token in (0,1,124900):
        lines.append(f"static const double k_lfm3_three_tok_{i}_logit_{token} = {step['logits'][str(token)]:.17g};")
lines.append("#endif")
out.parent.mkdir(parents=True,exist_ok=True)
out.write_text("\n".join(lines)+"\n",encoding="utf-8")
print(f"Stored 3 x 24 independent norms, final values and GGUF logits: {out}")
