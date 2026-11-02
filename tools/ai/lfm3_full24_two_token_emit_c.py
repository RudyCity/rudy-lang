#!/usr/bin/env python3
"""Freeze independent two-token 24-layer reference as C regression constants."""
import json
from pathlib import Path

src=Path("docs/audits/2026-11-02-rudy-r8e5-full24-two-token-gguf-numpy-oracle.json")
out=Path("tests/fixtures/lfm3_full24_two_token_reference.inc")
data=json.loads(src.read_text(encoding="utf-8"))
assert data["prompt_token_ids"]==[0,1] and len(data["steps"])==2
lines=[
    "/* Generated using independent Python NumPy + gguf.quants, not Rudy. */",
    "#ifndef LFM3_FULL24_TWO_TOKEN_REFERENCE_INC",
    "#define LFM3_FULL24_TWO_TOKEN_REFERENCE_INC",
]
for i,step in enumerate(data["steps"]):
    assert len(step["layers"])==24
    lines.append(f"static const double k_lfm3_two_tok_{i}_layer_l2[24] = {{")
    for item in step["layers"]:
        lines.append(f"  {item['output']['l2']:.17g},")
    lines.append("};")
    for field in ("last","final"):
        first=step[field]["first8"]
        lines.append(f"static const float k_lfm3_two_tok_{i}_{field}_first8[8] = {{")
        lines.append("    "+",".join(f"{float(z).hex()}f" for z in first)+"};")
        lines.append(f"static const double k_lfm3_two_tok_{i}_{field}_l2 = {step[field]['l2']:.17g};")
    for token in (0,1,124900):
        lines.append(f"static const double k_lfm3_two_tok_{i}_logit_{token} = {step['logits'][str(token)]:.17g};")
lines.append("#endif")
out.parent.mkdir(parents=True,exist_ok=True)
out.write_text("\n".join(lines)+"\n",encoding="utf-8")
print(f"Frozen two-token independent reference: {out}")
