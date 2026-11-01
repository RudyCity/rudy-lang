#!/usr/bin/env python3
"""Emit tiny C fixtures from independent shortconv oracle JSON."""
import json
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parents[2]
src = ROOT / "docs/audits/2026-11-01-rudy-r8d1-shortconv-real-gguf-oracle.json"
dst = ROOT / "tests/fixtures/lfm3_shortconv_real_vectors.inc"
report = json.loads(src.read_text(encoding="utf-8"))

lines = [
    "/* Generated from independent Python / PyTorch oracle. DO NOT EDIT. */",
    "#ifndef LFM3_SHORTCONV_REAL_VECTORS_INC",
    "#define LFM3_SHORTCONV_REAL_VECTORS_INC",
    "",
    "#include <stdint.h>",
    "",
]

def emit_f32_arr(name: str, values: list[float]):
    lines.append(f"static const float {name}[{len(values)}] = {{")
    for i in range(0, len(values), 4):
        lines.append("    " + ", ".join(f"{v:.9e}f" for v in values[i:i+4]) + ",")
    lines.append("};")
    lines.append("")

for step_key in ("step_0", "step_1"):
    step = report[step_key]
    prefix = f"k_lfm3_sc_{step_key}"
    emit_f32_arr(f"{prefix}_u_first8", step["u_gated"]["first_8"])
    emit_f32_arr(f"{prefix}_v_first8", step["v_conv"]["first_8"])
    emit_f32_arr(f"{prefix}_y_first8", step["y_gated"]["first_8"])
    emit_f32_arr(f"{prefix}_out_first8", step["out_proj"]["first_8"])
    emit_f32_arr(f"{prefix}_post_first8", step["post_norm"]["first_8"])
    emit_f32_arr(f"{prefix}_res_first8", step["residual_out"]["first_8"])

lines.append("#define K_LFM3_SC_STEP0_OUT_NORM2 " + f"{report['step_0']['out_proj']['norm2']:.9e}f")
lines.append("#define K_LFM3_SC_STEP1_OUT_NORM2 " + f"{report['step_1']['out_proj']['norm2']:.9e}f")
lines.append("")
lines.append("#endif /* LFM3_SHORTCONV_REAL_VECTORS_INC */")

dst.parent.mkdir(parents=True, exist_ok=True)
dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"Wrote {dst}")
