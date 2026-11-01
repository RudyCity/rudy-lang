#!/usr/bin/env python3
"""Emit tiny C fixtures from independent gguf.quant reference JSON.

Only copies five packed 256-element blocks, not the full GGUF.
"""
import json
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parents[2]
src = ROOT / "docs/audits/2026-11-01-rudy-r8d-qk-real-gguf-oracle.json"
dst = ROOT / "tests/fixtures/lfm3_qk_real_vectors.inc"
report = json.loads(src.read_text(encoding="utf-8"))
lines = [
    "/* Generated from independent Python gguf.quants oracle. DO NOT EDIT. */",
    "#ifndef LFM3_QK_REAL_VECTORS_INC",
    "#define LFM3_QK_REAL_VECTORS_INC",
    "",
]


def emit_array(ctype: str, name: str, values: list[int], width: int, fmt):
    lines.append(f"static const {ctype} {name}[{len(values)}] = {{")
    for i in range(0, len(values), width):
        lines.append("    " + ", ".join(fmt(v) for v in values[i:i+width]) + ",")
    lines.append("};")
    lines.append("")


for i, item in enumerate(report["samples"]):
    raw = list(bytes.fromhex(item["packed_block_hex"]))
    expect = list(struct.unpack("<256I", bytes.fromhex(item["reference_f32_le_hex"])))
    emit_array("uint8_t", f"k_raw_{i}", raw, 16, lambda v: f"0x{v:02x}u")
    emit_array("uint32_t", f"k_ref_{i}", expect, 8, lambda v: f"UINT32_C(0x{v:08x})")

lines.append("static const QKFixture k_real_fixtures[] = {")
for i, item in enumerate(report["samples"]):
    lines.append(
        "    {" + ", ".join([
            json.dumps(f"{item['tensor']} [row {item['row']} block {item['block']}]"),
            str(item["ggml_quant_type"]) + "u",
            f"k_raw_{i}",
            str(item["block_bytes"]) + "u",
            f"k_ref_{i}",
            f"{item['reference_dot_f64']:.17g}",
        ]) + "},"
    )
lines.append("};")
lines.append("#define K_REAL_FIXTURE_COUNT (sizeof(k_real_fixtures) / sizeof(k_real_fixtures[0]))")
lines.append("#endif /* LFM3_QK_REAL_VECTORS_INC */")
dst.parent.mkdir(parents=True, exist_ok=True)
dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"Wrote {dst}: {len(report['samples'])} packed/reference C fixtures")
