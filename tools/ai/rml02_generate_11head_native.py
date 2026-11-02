"""Generate native Rudy 22-layer + 11-head verification script.

This is a source generator only. It does not perform any math or training;
all actual inference is executed by Rudy C11 interpreter.
"""
from __future__ import annotations
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/"tools/ai/rml02_one_token_native_22layers.rdy"
OUT=ROOT/"tools/ai/rml02_one_token_22layers_11heads.rdy"
HEADS=(
 "guardian__escalation_needed",
 "guardian__fraud_label",
 "guardian__frustration",
 "reflex__action",
 "reflex__approval_required",
 "reflex__domain",
 "reflex__intent",
 "reflex__urgency",
 "sunguard__severity",
 "sunguard__threat",
 "sunguard__verdict",
)

def generate():
    if OUT.exists():raise FileExistsError("RML02_EXTENDED_SOURCE_ALREADY_BUILT")
    base=BASE.read_text(encoding="utf-8")
    if "RML02_NATIVE_22_LAYER_1TOKEN_FORWARD_PASS" not in base:
        raise RuntimeError("RML02_BASE_FORWARD_SOURCE_UNVERIFIED")
    lines=[
      "# RML02 ALL 11 original Q15 classifier heads on frozen encoder state.",
      "headset = safetensors.load('build/rudy_mmbert_lora/rml02_one_token_11heads.local.safetensors')",
    ]
    for head in HEADS:
        lines.extend((
            f'logits = (h @ headset["head.{head}.weight"]) + headset["head.{head}.bias"]',
            f'err = mse(logits,headset["head.{head}.oracle"]).item()',
            f'print("RML02_HEAD_{head}_MSE",err)',
            f'assert err < 0.001, "Rudy Q15 original head mismatch: {head}"',
        ))
    lines.append("print('RML02_NATIVE_22_LAYER_11_HEAD_ONE_TOKEN_PASS')")
    OUT.write_text(base+"\n"+"\n".join(lines)+"\n",encoding="utf-8")
    print("heads",len(HEADS),"source",OUT)

if __name__=="__main__":
    generate()
