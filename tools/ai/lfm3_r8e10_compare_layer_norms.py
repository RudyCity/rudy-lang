#!/usr/bin/env python3
"""R8-E10: compare actual upstream BF16 hook norms to native GGUF layer norms.

Only same source prompt, same token prefix, full 24-layer traces are comparable.
L2 norm differences are not full activation-vector parity and do not isolate
quantization from unrelated kernel errors; report does not certify root cause.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

EXPECTED_SHA256="135922caef64e81e52af88ede8b7c3ddaa9d6da220a9737fb3065275dbfb4330"

def compare(native, official):
    if native.get("engine")!="Rudy native GGUF Q4_K_M":
        raise ValueError("Not a native Rudy GGUF trace")
    if official.get("reference")!="ACTUAL pretrained LiquidAI/LFM3-1.7B BF16 safetensors via official source code":
        raise ValueError("Not a checkpoint-loaded official model trace")
    if official.get("checkpoint_sha256")!=EXPECTED_SHA256:
        raise ValueError("Unverified upstream checkpoint")
    if native.get("prompt_token_ids")!=official.get("prompt_token_ids"):
        raise ValueError("Token input prefixes are not identical")
    if native.get("case")!=official.get("case"):
        raise ValueError("Prompt labels differ")
    nn=native.get("native_last_prompt_layer_l2")
    bb=official.get("official_last_prompt_layer_l2")
    if not isinstance(nn,list) or not isinstance(bb,list) or len(nn)!=24 or len(bb)!=24:
        raise ValueError("24 layer hooks required on both models")
    if not all(isinstance(v,(float,int)) and math.isfinite(v) and v>0 for v in nn+bb):
        raise ValueError("Non-finite/invalid layer norm")
    rows=[]
    for i,(n,b) in enumerate(zip(nn,bb)):
        rows.append({
            "layer":i,
            "native_gguf_l2":float(n),
            "official_bf16_l2":float(b),
            "absolute_difference":float(n-b),
            "relative_difference_percent":float(100*(n-b)/b),
        })
    native_ids=native["generated_token_ids"]
    official_ids=[x["token_id"] for x in official["generations"]]
    report={
        "case":native["case"],
        "prompt_token_count":len(native["prompt_token_ids"]),
        "prompt_exact":True,
        "official_checkpoint_sha256":EXPECTED_SHA256,
        "layer_count":24,
        "max_absolute_relative_layer_l2_error_percent":
            max(abs(row["relative_difference_percent"]) for row in rows),
        "final_layer_native_l2":rows[-1]["native_gguf_l2"],
        "final_layer_official_l2":rows[-1]["official_bf16_l2"],
        "first_next_token_official":official_ids[0],
        "first_next_token_native":native_ids[0],
        "first_next_token_equal":official_ids[0]==native_ids[0],
        "layers":rows,
        "limitations":[
            "BF16 vs Q4_K_M checkpoints are not numerically identical.",
            "L2 norm comparison discards directions/signs and is NOT full activation-vector parity.",
            "Small norm discrepancies and a changed argmax are consistent with quantization but are not causal proof.",
            "True root-cause isolation requires whole-vector per-layer GGUF-independent versus native parity for this same 21-token prefix.",
            "This is a single input, not a production statistical model evaluation.",
        ],
    }
    return report

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--native",required=True,type=Path)
    p.add_argument("--official",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    args=p.parse_args()
    result=compare(json.loads(args.native.read_text(encoding="utf8")),
                   json.loads(args.official.read_text(encoding="utf8")))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print("PASS exact prompt",result["prompt_token_count"],"24 layer hooks",
          "max rel delta pct",round(result["max_absolute_relative_layer_l2_error_percent"],5),
          "token same",result["first_next_token_equal"])

if __name__=="__main__":
    main()
