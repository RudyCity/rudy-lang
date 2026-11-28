#!/usr/bin/env python3
"""R8-E30: strict first-token evidence Q6_K -> Q8_0 on two near-tied prompts.

Unlike a deployment model router this is a RESEARCH audit of real logged native
Rudy GGUF outputs only. Do not hardcode selected first token in production.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from lfm3_r8e30_customer_compare import parse_native, sha
ROOT=Path(__file__).resolve().parents[2]
SHA_Q8="8f6b24182258205e9e01e21f1f24a1f208c1e8115578825d202ce39976af20b6"
KEYS=("id_refund","en_shipping")

def strict_pair(oracle:dict, q6:dict, original_input:str, log:str) ->list[dict]:
    cases={x["id"]:x for x in oracle["cases"]}
    if set(KEYS)-set(cases):raise ValueError("BF16 oracle missing selected prompts")
    expected=(
        "tenant_a\t"+cases["id_refund"]["user_prompt"]+"\n"
        "tenant_b\t"+cases["en_shipping"]["user_prompt"]+"\nFLUSH\nQUIT\n")
    if original_input.replace("\r\n","\n")!=expected:
        raise ValueError("Q8 queue stdin differs from original offline BF16 cases")
    if "EXIT_OK served=2 model_loads=1" not in log or \
       "BATCH_OK jobs=2 model_reloads=0" not in log:
        raise ValueError("real Q8 native Rudy queue did not finish normally")
    results,prompts=parse_native(log)
    if set(results)!={0,1} or set(prompts)!={0,1}:
        raise ValueError("missing/duplicate Q8 native results or prompt IDs")
    prior={r["id"]:r for group in q6["batches"] for r in group["rows"]
           if r["status"]=="FIRST_TOKEN_DIFFERENCE"}
    if set(prior)!=set(KEYS):
        raise ValueError("original Q6 differences changed or stale evidence")
    rows=[]
    for i,name in enumerate(KEYS):
        source=cases[name]
        got=results[i]
        if got["tenant"]!=("tenant_a" if i==0 else "tenant_b") or \
           prompts[i]!=source["official_prompt_token_ids"] or \
           got["input_tokens"]!=len(prompts[i]) or got["output_tokens"]!=1:
            raise ValueError("native Q8 token IDs, tenant or output count mismatch")
        q6_id=prior[name]["rudy_q6_first"]
        q8_id=got["first_id"]
        bf16_id=source["official_first_id"]
        rows.append({
            "case":name,"official_BF16_first_id":bf16_id,
            "native_Rudy_Q6_first_id":q6_id,"native_Rudy_Q8_first_id":q8_id,
            "Q6_matches_BF16":q6_id==bf16_id,
            "Q8_matches_BF16":q8_id==bf16_id,
            "top2_BF16_margin":source["official_top2_margin"],
            "native_prompt_tokens_exactly_match_official":True,
            "Q8_native_seconds":got["seconds"],
        })
    return rows

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    p=ROOT/"build/r8e30_queue"
    q8_model=ROOT/"build/lfm3_r8e12_official/LFM3-1.7B-Q8_0.gguf"
    native_exe=p/"rudy_lfm3_queue"
    if q8_model.stat().st_size!=1846238496 or sha(q8_model)!=SHA_Q8 or not native_exe.exists():
        ap.error("missing or modified original LiquidAI Q8_0 or first-party native Rudy binary")
    oracle_file=ROOT/"docs/audits/2026-11-02-rudy-r8e30-12case-official-bf16-first-token.json"
    q6_file=ROOT/"docs/audits/2026-11-02-rudy-r8e30-customer-12case-local-partial-quality-audit.json"
    stdout=p/"q8-two-divergences.log"
    stdin=p/"q8-two-divergences.txt"
    oracle=json.loads(oracle_file.read_text("utf-8"))
    q6=json.loads(q6_file.read_text("utf-8"))
    if q6["completed_cases"]!=8 or q6["verified_first_token_different"]!=2:
        ap.error("Q6 independent comparison evidence has changed")
    rows=strict_pair(oracle,q6,stdin.read_text("utf-8"),stdout.read_text("utf-8"))
    result={
        "status":"VALIDATED_Q8_PRECISION_AUDIT_REMAINING_DIVERGENCE",
        "production_gate":"NO_GO",
        "environment":"local Linux/WSL, NOT Instabox",
        "tested":len(rows),"Q6_BF16_matches":sum(x["Q6_matches_BF16"] for x in rows),
        "Q8_BF16_matches":sum(x["Q8_matches_BF16"] for x in rows),
        "Rudy_native_binary_sha256":sha(native_exe),
        "original_Q8_0_model_sha256":SHA_Q8,
        "official_BF16_oracle_sha256":sha(oracle_file),
        "original_Q8_native_queue_log_sha256":sha(stdout),
        "cases":rows,
        "limitations":["This is two deliberately selected borderline cases; not a randomized quality benchmark.",
                       "Higher precision is NOT guaranteed to yield BF16-identical first tokens.",
                       "Do not automatically route or bias logits based on oracle evaluation.",
                       "Q8 native process RSS ~1811 MiB; model allocation, fair scheduling and Instabox 8 GiB must be tested separately."],
    }
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("RUDY_E30_Q8_NATIVE",result["Q8_BF16_matches"],"/",len(rows),"matches; quality gate NO_GO")

if __name__=="__main__":
    main()
