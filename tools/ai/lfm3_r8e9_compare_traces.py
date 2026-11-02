#!/usr/bin/env python3
"""R8-E9 deterministic official-BF16-versus-Rudy trace diagnosis.

Uses pre-existing authentic recorded observations; never infers that a rank
flip proves quantization is its only cause. Requires identical prompts.
"""
import argparse
import json
import math
from pathlib import Path

def diagnose(official, native):
    if official.get("reference") != "ACTUAL pretrained LiquidAI/LFM3-1.7B BF16 safetensors via official source code":
        raise ValueError("not the real pretrained upstream reference")
    if official.get("checkpoint_sha256") != "135922caef64e81e52af88ede8b7c3ddaa9d6da220a9737fb3065275dbfb4330":
        raise ValueError("wrong official weight fingerprint")
    if native.get("engine") != "Rudy native GGUF Q4_K_M":
        raise ValueError("not Rudy native real GGUF output")
    if official.get("prompt_token_ids") != native.get("prompt_token_ids"):
        raise ValueError("prompt IDs differ: cannot compare generated logits")
    if official.get("case", "hi") != native.get("case", "hi"):
        raise ValueError("case label mismatch")
    gens=official["generations"]
    native_ids=native["generated_token_ids"]
    native_scores=native["greedy_best_logits"]
    if not gens or not native_ids or len(native_ids)!=len(native_scores):
        raise ValueError("malformed recorded output")
    match=0
    for i,(bf,gg) in enumerate(zip(gens,native_ids)):
        if bf["token_id"]!=gg:break
        match+=1
    n=min(len(gens),len(native_ids))
    report={
        "source":"R8-E9 comparison of previously recorded actual LiquidAI BF16 and native Rudy GGUF traces",
        "case":official.get("case","hi"),
        "prompt_ids_identical":True,
        "prompt_token_count":len(native["prompt_token_ids"]),
        "official_token_ids":[int(x["token_id"]) for x in gens],
        "native_token_ids":native_ids,
        "common_prefix_token_count":match,
        "full_token_id_match":len(gens)==len(native_ids)==match,
        "same_context_best_logit_absolute_differences":[
            abs(float(gens[i]["best_logit"])-float(native_scores[i]))
            for i in range(match)],
        "different_precision_not_equivalent_logits":True,
        "official_checkpoint_sha256":official["checkpoint_sha256"],
        "limits":"A rank reversal is consistent with quantization; do not attribute sole cause without independent full-layer BF16/GGUF activation audit.",
    }
    if match<n:
        report["first_divergence"]={
            "index":match,
            "official_token_id":gens[match]["token_id"],
            "native_token_id":native_ids[match],
        }
    probes=native.get("native_first_step_probe")
    if probes and gens[0].get("candidate_logits"):
        official_scores=gens[0]["candidate_logits"]
        ids=("873","24359")
        if all(k in probes and k in official_scores for k in ids):
            b_margin=float(official_scores["24359"])-float(official_scores["873"])
            n_margin=float(probes["24359"])-float(probes["873"])
            report["first_step_candidate_rank_diagnostic"]={
                "official_bf16_logits":{k:float(official_scores[k]) for k in ids},
                "native_gguf_logits":{k:float(probes[k]) for k in ids},
                "official_margin_24359_minus_873":b_margin,
                "native_margin_24359_minus_873":n_margin,
                "margin_shift":n_margin-b_margin,
                "rank_flip":b_margin*n_margin<0,
            }
    return report

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--official",required=True,type=Path)
    p.add_argument("--native",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    d=diagnose(json.loads(a.official.read_text(encoding="utf8")),
               json.loads(a.native.read_text(encoding="utf8")))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(d,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
    print("case",d["case"],"prompt",d["prompt_token_count"],"matched",d["common_prefix_token_count"],"all",d["full_token_id_match"])
    if "first_step_candidate_rank_diagnostic" in d:
        print("first-step rank change",d["first_step_candidate_rank_diagnostic"])
if __name__=="__main__":
    main()
