#!/usr/bin/env python3
"""R8-E12 auditable quantization comparison for a fixed official Jinja math prompt.

Never interpret cross-precision score similarity alone as language quality or
claim controlled performance from concurrently executed tests. Check both
independent GGUF NumPy candidate scores and Rudy native argmax for Q6/Q8.
"""
from __future__ import annotations
import json
import math
from pathlib import Path

AUD=Path("docs/audits")
OUT=AUD/"2026-11-02-rudy-r8e12-quantization-math21-comparison.json"
MODEL={
 "Q4_K_M":("G:/project/cika/build/lfm3_rudy/LFM3-1.7B-Q4_K_M.gguf",1099627808,
         "3793e1e6e2266919d6e015287221b41100175a98eddaba92e111aed3b05c93c4"),
 "Q6_K":("build/lfm3_r8e12_official/LFM3-1.7B-Q6_K.gguf",1427638304,
         "54e1bd947c77167823d45bf495f1c3e2d226ca7fb242f83cfa141ee3a6ab55c6"),
 "Q8_0":("build/lfm3_r8e12_official/LFM3-1.7B-Q8_0.gguf",1846238496,
         "8f6b24182258205e9e01e21f1f24a1f208c1e8115578825d202ce39976af20b6"),
}
def read(path):return json.loads(Path(path).read_text(encoding="utf8"))
def main():
    reference=read(AUD/"2026-11-02-rudy-r8e9-math-id-firststep-diagnostic.json")
    bf=reference["generations"][0]
    if (reference["checkpoint_sha256"] !=
            "135922caef64e81e52af88ede8b7c3ddaa9d6da220a9737fb3065275dbfb4330"):
        raise RuntimeError("Original upstream BF16 source not authenticated")
    bid=int(bf["token_id"])
    if bid!=24359:raise RuntimeError("Unexpected BF16 target")
    margin=float(bf["candidate_logits"]["24359"])-float(bf["candidate_logits"]["873"])
    q4=read("build/lfm3_r8e9_math_native_firstlogits.json")
    cases=[
        ("Q4_K_M",q4,None),
        ("Q6_K",read("build/lfm3_r8e12_math_native_q6.json"),
            read(AUD/"2026-11-02-rudy-r8e12-q6_k-independent-math21-reference.json")),
        ("Q8_0",read("build/lfm3_r8e12_math_native_q8.json"),
            read(AUD/"2026-11-02-rudy-r8e12-q8_0-independent-math21-reference.json")),
    ]
    rows=[]
    for quant,run,independent in cases:
        path,size,sha=MODEL[quant]
        source=Path(path)
        if source.stat().st_size!=size:
            raise ValueError(f"Wrong source size for {quant}")
        ids=run["prompt_token_ids"]
        if ids!=reference["prompt_token_ids"] or len(ids)!=21:
            raise ValueError(f"Prompt IDs differ for {quant}")
        token=int(run["generated_token_ids"][0])
        score=float(run["greedy_best_logits"][0])
        if token<0 or not math.isfinite(score):raise ValueError("Non-finite/invalid native logit")
        if independent:
            if independent.get("verified_liquidai_lfs_sha256")!=sha or independent.get("variant")!=quant:
                raise ValueError(f"Independent oracle source not authenticated for {quant}")
            if independent.get("input_token_ids")!=ids or len(independent.get("layers",[]))!=24:
                raise ValueError(f"Independent oracle prompt/layer mismatch for {quant}")
            candidates=independent["logits"]
        else:
            candidates=run["native_first_step_probe"]
        native_margin=float(candidates["24359"])-float(candidates["873"])
        native_best_of_two=24359 if native_margin>0 else 873
        if token!=native_best_of_two:
            raise ValueError(f"Native greedy top token unexpectedly outside independently audited top-two for {quant}")
        independent_score_error=abs(score-float(candidates[str(token)]))
        if independent_score_error>0.001:
            raise ValueError(f"NumPy versus native top score mismatch {quant}: {independent_score_error}")
        rows.append({
            "variant":quant,"filename":source.name,"bytes":size,
            "size_gib":round(size/2**30,4),
            "size_increase_vs_q4_percent":round((size/MODEL["Q4_K_M"][1]-1)*100,2),
            "source_sha256_authoritative_lfs_oid":sha,
            "native_first_token_id":token,
            "matches_bf16_first_token":token==bid,
            "native_best_logit":score,
            "independent_gguf_candidate_score_24359":float(candidates["24359"]),
            "independent_gguf_candidate_score_873":float(candidates["873"]),
            "gguf_margin_24359_minus_873":native_margin,
            "gap_to_bf16_margin":abs(margin-native_margin),
            "native_vs_independent_top_logit_error":independent_score_error,
            "native_vs_official_bf16_same_id_best_logit_delta":
                abs(score-float(bf["best_logit"])) if token==bid else None,
        })
        print(quant,"token",token,"native_score",score,
              "margin",round(native_margin,6),"independent_error",
              round(independent_score_error,8),flush=True)
    record={
        "case":"math_id",
        "prompt_tokens":21,"prompt":"Berapa hasil 12 dikali 7?",
        "official_bf16_checkpoint_sha256":reference["checkpoint_sha256"],
        "official_bf16_first_token_id":bid,"official_bf16_best_logit":float(bf["best_logit"]),
        "official_bf16_margin_24359_minus_873":margin,
        "comparisons":rows,
        "summary":"Both authentic official LiquidAI Q6_K and Q8_0 GGUF restore BF16 greedy first token 24359; Q8 candidate margin is closer to the BF16 margin for this one prompt.",
        "limits":[
            "Single prompt, one generated token: NOT a multilingual quality assessment",
            "F32 GGUF vs BF16 official logits differ by model precision",
            "File size is NOT measured RSS or sustained Instabox RAM",
            "Observed native execution times shared a busy workstation and cannot be compared fairly",
            "Commercial LFM Open License v1.0 terms apply",
        ],
    }
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps(record,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
    print("WROTE",OUT,flush=True)
if __name__=="__main__":main()
