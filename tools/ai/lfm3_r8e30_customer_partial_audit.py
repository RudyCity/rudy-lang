#!/usr/bin/env python3
"""R8-E30 independent *partial* support-prompt BF16 vs native Rudy queue audit.

Three bounded 4-request native queue processes were used rather than claiming
one long uninterrupted 12-request process. Missing/timeout results are never
counted PASS. The full exact upstream prompt token-ID array is mandatory for
every completed result, not just a tokenizer-length match.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import re
from lfm3_r8e30_customer_compare import (
    SHA_BF16, SHA_Q6, RESULT, PROMPT, sha, parse_native,
)
ROOT=Path(__file__).resolve().parents[2]


def audit_group(cases:list[dict], group_index:int, log:str, input_text:str) -> dict:
    assert len(cases)==4 and 0<=group_index<3
    expected=[]
    for i,c in enumerate(cases):
        expected.append(("tenant_a" if i%2==0 else "tenant_b")+"\t"+c["user_prompt"])
    expected+=["FLUSH","QUIT"]
    if input_text.splitlines()!=expected:
        raise ValueError(f"batch {group_index}: input source changed")
    actual,tokens=parse_native(log)
    # A timed-out native process may publish PROMPT_IDS for the request
    # it was working on without ever publishing a completed RESULT.
    # Record the missing RESULT; never classify partial output as PASS.
    if not set(actual).issubset(set(tokens)):
        raise ValueError(f"batch {group_index}: native RESULT has no original prompt IDs")
    if any(i not in range(4) for i in actual):
        raise ValueError("unexpected ordinal in native queue")
    rows=[]
    for i in range(4):
        item=cases[i]
        nr=actual.get(i)
        if nr is None:
            rows.append({"id":item["id"],"language":item["language"],
                         "status":"MISSING_NATIVE_RESULT","bf16_first":item["official_first_id"]})
            continue
        if (nr["tenant"]!=("tenant_a" if i%2==0 else "tenant_b")
                or tokens[i]!=item["official_prompt_token_ids"]
                or nr["input_tokens"]!=len(tokens[i])
                or nr["output_tokens"]!=1):
            raise ValueError(f"batch {group_index}: native tenant/IDs/output mismatched")
        official=item["official_first_id"]
        match=nr["first_id"]==official
        top5=item["official_top5_ids"]
        rows.append({
            "id":item["id"],"language":item["language"],
            "status":"FIRST_TOKEN_MATCH" if match else "FIRST_TOKEN_DIFFERENCE",
            "prompt_ids_verified":True,"bf16_first":official,
            "rudy_q6_first":nr["first_id"],
            "rudy_token_rank_in_bf16_top5":top5.index(nr["first_id"])+1 if nr["first_id"] in top5 else None,
            "official_top2_margin":item["official_top2_margin"],
            "latency_seconds":nr["seconds"],
        })
    has_exit="EXIT_OK served=4 model_loads=1" in log
    has_batch="BATCH_OK jobs=4 model_reloads=0" in log
    status="BATCH_PASS" if len(actual)==4 and has_exit and has_batch else "INCOMPLETE_NO_EXIT"
    if len(actual)==4 and status!="BATCH_PASS":
        raise ValueError("all four results present but original process did not exit successfully")
    if len(actual)>0 and not has_exit:
        # Never count partial stdout as a successful batch.
        for row in rows:
            if row["status"] in ("FIRST_TOKEN_MATCH","FIRST_TOKEN_DIFFERENCE"):
                row["status"]="UNCONFIRMED_PARTIAL_PROCESS"
    return {"batch":group_index,"status":status,
            "native_results":len(actual),"batch_first_token_matches":sum(r["status"]=="FIRST_TOKEN_MATCH" for r in rows),
            "rows":rows}


def audit(oracle:dict, batches:list[tuple[str,str]]) -> dict:
    if oracle.get("official_bf16_sha256_reverified")!=SHA_BF16:
        raise ValueError("official BF16 checkpoint provenance invalid")
    cases=oracle.get("cases")
    if not isinstance(cases,list) or len(cases)!=12 or len({c["id"] for c in cases})!=12:
        raise ValueError("exactly 12 independent synthetic prompt cases required")
    if len(batches)!=3:
        raise ValueError("expected three disjoint native four-request batches")
    grouped=[audit_group(cases[i*4:(i+1)*4],i,batches[i][0],batches[i][1]) for i in range(3)]
    rows=[r for group in grouped for r in group["rows"]]
    completed=sum(g["native_results"] for g in grouped if g["status"]=="BATCH_PASS")
    matching=sum(r["status"]=="FIRST_TOKEN_MATCH" for r in rows)
    different=sum(r["status"]=="FIRST_TOKEN_DIFFERENCE" for r in rows)
    incomplete=12-completed
    return {
        "status":"COMPLETE_SCOPED_FIRST_TOKEN_PARITY_PASS" if completed==12 and matching==12
                else "COMPLETE_WITH_FIRST_TOKEN_DIFFERENCES" if completed==12
                else "INCOMPLETE_WITH_EXPLORATORY_DIFFERENCES",
        "production_release":"NO_GO",
        "cases_total":12,"completed_cases":completed,
        "verified_first_token_equal":matching,
        "verified_first_token_different":different,
        "unverified_or_timed_out":incomplete,
        "batches":grouped,
        "limitations":[
            "12 manually written realistic synthetic prompts; NOT natural/human labeled gold.",
            "First-token parity is not factual-task quality, full generation, or safety certification.",
            "Each four-case batch uses a separate native queue process/model load.",
            "Third batch has no successful full native result/exit and is NOT treated as PASS.",
            "Linux/WSL local hardware: NOT an Instabox 4-vCPU/8-GiB release benchmark.",
        ],
    }


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    p=ROOT/"build/r8e30_queue"
    oracle_file=ROOT/"docs/audits/2026-11-02-rudy-r8e30-12case-official-bf16-first-token.json"
    oracle=json.loads(oracle_file.read_text("utf-8"))
    model=ROOT/"build/lfm3_r8e12_official/LFM3-1.7B-Q6_K.gguf"
    native_exe=p/"rudy_lfm3_queue"
    if model.stat().st_size!=1427638304 or sha(model)!=SHA_Q6 or not native_exe.is_file():
        ap.error("native queue executable or original verified Q6 GGUF missing")
    pairs=[]
    sources=[]
    for i in range(3):
        log=p/f"4case-{i}.log"
        inp=p/f"4case-{i}.txt"
        if not log.is_file() or not inp.is_file():
            ap.error(f"missing original group {i} native evidence")
        pairs.append((log.read_text("utf-8"),inp.read_text("utf-8")))
        sources.append({"index":i,"native_log_sha256":sha(log),"native_stdin_sha256":sha(inp)})
    result=audit(oracle,pairs)
    result["model_sha256_verified"]=SHA_Q6
    result["bf16_model_sha256_verified_in_oracle"]=SHA_BF16
    result["official_bf16_oracle_json_sha256"]=sha(oracle_file)
    result["native_queue_binary_sha256"]=sha(native_exe)
    result["source_files"]=sources
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print("R8E30_LOCAL_CUSTOMER_PROMPTS",result["status"],
          f"completed={result['completed_cases']}/12",
          f"equal={result['verified_first_token_equal']}",
          f"different={result['verified_first_token_different']}",
          f"unverified={result['unverified_or_timed_out']}")
    return 0 if result["status"]=="COMPLETE_SCOPED_FIRST_TOKEN_PARITY_PASS" else 1


if __name__=="__main__":
    raise SystemExit(main())
