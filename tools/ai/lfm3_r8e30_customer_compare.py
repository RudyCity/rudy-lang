#!/usr/bin/env python3
"""R8-E30 conservative 12 synthetic support prompt first-token BF16/Rudy comparator.

Requires EXACT upstream Jinja prompt IDs exported by experimental native Rudy
queue (opt-in, never use with customer PII); validates all 12 results, complete
model reuse, file provenance, and no OOM/deadline/error messages. FIRST TOKEN
parity is NOT language-quality or factual-correctness certification.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import re

SHA_Q6 = "54e1bd947c77167823d45bf495f1c3e2d226ca7fb242f83cfa141ee3a6ab55c6"
SHA_BF16 = "135922caef64e81e52af88ede8b7c3ddaa9d6da220a9737fb3065275dbfb4330"
RESULT = re.compile(r"^RESULT ordinal=(\d+) tenant=(\w+) input_tokens=(\d+) output_tokens=(\d+) first_id=(\d+) seconds=([0-9.]+)$")
PROMPT = re.compile(r"^PROMPT_IDS ordinal=(\d+) ids=(\d+(?:,\d+)*)$")


def sha(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def parse_native(log: str) -> tuple[dict[int,dict],dict[int,list[int]]]:
    results={}
    tokens={}
    for line in log.splitlines():
        m=RESULT.fullmatch(line)
        if m:
            ordinal=int(m[1])
            if ordinal in results:
                raise ValueError("duplicate native RESULT ordinal")
            results[ordinal]={"ordinal":ordinal,"tenant":m[2],"input_tokens":int(m[3]),
                              "output_tokens":int(m[4]),"first_id":int(m[5]),
                              "seconds":float(m[6])}
        p=PROMPT.fullmatch(line)
        if p:
            ordinal=int(p[1])
            if ordinal in tokens:
                raise ValueError("duplicate native PROMPT_IDS ordinal")
            tokens[ordinal]=[int(x) for x in p[2].split(",")]
    return results,tokens


def validate_results(oracle: dict, log: str, original_input: str) -> list[dict]:
    cases=oracle.get("cases")
    if not isinstance(cases,list) or len(cases)!=12 or len({x["id"] for x in cases})!=12:
        raise ValueError("original BF16 cohort must have exactly 12 unique cases")
    if oracle.get("official_bf16_sha256_reverified")!=SHA_BF16:
        raise ValueError("independent official BF16 checkpoint SHA not verified")
    if "EXIT_OK served=12 model_loads=1" not in log:
        raise ValueError("queue did not exit successfully after loading model once")
    if log.count("READY model_load_seconds=")!=1 or log.count("BATCH_OK jobs=4 model_reloads=0")!=3:
        raise ValueError("wrong first-party native queue model load or batch reuse")
    if any(x in log for x in (
        "QUEUE_ADMISSION_REJECTED","SESSION_RESET_FAILED","INFERENCE_FAILED",
        "DEADLINE","OOM","PROMPT_ADMISSION_FAILED",
    )):
        raise ValueError("native queue reported an error")
    native,token_ids=parse_native(log)
    if set(native)!=set(range(12)) or set(token_ids)!=set(range(12)):
        raise ValueError("missing native RESULT/PROMPT_IDS ordinal or extra result")
    expected=[]
    for index,case in enumerate(cases):
        expected.append(("tenant_a" if index%2==0 else "tenant_b")+"\t"+case["user_prompt"])
        if index%4==3:
            expected.append("FLUSH")
    expected.append("QUIT")
    if original_input.splitlines()!=expected:
        raise ValueError("queue stdin differs from the audited official prompts")
    rows=[]
    for i,case in enumerate(cases):
        native_row=native[i]
        if native_row["tenant"]!=("tenant_a" if i%2==0 else "tenant_b"):
            raise ValueError("tenant is not the expected isolated synthetic tenant")
        official=case["official_prompt_token_ids"]
        if (not isinstance(official,list) or not official
                or token_ids[i]!=official or
                native_row["input_tokens"]!=len(official)):
            raise ValueError("EXACT upstream LiquidAI Jinja prompt ID mismatch")
        if native_row["output_tokens"]!=1 or not 0<=native_row["first_id"]<128000:
            raise ValueError("native output count or vocabulary token is invalid")
        match=native_row["first_id"]==case["official_first_id"]
        rows.append({
            "id":case["id"],"language":case["language"],
            "prompt_token_count":len(official),
            "first_id_native_rudy_q6":native_row["first_id"],
            "first_id_official_bf16":case["official_first_id"],
            "first_token_parity":match,
            "official_top2_margin":case["official_top2_margin"],
            "native_seconds":native_row["seconds"],
        })
    return rows


def main() -> int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--oracle",type=Path,required=True)
    p.add_argument("--native-log",type=Path,required=True)
    p.add_argument("--queue-input",type=Path,required=True)
    p.add_argument("--exe",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    opts=p.parse_args()
    if not all(v.exists() for v in (opts.oracle,opts.native_log,opts.queue_input,opts.exe,opts.model)):
        p.error("required original verification artifact missing")
    if opts.model.stat().st_size!=1427638304 or sha(opts.model)!=SHA_Q6:
        p.error("Rudy GGUF model not original verified LiquidAI Q6_K")
    if opts.exe.name not in ("rudy_lfm3_queue","rudy_lfm3_queue.exe"):
        p.error("native executable is not named a first-party Rudy queue")
    data=json.loads(opts.oracle.read_text(encoding="utf-8"))
    log=opts.native_log.read_text(encoding="utf-8")
    try:
        rows=validate_results(data,log,opts.queue_input.read_text(encoding="utf-8"))
    except ValueError as e:
        p.error(str(e))
    matching=sum(x["first_token_parity"] for x in rows)
    metrics={
        "status":"EXPLORATORY_FIRST_TOKEN_ALL_MATCH" if matching==12 else "FIRST_TOKEN_DIFFERENCES_FOUND",
        "production_gate":"NO_GO",
        "environment":"Linux/WSL local, NOT Instabox",
        "cases":len(rows),"matching_first_tokens":matching,"different_first_tokens":12-matching,
        "native_executable_sha256":sha(opts.exe),
        "original_q6_gguf_sha256":SHA_Q6,
        "official_bf16_checkpoint_sha256":SHA_BF16,
        "official_oracle_json_sha256":sha(opts.oracle),
        "native_queue_log_sha256":sha(opts.native_log),
        "native_queue_input_sha256":sha(opts.queue_input),
        "results":rows,
        "limitations":[
            "All examples are manually authored synthetic prompts, not independent human gold.",
            "First token equality is not evidence of complete answer/task quality or safety.",
            "Rudy queue is Linux/WSL on a shared workstation; no Instabox resource or HTTP SLO results.",
            "The queue is a CLI research pilot, not a production tenant-authenticated serving service.",
        ],
    }
    opts.output.parent.mkdir(parents=True,exist_ok=True)
    opts.output.write_text(json.dumps(metrics,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print("RUDY_E30_CUSTOMER_12",metrics["status"],f"{matching}/12",flush=True)
    return 0 if matching==12 else 1


if __name__=="__main__":
    raise SystemExit(main())
