#!/usr/bin/env python3
"""E34 Q6_K packed AVX2 direct-dot ABBA on one first-party Rudy binary."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import time

PHASE = re.compile(
    r"\[LFM3_PROFILE_V1\] section=generation prompt_tokens=(\d+) "
    r"generated_tokens=(\d+) prefill_ms=([\d.]+) sample_ms=([\d.]+) decode_ms=([\d.]+)"
)
PASS = "Overall Result    : ALL 1 TEST SUITES PASSED SUCCESSFULLY"
PINNED_SHA = {
    "Q6_K": "54e1bd947c77167823d45bf495f1c3e2d226ca7fb242f83cfa141ee3a6ab55c6",
}

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exe",type=Path,required=True)
    ap.add_argument("--model",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--quant",choices=("Q6_K",),required=True)
    ap.add_argument("--tokens",type=int,choices=(1,8,32),default=1)
    ap.add_argument("--timeout",type=int,default=200)
    args=ap.parse_args()
    args.exe=args.exe.resolve()
    args.model=args.model.resolve()
    args.out=args.out.resolve()
    if not args.exe.is_file() or not args.model.is_file():
        ap.error("Missing Rudy executable or native GGUF")
    binary_sha=sha(args.exe)
    model_sha=sha(args.model)
    if args.quant in PINNED_SHA and model_sha!=PINNED_SHA[args.quant]:
        ap.error("Unverified Q6_K checkpoint hash")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    records=[]
    reference=None
    for i,variant in enumerate(("baseline","direct","direct","baseline")):
        trace=args.out.parent/f"{args.out.stem}-{i}-{variant}-trace.json"
        log=args.out.parent/f"{args.out.stem}-{i}-{variant}.log"
        env=os.environ.copy()
        env.update({
            "RUDY_LFM3_GGUF_PATH":str(args.model),
            "RUDY_LFM3_OFFICIAL_TRACE_FILE":str(trace),
            "RUDY_LFM3_OFFICIAL_TRACE_CASE":"hi",
            "RUDY_LFM3_OFFICIAL_TRACE_TOKENS":str(args.tokens),
            "RUDY_LFM3_MATVEC_WORKERS":"4",
            "RUDY_LFM3_PROFILE_PHASES":"1",
        })
        for key in ("RUDY_LFM3_EXPERIMENTAL_DIRECT_HEAD",
                    "RUDY_LFM3_EXPERIMENTAL_GLOBAL_HELPER_BUDGET",
                    "RUDY_LFM3_EXPERIMENTAL_Q6_DIRECT_DOT",
                    "RUDY_LFM3_EXPERIMENTAL_STACK_SCRATCH"):
            env.pop(key,None)
        if variant=="direct":
            env["RUDY_LFM3_EXPERIMENTAL_Q6_DIRECT_DOT"]="1"
        start=time.monotonic()
        proc=subprocess.run([str(args.exe),"testNativeLFM3OfficialTraceSuite"],
                            cwd=args.model.parent,env=env,capture_output=True,
                            text=True,errors="replace",timeout=args.timeout)
        wall=(time.monotonic()-start)*1000
        raw=proc.stdout+"\n"+proc.stderr
        log.write_text(raw,encoding="utf-8")
        match=PHASE.search(raw)
        if proc.returncode!=0 or PASS not in raw or not match:
            raise AssertionError(f"{variant} exit={proc.returncode}; {log}")
        data=json.loads(trace.read_text("utf-8"))
        if data.get("quant_variant")!=args.quant or len(data.get("generated_token_ids",[]))!=args.tokens:
            raise AssertionError("wrong quant/token length")
        if reference is not None and reference!=data:
            raise AssertionError(f"native token/logit trace mismatch in {variant}")
        reference=data
        record={
            "variant":variant,"exit_code":proc.returncode,
            "wall_ms":round(wall,3),"prefill_ms":float(match[3]),
            "sample_ms":float(match[4]),"decode_ms":float(match[5]),
            "log_path":str(log),"trace_path":str(trace),"trace_sha256":sha(trace),
        }
        records.append(record)
        print(variant,"PASS","sample_ms",record["sample_ms"],
              "wall_ms",record["wall_ms"],flush=True)
    def median(key,variant):
        return statistics.median(r[key] for r in records if r["variant"]==variant)
    baseline=median("sample_ms","baseline")
    direct=median("sample_ms","direct")
    report={
        "status":"PASS_ABBA_EXACT_NATIVE_TRACE",
        "feature":"q6_direct_dot","quant":args.quant,"tokens":args.tokens,
        "model_sha256":model_sha,"rudy_binary_sha256":binary_sha,
        "sampling_baseline_median_ms":baseline,
        "sampling_direct_median_ms":direct,
        "sampling_speed_ratio":round(baseline/direct,3) if direct>0 else None,
        "sample_size_per_variant":2,
        "production_certified":False,
        "note":"Shared WSL host; no p95 guarantee and no official BF16 oracle",
        "runs":records,"generated_ids":reference["generated_token_ids"],
    }
    args.out.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print("E34_ABBA_PASS",report["sampling_speed_ratio"],
          args.out,flush=True)

if __name__=="__main__":
    main()
