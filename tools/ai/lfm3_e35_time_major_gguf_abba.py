#!/usr/bin/env python3
"""E35 first-party Rudy LFM3 F32 GQA time-major ABBA, exact full GGUF trace.
Same binary & checkpoint in all four runs. Opt-in switch only. Shared-host
timings are exploratory; kernel-only long-context benchmark is separate.
"""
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

PROFILE=re.compile(r"\[LFM3_PROFILE_V1\] section=generation prompt_tokens=(\d+) generated_tokens=(\d+) prefill_ms=([\d.]+) sample_ms=([\d.]+) decode_ms=([\d.]+)")
SUCCESS="Overall Result    : ALL 1 TEST SUITES PASSED SUCCESSFULLY"
Q6_SHA="54e1bd947c77167823d45bf495f1c3e2d226ca7fb242f83cfa141ee3a6ab55c6"
def digest(path:Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda:f.read(4*1024*1024),b""):h.update(part)
    return h.hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--tokens",type=int,choices=(1,8,32),default=8)
    args=p.parse_args()
    args.exe=args.exe.resolve()
    args.model=args.model.resolve()
    args.out=args.out.resolve()
    if not args.exe.is_file() or not args.model.is_file():p.error("missing exe/model")
    if digest(args.model)!=Q6_SHA:p.error("wrong Q6_K model sha256")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    records=[]
    reference=None
    for i,mode in enumerate(("baseline","time_major","time_major","baseline")):
        log=args.out.parent/f"{args.out.stem}-{i}-{mode}.log"
        trace=args.out.parent/f"{args.out.stem}-{i}-{mode}-trace.json"
        env=os.environ.copy()
        for k in ("RUDY_LFM3_EXPERIMENTAL_F32_TIME_MAJOR",
                  "RUDY_LFM3_EXPERIMENTAL_Q6_DIRECT_DOT",
                  "RUDY_LFM3_EXPERIMENTAL_GLOBAL_HELPER_BUDGET",
                  "RUDY_LFM3_EXPERIMENTAL_STACK_SCRATCH"):
            env.pop(k,None)
        env.update({
            "RUDY_LFM3_GGUF_PATH":str(args.model),
            "RUDY_LFM3_OFFICIAL_TRACE_FILE":str(trace),
            "RUDY_LFM3_OFFICIAL_TRACE_CASE":"hi",
            "RUDY_LFM3_OFFICIAL_TRACE_TOKENS":str(args.tokens),
            "RUDY_LFM3_MATVEC_WORKERS":"4",
            "RUDY_LFM3_PROFILE_PHASES":"1",
            "RUDY_LFM3_PROFILE_LAYERS":"0",
        })
        if mode=="time_major":env["RUDY_LFM3_EXPERIMENTAL_F32_TIME_MAJOR"]="1"
        start=time.monotonic()
        proc=subprocess.run(
            [str(args.exe),"testNativeLFM3OfficialTraceSuite"],
            cwd=args.model.parent,env=env,stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,text=True,errors="replace",timeout=180)
        wall_ms=(time.monotonic()-start)*1000
        log.write_text(proc.stdout,encoding="utf-8")
        match=PROFILE.search(proc.stdout)
        if proc.returncode!=0 or SUCCESS not in proc.stdout or match is None:
            raise RuntimeError(f"run {i} {mode} failed: exit={proc.returncode}; log={log}")
        state=json.loads(trace.read_text("utf-8"))
        if state.get("quant_variant")!="Q6_K" or len(state.get("generated_token_ids",[]))!=args.tokens:
            raise RuntimeError(f"unexpected quant/token count: {trace}")
        if reference is None:reference=state
        elif reference!=state:raise RuntimeError(f"trace diverged run {i}")
        row={
            "mode":mode,"exit_code":proc.returncode,
            "prefill_ms":float(match[3]),"sampling_ms":float(match[4]),
            "decode_ms":float(match[5]),"wall_ms":round(wall_ms,3),
            "log_path":str(log),"trace_path":str(trace),
            "trace_sha256":digest(trace)
        }
        records.append(row)
        print("PASS",mode,"wall_ms",row["wall_ms"],"prefill_ms",row["prefill_ms"],flush=True)
    stats={}
    for metric in ("prefill_ms","sampling_ms","decode_ms","wall_ms"):
        baseline=statistics.median(r[metric] for r in records if r["mode"]=="baseline")
        new=statistics.median(r[metric] for r in records if r["mode"]=="time_major")
        stats[metric]={
            "baseline_median":baseline,
            "time_major_median":new,
            "ratio":round(baseline/new,3) if new>0 else None
        }
    report={
        "status":"PASS_NATIVE_Q6_EXACT_TRACE_ABBA",
        "tokens":args.tokens,
        "model_sha256":digest(args.model),
        "executable_sha256":digest(args.exe),
        "runs":records,"metrics":stats,
        "generated_ids":reference["generated_token_ids"],
        "all_traces_identical":len({r["trace_sha256"] for r in records})==1,
        "production_certified":False,
        "limitations":"n=2 per variant, shared WSL, 12-token prompt, not long-context model test",
    }
    assert report["all_traces_identical"]
    args.out.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print("E35 ABBA",json.dumps(stats),flush=True)
if __name__=="__main__":
    main()
