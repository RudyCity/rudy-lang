#!/usr/bin/env python3
"""R8-E30 exploratory Windows native Rudy LFM3 prefill worker-pool A/B.

Two identical same-binary same-model 19-token prompts with 4 matvec workers.
Experimental Win32 threadpool + bounded stack scratch is opt-in and NOT a
production switch. One sample each; report phases, exact raw token parity.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

ROOT=Path(__file__).resolve().parents[2]
SHA_Q6="54e1bd947c77167823d45bf495f1c3e2d226ca7fb242f83cfa141ee3a6ab55c6"
PHASE=re.compile(r"\[LFM3_PROFILE_V1\] section=generation prompt_tokens=(\d+) generated_tokens=(\d+) prefill_ms=([0-9.]+) sample_ms=([0-9.]+) decode_ms=([0-9.]+)")
PASS="Overall Result    : ALL 1 TEST SUITES PASSED SUCCESSFULLY"

def sha(path:Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(8*1024*1024),b""): h.update(b)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exe",type=Path,default=ROOT/"build/r8e30_enstock/Release/rudy_test.exe")
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--timeout",type=int,default=240)
    a=ap.parse_args()
    exe=a.exe.resolve()
    model=ROOT/"build/lfm3_r8e12_official/LFM3-1.7B-Q6_K.gguf"
    if not exe.exists() or model.stat().st_size!=1427638304 or sha(model)!=SHA_Q6:
        ap.error("source Rudy executable or original Q6 not verified")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    runs=[]
    for variant,experimental in (("legacy_per_projection_threads",False),
                                  ("experimental_win32_pool_stack",True)):
        trace=a.output.parent/f"r8e30_{variant}_native.json"
        env=os.environ.copy()
        env.update({
            "RUDY_LFM3_GGUF_PATH":str(model),
            "RUDY_LFM3_OFFICIAL_TRACE_FILE":str(trace),
            "RUDY_LFM3_OFFICIAL_TRACE_CASE":"en_stock",
            "RUDY_LFM3_OFFICIAL_TRACE_TOKENS":"1",
            "RUDY_LFM3_MATVEC_WORKERS":"4",
            "RUDY_LFM3_PROFILE_PHASES":"1",
            "RUDY_LFM3_EXPERIMENTAL_WINPOOL":"1" if experimental else "0",
            "RUDY_LFM3_EXPERIMENTAL_STACK_SCRATCH":"1" if experimental else "0",
        })
        if trace.exists():trace.unlink()
        start=time.monotonic()
        try:
            p=subprocess.run([str(exe),"testNativeLFM3OfficialTraceSuite"],
                             env=env,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                             text=True,errors="replace",timeout=a.timeout)
            code=p.returncode
            raw=p.stdout
        except subprocess.TimeoutExpired as e:
            code=None
            raw=str(e.stdout or "")
        (a.output.parent/f"r8e30_{variant}.log").write_text(raw,encoding="utf-8")
        match=PHASE.search(raw)
        trace_data=json.loads(trace.read_text("utf-8")) if trace.exists() else None
        pass_ok=(code==0 and PASS in raw and match is not None and trace_data is not None
                 and trace_data.get("generated_token_ids")==[49]
                 and len(trace_data.get("prompt_token_ids",[]))==19)
        result={
            "variant":variant,"experimental":experimental,"native_test_pass":pass_ok,
            "exit_code":code,"wall_seconds":round(time.monotonic()-start,3),
            "prefill_ms":float(match[3]) if match else None,
            "sample_ms":float(match[4]) if match else None,
            "decode_ms":float(match[5]) if match else None,
            "official_bf16_first_id_expected":49,
            "actual_native_first_id":trace_data["generated_token_ids"][0] if trace_data else None,
        }
        runs.append(result)
        print(variant,"PASS" if pass_ok else "FAILED",
              result["prefill_ms"],result["wall_seconds"],flush=True)
        if not pass_ok:
            break
    report={
        "status":"SCOPED_AB_PASS" if len(runs)==2 and all(r["native_test_pass"] for r in runs)
                 else "NO_GO_INCOMPLETE_AB",
        "production_release":"NO_GO",
        "environment":"local Windows with shared OS load, NOT Instabox",
        "native_executable_sha256":sha(exe),
        "gguf_sha256":SHA_Q6,
        "workers":4,
        "runs":runs,
        "limits":["Only single sample per mode; not controlled reproducible p95.",
                  "Winpool+stack enables TWO opt-in switches, cannot attribute speed delta to one.",
                  "No semantic response or serving API test; token 49 only.",
                  "Default native Rudy runtime remains unchanged."],
    }
    a.output.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    return 0 if report["status"]=="SCOPED_AB_PASS" else 1

if __name__=="__main__":
    raise SystemExit(main())
