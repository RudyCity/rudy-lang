#!/usr/bin/env python3
"""Run an isolated frozen Rudy test executable with bounded wall time.

This cannot by itself certify a current dirty working tree. Report executable
source revision and keep output log for independent review.
"""
import argparse
import json
import pathlib
import re
import subprocess
import time

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--exe",type=pathlib.Path,required=True)
    p.add_argument("--timeout",type=int,default=180)
    p.add_argument("--start",type=int)
    p.add_argument("--end",type=int)
    p.add_argument("--output",type=pathlib.Path,required=True)
    args=p.parse_args()
    if args.timeout<5 or args.timeout>1800:
        p.error("timeout must be 5..1800 seconds")
    binary=args.exe.resolve()
    if not binary.is_file():
        p.error("Frozen Rudy executable missing")
    base=args.output
    base.parent.mkdir(parents=True,exist_ok=True)
    log=base.with_suffix(".log")
    if (args.start is None) != (args.end is None):
        p.error("--start and --end must be set together")
    if args.start is not None and not (1<=args.start<=args.end<=232):
        p.error("suite range must be between 1 and 232")
    suite_args=[str(args.start),str(args.end)] if args.start is not None else []
    start=time.monotonic()
    result=None
    timed_out=False
    with log.open("w",encoding="utf-8",errors="replace") as stream:
        process=subprocess.Popen([str(binary),*suite_args],stdout=stream,stderr=subprocess.STDOUT)
        try:
            result=process.wait(timeout=args.timeout)
        except subprocess.TimeoutExpired:
            timed_out=True
            process.kill()
            result=process.wait(timeout=15)
    elapsed=time.monotonic()-start
    out=log.read_text(encoding="utf-8",errors="replace")
    suites=re.findall(r">>>\s+\[\d+/\d+\] RUNNING (\S+)",out)
    passed=re.findall(r"PASSED (test\w+)",out)
    failed=re.findall(r"FAILED (test\w+)",out)
    summary=re.findall(r"Overall Result\s*:\s*(.*)",out)
    data={
        "status":"PASS" if result==0 and not timed_out and
                summary and "ALL" in summary[-1] and "PASSED" in summary[-1]
                else "INCOMPLETE_OR_FAILED",
        "exit_code":result,"timed_out":timed_out,
        "elapsed_seconds":round(elapsed,3),
        "requested_range":suite_args or "all",
        "executed_suite_count":len(suites),"passed_suite_count":len(passed),
        "failed_suite_names":failed[:25],
        "final_summary":summary[-1] if summary else None,
        "log_path":str(log),
        "limits":["A frozen executable, not a clean source tree build",
                  "A timeout is inconclusive, not a PASS",
                  "Tests on a shared development host, not production deployment"],
    }
    base.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(data,ensure_ascii=False))
    return 0 if data["status"]=="PASS" else 1

if __name__=="__main__":
    raise SystemExit(main())
