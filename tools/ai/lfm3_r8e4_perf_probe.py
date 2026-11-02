#!/usr/bin/env python3
"""Rudy Lang R8-E4 standalone reproducible one-process CPU/RSS probe.

Example:
 python tools/ai/lfm3_r8e4_perf_probe.py --suite testNativeLFM3ChatSuite --tokens 8 --workers 4
Records per-process peak Windows working set (RSS), observed psutil RSS,
wall time, and exit code. Never downloads/copies GGUF weights or mutates repo.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil

def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--suite",choices=["testNativeLFM3ForwardSuite","testNativeLFM3SamplingSuite",
                 "testNativeLFM3ChatSuite","testNativeLFM3Suite"],required=True)
    p.add_argument("--workers",choices=[1,2,4,8],type=int,default=4)
    p.add_argument("--tokens",choices=[1,8,32],type=int,default=8)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    target=Path("build/Release/rudy_test.exe")
    if not target.is_file(): raise SystemExit(f"Missing MSVC Release executable: {target}")
    env=os.environ.copy()
    env["RUDY_LFM3_MATVEC_WORKERS"]=str(a.workers)
    if a.suite=="testNativeLFM3ChatSuite":
        env["LFM3_CHAT_E2E_REQUIRED"]="1"
        env["LFM3_CHAT_E2E_TOKENS"]=str(a.tokens)
    start=time.monotonic()
    proc=subprocess.Popen([str(target.resolve()),a.suite],env=env,
        stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
        text=True,encoding="utf-8",errors="replace")
    process=psutil.Process(proc.pid)
    peak_rss=0
    peak_wset=0
    while proc.poll() is None:
        try:
            mem=process.memory_info()
            peak_rss=max(peak_rss,mem.rss)
            peak_wset=max(peak_wset,getattr(mem,"peak_wset",mem.rss))
        except (psutil.NoSuchProcess,psutil.AccessDenied):
            break
        time.sleep(.05)
    stdout,_=proc.communicate()
    elapsed=time.monotonic()-start
    if stdout:
        print(stdout[-3500:],flush=True)
    result={
        "suite":a.suite,"workers":a.workers,
        "tokens":a.tokens if a.suite=="testNativeLFM3ChatSuite" else None,
        "exit_code":proc.returncode,
        "wall_seconds":round(elapsed,3),
        "observed_peak_rss_mib":round(peak_rss/1024**2,2),
        "windows_peak_wset_mib":round(peak_wset/1024**2,2),
        "host_physical_cores":psutil.cpu_count(logical=False),
        "host_logical_cores":psutil.cpu_count(),
        "note":"Single process, sampled RSS + OS peak working set; not maximum committed RAM and not Instabox deployment.",
    }
    print(json.dumps(result,indent=2),flush=True)
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    return proc.returncode or 0

if __name__=="__main__":
    sys.exit(main())
