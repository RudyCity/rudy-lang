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
    p.add_argument("--executable",type=Path,default=Path("build/Release/rudy_test.exe"),
                   help="MSVC Release test binary; use isolated build under concurrent compilation")
    p.add_argument("--affinity-logical-cpus",type=int,choices=[2,4,8],
                   help="Constrain child process to N logical CPU IDs as a proxy, not a VPS benchmark")
    a=p.parse_args()
    target=a.executable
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
    selected_cpus=None
    if a.affinity_logical_cpus is not None:
        try:
            allowed=process.cpu_affinity()
            if len(allowed)<a.affinity_logical_cpus:
                raise ValueError("Fewer allowed logical CPUs than requested")
            selected_cpus=allowed[:a.affinity_logical_cpus]
            process.cpu_affinity(selected_cpus)
        except (psutil.Error, ValueError) as exc:
            proc.terminate()
            proc.communicate()
            raise SystemExit(f"Cannot apply CPU affinity; refusing unconstrained benchmark: {exc}")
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
        "executable":str(target.resolve()),
        "tokens":a.tokens if a.suite=="testNativeLFM3ChatSuite" else None,
        "exit_code":proc.returncode,
        "wall_seconds":round(elapsed,3),
        "observed_peak_rss_mib":round(peak_rss/1024**2,2),
        "windows_peak_wset_mib":round(peak_wset/1024**2,2),
        "host_physical_cores":psutil.cpu_count(logical=False),
        "host_logical_cores":psutil.cpu_count(),
        "affinity_logical_cpu_ids":selected_cpus,
        "note":"Single process, sampled RSS + OS peak working set; CPU affinity applied after child start. Not max committed RAM and not a real Instabox deployment or 4-vCPU-equivalent hardware.",
    }
    print(json.dumps(result,indent=2),flush=True)
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    return proc.returncode or 0

if __name__=="__main__":
    sys.exit(main())
