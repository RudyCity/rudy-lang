#!/usr/bin/env python3
"""Small-sample, repeatable Windows CPU-affinity LFM3 performance series.

This is a local affinity proxy, not Instabox/production p95 certification.
Records individual runs, median, interpolated p95 and exact conditions.
Each sample invokes the existing measured Rudy process in isolation.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

def percentile(samples, p):
    ordered=sorted(samples)
    if not ordered:
        raise ValueError("Empty sample")
    pos=p*(len(ordered)-1)
    lo=math.floor(pos)
    hi=math.ceil(pos)
    return ordered[lo]+(ordered[hi]-ordered[lo])*(pos-lo)

def run():
    a=argparse.ArgumentParser()
    a.add_argument("--suite",choices=["testNativeLFM3ForwardSuite",
        "testNativeLFM3ChatSuite"],default="testNativeLFM3ChatSuite")
    a.add_argument("--tokens",type=int,choices=[1,8,32],default=8)
    a.add_argument("--samples",type=int,choices=[3,5,7],default=3)
    a.add_argument("--workers",type=int,choices=[1,2,4,8],default=4)
    a.add_argument("--affinity-logical-cpus",type=int,choices=[2,4,8],default=4)
    a.add_argument("--executable",type=Path,
        default=Path("build/lfm3_r8e6_isolated/Release/rudy_test.exe"))
    a.add_argument("--output",type=Path,
        default=Path("docs/audits/2026-11-02-rudy-r8e6-cpu-affinity-series.json"))
    opts=a.parse_args()
    runs=[]
    scratch=Path("build/lfm3_r8e6_series")
    scratch.mkdir(parents=True,exist_ok=True)
    for i in range(opts.samples):
        snap=scratch/f"{opts.suite}_{opts.tokens}_w{opts.workers}_{i}.json"
        cmd=[sys.executable,"tools/ai/lfm3_r8e4_perf_probe.py",
            "--suite",opts.suite,
            "--tokens",str(opts.tokens),
            "--workers",str(opts.workers),
            "--executable",str(opts.executable),
            "--affinity-logical-cpus",str(opts.affinity_logical_cpus),
            "--output",str(snap)]
        p=subprocess.run(cmd,check=False,capture_output=True,text=True,
                         encoding="utf-8",errors="replace")
        if p.returncode!=0 or not snap.is_file():
            print(p.stdout[-2000:],p.stderr[-1000:],file=sys.stderr)
            raise SystemExit(f"Run {i} failed: code {p.returncode}; no performance claim")
        result=json.loads(snap.read_text(encoding="utf-8"))
        if result.get("exit_code")!=0 or not result.get("affinity_logical_cpu_ids"):
            raise SystemExit("Invalid benchmark exit or missing affinity")
        runs.append(result)
        print(f"run={i+1}/{opts.samples} seconds={result['wall_seconds']} peak_RSS_MiB={result['observed_peak_rss_mib']}",flush=True)
    walls=[float(x["wall_seconds"]) for x in runs]
    rss=[float(x["observed_peak_rss_mib"]) for x in runs]
    result={
       "experiment":"R8-E6 CPU-affinity repeatability; NOT Instabox p95",
       "suite":opts.suite,"tokens":opts.tokens,
       "samples":opts.samples,"workers":opts.workers,
       "affinity_logical_cpus":opts.affinity_logical_cpus,
       "latency_seconds":{"min":min(walls),"median":statistics.median(walls),
          "max":max(walls),"interpolated_p95_small_n":percentile(walls,.95)},
       "peak_sampled_rss_mib":{"min":min(rss),"median":statistics.median(rss),
                               "max":max(rss)},
       "runs":runs,
       "limitations":["n=3/5/7 is NOT statistically useful for a production p95 SLO",
         "Windows logical-CPU affinity is not an actual 4-vCPU Instabox deployment",
         "wall time includes process start, MMAP mapping, prompt prefill and all decoding",
         "peak RSS is sampled Windows working set, not committed RAM or container memory",
         "samples are sequential, so results still depend on shared-host contention"],
    }
    opts.output.parent.mkdir(parents=True,exist_ok=True)
    opts.output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"median_s":statistics.median(walls),
                      "p95_small_n":percentile(walls,.95),
                      "rss_mib_max":max(rss)},indent=2),flush=True)

if __name__=="__main__":
    run()
